//! Graph execution: host-side staging (identical to the CPU interpreter) with each op's arithmetic
//! dispatched to a Metal compute kernel. See the crate docs for why this is host-orchestrated.

use crate::route::DispatchVia;
use crate::shaders::Pso;
use crate::{MetalBackend, MtlBuffer, metal_buf, new_shared_buffer, policy};
use infr_core::Result;
use infr_core::backend::{Bindings, Plan};
use infr_core::config::MetalCfg;
use infr_core::error::Error;
use infr_core::exec::Provision;
use infr_core::graph::{Op, TensorKind};
use infr_core::math;
use infr_core::tensor::{DType, TensorId};
use infr_gguf::dequant::dequant_block;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSRange;
use objc2_metal::{
    MTLBlitCommandEncoder, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder,
    MTLCommandQueue, MTLComputeCommandEncoder, MTLComputePassDescriptor, MTLCounterSampleBuffer,
    MTLCounterSampleBufferDescriptor, MTLCounterSet, MTLDevice, MTLDispatchType, MTLResource,
    MTLSize, MTLStorageMode,
};
use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Arc;

mod arithmetic;
mod attention;
mod attention_gqa;
mod attention_mla;
mod attention_split;
mod data_movement;
mod embed_kernels;
mod float_shapes;
mod kv_write;
mod linear;
mod moe;
mod moe_grouped;
mod msa;
mod norm_rope;
mod recurrent;
mod replay;
mod resident;
mod sample;
mod sparse_sc;
mod submit;

use crate::counters::{CSB_SAMPLE_CAPACITY, CounterLog};
use embed_kernels::metal_embed_gather_kern;
use moe_grouped::{moe_expert_kerns, moe_ffn_on_device};
pub use replay::{Tape, TapeEntry};
use replay::{dyn_attnvec_kern, replay_fp};
#[cfg(test)]
use replay::{replay_gpu_decode_op_supported, replay_shape};
pub use resident::QuiWeight;
use resident::{CacheUse, Loc, Resident, bytes_to_f32, undecodable};
#[cfg(test)]
use resident::{NATIVE_QUANT_KERNELS, f32_cache_cause, native_quant_kernel};
use submit::wait_checked;

#[cfg(test)]
#[path = "exec/exec_tests.rs"]
mod tests;

/// Weight-dtype predicate for the shared `Linear→Add` residual fusion (see
/// [`infr_core::fusion::plan_fusions`]): this backend's fused-residual GEMV
/// (`linear_q4k_add`/`linear_q6k_add`/…) coverage — the k-quants Q4_K/Q6_K plus the legacy-round
/// formats (Q8_0/Q5_0/Q4_0/Q5_1/Q4_1).
fn linear_add_weight_ok(dt: DType) -> bool {
    dt.is_legacy_round() || matches!(dt, DType::Q4K | DType::Q6K)
}
static LINEAR_ADD_WEIGHT_OK: fn(DType) -> bool = linear_add_weight_ok;

/// This backend's [`FusionCfg`](infr_core::fusion::FusionCfg): only the `Linear→Add` residual
/// fusion (one dispatch + one dependency stage instead of two, no round-trip of the sublayer
/// output — the decode o_proj/down_proj shape). `plan_fusions` returns the same `(fused, skip)`
/// the former private `linear_add_peephole` did.
fn fusion_cfg() -> infr_core::fusion::FusionCfg<'static> {
    infr_core::fusion::FusionCfg {
        linear_add: Some(infr_core::fusion::LinearAddCfg {
            weight_ok: &LINEAR_ADD_WEIGHT_OK,
            // No escape hatch on this backend (Vulkan has one); always planned.
            enabled: true,
            allow_prefill: false,
        }),
        // f16 Rope/QkNormRope → WriteKv: the fused rope kernels write the cache row directly.
        kv_write: Some(infr_core::fusion::KvWriteMode::RopeF16),
        add_rms_norm: false,
        moe_add: false,
        shared_expert_add: false,
        rmsnorm_act_quant: false,
        mla_indexer: infr_core::fusion::MlaIndexerFolds::default(),
        softcap: None,
    }
}

/// What [`MetalBackend::run_op`]'s arms share besides the backend and the op: the op's index in
/// the graph, the graph and its bindings, and the forward's [`Resident`] state.
struct RunCtx<'a, 'b> {
    idx: usize,
    g: &'a infr_core::graph::Graph,
    bindings: &'a Bindings<'b>,
    r: &'a mut Resident,
    /// The planned `Rope/QkNormRope → WriteKv` redirects (see [`fusion_cfg`]).
    fused_kv_write: &'a std::collections::HashMap<usize, infr_core::fusion::KvWrite>,
}

/// This backend's hook into the shared op walk ([`infr_core::exec::run_ops`]): the ambient state
/// [`MetalBackend::run_op`] needs, plus the per-op profiling and the seal-the-encoder-before-
/// unwinding cleanup that used to sit in `run_graph`'s two loops. One method over the whole `&Op` —
/// the `match Op::` and every Metal decision inside it stay under `run_op`.
///
/// `PROF` is a CONST parameter, not a field: `run_graph` picks the instantiation once from
/// `profiling_enabled()` and `run_ops` monomorphizes, so the profiling half is compiled out of the
/// hot walk exactly as the two separate loops it replaces kept it out — no per-op branch added.
struct MetalDispatch<'a, 'b, const PROF: bool> {
    be: &'a MetalBackend,
    g: &'a infr_core::graph::Graph,
    bindings: &'a Bindings<'b>,
    r: &'a mut Resident,
    fused_kv_write: &'a std::collections::HashMap<usize, infr_core::fusion::KvWrite>,
}

impl<const PROF: bool> infr_core::exec::OpDispatch for MetalDispatch<'_, '_, PROF> {
    fn dispatch(&mut self, idx: usize, op: &Op) -> Result<()> {
        let t0 = PROF.then(std::time::Instant::now);
        let cx = RunCtx {
            idx,
            g: self.g,
            bindings: self.bindings,
            r: self.r,
            fused_kv_write: self.fused_kv_write,
        };
        if let Err(e) = self.be.run_op(cx, op) {
            // Seal the open encoder before unwinding — dropping it un-ended is a Metal
            // assertion failure that masks the real error.
            if let Err(flush_err) = self.be.flush(self.r) {
                tracing::warn!(
                    "metal: sealing the batch after a failed op also failed: {flush_err}"
                );
            }
            return Err(e);
        }
        if PROF {
            // Counter mode needs nothing here: `encode_tg_off` gives each dispatch its own sampled
            // encoder, charged to its kernel, and the device rows are filled at flush.
            let enc = t0.expect("PROF ⇒ t0 taken").elapsed();
            // Per-op mode: flush now so this op's GPU wall is isolable (breaks batching).
            let gpu = if self.be.flush_per_op {
                let tg = std::time::Instant::now();
                self.be.flush(self.r)?;
                Some(tg.elapsed())
            } else {
                None
            };
            let mut pr = self.be.prof.lock().unwrap();
            pr.add_op(op_name(op), enc);
            if let Some(gpu) = gpu {
                pr.add_op_gpu(op_name(op), gpu);
            }
        }
        Ok(())
    }
}

/// Simdgroups per threadgroup of the vector attention kernels: head width 256 instantiates at
/// NSG=16 (see the shader), half the threadgroup of the narrower widths.
fn attnvec_nsg(hd: usize) -> usize {
    if hd == 256 { 16 } else { 32 }
}

/// Threads per threadgroup the `attnvec_*` kernels (and their `attnvec_dyn_*` twins) of head width
/// `hd` need: the pipeline cap they are checked against.
fn attnvec_threads(hd: usize) -> usize {
    attnvec_nsg(hd) * 32
}

/// Stable op label for the profiler.
fn op_name(op: &Op) -> &'static str {
    match op {
        Op::ActQuant { .. } => "ActQuant",
        Op::RmsNorm { .. } => "RmsNorm",
        Op::RmsNormAdd { .. } => "RmsNormAdd",
        Op::LayerNorm { .. } => "LayerNorm",
        Op::Softmax { .. } => "Softmax",
        Op::Linear { .. } => "Linear",
        Op::QkNorm { .. } => "QkNorm",
        Op::GatedRmsNorm { .. } => "GatedRmsNorm",
        Op::Rope { .. } => "Rope",
        Op::QkNormRope { .. } => "QkNormRope",
        Op::WriteKv { .. } => "WriteKv",
        Op::Attention { .. } => "Attention",
        Op::MsaIndexer { .. } => "MsaIndexer",
        Op::MsaAttention { .. } => "MsaAttention",
        Op::Mla { .. } => "Mla",
        Op::LightningIndexer { .. } => "LightningIndexer",
        Op::LightningIndexerCand { .. } => "LightningIndexerCand",
        Op::TopkMask { .. } => "TopkMask",
        Op::HyperConnectMix { .. } => "HyperConnectMix",
        Op::HyperConnectPre { .. } => "HyperConnectPre",
        Op::HyperConnectPost { .. } => "HyperConnectPost",
        Op::HyperConnectPreGated { .. } => "HyperConnectPreGated",
        Op::HyperConnectPostGated { .. } => "HyperConnectPostGated",
        Op::HyperConnectMixIndep { .. } => "HyperConnectMixIndep",
        Op::HyperConnectPostIndep { .. } => "HyperConnectPostIndep",
        Op::Silu { .. } => "Silu",
        Op::Gelu { .. } => "Gelu",
        Op::GeluErf { .. } => "GeluErf",
        Op::ReluSquared { .. } => "ReluSquared",
        Op::Xielu { .. } => "Xielu",
        Op::GaussianTopk { .. } => "GaussianTopk",
        Op::MatchMagnitude { .. } => "MatchMagnitude",
        Op::AltupPredict { .. } => "AltupPredict",
        Op::PleGate { .. } => "PleGate",
        Op::IndexPool { .. } => "IndexPool",
        Op::IndexPoolSelect { .. } => "IndexPoolSelect",
        Op::CompressPool { .. } => "CompressPool",
        Op::GatedAct { .. } => "GatedAct",
        Op::GatedActFused { .. } => "GatedActFused",
        Op::Add { .. } => "Add",
        Op::AddBias { .. } => "AddBias",
        Op::Scale { .. } => "Scale",
        Op::MulVec { .. } => "MulVec",
        Op::Hadamard { .. } => "Hadamard",
        Op::HadamardPerm { .. } => "HadamardPerm",
        Op::AttnTemp { .. } => "AttnTemp",
        Op::Ssmax { .. } => "Ssmax",
        Op::Softcap { .. } => "Softcap",
        Op::Argmax { .. } => "Argmax",
        Op::ArgmaxProb { .. } => "ArgmaxProb",
        Op::Penalties { .. } => "Penalties",
        Op::Sample { .. } => "Sample",
        Op::EbSample { .. } => "EbSample",
        Op::ExpSparseSoft { .. } => "ExpSparseSoft",
        Op::SoftmaxLinear { .. } => "SoftmaxLinear",
        Op::EmbedGather { .. } => "EmbedGather",
        Op::GatherI32 { .. } => "GatherI32",
        Op::GatherRows { .. } => "GatherRows",
        Op::Copy { .. } => "Copy",
        Op::CopyStrided { .. } => "CopyStrided",
        Op::MoeFfn { .. } => "MoeFfn",
        Op::MoeRoute { .. } => "MoeRoute",
        Op::Conv1dSilu { .. } => "Conv1dSilu",
        Op::ShortConv { .. } => "ShortConv",
        Op::HeadGate { .. } => "HeadGate",
        Op::DeltaNet { .. } => "DeltaNet",
        Op::Kda { .. } => "Kda",
        Op::Mamba2 { .. } => "Mamba2",
        Op::MoeSharedExpertAdd { .. } => "MoeSharedExpertAdd",
        Op::AttnRes { .. } => "AttnRes",
    }
}

/// The CURRENT position of a decode-shaped graph (a rows==1 Attention) with a bound positions
/// buffer, read off the shared-memory buffer: it overrides the baked pos/kv_len in the
/// position-consuming arms. Single-execute callers bind positions equal to the baked value, so
/// this is the identity for them; the seam's replay loop is where they differ.
fn live_position(g: &infr_core::graph::Graph, bindings: &Bindings) -> Option<i32> {
    let decode_shaped = g.ops.iter().any(|op| {
        matches!(
            op,
            Op::Attention { rows: 1, .. }
                | Op::Mla { rows: 1, .. }
                | Op::MsaAttention { rows: 1, .. }
        )
    });
    if !decode_shaped {
        return None;
    }
    let positions = g.ops.iter().find_map(|op| match op {
        Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
        _ => None,
    })?;
    let buf = metal_buf(bindings.get(positions)?);
    if buf.len < 4 {
        return None;
    }
    // SAFETY: a shared-storage buffer's contents are CPU-visible and page-aligned, and this one
    // holds at least the four bytes read. Only an entry point holding `MetalBackend::access` gets
    // here, so nothing writes them meanwhile.
    Some(unsafe { *(buf.raw.contents() as *const i32) })
}

/// Refuse, before anything is encoded, a decode whose [`live_position`] and the `steps - 1` after
/// it do not fit its KV caches. Neither the tape's kernels nor the static walk's attention can.
fn check_live_position(
    g: &infr_core::graph::Graph,
    bindings: &Bindings,
    steps: usize,
) -> Result<()> {
    match live_position(g, bindings) {
        Some(pos) => policy::check_decode_position(g, pos, steps).map_err(Error::Backend),
        None => Ok(()),
    }
}

/// Whether a bound `TensorKind::Input` can be bound directly into `Resident::dev` (`Loc::Device`)
/// without copying through the host mirror `Resident::vals`. True for `DType::F32` inputs whose
/// underlying shared `MTLBuffer` holds at least `numel * 4` bytes (the precondition `read_f32`
/// asserts if a host fallback later calls `ensure_host`).
fn direct_bind_f32_input(dtype: DType, numel: usize, buf_bytes: usize) -> bool {
    dtype == DType::F32 && numel.checked_mul(4).is_some_and(|need| buf_bytes >= need)
}

/// Whether a bound `TensorKind::Output` can be pre-bound directly into `Resident::dev` so GPU ops
/// write straight into the caller's buffer without allocating a destination buffer or copying in
/// `write_back`. Requires `DType::F32`, enough capacity, and no aliasing with any bound `Input` or
/// already-direct-bound `Output` (which would turn a read-then-write graph into an in-place race).
fn direct_bind_f32_output(
    dtype: DType,
    numel: usize,
    buf_bytes: usize,
    aliases_other: bool,
) -> bool {
    !aliases_other && direct_bind_f32_input(dtype, numel, buf_bytes)
}

/// What recording needs beyond a plain walk (`replay_shape` held): the tape must read and write
/// the BOUND buffers, not per-execute host-mirror copies — the engine mutates the bound
/// hidden/positions buffers between replays and reads logits from its bound buffer. So f32
/// Inputs and Outputs are direct-bound as the tensor's device buffer, both `Loc::Device` where
/// the bound buffer holds the tensor and `Loc::Host` otherwise, so `ensure_device` reallocates a
/// host-mirror copy rather than writing past a short buffer: a destination an op fetches with
/// `ensure_device` (such as `Op::Copy`) must reuse the binding instead of replacing it with a
/// host-mirror copy the tape would then keep writing instead of the caller's buffer. The
/// positions buffer (i32, named by the graph's QkNormRope) is stashed for the dynamic-pos
/// kernels.
fn bind_for_record(g: &infr_core::graph::Graph, bindings: &Bindings, r: &mut Resident) {
    let direct = g.in_place_inputs();
    for (i, decl) in g.tensors.iter().enumerate() {
        let id = TensorId(i as u32);
        if direct.contains(&id) {
            continue;
        }
        let bound = match decl.kind {
            TensorKind::Input if decl.desc.dtype == DType::F32 => true,
            TensorKind::Output => true,
            _ => false,
        };
        if bound {
            let buf = metal_buf(bindings.get(id).expect("replay_shape checked bindings"));
            let fits = decl
                .desc
                .dtype
                .dense_bytes(decl.desc.numel())
                .is_some_and(|need| buf.raw.length() as usize >= need);
            r.dev[i] = Some(Arc::new(buf.raw.clone()));
            // `ensure_device` returns `r.dev[i]` without a size check, so a buffer too short
            // for the tensor must stay `Loc::Host` for the host-mirror copy to reallocate it,
            // as it did before, rather than letting a kernel write past the caller's buffer.
            if fits {
                r.loc[i] = Loc::Device;
            }
        }
    }
    let positions = g
        .ops
        .iter()
        .find_map(|op| match op {
            Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
            _ => None,
        })
        .expect("replay_shape checked QkNormRope/Rope");
    let buf = bindings
        .get(positions)
        .expect("replay_shape checked bindings");
    r.posbuf = Some(metal_buf(buf).raw.clone());
}

impl MetalBackend {
    /// Expand a quantized / dense-alt KV prefix (`ne` elements) into an f16 scratch buffer `out`,
    /// so the standard f16 attention kernels can read it (the Vulkan dequant->f16 prepass, ported
    /// to Metal). One dispatch; the kernel is a bit-for-bit port of the CPU dequant so the scratch
    /// matches the CPU oracle. Block quants + bf16 run one thread per element; turbo one per
    /// 128-block (the inverse WHT couples all 128).
    fn dequant_kv_f16(
        &self,
        r: &mut Resident,
        dt: DType,
        cache: &MtlBuffer,
        out: &MtlBuffer,
        ne: usize,
    ) -> Result<()> {
        let (kern, threads) = match dt {
            DType::Q4_0 => ("dequant_q4_0_f16", ne),
            DType::Q4_1 => ("dequant_q4_1_f16", ne),
            DType::Q5_0 => ("dequant_q5_0_f16", ne),
            DType::Q5_1 => ("dequant_q5_1_f16", ne),
            DType::Iq4Nl => ("dequant_iq4_nl_f16", ne),
            DType::Bf16 => ("dequant_bf16_f16", ne),
            DType::Turbo2 => ("dequant_turbo2_f16", ne / 128),
            DType::Turbo3 => ("dequant_turbo3_f16", ne / 128),
            DType::Turbo4 => ("dequant_turbo4_f16", ne / 128),
            _ => unreachable!("dequant_kv_f16 for non-prepass dtype {dt:?}"),
        };
        let pso = self.pipelines.get(kern)?;
        self.encode(r, &pso, &[cache, out], &(ne as u32).to_ne_bytes(), threads);
        Ok(())
    }

    pub(crate) fn execute_graph(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        let g = &plan
            .as_any()
            .downcast_ref::<infr_core::backend::GraphPlan>()
            .expect("metal backend: plan is not a GraphPlan")
            .graph;

        check_live_position(g, bindings, 1)?;

        // Decode replay: if this exact (graph shape, bindings) pair was recorded, re-encode the
        // tape and skip the graph walk entirely (see `Tape`). The engine's replay loop re-executes
        // one compiled plan with stable bindings, so after the first recorded token every
        // subsequent token takes this path. The dynamic-pos vector kernel REQUIRES its full
        // 1024-thread threadgroup (same silent-clamp hazard as the split kernels), so recording is
        // gated on its pipeline cap — a capped device (CI paravirtual) keeps the per-token path.
        // Counter profiling is per-dispatch analysis: the tape would replay decode tokens without
        // walking ops (only the RECORDED token would ever be attributed — every per-token reading
        // would silently be a sample of one), so `prof.metal_device_time=counters` disables it.
        if self.replay_capable(g, bindings) {
            let fp = replay_fp(g, bindings);
            if let Some(tape) = self.replay.lock().unwrap().as_ref()
                && tape.fp == fp
            {
                self.replay_tape(tape)?;
                return Ok(());
            }
            let entries = autoreleasepool(|_| self.run_graph(g, bindings, true))?;
            if let Some(entries) = entries {
                *self.replay.lock().unwrap() = Some(Tape { fp, entries });
            }
            return Ok(());
        }
        self.refuse_replay_only(g, bindings)?;

        // Wrap the whole forward in one autorelease pool: the batched command buffers/encoders are
        // retained owned handles, so we drain the pool once per forward instead of once per op.
        autoreleasepool(|_| self.run_graph(g, bindings, false).map(|_| ()))
    }

    fn run_graph(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        record: bool,
    ) -> Result<Option<Vec<TapeEntry>>> {
        // f32 host mirror for every Input/Internal/Output handle (mirrors the CPU interpreter); GPU
        // results stay on-device until a host op or the write-back needs them (see
        // `Loc`/`Resident`). KV caches are written/read in place from their bound buffers.
        let n = g.tensors.len();
        let mut r = Resident {
            vals: vec![Vec::new(); n],
            dev: vec![None; n],
            loc: vec![Loc::Host; n],
            pooled: Vec::new(),
            cb: None,
            enc: None,
            tape: record.then(Vec::new),
            posbuf: None,
            fused: std::collections::HashMap::new(),
            csb: Vec::new(),
            counters: CounterLog::default(),
            dynpos: None,
            srow_cache: None,
        };
        // `execute_graph` has refused a negative one.
        r.dynpos = live_position(g, bindings).and_then(|p| u32::try_from(p).ok());
        let (skip, kv_write) = {
            let plan = infr_core::fusion::plan_fusions(g, &fusion_cfg());
            r.fused = plan.linear_add;
            (plan.skip, plan.kv_write)
        };
        let fused_kv_write = &kv_write;
        if record {
            bind_for_record(g, bindings, &mut r);
        }
        // Track bound Input (and already-direct-bound Output) buffer identities so non-recording
        // walks only direct-bind a `TensorKind::Output` when its buffer does not alias another
        // live binding.
        let mut bound_uids: Vec<u64> = if record {
            Vec::new()
        } else {
            g.tensors
                .iter()
                .enumerate()
                .filter(|(_, decl)| decl.kind == TensorKind::Input)
                .filter_map(|(i, _)| bindings.get(TensorId(i as u32)).map(|b| metal_buf(b).uid))
                .collect()
        };
        // Per-kind working-store setup, classified by the shared `infr_core::exec::Provision` (the
        // cpu interpreter makes the identical calls). An `F32` `Input` already lives in a shared
        // `MTLBuffer`, so bind its handle directly into `r.dev[i]` (`Loc::Device`) instead of
        // copying through the host mirror `r.vals[i]` and re-uploading on first GPU use. Likewise,
        // a non-aliasing bound `F32` `Output` pre-binds its `MTLBuffer` into `r.dev[i]` (leaving
        // `r.loc[i] = Loc::Host` until a GPU op writes it) so `dev_dst` writes straight into the
        // caller's buffer with no destination allocation and no `write_back` copy.
        for (id, decl, p) in infr_core::exec::provisions(g) {
            let i = id.0 as usize;
            match p {
                Provision::Zero => {
                    r.vals[i] = vec![0f32; decl.desc.numel()];
                    if !record
                        && decl.kind == TensorKind::Output
                        && let Some(bound) = bindings.get(id)
                    {
                        let buf = metal_buf(bound);
                        let aliases = bound_uids.contains(&buf.uid);
                        if direct_bind_f32_output(
                            decl.desc.dtype,
                            decl.desc.numel(),
                            buf.raw.length() as usize,
                            aliases,
                        ) {
                            r.dev[i] = Some(Arc::new(buf.raw.clone()));
                            bound_uids.push(buf.uid);
                        }
                    }
                }
                Provision::Load if record && decl.desc.dtype == DType::F32 => {}
                Provision::Load => {
                    let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Input"));
                    if direct_bind_f32_input(
                        decl.desc.dtype,
                        decl.desc.numel(),
                        buf.raw.length() as usize,
                    ) {
                        r.dev[i] = Some(Arc::new(buf.raw.clone()));
                        r.loc[i] = Loc::Device;
                    } else {
                        let bytes = Self::read_tensor(buf, &decl.desc);
                        r.vals[i] = bytes_to_f32(&bytes, decl.desc.dtype)
                            .map_err(|e| undecodable(id, decl.desc.dtype, e))?;
                    }
                }
                // A Weight (dequantized at its use site) or an in-place KV Input.
                Provision::Skip => {}
            }
        }

        // The walk (graph order, fused-away indices elided) is the shared `infr_core::exec`
        // skeleton; the per-op body — and the profiling that wraps it, plus the seal-on-error
        // flush — stays here, in `MetalDispatch`. `profiling_enabled()` picks the instantiation
        // ONCE, outside the walk, exactly as the two separate loops it replaces did.
        if self.profiling_enabled() {
            infr_core::exec::run_ops(
                &g.ops,
                &skip,
                &mut MetalDispatch::<true> {
                    be: self,
                    g,
                    bindings,
                    r: &mut r,
                    fused_kv_write,
                },
            )?;
            self.prof.lock().unwrap().add_forward();
        } else {
            infr_core::exec::run_ops(
                &g.ops,
                &skip,
                &mut MetalDispatch::<false> {
                    be: self,
                    g,
                    bindings,
                    r: &mut r,
                    fused_kv_write,
                },
            )?;
        }

        self.write_back(g, bindings, &mut r)?;
        // Close any trailing batch (an Internal-only tail never pulled to host).
        self.flush(&mut r)?;
        self.return_pooled_bufs(&mut r);
        Ok(r.tape.take())
    }

    /// Write the Outputs (and mutated f32 Inputs, e.g. recurrent state) back to their bound
    /// buffers; the in-place KV caches are already current. The set is the shared
    /// `infr_core::exec::writes_back`, the one the cpu backend copies back.
    fn write_back(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        r: &mut Resident,
    ) -> Result<()> {
        for id in infr_core::exec::write_back_targets(g) {
            let i = id.0 as usize;
            if let Some(bound) = bindings.get(id) {
                let b = metal_buf(bound);
                // Direct-bound (recording or zero-copy f32 Input): when the latest value is still
                // on-device in the bound buffer, nothing needs to be copied and the trailing flush
                // below makes it visible. If a host fallback moved it to `Loc::Host`, fall through
                // and copy the host mirror back.
                if r.loc[i] == Loc::Device
                    && matches!(&r.dev[i], Some(d) if d.contents() == b.raw.contents())
                {
                    continue;
                }
                // Pull the value back to the host mirror (flushes the batch if it's still
                // on-device).
                self.ensure_host(r, g, id)?;
                let src: &[u8] = bytemuck::cast_slice(&r.vals[i]);
                // SAFETY: the copy is clamped to both lengths, and `src` is the host mirror,
                // not a view of the buffer it is copied into. The entry point holds
                // `MetalBackend::access`, so nothing else reads or writes that buffer.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        b.raw.contents() as *mut u8,
                        src.len().min(b.len),
                    );
                }
            }
        }
        Ok(())
    }

    fn run_op(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        match op {
            Op::ActQuant { .. } => self.act_quant(cx, op),
            Op::RmsNorm { .. } => self.rmsnorm(cx, op),
            Op::RmsNormAdd { .. } => self.rmsnorm_add(cx, op),
            Op::LayerNorm { .. } => self.layernorm(cx, op),
            Op::Softmax { .. } => self.softmax(cx, op),
            Op::QkNorm { .. } => self.qk_norm(cx, op),
            Op::GatedRmsNorm { .. } => self.gated_rmsnorm(cx, op),
            Op::Linear { .. } => self.linear(cx, op),
            Op::Rope { .. } => self.rope(cx, op),
            Op::QkNormRope { .. } => self.qk_norm_rope(cx, op),
            Op::Add { .. } => self.add(cx, op),
            Op::AddBias { .. } => self.add_bias(cx, op),
            Op::Scale { .. } => self.scale(cx, op),
            Op::MulVec { .. } => self.mul_vec(cx, op),
            Op::Hadamard { .. } | Op::HadamardPerm { .. } => self.hadamard(cx, op),
            Op::AttnTemp { .. } => self.attn_temp(cx, op),
            Op::Softcap { .. } => self.softcap(cx, op),
            Op::Penalties { .. } => self.penalties(cx, op),
            Op::Sample { .. } => self.sample(cx, op),
            Op::EbSample { .. } => self.eb_sample(cx, op),
            Op::ExpSparseSoft { .. } => self.exp_sparse_soft(cx, op),
            Op::SoftmaxLinear { .. } => Err(Error::backend(
                "metal backend: Op::SoftmaxLinear: the fused self-conditioning softmax-and-\
                 projection has no Metal kernel; the runner keeps the separate Op::Softmax and \
                 Op::Linear",
            )),
            Op::EmbedGather { .. } => self.embed_gather(cx, op),
            Op::Argmax { .. } => self.argmax(cx, op),
            Op::ArgmaxProb { .. } => self.argmax_prob(cx, op),
            Op::GatedAct { .. } => self.gated_act(cx, op),
            Op::GatedActFused { .. } => self.gated_act_fused(cx, op),
            Op::WriteKv { .. } => self.write_kv(cx, op),
            Op::Attention { .. } => self.attention(cx, op),
            Op::MoeFfn { .. } => self.moe_ffn(cx, op),
            Op::Conv1dSilu { .. } => self.conv1d_silu(cx, op),
            Op::ShortConv { .. } => self.short_conv(cx, op),
            Op::HeadGate { .. } => self.head_gate(cx, op),
            Op::DeltaNet { .. } => self.deltanet(cx, op),
            Op::Mamba2 { .. } => self.mamba2(cx, op),
            Op::Copy { .. } => self.copy(cx, op),
            Op::CopyStrided { .. } => self.copy_strided(cx, op),
            Op::Mla { .. } => self.mla(cx, op),
            Op::LightningIndexer { .. } => self.lightning_indexer(cx, op),
            Op::TopkMask { .. } => self.topk_mask(cx, op),
            Op::HyperConnectMix { .. } => self.hyper_connect_mix(cx, op),
            Op::HyperConnectPre { .. } => self.hyper_connect_pre(cx, op),
            Op::HyperConnectPost { .. } => self.hyper_connect_post(cx, op),
            Op::HyperConnectMixIndep { .. } => self.hyper_connect_mix_indep(cx, op),
            Op::HyperConnectPostIndep { .. } => self.hyper_connect_post_indep(cx, op),
            Op::HyperConnectPreGated { .. } => self.hyper_connect_pre_gated(cx, op),
            Op::HyperConnectPostGated { .. } => self.hyper_connect_post_gated(cx, op),
            Op::PleGate { .. } => self.ple_gate(cx, op),
            Op::Silu { .. } => self.silu(cx, op),
            Op::Gelu { .. } => self.gelu(cx, op),
            Op::GeluErf { .. } => self.gelu_erf(cx, op),
            Op::ReluSquared { .. } => self.relu_squared(cx, op),
            Op::Xielu { .. } => self.xielu(cx, op),
            Op::GaussianTopk { .. } => self.gaussian_topk(cx, op),
            Op::MatchMagnitude { .. } => self.match_magnitude(cx, op),
            Op::AltupPredict { .. } => self.altup_predict(cx, op),
            Op::IndexPool { .. } => self.index_pool(cx, op),
            Op::IndexPoolSelect { .. } => self.index_pool_select(cx, op),
            Op::Kda { .. } => self.kda(cx, op),
            Op::Ssmax { .. } => self.ssmax(cx, op),
            Op::AttnRes { .. } => self.attn_res(cx, op),
            Op::LightningIndexerCand { .. } => self.lightning_indexer_cand(cx, op),
            Op::MsaIndexer { .. } => self.msa_indexer(cx, op),
            Op::MsaAttention { .. } => self.msa_attention(cx, op),
            Op::CompressPool { .. } => self.compress_pool(cx, op),
            Op::GatherRows { .. } => self.gather_rows(cx, op),
            Op::MoeSharedExpertAdd { .. } => self.moe_shared_expert_add(cx, op),
            Op::GatherI32 { .. } => self.gather_i32(cx, op),
            Op::MoeRoute { .. } => self.moe_route(cx, op),
        }
    }
}
