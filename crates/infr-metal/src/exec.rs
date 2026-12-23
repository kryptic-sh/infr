//! Graph execution: host-side staging (identical to the CPU interpreter) with each op's arithmetic
//! dispatched to a Metal compute kernel. See the crate docs for why this is host-orchestrated.

use crate::route::DispatchVia;
use crate::shaders::Pso;
use crate::{metal_buf, new_shared_buffer, policy, MetalBackend};
use infr_core::backend::{Bindings, Plan};
use infr_core::config::MetalCfg;
use infr_core::error::Error;
use infr_core::exec::Provision;
use infr_core::graph::{Op, TensorKind};
use infr_core::math;
use infr_core::tensor::{DType, TensorId};
use infr_core::Result;
use infr_gguf::dequant::dequant_block;
use metal::foreign_types::ForeignType;
use metal::{
    Buffer as MtlBuffer, CommandBuffer, CommandBufferRef, ComputeCommandEncoder,
    MTLCommandBufferStatus, MTLSize,
};
use std::ffi::c_void;
use std::sync::Arc;

mod attention;
mod attention_mla;
mod float_shapes;
mod kv_write;
mod linear;
mod misc;
mod moe;
mod moe_grouped;
mod norm_rope;
mod recurrent;
mod replay;
mod resident;
mod sample;
mod submit;

use replay::{dyn_attnvec_kern, replay_fp};
#[cfg(test)]
use replay::{replay_gpu_decode_op_supported, replay_shape};
pub use replay::{Tape, TapeEntry};
pub use resident::QuiWeight;
use resident::{bytes_to_f32, CacheUse, Loc, Resident};
#[cfg(test)]
use resident::{f32_cache_cause, native_quant_kernel, NATIVE_QUANT_KERNELS};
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
        }),
        kv_write: false,
    }
}

/// What [`MetalBackend::run_op`]'s arms share besides the backend and the op: the op's index in
/// the graph, the graph and its bindings, and the forward's [`Resident`] state.
struct RunCtx<'a, 'b> {
    idx: usize,
    g: &'a infr_core::graph::Graph,
    bindings: &'a Bindings<'b>,
    r: &'a mut Resident,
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
}

impl<const PROF: bool> infr_core::exec::OpDispatch for MetalDispatch<'_, '_, PROF> {
    fn dispatch(&mut self, idx: usize, op: &Op) -> Result<()> {
        let t0 = PROF.then(std::time::Instant::now);
        if PROF {
            self.r.cur_op = op_name(op);
        }
        let cx = RunCtx {
            idx,
            g: self.g,
            bindings: self.bindings,
            r: self.r,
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
            // Counter mode: seal this op's encoder (the command buffer stays open) so the
            // next op's dispatches land in their own sampled encoder.
            if self.be.active_counter_set().is_some() {
                if let Some(e) = self.r.enc.take() {
                    e.end_encoding();
                }
            }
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
            let name = if self.be.active_counter_set().is_some() {
                self.r.cur_op
            } else {
                op_name(op)
            };
            pr.add_op(name, enc);
            if let Some(gpu) = gpu {
                pr.add_op_gpu(op_name(op), gpu);
            }
        }
        Ok(())
    }
}

fn metal_embed_gather_kern(dt: DType) -> Option<&'static str> {
    match dt {
        DType::F16 => Some("embed_gather_f16"),
        DType::Bf16 => Some("embed_gather_bf16"),
        DType::Q8_0 => Some("embed_gather_q8_0"),
        DType::Q4_0 => Some("embed_gather_q4_0"),
        DType::Q5_0 => Some("embed_gather_q5_0"),
        DType::Q4_1 => Some("embed_gather_q4_1"),
        DType::Q5_1 => Some("embed_gather_q5_1"),
        DType::Mxfp4 => Some("embed_gather_mxfp4"),
        DType::Nvfp4 => Some("embed_gather_nvfp4"),
        DType::Q2_0 => Some("embed_gather_q2_0"),
        DType::Pq2_0 => Some("embed_gather_pq2_0"),
        DType::Tq2_0 => Some("embed_gather_tq2_0"),
        DType::Tq1_0 => Some("embed_gather_tq1_0"),
        DType::Ptq1_0 => Some("embed_gather_ptq1_0"),
        DType::Q1_0 => Some("embed_gather_q1_0"),
        DType::Pq1_0 => Some("embed_gather_pq1_0"),
        DType::Q4K => Some("embed_gather_q4k"),
        DType::Q6K => Some("embed_gather_q6k"),
        DType::Iq4Nl => Some("embed_gather_iq4nl"),
        DType::Iq4Xs => Some("embed_gather_iq4xs"),
        _ => None,
    }
}

/// Expert GEMV kernels `(write, accumulate)` for an expert bank's dtype; `None` sends the
/// `Op::MoeFfn` arm to its host path.
fn moe_expert_kerns(dt: DType) -> Option<(&'static str, &'static str)> {
    match dt {
        DType::Q4K => Some(("linear_q4k_moe", "linear_q4k_moe_acc")),
        DType::Q6K => Some(("linear_q6k_moe", "linear_q6k_moe_acc")),
        _ => None,
    }
}

/// Does the `Op::MoeFfn` arm take its fully on-device path for `op`? The arm and `replay_shape`
/// both ask, so a graph whose MoE falls back to the host, which a tape cannot record, is never
/// admitted for replay. The device path assumes SEPARATE full-width gate/up expert banks and no
/// per-expert down scale (qwen3moe's shape); diffusion-gemma's fused `gate_up_exps` +
/// `ffn_down_exps.scale` always falls to the host path instead of teaching the device kernels a
/// layout they don't expect. The device router GEMV reads `x`, so a router fed from a different
/// activation (`router_x != x`) takes the host path too.
fn moe_ffn_on_device(op: &Op, g: &infr_core::graph::Graph, m: &MetalCfg) -> bool {
    let Op::MoeFfn {
        x,
        router_x,
        gate_exps,
        up_exps,
        down_exps,
        down_scale,
        fused_gate_up,
        ne,
        n_used,
        n_ff_exp,
        ..
    } = *op
    else {
        return false;
    };
    n_used <= 16
        && router_x == x
        && ne % 256 == 0
        && n_ff_exp % 256 == 0
        && !fused_gate_up
        && down_scale.is_none()
        && m.moe
        && [gate_exps, up_exps, down_exps]
            .iter()
            .all(|&t| moe_expert_kerns(g.desc(t).dtype).is_some())
}

/// Simdgroups per threadgroup of the vector attention kernels: head width 256 instantiates at
/// NSG=16 (see the shader), half the threadgroup of the narrower widths.
fn attnvec_nsg(hd: usize) -> usize {
    if hd == 256 {
        16
    } else {
        32
    }
}

/// Threads per threadgroup the `attnvec_*` kernels (and their `attnvec_dyn_*` twins) of head width
/// `hd` need: the pipeline cap they are checked against.
fn attnvec_threads(hd: usize) -> usize {
    attnvec_nsg(hd) * 32
}

/// Stable op label for the profiler.
fn op_name(op: &Op) -> &'static str {
    match op {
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
        Op::Mla { .. } => "Mla",
        Op::LightningIndexer { .. } => "LightningIndexer",
        Op::TopkMask { .. } => "TopkMask",
        Op::HyperConnectMix { .. } => "HyperConnectMix",
        Op::HyperConnectPre { .. } => "HyperConnectPre",
        Op::HyperConnectPost { .. } => "HyperConnectPost",
        Op::CompressPool { .. } => "CompressPool",
        Op::GatedAct { .. } => "GatedAct",
        Op::GatedActFused { .. } => "GatedActFused",
        Op::Add { .. } => "Add",
        Op::AddBias { .. } => "AddBias",
        Op::Scale { .. } => "Scale",
        Op::MulVec { .. } => "MulVec",
        Op::Hadamard { .. } => "Hadamard",
        Op::AttnTemp { .. } => "AttnTemp",
        Op::Softcap { .. } => "Softcap",
        Op::Argmax { .. } => "Argmax",
        Op::ArgmaxProb { .. } => "ArgmaxProb",
        Op::Sample { .. } => "Sample",
        Op::EbSample { .. } => "EbSample",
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
        Op::MoeSharedExpertAdd { .. } => "MoeSharedExpertAdd",
    }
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

        // Decode replay: if this exact (graph shape, bindings) pair was recorded, re-encode the
        // tape and skip the graph walk entirely (see `Tape`). The engine's replay loop re-executes
        // one compiled plan with stable bindings, so after the first recorded token every
        // subsequent token takes this path. The dynamic-pos vector kernel REQUIRES its full
        // 1024-thread threadgroup (same silent-clamp hazard as the split kernels), so recording is
        // gated on its pipeline cap — a capped device (CI paravirtual) keeps the per-token path.
        // Counter profiling is per-op analysis: the tape would replay decode tokens without
        // walking ops (only the RECORDED token would ever be attributed — every per-token op
        // reading would silently be a sample of one), so it is disabled under PROFILE=3.
        if self.replay_capable(g, bindings) {
            let fp = replay_fp(g, bindings);
            if let Some(tape) = self.replay.lock().unwrap().as_ref() {
                if tape.fp == fp {
                    self.replay_tape(tape)?;
                    return Ok(());
                }
            }
            let entries = objc::rc::autoreleasepool(|| self.run_graph(g, bindings, true))?;
            if let Some(entries) = entries {
                *self.replay.lock().unwrap() = Some(Tape { fp, entries });
            }
            return Ok(());
        }
        self.refuse_replay_only(g, bindings)?;

        // Wrap the whole forward in one autorelease pool: the batched command buffers/encoders are
        // retained owned handles, so we drain the pool once per forward instead of once per op.
        objc::rc::autoreleasepool(|| self.run_graph(g, bindings, false).map(|_| ()))
    }

    fn run_graph(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
        record: bool,
    ) -> Result<Option<Vec<TapeEntry>>> {
        // f32 host mirror for every Input/Internal/Output handle (mirrors the CPU interpreter); GPU
        // results stay on-device until a host op or the write-back needs them (see `Loc`/`Resident`).
        // KV caches are written/read in place from their bound buffers (see `direct`).
        let direct = g.in_place_inputs();
        let n = g.tensors.len();
        let mut r = Resident {
            vals: vec![Vec::new(); n],
            dev: vec![None; n],
            loc: vec![Loc::Host; n],
            cb: None,
            enc: None,
            tape: record.then(Vec::new),
            posbuf: None,
            fused: std::collections::HashMap::new(),
            csb: None,
            csb_idx: 0,
            op_samples: Vec::new(),
            cur_op: "",
            dynpos: None,
        };
        // Decode-shaped graph (a rows==1 Attention) with a bound positions buffer: read the
        // CURRENT position off the shared-memory buffer and override the baked pos/kv_len in
        // the position-consuming arms. Single-execute callers bind positions equal to the baked
        // value, so this is the identity for them; the seam's replay loop is where they differ.
        let decode_shaped = g
            .ops
            .iter()
            .any(|op| matches!(op, Op::Attention { rows: 1, .. }));
        if decode_shaped {
            let positions = g.ops.iter().find_map(|op| match op {
                Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
                _ => None,
            });
            if let Some(pid) = positions {
                if let Some(b) = bindings.get(pid) {
                    let buf = metal_buf(b);
                    if buf.len >= 4 {
                        // SAFETY: a shared-storage buffer's contents are CPU-visible and
                        // page-aligned, and this one holds at least the four bytes read.
                        let v = unsafe { *(buf.raw.contents() as *const i32) };
                        if v >= 0 {
                            r.dynpos = Some(v as u32);
                        }
                    }
                }
            }
        }
        let skip = {
            let plan = infr_core::fusion::plan_fusions(g, &fusion_cfg());
            r.fused = plan.linear_add;
            plan.skip
        };
        if record {
            // Recording (`replay_shape` held): the tape must read/write the BOUND buffers, not
            // per-execute host-mirror copies — the engine mutates the bound hidden/positions
            // buffers between replays and reads logits from its bound buffer. So f32 Inputs and
            // Outputs are direct-bound as the tensor's device buffer, and the positions buffer
            // (i32, named by the graph's QkNormRope) is stashed for the dynamic-pos kernels.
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
                    r.dev[i] = Some(Arc::new(buf.raw.clone()));
                    if decl.kind == TensorKind::Input {
                        r.loc[i] = Loc::Device;
                    }
                }
            }
            let positions = g
                .ops
                .iter()
                .find_map(|op| match op {
                    Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => {
                        Some(*positions)
                    }
                    _ => None,
                })
                .expect("replay_shape checked QkNormRope/Rope");
            let buf = bindings
                .get(positions)
                .expect("replay_shape checked bindings");
            r.posbuf = Some(metal_buf(buf).raw.clone());
        }
        // Per-kind working-store setup, classified by the shared `infr_core::exec::Provision` (the
        // cpu interpreter makes the identical calls) — the one Metal-specific arm is the recording
        // case, whose f32 Inputs were direct-BOUND above and so need no host mirror.
        for (id, decl, p) in infr_core::exec::provisions(g) {
            let i = id.0 as usize;
            match p {
                Provision::Zero => r.vals[i] = vec![0f32; decl.desc.numel()],
                Provision::Load if record && decl.desc.dtype == DType::F32 => {}
                Provision::Load => {
                    let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Input"));
                    let bytes = Self::read_tensor(buf, &decl.desc);
                    r.vals[i] = bytes_to_f32(&bytes, decl.desc.dtype)?;
                }
                // A Weight (dequantized at its use site) or an in-place KV Input.
                Provision::Skip => {}
            }
        }

        // The walk (graph order, fused-away indices elided) is the shared `infr_core::exec`
        // skeleton; the per-op body — and the profiling/encoder-sealing that wraps it — stays here,
        // in `MetalDispatch`. `profiling_enabled()` picks the instantiation ONCE, outside the walk,
        // exactly as the two separate loops it replaces did.
        if self.profiling_enabled() {
            infr_core::exec::run_ops(
                &g.ops,
                &skip,
                &mut MetalDispatch::<true> {
                    be: self,
                    g,
                    bindings,
                    r: &mut r,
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
                },
            )?;
        }

        // Write back Outputs (and mutated f32 Inputs, e.g. recurrent state) to their bound buffers;
        // the in-place KV caches are already current. Shared predicate — `infr_core::exec::
        // writes_back`, the same set the cpu backend copies back.
        for id in infr_core::exec::write_back_targets(g) {
            let i = id.0 as usize;
            if let Some(bound) = bindings.get(id) {
                let b = metal_buf(bound);
                // Direct-bound (recording): the GPU already wrote the bound buffer — nothing to
                // copy, the trailing flush below makes it visible.
                if matches!(&r.dev[i], Some(d) if d.contents() == b.raw.contents()) {
                    continue;
                }
                // Pull the value back to the host mirror (flushes the batch if it's still on-device).
                self.ensure_host(&mut r, g, id)?;
                let src: &[u8] = bytemuck::cast_slice(&r.vals[i]);
                // SAFETY: the copy is clamped to both lengths, and `src` is the host mirror,
                // not a view of the buffer it is copied into.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src.as_ptr(),
                        b.raw.contents() as *mut u8,
                        src.len().min(b.len),
                    );
                }
            }
        }
        // Close any trailing batch (an Internal-only tail never pulled to host).
        self.flush(&mut r)?;
        Ok(r.tape.take())
    }

    fn run_op(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        match op {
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
            Op::Hadamard { .. } => self.hadamard(cx, op),
            Op::AttnTemp { .. } => self.attn_temp(cx, op),
            Op::Softcap { .. } => self.softcap(cx, op),
            Op::Sample { .. } => self.sample(cx, op),
            Op::EbSample { .. } => self.eb_sample(cx, op),
            Op::EmbedGather { .. } => self.embed_gather(cx, op),
            Op::Argmax { .. } => self.argmax(cx, op),
            Op::ArgmaxProb { .. } => self.argmax_prob(),
            Op::GatedAct { .. } => self.gated_act(cx, op),
            Op::GatedActFused { .. } => self.gated_act_fused(cx, op),
            Op::WriteKv { .. } => self.write_kv(cx, op),
            Op::Attention { .. } => self.attention(cx, op),
            Op::MoeFfn { .. } => self.moe_ffn(cx, op),
            Op::Conv1dSilu { .. } => self.conv1d_silu(cx, op),
            Op::ShortConv { .. } => self.short_conv(cx, op),
            Op::HeadGate { .. } => self.head_gate(cx, op),
            Op::DeltaNet { .. } => self.deltanet(cx, op),
            Op::Copy { .. } => self.copy(cx, op),
            Op::CopyStrided { .. } => self.copy_strided(cx, op),
            Op::Mla { .. } => self.mla(cx, op),
            Op::LightningIndexer { .. } => self.lightning_indexer(cx, op),
            Op::TopkMask { .. } => self.topk_mask(cx, op),
            Op::HyperConnectMix { .. } => self.hyper_connect_mix(cx, op),
            Op::HyperConnectPre { .. } => self.hyper_connect_pre(cx, op),
            Op::HyperConnectPost { .. } => self.hyper_connect_post(cx, op),
            Op::CompressPool { .. } => self.compress_pool(cx, op),
            Op::GatherRows { .. } => self.gather_rows(cx, op),
            Op::MoeSharedExpertAdd { .. } => self.moe_shared_expert_add(),
            Op::GatherI32 { .. } => self.gather_i32(),
            Op::MoeRoute { .. } => self.moe_route(),
        }
    }
}
