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
mod linear;
mod misc;
mod moe;
mod norm_rope;
mod recurrent;
mod sample;

/// Wait for a committed command buffer, then fail if Metal finished it in the error state.
/// `waitUntilCompleted` returns for a failed buffer as it does for a good one, so without this
/// check a faulted GPU run hands back whatever the buffer happened to leave in memory.
fn wait_checked(cb: &CommandBufferRef) -> Result<()> {
    cb.wait_until_completed();
    if cb.status() != MTLCommandBufferStatus::Error {
        return Ok(());
    }
    use objc::runtime::Object;
    use objc::{msg_send, sel, sel_impl};
    // SAFETY: `error` and `localizedDescription` are plain getters on a finished buffer; both
    // results are checked for null before use, and `UTF8String` is copied out before the
    // autorelease pool the callers hold can drain.
    let why = unsafe {
        let err: *mut Object = msg_send![cb, error];
        if err.is_null() {
            "no error object".to_string()
        } else {
            let desc: *mut Object = msg_send![err, localizedDescription];
            let utf8: *const std::os::raw::c_char = if desc.is_null() {
                std::ptr::null()
            } else {
                msg_send![desc, UTF8String]
            };
            if utf8.is_null() {
                "no description".to_string()
            } else {
                std::ffi::CStr::from_ptr(utf8)
                    .to_string_lossy()
                    .into_owned()
            }
        }
    };
    Err(Error::Backend(format!(
        "metal: command buffer failed: {why}"
    )))
}

/// Every quantization with a native Metal Linear kernel that reads the raw GGUF blocks, as
/// `(dtype, kernel, needs kernels.metal.kquant_native)`. `weight_qui` picks its kernel from here and
/// the working-set refusal in `weight_buf` lists its formats from here, so neither can drift.
const NATIVE_QUANT_KERNELS: &[(DType, &str, bool)] = &[
    (DType::Q4K, "linear_q4k", false),
    (DType::Q5K, "linear_q5k", true),
    (DType::Q2K, "linear_q2k", true),
    (DType::Q3K, "linear_q3k", true),
    (DType::Q6K, "linear_q6k", false),
    (DType::Q8_0, "linear_q8_0", false),
    (DType::Q5_0, "linear_q5_0", false),
    (DType::Q4_0, "linear_q4_0", false),
    (DType::Q5_1, "linear_q5_1", false),
    (DType::Q4_1, "linear_q4_1", false),
    (DType::Mxfp4, "linear_mxfp4", false),
    (DType::Nvfp4, "linear_nvfp4", false),
    (DType::Q2_0, "linear_q2_0", false),
    (DType::Pq2_0, "linear_pq2_0", false),
    (DType::Tq2_0, "linear_tq2_0", false),
    (DType::Tq1_0, "linear_tq1_0", false),
    (DType::Ptq1_0, "linear_ptq1_0", false),
    (DType::Q1_0, "linear_q1_0", false),
    (DType::Pq1_0, "linear_pq1_0", false),
    (DType::Iq4Xs, "linear_iq4xs", false),
    (DType::Iq4Nl, "linear_iq4nl", false),
    (DType::Iq2Xxs, "linear_iq2xxs", false),
    (DType::Iq3Xxs, "linear_iq3xxs", false),
    (DType::Iq3S, "linear_iq3s", false),
    (DType::Iq2S, "linear_iq2s", false),
    (DType::Iq2Xs, "linear_iq2xs", false),
    (DType::Iq1S, "linear_iq1s", false),
    (DType::Iq1M, "linear_iq1m", false),
];

/// The native kernel for `dt`, or `None` when it has none (or its switch, `kquant_native`, is off).
fn native_quant_kernel(dt: DType, kquant_native: bool) -> Option<&'static str> {
    NATIVE_QUANT_KERNELS
        .iter()
        .find(|&&(d, _, gated)| d == dt && (kquant_native || !gated))
        .map(|&(_, kern, _)| kern)
}

/// What a `weight_buf` caller reads the f32 copy for, which decides what its refusal can truthfully
/// say about the cause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CacheUse {
    /// A `Linear` weight that took the dequant-to-f32 fallback instead of a native kernel.
    LinearFallback,
    /// Any other op's weight (norm scale, bias, router, conv, Mla `wk_b`/`wv_b`, ...): those ops
    /// read f32 whatever the dtype, and no switch changes that.
    NonLinear,
}

/// Why `weight_buf` would hold a `dt` tensor at f32, and the natively supported quantizations as
/// context. Pure, so the wording is testable; the working-set check itself needs a device.
fn f32_cache_cause(dt: DType, usage: CacheUse, m: &MetalCfg) -> String {
    let gated = |dt: DType| {
        NATIVE_QUANT_KERNELS
            .iter()
            .any(|&(d, _, gated)| d == dt && gated)
    };
    let float_switch = match dt {
        DType::F16 => Some(("f16_native", m.f16_native)),
        DType::Bf16 => Some(("bf16_native", m.bf16_native)),
        DType::F32 => Some(("f32_native", m.f32_native)),
        _ => None,
    };
    let cause = match (usage, float_switch) {
        (CacheUse::NonLinear, _) => format!(
            "this {dt:?} tensor belongs to an op that reads its weights at f32; there is no \
             native path for it"
        ),
        (CacheUse::LinearFallback, Some((key, false))) => format!(
            "the native {dt:?} Linear kernel is switched off (kernels.metal.{key}=false), so \
             its weights are cached at f32"
        ),
        (CacheUse::LinearFallback, _) if !m.kquant_native && gated(dt) => format!(
            "{dt:?} has a native Metal kernel only with kernels.metal.kquant_native on, and it \
             is off, so its weights are cached at f32"
        ),
        (CacheUse::LinearFallback, Some((_, true))) => {
            format!("a native {dt:?} Linear kernel exists, but this weight took the f32 fallback")
        }
        (CacheUse::LinearFallback, None) if native_quant_kernel(dt, true).is_some() => {
            format!("a native {dt:?} kernel exists, but this weight took the f32 fallback")
        }
        (CacheUse::LinearFallback, None) => {
            format!("{dt:?} has no native Metal kernel, so its weights are cached at f32")
        }
    };
    let native: Vec<String> = NATIVE_QUANT_KERNELS
        .iter()
        .filter(|&&(_, _, gated)| m.kquant_native || !gated)
        .map(|&(d, _, _)| format!("{d:?}"))
        .collect();
    let mut advice = format!("Natively supported quantizations: {}.", native.join(" / "));
    if !m.kquant_native {
        let off: Vec<String> = NATIVE_QUANT_KERNELS
            .iter()
            .filter(|&&(_, _, gated)| gated)
            .map(|&(d, _, _)| format!("{d:?}"))
            .collect();
        advice.push_str(&format!(
            " {} are also native with kernels.metal.kquant_native on.",
            off.join(" / ")
        ));
    }
    format!("{cause}. {advice}")
}

/// A quantized weight in the compact FACTORED device form (`infr_gguf::dequant::Factored`):
/// bit-packed codes (4/6/8-bit, chosen by the format's max code), one `(sc, m)` i16 pair per
/// 16-element block, and one `(d, dmin)` f16 pair per `dblk` elements, so
/// `weight = (d*sc)*code + (dmin*m)` — bit-for-bit the `dequant` reference (same f32 multiplies).
/// Q4_K lands at ~6.1 bpw resident and Q6_K at ~8.1, vs 32 for a dequant-to-f32 weight; decode
/// GEMV is bound on exactly this stream.
pub(crate) struct QuiWeight {
    codes: MtlBuffer,
    scm: MtlBuffer,
    dd: MtlBuffer,
    /// Kernel matching the code packing: `linear_quik4`/`linear_quik6`/`linear_quik8`.
    kern: &'static str,
    /// log2(elements per `(d, dmin)` pair): 5 for legacy 32-element blocks, 8 for K-quants.
    dshift: u32,
}

#[cfg(test)]
#[path = "exec_tests.rs"]
mod tests;

/// Where a tensor's current value lives. GPU ops keep their results on the device and only pay a
/// CPU↔GPU round-trip when a host-side op (or the final write-back) actually needs the bytes.
#[derive(Clone, Copy, PartialEq)]
enum Loc {
    Host,
    Device,
}

/// Per-forward execution state: the host mirror (`vals`), a device buffer per tensor (`dev`), where
/// each tensor currently lives (`loc`), and the open command buffer that batches consecutive GPU ops
/// so they share a single commit + wait instead of one per op. When `tape` is armed, every encoded
/// dispatch is also recorded for decode replay (see [`Tape`]), and `posbuf` carries the bound
/// positions buffer the dynamic-pos kernels read.
struct Resident {
    vals: Vec<Vec<f32>>,
    dev: Vec<Option<Arc<MtlBuffer>>>,
    loc: Vec<Loc>,
    cb: Option<CommandBuffer>,
    enc: Option<ComputeCommandEncoder>,
    tape: Option<Vec<TapeEntry>>,
    posbuf: Option<MtlBuffer>,
    /// Linear→Add residual fusion (see [`fusion_cfg`]): Linear op index → (residual tensor, final
    /// dst). The absorbed `Add`s are in the walk's skip set, which lives with the walk (`run_graph`'s
    /// local, handed to `infr_core::exec::run_ops`) rather than here — only `run_op` reads `fused`.
    fused: std::collections::HashMap<usize, (TensorId, TensorId)>,
    /// GPU-counter sampling state (`prof.metal_device_time=counters`): the timestamp sample buffer, the
    /// next free sample slot, the (op name, start-sample) log for this batch, and the op the
    /// walk is currently encoding (sub-dispatches attribute to their parent op).
    csb: Option<metal::CounterSampleBuffer>,
    csb_idx: u64,
    op_samples: Vec<(&'static str, u64)>,
    cur_op: &'static str,
    /// Host-read override of the graph's baked position (see `run_graph`): the seam's replay
    /// loop re-executes one compiled decode graph (baked pos=0) and only rewrites the bound
    /// positions buffer, so on any decode-shaped graph the position-consuming ops (Attention,
    /// WriteKv) must take the CURRENT position — the tape path reads it on the GPU; this covers
    /// every graph the tape can't (MoE, gemma shapes, hd without a dyn instantiation).
    dynpos: Option<u32>,
}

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
/// the `match Op::` and every Metal decision inside it stay in `run_op`.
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

/// One recorded dispatch: everything `encode_tg` needs to re-encode it verbatim. The buffer clones
/// are retains, so the tape keeps every transient (intermediate activations, cached weights) alive
/// across replays — replaying reuses the exact buffers the recording ran on.
pub(crate) struct TapeEntry {
    pso: Pso,
    bufs: Vec<MtlBuffer>,
    /// Per-buffer byte offset for `set_buffer` (parallel to `bufs`; all zero except the
    /// fused-QKV weight slices — see the Linear arm's `w_off`).
    offs: Vec<u64>,
    /// Bitmask over `bufs`: which buffers this dispatch WRITES. Replay runs a CONCURRENT
    /// encoder and derives the exact barrier placement from these (see `replay_tape`); sites
    /// that don't annotate record `u32::MAX` — treated as writing everything, i.e. serialized.
    wmask: u32,
    params: Vec<u8>,
    threads: usize,
    tg: usize,
}

/// A recorded decode forward for the seam's record-once replay (`Capabilities::decode_replay`):
/// the engine compiles the decode graph once (baked pos=0), binds everything once, and re-executes
/// the same plan per token after uploading the new embedding + position. Metal command buffers are
/// single-use, so "replay" here is re-encoding this flat dispatch list — no graph walk, no host
/// mirror, no transient allocation, no routing. Ops whose behavior depends on the position use
/// DYNAMIC-POS kernels that read the bound positions buffer (`attnvec_dyn_*`, `writekv_dyn_f16`;
/// RoPE already reads it), so the recorded params stay valid for every token.
pub(crate) struct Tape {
    /// Fingerprint of (op discriminants, tensor count, bound buffers): a tape is replayed only for
    /// a graph with the identical op sequence over the identical bindings. Baked pos /
    /// kv_len MAY differ across tokens — the dynamic-pos kernels ignore them by construction.
    fp: u64,
    entries: Vec<TapeEntry>,
}

/// Fingerprint the (graph shape, bindings) pair for tape matching. Op kind + tensor count pins the
/// graph structure; the bound buffers' allocation uids pin the weights/caches/IO. Two graphs that
/// agree on all of that and pass [`replay_shape`] differ at most in baked positions, which replay
/// reads dynamically. Uids, not addresses: a freed buffer's address is handed to the next
/// allocation, which would match a tape that still binds the old buffer (see `idcache`).
fn replay_fp(g: &infr_core::graph::Graph, bindings: &Bindings) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    };
    mix(g.tensors.len() as u64);
    for op in &g.ops {
        mix(op_name(op).as_ptr() as u64);
    }
    for i in 0..g.tensors.len() {
        if let Some(b) = bindings.get(TensorId(i as u32)) {
            mix(metal_buf(b).uid);
        }
    }
    h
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

/// Classify the GPU-resident decode tail ops that may appear on an otherwise replayable graph.
/// `None` leaves the op to the main replay-shape match; `Some(false)` is an explicit rejection.
fn replay_gpu_decode_op_supported(op: &Op, g: &infr_core::graph::Graph) -> Option<bool> {
    match op {
        Op::Argmax { rows, .. } => Some(*rows == 1),
        Op::Sample { .. } => Some(true),
        Op::EmbedGather { table, rows, .. } => {
            Some(*rows == 1 && metal_embed_gather_kern(g.desc(*table).dtype).is_some())
        }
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

/// Does the `Op::MoeFfn` arm take its fully on-device path for `op`? The arm and [`replay_shape`]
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

/// Is this graph the decode shape the replay tape supports? Every op must be one the recorder
/// handles fully on-device, attention must be the rows=1 f16 shape with a dynamic-pos kernel
/// instantiation (hd 64/128/256), and a QkNormRope must exist to name the positions buffer.
///
/// `m` is the backend's [`MetalCfg`]: the Conv1dSilu/DeltaNet gates mirror their arms'
/// `cfg.deltanet` (`INFR_METAL_NODELTA`) and the MoeFfn gate mirrors `cfg.moe`
/// (`INFR_METAL_NOMOE`) — each key is read BOTH ways with one meaning.
fn replay_shape(g: &infr_core::graph::Graph, bindings: &Bindings, m: &MetalCfg) -> bool {
    use infr_core::graph::TensorKind;
    // The graph's own opt-out (DiffusionGemma), which the Vulkan adapter honours too.
    if g.no_decode_replay {
        return false;
    }
    let mut has_rope = false;
    let mut has_attn = false;
    for op in &g.ops {
        if let Some(supported) = replay_gpu_decode_op_supported(op, g) {
            if !supported {
                return false;
            }
            continue;
        }
        match op {
            Op::RmsNorm { .. }
            | Op::Linear { .. }
            | Op::GatedAct { .. }
            | Op::GatedActFused { .. }
            | Op::Add { .. }
            // Qwen2 q/k/v bias: pos-independent elementwise over a bound weight — replay-safe.
            | Op::AddBias { .. } => {}
            Op::QkNormRope { .. } => has_rope = true,
            // Plain llama-family Rope must NOT tape. The `rope_f32` shader reads a `device const
            // float* pos` buffer (buffer(1)); the arm binds it via `ensure_device`, a FRESH f32
            // buffer widened from the host mirror at record time — so a recorded tape freezes
            // token-0's angle while the seam rewrites the LIVE i32 positions buffer between
            // replays. QkNormRope reads the bound i32 buffer directly and stays replay-valid, but
            // plain Rope has no i32 `rope_f32` variant to bind the live buffer to (adding one is a
            // new, GPU-unverifiable shader). So exclude Rope from replay and keep such graphs
            // (llama-family plain Rope + f16 KV) on the correct per-token walk.
            Op::Rope { .. } => return false,
            // The arm computes on the host, which a tape cannot record: a recorded graph would
            // replay without the op.
            Op::RmsNormAdd { .. } => return false,
            // qwen35 (Qwen3-Next) decode ops: all pos-independent, on-device, recurrent state
            // updated in the BOUND buffer — tape-safe when the arm's device gate holds (the
            // host fallbacks can't tape, so the gates mirror the arms').
            // HeadGate (LFM3) is pos-independent elementwise and always on the device.
            Op::QkNorm { .. }
            | Op::GatedRmsNorm { .. }
            | Op::Scale { .. }
            | Op::Copy { .. }
            | Op::CopyStrided { .. }
            | Op::HeadGate { .. } => {}
            // LFM's ShortConv takes the same device gate as Conv1dSilu.
            Op::Conv1dSilu { state, kernel, .. } | Op::ShortConv { state, kernel, .. } => {
                if *kernel > 8
                    || !m.deltanet
                    || bindings.get(*state).is_none()
                {
                    return false;
                }
            }
            Op::DeltaNet {
                state,
                head_k,
                head_v,
                ..
            } => {
                if policy::deltanet_kpl_index(*head_k as usize).is_none()
                    || !(head_v.is_multiple_of(4) && *head_v <= 1024)
                    || !m.deltanet
                    || bindings.get(*state).is_none()
                {
                    return false;
                }
            }
            // MoE decode tapes only when the arm takes the fully-on-device path (the gate the
            // MoeFfn arm asks too, `moe_ffn_on_device`): dtypes with expert kernels, in-bounds
            // shapes, separate gate/up banks, no down scale, escape hatch off. The host fallback computes on the CPU per token — a tape can't
            // represent it.
            Op::MoeFfn { .. } => {
                if !moe_ffn_on_device(op, g, m) {
                    return false;
                }
            }
            Op::WriteKv { cache, .. } => {
                if !matches!(
                    g.desc(*cache).dtype,
                    DType::F16 | DType::Q8_0 | DType::Q4_0 | DType::Iq4Nl
                ) {
                    return false;
                }
            }
            // MLA has no params-driven twin, and the lightning indexer bakes its causal bound from
            // the `pos` param at encode time — a replayed tape would select keys for the position
            // it was recorded at. The attention temperature bakes its position the same way.
            Op::Mla { .. } | Op::LightningIndexer { .. } | Op::AttnTemp { .. } => return false,
            Op::Attention {
                rows,
                head_dim,
                k_cache,
                v_cache,
                ..
            } => {
                has_attn = true;
                let (kdt, vdt) = (g.desc(*k_cache).dtype, g.desc(*v_cache).dtype);
                // Only a COUPLED pair has a native-read dyn kernel, so require k == v for EVERY
                // format (q8/f32 are coupled by the runner's clamp anyway; f16/f16 is the
                // default). Checking K alone admitted the reachable MIXED K=f16 + V=q4_0/iq4_nl
                // pair (prepass formats compose per-side — the recommended high-K + quant-V
                // shape), and the tape's f16 dyn kernel would read the quantized V cache as
                // half — corrupt decode under replay. Mixed pairs keep the static prepass path.
                let native = kdt == vdt
                    && matches!(
                        kdt,
                        DType::F16 | DType::Q8_0 | DType::Q4_0 | DType::Iq4Nl
                    );
                if *rows != 1 || !matches!(*head_dim, 64 | 128 | 256) || !native {
                    return false;
                }
            }
            _ => return false,
        }
    }
    // Every non-in-place tensor the recording direct-binds must actually be bound.
    for (i, decl) in g.tensors.iter().enumerate() {
        let needs_binding = matches!(decl.kind, TensorKind::Input | TensorKind::Output);
        if needs_binding && bindings.get(TensorId(i as u32)).is_none() {
            return false;
        }
    }
    has_rope && has_attn
}

/// Dynamic-pos vector attention kernel for a KV cache dtype (`replay_shape` admitted it): the
/// name feeds both the recording route and the pipeline-cap check, so they can never disagree.
fn dyn_attnvec_kern(dt: DType, hd: usize) -> &'static str {
    match (dt, hd) {
        (DType::Q8_0, 64) => "attnvec_dyn_q8kv_hd64",
        (DType::Q8_0, 256) => "attnvec_dyn_q8kv_hd256",
        (DType::Q8_0, _) => "attnvec_dyn_q8kv_hd128",
        (DType::Q4_0, 64) => "attnvec_dyn_q4_0kv_hd64",
        (DType::Q4_0, 256) => "attnvec_dyn_q4_0kv_hd256",
        (DType::Q4_0, _) => "attnvec_dyn_q4_0kv_hd128",
        (DType::Iq4Nl, 64) => "attnvec_dyn_iq4nlkv_hd64",
        (DType::Iq4Nl, 256) => "attnvec_dyn_iq4nlkv_hd256",
        (DType::Iq4Nl, _) => "attnvec_dyn_iq4nlkv_hd128",
        (_, 64) => "attnvec_dyn_f16kv_hd64",
        (_, 256) => "attnvec_dyn_f16kv_hd256",
        _ => "attnvec_dyn_f16kv_hd128",
    }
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

/// Reinterpret raw buffer bytes as `f32` per `dtype` (dequantizing quant/f16/bf16, widening integer
/// tensors). The host-side "read a tensor's value", matching `infr-cpu`'s `bytes_to_f32`.
fn bytes_to_f32(bytes: &[u8], dtype: DType) -> Vec<f32> {
    // Decoded per element, never cast: a weight slice of the GGUF mapping is only as aligned as the
    // file's `general.alignment`, which may be below 4.
    match dtype {
        DType::I32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c) as f32)
            .collect(),
        DType::U32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c) as f32)
            .collect(),
        // F32 / F16 / Bf16 / quants: the shared host dequant.
        other => dequant_block(other, bytes).expect("metal backend: host dequant"),
    }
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
    // ---- small device-buffer helpers (StorageModeShared = CPU-visible on Apple Silicon) ----

    /// A device buffer initialized from an f32 host slice.
    fn f32_buf(&self, data: &[f32]) -> Result<MtlBuffer> {
        let buf = new_shared_buffer(&self.device, data.len().max(1) * 4)?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents() as *mut f32, data.len());
        }
        Ok(buf)
    }

    /// A zeroed device buffer of `n` f32s.
    fn zeros_buf(&self, n: usize) -> Result<MtlBuffer> {
        let bytes = n
            .max(1)
            .checked_mul(4)
            .ok_or_else(|| crate::be(format!("zeros_buf: {n} f32s overflows usize bytes")))?;
        let buf = new_shared_buffer(&self.device, bytes)?;
        // MTLBuffer contents are not guaranteed zeroed by Metal; fulfill the zero-init contract.
        unsafe { std::ptr::write_bytes(buf.contents() as *mut u8, 0u8, bytes) };
        Ok(buf)
    }

    /// A reusable op-scratch buffer of at least `n` f32s (see `MetalBackend::scratch`): the tag's
    /// pooled buffer, replaced by a larger one when it is too small. Keyed on the tag alone, not
    /// the size, so a size that changes per call (the KV dequant prepass grows with `kv_len`)
    /// reuses one buffer instead of pooling one per size for the backend's life. Contents are
    /// whatever the last user left: every caller overwrites the elements it reads.
    fn scratch_buf(&self, n: usize, tag: u8) -> Result<Arc<MtlBuffer>> {
        let mut pool = self.scratch.lock().unwrap();
        let have = pool.get(&tag).map(|(cap, _)| *cap);
        let max = self.device.max_buffer_length() as usize / 4;
        if let Some(cap) = policy::scratch_capacity(have, n, max) {
            pool.insert(tag, (cap, Arc::new(self.zeros_buf(cap)?)));
        }
        Ok(pool[&tag].1.clone())
    }

    /// Read `n` f32s out of a device buffer.
    fn read_f32(buf: &MtlBuffer, n: usize) -> Vec<f32> {
        let mut out = vec![0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.contents() as *const f32, out.as_mut_ptr(), n);
        }
        out
    }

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

    /// Encode one kernel dispatch and block until it completes (correctness-first: every op is its
    /// own command buffer, so ops run strictly in graph order with no manual barriers). `data_bufs`
    /// bind to buffer indices `0..k`; `params` (packed scalars) binds at index `k`.
    fn dispatch(
        &self,
        pso: &Pso,
        data_bufs: &[&MtlBuffer],
        params: &[u8],
        threads: usize,
    ) -> Result<()> {
        if threads == 0 {
            return Ok(());
        }
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            let enc = cb.new_compute_command_encoder();
            self.note_dispatch(pso, DispatchVia::Encode);
            enc.set_compute_pipeline_state(pso);
            for (i, b) in data_bufs.iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), 0);
            }
            if !params.is_empty() {
                enc.set_bytes(
                    data_bufs.len() as u64,
                    params.len() as u64,
                    params.as_ptr() as *const c_void,
                );
            }
            let tg = (pso.max_total_threads_per_threadgroup() as usize).min(threads.max(1)) as u64;
            enc.dispatch_threads(MTLSize::new(threads as u64, 1, 1), MTLSize::new(tg, 1, 1));
            enc.end_encoding();
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            let waited = wait_checked(cb);
            if let Some(t0) = t0 {
                // Wall time of one op's commit + GPU schedule + wait barrier.
                self.prof.lock().unwrap().add_dispatch(t0.elapsed());
            }
            waited
        })
    }

    /// Encode one kernel into the batch's shared command buffer (lazily opened) WITHOUT committing.
    /// Metal's automatic hazard tracking inserts the needed barriers between kernels that touch the
    /// same buffers, so the batch runs in graph order inside a single CPU↔GPU round-trip.
    fn encode(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        params: &[u8],
        threads: usize,
    ) {
        // Auto threadgroup: as wide as the pipeline allows (good for the big elementwise grids).
        self.encode_tg(r, pso, bufs, params, threads, 0);
    }

    /// `encode` with a write mask — see `encode_tg_w`.
    fn encode_w(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        wmask: u32,
        params: &[u8],
        threads: usize,
    ) {
        self.encode_tg_w(r, pso, bufs, wmask, params, threads, 0);
    }

    /// As `encode`, but with an explicit threadgroup width (`tg`; 0 = auto). The simdgroup-GEMV
    /// kernels pass 32 (one simdgroup per threadgroup) so a matvec launches `out_f` threadgroups
    /// instead of a handful of wide ones — far more threadgroups for the GPU's cores to interleave,
    /// which hides the memory latency the tiny per-output dot would otherwise stall on.
    fn encode_tg(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        params: &[u8],
        threads: usize,
        tg: usize,
    ) {
        // No write annotation: recorded as writes-everything, so replay serializes around it.
        self.encode_tg_w(r, pso, bufs, u32::MAX, params, threads, tg);
    }

    /// `encode_tg` with an explicit WRITE mask (bit i = `bufs[i]` is written by the dispatch).
    /// The mask only matters on the decode replay tape, where it drives exact barrier placement
    /// under the concurrent encoder — un-annotated dispatches replay serialized.
    #[allow(clippy::too_many_arguments)]
    fn encode_tg_w(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[&MtlBuffer],
        wmask: u32,
        params: &[u8],
        threads: usize,
        tg: usize,
    ) {
        let with_offs: Vec<(&MtlBuffer, u64)> = bufs.iter().map(|b| (*b, 0)).collect();
        self.encode_tg_off(r, pso, &with_offs, wmask, params, threads, tg);
    }

    /// As `encode_tg_w`, but each buffer binds at a byte offset — the fused-QKV Linear slices
    /// bind the shared concatenated weight at each projection's row offset (`Op::Linear.w_off`).
    #[allow(clippy::too_many_arguments)]
    fn encode_tg_off(
        &self,
        r: &mut Resident,
        pso: &Pso,
        bufs: &[(&MtlBuffer, u64)],
        wmask: u32,
        params: &[u8],
        threads: usize,
        tg: usize,
    ) {
        if threads == 0 {
            return;
        }
        if r.enc.is_none() {
            if r.cb.is_none() {
                r.cb = Some(self.queue.new_command_buffer().to_owned());
            }
            let cb = r.cb.as_ref().unwrap();
            // Counter profiling: every encoder carries a stage-boundary timestamp pair, so each
            // op's GPU time is measured IN CONTEXT (the batch still commits once). The walk ends
            // the encoder between ops; everything an op encodes lands in its encoder(s).
            r.enc = Some(if let Some(set) = self.active_counter_set() {
                const CSB_CAP: u64 = 4096;
                if r.csb.is_none() {
                    let d = metal::CounterSampleBufferDescriptor::new();
                    d.set_counter_set(set);
                    d.set_sample_count(CSB_CAP);
                    d.set_storage_mode(metal::MTLStorageMode::Shared);
                    r.csb = self
                        .device
                        .new_counter_sample_buffer_with_descriptor(&d)
                        .ok();
                }
                match r.csb.as_ref() {
                    Some(csb) if r.csb_idx + 2 <= CSB_CAP => {
                        let desc = metal::ComputePassDescriptor::new();
                        let att = desc.sample_buffer_attachments().object_at(0).unwrap();
                        att.set_sample_buffer(csb);
                        att.set_start_of_encoder_sample_index(r.csb_idx);
                        att.set_end_of_encoder_sample_index(r.csb_idx + 1);
                        r.op_samples.push((r.cur_op, r.csb_idx));
                        r.csb_idx += 2;
                        cb.compute_command_encoder_with_descriptor(desc).to_owned()
                    }
                    _ => cb.new_compute_command_encoder().to_owned(),
                }
            } else {
                cb.new_compute_command_encoder().to_owned()
            });
        }
        let enc = r.enc.as_ref().unwrap();
        self.note_dispatch(pso, DispatchVia::Encode);
        enc.set_compute_pipeline_state(pso);
        for (i, (b, off)) in bufs.iter().enumerate() {
            enc.set_buffer(i as u64, Some(b), *off);
        }
        if !params.is_empty() {
            enc.set_bytes(
                bufs.len() as u64,
                params.len() as u64,
                params.as_ptr() as *const c_void,
            );
        }
        let cap = pso.max_total_threads_per_threadgroup() as usize;
        let tgw = if tg == 0 { cap } else { tg.min(cap) }.min(threads.max(1)) as u64;
        enc.dispatch_threads(MTLSize::new(threads as u64, 1, 1), MTLSize::new(tgw, 1, 1));
        if let Some(tape) = r.tape.as_mut() {
            tape.push(TapeEntry {
                pso: pso.clone(),
                bufs: bufs.iter().map(|(b, _)| (*b).clone()).collect(),
                offs: bufs.iter().map(|(_, off)| *off).collect(),
                wmask,
                params: params.to_vec(),
                threads,
                tg,
            });
        }
    }

    fn encode_tape(&self, cb: &metal::CommandBufferRef, tape: &Tape) {
        // CONCURRENT dispatch: with the serial type every dispatch implicitly orders after the
        // previous one. Explicit barriers below preserve only the actual RAW/WAW/WAR hazards.
        let enc = cb.compute_command_encoder_with_dispatch_type(metal::MTLDispatchType::Concurrent);
        let mut written: Vec<*const c_void> = Vec::with_capacity(8);
        let mut read: Vec<*const c_void> = Vec::with_capacity(24);
        let mut touched: Vec<&MtlBuffer> = Vec::with_capacity(32);
        for e in &tape.entries {
            let is_w = |i: usize| e.wmask & (1u32 << i.min(31)) != 0;
            let hazard = e.bufs.iter().enumerate().any(|(i, b)| {
                let p = b.as_ptr() as *const c_void;
                written.contains(&p) || (is_w(i) && read.contains(&p))
            });
            if hazard {
                let refs: Vec<&metal::ResourceRef> = touched
                    .iter()
                    .map(|b| b.as_ref() as &metal::ResourceRef)
                    .collect();
                enc.memory_barrier_with_resources(&refs);
                written.clear();
                read.clear();
                touched.clear();
            }
            for (i, b) in e.bufs.iter().enumerate() {
                let p = b.as_ptr() as *const c_void;
                if is_w(i) {
                    written.push(p);
                } else {
                    read.push(p);
                }
                if !touched.iter().any(|t| t.as_ptr() as *const c_void == p) {
                    touched.push(b);
                }
            }
            self.note_dispatch(&e.pso, DispatchVia::Replay);
            enc.set_compute_pipeline_state(&e.pso);
            for (i, b) in e.bufs.iter().enumerate() {
                enc.set_buffer(i as u64, Some(b), e.offs[i]);
            }
            if !e.params.is_empty() {
                enc.set_bytes(
                    e.bufs.len() as u64,
                    e.params.len() as u64,
                    e.params.as_ptr() as *const c_void,
                );
            }
            let cap = e.pso.max_total_threads_per_threadgroup() as usize;
            let tg = if e.tg == 0 { cap } else { e.tg.min(cap) }.min(e.threads.max(1)) as u64;
            enc.dispatch_threads(MTLSize::new(e.threads as u64, 1, 1), MTLSize::new(tg, 1, 1));
        }
        enc.end_encoding();
    }

    /// Re-encode a recorded tape: one command buffer, the flat dispatch list, commit + wait.
    /// This IS the per-token decode cost on the replay path — no graph walk, no host mirror,
    /// no allocation.
    fn replay_tape(&self, tape: &Tape) -> Result<()> {
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            self.encode_tape(cb, tape);
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            let waited = wait_checked(cb);
            if let Some(t0) = t0 {
                let mut pr = self.prof.lock().unwrap();
                pr.add_dispatch(t0.elapsed());
                pr.add_forward();
            }
            waited
        })?;
        self.note_flush_replay(1);
        Ok(())
    }

    /// Under `prof.metal_device_time=flush` a replayed token is never walked op by op, so the
    /// per-op device rows describe the one recorded token; tell the profiler (`counters` mode
    /// disables the tape instead).
    fn note_flush_replay(&self, replays: u64) {
        if self.flush_per_op {
            infr_core::prof::note_untimed_replay(&self.cfg().prof, replays);
        }
    }

    /// Close the open batch: end encoding, commit, and wait. A no-op if nothing is buffered.
    fn flush(&self, r: &mut Resident) -> Result<()> {
        if let Some(enc) = r.enc.take() {
            enc.end_encoding();
        }
        if let Some(cb) = r.cb.take() {
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            // A failed buffer is reported after the counter state below is reset, so the next
            // batch does not resolve this one's samples; its samples are not read, as the
            // buffer's timestamps are not trustworthy.
            let waited = wait_checked(&cb);
            if let Some(t0) = t0 {
                self.prof.lock().unwrap().add_dispatch(t0.elapsed());
            }
            // Counter mode: the batch is done — resolve this batch's stage-boundary timestamp
            // pairs and attribute per op. The samples are GPU-clock ticks, not wall time:
            // calibrate ticks→ns by bracketing the wait with two CPU/GPU timestamp
            // correlations (sampleTimestamps) and using their ratio.
            if r.csb_idx > 0 {
                if let Some(csb) = r.csb.as_ref().filter(|_| waited.is_ok()) {
                    let (mut cpu1, mut gpu1) = (0u64, 0u64);
                    self.device.sample_timestamps(&mut cpu1, &mut gpu1);
                    let ns_per_tick = {
                        // one correlation before this resolve and the one cached from init
                        let (c0, g0) = self.ts_base;
                        if gpu1 > g0 && cpu1 > c0 {
                            (cpu1 - c0) as f64 / (gpu1 - g0) as f64
                        } else {
                            1.0
                        }
                    };
                    let ts = Self::resolve_counters(csb, r.csb_idx);
                    if self.cfg.prof.metal_debug {
                        tracing::info!(
                            "ns_per_tick={ns_per_tick:.4} first samples: {:?}",
                            &ts[..8.min(ts.len())]
                        );
                    }
                    let mut pr = self.prof.lock().unwrap();
                    for &(name, i) in &r.op_samples {
                        if i as usize + 1 >= ts.len() {
                            break;
                        }
                        let (a, b) = (ts[i as usize], ts[i as usize + 1]);
                        if b > a && a != u64::MAX && b != u64::MAX {
                            let ns = ((b - a) as f64 * ns_per_tick) as u64;
                            pr.add_op_gpu(name, std::time::Duration::from_nanos(ns));
                        }
                    }
                }
                r.csb_idx = 0;
                r.op_samples.clear();
            }
            return waited;
        }
        Ok(())
    }

    /// Ensure a tensor's value is a device buffer (uploading from the host mirror if needed), and
    /// return it. Tensors already produced on-device are returned as-is — no round-trip.
    fn ensure_device(&self, r: &mut Resident, id: TensorId) -> Result<Arc<MtlBuffer>> {
        let i = id.0 as usize;
        if r.dev[i].is_none() || r.loc[i] == Loc::Host {
            r.dev[i] = Some(Arc::new(self.f32_buf(&r.vals[i])?));
            r.loc[i] = Loc::Device;
        }
        Ok(r.dev[i].clone().unwrap())
    }

    /// Get (or allocate) the persistent device output buffer for a tensor, sized for `n` f32s.
    fn dev_dst(&self, r: &mut Resident, id: TensorId, n: usize) -> Result<Arc<MtlBuffer>> {
        let i = id.0 as usize;
        let big_enough = matches!(&r.dev[i], Some(b) if b.length() as usize >= n * 4);
        if !big_enough {
            r.dev[i] = Some(Arc::new(self.zeros_buf(n)?));
        }
        Ok(r.dev[i].clone().unwrap())
    }

    /// Ensure a tensor's value is in the host mirror `vals`, flushing the batch and downloading from
    /// the device if the latest value lives there. This is the only place a GPU→host stall happens.
    fn ensure_host(
        &self,
        r: &mut Resident,
        g: &infr_core::graph::Graph,
        id: TensorId,
    ) -> Result<()> {
        let i = id.0 as usize;
        if r.loc[i] == Loc::Device {
            self.flush(r)?;
            let n = g.desc(id).numel();
            r.vals[i] = Self::read_f32(r.dev[i].as_ref().unwrap(), n);
            r.loc[i] = Loc::Host;
        }
        Ok(())
    }

    fn replay_capable(&self, g: &infr_core::graph::Graph, bindings: &Bindings) -> bool {
        self.replay_blocker(g, bindings).is_none()
    }

    /// Why [`Self::replay_capable`] refuses `g` over `bindings`, or `None` when the executor
    /// records and replays the tape for it.
    fn replay_blocker(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Option<&'static str> {
        if self.active_counter_set().is_some() {
            return Some("GPU-counter profiling is on, which disables the tape");
        }
        if !replay_shape(g, bindings, self.metal()) {
            return Some("the graph is not a shape the replay tape records (see `replay_shape`)");
        }
        let Some((kern, need)) = g.ops.iter().find_map(|op| match op {
            Op::Attention {
                head_dim: hd @ (64 | 128 | 256),
                k_cache,
                ..
            } => Some((
                dyn_attnvec_kern(g.desc(*k_cache).dtype, *hd as usize),
                attnvec_threads(*hd as usize) as u64,
            )),
            _ => None,
        }) else {
            return Some("no attention with a dynamic-position kernel instantiation");
        };
        let fits = self
            .pipelines
            .get(kern)
            .map(|pl| pl.max_total_threads_per_threadgroup() >= need)
            .unwrap_or(false);
        (!fits).then_some(
            "this device's dynamic-position attention pipeline allows fewer threads per \
             threadgroup than the kernel needs",
        )
    }

    /// Does the STATIC walk of `g` over `bindings` decode the position the bound positions
    /// buffer names? The graph-only half is `policy::static_walk_live_positions`; the walk also
    /// needs the positions buffer it reads the live position from to be bound (`run_graph`'s
    /// `dynpos`).
    fn static_walk_live(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> std::result::Result<(), &'static str> {
        let positions = policy::static_walk_live_positions(g)?;
        match bindings.get(positions) {
            Some(b) if metal_buf(b).len >= 4 => Ok(()),
            _ => Err("the positions buffer the walk reads the live position from is not bound"),
        }
    }

    /// `Backend::decode_replay_ready`: `plan`, executed once per token over `bindings` with the
    /// bound positions advanced, decodes each position correctly — by the tape
    /// ([`Self::replay_capable`]) or by a static walk that takes every position from live state
    /// ([`Self::static_walk_live`]).
    pub(crate) fn plan_replays(&self, plan: &dyn Plan, bindings: &Bindings) -> bool {
        plan.as_any()
            .downcast_ref::<infr_core::backend::GraphPlan>()
            .is_some_and(|p| {
                self.replay_capable(&p.graph, bindings)
                    || self.static_walk_live(&p.graph, bindings).is_ok()
            })
    }

    /// The error for a graph built for record-once decode replay (`Graph::replay_only`) that
    /// neither the tape nor a live-position static walk decodes correctly: walking it would
    /// decode at the positions baked into it. `Ok` for every other graph. The same predicate as
    /// [`Self::plan_replays`], so a caller that asked never gets here.
    fn refuse_replay_only(&self, g: &infr_core::graph::Graph, bindings: &Bindings) -> Result<()> {
        if !g.replay_only {
            return Ok(());
        }
        let Err(walk) = self.static_walk_live(g, bindings) else {
            return Ok(());
        };
        let tape = self
            .replay_blocker(g, bindings)
            .unwrap_or("the tape was not recorded");
        Err(Error::Backend(format!(
            "metal backend: refusing to walk a graph built for record-once decode replay \
             (Graph::replay_only), which would decode at its baked positions: the tape does not \
             apply ({tape}) and the static walk does not take every position live ({walk})"
        )))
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

    pub(crate) fn execute_graph_chain(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
        n: usize,
    ) -> Result<Option<Vec<u32>>> {
        if n == 0 || n > 64 || self.active_counter_set().is_some() {
            return Ok(None);
        }
        let Some(g) = plan
            .as_any()
            .downcast_ref::<infr_core::backend::GraphPlan>()
            .map(|p| &p.graph)
        else {
            return Ok(None);
        };
        if !self.replay_capable(g, bindings) {
            // Declining would hand the caller back to `execute_graph`, which refuses the same
            // graph; say why here, where the caller asked for the replay.
            self.refuse_replay_only(g, bindings)?;
            return Ok(None);
        }
        let positions = g.ops.iter().find_map(|op| match op {
            Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
            _ => None,
        });
        let feed = g.ops.iter().find_map(|op| match op {
            Op::EmbedGather { ids, .. } => Some(*ids),
            _ => None,
        });
        let sampled = g
            .ops
            .iter()
            .find_map(|op| match op {
                Op::Sample { dst, .. } => Some(*dst),
                _ => None,
            })
            .or_else(|| {
                g.ops.iter().find_map(|op| match op {
                    Op::Argmax { dst, .. } => Some(*dst),
                    _ => None,
                })
            });
        let (Some(positions), Some(feed), Some(sampled)) = (positions, feed, sampled) else {
            return Ok(None);
        };
        let (Some(pos_buf), Some(feed_buf), Some(sampled_buf)) = (
            bindings.get(positions),
            bindings.get(feed),
            bindings.get(sampled),
        ) else {
            return Ok(None);
        };
        let pos_buf = metal_buf(pos_buf);
        let feed_buf = metal_buf(feed_buf);
        let sampled_buf = metal_buf(sampled_buf);
        if feed_buf.raw.as_ptr() != sampled_buf.raw.as_ptr() {
            return Ok(None);
        }

        // Allocated before any step runs, so the only way out after one has run is with its id.
        let result = new_shared_buffer(&self.device, n * std::mem::size_of::<u32>())?;
        let fp = replay_fp(g, bindings);
        let mut ids = Vec::with_capacity(n);
        let tape_ready = self
            .replay
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|t| t.fp == fp);
        if !tape_ready {
            // This runs a step. From here on a decline would make the caller feed the same
            // position again, advancing a recurrent state twice, so a missing tape returns the
            // one id instead (see `Backend::execute_chain`).
            self.execute_graph(plan, bindings)?;
            ids.push(unsafe { *(sampled_buf.raw.contents() as *const u32) });
            let recorded = self
                .replay
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|t| t.fp == fp);
            if !recorded {
                return Ok(Some(ids));
            }
        }

        let remaining = n - ids.len();
        if remaining == 0 {
            return Ok(Some(ids));
        }
        let advance = self.pipelines.get("advance_position_i32")?;
        let guard = self.replay.lock().unwrap();
        let tape = guard.as_ref().expect("chain checked recorded tape");
        objc::rc::autoreleasepool(|| {
            let cb = self.queue.new_command_buffer();
            for i in 0..remaining {
                if !ids.is_empty() || i > 0 {
                    let enc = cb.new_compute_command_encoder();
                    self.note_dispatch(&advance, DispatchVia::Encode);
                    enc.set_compute_pipeline_state(&advance);
                    enc.set_buffer(0, Some(&pos_buf.raw), 0);
                    enc.dispatch_threads(MTLSize::new(1, 1, 1), MTLSize::new(1, 1, 1));
                    enc.end_encoding();
                }
                self.encode_tape(cb, tape);
                let blit = cb.new_blit_command_encoder();
                blit.copy_from_buffer(&sampled_buf.raw, 0, &result, (i * 4) as u64, 4);
                blit.end_encoding();
            }
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            let waited = wait_checked(cb);
            if let Some(t0) = t0 {
                let mut pr = self.prof.lock().unwrap();
                pr.add_dispatch(t0.elapsed());
                pr.add_forward();
            }
            waited
        })?;
        self.note_flush_replay(remaining as u64);
        let chained = unsafe {
            std::slice::from_raw_parts(result.contents() as *const u32, remaining).to_vec()
        };
        ids.extend(chained);
        Ok(Some(ids))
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
            r.posbuf = Some(metal_buf(bindings.get(positions).unwrap()).raw.clone());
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
                    let bytes = Self::read_bytes(buf);
                    r.vals[i] = bytes_to_f32(&bytes, decl.desc.dtype);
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
            if bindings.get(id).is_some() {
                let b = metal_buf(bindings.get(id).unwrap());
                // Direct-bound (recording): the GPU already wrote the bound buffer — nothing to
                // copy, the trailing flush below makes it visible.
                if matches!(&r.dev[i], Some(d) if d.contents() == b.raw.contents()) {
                    continue;
                }
                // Pull the value back to the host mirror (flushes the batch if it's still on-device).
                self.ensure_host(&mut r, g, id)?;
                let src: &[u8] = bytemuck::cast_slice(&r.vals[i]);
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

    /// Fetch a dequantized weight as a device f32 buffer, cached by bound-buffer address.
    ///
    /// GUARDED against silent OOM corruption: this cache stores the weight at 4 bytes/element,
    /// ballooning a quant tensor 4-8x. A Linear reaches it only for an F16/BF16/F32 weight whose
    /// native float kernel is switched off (`kernels.metal.{f16,bf16,f32}_native`; quantized
    /// Linear weights go through `weight_qui`, which falls back to the compact factored form).
    /// The non-Linear weights (norm scales, biases, ...) always come here. That can push a model
    /// that FITS in its stored form past the GPU working set, and Metal shared-storage
    /// allocation doesn't fail there: it silently corrupts under pressure (observed: a 4B
    /// IQ4_XS ballooned to 16 GB on a 12.9 GB working set and generated garbage with no error).
    /// Exceeding the budget is now a hard error naming the cause (`usage`).
    fn weight_buf(
        &self,
        id: TensorId,
        usage: CacheUse,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Result<Arc<MtlBuffer>> {
        let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Weight"));
        // Key on the UNDERLYING MTLBuffer, not the wrapper: the runner rebuilds its bindings map
        // per prefill graph, so wrapper addresses change every forward and a wrapper-keyed cache
        // re-repacks each one — hundreds of ms per forward on a factored-format checkpoint. The
        // MTLBuffer lives as long as the uploaded weight, so it is stable across forwards.
        //
        // But its `contents()` POINTER is only the slot, never the identity — Metal re-hands a
        // released buffer's address to the next allocation, and this cache does not retain the
        // weight it dequantized from, so nothing keeps that address occupied. `buf.id()` carries
        // the allocation's uid alongside, and a hit is served only when it matches; see `idcache`.
        let key = buf.id();
        if let Some(w) = self.weight_cache.lock().unwrap().get(key) {
            return Ok(w.clone());
        }
        let dt = g.desc(id).dtype;
        let want = (g.desc(id).numel() * 4) as u64;
        let used = self.device.current_allocated_size();
        let budget = self.device.recommended_max_working_set_size();
        if budget > 0 && used + want > budget {
            let cause = f32_cache_cause(dt, usage, self.metal());
            return Err(Error::Backend(format!(
                "dequant-cached f32 weight would exceed the GPU working set: \
                 {:.2} GiB allocated + {:.2} GiB for this {dt:?} tensor > {:.2} GiB budget. \
                 {cause} The total no longer fits, and proceeding would corrupt silently. \
                 Use a smaller quantization or run this checkpoint on the CPU backend \
                 (INFR_DEV=cpu).",
                used as f64 / (1u64 << 30) as f64,
                want as f64 / (1u64 << 30) as f64,
                budget as f64 / (1u64 << 30) as f64,
            )));
        }
        let bytes = Self::read_bytes(buf);
        let f = bytes_to_f32(&bytes, dt);
        let w = Arc::new(self.f32_buf(&f)?);
        self.weight_cache.lock().unwrap().insert(key, w.clone());
        Ok(w)
    }

    /// A device buffer initialized from a raw byte slice.
    fn bytes_buf(&self, data: &[u8]) -> Result<MtlBuffer> {
        let buf = new_shared_buffer(&self.device, data.len().max(1))?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), buf.contents() as *mut u8, data.len());
        }
        Ok(buf)
    }

    /// Build (or fetch from cache) a quantized weight in on-device form. Q4_K and Q6_K — the
    /// formats real checkpoints ship — have NATIVE kernels that decode the raw GGUF block bytes,
    /// so the bound weight buffer is used as-is: no host repack, no extra residency, and the
    /// weight stream stays at the format's true size (~4.5 / ~6.6 bpw vs the factored form's
    /// ~6.1 / ~8.1). Everything else goes through the factored form (`dequant_factored`), codes
    /// bit-packed to the narrowest width the format's max code fits. Decode GEMV is bound on the
    /// weight byte stream, so every bit shaved here is throughput.
    fn weight_qui(
        &self,
        id: TensorId,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Result<Arc<QuiWeight>> {
        let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Weight"));
        // Identity of the underlying buffer — see `weight_buf` for why neither the wrapper address
        // nor the MTLBuffer's `contents()` pointer will do. (The native-kernel arm below happens to
        // retain the weight's MTLBuffer in `QuiWeight::codes`, which pins its address for as long
        // as the entry lives; the factored `linear_quik*` arm copies the bytes out and retains
        // nothing, so that arm has the same exposure as `weight_buf`.)
        let key = buf.id();
        if let Some(w) = self.qui_cache.lock().unwrap().get(key) {
            return Ok(w.clone());
        }
        // INFR_METAL_NO_KQUANT_NATIVE routes the non-Q4_K/Q6_K K-quants (Q5_K/Q2_K/Q3_K) back
        // through the factored quik path (A/B + escape hatch). Q5_K reuses Q4_K's cheap 6-bit scale
        // extraction; Q2_K is affine (per-16 4-bit scale+min) and Q3_K is signed (per-16 6-bit
        // aux-shuffled scale + hmask high bit) — all decode the raw GGUF block so the narrower
        // stream (2.5 / 3.44 bpw) is what the decode GEMV is bound on, no host repack.
        let kq_native = self.metal().kquant_native;
        let native_kern = native_quant_kernel(g.desc(id).dtype, kq_native);
        if let Some(kern) = native_kern {
            // The kernel never reads scm/dd for native formats; bind tiny dummies.
            let w = Arc::new(QuiWeight {
                codes: buf.raw.clone(),
                scm: self.zeros_buf(1)?,
                dd: self.zeros_buf(1)?,
                kern,
                dshift: 0,
            });
            self.qui_cache.lock().unwrap().insert(key, w.clone());
            return Ok(w);
        }
        let bytes = Self::read_bytes(buf);
        let f = infr_gguf::dequant::dequant_factored(g.desc(id).dtype, &bytes)
            .expect("infr-metal: dequant_factored on an unsupported (non-affine) dtype");
        let maxcode = f.codes.iter().copied().max().unwrap_or(0);
        let (kern, codes_bytes): (&'static str, Vec<u8>) = if maxcode < 16 {
            // two codes per byte, low nibble first
            (
                "linear_quik4",
                f.codes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|p| p[0] | (p[1] << 4))
                    .collect(),
            )
        } else if maxcode < 64 {
            // four codes per three bytes, LSB-first 6-bit stream
            (
                "linear_quik6",
                f.codes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .flat_map(|c| {
                        [
                            c[0] | (c[1] << 6),
                            (c[1] >> 2) | (c[2] << 4),
                            (c[2] >> 4) | (c[3] << 2),
                        ]
                    })
                    .collect(),
            )
        } else {
            ("linear_quik8", f.codes)
        };
        let w = Arc::new(QuiWeight {
            codes: self.bytes_buf(&codes_bytes)?,
            scm: self.bytes_buf(bytemuck::cast_slice(&f.scm))?,
            dd: self.bytes_buf(bytemuck::cast_slice(
                &f.dd.iter().map(|h| h.to_bits()).collect::<Vec<u16>>(),
            ))?,
            kern,
            dshift: f.dblk.trailing_zeros(),
        });
        self.qui_cache.lock().unwrap().insert(key, w.clone());
        Ok(w)
    }

    fn read_bytes(buf: &crate::MetalBuffer) -> Vec<u8> {
        let mut v = vec![0u8; buf.len];
        unsafe {
            std::ptr::copy_nonoverlapping(buf.raw.contents() as *const u8, v.as_mut_ptr(), v.len());
        }
        v
    }

    /// Resolve a counter-sample range to raw u64 timestamps. metal-rs 0.33's
    /// `resolve_counter_range` computes its copy size from an EMPTY vec (0 bytes) and then
    /// `set_len`s over uninitialized memory — this reads the returned NSData directly.
    #[allow(unexpected_cfgs)]
    fn resolve_counters(csb: &metal::CounterSampleBufferRef, len: u64) -> Vec<u64> {
        use objc::{msg_send, sel, sel_impl};
        unsafe {
            let range = metal::NSRange {
                location: 0,
                length: len,
            };
            let data: *mut objc::runtime::Object = msg_send![csb, resolveCounterRange: range];
            if data.is_null() {
                return Vec::new();
            }
            let bytes: *const u8 = msg_send![data, bytes];
            let nbytes: usize = msg_send![data, length];
            let n = (nbytes / 8).min(len as usize);
            if n == 0 || bytes.is_null() {
                return Vec::new();
            }
            let mut out = vec![0u64; n];
            std::ptr::copy_nonoverlapping(bytes, out.as_mut_ptr() as *mut u8, n * 8);
            out
        }
    }

    /// Read `len` bytes at `off` from a buffer's (unified-memory) contents.
    fn read_bytes_range(buf: &crate::MetalBuffer, off: usize, len: usize) -> Vec<u8> {
        let mut v = vec![0u8; len];
        unsafe {
            std::ptr::copy_nonoverlapping(
                (buf.raw.contents() as *const u8).add(off),
                v.as_mut_ptr(),
                len,
            );
        }
        v
    }

    /// Dequantize a bound weight to host f32 (small weights: norm/conv/router-adjacent gains).
    fn weight_host(
        &self,
        id: TensorId,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Vec<f32> {
        let buf = metal_buf(bindings.get(id).expect("metal backend: unbound Weight"));
        bytes_to_f32(&Self::read_bytes(buf), g.desc(id).dtype)
    }

    /// Single-row matmul on the GPU: `out[out_f] = x[in_f] · Wᵀ`, W row-major [out_f, in_f] f32.
    fn gpu_matvec(&self, x: &[f32], w: &[f32], in_f: usize, out_f: usize) -> Result<Vec<f32>> {
        let bx = self.f32_buf(x)?;
        let bw = self.f32_buf(w)?;
        let bd = self.zeros_buf(out_f)?;
        let pso = self.pipelines.get("linear_f32")?;
        let mut p = 1u32.to_ne_bytes().to_vec(); // m = 1
        p.extend_from_slice(&(in_f as u32).to_ne_bytes());
        p.extend_from_slice(&(out_f as u32).to_ne_bytes());
        self.dispatch(&pso, &[&bx, &bw, &bd], &p, out_f * 32)?; // 32 lanes/output — see linear_f32
        Ok(Self::read_f32(&bd, out_f))
    }

    fn run_op(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx {
            idx,
            g,
            bindings,
            r,
        } = cx;
        match *op {
            Op::RmsNorm { .. } => self.rmsnorm(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::RmsNormAdd { .. } => self.rmsnorm_add(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::LayerNorm { .. } => self.layernorm(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Softmax { .. } => self.softmax(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::QkNorm { .. } => self.qk_norm(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::GatedRmsNorm { .. } => self.gated_rmsnorm(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Linear { .. } => self.linear(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Rope { .. } => self.rope(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::QkNormRope { .. } => self.qk_norm_rope(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Add { .. } => self.add(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::AddBias { .. } => self.add_bias(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Scale { .. } => self.scale(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::MulVec { .. } => self.mul_vec(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Hadamard { .. } => self.hadamard(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::AttnTemp { .. } => self.attn_temp(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Softcap { .. } => self.softcap(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Sample { .. } => self.sample(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::EmbedGather { .. } => self.embed_gather(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Argmax { .. } => self.argmax(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::ArgmaxProb { .. } => self.argmax_prob()?,
            Op::GatedAct { .. } => self.gated_act(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::GatedActFused { .. } => self.gated_act_fused(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::WriteKv { .. } => self.write_kv(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Attention { .. } => self.attention(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::MoeFfn { .. } => self.moe_ffn(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Conv1dSilu { .. } => self.conv1d_silu(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::ShortConv { .. } => self.short_conv(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::HeadGate { .. } => self.head_gate(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::DeltaNet { .. } => self.deltanet(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Copy { .. } => self.copy(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::CopyStrided { .. } => self.copy_strided(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::Mla { .. } => self.mla(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::LightningIndexer { .. } => self.lightning_indexer(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::TopkMask { .. } => self.topk_mask(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::HyperConnectMix { .. } => self.hyper_connect_mix(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::HyperConnectPre { .. } => self.hyper_connect_pre(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::HyperConnectPost { .. } => self.hyper_connect_post(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::CompressPool { .. } => self.compress_pool(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::GatherRows { .. } => self.gather_rows(
                RunCtx {
                    idx,
                    g,
                    bindings,
                    r,
                },
                op,
            )?,
            Op::MoeSharedExpertAdd { .. } => self.moe_shared_expert_add()?,
            Op::GatherI32 { .. } => self.gather_i32()?,
            Op::MoeRoute { .. } => self.moe_route()?,
        }
        Ok(())
    }
}
