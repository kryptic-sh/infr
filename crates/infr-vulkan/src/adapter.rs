//! Vulkan adapter for the agnostic `infr_core::Backend` seam: lower a `Graph` of composite ops onto
//! the existing fused Recorder kernels, recorded into one command buffer. Mirrors the CPU
//! interpreter (`infr-llama::seam`) op-for-op, but executes on the GPU — so the SAME model
//! `Graph` runs on either backend. Built incrementally; ops not yet mapped return an error.

use crate::linear::native_dense_supported;
use crate::op_tap::ForwardTap;
use crate::recorder::{Recorder, FLASH_KV_TILE, NONFA_KV_TILE, STORAGE_OFFSET_ALIGN};
use crate::segmenter::{InFlight, SegmentLimits};
use crate::{be, VulkanBackend};
use infr_core::backend::{Bindings, Buffer, BufferUsage, Plan};
use infr_core::error::{Error, Result};
use infr_core::graph::{Activation, AttnMask, Graph, Op, TensorKind};
use infr_core::precision::Part;
use infr_core::shutdown::shutdown_requested;
use infr_core::{Backend, TensorId};
use std::collections::HashMap;
use std::sync::Mutex;

use crate::recorder::RecordedCmd;

mod choose;
mod exec;
mod exl3_linear;
mod linear_route;
mod lower;
mod paged_moe;
mod paged_stream;
mod replay;
#[cfg(test)]
#[path = "adapter/adapter_tests.rs"]
mod tests;

use choose::*;
pub use choose::{
    mrow_int8_prefill_dtypes, ATTN_MAX_CHUNKS, ATTN_MROWS_CHUNK, ATTN_PARTIAL_MAX_CHUNK, ATTN_SPLIT,
};
#[cfg(test)]
use exec::*;
pub use exec::{decode_replay_ready, execute, execute_chain};
use linear_route::*;
#[cfg(test)]
use lower::attention::ATTN_KV_MAX_HD;
#[cfg(test)]
use lower::attention_mla::{MLA_MAX_KEY_LEN, MLA_MAX_KV_LORA_RANK};
#[cfg(test)]
use lower::norm_rope::QK_NORM_ROPE_MAX_HD;
#[cfg(test)]
use lower::recurrent::{DN_MAX_KD, DN_PREP_KSTEP};
use paged_moe::*;
use paged_stream::*;
use replay::*;

/// Vulkan-specific compiled plan. Carries the cloned graph (like the old `GraphPlan`) plus, for an
/// eligible single-token decode graph, a lazily-built record-once replay (see [`DecodeReplay`]). An
/// ineligible graph (prefill batch, gemma/E2B/MoE/qwen35 decode, …) re-records every `execute` — the
/// unchanged static path.
pub struct VkDecodePlan {
    pub graph: Graph,
    /// True iff the graph is a qwen3-style decode the params-driven `_dyn` kernels can replay (see
    /// [`decode_eligible`]). Computed once at compile time.
    eligible: bool,
    /// Built on the first eligible `execute` and replayed on every one after (interior mutability so
    /// `execute` can stay `&dyn Plan`). `None` until then; always `None` for an ineligible graph.
    replay: Mutex<Option<DecodeReplay>>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VkDecodePlan {
    fn boxed(be_: &VulkanBackend, graph: &Graph) -> Box<dyn Plan> {
        Box::new(Self {
            graph: graph.clone(),
            eligible: decode_eligible(be_, graph),
            replay: Mutex::new(None),
        })
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Plan for VkDecodePlan {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// A recorded, replayable decode command buffer plus the persistent buffers its descriptor sets
/// reference. The recording reads `pos`/`kv_len` from `params` (the `_dyn` kernels) and the
/// `attn_kv_dyn` dispatch is fixed regardless of `kv_len`, so ONE recording stays valid across
/// the whole decode — only `params` (and the runner's per-token embedding/position uploads) change.
struct DecodeReplay {
    /// Persistent `Internal` scratch (activations), allocated ONCE. The recorded descriptor sets bind
    /// these, so re-allocating per token would leave the recording pointing at freed buffers.
    scratch: Vec<Option<Box<dyn Buffer>>>,
    /// `[pos, kv_len]` (u32×2) SSBO the `_dyn` kernels read. When `self_advancing`, a
    /// `params_advance` dispatch recorded FIRST increments it on the device every replay
    /// (initialized to `[pos0-1, pos0]` at record time) — the adapter never touches it again.
    params: Box<dyn Buffer>,
    /// The recording starts with the device-side params increment; `execute` skips the host
    /// `read_pos0` + params upload. INFR_GPU_POS=0 at record time forces the old host path.
    self_advancing: bool,
    /// Chained-decode id ring (64 × u32, host-visible): the recording's trailing `id_log`
    /// dispatch writes `ring[pos & 63] = sampled id` each iteration; `execute_chain` reads the
    /// whole chunk back in one go. `Some` only when the graph ends in Argmax/Sample AND
    /// `self_advancing`.
    ring: Option<Box<dyn Buffer>>,
    /// The `positions` Input tensor — `execute` downloads element 0 to learn `pos` for `params`.
    positions: TensorId,
    recorded: RecordedCmd,
    /// Every tensor the recording took from `bindings`, with the buffer it was bound to then. The
    /// recorded descriptors still point at those buffers, so a replay with any of them rebound is
    /// not replayed: the recording is dropped and rebuilt against the new bindings.
    bound: Vec<(TensorId, BoundId)>,
    /// The dense streaming session's placement epoch the recording's streamed weight addresses were
    /// read at ([`StreamedSlots::epoch`]); `None` when no weight streams. A replay checks it first
    /// (see [`current_replay`]).
    epoch: Option<u64>,
    /// The `WeightAliases::revision` this recording resolved its expert banks at (plan 14, slice
    /// D). An alias install after it replaced a buffer its descriptors baked, so the tape is
    /// replayable only while the map still admits this revision (see `replays`); `0` for every
    /// run that never promotes a layer.
    aliases_rev: u64,
    /// The decode attention group decisions the tape was recorded with (the lowering call inside
    /// the recorder's `attn_decode_replay_kernel` records them), so `execute` can record the tape
    /// again when the live depth moves a layer into another band of
    /// `attn_split.decode_gqa_heads`'s ladder.
    gqa: Vec<crate::kernels::DecodeGqa>,
    /// The op tap's copies this tape makes, when a test tapped the thread that recorded it.
    tap: Option<ForwardTap>,
    /// Transient GEMM/attention scratch the recording references. Empty for an eligible decode (all
    /// ops are GEMV/silu/dyn kernels with no transient), held anyway so a stray one can't dangle.
    _transient: Vec<Box<dyn Buffer>>,
    /// The positions the recording may decode to ([`replay_depth`]), checked before each run.
    depth: usize,
}

/// Whether `graph` is a forward. The one-op `Op::EbSample` graph is not: it reduces what a forward
/// left behind. So it ends no pager forward, feeds the submit splitter nothing and is not counted
/// by the VRAM log.
fn is_forward(graph: &Graph) -> bool {
    !matches!(graph.ops.as_slice(), [Op::EbSample { .. }])
}

/// [`is_forward`] of a compiled plan's graph; a plan of another backend counts as a forward.
pub fn plan_is_forward(plan: &dyn Plan) -> bool {
    plan.as_any()
        .downcast_ref::<VkDecodePlan>()
        .is_none_or(|p| is_forward(&p.graph))
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn compile(be_: &VulkanBackend, graph: &Graph) -> Result<Box<dyn Plan>> {
    infr_core::graph::check_norm_weights_f32(graph)
        .and_then(|()| infr_core::graph::check_freq_factors(graph))
        .map_err(|e| be(format!("vulkan adapter: {e}")))?;
    exl3_linear::check_rotated(graph)?;
    exl3_linear::provision_scratch(be_, graph)?;
    // Eligibility (record-once replay vs per-execute static recording) is a pure function of the
    // graph shape and the backend's `kernels.vulkan.replay`, so decide it here, once. `execute`
    // builds the replay lazily on first run.
    Ok(VkDecodePlan::boxed(be_, graph))
}

/// Record-once replay applies to a single-token decode graph the `_dyn` kernels cover: every
/// `Attention` is `rows==1` with a replayable KV dtype (f16, or coupled Q8_0); RoPE rides on
/// `QkNormRope` or an f16-out standalone `Rope` (no ff there). SWA windows/scale/Softcap/MoeFfn/
/// QkNorm and the qwen35 recurrent ops (`Conv1dSilu`/`DeltaNet`) are all replay-safe. Anything
/// else (prefill batches, dequant-prepass KV dtypes, f32 in-place Rope) falls back to the static
/// per-execute path.
/// Standard-GGUF-block low-bit KV quants that ride the dequant→f16 prepass path (not native reads).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn is_kv_quant(dt: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(dt, Q4_0 | Q4_1 | Q5_0 | Q5_1 | Iq4Nl)
}

/// Dense non-f16 KV caches (f32/bf16): stored via a cast-store, read via a cast→f16 prepass.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn is_kv_dense_alt(dt: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(dt, F32 | Bf16)
}

/// TurboQuant KV caches (WHT-rotated): quantizing WriteKv + dequant→f16 prepass.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn is_turbo(dt: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(dt, Turbo2 | Turbo3 | Turbo4)
}

/// Any KV cache dtype that rides the dequant/cast → f16 prepass (not f16 or native-Q8).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn is_kv_prepass(dt: infr_core::DType) -> bool {
    is_kv_quant(dt) || is_kv_dense_alt(dt) || is_turbo(dt)
}

/// `Op::MoeFfn` small-m fast-path threshold: at or below this many rows (tokens in one forward),
/// use the per-active-expert id-indexed GEMV path instead of the batched whole-bank-streaming GEMM
/// (see the two paths' docs in `lower::moe::moe_ffn` and `lower::moe::small_m`).
///
/// Measured on Qwen3-30B-A3B-Q4_K_M / RDNA3 (7900 XTX), forcing each path via `INFR_MOE_SMALL_M`
/// (`=64` / `=0`) at `-d 4096` so both sides run the SAME row count (small path t/s vs batched
/// path t/s):
///
/// | rows (`-p`) |    small |  batched | small path wins by |
/// |------------:|---------:|---------:|--------------------|
/// |           2 |  114.4   |   72.7   | +57%                |
/// |           4 |  158.1   |  125.0   | +26%                |
/// |           8 |  224.4   |  189.6   | +18%                |
/// |          16 |  275.8   |  286.3   | -4% (batched ahead) |
/// |          32 |  326.0   |  414.0   | -21% (batched ahead)|
/// |          64 |  438.8   |  839.4   | -48% (batched ahead)|
///
/// The crossover sits between rows=8 and rows=16 (batched amortizes its per-active-expert weight
/// read across more of the ~n_used·rows assignments sharing an expert as rows grows; the small
/// path re-reads a shared expert's weight once per occurrence, so it degrades faster). `8` sits
/// right at the edge of the small path's win region with headroom to spare.
///
/// The threshold is the `moe.small_m` tuning parameter, whose range
/// stops at 64: the small path's GEMV dispatches one workgroup PER (row, slot, out-column) with no
/// row-tile batching, so at the seam's normal prefill chunk size (`INFR_UBATCH`, 1024 rows by
/// default) an UNBOUNDED value turns every prefill chunk into a multi-second single dispatch — this
/// isn't just slow, it trips the amdgpu ring watchdog and device-losts the whole process
/// (reproduced: `INFR_MOE_SMALL_M=100000` on a 1024-row chunk hangs the GPU; see the chunking
/// comment in `seam/runner/prefill.rs` for the same failure class with an unchunked prefill). A
/// value past 64 is refused.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn moe_small_m_threshold(be_: &VulkanBackend) -> usize {
    be_.tuning().moe_small_m
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn decode_eligible(be_: &VulkanBackend, graph: &Graph) -> bool {
    decode_refusal(be_, graph).is_none()
}

/// Why [`decode_eligible`] refuses a graph. Built on every ineligible compile (each prefill chunk,
/// each per-token compile of a model that cannot replay), so it holds only `Copy` data; the text is
/// formatted only for the error a replay-only graph gets (`Graph::replay_only`).
#[derive(Clone, Copy, Debug)]
enum DecodeRefusal {
    NoReplayKnob,
    GraphOptOut,
    StandaloneF16WriteKv {
        op: usize,
    },
    NoDynKernel {
        op: usize,
        kind: &'static str,
    },
    AttentionShape {
        op: usize,
        rows: u32,
        head_dim: u32,
    },
    AttentionSinksOrBias {
        op: usize,
    },
    MixedKvLen {
        op: usize,
        kv_len: u32,
        prev: u32,
    },
    KvDtype {
        op: usize,
        k: infr_core::DType,
        v: infr_core::DType,
    },
    F32Rope {
        op: usize,
    },
    NotADecode,
}

impl std::fmt::Display for DecodeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::NoReplayKnob => f.write_str("kernels.vulkan.replay is off (INFR_SEAM_REPLAY=0)"),
            Self::GraphOptOut => f.write_str("the graph opted out (Graph::no_decode_replay)"),
            Self::StandaloneF16WriteKv { op } => {
                write!(
                    f,
                    "op {op} (WriteKv): a standalone f16 K write has no dyn kernel"
                )
            }
            Self::NoDynKernel { op, kind } => write!(f, "op {op} ({kind}): no dyn kernel"),
            Self::AttentionShape { op, rows, head_dim } => write!(
                f,
                "op {op} (Attention): rows {rows} / head_dim {head_dim} is not a replayable \
                 decode shape"
            ),
            Self::AttentionSinksOrBias { op } => {
                write!(
                    f,
                    "op {op} (Attention): sinks / key_bias / comp have no dyn kernel"
                )
            }
            Self::MixedKvLen { op, kv_len, prev } => write!(
                f,
                "op {op} (Attention): kv_len {kv_len} differs from an earlier attention's {prev}, \
                 so this is not a single-token decode"
            ),
            Self::KvDtype { op, k, v } => {
                write!(
                    f,
                    "op {op} (Attention): KV cache {k:?}/{v:?} has no dyn kernel"
                )
            }
            Self::F32Rope { op } => {
                write!(f, "op {op} (Rope): only the f16-out rope has a dyn kernel")
            }
            Self::NotADecode => {
                f.write_str("not a single-token decode: it needs a rope op and an attention op")
            }
        }
    }
}

/// Why [`decode_eligible`] refuses `graph`, or `None` when it replays.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn decode_refusal(be_: &VulkanBackend, graph: &Graph) -> Option<DecodeRefusal> {
    // `kernels.vulkan.replay = false` (`INFR_SEAM_REPLAY=0`) forces the static per-execute path
    // (INFR_PROF_OPS timestamps work there; the replay path can't report them). The llama
    // runner reads the same field.
    if !be_.cfg().kernels.vulkan.replay {
        return Some(DecodeRefusal::NoReplayKnob);
    }
    graph_decode_refusal(graph)
}

/// Why `graph` itself could not replay, whatever the configuration says: [`decode_refusal`] less
/// `replay = false`. `None` for a single-token decode the replay lowering serves, which
/// `execute_static` then lowers the same way when it runs one.
fn graph_decode_refusal(graph: &Graph) -> Option<DecodeRefusal> {
    // Producer opt-out (see `Graph::no_decode_replay`): the replay tape's `_dyn` kernels are only
    // reassociation-equivalent to the static recording, and some consumers (DiffusionGemma's
    // entropy-bound denoise, which chaotically amplifies a 1-ULP KV delta on the prefill frontier
    // row into different committed text) need the static path's exact arithmetic every execute.
    if graph.no_decode_replay {
        return Some(DecodeRefusal::GraphOptOut);
    }
    let mut has_rope = false;
    let mut has_attn = false;
    // Record-once replay drives ALL pos-dependent ops (QkNormRope/WriteKv/Attention) from ONE shared
    // `params` position (a single-token decode: every layer sits at the same absolute position). A
    // graph whose attention ops sit at DIFFERENT positions (e.g. the MTP self-chaining draft, which
    // unrolls n_steps single-token forwards at consecutive positions p, p+1, … into one graph) is
    // NOT a single-token decode — replaying it would collapse every step onto the same KV row + RoPE
    // angle + kv_len. Force those onto the static per-op-position path.
    let mut attn_kv_len: Option<u32> = None;
    for (i, op) in graph.ops.iter().enumerate() {
        match op {
            // An f16 K row reaches an f16 cache under replay only through the kv_write fusion
            // (`infr_core::fusion`'s `plan_kv_write`: the rope op RIGHT BEFORE the WriteKv writes
            // the cache itself); a standalone f16→f16 WriteKv has no dyn kernel. llama4 writes its
            // K that way on both of its layer kinds — L2-normed after the rope, or the raw cast on
            // a NoPE layer — and so does any other family's NoPE layer (smollm3), so such a graph
            // stays static.
            Op::WriteKv { src, cache, .. }
                if matches!(graph.desc(*src).dtype, infr_core::DType::F16)
                    && matches!(graph.desc(*cache).dtype, infr_core::DType::F16) =>
            {
                let fused = i.checked_sub(1).is_some_and(|j| {
                    matches!(&graph.ops[j],
                        Op::Rope { dst, .. } | Op::QkNormRope { dst, .. }
                            if dst == src
                                && matches!(graph.tensors[src.0 as usize].kind, TensorKind::Internal))
                });
                if !fused {
                    return Some(DecodeRefusal::StandaloneF16WriteKv { op: i });
                }
            }
            // MLA attention (DeepSeek V2/V3) uses its own non-standard kernel — not eligible for
            // the split-K record-once replay pipeline. Nor is the V3.2 lightning indexer, which
            // bakes its causal bound from the `pos` push constant at record time (there is no
            // params-driven `_dyn` twin), so a replayed tape would select keys for the position it
            // was recorded at.
            Op::Mla { .. } => {
                return Some(DecodeRefusal::NoDynKernel { op: i, kind: "Mla" });
            }
            Op::LightningIndexer { .. } => {
                return Some(DecodeRefusal::NoDynKernel {
                    op: i,
                    kind: "LightningIndexer",
                });
            }
            // The attention temperature's factor depends on the position baked into the op at
            // record time; a replayed tape would scale every later token by the recorded one.
            Op::AttnTemp { .. } => {
                return Some(DecodeRefusal::NoDynKernel {
                    op: i,
                    kind: "AttnTemp",
                });
            }
            // Any mask (SWA windows ride push constants + the window-aware prologue) and any
            // scale (gemma4 uses 1.0) — both are baked per-layer into the recorded dispatch.
            // hd%4 ≤ 512 keeps every layer on the self-chunking split path or the scalar
            // fallback, both of which take scale/window.
            Op::Attention {
                rows,
                head_dim,
                k_cache,
                v_cache,
                kv_len,
                sinks,
                key_bias,
                comp,
                ..
            } => {
                has_attn = true;
                if *rows != 1 || *head_dim % 4 != 0 || *head_dim > 512 {
                    return Some(DecodeRefusal::AttentionShape {
                        op: i,
                        rows: *rows,
                        head_dim: *head_dim,
                    });
                }
                // Attention sinks, key_bias and the compressed segment have ONE kernel family
                // (`attn_kv.comp`'s -DSINKS/-DBIAS/-DCOMP static builds) and no
                // params-driven `_dyn` twin, so a replayed tape would run the split-K family that
                // knows none of them. Force static.
                if sinks.is_some() || key_bias.is_some() || comp.is_some() {
                    return Some(DecodeRefusal::AttentionSinksOrBias { op: i });
                }
                // Multi-position graph (see the comment above `attn_kv_len`): different kv_len across
                // attention ops ⟹ not a single-token decode ⟹ ineligible for record-once replay.
                match attn_kv_len {
                    Some(prev) if prev != *kv_len => {
                        return Some(DecodeRefusal::MixedKvLen {
                            op: i,
                            kv_len: *kv_len,
                            prev,
                        });
                    }
                    _ => attn_kv_len = Some(*kv_len),
                }
                // A COUPLED Q8_0 KV cache (K==V==Q8) replays: store_q8_dyn writes the row at
                // params' pos and the planar-Q8 dyn attention kernels (attn_kv_dyn_q8 /
                // attn_partial_dynac_q8) read it. (The historic "store_q8_dyn mis-decodes under
                // replay" was actually the Attention lowering passing the ROW capacity where the
                // Q8 kernels expect the ELEMENT capacity `cap` — the planar scales-region base —
                // see the `cap_rows` fix at the Dynamic Attention branch.) A DECOUPLED Q8 side
                // still forces static: the dyn kernels' q8 variant dequants BOTH sides, and the
                // per-side mixed read only exists on the static attn_partial/attn_kv path.
                // The dequant→f16 prepass dtypes (low-bit block quants, f32/bf16, turbo) force
                // static too — their WriteKv/prepass have no dyn kernels.
                let (kdt, vdt) = (graph.desc(*k_cache).dtype, graph.desc(*v_cache).dtype);
                let k_q8 = matches!(kdt, infr_core::DType::Q8_0);
                let v_q8 = matches!(vdt, infr_core::DType::Q8_0);
                if k_q8 != v_q8 || is_kv_prepass(kdt) || is_kv_prepass(vdt) {
                    return Some(DecodeRefusal::KvDtype {
                        op: i,
                        k: kdt,
                        v: vdt,
                    });
                }
            }
            // freq_factors (gemma4 proportional RoPE) binds via qk_norm_rope_dyn_ff.
            Op::QkNormRope { .. } => has_rope = true,
            // Standalone llama Rope replays via rope_f16_dyn (rope_f16_dyn_ff with freq_factors)
            // — needs the f16-out builder shape (the f32 in-place form has no dyn kernel).
            Op::Rope { dst, .. } => {
                if !matches!(graph.desc(*dst).dtype, infr_core::DType::F16) {
                    return Some(DecodeRefusal::F32Rope { op: i });
                }
                has_rope = true;
            }
            // MoeFfn is REPLAY-SAFE: router GEMV + GPU-side top-k + id-indexed expert GEMVs are
            // all push-constant/pos-independent, and its scratch is plan-held. QkNorm (gemma4
            // V-norm) and Softcap are pos-independent elementwise — replay-safe as recorded.
            // Conv1dSilu/DeltaNet (qwen35 recurrent state) are replay-safe too: decode (rows==1)
            // takes the sequential kernels, which are pure in-place RMW of the PERSISTENT state
            // bindings (kbufs/vbufs, stable across the decode loop) with no pos push constant —
            // the recorded tape re-reads the live state every replay, and the tape's leading
            // global barrier orders iteration i's state write before i+1's read under replay_n.
            // GatedRmsNorm (qwen35 DeltaNet z-gate) is pos-independent elementwise like QkNorm —
            // same replay-safety argument. ShortConv (LFM) is Conv1dSilu's argument again, and
            // HeadGate (LFM3) is pos-independent elementwise.
            Op::MoeFfn { .. }
            | Op::QkNorm { .. }
            | Op::GatedRmsNorm { .. }
            | Op::Softcap { .. }
            | Op::Conv1dSilu { .. }
            | Op::ShortConv { .. }
            | Op::HeadGate { .. }
            | Op::DeltaNet { .. } => {}
            _ => {}
        }
    }
    match (has_rope, has_attn) {
        (true, true) => None,
        _ => Some(DecodeRefusal::NotADecode),
    }
}

/// Read `positions[0]` for the record-once decode. The runner writes the position into a host-visible
/// (CpuToGpu) `Staging` buffer via a mapped memcpy each token and no GPU op writes it, so read it
/// straight from the mapping — zero submit/sync. (The generic `download` on a CpuToGpu buffer would
/// allocate a staging buffer + one_shot copy + `queue_wait_idle` EVERY token; on the hot decode loop
/// that per-token full sync is the dominant residual cost.) Falls back to `download` if unmapped.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_pos0(be_: &VulkanBackend, buf: &dyn Buffer) -> Result<u32> {
    if let Some(vb) = buf.as_any().downcast_ref::<crate::VkBuffer>() {
        if let Some(ptr) = vb.mapped_ptr() {
            // A wait that failed may have left its submission running (see `gpu_wait`).
            be_.shared.live()?;
            if vb.len_bytes() < 4 {
                return Err(be(format!(
                    "vulkan adapter: the positions buffer holds {} bytes, fewer than the 4 of one \
                     position",
                    vb.len_bytes()
                )));
            }
            let mut b = [0u8; 4];
            // SAFETY: `ptr` is the persistent mapping of `vb`, borrowed here, and the check above
            // holds it to four bytes. No submission still running writes them: every forward,
            // replay and chain waits for its own before it returns, and `live` above refuses
            // once a wait has failed.
            unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, b.as_mut_ptr(), 4) };
            return Ok(i32::from_le_bytes(b) as u32);
        }
    }
    let mut b = [0u8; 4];
    be_.download(buf, &mut b)?;
    Ok(i32::from_le_bytes(b) as u32)
}

/// The depth a decode at `positions[0] = pos` attends over: `pos + 1`, and 0 for the `-1`
/// sentinel a positions buffer holds before any position is written.
fn kv_len_at(pos: u32) -> usize {
    usize::try_from(i64::from(pos as i32) + 1).unwrap_or(0)
}

/// The most positions a replayed decode of `graph` may hold: the rows of the smallest K or V cache
/// an attention reads all of. One read through a window shorter than its cache attends no further
/// back than the window, at any depth, where K and V have the same rows (the kernels wrap both by
/// K's); a window as long as the cache counts as bounded. `usize::MAX` where nothing bounds it.
fn replay_depth(graph: &Graph) -> usize {
    graph
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Attention {
                k_cache,
                v_cache,
                n_kv,
                head_dim,
                mask,
                ..
            } => {
                let row = (*n_kv as usize * *head_dim as usize).max(1);
                let k = graph.desc(*k_cache).numel() / row;
                let v = graph.desc(*v_cache).numel() / row;
                let rows = k.min(v);
                let windowed =
                    k == v && matches!(mask, AttnMask::SlidingWindow(w) if (1..rows).contains(w));
                (!windowed).then_some(rows)
            }
            _ => None,
        })
        .min()
        .unwrap_or(usize::MAX)
}

/// The positions a decode holds once it has decoded `pos`. A position negative as `i32` is
/// refused: the kernels read it as a `u32`.
fn held_through(pos: u32) -> Result<usize> {
    let pos = pos as i32;
    usize::try_from(pos)
        .map(|p| p + 1)
        .map_err(|_| be(format!("vulkan adapter: decode position {pos} is negative")))
}

/// [`held_through`] for the last decoded position a self-advancing replay's `params` hold, where
/// -1 says that nothing has been decoded yet.
fn held_in_params(last: u32) -> Result<usize> {
    if last == u32::MAX {
        return Ok(0);
    }
    held_through(last)
}

/// Refuse a replayed decode that would reach `kv_len` positions over caches of `depth` rows.
fn check_replay_depth(kv_len: usize, depth: usize) -> Result<()> {
    if kv_len > depth {
        return Err(be(format!(
            "vulkan adapter: a decode to {kv_len} positions runs past the {depth}-row KV cache"
        )));
    }
    Ok(())
}

/// The identity of a bound buffer, as a recording sees it.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BoundId {
    /// A plain backend buffer: the `vk::Buffer` handle and the byte offset of the bound range.
    Vk(ash::vk::Buffer, usize),
    /// Any other `Buffer` (a multi-GPU wrapper), by object address — no downcast error is built
    /// per token. Address reuse after a free can hide a rebinding, never invent one.
    Other(usize),
}

fn bound_id(b: &dyn Buffer) -> BoundId {
    match b.as_any().downcast_ref::<crate::VkBuffer>() {
        Some(v) => BoundId::Vk(v.buffer, v.sub_offset),
        None => BoundId::Other(b as *const dyn Buffer as *const () as usize),
    }
}

/// Resolve a graph tensor to its device buffer: `Internal` from the scratch, everything else
/// (`Input`/`Weight`/`Output`) from the model-provided `Bindings` — through `aliases` when the
/// bound buffer is a paged expert placeholder whose layer was promoted into resident VRAM (plan
/// 14, slice A), so the resident kernels read the promoted bank.
///
/// `aliases` is `None` on every run that never promotes a layer, which is the whole hot path's
/// cost here: one `None` branch per resolved tensor, no lock and no allocation.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn resolve<'a>(
    scratch: &'a [Option<Box<dyn Buffer>>],
    bindings: &'a Bindings,
    aliases: Option<&'a crate::pager::WeightAliases>,
    id: TensorId,
) -> Result<&'a dyn Buffer> {
    match &scratch[id.0 as usize] {
        Some(b) => Ok(b.as_ref()),
        None => {
            let bound = bindings
                .get(id)
                .ok_or_else(|| be(format!("vulkan adapter: unbound tensor {}", id.0)))?;
            match aliases {
                Some(a) => Ok(a.get(crate::pager::buffer_identity(bound)).unwrap_or(bound)),
                None => Ok(bound),
            }
        }
    }
}

/// Allocate the `Internal` scratch (activations) for `graph`. The leading (row) dim is padded to a
/// multiple of 64 so the prefill GEMM / flash kernels — which write ceil(rows/64)*64 output rows —
/// write DIRECTLY into these buffers (no padded temp + copy). Padding rows are never read (downstream
/// ops touch only the real `rows`, and row-major layout keeps element (r<rows, c) at the same index).
/// [`alloc_scratch`]'s result: the per-tensor `Internal` scratch, indexed by `TensorId`.
type ScratchSet = Vec<Option<Box<dyn Buffer>>>;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn alloc_scratch(be_: &VulkanBackend, graph: &Graph) -> Result<ScratchSet> {
    let mut scratch: Vec<Option<Box<dyn Buffer>>> =
        (0..graph.tensors.len()).map(|_| None).collect();
    // Batch the whole scratch set into ONE zero-init submit (`alloc_zeroed_batch`): the naive
    // per-tensor `alloc` pays a one-shot submit + queue_wait_idle per Internal (~70 x ~35us =
    // ~2.5ms per execute on a 7900 XTX) — the dominant HOST cost of a small-m prefill step.
    let mut idx: Vec<usize> = Vec::new();
    let mut sizes: Vec<usize> = Vec::new();
    for (i, decl) in graph.tensors.iter().enumerate() {
        if matches!(decl.kind, TensorKind::Internal) {
            let numel = decl.desc.numel();
            let padded = match decl.desc.shape.first() {
                Some(&rows) if rows > 0 => rows.div_ceil(64) * 64 * (numel / rows),
                _ => numel,
            };
            let bytes = decl
                .desc
                .dtype
                .dense_bytes(padded)
                .ok_or_else(|| be("vulkan adapter: internal tensor must be a dense dtype"))?;
            idx.push(i);
            sizes.push(bytes.max(4));
        }
    }
    let bufs = be_.alloc_zeroed_batch(&sizes, BufferUsage::Activations)?;
    for (i, buf) in idx.into_iter().zip(bufs) {
        scratch[i] = Some(buf);
    }
    Ok(scratch)
}

/// Open `op`, the op at `op_idx`, in the precision log; a RoPE that writes the KV cache itself
/// (`fused_kv_write`) is filed as the `WriteKv` it absorbed, which the graph still holds and an
/// emulated reference must find: its dispatch rounds the cache's rows to f16 as that store would.
fn precision_begin(
    be_: &VulkanBackend,
    graph: &Graph,
    op_idx: usize,
    op: &Op,
    fused_kv_write: &HashMap<usize, (TensorId, usize)>,
) {
    if fused_kv_write.contains_key(&op_idx) {
        be_.precision_begin(graph, op_idx + 1, &graph.ops[op_idx + 1]);
    } else {
        be_.precision_begin(graph, op_idx, op);
    }
}

/// Per-execute transient-scratch pool: the SAME (tag, bytes) key across ops returns the SAME
/// buffer. Layers are serialized by dataflow and the recorder's hazard tracking turns each
/// rewrite into an ordinary WAR/WAW barrier, so per-tag reuse is safe — and it cuts the held
/// transient VRAM from O(n_layer) to O(1) buffers per tag. Without it, a long prefill holds every
/// layer's flash-attention partials at once and can take the device down.
type ScratchPool = HashMap<(&'static str, usize), Box<dyn Buffer>>;

/// Get-or-alloc the pool buffer for (tag, bytes); returns the map key so callers can hold several
/// pool buffers at once via immutable indexing (`pool[&k].as_ref()`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn pooled(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    tag: &'static str,
    bytes: usize,
) -> Result<(&'static str, usize)> {
    let key = (tag, bytes.max(4));
    if let std::collections::hash_map::Entry::Vacant(e) = pool.entry(key) {
        // alloc_uninit: every pooled buffer is fully written before read within each op.
        e.insert(be_.alloc_uninit(key.1, BufferUsage::Activations)?);
    }
    Ok(key)
}

/// Per-execute Dynamic-attention shared state: ONE attn_live prologue + ONE pm/pl/pacc split
/// scratch set per distinct (nh, hd, chunk, n_chunks, window, gqa) attention shape (see
/// `LowerCtx::dyn_args`). Uniform models (qwen3) have exactly one; gemma alternates SWA/global
/// layers (and gemma4-12b alternates hd 256/512), so the contexts live in a small Vec looked up by
/// key — same-key layers share one prologue dispatch and one scratch set.
struct DynAttnCtx {
    nh: usize,
    chunk: usize,
    n_chunks: usize,
    hd: usize,
    window: usize,
    /// Query heads per pass-1 workgroup (`Recorder::attn_split_replay_gqa_heads`): the prologue's
    /// grid has nh/gqa workgroups per chunk.
    gqa: usize,
    args: Box<dyn Buffer>,
    pm: Box<dyn Buffer>,
    pl: Box<dyn Buffer>,
    pacc: Box<dyn Buffer>,
}

/// Weight-dtype predicate for the shared `Linear→Add` residual fusion (see
/// [`infr_core::fusion::plan_fusions`]): the dense native-block formats plus f16 — exactly the
/// fused-residual GEMV (`linear_add_native` / `linear_add`) coverage this adapter records.
fn linear_add_weight_ok(dt: infr_core::DType) -> bool {
    native_dense_supported(dt) || matches!(dt, infr_core::DType::F16)
}
static LINEAR_ADD_WEIGHT_OK: fn(infr_core::DType) -> bool = linear_add_weight_ok;

/// [`linear_add_weight_ok`] on a device without `shaderFloat16`: the f16 fused-residual GEMV
/// (`native_gemv_f16_anyk_res.comp`) does f16 arithmetic, so an f16 weight stays unfused there and
/// its Linear takes the `native_gemv_f16_anyk_noext` GEMV, followed by the standalone Add.
fn linear_add_weight_ok_no_f16(dt: infr_core::DType) -> bool {
    native_dense_supported(dt)
}
static LINEAR_ADD_WEIGHT_OK_NO_F16: fn(infr_core::DType) -> bool = linear_add_weight_ok_no_f16;

/// This adapter's [`FusionCfg`](infr_core::fusion::FusionCfg): the `Linear→Add` residual fusion
/// (`INFR_FUSE_ADD=0` hatch) and the `Rope/QkNormRope→WriteKv` KV-write fusion. The adapter
/// hands it to `plan_fusions`, which returns the fused op indices and the absorbed ops to skip.
fn fusion_cfg(be_: &VulkanBackend) -> infr_core::fusion::FusionCfg<'static> {
    infr_core::fusion::FusionCfg {
        linear_add: Some(infr_core::fusion::LinearAddCfg {
            weight_ok: if be_.caps().f16 {
                &LINEAR_ADD_WEIGHT_OK
            } else {
                &LINEAR_ADD_WEIGHT_OK_NO_F16
            },
            // `INFR_FUSE_ADD` (config `kernels.vulkan.fuse_add`): off, the fold is
            // off.
            enabled: be_.cfg().kernels.vulkan.fuse_add,
        }),
        kv_write: true,
    }
}

/// How pos-dependent ops (`QkNormRope`, `WriteKv`, `Attention`) are lowered:
/// - `Static`: the classic per-execute recording — the pos is a push constant (read from the
///   `positions` tensor up front into `rope_pos`), the graph's baked `pos`/`kv_len` drive the rest.
/// - `Dynamic`: the record-once path — the `_dyn` kernels read pos/kv_len from the `params` SSBO, so
///   the SAME recording replays across tokens. Taken for a [`decode_eligible`] graph, and by
///   `execute_static` for a graph only the configuration keeps off the replay
///   ([`graph_decode_refusal`] is `None`), so its decode has the replay's bits.
enum RopeMode<'a> {
    Static(&'a HashMap<u32, usize>),
    Dynamic(&'a dyn Buffer),
}

/// What one `lower_op` call works on besides the op itself: the arms share it.
struct LowerCtx<'a, 'r> {
    be_: &'a VulkanBackend,
    graph: &'a Graph,
    op_idx: usize,
    rec: &'a Recorder<'r>,
    scratch: &'a [Option<Box<dyn Buffer>>],
    bindings: &'a Bindings<'a>,
    fused_kv_write: &'a HashMap<usize, (TensorId, usize)>,
    fused_add: &'a HashMap<usize, (TensorId, TensorId)>,
    mode: &'a RopeMode<'a>,
    /// The forward's live depth, for a ladder-valued `attn_split.decode_gqa_heads` on the replay
    /// lowering (`RopeMode::Dynamic`); the static attention arm reads its own from the op.
    live_kv_len: usize,
    transient: &'a mut Vec<Box<dyn Buffer>>,
    /// Per-execute Dynamic-attention contexts: the prologue args AND the pm/pl/pacc split scratch,
    /// shared by every attention op of the same shape (layers are serialized by dataflow, so one
    /// set per shape suffices; per-layer sets cost 28x the VRAM and added run-to-run placement
    /// variance). A uniform model (qwen3) holds one entry; gemma's SWA/global alternation (and
    /// gemma4-12b's hd 256/512) holds a few.
    dyn_args: &'a mut Vec<DynAttnCtx>,
    pool: &'a mut ScratchPool,
    /// Quantized-activation memo: `Some((x, m, in_f, pool))` when the pooled `{pool}_*` scratch
    /// (`mmvr` for the multi-row mmv, `mmv` for the m=1 int8 decode GEMV, `mmq` for the int8
    /// coopmat GEMM, `mmq_nc` for the non-coopmat tier's dp4a GEMMs, whose `mmq_*` scratch is
    /// padded to whole 64-row tiles) already holds `quant_q8(x)` for that shape. Consecutive same-x
    /// Linears (fused-QKV offset GEMVs, gate+up, separate q/k/v GEMMs) then skip the requant —
    /// which not only drops the repeated quant dispatches but removes the WAR hazard (quant
    /// rewrites qa → barrier against the previous reader) that would otherwise serialize the
    /// sibling Linears. `take()`n at the top of every `lower_op` call: ONLY the branches that fill
    /// a pool restore it, so any other op in between (which may rewrite `x` — e.g. next layer's
    /// RmsNorm into the same scratch id) invalidates the memo by construction, and the pool tag
    /// keeps one branch from trusting the other's scratch.
    mmv_memo: &'a mut Option<(TensorId, usize, usize, &'static str)>,
    /// Dense layer streaming (see `pager::DensePagerSession`): `Some(arena_addr)` when this op is
    /// an `Op::Linear` whose weight is a streamed block — `arena_addr` is the resident slot's arena
    /// base BYTE address. The pool arena is a `bufferDeviceAddress` buffer read purely by 64-bit
    /// pointer (NOT a bound SSBO), so the ~4 GiB `maxStorageBufferRange` cap is gone entirely (no
    /// descriptor binds it). A quantised op takes the resident routing (`quant_linear`) with the
    /// slot address in place of the resident weight's, skipping the few tiers whose kernel binds
    /// the weight buffer — the arena-addressed kernels are the ONLY ones a >4 GiB pool ever
    /// dispatches, which is what makes dropping the caps safe. `w_off` (a fused-QKV slice offset,
    /// usually 0) rides on top as a within-slot element offset. The ring→arena copy hazard is
    /// ordered explicitly by `arena_stream_barrier` at the staging site
    /// (`DensePagerSession::stage`, which argues why a hit needs none) — the SAME barrier covers
    /// the prefill dispatch. Every other op — and every non-streamed model — passes `None` (zero
    /// change). Only the `Op::Linear` arm reads it; the seam's placement admits only
    /// `linear::dense_stream_supported` dtypes, and a streamed weight never takes the
    /// fused-residual peephole (filtered by `unfuse_streamed_adds` before the loop, on both paths).
    /// An F16/F32 weight runs `float_linear` — the resident float dispatch — at the slot address.
    wsub: Option<u64>,
    /// Resident replacements for promoted paged expert banks, or `None` (see `resolve`).
    aliases: Option<&'a crate::pager::WeightAliases>,
}

impl<'a> LowerCtx<'a, '_> {
    /// [`resolve`] bound to this context's tensors. It copies the shared borrows out rather than
    /// borrowing the context, so a resolved buffer stays usable while an arm mutates the pool,
    /// the transients or the other mutable state.
    fn resolver(&self) -> impl Fn(TensorId) -> Result<&'a dyn Buffer> + Copy + 'a {
        let (scratch, bindings, aliases) = (self.scratch, self.bindings, self.aliases);
        move |id| resolve(scratch, bindings, aliases, id)
    }
}

/// Lower ONE graph op into the recorder. Shared by the static (`execute_static`) and record-once
/// (`record_decode_replay`) paths — only the three pos-dependent ops branch on `mode`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn lower_op(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    // Taken before any arm runs; see `LowerCtx::mmv_memo`.
    let memo_prev = cx.mmv_memo.take();
    match op {
        Op::Add { .. } => lower::arithmetic::add(cx, op),
        Op::AddBias { .. } => lower::arithmetic::add_bias(cx, op),
        Op::MulVec { .. } => lower::arithmetic::mul_vec(cx, op),
        Op::Hadamard { .. } => lower::arithmetic::hadamard(cx, op),
        Op::Scale { .. } => lower::arithmetic::scale(cx, op),
        Op::Copy { .. } => lower::copy::copy(cx, op),
        Op::CopyStrided { .. } => lower::copy::copy_strided(cx, op),
        Op::GatedAct { .. } => lower::gated_act::gated_act(cx, op),
        Op::GatedActFused { .. } => lower::gated_act::gated_act_fused(cx, op),
        Op::Softcap { .. } => lower::arithmetic::softcap(cx, op),
        Op::EmbedGather { .. } => lower::gather::embed_gather(cx, op),
        Op::GatherI32 { .. } => lower::gather::gather_i32(cx, op),
        Op::RmsNorm { .. } => lower::norm_rope::rmsnorm(cx, op),
        Op::RmsNormAdd { .. } => lower::norm_rope::rmsnorm_add(cx, op),
        Op::LayerNorm { .. } => lower::norm_rope::layernorm(cx, op),
        Op::Softmax { .. } => lower::norm_rope::softmax(cx, op),
        Op::QkNormRope { .. } => lower::norm_rope::qk_norm_rope(cx, op),
        Op::Rope { .. } => lower::norm_rope::rope(cx, op),
        Op::QkNorm { .. } => lower::norm_rope::qk_norm(cx, op),
        Op::GatedRmsNorm { .. } => lower::norm_rope::gated_rmsnorm(cx, op),
        Op::HyperConnectMix { .. } => lower::norm_rope::hyper_connect_mix(cx, op),
        Op::HyperConnectPre { .. } => lower::norm_rope::hyper_connect_pre(cx, op),
        Op::HyperConnectPost { .. } => lower::norm_rope::hyper_connect_post(cx, op),
        Op::Conv1dSilu { .. } => lower::recurrent::conv1d_silu(cx, op),
        Op::ShortConv { .. } => lower::recurrent::short_conv(cx, op),
        Op::DeltaNet { .. } => lower::recurrent::deltanet(cx, op),
        Op::Sample { .. } => lower::sample::sample(cx, op),
        Op::EbSample { .. } => lower::sample::eb_sample(cx, op),
        Op::Argmax { .. } => lower::sample::argmax(cx, op),
        Op::ArgmaxProb { .. } => lower::sample::argmax_prob(cx, op),
        Op::MoeSharedExpertAdd { .. } => lower::moe::moe_shared_expert_add(cx, op),
        Op::MoeRoute { .. } => lower::moe::moe_route(cx, op),
        Op::MoeFfn { .. } => lower::moe::moe_ffn(cx, op),
        Op::Linear { .. } => lower::linear::linear(cx, op, memo_prev),
        Op::AttnTemp { .. } => lower::attention::attn_temp(cx, op),
        Op::WriteKv { .. } => lower::attention::write_kv(cx, op),
        Op::Attention { .. } => lower::attention::attention(cx, op),
        Op::HeadGate { .. } => lower::attention::head_gate(cx, op),
        Op::Mla { .. } => lower::attention_mla::mla(cx, op),
        Op::LightningIndexer { .. } => lower::attention_mla::lightning_indexer(cx, op),
        Op::TopkMask { .. } => lower::attention_mla::topk_mask(cx, op),
        Op::CompressPool { .. } => lower::attention_mla::compress_pool(cx, op),
        Op::GatherRows { .. } => lower::attention_mla::gather_rows(cx, op),
    }
}

/// Tear down the segment being recorded when a forward stops on an error, an op that fails to
/// lower or a setup step ahead of the first one, and return the error to propagate.
///
/// `Recorder` has no `Drop` (see `Recorder::free_transient`), so a bare `return Err(..)` past an
/// open one leaves that segment's descriptor pools alive and `vkDestroyDevice` reports them —
/// VUID-vkDestroyDevice-device-05137, which is what the validation layer prints if this is skipped.
/// The partial recording is waste (the forward is being abandoned), so it is discarded rather than
/// submitted, exactly as the shutdown abort in the loop does. Already-submitted segments need
/// nothing here: `PendingSegment`'s `Drop` drains and frees them.
///
/// A teardown failure is folded into the message instead of replacing it — the original error is
/// why the forward stopped, and it is the one worth reading.
fn abort_segment(be_: &VulkanBackend, rec: Option<Recorder<'_>>, e: Error) -> Error {
    match rec.map(|partial| discard_segment(be_, partial)) {
        Some(Err(de)) => be(format!("{e} (partial segment teardown also failed: {de})")),
        _ => e,
    }
}

/// Discard an unsubmitted segment. A weight pager has already recorded the blocks whose ring→arena
/// copies went into it as resident; those copies will now never run, so take the placements back
/// first, or a later forward would read each slot's previous occupant as the requested weights.
fn discard_segment(be_: &VulkanBackend, rec: Recorder<'_>) -> Result<()> {
    forget_staged(be_, rec.serial());
    rec.discard()
}

/// Take back every weight-pager placement whose copy went into recording `serial`, and free the
/// MoE fill staging slots its copies read, because the recording is not known to have run. The
/// callers: `discard_segment` (it is being discarded), and `submit_wait` / `submit_nowait` when
/// [`Recorder::finish`] / [`Recorder::finish_nowait`] fails — either the submit failed after
/// consuming it, or (`finish` only) the wait for the queue after a successful submit failed. In
/// that last case the copies may have run; taking their placements back then costs only a
/// re-read, and the failure is in practice a lost device, which runs nothing more.
fn forget_staged(be_: &VulkanBackend, serial: u64) {
    if let Some(s) = be_.moe_pager().lock().expect("moe pager poisoned").as_mut() {
        s.forget_unsubmitted(serial);
    }
    if let Some(s) = be_
        .dense_pager()
        .lock()
        .expect("dense pager poisoned")
        .as_mut()
    {
        s.forget_unsubmitted(serial);
    }
}

/// [`Recorder::finish`] (blocking), undoing the recording's staged placements if it fails — see
/// [`submit_nowait`].
fn submit_wait(be_: &VulkanBackend, rec: Recorder<'_>) -> Result<()> {
    let serial = rec.serial();
    rec.finish().map_err(|e| {
        forget_staged(be_, serial);
        be(e.to_string())
    })
}

/// [`Recorder::finish_nowait`], undoing the recording's staged placements if the submit fails —
/// the recorder is consumed either way, so `abort_segment` never sees it.
fn submit_nowait(
    be_: &VulkanBackend,
    rec: Recorder<'_>,
) -> Result<crate::recorder::PendingSegment> {
    let serial = rec.serial();
    rec.finish_nowait().map_err(|e| {
        forget_staged(be_, serial);
        be(e.to_string())
    })
}

/// Close the open segment and go on recording: [`submit_nowait`] it, hand it to `settle` (which
/// keeps it and waits for whatever older work it must), then open a fresh recorder seeded to
/// follow everything submitted. Hazard tracking is per-recorder and starts empty, so ordering
/// across segments (every layer reads the residual stream the previous segment wrote) is
/// invisible to it and MUST be seeded explicitly. `rec` is left empty on an error.
fn close_and_continue<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    settle: impl FnOnce(crate::recorder::PendingSegment) -> Result<()>,
) -> Result<()> {
    let seg = submit_nowait(be_, rec.take().expect("segment always Some between ops"))?;
    settle(seg)?;
    let fresh = be_.recorder()?;
    fresh.seed_barrier();
    *rec = Some(fresh);
    Ok(())
}

/// The decode replay's one fusion beyond `plan_fusions`: an f32 `Op::Linear` of at most four rows
/// whose output the next op gates (`Op::GatedAct`, Gelu, strided up: E2B's per-layer inp_gate
/// projection) records as one `e2b_gate` dispatch. Returns whether it fused, in which case the
/// caller skips that next op. The replay recording and `execute_static`'s replay-mode walk both
/// call it, so a decode lowers this pair alike whichever of them runs it. `e2b_gate` binds a
/// resident weight, so a `streamed` one keeps the plain Linear.
#[expect(
    clippy::too_many_arguments,
    reason = "the replay holds these in locals and the static walk in fields of \
              `StaticLowering`: no struct both could pass"
)]
fn lower_e2b_gate(
    graph: &Graph,
    op_idx: usize,
    op: &Op,
    rec: &Recorder<'_>,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
    streamed: bool,
    aliases: Option<&crate::pager::WeightAliases>,
) -> Result<bool> {
    let Op::Linear {
        x,
        weight,
        dst,
        m,
        in_f,
        out_f,
        ..
    } = op
    else {
        return Ok(false);
    };
    if streamed
        || graph.desc(*weight).dtype != infr_core::DType::F32
        || *m > 4
        || op_idx + 1 >= graph.ops.len()
    {
        return Ok(false);
    }
    let Op::GatedAct {
        gate: g_gate,
        up: g_up,
        dst: g_dst,
        act: Activation::Gelu,
        up_off: g_off,
        up_stride: g_stride,
        ..
    } = &graph.ops[op_idx + 1]
    else {
        return Ok(false);
    };
    if *g_gate != *dst || *g_dst != *dst || *g_stride == 0 {
        return Ok(false);
    }
    rec.e2b_gate(
        resolve(scratch, bindings, aliases, *weight)?,
        resolve(scratch, bindings, aliases, *x)?,
        resolve(scratch, bindings, aliases, *g_up)?,
        *g_off as usize,
        *g_stride as usize,
        resolve(scratch, bindings, aliases, *dst)?,
        *m as usize,
        *in_f as usize,
        *out_f as usize,
    );
    Ok(true)
}
