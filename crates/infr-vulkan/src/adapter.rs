//! Vulkan adapter for the agnostic `infr_core::Backend` seam: lower a `Graph` of composite ops onto
//! the existing fused Recorder kernels, recorded into one command buffer. Mirrors the CPU
//! interpreter (`infr-llama::seam`) op-for-op, but executes on the GPU — so the SAME model
//! `Graph` runs on either backend. Built incrementally; ops not yet mapped return an error.

use crate::linear::native_dense_supported;
use crate::recorder::{Recorder, FLASH_KV_TILE, NONFA_KV_TILE, STORAGE_OFFSET_ALIGN};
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

mod exl3_linear;
#[cfg(test)]
#[path = "adapter/adapter_tests.rs"]
mod tests;

/// Vulkan-specific compiled plan. Carries the cloned graph (like the old `GraphPlan`) plus, for an
/// eligible single-token decode graph, a lazily-built record-once replay (see [`DecodeReplay`]). An
/// ineligible graph (prefill batch, gemma/E2B/MoE/qwen35 decode, …) re-records every `execute` — the
/// unchanged static path.
pub(crate) struct VkDecodePlan {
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
        Box::new(VkDecodePlan {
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
    /// `read_pos0` + params upload. INFR_NO_GPU_POS=1 at record time forces the old host path.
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
    /// replayable only while the map still admits this revision (see [`replays`]); `0` for every
    /// run that never promotes a layer.
    aliases_rev: u64,
    /// The decode attention group decisions the tape was recorded with (the lowering call inside
    /// the recorder's `attn_decode_replay_kernel` records them), so `execute` can record the tape
    /// again when the live depth moves a layer into another band of
    /// `attn_split.decode_gqa_heads`'s ladder.
    gqa: Vec<crate::gemm::DecodeGqa>,
    /// Transient GEMM/attention scratch the recording references. Empty for an eligible decode (all
    /// ops are GEMV/silu/dyn kernels with no transient), held anyway so a stray one can't dangle.
    _transient: Vec<Box<dyn Buffer>>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn compile(be_: &VulkanBackend, graph: &Graph) -> Result<Box<dyn Plan>> {
    infr_core::graph::check_norm_weights_f32(graph)
        .map_err(|e| be(format!("vulkan adapter: {e}")))?;
    exl3_linear::check_rotated(graph)?;
    exl3_linear::provision_scratch(be_, graph)?;
    // Eligibility (record-once replay vs per-execute static recording) is a pure function of the
    // graph shape and the backend's `kernels.vulkan.no_replay`, so decide it here, once. `execute`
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

/// Lever 1 (kv-decode-perf-levers #1): mainline low-bit block quants the DECODE split-K kernel can
/// dequant INLINE via a coalesced block-amortized decoder (`attn_partial`'s `dqv4`,
/// `attn_partial_ml_kernel`) — so decode reads the compact cache directly instead of a dequant→f16
/// prepass. A strict subset of the `is_kv_quant` prepass set: exactly the formats with an inline
/// decoder. iq4_nl (codebook gather, awkward to coalesce), bf16/f32/turbo keep the prepass.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn is_kv_inline_decode(dt: infr_core::DType) -> bool {
    use infr_core::DType::*;
    matches!(dt, Q4_0 | Q4_1 | Q5_0 | Q5_1)
}

/// `Op::MoeFfn` small-m fast-path threshold: at or below this many rows (tokens in one forward),
/// use the per-active-expert id-indexed GEMV path instead of the batched whole-bank-streaming GEMM
/// (see the two paths' docs at the `Op::MoeFfn` match arm).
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
/// (reproduced: `INFR_MOE_SMALL_M=100000` on a 1024-row chunk hangs the GPU; see `runner.rs`'s
/// UBATCH doc for the same failure class with an unchunked prefill). A value past 64 is refused.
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
            Self::NoReplayKnob => {
                f.write_str("kernels.vulkan.no_replay (INFR_SEAM_NO_REPLAY) is set")
            }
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
    // `kernels.vulkan.no_replay` (`INFR_SEAM_NO_REPLAY`) forces the static per-execute path
    // (INFR_PROF_OPS timestamps work there; the replay path can't report them). ONE field read
    // `is_ok()` here and `!no_replay` in the llama runner — both halves now come off the same
    // `Config`.
    if be_.cfg().kernels.vulkan.no_replay {
        return Some(DecodeRefusal::NoReplayKnob);
    }
    graph_decode_refusal(graph)
}

/// Why `graph` itself could not replay, whatever the configuration says: [`decode_refusal`] less
/// the `no_replay` knob. `None` for a single-token decode the replay lowering serves, which
/// [`execute_static`] then lowers the same way when it runs one.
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
            let mut b = [0u8; 4];
            // Safety: the buffer is ≥4 bytes (positions has ≥1 i32) and persistently mapped.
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

/// Settle `device.llc_bytes` before this forward records a decode attention that reads it, at plan
/// 26's quiet point: no segment of the forward is in flight, so the sweep's GPU time is charged to
/// no forward. A fixed `attn_split.decode_gqa_heads` needs no figure, and a graph with no one-row
/// attention never reads one.
fn settle_llc_for_decode(be_: &VulkanBackend, graph: &Graph) {
    if be_.tuning().attn_decode_gqa_heads.is_fixed() {
        return;
    }
    if graph
        .ops
        .iter()
        .any(|op| matches!(op, Op::Attention { rows: 1, .. }))
    {
        let _ = be_.llc();
    }
}

/// Whether every group decision a recorded decode tape made still holds at the live depth. A
/// ladder step that moved picks another kernel build and another prologue grid, so the tape must
/// be recorded again (plan 26: "decisions follow the live count, not a figure frozen at load").
fn gqa_current(be_: &VulkanBackend, replay: &DecodeReplay, kv_len: usize) -> bool {
    let schedule = &be_.tuning().attn_decode_gqa_heads;
    if schedule.is_fixed() {
        return true;
    }
    let llc = be_.llc().bytes.unwrap_or(0);
    replay.gqa.iter().all(|d| {
        let bytes = crate::gemm::decode_kv_bytes(kv_len, d.nkv, d.hd, d.element);
        crate::gemm::attn_decode_gqa_heads(schedule, d.nh, d.nkv, d.hd, d.window, bytes, llc)
            == d.heads
    })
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

/// Every non-`Internal` tensor `bindings` supplies, with its buffer's identity: what a recording
/// resolves from `bindings` and freezes into its descriptors. Taken once, at record time.
fn recorded_bindings(
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
) -> Vec<(TensorId, BoundId)> {
    scratch
        .iter()
        .enumerate()
        .filter(|(_, s)| s.is_none())
        .filter_map(|(i, _)| {
            let id = TensorId(i as u32);
            bindings.get(id).map(|b| (id, bound_id(b)))
        })
        .collect()
}

/// Whether `bindings` still binds every tensor `replay` recorded to the same buffer. Allocates
/// nothing: it runs before every replayed token.
fn bindings_unchanged(replay: &DecodeReplay, bindings: &Bindings) -> bool {
    replay
        .bound
        .iter()
        .all(|&(id, want)| bindings.get(id).map(bound_id) == Some(want))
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

/// mmv (int8 dp4a decode GEMV) size gate for the m≥3 small-m PREFILL mrow path: below this
/// weight-element count the dequant GEMV is already so short (<~10us) that the extra quant_q8
/// dispatch's fixed bubble (~2-3us on a 7900 XTX) eats the kernel saving. Probe data
/// (gemv_vs_mmv, 7900 XTX): 4096x24576 gate+up −38%, 12288x4096 Q6_K down −5.5% (= 48M elements,
/// the smallest clear payer), 4096x4096 o −5% kernel-only but a whole-model LOSS on
/// dispatch-bound decodes (gemma3-1b −2.3%, qwen3moe −6% with no gate).
const MMV_MIN_ELEMS: usize = 48 << 20;

/// The multi-row GEMV (`mrow`) bands of the dense `Linear` m-ladder, in selection order. Only the
/// SHAPE arithmetic lives in the shared [`infr_core::tier`] policy; the capability half (an mrow
/// build for the dtype, `caps.i8_dot`, the int8 dtype sets, `INFR_NO_MROW`/`INFR_NO_MROW16`) stays
/// at the `Op::Linear` arm, which is where the measured rationale for each number is written up.
///
/// - [`MROW_BAND`] (m = 2..=8): the small multi-row batch — spec-decode verify rows, a short
///   chat-turn suffix prefill. m=5..8 gates on `out_f <= mmv_mrow.wide_out_f_max` (default 65536).
/// - [`MROW16_BAND`] (m = 9..=16): the int8-only extension for an MTP verify batch carrying
///   committed rows on top of the drafts. Gates on `out_f <= mmv_mrow.m16_wide_out_f_max`
///   (default 65536); NO dequant fallback, hence its extra up-front capability gate.
const fn mrow_bands(
    wide_out_f_max: usize,
    m16_wide_out_f_max: usize,
    narrow_max_m: usize,
    max_m: usize,
) -> [infr_core::tier::MultiRowBand; 2] {
    let band0_max = if max_m < 8 { max_m } else { 8 };
    let band0_narrow = if narrow_max_m < band0_max {
        narrow_max_m
    } else {
        band0_max
    };
    let band1_narrow = if narrow_max_m >= 9 { narrow_max_m } else { 0 };
    [
        infr_core::tier::MultiRowBand {
            min_m: 2,
            max_m: band0_max,
            narrow_max_m: band0_narrow,
            wide_out_f_max,
            out_f_max: usize::MAX,
        },
        infr_core::tier::MultiRowBand {
            min_m: 9,
            max_m,
            narrow_max_m: band1_narrow,
            wide_out_f_max: m16_wide_out_f_max,
            out_f_max: usize::MAX,
        },
    ]
}

const MROW_BANDS: [infr_core::tier::MultiRowBand; 2] = mrow_bands(65536, 65536, 4, 16);
/// Index of the m = 2..=8 band in [`MROW_BANDS`].
const MROW_BAND: usize = 0;
/// Index of the m = 9..=16 int8 band in [`MROW_BANDS`].
const MROW16_BAND: usize = 1;

/// The m=1 DECODE int8 mmv is DEFAULT-OFF (opt in with `INFR_MMV_DECODE=1`). The word-parallel
/// K-quant `dqblk` (whole-u32 decode, commit 51a35c8) sped up the SCALAR dequant GEMV enough that
/// it now beats the int8 mmv at m=1 across the board — measured `INFR_NO_MMV=1` (scalar) vs mmv,
/// tg128 r=3 on a 7900 XTX: Qwen3-8B 127.3 vs 123.0 (+3.5%), qwen35-4B 142.5 vs 139.4 (+2.2%),
/// 0.6B 667 vs 662 (+0.8%), 8B tg64@d4096 113.7 vs 110.4 (+3.0%). So decode routes to the scalar
/// GEMV; the mmv kernels stay reachable for A/B + future re-tuning. (The m≥3 mrow PREFILL mmv is
/// UNAFFECTED — it still wins: E2B pp4@d4096 loses 5.3% under `INFR_NO_MMV`.)
///
/// The two knobs are DIFFERENT grammars and interact here — `INFR_MMV_DECODE` is `presence`
/// (`mmv_decode`, default `false`), `INFR_NO_MMV` is `presence-inv` (`mmv`, default `true`), and the
/// site is `mmv_decode && mmv`. The tuning parameter `mmv_decode.enabled` is a third, independent
/// AND at the call sites (default `true`, so both config keys on is exactly what ran before it).
fn mmv_decode_enabled(vk: &infr_core::config::VulkanCfg) -> bool {
    vk.mmv_decode && vk.mmv
}

/// Per-dtype int8 PREFILL policy for the m>=3 ORDINARY (non-MTP-verify) batched forward — the
/// chunked batched-prefill path and the small-multi-row shapes (spec-decode-shaped verify batches
/// aside, see [`mrow_int8_dtype_ok`]'s `verify` arm). Ordinary prefill has no partner dispatch it
/// must bit-match (see `infr_core::graph::Graph::mtp_verify`'s doc) — it is one path through the
/// model, so it is free to take whichever kernel measures fastest, independent of the m=1 decode
/// policy ([`mmv_mw_choice`], the tuning parameter `mmv_mw.decode_int8`) entirely. Every dtype
/// here is a MEASURED win on Qwen3-14B (AMD RDNA3/RADV, `pp4@d4096`, r=3-5): Q6_K +67% (137.9 vs
/// 82.8) at the time this table was written — since improved further to ~183-184 vs 72.8 f32
/// (+~150%) by the FMT_Q6K word-parallel `wdec` rewrite (`docs/perf/results.md`; same
/// numerics, bit-identical, just less unpack ALU per element), IQ4_XS +81% (155.1
/// vs 85.6), Q5_K +45% (188 vs 130), Q3_K +29% (211 vs 161) — Q2_K/Q4_K's wins predate this table
/// (footnote 3). Q4_K/Q6_K/IQ4_XS were already unconditional mrow dtypes before this split (this
/// is not a behavior change for them at prefill); Q2_K/Q3_K/Q5_K are newly unconditional here
/// (previously tied to the decode set, which is what kept Q3_K/Q5_K's prefill win unreachable by
/// default).
///
/// The LEGACY 32-BLOCK set (Q8_0, Q4_0, Q5_0, Q4_1, Q5_1, IQ4_NL) joined this list wholesale — six
/// dtypes that had a dp4a *GEMM* (`native_gemm_mmq_*`) but no dp4a *GEMV*, so every non-k-quant
/// integer file fell to the f32 dequant path at decode AND at small-m. All six MEASURED a large
/// ordinary-prefill win on Qwen3-14B (AMD RDNA3/RADV, `pp4@d4096`, r=3, int8 vs the shipping f32
/// dequant mrow — `INFR_NO_MMV=1`, which for these dtypes is exactly the pre-change behavior):
/// **Q4_0 +66.9%** (139.1 → 232.1), **Q5_0 +64.0%** (130.7 → 214.4), **Q5_1 +42.2%** (145.3 →
/// 206.6), **Q4_1 +32.9%** (152.2 → 202.3), **Q8_0 +28.8%** (127.5 → 164.2), **IQ4_NL +20.7%**
/// (132.2 → 159.5). All six now also default to on at decode (`mmv_mw.decode_int8` defaults to
/// `true` for all 12 formats; see `tuning/families.rs`), while keeping the two policies separate
/// so per-device rows or user overrides can still disable a format at decode without losing its
/// ordinary-prefill win here.
///
/// Q3_K's accuracy was ISOLATED before this default shipped, not assumed: an earlier attempt to
/// flip Q3_K default-on tied decode AND mrow together (the pre-split policy) and broke
/// `gpu_seam_matches_cpu_qwen3_q2k` into a divergent/degenerate generation (unsloth's Q2_K GGUF is
/// MIXED and carries Q3_K tensors, so the flip moved a 0.6B model's layers to int8 where
/// accumulated quant error is worst). This session bisected which side of the split caused it by
/// running the SAME test three ways: (1) PREFILL-int8-only (this set has Q3_K, decode tier
/// untouched — Q3_K stays OFF `mmv_mw.decode_int8`) — **coherent, matches the CPU oracle
/// token-for-token**; (2) DECODE-int8-only (every format on the int8 decode tier, with Q3_K
/// temporarily pulled out of this prefill set) — **reproduces the exact same divergent
/// generation** as (3); (3) both-on (every format on the decode tier, at head, unmodified) — the
/// original historical failure. (1) alone stayed coherent; (2) alone reproduced the failure
/// bit-for-bit identically to (3) — conclusively isolating the cliff to the DECODE tier, not this
/// one. Ordinary prefill's int8 win for Q3_K is therefore safe to ship on by default; Q3_K was
/// later promoted to `true` on `mmv_mw.decode_int8` as well after re-measurement on the unified
/// `native_mmv_mrow` kernel.
pub(crate) fn mrow_int8_prefill_dtypes(dt: infr_core::DType) -> bool {
    use infr_core::DType::{
        Iq4Nl, Iq4Xs, Pq2_0, Q2K, Q2_0, Q3K, Q4K, Q4_0, Q4_1, Q5K, Q5_0, Q5_1, Q6K, Q8_0,
    };
    matches!(
        dt,
        Q2K | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Iq4Xs
            | Q8_0
            | Q4_0
            | Q5_0
            | Q4_1
            | Q5_1
            | Iq4Nl
            | Q2_0
            | Pq2_0
    )
}

/// Does `dt` take the int8 dp4a `mrow` kernel for the m>=3 batched forward? `verify` selects which
/// of the two independent policies gates it (see `infr_core::graph::Graph::mtp_verify`'s doc for
/// why they must differ):
///
/// - **MTP-verify batch** (`verify == true`): gated to the EXACT SAME dtype set as the m=1 decode
///   tier (`mmv_mw.decode_int8`, [`mmv_mw_choice`]) on this device — no exceptions, not even
///   for Q4_K/Q6_K/IQ4_XS. Verify's greedy output must bit-match plain decode at the same position
///   (`mtp_spec_matches_target_only_greedy`'s contract); letting a dtype run int8 in verify while
///   decode stays f32-exact (or vice versa) is the exact Q5_K token-divergence bug class. Decode
///   dispatches the same `linear_mmv_mrow` kernel at rows=1, so a dtype on the decode set is
///   bit-identical in both streams by construction, not merely both-int8.
/// - **Ordinary prefill** (`verify == false`): `mmv_mrow.prefill_int8@<format>`, whose default is
///   [`mrow_int8_prefill_dtypes`] — every measured win, independent of the decode policy.
///
/// This closes a real bug: Q6_K and IQ4_XS used to take this kernel UNCONDITIONALLY at m>=3
/// (predating this split), while their m=1 decode was then f32-exact (neither was on the decode
/// set) — so an MTP verify batch on either dtype could flip a greedy token vs plain decode. After
/// this split, verify follows the decode set: IQ4_XS, still off it, verifies on the f32-exact path
/// (matching decode); Q6_K, on the default set since the `wdec` rewrite, verifies on int8 as its
/// decode does. Ordinary prefill keeps the int8 win for both.
fn mrow_int8_dtype_ok(t: &crate::tuning::Tuning, dt: infr_core::DType, verify: bool) -> bool {
    if verify {
        t.mmv_decode_int8(dt)
    } else {
        t.mmv_prefill_int8(dt)
    }
}

/// Which fp32 K-quant GEMV a resident `Linear` takes ([`kq_fma_choice`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum KqFma {
    /// One row: `Recorder::linear_kq_fma`.
    Decode,
    /// An MTP verify batch: `Recorder::linear_kq_fma_mrow`, bit-identical to [`KqFma::Decode`]
    /// row for row.
    Verify,
}

/// Whether a resident `Linear` of `m` rows takes an fp32 K-quant GEMV instead of the int8 path,
/// and which one. `on` is the tuning parameter `gemv.kq_fma`; `breaches` says the weight is past
/// the u32 addressing cap (`recorder::bda_weight_breaches`).
///
/// Decode and MTP verify are decided HERE, together, because a verify row must score its position
/// as the decode step would (`Graph::mtp_verify`): every shape whose decode row takes the fp32
/// kernel takes its multi-row twin for a verify batch of up to the multi-row bands' row count,
/// at any output width and whatever the int8 kernels' own gates say. A larger verify batch (a
/// whole-prompt verify) has no decode partner at its rows and keeps the prefill tiers, as does
/// every batch that is not a verify.
fn kq_fma_choice(
    on: bool,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    w_off: usize,
    mtp_verify: bool,
    breaches: bool,
) -> Option<KqFma> {
    let shape_ok = on
        && crate::gemm::native_gemv_kq_fma_spv(dt, false, 8).is_some()
        && crate::gemm::native_gemv_kq_fma_mrow_spv(dt, 8).is_some()
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && !breaches;
    if !shape_ok {
        None
    } else if m == 1 {
        Some(KqFma::Decode)
    } else if mtp_verify && m <= MROW_BANDS[MROW16_BAND].max_m {
        Some(KqFma::Verify)
    } else {
        None
    }
}

/// [`kq_fma_choice`] for a `Linear` on `be_`.
fn kq_fma_gemv(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<KqFma> {
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan);
    kq_fma_choice(
        be_.tuning().gemv_kq_fma,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    )
}

/// The activation format the 1-warp K-quant GEMV of a `dt` weight runs on: `gemv.kq_warp_act`,
/// except that `int8` needs what every int8 decode GEMV needs (an accelerated int8 dot,
/// `kernels.vulkan.mmv`, `mmv_mw.decode_int8` for the format, and no routed-expert graph kept on
/// float by `mmv_mw.moe_float`) and is f32 where one is missing.
fn kq_warp_act_for(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    moe_float: bool,
) -> crate::gemm::KqWarpAct {
    use crate::gemm::KqWarpAct;
    if t.gemv_kq_warp_act == KqWarpAct::ExpInt8
        && caps.i8_dot
        && vk.mmv
        && t.mmv_decode_int8(dt)
        && !moe_float
    {
        KqWarpAct::ExpInt8
    } else {
        KqWarpAct::F32
    }
}

/// Whether a resident `Linear` of `m` rows takes the 1-warp K-quant GEMV
/// (`native_gemv_kq_warp.comp` / `native_gemv_kq_warp_mrow.comp`) on `act` activations, and which
/// one. Shares the exact decode+MTP-verify symmetry contract with [`kq_fma_choice`], and one `act`
/// serves both so the two streams cannot split between f32 and int8.
#[allow(clippy::too_many_arguments)]
fn kq_warp_choice(
    on: bool,
    nr: usize,
    act: crate::gemm::KqWarpAct,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    w_off: usize,
    mtp_verify: bool,
    breaches: bool,
) -> Option<KqFma> {
    let shape_ok = on
        && crate::gemm::native_gemv_kq_warp_spv(dt, act, false, nr).is_some()
        && crate::gemm::native_gemv_kq_warp_mrow_spv(dt, act, nr).is_some()
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && !breaches;
    if !shape_ok {
        None
    } else if m == 1 {
        Some(KqFma::Decode)
    } else if mtp_verify && m <= MROW_BANDS[MROW16_BAND].max_m {
        Some(KqFma::Verify)
    } else {
        None
    }
}

/// [`kq_warp_choice`] for a `Linear` on `be_`, with the activation format it runs on.
fn kq_warp_gemv(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<(KqFma, crate::gemm::KqWarpAct)> {
    let t = be_.tuning();
    let vk = &be_.cfg().kernels.vulkan;
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk);
    let act = kq_warp_act_for(be_.caps(), vk, t, dt, moe_decode_float(be_, graph));
    kq_warp_choice(
        t.gemv_kq_warp,
        t.gemv_kq_warp_rows,
        act,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    )
    .map(|mode| (mode, act))
}

/// Dispatch arm for the 1-warp int8 dp4a `Q2_0`/`PQ2_0` GEMV (`mmv_mw.q2_warp`): decode (`m == 1`)
/// or bit-identical multi-row MTP-verify twin (`mtp_verify && m <= MROW16_BAND.max_m`), carrying
/// the active [`crate::gemm::Q2WarpMode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Q2Warp {
    Decode(crate::gemm::Q2WarpMode),
    Verify(crate::gemm::Q2WarpMode),
}

/// Whether a `Linear` of `m` rows takes the 1-warp int8 dp4a `Q2_0`/`PQ2_0` GEMV
/// (`native_mmv_q2_warp.comp` / `native_mmv_q2_warp_mrow.comp`), and which arm. One predicate
/// gates both decode and MTP-verify so the two streams stay bit-identical row for row.
#[allow(clippy::too_many_arguments)]
fn q2_warp_choice(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    mtp_verify: bool,
    moe_float: bool,
    breaches: bool,
) -> Option<Q2Warp> {
    let mode = t.mmv_q2_warp;
    mode.outputs_per_wg()?;
    let align = match dt {
        infr_core::DType::Q2_0 => 64,
        infr_core::DType::Pq2_0 => 128,
        _ => return None,
    };
    let shape_ok = caps.i8_dot
        && vk.mmv
        && t.mmv_decode_int8(dt)
        && !moe_float
        && in_f.is_multiple_of(align)
        && w_off.is_multiple_of(align)
        && in_f.saturating_mul(out_f) >= t.mmv_mw_min_elems
        && !breaches
        && crate::gemm::native_mmv_q2_warp_spv(dt, mode, false).is_some()
        && crate::gemm::native_mmv_q2_warp_mrow_spv(dt, mode).is_some();
    if !shape_ok {
        None
    } else if m == 1 {
        Some(Q2Warp::Decode(mode))
    } else if mtp_verify && m <= MROW_BANDS[MROW16_BAND].max_m {
        Some(Q2Warp::Verify(mode))
    } else {
        None
    }
}

/// [`q2_warp_choice`] for a `Linear` on `be_`.
fn q2_warp_gemv(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<Q2Warp> {
    let vk = &be_.cfg().kernels.vulkan;
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk);
    q2_warp_choice(
        be_.caps(),
        vk,
        be_.tuning(),
        dt,
        m,
        in_f,
        out_f,
        w_off,
        graph.mtp_verify,
        moe_decode_float(be_, graph),
        breaches,
    )
}

/// The tuning parameter `mmv_mw.moe_float` on a graph with routed experts (an `Op::MoeFfn`): every
/// one-row `Linear` of it, and an MTP verify batch's (which must score as one row does), then skips
/// the int8 decode GEMVs, exactly as `mmv_mw.decode_int8 = false` makes every graph do. Off,
/// the graph is not asked; on, the answer is memoized on the graph
/// (`Graph::has_routed_experts`), so a path that lowers every token does not rescan its ops.
///
/// The graph asked is the one compiled into the plan, which is not always the whole forward: the
/// multi-GPU wrappers compile segments of it (`crate::multi::segment`) and the seam's
/// layer-major prefill builds layer spans. Each sets `Graph::part_of_routed` from the whole, so a
/// part without an `Op::MoeFfn` still answers for the model.
fn moe_decode_float(be_: &VulkanBackend, graph: &Graph) -> bool {
    be_.tuning().mmv_mw_moe_float && graph.has_routed_experts()
}

/// The int8 decode GEMV tier: whether a one-row `Linear` of `dt` quantizes its activations to
/// int8 and takes `linear_mmv_mrow` at rows=1, the same kernel and reduction as the m>=3 verify
/// tier (`native_mmv_mrow.comp`), or falls through to the dequantizing float GEMVs. `true` only on
/// a device with an int8 dot, for a format the tuning parameter `mmv_mw.decode_int8` turns on
/// ([`crate::tuning::Tuning::mmv_decode_int8`]), at a shape past the size floor that has a build.
///
/// Why an int8 decode tier: on wave32-native GPUs (NVIDIA/Intel) the scalar-dequant decode GEMV is
/// bound by its f32 dequant ALU and register pressure, not by the reduction, so no reshaping of
/// it reaches the memory bandwidth; dotting the raw int8 blocks does.
///
/// Why per format: the int8 tier pays a per-dispatch activation-quantize pass and saves the
/// weight-unpack ALU. `mmv_mw.decode_int8`'s generic default is on for all 12 `Axis::Dtype`
/// formats (`q4_k`, `q6_k`, `q2_k`, `q3_k`, `q5_k`, `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`,
/// `iq4_nl`, `q2_0`) after cross-tier measurements on RX 7900 XTX, Raphael iGPU, Intel Xe1, and
/// NVIDIA MX550 showed decode wins across the board (`tuning/families.rs`). Table rows override
/// the default per device class: `radv-rdna4-q4k-decode-float` turns Q4_K off on RDNA4 under
/// RADV, where the float GEMV is the faster one (`tuning/table.toml`). The measurements behind
/// each choice are in the CHANGELOG and `docs/perf/results.md`.
///
/// Why rows=1 of the verify kernel and not `native_mmv_mw.comp`: two int8 kernels that quantize
/// the same activations and dot the same integers still differ when their cross-sub-block
/// summation order differs, enough to flip an occasional greedy argmax between plain decode and
/// an MTP verify batch. "Both streams int8" is necessary but not sufficient; the two must be
/// bit-identical at the same position. A row's math in `native_mmv_mrow.comp` depends only on its
/// own activation slice, never on `rows`, so decode and verify are bit-identical by construction
/// (`mmv_row1_bit_identical`). No decode tier dispatches `native_mmv_mw.comp` on any vendor; only
/// its parity tests do.
///
/// Symmetry (MTP verify only): the same parameter gates every format's entry into the m>=3 int8
/// `mrow` kernel for an MTP-verify batch (`Graph::mtp_verify`, see [`mrow_int8_dtype_ok`]'s
/// `verify` arm), so a format is int8 in both the decode and the verify stream or in neither; one
/// int8 and the other float is the bug class that broke Q5_K token identity. Ordinary prefill is
/// not gated by it at all (it reads `mmv_mrow.prefill_int8`, whose default,
/// [`mrow_int8_prefill_dtypes`], is a superset of this one's default: prefill has no bit-identity
/// partner to protect). The MTP-verify half is dormant while the speculative path is parked
/// (`infr_llama::mtp::mtp_enabled`); the invariant and its unit guard stay green so re-enabling MTP
/// is a policy question.
///
/// `INFR_TUNE=mmv_mw.decode_int8=true` puts every format with an int8 decode arm (all 13) on the
/// tier on any device, for A/B measurement of the decode and MTP-verify tier only (ordinary prefill
/// is unaffected); `mmv_mw.decode_int8=false` takes every one off (prefill is controlled by
/// `mmv_mrow.prefill_int8` and the general `INFR_NO_MMV`/`INFR_NO_MROW` kill switches instead), and
/// `mmv_mw.decode_int8@<format>` one format. Both streams read the one parameter, so the A/B
/// escapes stay symmetric too.
fn mmv_mw_choice(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    in_f: usize,
    out_f: usize,
    res: bool,
) -> bool {
    if !caps.i8_dot || !t.mmv_decode_int8(dt) {
        return false;
    }
    // Enforce the 32-element K alignment and the optional element-count floor (`mmv_mw.min_elems`,
    // default 0 = no floor unless raised by a device row or override to keep tiny projections on
    // the float GEMV).
    if !in_f.is_multiple_of(32) || in_f.saturating_mul(out_f) < t.mmv_mw_min_elems {
        return false;
    }
    // SPIR-V existence gate: the rows=1 path dispatches exactly the build this lookup names (same
    // knobs, same residual flag), so `true` here can never reach a variant the recorder lacks —
    // the residual builds exist only under `mmv_m4`, and not for every dtype.
    crate::recorder::mmv_mrow_variant(vk, dt, 1, in_f, res, crate::recorder::MmvO4::of(t)).is_some()
}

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

/// Pool tags of the `quant_q8` outputs `(codes, block scales, block sums)` the decode tier
/// (`m == 1`) and the multi-row verify tier each own: the two tiers keep separate pool and memo
/// tags.
const Q8_TAGS_DECODE: (&str, &str, &str) = ("mmv_qa", "mmv_dact", "mmv_sact");
const Q8_TAGS_VERIFY: (&str, &str, &str) = ("mmvr_qa", "mmvr_dact", "mmvr_sact");

/// The pooled `quant_q8` outputs of one activation matrix, as pool keys (only the `exp_int8`
/// `kq_warp` arms use [`quant_q8_pooled`] so far; `B-QUANT-Q8-POOLED-REUSE`).
struct Q8Act {
    qa: (&'static str, usize),
    dact: (&'static str, usize),
    sact: (&'static str, usize),
}

/// Get-or-alloc the three `quant_q8` outputs for `m` rows of `in_f` and, unless `reuse` says the
/// same `x` was already quantized into them, record the quantize.
#[allow(clippy::too_many_arguments)]
fn quant_q8_pooled(
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    xb: &dyn Buffer,
    m: usize,
    in_f: usize,
    tags: (&'static str, &'static str, &'static str),
    reuse: bool,
) -> Result<Q8Act> {
    let nblk = in_f / 32;
    let act = Q8Act {
        qa: pooled(pool, be_, tags.0, m * in_f)?,
        dact: pooled(pool, be_, tags.1, m * nblk * 2)?,
        sact: pooled(pool, be_, tags.2, m * nblk * 2)?,
    };
    if !reuse {
        rec.quant_q8(
            xb,
            pool[&act.qa].as_ref(),
            pool[&act.dact].as_ref(),
            pool[&act.sact].as_ref(),
            m,
            in_f,
        );
    }
    Ok(act)
}

/// Small-m MoE scratch handle: a pooled `(tag, bytes)` key (the default — rides the per-execute
/// `pool`, so ALL MoE layers share one buffer per tag and the alloc happens at most once), or an
/// owned per-layer zero-filled `Backend::alloc` under the `INFR_NO_MOE_SM_POOL=1` escape. Resolve
/// with [`SmB::get`] at each use site (immutable pool indexing, same discipline as the batched
/// arm's `pool[&k]`); the owned variant is drained into `transient` via [`SmB::into_transient`] so
/// it outlives `rec.finish()` (pooled buffers are moved into `transient` at the end of the loop).
enum SmB {
    Pool((&'static str, usize)),
    Own(Box<dyn Buffer>),
}

impl SmB {
    fn get<'a>(&'a self, pool: &'a ScratchPool) -> &'a dyn Buffer {
        match self {
            SmB::Pool(k) => pool[k].as_ref(),
            SmB::Own(b) => b.as_ref(),
        }
    }

    /// Move an owned (escape-path) buffer into `transient` so the recording can't reference a freed
    /// buffer. Pooled buffers are owned by `pool` (drained into `transient` at the end of the loop),
    /// so `Pool` is a no-op here.
    fn into_transient(self, transient: &mut Vec<Box<dyn Buffer>>) {
        if let SmB::Own(b) = self {
            transient.push(b);
        }
    }
}

/// Allocate one small-m MoE scratch buffer of `elems` f32/u32 elements: pooled uninit by default
/// (every buffer is fully written before it is read within the op — see the small-m arm's scratch
/// doc for the per-buffer argument), or a fresh calloc-contract `Backend::alloc` when `no_pool`
/// (the `INFR_NO_MOE_SM_POOL=1` A/B escape — each device-local zero-fill costs a one-shot submit +
/// queue_wait_idle, the exact per-layer overhead pooling kills).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn sm_buf(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    no_pool: bool,
    tag: &'static str,
    elems: usize,
) -> Result<SmB> {
    if no_pool {
        Ok(SmB::Own(
            be_.alloc((elems * 4).max(4), BufferUsage::Activations)?,
        ))
    } else {
        Ok(SmB::Pool(pooled(pool, be_, tag, elems * 4)?))
    }
}

/// Per-execute Dynamic-attention shared state: ONE attn_live prologue + ONE pm/pl/pacc split
/// scratch set per distinct (nh, hd, chunk, n_chunks, window, gqa) attention shape (see `lower_op`'s
/// `dyn_args`). Uniform models (qwen3) have exactly one; gemma alternates SWA/global layers (and
/// gemma4-12b alternates hd 256/512), so the contexts live in a small Vec looked up by key —
/// same-key layers share one prologue dispatch and one scratch set.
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
/// (`linear_res.comp`) does f16 arithmetic, so an f16 weight stays unfused there and its Linear
/// takes the `linear_f16_noext` GEMV, followed by the standalone Add.
fn linear_add_weight_ok_no_f16(dt: infr_core::DType) -> bool {
    native_dense_supported(dt)
}
static LINEAR_ADD_WEIGHT_OK_NO_F16: fn(infr_core::DType) -> bool = linear_add_weight_ok_no_f16;

/// This adapter's [`FusionCfg`](infr_core::fusion::FusionCfg): the `Linear→Add` residual fusion
/// (`INFR_NO_FUSE_ADD` hatch) and the `Rope/QkNormRope→WriteKv` KV-write fusion. The adapter
/// hands it to `plan_fusions`, which returns the fused op indices and the absorbed ops to skip.
fn fusion_cfg(be_: &VulkanBackend) -> infr_core::fusion::FusionCfg<'static> {
    infr_core::fusion::FusionCfg {
        linear_add: Some(infr_core::fusion::LinearAddCfg {
            weight_ok: if be_.caps().f16 {
                &LINEAR_ADD_WEIGHT_OK
            } else {
                &LINEAR_ADD_WEIGHT_OK_NO_F16
            },
            // `INFR_NO_FUSE_ADD` (config `kernels.vulkan.fuse_add`, positive polarity): PRESENCE
            // of the env key — including `INFR_NO_FUSE_ADD=0` — turns the fold off.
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
///   [`execute_static`] for a graph only the configuration keeps off the replay
///   ([`graph_decode_refusal`] is `None`), so its decode has the replay's bits.
enum RopeMode<'a> {
    Static(&'a HashMap<u32, usize>),
    Dynamic(&'a dyn Buffer),
}

/// `attn_combine.comp` indexes `shared float wexp[ATTN_MAX_CHUNKS]` by chunk, so a split-K
/// dispatch with a larger chunk COUNT is an OOB shared-memory write. This is the device fact the
/// shared [`infr_core::tier::cap_chunk_count`] / [`infr_core::tier::baked_chunk`] policy is
/// parameterized by.
pub(crate) const ATTN_MAX_CHUNKS: usize = 1024;

/// `attn_partial.comp` stages one chunk's scores in `shared float sc[ATTN_PARTIAL_MAX_CHUNK]`, so a
/// chunk of more keys is an OOB shared-memory write. Every chunk size the adapter hands that kernel
/// is capped here first (the count then rises to cover the span); a span past
/// `ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS` keys fits neither cap and does not take the split-K
/// kernel. `attn_partial_chunk_bound_matches_host` keeps the shader's copy in step.
pub(crate) const ATTN_PARTIAL_MAX_CHUNK: usize = 1024;

/// The rows-batched split-K tier (`attn_partial_mrows_c256`) stages its chunk scores in a shared
/// array sized by its `-DSC_MAX` build define (`build.rs`): its fixed chunk, and its bound.
pub(crate) const ATTN_MROWS_CHUNK: usize = 256;

/// Whether a prefill of `rows` query rows over a `kv_len`-deep cache takes the coopmat flash
/// prefill: [`small_m_deep_covers`] with the coopmat floor `attn_flash.min_head_rows`. The rest of
/// `flash_geom` — head size, the KV read fitting the cache, the exact scale, the tensor kinds — is
/// checked at the call site against the graph.
fn flash_prefill_covers(rows: usize, nkv: usize, kv_len: usize, t: &crate::tuning::Tuning) -> bool {
    small_m_deep_covers(rows, nkv, kv_len, t.flash_min_head_rows, t)
}

/// The query rows from which per-row split-K stops being the default tier of a static attention:
/// flash (and, past it, non-FA) always admits this many rows, and `split_ok` serves fewer. Ring,
/// capacity-limited and canvas shapes still take split-K above it.
const SPLIT_K_ROW_LIMIT: usize = 64;

/// The bytes of the two scratch buffers the non-FA coopmat prefill binds whole for a chunk, as
/// `(scores, split-K PV partials)`: the `[nh, mpad, kv_pad]` score tile of `score_bytes` a score
/// (4 for f32, 2 for the f16-score build; the softmax overwrites it with its f16 probabilities)
/// and the f32 partial outputs of up to [`crate::tuning::ATTN_PREFILL_MAX_SPLITS`] splits.
fn nonfa_scratch_bytes(
    nh: usize,
    rows: usize,
    kv_len: usize,
    hd: usize,
    score_bytes: usize,
) -> (usize, usize) {
    let mpad = rows.div_ceil(64) * 64;
    let kv_pad = kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE;
    (
        nh * mpad * kv_pad * score_bytes,
        crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize * mpad * nh * hd * 4,
    )
}

/// Whether both non-FA scratch buffers fit one descriptor binding of `range` bytes
/// (`maxStorageBufferRange`). Past it the chunk takes another tier, since `pooled` refuses the
/// buffer and the whole forward with it.
fn nonfa_scratch_fits(
    nh: usize,
    rows: usize,
    kv_len: usize,
    hd: usize,
    score_bytes: usize,
    range: u64,
) -> bool {
    let (scores, partials) = nonfa_scratch_bytes(nh, rows, kv_len, hd, score_bytes);
    scores.max(partials) as u64 <= range
}

/// What serves a prefill chunk that passes every other gate of the non-FA coopmat tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NonfaRoute {
    /// The tier with f32 scores, 4 bytes a score of scratch.
    Nonfa,
    /// Split-K (`attn_partial`, f32 scores), for a tile too big to bind whose partials bind.
    SplitK,
    /// The tier with f16 scores, 2 bytes a score: the layout the tier had before its scores went
    /// f32, for a tile and partials neither of which bind otherwise.
    NonfaF16,
    /// Nothing that binds: the forward goes on to the tiers below, and fails as it always did
    /// where the f16 tile does not bind either.
    AttnKv,
}

/// The route of a chunk of `rows` queries over `kv_len` keys (`span` of them read by split-K, which
/// takes the fixed `batched` chunk when the rows-batched tier is on) for a binding of `range`
/// bytes: the f32 tile where it binds, else split-K where its partials bind, else the f16 tile.
fn nonfa_route(
    nh: usize,
    rows: usize,
    kv_len: usize,
    hd: usize,
    span: usize,
    batched: bool,
    range: u64,
) -> NonfaRoute {
    if nonfa_scratch_fits(nh, rows, kv_len, hd, 4, range) {
        return NonfaRoute::Nonfa;
    }
    let (base, max) = if batched {
        (ATTN_MROWS_CHUNK, ATTN_MROWS_CHUNK)
    } else {
        (
            nonfa_refused_split_chunk(span, rows, nh, hd, range),
            ATTN_PARTIAL_MAX_CHUNK,
        )
    };
    let chunk = split_k_chunk_count_cap(span, base);
    let partials = (rows * nh * span.div_ceil(chunk) * hd * 4) as u64;
    if chunk <= max && span > chunk && partials <= range {
        NonfaRoute::SplitK
    } else if nonfa_scratch_fits(nh, rows, kv_len, hd, 2, range) {
        NonfaRoute::NonfaF16
    } else {
        NonfaRoute::AttnKv
    }
}

/// Whether the split-K tier serves a static attention the coopmat tiers do not take: few rows, a
/// canvas mask, a ring past its wrap, a cache short of the non-FA tile read, or a non-FA score
/// tile too big to bind (`nonfa_too_big`). Without it the last case would fall to the scalar
/// `attn_kv`, which at prefill row counts is a device loss.
fn split_k_forced(
    rows: usize,
    canvas: bool,
    ring_past: bool,
    cap_short: bool,
    nonfa_too_big: bool,
) -> bool {
    rows < SPLIT_K_ROW_LIMIT || canvas || ring_past || cap_short || nonfa_too_big
}

/// The smallest key chunk from the fixed 512 up, doubling to [`ATTN_PARTIAL_MAX_CHUNK`], whose
/// split-K accumulator partials (`split_pacc`, `[rows, nh, span.div_ceil(chunk), hd]` f32) fit one
/// descriptor binding of `range` bytes. A chunk the non-FA tier refuses for its score tile can be
/// deep enough that the 512-key chunk's partials do not fit either; the largest chunk is returned
/// when none does, and the allocation then fails as it would for any too-deep split-K.
fn nonfa_refused_split_chunk(span: usize, rows: usize, nh: usize, hd: usize, range: u64) -> usize {
    let partials = |chunk: usize| (rows * nh * span.div_ceil(chunk) * hd * 4) as u64;
    let mut chunk = 512;
    while chunk < ATTN_PARTIAL_MAX_CHUNK && partials(chunk) > range {
        chunk *= 2;
    }
    chunk
}

/// Whether a chunk the non-FA tier could not serve at all (`NonfaRoute::AttnKv`) is also past
/// split-K's reach because the chunk count cap pushed its chunk past the kernel's stage bound
/// (`chunk > chunk_max`): the forward then fails with an error (as the tiers below fail where
/// the f16 tile does not bind either, as they did before the 4-byte tile), not in the scalar
/// `attn_kv`, which at prefill row counts is a device loss.
fn nonfa_unserved(route: Option<NonfaRoute>, chunk: usize, chunk_max: usize) -> bool {
    route == Some(NonfaRoute::AttnKv) && chunk > chunk_max
}

/// Whether a split-K prefill of many rows takes the fixed 512-key chunk, not the adaptive policy,
/// whose ~32 chunks would balloon the `[rows, nh, n_chunks, hd]` partials.
fn split_k_fixed_chunk(rows: usize, ring_past: bool, cap_short: bool, nonfa_too_big: bool) -> bool {
    (ring_past || cap_short || nonfa_too_big) && rows >= SPLIT_K_ROW_LIMIT
}

/// Whether an attention of `rows` query rows must stay on the split-K tier with the decode chunk
/// floor ([`crate::attn_chunk::uses_decode_floor`]): an MTP-verify batch (`Graph::mtp_verify`)
/// whose rows must bit-match the plain decode step, which no other tier's accumulation order does.
/// The decode floor serves only the rows `split_ok` takes, so a verify batch from
/// [`SPLIT_K_ROW_LIMIT`] rows up (the MTP prime over a whole prompt) keeps its ordinary route.
fn keeps_decode_split(rows: usize, mtp_verify: bool) -> bool {
    mtp_verify && rows < SPLIT_K_ROW_LIMIT
}

/// [`flash_prefill_covers`] for a graph, less the MTP-verify batches [`keeps_decode_split`] names.
/// The default `attn_flash.min_rows` already admits those from 8 rows at depth, and a lowered
/// floor admits fewer.
fn flash_prefill_admits(
    rows: usize,
    nkv: usize,
    kv_len: usize,
    mtp_verify: bool,
    t: &crate::tuning::Tuning,
) -> bool {
    !keeps_decode_split(rows, mtp_verify) && flash_prefill_covers(rows, nkv, kv_len, t)
}

/// The row floor both flash prefill tiers share: [`SPLIT_K_ROW_LIMIT`] rows always; fewer rows from
/// `attn_flash.min_rows` once `kv_len` reaches `attn_flash.min_kv_deep` and the `rows * nkv`
/// tiles the per-chunk cost is paid over reach `min_head_rows` (each tier's own parameter), since
/// too few tiles leave most of the GPU idle where the split-K tier spreads the keys instead.
fn small_m_deep_covers(
    rows: usize,
    nkv: usize,
    kv_len: usize,
    min_head_rows: usize,
    t: &crate::tuning::Tuning,
) -> bool {
    rows >= SPLIT_K_ROW_LIMIT
        || (rows >= t.flash_min_rows
            && kv_len >= t.flash_min_kv_deep
            && rows.saturating_mul(nkv) >= min_head_rows)
}

/// The KV format the coopmat flash prefill decodes in-kernel (dequant-in-flash), or `None` for the
/// `dequant_kv_f16` prepass: the flash geometry must hold, K and V must share one GGUF low-bit block
/// format (`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`, the native_decode `dqblk` substrate; Q8_0's planar cache
/// and iq4_nl's codebook stay on the prepass — see attn_flash_partial.comp / build.rs), and
/// `attn_flash.dequant` must be on.
fn flash_dequant_fmt(
    t: &crate::tuning::Tuning,
    flash_geom: bool,
    kdt: infr_core::DType,
    vdt: infr_core::DType,
) -> Option<infr_core::DType> {
    use infr_core::DType::{Q4_0, Q4_1, Q5_0, Q5_1};
    (flash_geom && kdt == vdt && matches!(kdt, Q4_0 | Q4_1 | Q5_0 | Q5_1) && t.flash_dequant)
        .then_some(kdt)
}

/// The coopmat flash prefill's shared-memory staging mode: dequant-in-flash wins (`deq_fmt`, from
/// [`flash_dequant_fmt`]), else the f16 stage where the flash geometry holds and `attn_flash.stage`
/// is on, else the direct read.
fn flash_stage_mode(
    t: &crate::tuning::Tuning,
    flash_geom: bool,
    deq_fmt: Option<infr_core::DType>,
) -> crate::recorder::FlashStage {
    if let Some(dt) = deq_fmt {
        crate::recorder::FlashStage::Dequant(dt)
    } else if flash_geom && t.flash_stage {
        crate::recorder::FlashStage::Stage
    } else {
        crate::recorder::FlashStage::Off
    }
}

/// Whether the coopmat flash prefill reads the KV cache by device address (the `_bda` builds):
/// only on the direct-read `Off` stage (the staged and dequant builds have no BDA arm), and only
/// where `attn_flash.kv_bda` opts in.
fn flash_kv_bda(t: &crate::tuning::Tuning, stage: crate::recorder::FlashStage) -> bool {
    matches!(stage, crate::recorder::FlashStage::Off) && t.flash_kv_bda
}

/// Whether static attention takes the non-coopmat flash tier (`attn_nc_fa`): the coopmat tier's
/// row floor ([`small_m_deep_covers`]) with its own `attn_nc_fa.min_head_rows`, since this
/// kernel's tiles fill a GPU differently, plus the shapes it has builds for.
fn nc_fa_admits(
    rows: usize,
    nkv: usize,
    hd: usize,
    kv_len: usize,
    f16_coopmat: bool,
    canvas: bool,
    kv_q8: bool,
    nc_fa_enabled: bool,
    mtp_verify: bool,
    t: &crate::tuning::Tuning,
) -> bool {
    !f16_coopmat
        && !keeps_decode_split(rows, mtp_verify)
        && small_m_deep_covers(rows, nkv, kv_len, t.attn_nc_fa_min_head_rows, t)
        && !canvas
        && hd.is_multiple_of(4)
        && hd <= 512
        && !kv_q8
        && nc_fa_enabled
}

/// Flash-decoding split-K chunk policy: ~32 chunks/head, each 64..[`ATTN_PARTIAL_MAX_CHUNK`] keys,
/// floor-rounded (the measured Vulkan `attn_partial` shape — see
/// [`infr_core::tier::ChunkRounding`] for why the rounding is config and not a shared constant).
/// Decode rows, and the MTP verify rows that must match them, take the same shape with the floor of
/// the tuning parameter `attn_split.decode_min_chunk` and the ceiling
/// `crate::attn_chunk::ATTN_DECODE_MAX_CHUNK` (512, matching `attn_decode.comp`'s `SC_MAX`).
///
/// The ceiling is the kernel's own stage bound rather than a smaller policy cap. It used to be 512,
/// which a span of 16k keys already reaches: every deeper short prefill then ran twice as many
/// chunks as the target asks for, and a 4/8/16-row turn at 32k spent 92% of its device time in
/// `attn_partial_bda` at half the throughput it could reach. Letting the chunk keep growing to the
/// bound, measured on the RX 7900 XTX under RADV on Qwen3-1.7B Q4_K_M at d=32000: pp8 180.6 ->
/// 286.1 t/s, pp4 159 -> 300.2, pp16 202 -> 352.8, with decode (its own floor) and shallow prefill
/// unchanged (`B-SHORT-TURN-DEPTH`).
pub(crate) const ATTN_SPLIT: infr_core::tier::AttnSplitCfg = infr_core::tier::AttnSplitCfg {
    target_chunks: 32,
    min_chunk: 64,
    max_chunk: ATTN_PARTIAL_MAX_CHUNK,
    rounding: infr_core::tier::ChunkRounding::Down,
};

/// Whether static attention takes the rows-batched split-K tier (`attn_partial_mrows_c256`; see the
/// adapter's `batched_attn`) under `attn_mrows.mode`: `off` never, `force` bypassing the heuristic
/// (`attn_mrows.min_rows`, `attn_mrows.min_kv`, and the `hd == 128` `attn_flash.min_head_rows`
/// window), `auto` where that heuristic admits the shape. The tier's fixed [`ATTN_MROWS_CHUNK`]
/// covers at most [`ATTN_MAX_CHUNKS`] chunks, so a longer span is left to the per-row split-K grid,
/// whose chunk grows to its own bound; past that bound too, every tier declines and the scalar
/// kernel runs. An MTP-verify batch [`keeps_decode_split`] names is never admitted, in any mode.
fn batched_attn_ok(
    rows: usize,
    nkv: usize,
    hd: usize,
    kv_len: usize,
    att_cap_rows: usize,
    canvas: bool,
    kv_q8: bool,
    mtp_verify: bool,
    t: &crate::tuning::Tuning,
) -> bool {
    use crate::tuning::AttnMrowsMode as Mode;
    rows >= 2
        // An MTP-verify batch scores its rows as the decode step does (the decode chunk floor);
        // this tier's fixed chunk would move the result's last bits, under `force` as well.
        && !keeps_decode_split(rows, mtp_verify)
        && hd <= 128
        && kv_len <= att_cap_rows // the mrows kernel has no ring row mapping
        && kv_len <= ATTN_MROWS_CHUNK * ATTN_MAX_CHUNKS
        && !canvas
        && !kv_q8
        && t.attn_mrows_mode != Mode::Off
        && (t.attn_mrows_mode == Mode::Force
            || (kv_len >= t.attn_mrows_min_kv
                && (rows >= t.attn_mrows_min_rows
                    // Fewer KV heads than the flash prefill's floor wants
                    // (`flash_prefill_covers`'s `rows * nkv >= attn_flash.min_head_rows`) leaves 8
                    // rows on the per-row split-K grid, which re-reads the whole K/V once a row.
                    // Measured on Qwen3-30B-A3B at d=32000, pp8: 113.8 t/s there against 139.5
                    // with this tier (+22.6%), and the flash tier still wins where it is eligible,
                    // so the wider floor only reaches that shape.
                    || (rows >= 8
                        && hd == 128
                        && rows.saturating_mul(nkv) < t.flash_min_head_rows))))
}

/// The DiffusionGemma canvas split-K chunk: the canvas span cut into ~`n` chunks (the
/// `attn_canvas.chunks` tuning parameter, at least 1, so the division is safe), below `kv_len` so the split has at least two chunks, and never past the
/// `attn_partial` bound — a longer canvas takes more chunks, not longer ones.
fn canvas_chunk(kv_len: usize, n: usize) -> usize {
    kv_len
        .div_ceil(n)
        .min(kv_len - 1)
        .clamp(1, ATTN_PARTIAL_MAX_CHUNK)
}

/// Cap the static split-K attention chunk COUNT so `n_chunks = span.div_ceil(chunk) <= 1024` (see
/// [`ATTN_MAX_CHUNKS`]). Raises the chunk floor to `span.div_ceil(1024)`; only bites when
/// `span > 512*1024` (≈524k keys, reachable under `INFR_KV_OVERFLOW` huge ctx). Below that it
/// returns `chunk` unchanged, so the recorded dispatch is byte-identical for every realistic span.
fn split_k_chunk_count_cap(span: usize, chunk: usize) -> usize {
    infr_core::tier::cap_chunk_count(span, chunk, ATTN_MAX_CHUNKS)
}

/// Narrow-n deep-k split-K count for the coopmat-warp prefill GEMM (see the resident native-dense
/// arm's split-K comment in `lower_op`): a plain tile's grid underfills the device for narrow-n
/// (`n=1024` → 64 wgs on a 96-wg part), so split k across enough extra workgroups to fill, with a
/// fixed-order reduce. Returns 1 (direct tile, no partials round-trip) for wide/filled shapes.
/// Shared by `quant_linear`'s coopmat warp tile and `float_linear`'s F16 split-K arm, resident
/// and streamed alike.
///
/// `window` is [`split_k_window`]: a GEMM whose plain tile grid is below that many workgroups
/// splits, aiming at twice it.
fn split_k_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    window: usize,
    min_k: usize,
    max_splits: usize,
) -> usize {
    let narrow_grid = m.div_ceil(64) * (out_f / 128).max(1);
    let below = window;
    if out_f.is_multiple_of(128) && in_f >= min_k && narrow_grid < below {
        (below.saturating_mul(2) / narrow_grid)
            .checked_next_power_of_two()
            .unwrap_or(usize::MAX)
            .clamp(1, max_splits)
    } else {
        1
    }
}

/// [`split_k_plan`] evaluated from `t`'s resolved tuning parameters and `compute_units`.
fn split_k_plan_for(
    t: &crate::tuning::Tuning,
    compute_units: u32,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> usize {
    split_k_plan(
        m,
        in_f,
        out_f,
        split_k_window(t, compute_units),
        t.split_k_min_k,
        t.split_k_max_splits,
    )
}

/// [`split_k_plan`]'s window: `max(split_k.fixed_grid, split_k.fill_per_cu · compute_units)`
/// with `split_k.scale_by_cu` on, else the fixed window alone — so a CU count can only widen it,
/// never shrink it below the fixed window every device ran before. `scale_by_cu` is off by
/// default and on only where the table's `amd-proprietary-split-k` row matches: the AMD
/// proprietary driver, the only driver the scaled window was measured on. RADV (where the fixed
/// window was tuned), NVIDIA and Intel stay on the fixed window until someone measures them
/// (docs/backlog.md B-NVSHAPE-CORECOUNT says what to run).
fn split_k_window(t: &crate::tuning::Tuning, compute_units: u32) -> usize {
    let cu = if t.split_k_scale_by_cu {
        compute_units as usize
    } else {
        0
    };
    t.split_k_fixed_grid
        .max(t.split_k_fill_per_cu.saturating_mul(cu))
}

impl VulkanBackend {
    /// How many K splits the split-K warptile takes for an `m` x `in_f` → `out_f` prefill GEMM on
    /// this device (1 = none): `split_k_plan` at this device's compute-unit window, the decision
    /// the `Op::Linear` dispatch consults. Public so a route test reads it instead of restating it.
    pub fn split_k_splits(&self, m: usize, in_f: usize, out_f: usize) -> usize {
        split_k_plan_for(self.tuning(), self.caps().compute_units, m, in_f, out_f)
    }
}

/// The int8 cooperative-matrix K-quant (`Q2_K`–`Q6_K`) / `Q2_0` / `PQ2_0` / `IQ4_NL` / `IQ4_XS` /
/// legacy (`Q8_0`, `Q4_0`, `Q4_1`) prefill GEMM tile for a Linear (`native_gemm_i8cm_kq.comp`), or
/// `None` when the shape is off every tile and the GEMM it would otherwise take runs (the f16
/// coopmat GEMM, or for `Q4_K` the dp4a mmq GEMM where no warp tile fits). The caller has already
/// checked the device (`VulkanBackend::i8cm_kq_ready`). The large tile reuses each staged block
/// across four times the outputs of the medium one, so it wins once its grid alone fills the
/// device; below that the medium tile's fourfold grid is what keeps the CUs busy.
fn i8cm_kq_choice(
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    compute_units: u32,
    l_fill_per_cu: usize,
) -> Option<crate::gemm::I8cmTile> {
    use crate::gemm::I8cmTile;
    use infr_core::DType::{Iq4Nl, Iq4Xs, Pq2_0, Q2K, Q2_0, Q3K, Q4K, Q4_0, Q4_1, Q5K, Q6K, Q8_0};
    let align = match dt {
        Q4K | Q5K | Q6K | Q3K | Q2K | Iq4Xs => 256,
        Pq2_0 => 128,
        Q2_0 => 64,
        Q8_0 | Q4_0 | Q4_1 | Iq4Nl => 32,
        _ => return None,
    };
    if !in_f.is_multiple_of(align) || !w_off.is_multiple_of(align) {
        return None;
    }
    let k_ok = |t: I8cmTile| (in_f / 32).is_multiple_of(t.k_blocks());
    let grid = |t: I8cmTile| m.div_ceil(t.tokens()) * (out_f / t.rows());
    let tile = if out_f.is_multiple_of(I8cmTile::L.rows())
        && k_ok(I8cmTile::L)
        && grid(I8cmTile::L) >= l_fill_per_cu.saturating_mul(compute_units as usize)
    {
        I8cmTile::L
    } else if out_f.is_multiple_of(I8cmTile::M.rows()) && k_ok(I8cmTile::M) {
        I8cmTile::M
    } else if out_f.is_multiple_of(I8cmTile::L.rows()) && k_ok(I8cmTile::L) {
        I8cmTile::L
    } else {
        return None;
    };
    // The kernel reads its tile from a 1-D workgroup id; a grid past the guaranteed
    // `maxComputeWorkGroupCount[0]` stays on the f16 GEMM rather than truncate.
    (grid(tile) <= Recorder::MAX_GROUP_COUNT_X as usize).then_some(tile)
}

/// The coopmat-warp prefill GEMM tile selection of `quant_linear`'s coopmat tier: the A_GLOBAL
/// f16-A cast, the narrow-n split-K (`split_k_plan`), or the direct tile — reading the weight from
/// `w_addr` (the resident weight's BDA, or the streamed pool-arena base). Callers pass the padded
/// `out` (see `with_padded_dst`).
#[allow(clippy::too_many_arguments)]
fn native_warp_gemm(
    be_: &VulkanBackend,
    dt: infr_core::DType,
    w_addr: u64,
    w_off: usize,
    xb: &dyn Buffer,
    out: &dyn Buffer,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
) -> Result<()> {
    // A_GLOBAL: convert A to f16 ONCE (a cheap cast-copy — the warp kernels rounded A to f16 in
    // their staging loop anyway, so numerics are identical) and let the warptiles coopMatLoad it
    // straight from global. Dropping the As stage shrinks LDS to Bs-only → higher occupancy.
    // `gemm_warp.direct_a`: skip the store_f16 pass — the _direct kernel variants read f32
    // activations directly and cast to f16 in As staging (saves one dispatch + barrier per GEMM
    // at the cost of reintroducing As shared memory).
    // The narrow (BN=128) tiles behind the direct, A_GLOBAL and split-K routes stage k 64 at a
    // time with no tail guard, so an `in_f` that is only a multiple of 32 must take
    // `matmul_native_off`, which falls back to a BK=32 tile.
    let k64 = in_f.is_multiple_of(64);
    let direct_a = be_.tuning().gemm_warp_direct_a;
    let use_direct = direct_a
        && out_f.is_multiple_of(128)
        && k64
        && crate::gemm::native_gemm_warp_n128_direct_kernel_name(dt).is_some();
    let use_ag = !use_direct
        && out_f.is_multiple_of(128)
        && k64
        && crate::gemm::native_gemm_warp_ag_kernel_name(dt).is_some()
        && be_.cfg().kernels.vulkan.gemm_warp;
    let a16 = if use_ag {
        let mpad = m.div_ceil(64) * 64;
        let key = pooled(pool, be_, "lin_a16", mpad * in_f * 2)?;
        rec.store_f16(xb, pool[&key].as_ref(), m * in_f, 0);
        Some(key)
    } else {
        None
    };
    let splits = be_.split_k_splits(m, in_f, out_f);
    if splits > 1 && k64 && crate::gemm::native_gemm_warp_sk_kernel_name(dt).is_some() {
        let mpad = m.div_ceil(64) * 64;
        let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
        let a: &dyn Buffer = match &a16 {
            Some(k16) => pool[k16].as_ref(),
            None => xb,
        };
        rec.matmul_native_splitk(
            dt,
            a,
            w_addr,
            w_off,
            pool[&pk].as_ref(),
            out,
            m,
            in_f,
            out_f,
            splits,
            a16.is_some(),
        );
    } else if use_direct {
        rec.matmul_native_f32a(dt, xb, w_addr, w_off, out, m, in_f, out_f);
    } else if let Some(k16) = &a16 {
        rec.matmul_native_f16a(dt, pool[k16].as_ref(), w_addr, w_off, out, m, in_f, out_f);
    } else {
        rec.matmul_native_off(dt, xb, w_addr, w_off, out, m, in_f, out_f);
    }
    Ok(())
}

/// The padded-dst dance shared by every tiled prefill GEMM tier (the coopmat tier and the
/// non-coopmat `nc_mmq`/`nc_fma` tier, resident and streamed): a GEMM may write up to `ceil(m/64)*64` rows
/// (some tiles store their pad rows, the dp4a K-quant GEMM does not), so an Internal (row-padded)
/// `dst` is written direct, while a non-Internal `dst` (e.g. the lm_head
/// `logits` Output) gets a padded temp the `record` closure fills, then a copy of the `m` real
/// rows back into `y`. Extracted so the three tiers stay byte-identical.
fn with_padded_dst<F>(
    be_: &VulkanBackend,
    graph: &Graph,
    rec: &Recorder<'_>,
    dst: &TensorId,
    y: &dyn Buffer,
    m: usize,
    out_f: usize,
    transient: &mut Vec<Box<dyn Buffer>>,
    record: F,
) -> Result<()>
where
    F: FnOnce(&dyn Buffer) -> Result<()>,
{
    let dst_internal = matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal);
    let eb = graph.desc(*dst).dtype.dense_bytes(1).unwrap_or(4);
    // alloc_uninit: the copy reads only the m real rows, and the GEMM writes every one of them.
    let tmp = if dst_internal {
        None
    } else {
        let mpad = m.div_ceil(64) * 64;
        Some(be_.alloc_uninit((mpad * out_f * eb).max(4), BufferUsage::Activations)?)
    };
    let out: &dyn Buffer = match &tmp {
        Some(t) => t.as_ref(),
        None => y,
    };
    record(out)?;
    if let Some(t) = tmp {
        rec.copy(t.as_ref(), 0, y, 0, m * out_f * eb);
        transient.push(t);
    }
    Ok(())
}

/// Capacity of `mla.comp`'s `shared float sq[]` — the absorbed+roped query, `kv_lora_rank +
/// qk_rope_dim` wide.
///
/// MIRRORS `#define MLA_MAX_KEY_LEN` in `shaders/mla.comp`. The shader cannot reject a dispatch
/// that does not fit, so the `Op::Mla` arm of [`lower_op`] checks it here; `mla_shader_bounds_match_host`
/// parses the shader source and fails if the two ever drift.
pub(crate) const MLA_MAX_KEY_LEN: u32 = 576;

/// Capacity of `mla.comp`'s `shared float sv[]` — the V accumulator, `kv_lora_rank` wide.
/// MIRRORS `#define MLA_MAX_KV_LORA_RANK` in `shaders/mla.comp`; see [`MLA_MAX_KEY_LEN`].
pub(crate) const MLA_MAX_KV_LORA_RANK: u32 = 512;

/// Capacity of the `shared float xs[]` head buffer in `qk_norm_rope.comp` and
/// `qk_norm_rope_interleaved.comp`. MIRRORS their `#define QK_NORM_ROPE_MAX_HD`; the
/// `Op::QkNormRope` arm of [`lower_op`] refuses a wider head, and `qk_norm_rope_bound_matches_host`
/// fails if the two drift.
pub(crate) const QK_NORM_ROPE_MAX_HD: u32 = 512;

/// Widest head the scalar `attn_kv.comp` family serves: its `q_sh` shared array, and the
/// `acc` dims its 64 threads each own. MIRRORS its `#define ATTN_KV_MAX_HD`; the `Op::Attention`
/// arm of [`lower_op`] refuses a wider head on the compressed-segment route, and
/// `attn_kv_bound_matches_host` fails if the two drift.
pub(crate) const ATTN_KV_MAX_HD: usize = 512;

/// Widest DeltaNet key head (`head_k`) the recurrence kernels' shared-memory state and row
/// buffers hold. MIRRORS `#define DN_MAX_KD` in every `deltanet*.comp` that sizes such a buffer;
/// `deltanet_bounds_match_host` fails if they drift.
const DN_MAX_KD: usize = 128;

/// The f16 coopmat fragment K extent `deltanet_prep.comp` steps the key head by — the chunked-
/// split path needs `head_k` to be a whole number of them. MIRRORS its `#define DN_PREP_KSTEP`.
const DN_PREP_KSTEP: usize = 16;

/// Can `cache` be a sliding-window RING — fewer rows than positions, written at `pos % rows`? The
/// runner ring-sizes only caches a sliding-window attention reads (`kv_ring_wanted`), so a cache
/// no `AttnMask::SlidingWindow` `Op::Attention` reads is always full-context.
fn may_be_ring_cache(graph: &Graph, cache: TensorId) -> bool {
    graph.ops.iter().any(|op| {
        matches!(op, Op::Attention { k_cache, v_cache, mask: AttnMask::SlidingWindow(_), .. }
            if *k_cache == cache || *v_cache == cache)
    })
}

/// Lower ONE graph op into the recorder. Shared by the static (`execute_static`) and record-once
/// (`record_decode_replay`) paths — only the three pos-dependent ops branch on `mode`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn lower_op(
    be_: &VulkanBackend,
    graph: &Graph,
    op_idx: usize,
    op: &Op,
    rec: &Recorder<'_>,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
    fused_kv_write: &HashMap<usize, (TensorId, usize)>,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    mode: &RopeMode,
    // The forward's live depth, for a ladder-valued `attn_split.decode_gqa_heads` on the replay
    // lowering (`RopeMode::Dynamic`); the static attention arm reads its own from the op.
    live_kv_len: usize,
    transient: &mut Vec<Box<dyn Buffer>>,
    // Per-execute Dynamic-attention contexts: the prologue args AND the pm/pl/pacc split scratch,
    // shared by every attention op of the same shape (layers are serialized by dataflow, so one
    // set per shape suffices; per-layer sets cost 28x the VRAM and added run-to-run placement
    // variance). A uniform model (qwen3) holds one entry; gemma's SWA/global alternation (and
    // gemma4-12b's hd 256/512) holds a few.
    dyn_args: &mut Vec<DynAttnCtx>,
    pool: &mut ScratchPool,
    // Quantized-activation memo: `Some((x, m, in_f, pool))` when the pooled `{pool}_*` scratch
    // (`mmvr` for the multi-row mmv, `mmv` for the m=1 int8 decode GEMV, `mmq` for the int8
    // coopmat GEMM, `mmq_nc` for the non-coopmat tier's dp4a GEMMs, whose `mmq_*` scratch is
    // padded to whole 64-row tiles) already holds `quant_q8(x)` for that shape. Consecutive same-x
    // Linears (fused-QKV offset GEMVs, gate+up, separate q/k/v GEMMs) then skip the requant —
    // which not only drops the repeated quant dispatches but removes the WAR hazard (quant
    // rewrites qa → barrier against the previous reader) that would otherwise serialize the
    // sibling Linears. `take()`n at the top of every call: ONLY the branches that fill a pool
    // restore it, so any other op in between (which may rewrite `x` — e.g. next layer's RmsNorm
    // into the same scratch id) invalidates the memo by construction, and the pool tag keeps one
    // branch from trusting the other's scratch.
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
    // Dense layer streaming (see `pager::DensePagerSession`): `Some(arena_addr)` when this op is an
    // `Op::Linear` whose weight is a streamed block — `arena_addr` is the resident slot's arena base
    // BYTE address. The pool arena is a `bufferDeviceAddress` buffer read purely by 64-bit pointer
    // (NOT a bound SSBO), so the ~4 GiB `maxStorageBufferRange` cap is gone entirely (no descriptor
    // binds it). A quantised op takes the resident routing (`quant_linear`) with the slot address
    // in place of the resident weight's, skipping the few tiers whose kernel binds the weight
    // buffer — the arena-addressed kernels are the ONLY ones a >4 GiB pool ever dispatches, which
    // is what makes dropping the caps safe. `w_off` (a fused-QKV slice offset, usually 0) rides on
    // top as a within-slot element offset. The ring→arena copy hazard is
    // ordered explicitly by `arena_stream_barrier` at the staging site (`DensePagerSession::stage`,
    // which argues why a hit needs none) — the SAME barrier covers the prefill dispatch. Every
    // other op — and every non-streamed model — passes `None` (zero change). Only the
    // `Op::Linear` arm reads it; the seam's placement admits only `linear::dense_stream_supported`
    // dtypes, and a streamed weight never takes the fused-residual peephole (filtered by
    // `unfuse_streamed_adds` before the loop, on both paths). An F16/F32 weight runs
    // `float_linear` — the resident float dispatch — at the slot address.
    wsub: Option<u64>,
    // Resident replacements for promoted paged expert banks, or `None` (see `resolve`).
    aliases: Option<&crate::pager::WeightAliases>,
) -> Result<()> {
    let memo_prev = mmv_memo.take();
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    match op {
        Op::RmsNorm {
            x,
            weight,
            dst,
            rows,
            dim,
            eps,
        } => {
            rec.rmsnorm(
                r(*x)?,
                r(*weight)?,
                r(*dst)?,
                *rows as usize,
                *dim as usize,
                *eps,
            );
        }
        Op::RmsNormAdd {
            x,
            weight,
            dst,
            rows,
            dim,
            eps,
        } => {
            rec.rmsnorm_add(
                r(*x)?,
                r(*weight)?,
                r(*dst)?,
                *rows as usize,
                *dim as usize,
                *eps,
            );
        }
        // Mean-centred LayerNorm (deepseek32's `indexer_k_norm`) — the family's one non-RMS norm.
        Op::LayerNorm {
            x,
            weight,
            bias,
            dst,
            rows,
            dim,
            eps,
        } => {
            rec.layernorm(
                r(*x)?,
                r(*weight)?,
                r(*bias)?,
                r(*dst)?,
                *rows as usize,
                *dim as usize,
                *eps,
            );
        }
        // Row-wise softmax over `dim` columns (diffusion-gemma's in-graph self-conditioning — see
        // docs/models/diffusion-gemma.md's Phase-B and the reference's `dg_canvas_embed`). `scale_buf`
        // (Some only on the DiffusionGemma denoise SC path — see its doc in `infr_core::graph`)
        // reads the scale from a device buffer instead of the push-constant `scale` field, so this
        // cached/replayed plan can vary the softmax temperature every step without rebuilding.
        Op::Softmax {
            x,
            dst,
            rows,
            dim,
            scale,
            scale_buf,
        } => match scale_buf {
            Some(sb) => rec.softmax_dyn(r(*x)?, r(*sb)?, r(*dst)?, *rows as usize, *dim as usize),
            None => rec.softmax(r(*x)?, r(*dst)?, *rows as usize, *dim as usize, *scale),
        },
        // `dst = x · Wᵀ` — dispatch by weight dtype AND row count. Decode (m=1) uses the native
        // GEMV (or f16 GEMV). Prefill (m>1) with a native-quant weight uses the TILED coopmat GEMM
        // `matmul_native` (decode each weight element ONCE, reuse across the 64-row tile) instead
        // of the GEMV (which re-reads every weight row per output row) — the prefill perf win.
        Op::Linear {
            x,
            weight,
            dst,
            m,
            in_f,
            out_f,
            w_off,
        } => {
            let (m, in_f, out_f, w_off) = (
                *m as usize,
                *in_f as usize,
                *out_f as usize,
                *w_off as usize,
            );
            // INFR_PROF_OPS sub-attribution (no-op otherwise): the vocab-sized GEMMs (lm_head
            // logits, out_f = vocab; DiffusionGemma's SC soft-embedding, in_f = vocab) are 10-100x
            // the FLOPs of a per-layer projection but land in the same "matmul_proj" bucket,
            // which made the bucket un-actionable during the DG slice-7 comparative attribution
            // (llama.cpp's perf logger itemizes per shape; ours didn't). 65536 cleanly separates
            // every real vocab (gemma 262144, qwen 151936) from every hidden/FFN width.
            if out_f >= 65536 {
                rec.label_next("lin_vocab_out");
            } else if in_f >= 65536 {
                rec.label_next("lin_vocab_in");
            }
            let (w, xb, y) = (r(*weight)?, r(*x)?, r(*dst)?);
            let dt = graph.desc(*weight).dtype;
            // An EXL3 trellis weight is resident and never streamed: the rotations around it are
            // graph ops, so this is the product in the rotated basis alone.
            if dt == infr_core::DType::Exl3 {
                if wsub.is_some() {
                    return Err(be(
                        "vulkan adapter: a streamed Linear weight is an EXL3 trellis",
                    ));
                }
                let rotated =
                    match exl3_linear::fold_of(graph, op_idx, be_.tuning().exl3_mmv_fuse_had) {
                        Some(exl3_linear::Fold::Linear(f)) => Some(exl3_linear::RotatedBufs {
                            x: r(f.x)?,
                            suh: r(f.suh)?,
                            svh: r(f.svh)?,
                            dst: r(f.dst)?,
                        }),
                        _ => None,
                    };
                return exl3_linear::exl3_linear(
                    be_, graph, w, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool, transient,
                    memo_prev, mmv_memo, rotated,
                );
            }
            // Dense layer streaming: the weight lives in a `bufferDeviceAddress` arena pool (see
            // the `wsub` param doc). The op reads the arena by 64-bit address (`arena_addr`), with
            // the op's own `w_off` (a fused-qkv slice offset, usually 0) riding on top as a
            // within-slot element offset. Every shape takes the kernel the resident path would pick
            // (arena-addressed), and ONLY arena-addressed kernels, never an unconverted SSBO one,
            // which is what lets the seam drop the pool caps.
            if let Some(arena_addr) = wsub {
                // A float weight runs the resident float dispatch with the slot's address in place
                // of the resident buffer's: the same kernels, the same routing, the same bytes.
                if matches!(dt, infr_core::DType::F16 | infr_core::DType::F32) {
                    return float_linear(
                        be_, graph, dt, arena_addr, w_off, x, xb, y, dst, m, in_f, out_f, rec,
                        pool, transient, memo_prev, mmv_memo, true,
                    );
                }
                // Placement admits only `dense_stream_supported` dtypes, and everything past the
                // float arm above is a native one — anything else here would read the wrong bytes.
                if !native_dense_supported(dt) {
                    return Err(be("vulkan adapter: streamed Linear weight of a dtype \
                                   without arena-addressed kernels"));
                }
                // The resident routing, reading the slot by address (see `quant_linear`).
                return quant_linear(
                    be_,
                    graph,
                    dt,
                    QuantWeight {
                        addr: arena_addr,
                        buffer: None,
                    },
                    w_off,
                    x,
                    xb,
                    y,
                    dst,
                    m,
                    in_f,
                    out_f,
                    rec,
                    pool,
                    transient,
                    memo_prev,
                    mmv_memo,
                );
            }
            // Fused Linear+Add (decode residual): one GEMV with the residual added in-kernel —
            // see linear_add_peephole. `y` (the Linear's scratch dst) is never written.
            if let Some((residual, final_dst)) = fused_add.get(&op_idx) {
                // Streamed weights are filtered OUT of `fused_add` before the op loop (the fused
                // kernels bake a zero weight offset); reaching here with a substitution means the
                // filter was bypassed — fail loudly, slot 0's `elem_base == 0` would otherwise
                // slip through the w_off check below.
                if wsub.is_some() {
                    return Err(be(
                        "vulkan adapter: streamed Linear reached the fused-add path",
                    ));
                }
                if w_off != 0 {
                    return Err(be("vulkan adapter: Linear w_off with fused residual"));
                }
                let (rr, yf) = (r(*residual)?, r(*final_dst)?);
                if native_dense_supported(dt) {
                    match kq_warp_gemv(be_, graph, dt, 1, in_f, out_f, 0) {
                        Some((KqFma::Decode, crate::gemm::KqWarpAct::F32)) => {
                            rec.linear_kq_warp(dt, w, 0, xb, Some(rr), yf, in_f, out_f);
                            return Ok(());
                        }
                        Some((KqFma::Decode, crate::gemm::KqWarpAct::ExpInt8)) => {
                            let q8 = quant_q8_pooled(
                                rec,
                                pool,
                                be_,
                                xb,
                                1,
                                in_f,
                                Q8_TAGS_DECODE,
                                false,
                            )?;
                            rec.linear_exp_kq_warp_i8(
                                dt,
                                w,
                                0,
                                pool[&q8.qa].as_ref(),
                                pool[&q8.dact].as_ref(),
                                Some(rr),
                                yf,
                                in_f,
                                out_f,
                            );
                            return Ok(());
                        }
                        _ => {}
                    }
                    if kq_fma_gemv(be_, graph, dt, 1, in_f, out_f, 0) == Some(KqFma::Decode) {
                        rec.linear_kq_fma(dt, w, 0, xb, Some(rr), yf, in_f, out_f);
                        return Ok(());
                    }
                    if let Some(Q2Warp::Decode(mode)) =
                        q2_warp_gemv(be_, graph, dt, 1, in_f, out_f, 0)
                    {
                        let nblk = in_f / 32;
                        let qa = pooled(pool, be_, "mmv_qa", in_f)?;
                        let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
                        let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
                        rec.quant_q8(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            1,
                            in_f,
                        );
                        let arena_addr = w.device_addr().expect(
                            "resident-BDA weight: linear_mmv_q2_warp_mode_at requires a u64 BDA \
                             device address",
                        );
                        rec.linear_mmv_q2_warp_mode_at(
                            dt,
                            arena_addr,
                            0,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            Some(rr),
                            yf,
                            in_f,
                            out_f,
                            mode,
                        );
                        return Ok(());
                    }
                    // The int8 decode GEMV takes precedence where `mmv_mw_choice` offers it;
                    // otherwise the scalar/old-mmv path.
                    let mw = !moe_decode_float(be_, graph)
                        && mmv_mw_choice(
                            be_.caps(),
                            &be_.cfg().kernels.vulkan,
                            be_.tuning(),
                            dt,
                            in_f,
                            out_f,
                            true,
                        );
                    if mw {
                        // FUSE_QUANT opt-in (`mmv_mw.fuse_quant`): inline activation
                        // quantization, skip the separate quant_q8 dispatch. Only some dtypes
                        // have that build.
                        if be_.tuning().mmv_mw_fuse_quant
                            && crate::recorder::mmv_mrow_fuseq_variant(
                                &be_.cfg().kernels.vulkan,
                                dt,
                                in_f,
                                true,
                                crate::recorder::MmvO4::of(be_.tuning()),
                            )
                            .is_some()
                        {
                            rec.linear_mmv_mrow_fuseq(dt, w, 0, xb, Some(rr), yf, 1, in_f, out_f);
                            return Ok(());
                        }
                        let nblk = in_f / 32;
                        let qa = pooled(pool, be_, "mmv_qa", in_f)?;
                        let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
                        let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
                        rec.quant_q8(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            1,
                            in_f,
                        );
                        // Decode (m=1) dispatches the SAME kernel/reduction as the m>=3 verify
                        // tier (`linear_mmv_mrow`, rows=1) — see `mmv_mw_choice`'s doc. This is
                        // the fix for the mmv_mw/mrow reassociation gap (README footnote 3):
                        // bit-identical to its m>=3 twin at the same position.
                        rec.linear_mmv_mrow(
                            dt,
                            w,
                            0,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            Some(rr),
                            yf,
                            1,
                            in_f,
                            out_f,
                        );
                    } else if mmv_decode_enabled(&be_.cfg().kernels.vulkan)
                        && be_.tuning().mmv_decode_enabled
                        && be_.caps().i8_dot
                        && in_f % 32 == 0
                        && in_f * out_f >= MMV_MIN_ELEMS
                        && crate::gemm::native_mmv_kernel_name(dt, true).is_some()
                    {
                        let nblk = in_f / 32;
                        let qa = pooled(pool, be_, "mmv_qa", in_f)?;
                        let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
                        let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
                        rec.quant_q8(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            1,
                            in_f,
                        );
                        rec.linear_add_mmv(
                            dt,
                            w,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            rr,
                            yf,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.linear_add_native(dt, w, xb, rr, yf, m, in_f, out_f);
                    }
                } else {
                    rec.linear_add(w, xb, rr, yf, m, in_f, out_f);
                }
                return Ok(());
            }
            // Float weights take their own dispatch, shared with the streamed arm above. None of
            // the native-only tiers below has a float build (`float_weights_skip_native_tiers`).
            if matches!(dt, infr_core::DType::F16 | infr_core::DType::F32) {
                let w_addr = w
                    .device_addr()
                    .expect("resident-BDA weight: float Linear requires a u64 BDA address");
                return float_linear(
                    be_, graph, dt, w_addr, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool,
                    transient, memo_prev, mmv_memo, true,
                );
            }
            let w_addr = w.device_addr().ok_or_else(|| {
                be("vulkan adapter: a quantised Linear weight without a device address")
            })?;
            quant_linear(
                be_,
                graph,
                dt,
                QuantWeight {
                    addr: w_addr,
                    buffer: Some(w),
                },
                w_off,
                x,
                xb,
                y,
                dst,
                m,
                in_f,
                out_f,
                rec,
                pool,
                transient,
                memo_prev,
                mmv_memo,
            )?;
        }
        Op::Add { a, b, dst, n } => rec.add(r(*a)?, r(*b)?, r(*dst)?, *n as usize),
        Op::AddBias {
            x,
            bias,
            dst,
            rows,
            n,
        } => rec.add_bias(r(*x)?, r(*bias)?, r(*dst)?, *rows as usize, *n as usize),
        Op::MulVec {
            x,
            vec,
            dst,
            rows,
            n,
        } => rec.mul_vec(r(*x)?, r(*vec)?, r(*dst)?, *rows as usize, *n as usize),
        Op::Hadamard {
            x,
            signs,
            dst,
            rows,
            n,
            block,
            inverse,
        } => {
            // The rotation of an EXL3 decode projection the fused GEMV applies itself.
            if matches!(
                exl3_linear::fold_of(graph, op_idx, be_.tuning().exl3_mmv_fuse_had),
                Some(exl3_linear::Fold::Skip)
            ) {
                return Ok(());
            }
            infr_core::graph::check_hadamard(graph, op).map_err(|e| be(format!("vulkan {e}")))?;
            rec.hadamard(
                r(*x)?,
                r(*signs)?,
                r(*dst)?,
                *rows as usize,
                *n as usize,
                *block as usize,
                *inverse,
            )?;
        }
        Op::AttnTemp {
            x,
            dst,
            rows,
            n,
            pos,
            floor_scale,
            scale,
            offset,
        } => {
            if *floor_scale == 0 {
                return Err(be("vulkan Op::AttnTemp: floor_scale 0".to_string()));
            }
            rec.attn_temp(
                r(*x)?,
                r(*dst)?,
                *rows as usize,
                *n as usize,
                *pos,
                *floor_scale,
                *scale,
                *offset,
            )?;
        }
        Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            rows,
            n,
        } => rec.moe_shared_expert_add(
            r(*moe)?,
            r(*shexp)?,
            r(*gate)?,
            r(*dst)?,
            *rows as usize,
            *n as usize,
        ),
        Op::Scale { x, dst, s, n } => {
            let n = *n as usize;
            // recorder `scale` is in place on its buffer; copy x→dst first if they differ.
            if x != dst {
                let eb = graph.desc(*dst).dtype.dense_bytes(1).unwrap_or(4);
                rec.copy(r(*x)?, 0, r(*dst)?, 0, n * eb);
            }
            rec.scale(r(*dst)?, *s, n);
        }
        Op::Copy {
            src,
            src_off,
            dst,
            dst_off,
            n,
        } => {
            let (sdt, ddt) = (graph.desc(*src).dtype, graph.desc(*dst).dtype);
            if matches!(sdt, infr_core::DType::F32) && matches!(ddt, infr_core::DType::F16) {
                // Cross-dtype cast-copy (llama4's NoPE Q/K → the f16 rope scratch, unroped/
                // unnormed on those layers — see runner.rs): a raw byte copy would corrupt values
                // (f32 is 2x f16's width), so cast element-wise instead (reuses WriteKv's f32→f16
                // kernel). `store_f16` has no source offset — every in-tree caller of a cross-dtype
                // Copy extracts a whole row range (`src_off == 0`). A structurally-valid IR with a
                // nonzero source offset is unsupported here, not a bug: return a recoverable error
                // (the seam falls back) rather than aborting the process like the sibling shape guards.
                if *src_off != 0 {
                    return Err(be(
                        "vulkan adapter: cross-dtype Copy needs src_off==0 (store_f16 has no source offset)",
                    ));
                }
                rec.store_f16(r(*src)?, r(*dst)?, *n as usize, *dst_off as usize);
            } else if sdt != ddt {
                // A byte copy between different dtypes reinterprets bits (an f16 row would land
                // in an f32 buffer at half width); only F32→F16 has a converting kernel.
                return Err(be(format!(
                    "vulkan adapter: Op::Copy {sdt:?}→{ddt:?} has no conversion kernel (only \
                     F32→F16, or a same-dtype copy)"
                )));
            } else {
                // IR offsets/counts are in ELEMENTS; the recorder copy takes BYTES.
                let eb = sdt.dense_bytes(1).unwrap_or(4);
                rec.copy(
                    r(*src)?,
                    *src_off as usize * eb,
                    r(*dst)?,
                    *dst_off as usize * eb,
                    *n as usize * eb,
                );
            }
        }
        // Batched strided copy = `rows` buffer-copy regions (cheap vkCmdCopyBuffer). Splits a
        // batched interleaved buffer (conv q|k|v) into packed per-row slices.
        Op::CopyStrided {
            src,
            src_off,
            src_stride,
            dst,
            dst_off,
            dst_stride,
            rows,
            n,
        } => {
            let eb = graph.desc(*src).dtype.dense_bytes(1).unwrap_or(4);
            let (rows_, n_) = (*rows as usize, *n as usize);
            let (so, ss, do_, ds) = (
                *src_off as usize,
                *src_stride as usize,
                *dst_off as usize,
                *dst_stride as usize,
            );
            // One compute dispatch when everything is u32-word aligned (f32 always; f16 when the
            // element counts are even) — the per-row copy loop recorded `rows` vkCmdCopyBuffer +
            // hazard checks per split op (thousands per prefill chunk), dwarfing the bytes moved.
            let word_ok = [so * eb, ss * eb, do_ * eb, ds * eb, n_ * eb]
                .iter()
                .all(|b| b % 4 == 0);
            if word_ok {
                rec.copy_strided(
                    r(*src)?,
                    r(*dst)?,
                    rows_,
                    n_ * eb / 4,
                    so * eb / 4,
                    ss * eb / 4,
                    do_ * eb / 4,
                    ds * eb / 4,
                );
            } else {
                for row in 0..rows_ {
                    rec.copy(
                        r(*src)?,
                        (so + row * ss) * eb,
                        r(*dst)?,
                        (do_ + row * ds) * eb,
                        n_ * eb,
                    );
                }
            }
        }
        // Gated FFN activation: `act(gate) * up[+up_off]`. up_off (E2B per-layer slice) only
        // arises with Gelu (gemma); silu/sigmoid are always up_off==0. up_stride enables per-row
        // strided reads from a wider buffer (eliminates the CopyStrided dispatch per layer).
        Op::GatedAct {
            gate,
            up,
            dst,
            rows,
            nff,
            act,
            up_off,
            up_stride,
            gate_stride,
            gate_block_width,
            swiglu_clamp,
            ..
        } => {
            let n = *rows as usize * *nff as usize;
            let (g_, u_, y) = (r(*gate)?, r(*up)?, r(*dst)?);
            let eb = graph.desc(*up).dtype.dense_bytes(1).unwrap_or(4);
            match act {
                Activation::Silu => {
                    // `silu_mul` reads the gate contiguously, so a strided gate (unlike the
                    // Sigmoid arm's `mul_sigmoid`, which honors gate_stride/gate_block_width)
                    // would be computed silently wrong — guard it like the up_off/up_stride cases.
                    if *up_off != 0 || *up_stride != 0 {
                        return Err(be(
                            "vulkan adapter: GatedAct Silu up_off/stride!=0 unsupported",
                        ));
                    }
                    if *gate_stride != 0 || *gate_block_width != 0 {
                        return Err(be(
                            "vulkan adapter: GatedAct Silu gate_stride/gate_block_width!=0 unsupported",
                        ));
                    }
                    rec.silu_mul(g_, u_, y, n, *swiglu_clamp);
                }
                Activation::Sigmoid => {
                    if *up_off != 0 || *up_stride != 0 {
                        return Err(be(
                            "vulkan adapter: GatedAct Sigmoid up_off/stride!=0 unsupported",
                        ));
                    }
                    if swiglu_clamp.is_some() {
                        return Err(be(
                            "vulkan adapter: GatedAct Sigmoid swiglu_clamp unsupported",
                        ));
                    }
                    rec.mul_sigmoid(
                        u_,
                        g_,
                        y,
                        n,
                        *gate_stride as usize,
                        *nff as usize,
                        *gate_block_width as usize,
                    );
                }
                Activation::Gelu => {
                    // `gelu_mul_off` is the strided form, which pushes the clamp words as zero —
                    // no GELU caller clamps (V4 is SiLU), so this stays a refusal rather than a
                    // second clamped kernel variant nothing exercises.
                    if swiglu_clamp.is_some() {
                        return Err(be("vulkan adapter: GatedAct Gelu swiglu_clamp unsupported"));
                    }
                    rec.gelu_mul_off(
                        g_,
                        u_,
                        *up_off as usize * eb,
                        *up_stride as usize * eb,
                        *nff as usize,
                        *gate_stride as usize * eb,
                        *nff as usize,
                        (*gate_block_width as usize) * eb,
                        y,
                        n,
                    );
                }
            }
        }
        // Combined [rows, 2*nff] gate|up buffer: one GEMV/GEMM produced the whole gu,
        // and this reads both halves per row.
        Op::GatedActFused {
            gu,
            dst,
            rows,
            nff,
            act,
            swiglu_clamp,
        } => {
            let (rows, nff) = (*rows as usize, *nff as usize);
            let (gu_, y) = (r(*gu)?, r(*dst)?);
            match act {
                Activation::Silu => rec.silu_mul_fused(gu_, y, rows, nff, *swiglu_clamp),
                Activation::Gelu => rec.gelu_mul_fused(gu_, y, rows, nff, *swiglu_clamp),
                Activation::Sigmoid => {
                    return Err(be("vulkan adapter: GatedActFused Sigmoid unsupported"))
                }
            }
        }
        // Append a row into the persistent KV cache at row `pos`. store_f16 casts f32→f16 (the
        // common case: V / f32 K); an already-f16 source is a straight copy. In Dynamic mode the
        // write offset (pos*n) comes from `params` instead of the baked `pos`.
        Op::WriteKv {
            src,
            cache,
            rows,
            row_stride,
            pos,
        } => {
            let (rows, rs, pos) = (*rows as usize, *row_stride as usize, *pos as usize);
            let n = rows * rs;
            let (s, c) = (r(*src)?, r(*cache)?);
            // Q8_0 cache: quantize the row(s) into 34 B/32-elem blocks. For a Q8 cache the K-rope
            // peephole is disabled, so the K WriteKv (f16 staging) reaches here alongside the f32 V.
            let cache_dt = graph.desc(*cache).dtype;
            let cache_q8 = matches!(cache_dt, infr_core::DType::Q8_0);
            let src_f16 = matches!(graph.desc(*src).dtype, infr_core::DType::F16);
            // Planar scales region begins at byte `cap` = total cache elements.
            let cap = graph.desc(*cache).numel();
            // SWA ring cache: the write for position p lands at row p % cap_rows — the ring only
            // recycles rows whose positions the window mask already excludes (see the runner's
            // ring sizing). A batched prefill write crossing the wrap splits into two contiguous
            // segments `(src_row, dst_row, n_rows)`; a full-context cache never wraps (pos <
            // cap_rows), so segment 0 is exactly the old single write there. Only the f16 and Q8
            // cache formats can be ring-sized (the runner's gate); the low-bit/dense-alt/turbo
            // arms below keep the plain `pos * rs` offset, which is identical for their always-
            // full-context caches.
            let cap_rows = cap / rs.max(1);
            let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
            let segs: [(usize, usize, usize); 2] = if cap_rows > 0 && pos_r + rows > cap_rows {
                let r1 = cap_rows - pos_r;
                [(0, pos_r, r1), (r1, 0, rows - r1)]
            } else {
                [(0, pos_r, rows), (0, 0, 0)]
            };
            // #74: the store kernels write the DEST cache `c` (always a KvCache, so it always exposes
            // a device address) by pointer. store_q8/quant_kv/store_kv_dense are BDA-only (slice 5) —
            // they read `c.device_addr()` internally; `c` still stays bound at its write slot so the
            // store→(later attention)read barrier survives. store_f16 keeps its bound/BDA fork below
            // (it also has a non-KV scratch caller), so `c_addr` is still computed for it.
            let c_addr = c.device_addr();
            // `store_q8` quantizes one Q8_0 block per workgroup from a block-aligned offset, so a
            // row that is not a whole number of blocks would straddle them.
            let q8_block = infr_core::decode_spec::block_layout(infr_core::DType::Q8_0).0;
            if cache_q8 && !rs.is_multiple_of(q8_block) {
                return Err(be(format!(
                    "vulkan adapter: Op::WriteKv into a Q8_0 cache needs a row width that is a \
                     multiple of the {q8_block}-element block, got {rs}"
                )));
            }
            match mode {
                RopeMode::Static(_) if cache_q8 => {
                    for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                        rec.store_q8(s, c, nr * rs, dr * rs, cap, src_f16, sr * rs);
                    }
                }
                RopeMode::Dynamic(params) if cache_q8 => {
                    rec.store_q8_dyn(s, *params, c, n, cap, src_f16)
                }
                // Mainline low-bit KV quants: quantize into standard GGUF blocks (static only — a
                // quantized KV cache forces static decode, so a Dynamic WriteKv never reaches here).
                RopeMode::Static(_) if is_kv_quant(cache_dt) => {
                    rec.quant_kv(cache_dt, s, c, n, pos * rs, src_f16)
                }
                // Dense f32/bf16 cache: cast-store the row (also static-only).
                RopeMode::Static(_) if is_kv_dense_alt(cache_dt) => {
                    rec.store_kv_dense(cache_dt, s, c, n, pos * rs, src_f16)
                }
                // TurboQuant cache: WHT-quantize the row (static-only). NOT BDA-migrated (#74 slice 3
                // deferred turbo — its dequant read is byte-granular, outside the u32-word/f16 read
                // family; experimental, not in the gate suite).
                RopeMode::Static(_) if is_turbo(cache_dt) => {
                    rec.quant_turbo(cache_dt, s, c, n, pos * rs, src_f16)
                }
                RopeMode::Static(_) => {
                    for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                        match graph.desc(*src).dtype {
                            infr_core::DType::F16 => {
                                rec.copy(s, sr * rs * 2, c, dr * rs * 2, nr * rs * 2)
                            }
                            _ => match c_addr {
                                Some(a) => rec.store_f16_off_at(s, c, a, nr * rs, dr * rs, sr * rs),
                                None => rec.store_f16_off(s, c, nr * rs, dr * rs, sr * rs),
                            },
                        }
                    }
                }
                RopeMode::Dynamic(params) => match graph.desc(*src).dtype {
                    // The only f16 WriteKv (K) is always fused into the QkNormRope and skipped, so a
                    // standalone f16 WriteKv shouldn't reach the record-once path.
                    infr_core::DType::F16 => {
                        return Err(be("vulkan adapter: dynamic decode f16 WriteKv unexpected"))
                    }
                    _ => match c_addr {
                        Some(a) => rec.store_f16_dyn_at(s, *params, c, a, n, cap_rows),
                        None => rec.store_f16_dyn(s, *params, c, n, cap_rows),
                    },
                },
            }
        }
        // Fused per-head RMSNorm + RoPE. KV-write fusion (see `infr_core::fusion::plan_kv_write`):
        // a QkNormRope whose dst feeds an immediately-following WriteKv is redirected to write the
        // KV cache directly at row `pos` (its WriteKv is skipped). Static uses the pos push
        // constant + `out_base=pos`; Dynamic uses `qk_norm_rope_dyn` (pos from `params`,
        // `out_base_mul` 1 for the cache write, 0 for Q).
        Op::QkNormRope {
            x,
            weight,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            eps,
            freq_factors,
            x_stride,
            ..
        } => {
            // `fused` carries the WRITE ROW (already `pos % cap_rows` for an SWA ring cache — see
            // `infr_core::fusion::plan_kv_write`); `kcap` is the fused cache's row capacity for the
            // DYNAMIC path, where the row must be derived from the live params pos in-kernel (the
            // ring modulo rides the same params channel as the pos itself — never a baked
            // constant).
            // The strided (interleaved q+gate) kernels have no frequency-factor build and the ff
            // builds read `x` densely, so the pair has no kernel at all — refuse rather than read
            // the wrong rows.
            if *x_stride > 0 && freq_factors.is_some() {
                return Err(be(
                    "vulkan adapter: Op::QkNormRope with both x_stride and freq_factors has no \
                     kernel — the strided builds take no frequency factors",
                ));
            }
            // `qk_norm_rope.comp` stages one head in `shared float xs[QK_NORM_ROPE_MAX_HD]`.
            if *head_dim > QK_NORM_ROPE_MAX_HD {
                return Err(be(format!(
                    "vulkan adapter: Op::QkNormRope head_dim {head_dim} exceeds the kernel's \
                     {QK_NORM_ROPE_MAX_HD}-element shared head buffer"
                )));
            }
            let (out_buf, fused, kcap) = if let Some(&(cache, pos)) = fused_kv_write.get(&op_idx) {
                let row = (*n_head as usize) * (*head_dim as usize);
                (r(cache)?, Some(pos), graph.desc(cache).numel() / row.max(1))
            } else {
                (r(*dst)?, None, 0)
            };
            // #74: fork to the BDA path ONLY when the fused K write lands in the KV cache (which
            // exposes a device address); the un-fused Q-scratch write (Activations, no address) stays
            // on the bound build. `out_buf` stays bound at its write slot in the `_at` method for the
            // store→read barrier. Bit-identical to the bound dispatch.
            let y_addr = out_buf.device_addr();
            // The per-pair frequencies, the CPU reference's table (bit-identical angles).
            let rf = be_.rope_freq_table(*theta, *rope_dim as usize)?;
            match mode {
                RopeMode::Static(rope_pos) => {
                    let ff = match freq_factors {
                        Some(f) => Some(r(*f)?),
                        None => None,
                    };
                    if *x_stride > 0 && ff.is_none() {
                        // Interleaved q+g buffer: read query with stride, skip CopyStrided per head.
                        match y_addr {
                            Some(a) => rec.qk_norm_rope_interleaved_at(
                                r(*x)?,
                                r(*weight)?,
                                out_buf,
                                a,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                rope_pos[&positions.0],
                                fused.unwrap_or(0),
                                *eps,
                                *x_stride as usize,
                            ),
                            None => rec.qk_norm_rope_interleaved(
                                r(*x)?,
                                r(*weight)?,
                                out_buf,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                rope_pos[&positions.0],
                                fused.unwrap_or(0),
                                *eps,
                                *x_stride as usize,
                            ),
                        }
                    } else {
                        match y_addr {
                            Some(a) => rec.qk_norm_rope_at(
                                r(*x)?,
                                r(*weight)?,
                                out_buf,
                                a,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                rope_pos[&positions.0],
                                fused.unwrap_or(0),
                                *eps,
                                ff,
                            ),
                            None => rec.qk_norm_rope(
                                r(*x)?,
                                r(*weight)?,
                                out_buf,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                rope_pos[&positions.0],
                                fused.unwrap_or(0),
                                *eps,
                                ff,
                            ),
                        }
                    } // x_stride > 0
                }
                RopeMode::Dynamic(params) => {
                    // gemma4 proportional RoPE (full-attention layers): the ff divisors bind via
                    // the `qk_norm_rope_dyn_ff` variant — pos still comes from `params`.
                    let ff = match freq_factors {
                        Some(f) => Some(r(*f)?),
                        None => None,
                    };
                    // `out_base_mul` is the 0/1 multiplier the shader scales by pos (then internally
                    // by nheads*hd): 1 → write cache row pos, 0 → write row 0 of the Q scratch.
                    let out_base_mul = usize::from(fused.is_some());
                    if *x_stride > 0 && ff.is_none() {
                        // The interleaved `_dyn` build writes row `pos` with no ring modulo (the
                        // plain build takes `kcap`), so a replayed fused K write into a ring cache
                        // would land past the ring once pos outran its rows.
                        if let Some(&(cache, _)) = fused_kv_write.get(&op_idx) {
                            if may_be_ring_cache(graph, cache) {
                                return Err(be(
                                    "vulkan adapter: record-once Op::QkNormRope with x_stride \
                                     cannot write a sliding-window ring KV cache — the \
                                     interleaved dyn kernel has no ring row mapping",
                                ));
                            }
                        }
                        match y_addr {
                            Some(a) => rec.qk_norm_rope_interleaved_dyn_at(
                                r(*x)?,
                                r(*weight)?,
                                *params,
                                out_buf,
                                a,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                out_base_mul,
                                *eps,
                                *x_stride as usize,
                            ),
                            None => rec.qk_norm_rope_interleaved_dyn(
                                r(*x)?,
                                r(*weight)?,
                                *params,
                                out_buf,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                out_base_mul,
                                *eps,
                                *x_stride as usize,
                            ),
                        }
                    } else {
                        let kc = if out_base_mul > 0 { kcap } else { 0 };
                        match y_addr {
                            Some(a) => rec.qk_norm_rope_dyn_at(
                                r(*x)?,
                                r(*weight)?,
                                *params,
                                ff,
                                out_buf,
                                a,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                out_base_mul,
                                *eps,
                                kc,
                            ),
                            None => rec.qk_norm_rope_dyn(
                                r(*x)?,
                                r(*weight)?,
                                *params,
                                ff,
                                out_buf,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                out_base_mul,
                                *eps,
                                kc,
                            ),
                        }
                    } // x_stride > 0
                }
            }
        }
        // Standalone RoPE (llama: no q/k-norm; INTERLEAVED pairs — llama.cpp's ROPE_TYPE_NORM).
        // An f16 dst takes the same fused shapes as QkNormRope: the kv_write peephole redirects
        // the K write into the cache, and Dynamic mode replays via `rope_f16_dyn` (pos from
        // `params`). The legacy f32 in-place form stays static-only. Every form has a
        // freq_factors build (`rope_ff` / `rope_f16_ff` / `rope_f16_dyn_ff` and their BDA twins).
        Op::Rope {
            x,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            freq_factors,
            neox,
            backward,
            ..
        } => {
            let f16_out = matches!(graph.desc(*dst).dtype, infr_core::DType::F16);
            // NEOX (deepseek32's indexer): only the static f32 builds carry `-DNEOX`.
            // Dropping it silently would rotate the wrong element pairs — fluent nonsense, no
            // error — so refuse instead.
            if *neox && (f16_out || !matches!(mode, RopeMode::Static(_))) {
                return Err(be(
                    "vulkan adapter: standalone NEOX Rope unsupported on this path (f16-out / \
                     record-once decode have no -DNEOX kernel build)",
                ));
            }
            // Same for BACKWARD (deepseek4's attention-output de-rope, `Op::Rope::backward`):
            // only the static f32 NORM builds carry `-DBACKWARD`. A dropped sign is the same class
            // of silent-wrong-numbers as a dropped pairing, so refuse.
            if *backward && (f16_out || *neox || !matches!(mode, RopeMode::Static(_))) {
                return Err(be(
                    "vulkan adapter: backward (de-)Rope unsupported on this path (f16-out / NEOX / \
                     record-once decode have no -DBACKWARD kernel build)",
                ));
            }
            let ff = freq_factors.map(r).transpose()?;
            let (out_buf, fused) = if let Some(&(cache, pos)) = fused_kv_write.get(&op_idx) {
                (r(cache)?, Some(pos))
            } else {
                (r(*dst)?, None)
            };
            // #74: fork to the BDA path when the fused K write lands in the KV cache (device address
            // present); the un-fused Q-scratch write stays bound. `out_buf` stays bound at its write
            // slot in the `_at` method for the store→read barrier.
            let y_addr = out_buf.device_addr();
            // The per-pair frequencies, the CPU reference's table (bit-identical angles).
            let rf = be_.rope_freq_table(*theta, *rope_dim as usize)?;
            match mode {
                RopeMode::Static(rope_pos) => {
                    if f16_out {
                        match y_addr {
                            Some(a) => rec.rope_f16_at(
                                r(*x)?,
                                out_buf,
                                a,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                rope_pos[&positions.0],
                                fused.unwrap_or(0),
                                ff,
                            ),
                            None => rec.rope_f16(
                                r(*x)?,
                                out_buf,
                                *rows as usize,
                                *n_head as usize,
                                *head_dim as usize,
                                *rope_dim as usize,
                                *theta,
                                &*rf,
                                rope_pos[&positions.0],
                                fused.unwrap_or(0),
                                ff,
                            ),
                        }
                    } else {
                        rec.rope(
                            r(*x)?,
                            r(*dst)?,
                            *rows as usize,
                            *n_head as usize,
                            *head_dim as usize,
                            *rope_dim as usize,
                            *theta,
                            &*rf,
                            rope_pos[&positions.0],
                            ff,
                            *neox,
                            *backward,
                        );
                    }
                }
                RopeMode::Dynamic(params) => {
                    if !f16_out {
                        return Err(be(
                            "vulkan adapter: dynamic decode f32 in-place Rope unsupported",
                        ));
                    }
                    // `rope_f16_dyn` writes row `pos` with no ring modulo, so a replayed fused K
                    // write into a ring cache would land past the ring once pos outran its rows.
                    if let Some(&(cache, _)) = fused_kv_write.get(&op_idx) {
                        if may_be_ring_cache(graph, cache) {
                            return Err(be("vulkan adapter: record-once Op::Rope cannot write a \
                                 sliding-window ring KV cache — rope_f16_dyn has no ring row \
                                 mapping"));
                        }
                    }
                    match y_addr {
                        Some(a) => rec.rope_f16_dyn_at(
                            r(*x)?,
                            *params,
                            out_buf,
                            a,
                            *rows as usize,
                            *n_head as usize,
                            *head_dim as usize,
                            *rope_dim as usize,
                            *theta,
                            &*rf,
                            usize::from(fused.is_some()),
                            ff,
                        ),
                        None => rec.rope_f16_dyn(
                            r(*x)?,
                            *params,
                            out_buf,
                            *rows as usize,
                            *n_head as usize,
                            *head_dim as usize,
                            *rope_dim as usize,
                            *theta,
                            &*rf,
                            usize::from(fused.is_some()),
                            ff,
                        ),
                    }
                }
            }
        }
        // GQA scaled-dot-product attention over the f16 KV cache. Dynamic mode (decode, rows==1,
        // causal, 1/√hd) uses `attn_kv_dyn` (pos_offset + kv_len from `params`). Static mode
        // keeps the full lowering: FlashAttention-2 for prefill, `attn_kv` otherwise.
        Op::Attention {
            q,
            k_cache,
            v_cache,
            dst,
            rows,
            kv_len,
            n_head,
            n_kv,
            head_dim,
            scale,
            mask,
            pos,
            sinks,
            key_bias,
            comp,
        } => {
            let (rows, kv_len, nh, nkv, hd, pos) = (
                *rows as usize,
                *kv_len as usize,
                *n_head as usize,
                *n_kv as usize,
                *head_dim as usize,
                *pos as usize,
            );
            // Planar Q8_0 KV cache, chosen PER-SIDE (K and V independent). The coalesced f16
            // flash/split kernels can't read Q8, so a Q8 side routes decode through the native-Q8
            // split (attn_partial_{k,v}q8) and prefill through a dequant→f16 prepass. A DECOUPLED
            // Q8 side forces STATIC decode (see decode_eligible); the Dynamic branch below sees
            // only coupled K==V==Q8 (or no Q8 at all).
            let k_q8 = matches!(graph.desc(*k_cache).dtype, infr_core::DType::Q8_0);
            let v_q8 = matches!(graph.desc(*v_cache).dtype, infr_core::DType::Q8_0);
            let kv_q8 = k_q8 && v_q8; // coupled (the Dynamic-branch kernels' q8 variant)
                                      // Planar Q8 scales region base = total cache elements (K and V caches share numel).
            let cap = graph.desc(*k_cache).numel();
            // Row capacity of the bound cache. An SWA layer's cache may be a RING of fewer rows
            // than the live kv_len (window + ubatch, see the runner's ring sizing): position j
            // then lives at row j % att_cap_rows — the scalar/split kernels derive the same
            // mapping from their `cap` push constant; the coopmat tile kernels (flash/nonfa) and
            // the rows-batched mrows tier don't, so they're gated back to the split path once
            // kv_len (padded, for nonfa's 256-row tiles) outruns the rows actually present. On a
            // full-context cache kv_len <= att_cap_rows always, so none of these gates move.
            let att_cap_rows = cap / (nkv * hd).max(1);
            infr_core::graph::check_attention(graph, op).map_err(be)?;
            // DeepSeek V4's compressed key segment (`Op::Attention::comp`) is served by the
            // `-DCOMP` builds of the same scalar kernel the sinks route below takes, and nothing
            // else: no tier of the ladder knows the segment, and one that ignored it would be a
            // plausible softmax over half the keys.
            if let Some(c) = comp {
                let f16 = |t: infr_core::tensor::TensorId| {
                    matches!(graph.desc(t).dtype, infr_core::DType::F16)
                };
                if !f16(*k_cache) || !f16(*v_cache) || !f16(c.cache) {
                    return Err(be(
                        "vulkan adapter: Op::Attention with comp needs f16 raw and compressed \
                         caches — that build has no quant read and no dequant prepass",
                    ));
                }
                // The kernel's per-thread accumulator covers this many output dims, the same
                // bound every `attn_kv` build has.
                if hd > ATTN_KV_MAX_HD {
                    return Err(be(format!(
                        "vulkan adapter: Op::Attention with comp: head_dim {hd} exceeds the \
                         attn_kv bound {ATTN_KV_MAX_HD}"
                    )));
                }
                let window = match mask {
                    AttnMask::SlidingWindow(w) => *w,
                    // `check_attention` refused a canvas mask.
                    AttnMask::Causal | AttnMask::Canvas { .. } => 0,
                };
                let sk = sinks.map(r).transpose()?;
                let cb = c.bias.map(r).transpose()?;
                rec.attn_kv_comp(
                    r(*q)?,
                    r(*k_cache)?,
                    r(*v_cache)?,
                    sk,
                    r(c.cache)?,
                    cb,
                    r(*dst)?,
                    rows,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos,
                    window,
                    *scale,
                    cap,
                    c.len,
                    c.ratio,
                );
                return Ok(());
            }
            // Per-head attention sinks (deepseek4, `Op::Attention::sinks`) and the CSA top-k score
            // bias (`Op::Attention::key_bias`) live in exactly ONE kernel family —
            // `attn_kv.comp`'s -DSINKS/-DBIAS builds, combinable (deepseek4 CSA layers carry
            // both). Nothing else in the tier ladder below (flash, non-FA coopmat, split-K, the
            // Q8/BDA/params twins) knows about either, and a tier that quietly ignored one would
            // produce a correct-looking softmax over the wrong denominator/scores. So either op
            // takes the scalar path unconditionally, and the shapes that path cannot serve are
            // refused here rather than silently mis-served. `decode_eligible` already forces
            // sinks/key_bias graphs off the record-once replay tape.
            if sinks.is_some() || key_bias.is_some() {
                // The scalar sinks/bias builds read `q` and both caches as f16 (the seam's own
                // producer→consumer dtype flow). Every other KV dtype reaches the tier ladder
                // through the dequant→f16 prepass below, which this early return skips — so
                // require f16 outright rather than hand the kernel bytes it will misread.
                let f16 = |t: infr_core::tensor::TensorId| {
                    matches!(graph.desc(t).dtype, infr_core::DType::F16)
                };
                if !f16(*k_cache) || !f16(*v_cache) {
                    return Err(be(
                        "vulkan adapter: Op::Attention with sinks/key_bias needs an f16 K/V cache \
                         — that build has no quant read and no dequant prepass",
                    ));
                }
                let window = match mask {
                    AttnMask::Causal => 0,
                    AttnMask::SlidingWindow(w) => *w,
                    AttnMask::Canvas { .. } => {
                        return Err(be(
                            "vulkan adapter: Op::Attention with sinks/key_bias under \
                             AttnMask::Canvas has no kernel — the scalar path carries no \
                             bidirectional `lo`",
                        ));
                    }
                };
                match (sinks, key_bias) {
                    (Some(sk), Some(kb)) => rec.attn_kv_sinks_bias(
                        r(*q)?,
                        r(*k_cache)?,
                        r(*v_cache)?,
                        r(*sk)?,
                        r(*kb)?,
                        r(*dst)?,
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        window,
                        *scale,
                        cap,
                    ),
                    (Some(sk), None) => rec.attn_kv_sinks(
                        r(*q)?,
                        r(*k_cache)?,
                        r(*v_cache)?,
                        r(*sk)?,
                        r(*dst)?,
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        window,
                        *scale,
                        cap,
                    ),
                    (None, Some(kb)) => rec.attn_kv_bias(
                        r(*q)?,
                        r(*k_cache)?,
                        r(*v_cache)?,
                        r(*kb)?,
                        r(*dst)?,
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        window,
                        *scale,
                        cap,
                    ),
                    (None, None) => unreachable!("guarded by the outer sinks/key_bias check"),
                }
                return Ok(());
            }
            if let RopeMode::Dynamic(params) = mode {
                // Eligibility guarantees rows==1. Scale rides a push constant (gemma4 uses 1.0;
                // 0.0 → kernel default 1/√hd) and SWA windows ride the window-aware prologue +
                // partial kernel, so gemma-family decode replays too.
                let window = match mask {
                    AttnMask::Causal => 0usize,
                    AttnMask::SlidingWindow(w) => *w,
                    // Record-once decode replay is rows==1 causal-only (DiffusionGemma canvas
                    // denoise is a rows=C static forward, never eligible for this path) — never
                    // actually reached with Canvas; 0 is an arbitrary but harmless placeholder.
                    AttnMask::Canvas { .. } => 0usize,
                };
                let def_scale = (*scale - 1.0 / (hd as f32).sqrt()).abs() < 1e-6;
                let pscale = if def_scale { 0.0 } else { *scale };
                // Flash-decoding split-K: the scalar attn_kv_dyn launches only nh workgroups
                // and rescans the whole cache per token — decode slowed ~4x from kv 100→600 on the
                // seam replay path. `chunk`/`n_chunks` are push constants (dispatch structure), so
                // bake the WORST CASE from the bound cache's capacity: chunks past the live kv_len
                // (read from `params` at replay) produce zero-weight partials (m=-3e38, l=0) the
                // combine ignores. attn_combine's shared array caps n_chunks at 512 → scale chunk
                // with capacity. Scratch is plan-held (`transient`), so replay reuses it.
                // NOTE `cap_rows` (row capacity, chunk sizing) vs `cap` (ELEMENT capacity, the
                // planar-Q8 scales-region base push constant): shadowing the latter with the
                // former here is exactly the bug that garbled Q8 KV under record-once replay.
                let cap_rows = graph.desc(*k_cache).numel() / (nkv * hd);
                // Baked MIN chunk, rising only when the capacity would exceed the
                // ATTN_MAX_CHUNKS scratch/combine cap; the kernel derives the effective adaptive
                // chunk from the live kv_len each token, so one recorded plan serves every depth.
                let chunk = crate::attn_chunk::baked_min_chunk(
                    cap_rows,
                    be_.tuning().attn_decode_min_chunk,
                );
                let n_chunks = infr_core::tier::n_chunks(cap_rows, chunk);
                // A cache past `ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS` rows bakes a chunk the
                // partial kernel cannot stage; it takes the scalar decode instead.
                if hd % 4 == 0 && hd <= 512 && n_chunks > 1 && chunk <= ATTN_PARTIAL_MAX_CHUNK {
                    let kb = r(*k_cache)?;
                    let vb = r(*v_cache)?;
                    let kv_addrs = kb.device_addr().zip(vb.device_addr());
                    let gqa = rec.attn_split_replay_gqa_heads(
                        live_kv_len,
                        nh,
                        nkv,
                        hd,
                        chunk,
                        window,
                        kv_q8,
                        kv_addrs.is_some(),
                    );
                    // ONE prologue + ONE scratch set per (nh, hd, chunk, n_chunks, window, gqa) key:
                    // the first Dynamic attention op of a shape records/allocates; every later
                    // same-shape layer reuses (kv_len is per-token, and the layers' attention ops
                    // are serialized by dataflow — pm/pl/pacc hazards are ordinary RAW/WAW
                    // barriers). Gemma alternates SWA/global (and gemma4-12b hd 256/512), so a
                    // handful of keys coexist per execute.
                    let key = |c: &DynAttnCtx| {
                        c.nh == nh
                            && c.chunk == chunk
                            && c.n_chunks == n_chunks
                            && c.hd == hd
                            && c.window == window
                            && c.gqa == gqa
                    };
                    if !dyn_args.iter().any(key) {
                        let args = be_.alloc_uninit(16, BufferUsage::Activations)?;
                        rec.attn_live_prologue(*params, args.as_ref(), nh / gqa, chunk, window);
                        dyn_args.push(DynAttnCtx {
                            nh,
                            chunk,
                            n_chunks,
                            hd,
                            window,
                            gqa,
                            args,
                            pm: be_.alloc_uninit(nh * n_chunks * 4, BufferUsage::Activations)?,
                            pl: be_.alloc_uninit(nh * n_chunks * 4, BufferUsage::Activations)?,
                            pacc: be_
                                .alloc_uninit(nh * n_chunks * hd * 4, BufferUsage::Activations)?,
                        });
                    }
                    let ctx = dyn_args.iter().find(|c| key(c)).unwrap();
                    // KV u64/BDA (#74): fork the HOT record-once decode split-K read to the pointer
                    // twin when both KV caches expose a device address (they always do — this is the
                    // resident decode path, KV is never the dequant scratch here). The caches persist
                    // across replay, so their addresses are stable in the baked push. Bit-identical to
                    // the bound dispatch (kept dual-arm: attn_partial's .comp also serves prefill).
                    match kv_addrs {
                        Some((ka, va)) => rec.attn_kv_split_dynac_at(
                            r(*q)?,
                            kb,
                            vb,
                            ka,
                            va,
                            r(*dst)?,
                            ctx.pm.as_ref(),
                            ctx.pl.as_ref(),
                            ctx.pacc.as_ref(),
                            *params,
                            ctx.args.as_ref(),
                            live_kv_len,
                            nh,
                            nkv,
                            hd,
                            chunk,
                            n_chunks,
                            pscale,
                            window,
                            kv_q8,
                            cap,
                        ),
                        _ => rec.attn_kv_split_dynac(
                            r(*q)?,
                            kb,
                            vb,
                            r(*dst)?,
                            ctx.pm.as_ref(),
                            ctx.pl.as_ref(),
                            ctx.pacc.as_ref(),
                            *params,
                            ctx.args.as_ref(),
                            live_kv_len,
                            nh,
                            nkv,
                            hd,
                            chunk,
                            n_chunks,
                            pscale,
                            window,
                            kv_q8,
                            cap,
                        ),
                    }
                } else {
                    // KV u64/BDA (#74): fork the record-once decode read to the pointer twin when both
                    // KV buffers expose a device address (they always do on decode). The caches persist
                    // across the replay, so their addresses are stable in the push. Kept dual-arm.
                    let kb = r(*k_cache)?;
                    let vb = r(*v_cache)?;
                    match (kb.device_addr(), vb.device_addr()) {
                        (Some(ka), Some(va)) => rec.attn_kv_dyn_at(
                            r(*q)?,
                            kb,
                            vb,
                            ka,
                            va,
                            *params,
                            r(*dst)?,
                            1,
                            nh,
                            nkv,
                            hd,
                            pscale,
                            window,
                            kv_q8,
                            cap,
                        ),
                        _ => rec.attn_kv_dyn(
                            r(*q)?,
                            kb,
                            vb,
                            *params,
                            r(*dst)?,
                            1,
                            nh,
                            nkv,
                            hd,
                            pscale,
                            window,
                            kv_q8,
                            cap,
                        ),
                    }
                }
            } else {
                // Dequant a quantized KV side → a transient f16 scratch, then run the f16 attention on
                // it. Q8 only dequants on PREFILL (rows>1; decode reads Q8 natively via the coalesced
                // split/scalar kernels — the scalar O(kv²) path TDR-hangs at depth). The mainline
                // low-bit quants (q4_0/…/iq4_nl) have no native read, so they dequant on EVERY pass
                // (prefill + decode). The persistent cache stays quantized (footprint preserved).
                let kdt = graph.desc(*k_cache).dtype;
                let vdt = graph.desc(*v_cache).dtype;
                // Lever 1 (kv-decode-perf-levers #1): DECODE (rows==1) of a mainline low-bit KV cache
                // reads the compact block format INLINE in `attn_partial` (no dequant→f16 prepass,
                // no f16 scratch — the ¼-traffic win at long context). Gate it to the case the
                // split-K decode path definitely handles inline: rows==1, K==V one inline-decode
                // format, hd%4≤512, and the split-K tier is the one that fires. `dec_chunk` below
                // is the chunk the static decode arm computes for the same span, from the same
                // function and floor (`attn_chunk::static_chunk`), so `dec_span > dec_chunk` is
                // that arm's `span > chunk` before its chunk-count cap.
                // Conservatively keep the prepass for ring / capacity-limited caches (`ring_past` /
                // `cap_short`) and for `hd` the split path rejects — those still run correctly (if
                // slower) through the f16 scratch. PREFILL (rows>1) always keeps the prepass (coopmat
                // needs f16; small-m suffix split reads the f16 scratch) — this only touches decode.
                let dec_swa_window = match mask {
                    AttnMask::SlidingWindow(w) => *w,
                    _ => 0usize,
                };
                let dec_swa_base = if dec_swa_window > 0 {
                    (pos + 1).saturating_sub(dec_swa_window)
                } else {
                    0
                };
                let dec_span = kv_len - dec_swa_base;
                let dec_chunk =
                    crate::attn_chunk::static_chunk(dec_span, be_.tuning().attn_decode_min_chunk);
                // Only exclude a RING cache (SWA past its wrap) — its RROW-wrapped inline read is
                // correct but out of the kv_addr_parity coverage, so keep the prepass there for now.
                // (`cap_short` — the nonfa 256-row PREFILL tile-pad guard — is irrelevant to the
                // rows==1 split-K decode read, which reads exactly kv_len keys ≤ att_cap_rows; gating
                // on it here just disabled inline whenever the cache was sized tightly.)
                let dec_ring_past = dec_swa_window > 0 && kv_len > att_cap_rows;
                let decode_inline = rows == 1
                    && hd % 4 == 0
                    && hd <= 512
                    && !dec_ring_past
                    && dec_span > dec_chunk
                    && kdt == vdt
                    && is_kv_inline_decode(kdt)
                    // OPT-IN (default OFF): the inline block decode does not beat the
                    // dequant→f16 prepass, so it stays behind `kv.inline_decode` for A/B runs.
                    && be_.cfg().kv.inline_decode;
                // Lever 2 (`attn_flash.dequant`, kv-decode-perf-levers):
                // dequant-in-flash. When the coopmat flash-prefill geometry holds AND the KV cache
                // is a GGUF block format `flash_dequant_fmt` takes (K==V ∈ {Q4_0,Q4_1,Q5_0,Q5_1}),
                // SKIP the dequant_kv_f16 prepass and let the flash kernel decode the block cache
                // in its QK/PV stage (`attn_flash_warp_deq_*` on the warp path, else
                // `attn_flash_partial`'s staged builds; native_decode `dqblk`, coalesced
                // scale-once). `flash_geom` is exactly flash_ok's geometry minus the quant-eff
                // check; with the prepass skipped and q8-eff forced off below, flash_ok reduces to
                // `flash_geom`, so the flash arm is guaranteed taken.
                // How far past kv_len each coopmat prefill tier reads K/V: shared by its gate below
                // and by the dequant scratch sizing, so the two cannot disagree.
                let flash_read_rows = kv_len.div_ceil(FLASH_KV_TILE) * FLASH_KV_TILE;
                let nonfa_read_rows = kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE;
                // Plan 27 S5: the GQA fold takes flash-admitted small-m GQA prefills (`rows * nkv
                // >= attn_flash.min_head_rows`, rows below `SPLIT_K_ROW_LIMIT`, `kv_len >=
                // attn_flash.min_kv_deep`)
                // and folds the query-head group into the tile's rows, raising the split count up
                // to `attn_flash.fold_max_splits` to refill the shrunken grid. Shapes below
                // `flash_row_gate` stay on `attn_partial` (measured faster there on 8B pp2@32k and
                // 30B pp8@16k). Planned here so `partials` sizes `flash_po`/`pm`/`pl` for the
                // resolved split count whenever the fold runs.
                let flash_fold = if crate::recorder::flash_warp_on(be_.tuning()) {
                    crate::recorder::flash_fold_plan(
                        be_.tuning(),
                        be_.max_shared_memory_bytes(),
                        be_.caps().compute_units,
                        rows,
                        nh,
                        nkv,
                        kv_len,
                    )
                } else {
                    None
                };
                let flash_row_gate =
                    flash_prefill_admits(rows, nkv, kv_len, graph.mtp_verify, be_.tuning());
                let flash_geom = flash_row_gate
                    && hd == 128
                    // The flash kernels read K in BN=64 column tiles, so the last tile over-reads up
                    // to kv_len.div_ceil(64)*64 rows (masked in softmax, but a real global read the
                    // direct coopMatLoad arm can't guard; V past kv_len is staged as zeros
                    // instead). Require the PADDED read width to fit the cache's row capacity —
                    // the flash analogue of `cap_short` below (nonfa's 256-row guard).
                    // Byte-identical to the old `kv_len <= att_cap_rows` whenever att_cap_rows is
                    // 64-aligned / has >=64 slack (the golden ctx sizes); only a tightly-sized,
                    // non-64-aligned cache (e.g. MTP whole-prompt verify) reroutes to the safe
                    // split-K path instead of over-reading past the allocation.
                    && flash_read_rows <= att_cap_rows
                    && matches!(mask, AttnMask::Causal)
                    && be_.caps().f16_coopmat()
                    && matches!(graph.tensors[q.0 as usize].kind, TensorKind::Internal)
                    && matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal);
                // The default scale rides as 0.0, which the flash kernels resolve to their own
                // `1/√hd`: that expression is the identity guarantee, since a host-computed value
                // may differ from it in the last bit where the GPU's `sqrt` and divide round
                // their own way.
                let flash_scale = if (*scale - 1.0 / (hd as f32).sqrt()).abs() < 1e-6 {
                    0.0
                } else {
                    *scale
                };
                let flash_deq_fmt = flash_dequant_fmt(be_.tuning(), flash_geom, kdt, vdt);
                let deq_k = flash_deq_fmt.is_none()
                    && ((k_q8 && rows > 1) || (is_kv_prepass(kdt) && !decode_inline));
                let deq_v = flash_deq_fmt.is_none()
                    && ((v_q8 && rows > 1) || (is_kv_prepass(vdt) && !decode_inline));
                // A dequanted side reads the f16 scratch; native Q8 read only when not dequanted.
                // Dequant-in-flash reads the quant cache DIRECTLY (neither f16 scratch nor native-Q8
                // planar read), so force q8-eff off — flash_ok then reduces to `flash_geom`.
                let k_q8_eff = flash_deq_fmt.is_none() && k_q8 && !deq_k;
                let v_q8_eff = flash_deq_fmt.is_none() && v_q8 && !deq_v;
                // Prefill, causal, hd==128: FlashAttention-2 (split-K online softmax, no
                // materialized [m,kv] scores), at any score scale (a push constant). The flash
                // kernel reads/writes ceil(rows/64)*64 q/dst rows, so require 64-row-padded
                // buffers (Internal). Flash IS the K-tile shape — K/V
                // streamed once per row-tile, padded rows only waste ALU — so at depth it beats
                // the per-row split kernel well below a full 64-row tile. Measured crossover
                // (0.6B, 7900 XTX): flash wins from rows>=24 at kv>=8192 (pp24@8k +13%,
                // pp32@16k +55%) but LOSES to split at kv=4096 up through rows=32 — hence the
                // two-tier floor (`flash_prefill_covers`); `nc_fa_ok` below shares it with its own
                // head-rows floor.
                // attn_flash*/attn_qk*/attn_pv* are ALL coopmat SPIR-V (see the module doc / audit
                // for this fallback ladder) — `flash_ok`/`nonfa_ok` additionally require
                // `caps.f16_coopmat` so a device without the feature never gets one
                // dispatched (RADV silently executes coopmat SPIR-V even with the feature bit
                // off, so "it ran" isn't proof; other drivers fault). Gated false, both fall
                // through to `split_ok`/the final `else` — `attn_kv_split`/`attn_kv`,
                // already the scalar decode/short-prefill path, dispatch with no coopmat and no
                // row-count ceiling, so they're a correct (if slower) fallback for ANY `rows`.
                let flash_ok = flash_geom && !(k_q8_eff || v_q8_eff);
                // Coopmat prefill shmem-staging mode (Levers 2 & 5). Dequant wins over the pure-f16
                // stage; both need the flash geometry. `attn_flash.stage`
                // stages the f16 KV (cache, or the prepass f16 scratch on a quant model) into
                // shmem — the reuse experiment.
                let flash_stage = flash_stage_mode(be_.tuning(), flash_geom, flash_deq_fmt);
                // #74 slice 4 resurrection (`attn_flash.kv_bda`, opt-in,
                // default OFF): read the KV cache in the coopmat flash prefill by 64-bit device
                // address instead of bound SSBOs.
                // Only meaningful on the Off (f16) path — the Stage/Dequant builds have no BDA arm — so
                // gate it there. On RADV/RDNA3 this REGRESSES prefill (~0.8x, no saddr from a
                // buffer_reference coopmat base), so it stays off by default; kept for other silicon.
                let kv_coopmat_bda = flash_kv_bda(be_.tuning(), flash_stage);
                // Prefill at hd≠128 (qwen35/gemma hd=256): the non-FA coopmat pipeline
                // (attn_qk → softmax → attn_pv) is hd-general and ~an order faster than the scalar
                // attn_kv. Needs 64-row-padded q/dst (Internal buffers are row-padded), so
                // require both to be Internal.
                // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md): bidirectional, fixed
                // `[lo, kv_len)` reach per row — neither the flash kernel (Causal-only, already
                // excluded above) nor `attention_prefill_nonfa`'s per-row causal-end window
                // understand that shape, so gate BOTH off it and force the split-K path below
                // (which DOES carry a `lo` override) even though rows=C(=256) would otherwise
                // pick one of these tiers. Perf pass deferred (Phase 4).
                let canvas_lo = match mask {
                    AttnMask::Canvas { lo } => Some(*lo),
                    _ => None,
                };
                // Hoisted above the non-FA route, which sizes split-K by the span.
                let batched_attn = batched_attn_ok(
                    rows,
                    nkv,
                    hd,
                    kv_len,
                    att_cap_rows,
                    canvas_lo.is_some(),
                    k_q8_eff || v_q8_eff,
                    graph.mtp_verify,
                    be_.tuning(),
                );
                // The span the split-K tier reads (window-bounded; see the comment where it sizes
                // its chunk below).
                let swa_window = match mask {
                    AttnMask::SlidingWindow(w) => *w,
                    _ => 0,
                };
                let swa_base = if swa_window > 0 && !batched_attn && canvas_lo.is_none() {
                    (pos + 1).saturating_sub(swa_window)
                } else {
                    0
                };
                let span = kv_len - swa_base;
                let nonfa_shape_ok = !flash_ok
                    && canvas_lo.is_none()
                    && rows >= SPLIT_K_ROW_LIMIT
                    // attn_qk reads K tiles up to ceil(kv_len/256)*256 rows (masked in softmax) —
                    // a ring cache past its wrap has neither those rows nor a direct position →
                    // row mapping the tile loads could use, so fall to the split path (which has
                    // the row-modulo mapping). Full-context caches only hit this within 256 rows
                    // of their very end, where the split path is equally correct.
                    && nonfa_read_rows <= att_cap_rows
                    && hd % 64 == 0
                    && hd <= 512
                    && !(k_q8_eff || v_q8_eff)
                    && be_.caps().f16_coopmat()
                    && matches!(graph.tensors[q.0 as usize].kind, TensorKind::Internal)
                    && matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal);
                // Its score tile grows with the depth and is bound whole: past one binding's
                // range `nonfa_route` takes split-K (which keeps no score matrix, at every row
                // count: `nonfa_too_big` in `split_ok` below) where its partials bind, else the
                // f16-score build of the tier (half the tile).
                let bind_range = u64::from(crate::max_storage_buffer_range());
                let route = nonfa_shape_ok
                    .then(|| nonfa_route(nh, rows, kv_len, hd, span, batched_attn, bind_range));
                let nonfa_f16 = route == Some(NonfaRoute::NonfaF16);
                let nonfa_ok = matches!(route, Some(NonfaRoute::Nonfa)) || nonfa_f16;
                let nonfa_too_big = matches!(route, Some(NonfaRoute::SplitK | NonfaRoute::AttnKv));
                // Ring cache: only att_cap_rows rows exist — dequant the WHOLE ring (element i →
                // element i keeps the ring layout, so the f16 scratch is read with the same
                // row-modulo mapping as the cache itself). Identity on full-context caches.
                // The coopmat tier picked above reads K in whole tiles past kv_len (its gate bounds
                // that padded read by att_cap_rows; softmax masks those scores), so the scratch
                // covers exactly that padded read, filled from the cache's own rows past kv_len
                // (zero from allocation, or stale store output). Its V reads stop at kv_len (the
                // flash kernels stage V past it as zeros, attn_pv neither reads nor sums it); the
                // V scratch is sized the same. Every other tier reads only up to kv_len.
                let deq_rows = if flash_ok {
                    flash_read_rows
                } else if nonfa_ok {
                    nonfa_read_rows
                } else {
                    kv_len
                };
                let ne = deq_rows.min(att_cap_rows) * nkv * hd;
                // Expand a KV side into the f16 scratch: native Q8 (planar), f32 cast (store_f16),
                // else the shared quant/bf16 dequant (dequant_kv_f16).
                // #74: the dequant READERS read the SOURCE cache (`r(*k_cache)?`/`r(*v_cache)?`, always
                // a KvCache with a device address) by pointer. dequant_q8_f16/dequant_kv_f16 are BDA-only
                // (slice 5) — they read `src.device_addr()` internally; `src` still stays bound at the
                // read slot so the store→dequant-read barrier survives. The f32 cast (store_f16) writes
                // the f16 SCRATCH `sc` (Activations, no address) → bound; turbo dequant is deferred/bound.
                let kc_key = if deq_k {
                    let k = pooled(pool, be_, "kvdeq_k", ne * 2)?;
                    let sc = pool[&k].as_ref();
                    let src = r(*k_cache)?;
                    if k_q8 {
                        rec.dequant_q8_f16(src, sc, ne, cap);
                    } else if matches!(kdt, infr_core::DType::F32) {
                        rec.store_f16(src, sc, ne, 0);
                    } else if is_turbo(kdt) {
                        rec.dequant_turbo_f16(kdt, src, sc, ne);
                    } else {
                        rec.dequant_kv_f16(kdt, src, sc, ne);
                    }
                    Some(k)
                } else {
                    None
                };
                // A cache serving as both K and V (deepseek4) has one dtype and was just expanded
                // into the K scratch, which then serves as V too.
                let vc_key = if deq_v && k_cache == v_cache && kc_key.is_some() {
                    kc_key
                } else if deq_v {
                    let k = pooled(pool, be_, "kvdeq_v", ne * 2)?;
                    let sc = pool[&k].as_ref();
                    let src = r(*v_cache)?;
                    if v_q8 {
                        rec.dequant_q8_f16(src, sc, ne, cap);
                    } else if matches!(vdt, infr_core::DType::F32) {
                        rec.store_f16(src, sc, ne, 0);
                    } else if is_turbo(vdt) {
                        rec.dequant_turbo_f16(vdt, src, sc, ne);
                    } else {
                        rec.dequant_kv_f16(vdt, src, sc, ne);
                    }
                    Some(k)
                } else {
                    None
                };
                // NON-COOPMAT flash tier (`attn_nc_fa.comp`, the attention companion of the
                // `nc_mmq`/`nc_fma` GEMM tier): flash/nonfa above are coopmat SPIR-V, so a device
                // without the feature (Intel Arc/ANV) previously ran ALL prefill attention on the
                // scalar per-row `attn_kv` (31% of knob pp512 on Qwen3-14B) or, for rows<64 /
                // ring-past shapes, the split-K path. This shared-memory fma tile (no subgroup ops,
                // shared memory within `NC_FA_ROWS64_SHARED_BYTES`) takes the flash tier's row
                // floor with its own head-rows floor (`nc_fa_admits`); unlike flash/nonfa it
                // handles SWA windows AND ring caches (attn_partial's `cap` row-modulo mapping), so
                // ring-past prefill rides it too. f16 KV only — quantized KV was already dequanted
                // to the f16 ring-layout scratch above at rows>1 (`k/v_q8_eff` false by
                // construction), and the gate keeps the exclusion explicit. No Internal-buffer
                // requirement: the kernel guards pad-row reads/writes itself. Exercisable on
                // coopmat hardware via INFR_NO_COOPMAT=1; INFR_NO_NC_FA=1 disables the arm (A/B
                // against the scalar/split floor).
                let nc_fa_ok = !flash_ok
                    && !nonfa_ok
                    && nc_fa_admits(
                        rows,
                        nkv,
                        hd,
                        kv_len,
                        be_.caps().f16_coopmat(),
                        canvas_lo.is_some(),
                        k_q8_eff || v_q8_eff,
                        be_.cfg().kernels.vulkan.nc_fa,
                        graph.mtp_verify,
                        be_.tuning(),
                    );
                // Decode (rows==1) AND small-m suffix prefill (rows 2..63, below the flash/nonfa
                // floor): flash-decoding split-K — each (row, head)'s KV range splits across ~32
                // chunks of workgroups instead of the scalar attn_kv's rows*nh (= nh at
                // decode, ~16 workgroups on a 96-CU GPU; the SHORT TURN suffix shape measured
                // ~2.5ms/layer scalar = 97% of the forward at d4096). attn_partial handles any
                // hd%4==0 ≤ 512 (hd=128 fast path, general path above), any scale (push constant;
                // gemma4 uses 1.0), SWA windows, and per-row causal ends (row r attends
                // ≤ pos + r). Native Q8 reads are decode-only (rows>1 already dequanted to the
                // f16 scratch above, so k/v_q8_eff are false there by construction).
                // Rows-BATCHED split tier (rows 12..flash-floor at deep kv): one workgroup per
                // (head, chunk) streams K/V once per 4-row group through attn_partial_mrows_c256
                // (7KB LDS). Measured wins over the per-row grid: pp12/16/20@d16384
                // 741->799/822->924/882->1012 t/s, pp16@8k a wash — below rows=12 or kv=8192
                // the per-row grid's extra workgroups fill the DRAM queue better than the
                // bandwidth saving pays. hd<=128 (one q vec4 per lane per row); q8 never reaches
                // rows>1 (dequanted above). `attn_mrows.mode = force` forces the batched tier on
                // (tests / A/B), `off` forces it off.
                // The batched kernel stages chunk scores in 4KB of LDS → chunk 256; the per-row
                // grid keeps the adaptive ~32-chunks policy.
                //
                // Canvas (DiffusionGemma denoise, slice 7 comparative-attribution against the
                // fork's fused flash-attn oracle): the ordinary `kv_len/32` policy is tuned for
                // DEEP decode contexts (splitting a multi-thousand kv_len across ~32 workgroups
                // keeps each one short); at canvas's shallow kv_len (prompt + canvas, a few
                // hundred) it still floors to 64, forcing 5 chunks at kv_len=283 —
                // `attn_kv_split`'s `pm`/`pl`/`pacc` partials are [rows(=canvas), nh,
                // n_chunks, hd], so every extra chunk is 256(canvas)×nh more partial-softmax
                // writes AND combine-side reads, pure overhead vs. a genuine single-pass flash
                // kernel (which the canvas mask shape can't use — see `canvas_lo` above).
                //
                // Probed the chunk COUNT directly (`INFR_CANVAS_CHUNK_N`, kv_len=283, Vulkan0):
                // n=2 (the `split_ok`-minimum, `kv_len>chunk` strictly) REGRESSED — attn_partial
                // 11.7k->13.8us (occupancy loss: workgroups halve from 5 to 2, so each one's
                // longer serial K/V loop outweighs the partial-buffer saving) even though
                // attn_combine dropped (1.36k->0.84k). n=3 was the sweet spot: attn_partial
                // ~11.2k (flat vs baseline) + attn_combine ~1.0k (-27%) = net -6% on the
                // attn_partial+combine pair vs the old 64-floor's n=5. n=4 landed between the two
                // (small net win, less than n=3). Default 3; overridable for future re-tuning at
                // other canvas lengths.
                // SWA chunk-grid base: a sliding-window layer's rows attend only the union span
                // `[max(0, pos+1-window), kv_len)` (row r's window start only moves UP with r), so
                // chunk THAT span instead of `[0, kv_len)` — at pp4@d4096 a gemma SWA layer
                // (window 512) drops from 33 chunks (28 of them empty: launched, barriered,
                // zero-partial-written, combine-read) to ~9. The split-K partial pass is
                // fixed-cost-per-workgroup bound at small m (E2B attn_partial scaled exactly with
                // nh·n_chunks·rows across depths), so empty chunks cost like full ones.
                // `attn_partial.comp`'s static branch derives the SAME base from its existing
                // pos/window push constants (no layout change); the rows-batched mrows kernel and
                // Canvas don't, so they keep the full-range grid (base 0).
                // SWA ring layer past its wrap (kv_len outran the ring's rows): the coopmat
                // prefill tiers were gated off above (no ring row mapping in their tile loads),
                // so the split-K path must take EVERY row count here — the scalar attn_kv
                // fallback at prefill row counts (1024 rows x deep kv) is a guaranteed TDR.
                let ring_past = swa_window > 0 && kv_len > att_cap_rows;
                // Capacity-limited prefill on a FULL-CONTEXT (non-ring) cache: `nonfa_ok` above
                // pads its K-tile read up to a whole 256-row tile (`kv_len.div_ceil(256)*256`),
                // masked in softmax but still a real read — unsafe once that padded width exceeds
                // the cache's declared row capacity, exactly like `ring_past` but without an SWA
                // window. A session's `max_ctx` is sized with only a small slack above the actual
                // prompt length (room for generation, not for 256-row alignment), and the ordinary
                // chunked dense-prefill loop (ubatch-sized chunks) rarely lands a chunk boundary
                // there — but MTP's single un-chunked whole-prompt VERIFY (`generate_mtp_spec_core`'s
                // prime step) is ONE dispatch at rows == kv_len == the whole prompt, so it can park
                // kv_len within one tile-pad of `max_ctx`'s slack (observed: Qwen3.5-4B-MTP bench at
                // d>=3584, kv_len=3591 padding to 3840 against a 3637-row cache — device-lost TDR
                // when this fell through to the scalar `attn_kv` fallback below). Route it to
                // the split-K path instead: `attn_partial`'s `cap` push constant already carries a
                // correct (identity, since kv_len < att_cap_rows always holds) row mapping.
                let cap_short = nonfa_read_rows > att_cap_rows;
                let chunk = if canvas_lo.is_some() && kv_len >= 2 {
                    canvas_chunk(kv_len, be_.tuning().canvas_chunks)
                } else if batched_attn {
                    ATTN_MROWS_CHUNK
                } else if split_k_fixed_chunk(rows, ring_past, cap_short, nonfa_too_big) {
                    // Large-rows ring/capacity-limited prefill, or one whose non-FA score tile is
                    // too big to bind: the pm/pl/pacc partials are [rows, nh, n_chunks, hd] — the
                    // ordinary ~32-chunk policy would balloon them (1024 rows x 32 chunks x hd 256
                    // ≈ 1 GB), and the span is already bounded (window + rows for a ring, kv_len
                    // itself otherwise), so a few big chunks keep the scratch ~100s of MB with
                    // plenty of workgroups (nh * n_chunks * rows). A non-FA-refused chunk is deep
                    // enough that 512 can overflow the partials' binding: it takes the smallest
                    // larger chunk that fits.
                    if nonfa_too_big {
                        nonfa_refused_split_chunk(span, rows, nh, hd, bind_range)
                    } else {
                        512
                    }
                } else if crate::attn_chunk::uses_decode_floor(rows, graph.mtp_verify) {
                    // Decode, and an MTP verify batch: the floor is the tuning parameter
                    // `attn_split.decode_min_chunk`. The verify rows share it because a chunk
                    // boundary moves the result's last bits, and a verify row has to score its
                    // position as the decode step would.
                    crate::attn_chunk::static_chunk(span, be_.tuning().attn_decode_min_chunk)
                } else {
                    infr_core::tier::adaptive_chunk(span, &ATTN_SPLIT)
                };
                // Bound the chunk COUNT, not just its size: attn_combine.comp indexes its
                // `shared float wexp[1024]` by chunk, so n_chunks (= span.div_ceil(chunk), computed
                // in the `split_ok` arm below) must stay <= 1024. Raising the chunk floor to
                // span.div_ceil(1024) caps n_chunks at 1024. This only bites above ~524k keys
                // (span > 512*1024, reachable under INFR_KV_OVERFLOW huge ctx); for every realistic
                // span span.div_ceil(1024) <= the branch value above, so `chunk` — and the recorded
                // dispatch — is byte-identical. (The Dynamic path caps count the same way, ~2531.)
                let chunk = split_k_chunk_count_cap(span, chunk);
                // ...and the chunk SIZE: a span past both caps (more than a million keys) would
                // need a chunk the partial kernel cannot stage, so it does not take split-K.
                let chunk_max = if batched_attn {
                    ATTN_MROWS_CHUNK
                } else {
                    ATTN_PARTIAL_MAX_CHUNK
                };
                // Canvas forces the split-K tier regardless of row count (see `canvas_lo` above) —
                // `attn_partial` carries the fixed `lo` override this mask needs; flash/nonfa don't.
                let split_ok = split_k_forced(
                    rows,
                    canvas_lo.is_some(),
                    ring_past,
                    cap_short,
                    nonfa_too_big,
                ) && chunk <= chunk_max
                    && span > chunk
                    && hd % 4 == 0
                    && hd <= 512
                    && (rows == 1 || !(k_q8_eff || v_q8_eff));
                if nonfa_unserved(route, chunk, chunk_max) {
                    return Err(be(format!(
                        "vulkan adapter: attention of {rows} rows over {kv_len} keys ({nh} heads, \
                         head dim {hd}) needs a score tile past maxStorageBufferRange at two bytes \
                         a score, and no other prefill tier takes it"
                    )));
                }
                if flash_ok {
                    let mpad = rows.div_ceil(64) * 64;
                    // Opt-in coopmat-prefill BDA (`attn_flash.kv_bda`): fork to the `_bda` builds
                    // only when the flag is set AND both KV buffers carry a device address (KvCache
                    // always does since #74). kc/vc stay bound (inert) so the store→read hazard
                    // edge holds.
                    let kv_addr = {
                        let kcb = match &kc_key {
                            Some(k) => pool[k].as_ref(),
                            None => r(*k_cache)?,
                        };
                        let vcb = match &vc_key {
                            Some(k) => pool[k].as_ref(),
                            None => r(*v_cache)?,
                        };
                        match (kv_coopmat_bda, kcb.device_addr(), vcb.device_addr()) {
                            (true, Some(ka), Some(va)) => Some((ka, va)),
                            _ => None,
                        }
                    };
                    // The fold raises the split count past the unfolded ceiling to refill its
                    // shrunken grid, so size the scratch from the count it resolved when the fold
                    // actually runs (the unfolded arm keeps the historic ceiling).
                    let partials = flash_fold
                        .filter(|_| {
                            matches!(flash_stage, crate::recorder::FlashStage::Off)
                                && kv_addr.is_none()
                        })
                        .map_or(
                            crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize,
                            |(_, n_splits)| n_splits as usize,
                        );
                    // Pooled split partials (fully written before the combine reads them) — one
                    // set serves every layer instead of n_layer live copies (~1GB each at 8B p8k).
                    let po = pooled(pool, be_, "flash_po", partials * mpad * nh * hd * 4)?;
                    let pm = pooled(pool, be_, "flash_pm", partials * mpad * nh * 4)?;
                    let pl = pooled(pool, be_, "flash_pl", partials * mpad * nh * 4)?;
                    let kcb = match &kc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*k_cache)?,
                    };
                    let vcb = match &vc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*v_cache)?,
                    };
                    rec.attention_prefill_flash(
                        r(*q)?,
                        kcb,
                        vcb,
                        r(*dst)?,
                        pool[&po].as_ref(),
                        pool[&pm].as_ref(),
                        pool[&pl].as_ref(),
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        flash_stage,
                        kv_addr,
                        flash_scale,
                    );
                } else if nonfa_ok {
                    let window = match mask {
                        AttnMask::Causal => 0,
                        AttnMask::SlidingWindow(w) => *w,
                        AttnMask::Canvas { .. } => unreachable!("nonfa_ok excludes Canvas"),
                    };
                    // Pooled scores scratch [nh, mpad, kv_pad], f32 (f16 on the `nonfa_f16` route;
                    // the softmax overwrites it with f16 P) + split-K PV partials (≤8 splits) f32
                    // — fully written before read (attn_qk fills every [mpad, kv_pad] row; PV
                    // partials are written per split before the reduce), and one set serves every
                    // same-shape layer.
                    let score_bytes = if nonfa_f16 { 2 } else { 4 };
                    let (s_bytes, pv_bytes) =
                        nonfa_scratch_bytes(nh, rows, kv_len, hd, score_bytes);
                    let s = pooled(pool, be_, "nonfa_s", s_bytes)?;
                    let pv = pooled(pool, be_, "nonfa_pv", pv_bytes)?;
                    let kcb = match &kc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*k_cache)?,
                    };
                    let vcb = match &vc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*v_cache)?,
                    };
                    rec.attention_prefill_nonfa(
                        r(*q)?,
                        kcb,
                        vcb,
                        r(*dst)?,
                        pool[&s].as_ref(),
                        pool[&pv].as_ref(),
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        window,
                        *scale,
                        nonfa_f16,
                    );
                } else if nc_fa_ok {
                    let window = match mask {
                        AttnMask::Causal => 0,
                        AttnMask::SlidingWindow(w) => *w,
                        AttnMask::Canvas { .. } => unreachable!("nc_fa_ok excludes Canvas"),
                    };
                    let kcb = match &kc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*k_cache)?,
                    };
                    let vcb = match &vc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*v_cache)?,
                    };
                    rec.attention_prefill_nc_fa(
                        r(*q)?,
                        kcb,
                        vcb,
                        r(*dst)?,
                        rows,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos,
                        window,
                        *scale,
                        cap,
                    );
                } else if split_ok {
                    // `canvas_lo` (computed above) rides a SEPARATE param into
                    // `attn_kv_split` — `window` stays the ordinary causal/SWA value (0 for
                    // Canvas; unused by the shader when `canvas_lo` is set).
                    let window = match mask {
                        AttnMask::Causal => 0,
                        AttnMask::SlidingWindow(w) => *w,
                        AttnMask::Canvas { .. } => 0,
                    };
                    let n_chunks = span.div_ceil(chunk);
                    // Scratch scales with rows (rows*nh partial planes); rows==1 keeps the old
                    // decode sizes, so the hot decode pool entries are unchanged.
                    let pm = pooled(pool, be_, "split_pm", rows * nh * n_chunks * 4)?;
                    let pl = pooled(pool, be_, "split_pl", rows * nh * n_chunks * 4)?;
                    let pacc = pooled(pool, be_, "split_pacc", rows * nh * n_chunks * hd * 4)?;
                    let kcb = match &kc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*k_cache)?,
                    };
                    let vcb = match &vc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*v_cache)?,
                    };
                    // KV u64/BDA (#74): fork the split-K partial read to the pointer twin when both KV
                    // buffers expose a device address. `kcb`/`vcb` MAY be the dequant scratch (rows>1
                    // quantized KV prefill) — those are Activations with no address and fall through to
                    // the bound arm, which is why this kernel stays dual-arm. Bit-identical either way.
                    // Lever 1: mainline low-bit KV decode → the INLINE-decode build (`kv_ml`), which
                    // reads the compact cache directly (no f16 scratch was allocated: `decode_inline`
                    // drove `deq_k`/`deq_v` false, so `kcb`/`vcb` ARE the quant cache with a device
                    // address → the `(Some, Some)` arm). `decode_inline` ⟹ `split_ok` here, so this
                    // is the arm that fires. None for f16/Q8/prefill.
                    let kv_ml = if decode_inline { Some(kdt) } else { None };
                    match (kcb.device_addr(), vcb.device_addr()) {
                        (Some(ka), Some(va)) => rec.attn_kv_split_at(
                            r(*q)?,
                            kcb,
                            vcb,
                            ka,
                            va,
                            r(*dst)?,
                            pool[&pm].as_ref(),
                            pool[&pl].as_ref(),
                            pool[&pacc].as_ref(),
                            rows,
                            pos,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            chunk,
                            n_chunks,
                            *scale,
                            window,
                            canvas_lo,
                            k_q8_eff,
                            v_q8_eff,
                            cap,
                            batched_attn,
                            kv_ml,
                        ),
                        _ => rec.attn_kv_split(
                            r(*q)?,
                            kcb,
                            vcb,
                            r(*dst)?,
                            pool[&pm].as_ref(),
                            pool[&pl].as_ref(),
                            pool[&pacc].as_ref(),
                            rows,
                            pos,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            chunk,
                            n_chunks,
                            *scale,
                            window,
                            canvas_lo,
                            k_q8_eff,
                            v_q8_eff,
                            cap,
                            batched_attn,
                        ),
                    }
                } else {
                    let window = match mask {
                        AttnMask::Causal => 0,
                        AttnMask::SlidingWindow(w) => *w,
                        AttnMask::Canvas { .. } => {
                            return Err(be(
                                "vulkan adapter: AttnMask::Canvas requires the split-K attention \
                                 path (split_ok) — the scalar attn_kv fallback doesn't carry \
                                 a bidirectional `lo` override",
                            ));
                        }
                    };
                    let kcb = match &kc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*k_cache)?,
                    };
                    let vcb = match &vc_key {
                        Some(k) => pool[k].as_ref(),
                        None => r(*v_cache)?,
                    };
                    // KV u64/BDA (#74): fork to the pointer-read twin when both KV buffers expose a
                    // device address (KvCache always does; the dequant scratch may not). Bit-identical
                    // to the bound dispatch below, which is why this kernel stays dual-arm.
                    match (kcb.device_addr(), vcb.device_addr()) {
                        (Some(ka), Some(va)) => rec.attn_kv_at(
                            r(*q)?,
                            kcb,
                            vcb,
                            ka,
                            va,
                            r(*dst)?,
                            rows,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            pos,
                            window,
                            *scale,
                            k_q8_eff,
                            v_q8_eff,
                            cap,
                        ),
                        _ => rec.attn_kv(
                            r(*q)?,
                            kcb,
                            vcb,
                            r(*dst)?,
                            rows,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            pos,
                            window,
                            *scale,
                            k_q8_eff,
                            v_q8_eff,
                            cap,
                        ),
                    }
                }
            }
        }
        // Per-head RMSNorm == rmsnorm over rows*n_head rows of head_dim (gemma4's weightless
        // V-norm passes a ones weight → out = x/rms; llama4's post-rope weightless Q/K L2-norm
        // runs in-place on the f16 rope scratch — `x`'s dtype picks the f16 or f32 kernel, `w`
        // (the ones-vector weight) stays f32 either way). `weight: None` (deepseek4's Q norm) is
        // the genuinely weightless build with no `w` binding at all.
        Op::QkNorm {
            x,
            weight,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
            ..
        } => {
            let (rows_n, dim) = ((*rows * *n_head) as usize, *head_dim as usize);
            let f16 = matches!(graph.desc(*x).dtype, infr_core::DType::F16);
            match (weight, f16) {
                (Some(w), true) => rec.rmsnorm_f16(r(*x)?, r(*w)?, r(*dst)?, rows_n, dim, *eps),
                (Some(w), false) => rec.rmsnorm(r(*x)?, r(*w)?, r(*dst)?, rows_n, dim, *eps),
                (None, false) => rec.rmsnorm_nw(r(*x)?, r(*dst)?, rows_n, dim, *eps),
                // No -DNO_WEIGHT -DF16IO build: deepseek4's weightless Q norm runs on the f32
                // wq_b output, and a variant nothing dispatches is a variant nothing tests.
                (None, true) => {
                    return Err(be(
                        "vulkan adapter: Op::QkNorm { weight: None } over an f16 x has no kernel \
                         — the weightless per-head RMSNorm is built f32-only (rmsnorm_nw)",
                    ));
                }
            }
        }
        // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate) — one dispatch
        // instead of QkNorm→GatedAct's two, removing the read-after-write barrier between them.
        Op::GatedRmsNorm {
            x,
            weight,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
            eps,
        } => {
            rec.rmsnorm_gate(
                r(*x)?,
                r(*weight)?,
                r(*gate)?,
                r(*dst)?,
                (*rows * *n_head) as usize,
                *head_dim as usize,
                *eps,
            );
        }
        // Qwen3-Next SSM: depthwise causal conv + SiLU (rolling conv `state` mutated in place).
        Op::Conv1dSilu {
            x,
            weight,
            state,
            dst,
            rows,
            channels,
            kernel,
        } => {
            // Batch (rows ≥ kconv-1): all rows·cc outputs in parallel + a history rebuild pass,
            // instead of the token-serial history walk. Decode keeps the sequential kernel.
            let cv = if *rows as usize >= (*kernel as usize).saturating_sub(1).max(2) {
                Recorder::conv1d_silu_batch
            } else {
                Recorder::conv1d_silu
            };
            cv(
                rec,
                r(*x)?,
                r(*weight)?,
                r(*state)?,
                r(*dst)?,
                *rows as usize,
                *channels as usize,
                *kernel as usize,
            );
        }
        // LFM gated short convolution: the same seq/batch split as Conv1dSilu above, on the
        // `-DSHORTCONV` builds of its shaders.
        Op::ShortConv {
            bcx,
            weight,
            state,
            dst,
            rows,
            channels,
            kernel,
        } => {
            let cv = if *rows as usize >= (*kernel as usize).saturating_sub(1).max(2) {
                Recorder::shortconv_batch
            } else {
                Recorder::shortconv
            };
            cv(
                rec,
                r(*bcx)?,
                r(*weight)?,
                r(*state)?,
                r(*dst)?,
                *rows as usize,
                *channels as usize,
                *kernel as usize,
            );
        }
        // LFM3 attention output gate: one sigmoid per (row, head).
        Op::HeadGate {
            x,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
        } => {
            rec.head_gate(
                r(*x)?,
                r(*gate)?,
                r(*dst)?,
                (*rows * *n_head * *head_dim) as usize,
                *head_dim as usize,
            );
        }
        // Qwen3-Next gated DeltaNet recurrence (persistent `state` S mutated in place).
        Op::DeltaNet {
            q,
            k,
            v,
            b,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows,
            n_vhead,
            n_khead,
            head_k,
            head_v,
            eps,
            src_stride,
        } => {
            // Prefill AND multi-row batches (rows ≥ 2): the chunkwise delta rule processes up to 32
            // tokens per state traversal (matmuls + a triangular solve) instead of the token-serial
            // recurrence — the difference between rows and ⌈rows/32⌉ sequential state sweeps. The
            // partial-chunk case (rows < 32, one chunk) is the SAME shader path prefill already uses
            // for its tail chunk (c = min(32, rows-base) is masked throughout deltanet_chunked.comp /
            // deltanet_prep.comp), so this isn't a new code path — just a lower row count triggering
            // it. Threshold was 32 (i.e. only prefill); MTP verify runs a batched trunk forward over
            // only m≈2-19 rows (committed_suffix ++ drafted, prefix-diffed) and was stranded on the
            // sequential kernel below 32, capping the whole spec-decode cycle (verify was 68-69% of
            // it). Measured crossover (gemm_bench.rs microbench, qwen35 dims nv=nk=16 kd=vd=128,
            // isolated dispatch cost): chunked_split beats sequential at EVERY row count from 1..32
            // (2.0x at rows=1 up to 8.2x at rows=32; rows=2..8, the MTP-verify range, is 3.2-4.4x).
            // rows=1 stays on the sequential kernel anyway — this is plain single-token decode, out
            // of scope here (decode has its own hot path; the extra transient-buffer allocs below
            // aren't free at decode's much higher call frequency, unlike prep+scan's per-call cost
            // which the microbench doesn't include either but easily amortizes at rows≥2). The
            // real-workload win: MTP 4B, `deltanet` total dropped 116.3ms→~28ms (prep+gates+scan) at
            // an identical (bit-exact) accept pattern across a 128-token run. The default is the
            // SPLIT form (parallel prep/gates passes + a light state-coupled scan; the monolithic
            // kernel duplicated the prep work per column block). `deltanet.prefill_mode` picks the
            // kernels ([`deltanet_route`]): `serial` forces sequential (A/B, also the m==1-decode
            // behavior); `chunked` keeps the chunked math but in the monolithic kernel (A/B).
            let (rows_, nv_, nk_, kd_, vd_) = (
                *rows as usize,
                *n_vhead as usize,
                *n_khead as usize,
                *head_k as usize,
                *head_v as usize,
            );
            // Every DeltaNet kernel caches a key head in shared memory sized by `DN_MAX_KD`.
            if kd_ > DN_MAX_KD {
                return Err(be(format!(
                    "vulkan adapter: Op::DeltaNet head_k {kd_} exceeds the kernels' \
                     {DN_MAX_KD}-wide shared key-head buffers"
                )));
            }
            let route = deltanet_route(
                be_.tuning().deltanet_prefill,
                rows_,
                kd_,
                vd_,
                be_.caps().f16_coopmat(),
            );
            let chunked = route != DeltaNetRoute::Serial;
            // Only the single-row kernel has a strided build; the chunked ones would read k and v
            // from q's prefix.
            if *src_stride > 0 && chunked {
                return Err(be(
                    "vulkan adapter: Op::DeltaNet src_stride on a multi-row batch has no strided \
                     chunked kernel",
                ));
            }
            // DEFAULT prefill path: the token-serial scan with the state column register-resident
            // (norm + gates + seq). The chunked delta rule was believed to win by doing ⌈rows/32⌉
            // state sweeps instead of `rows`, but counted out it does NOT save arithmetic (~420M vs
            // ~402M FMA per layer at Ornith dims: the chunk form trades state sweeps for the
            // triangular solve + D/Dq contractions) — it only shortens the dependency chain, and it
            // pays with LDS state, unroll-blocking runtime trip counts, ~96 workgroup barriers, and
            // only nv·(vd/8)=256 workgroups (~2.7/CU on a 96-CU part → nothing to hide latency).
            // The serial form keeps state in registers, has zero barriers (single-subgroup
            // workgroups; the kd-contractions are subgroupAdd), and launches nv·vd=2048 workgroups.
            // Measured on Ornith-35B pp512: deltanet_scan 31.7ms → deltanet_seq 6.0ms.
            // Needs kd == 128 (RPL=4 register shards) — anything else falls back to chunked below.
            // `deltanet.prefill_mode = chunked_split` forces the old chunked-split path (A/B).
            //
            // NOTE no f16_coopmat gate: coopmat was only ever needed by deltanet_prep's D/Dq
            // contractions, and this path never forms them. So DeltaNet prefill no longer needs
            // coopmat at all — non-coopmat GPUs get the fast path too instead of being routed to
            // the monolithic chunked kernel.
            if route == DeltaNetRoute::Seq {
                // alloc_uninit: every slot the scan reads is written by norm/gates first.
                let kn =
                    be_.alloc_uninit((rows_ * nk_ * kd_ * 4).max(4), BufferUsage::Activations)?;
                let qn =
                    be_.alloc_uninit((rows_ * nk_ * kd_ * 4).max(4), BufferUsage::Activations)?;
                let bet = be_.alloc_uninit((rows_ * nv_ * 4).max(4), BufferUsage::Activations)?;
                let dec = be_.alloc_uninit((rows_ * nv_ * 4).max(4), BufferUsage::Activations)?;
                rec.deltanet_seq_split(
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    kn.as_ref(),
                    qn.as_ref(),
                    bet.as_ref(),
                    dec.as_ref(),
                    rows_,
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                );
                transient.extend([kn, qn, bet, dec]);
                return Ok(());
            }
            // deltanet_chunked_split's prep pass (deltanet_prep.comp) is the ONLY DeltaNet shader
            // using coopmat (the D/Dq dot matrices); deltanet_chunked (monolithic) and deltanet
            // (sequential) are both scalar. `!caps.f16_coopmat` routes to the still-chunked
            // (still fast, just not split-prep) `deltanet_chunked` kernel below instead of the
            // sequential one — chunked math doesn't require coopmat, only this particular prep
            // kernel's implementation does.
            if route == DeltaNetRoute::ChunkedSplit {
                if !kd_.is_multiple_of(DN_PREP_KSTEP) {
                    return Err(be(format!(
                        "vulkan adapter: Op::DeltaNet head_k {kd_} is not a multiple of the \
                         chunked-split prep pass's {DN_PREP_KSTEP}-wide coopmat step"
                    )));
                }
                let nchunk = rows_.div_ceil(32);
                // alloc_uninit: every slot the scan reads is written by prep/gates first.
                let kn =
                    be_.alloc_uninit((rows_ * nk_ * kd_ * 4).max(4), BufferUsage::Activations)?;
                let qn =
                    be_.alloc_uninit((rows_ * nk_ * kd_ * 4).max(4), BufferUsage::Activations)?;
                let dk =
                    be_.alloc_uninit((nchunk * nk_ * 1024 * 4).max(4), BufferUsage::Activations)?;
                let dq =
                    be_.alloc_uninit((nchunk * nk_ * 1024 * 4).max(4), BufferUsage::Activations)?;
                let bg =
                    be_.alloc_uninit((nchunk * nv_ * 32 * 4).max(4), BufferUsage::Activations)?;
                let gg =
                    be_.alloc_uninit((nchunk * nv_ * 32 * 4).max(4), BufferUsage::Activations)?;
                rec.deltanet_chunked_split(
                    r(*q)?,
                    r(*k)?,
                    r(*v)?,
                    r(*b)?,
                    r(*a)?,
                    r(*a_coef)?,
                    r(*dt_bias)?,
                    r(*state)?,
                    r(*dst)?,
                    kn.as_ref(),
                    qn.as_ref(),
                    dk.as_ref(),
                    dq.as_ref(),
                    bg.as_ref(),
                    gg.as_ref(),
                    rows_,
                    nv_,
                    nk_,
                    kd_,
                    vd_,
                    *eps,
                );
                transient.extend([kn, qn, dk, dq, bg, gg]);
            } else {
                // Strided DeltaNet: q/k/v are per-row slices of one buffer (`Op::DeltaNet`'s
                // `src_stride`), which the runner emits only on a backend that reports
                // `deltanet_strided`.
                if *src_stride > 0 {
                    let stride = *src_stride as usize;
                    rec.deltanet_strided(
                        r(*q)?,
                        r(*k)?,
                        r(*v)?,
                        r(*b)?,
                        r(*a)?,
                        r(*a_coef)?,
                        r(*dt_bias)?,
                        r(*state)?,
                        r(*dst)?,
                        rows_,
                        nv_,
                        nk_,
                        kd_,
                        vd_,
                        *eps,
                        stride,
                    );
                } else {
                    let dn = if chunked {
                        Recorder::deltanet_chunked
                    } else {
                        Recorder::deltanet
                    };
                    dn(
                        rec,
                        r(*q)?,
                        r(*k)?,
                        r(*v)?,
                        r(*b)?,
                        r(*a)?,
                        r(*a_coef)?,
                        r(*dt_bias)?,
                        r(*state)?,
                        r(*dst)?,
                        rows_,
                        nv_,
                        nk_,
                        kd_,
                        vd_,
                        *eps,
                    );
                } // if *src_stride > 0
            }
        }
        // Elementwise gemma logit softcap `y = cap·tanh(x/cap)` (in-place safe).
        Op::Softcap { x, dst, cap, n } => {
            rec.softcap(r(*x)?, r(*dst)?, *cap, *n as usize);
        }
        Op::EmbedGather {
            ids,
            table,
            dst,
            rows,
            ne,
            scale,
        } => {
            let dt = graph.desc(*table).dtype;
            rec.embed_gather(
                dt,
                r(*table)?,
                r(*ids)?,
                r(*dst)?,
                *rows as usize,
                *ne as usize,
                *scale,
            )?;
        }
        Op::GatherI32 {
            ids,
            table,
            dst,
            rows,
            ne,
        } => {
            let dt = graph.desc(*table).dtype;
            if dt != infr_core::DType::I32 {
                return Err(be(format!(
                    "vulkan adapter: Op::GatherI32 copies integers verbatim — its table must be \
                     I32, got {dt:?}"
                )));
            }
            rec.gather_i32(r(*table)?, r(*ids)?, r(*dst)?, *rows as usize, *ne as usize);
        }
        Op::Sample {
            x,
            u,
            dst,
            n,
            top_k,
            temp,
            top_p,
        } => {
            // `sample_topk.comp` gathers candidates into `shared float gval[KMAX]`; a top_k of 1
            // is greedy and belongs to `Op::Argmax`.
            if !(2..=crate::gemm::SAMPLE_KMAX).contains(&(*top_k as usize)) {
                return Err(be(format!(
                    "vulkan adapter: Op::Sample top_k {top_k} is outside the GPU sampler's \
                     2..={} range",
                    crate::gemm::SAMPLE_KMAX
                )));
            }
            let cand = pooled(pool, be_, "sample_cand", 2 * 256 * *top_k as usize * 4)?;
            match mode {
                // Record-once/self-advancing path (single-shot `execute` OR chained
                // `execute_chain` — the same recording serves both): `u` is a 64-slot ring keyed
                // by the self-advancing `params[0]`, matching `id_log`'s ring geometry.
                RopeMode::Dynamic(params) => {
                    rec.sample_topk_chain(
                        r(*x)?,
                        pool[&cand].as_ref(),
                        r(*u)?,
                        *params,
                        r(*dst)?,
                        *n as usize,
                        *top_k as usize,
                        *temp,
                        *top_p,
                    );
                }
                // Classic per-execute recording: `u` is the plain 1-float buffer.
                RopeMode::Static(_) => {
                    rec.sample_topk(
                        r(*x)?,
                        pool[&cand].as_ref(),
                        r(*u)?,
                        r(*dst)?,
                        *n as usize,
                        *top_k as usize,
                        *temp,
                        *top_p,
                    );
                }
            }
        }
        Op::Argmax { x, dst, n, rows } => {
            let part = pooled(pool, be_, "argmax_part", 512 * 4)?;
            rec.argmax(
                r(*x)?,
                pool[&part].as_ref(),
                r(*dst)?,
                *n as usize,
                *rows as usize,
            );
        }
        Op::ArgmaxProb {
            x,
            dst_id,
            dst_prob,
            n,
        } => {
            // 3*256 f32 scratch: (max, idx-bits, sum_exp) triples — see argmax_prob.comp.
            let part = pooled(pool, be_, "argmax_prob_part", 768 * 4)?;
            rec.argmax_prob(
                r(*x)?,
                pool[&part].as_ref(),
                r(*dst_id)?,
                r(*dst_prob)?,
                *n as usize,
            );
        }
        // The router's own selection and nothing run on it (the teacher-forced tolerance
        // comparison): the router dispatch and the `moe_topk` call of the `Op::MoeFfn` arm below,
        // with no hash selection, so the ids are the ones that arm picks from the same operands.
        // Keep the two in step; `gpu_seam_tolerance_own_routing_is_the_selection_it_runs` fails
        // when they select differently.
        Op::MoeRoute {
            router_x,
            router,
            exp_probs_b,
            dst_ids,
            dst_scores,
            ne,
            n_expert,
            n_used,
            gating,
            n_expert_groups,
            n_expert_groups_used,
        } => {
            if dst_scores.is_some() {
                return Err(be(
                    "vulkan adapter: Op::MoeRoute dst_scores is not implemented (moe_topk writes \
                     the selection, not the scores it ranked by)",
                ));
            }
            let (ne, n_expert, n_used) = (*ne as usize, *n_expert as usize, *n_used as usize);
            let rows = graph.desc(*router_x).numel() / ne;
            let gating_u32 = match gating {
                infr_core::graph::MoeGating::Softmax => 0u32,
                infr_core::graph::MoeGating::Sigmoid => 1u32,
                infr_core::graph::MoeGating::SqrtSoftplus => 2u32,
            };
            let bias_buf: &dyn Buffer = match exp_probs_b {
                Some(epb) => r(*epb)?,
                None => be_.unused_binding()?,
            };
            let logits = pooled(pool, be_, "moe_route_logits", rows * n_expert * 4)?;
            // `moe_topk` writes a weight per slot as well; nothing reads these.
            let wts = pooled(pool, be_, "moe_route_wts", rows * n_used * 4)?;
            let (rxb, rw) = (r(*router_x)?, r(*router)?);
            let rdt = graph.desc(*router).dtype;
            if native_dense_supported(rdt) {
                rec.linear_native(rdt, rw, 0, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
            } else if matches!(rdt, infr_core::DType::F32) {
                rec.linear_f32(rw, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
            } else {
                rec.linear(rw, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
            }
            rec.moe_topk(
                pool[&logits].as_ref(),
                r(*dst_ids)?,
                pool[&wts].as_ref(),
                bias_buf,
                rows,
                n_expert,
                n_used,
                1.0,
                gating_u32,
                false,
                exp_probs_b.is_some(),
                *n_expert_groups,
                *n_expert_groups_used,
                be_.unused_binding()?,
                false,
            )?;
        }
        // MoE FFN (single token): router GEMV → GPU-resident top-k (gating-dependent weighting,
        // ×scale) → fused multi-slot expert SwiGLU (gate/up share the row, down reads each slot's
        // act) → weighted accumulate. Mirrors the production GPU-resident decode path
        // (transformer.rs) and the CPU `Op::MoeFfn` interpreter. Expert banks must use an
        // id-native quant format.
        Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            down_scale,
            fused_gate_up,
            dst,
            ne,
            n_expert,
            n_used,
            n_ff_exp,
            scale,
            act,
            gating,
            norm_w,
            weight_before,
            ep_band,
            exp_probs_b,
            n_expert_groups,
            n_expert_groups_used,
            swiglu_clamp,
            expert_ids,
        } => {
            // Router gating (softmax vs sigmoid) and renormalization are `moe_topk` push-constant
            // flags — see its shader doc. `weight_before` (llama4: the routing weight scales the
            // expert INPUT) is folded in as a post-GEMM/GEMV, pre-activation scale of the gate/up
            // outputs (`moe_weight_scale`, exact since gate/up are linear — see its shader doc),
            // with the corresponding accumulate/reduce stage told `prescaled` so it doesn't also
            // apply the weight to the (already-weighted) down output.
            let gating_u32 = match gating {
                infr_core::graph::MoeGating::Softmax => 0u32,
                infr_core::graph::MoeGating::Sigmoid => 1u32,
                infr_core::graph::MoeGating::SqrtSoftplus => 2u32,
            };
            // exp_probs_b: resolve if present, else bind the backend's placeholder (the shader
            // ignores it when `has_bias == 0`). One float is enough — the shader reads only
            // indices < n_expert, which push constants clamp before the bias buffer is touched.
            let bias_buf: &dyn Buffer = if let Some(epb) = exp_probs_b {
                r(*epb)?
            } else {
                be_.unused_binding()?
            };
            let has_bias = exp_probs_b.is_some();
            // DeepSeek V4 hash routing: the selection arrives pre-gathered, so `moe_topk` copies
            // it in and skips its whole selection phase (see `moe_topk.comp`). Same dummy-bind
            // shape as `bias_buf` when absent. The two SELECTION-only inputs have nothing left to
            // select on a hash layer, so refuse rather than ignore them.
            let hash_buf: &dyn Buffer = if let Some(hid) = expert_ids {
                r(*hid)?
            } else {
                be_.unused_binding()?
            };
            let hash = expert_ids.is_some();
            if hash && (has_bias || *n_expert_groups > 1) {
                return Err(be(
                    "vulkan adapter: MoeFfn expert_ids (hash routing) supplies the selection — \
                     exp_probs_b and group routing have nothing to select",
                ));
            }
            if swiglu_clamp.is_some() && (matches!(act, Activation::Sigmoid) || *weight_before) {
                return Err(be(
                    "vulkan adapter: MoeFfn swiglu_clamp needs a gated SiLU/GELU with \
                     output-side weighting",
                ));
            }
            let (ne, n_expert, n_used, nff) = (
                *ne as usize,
                *n_expert as usize,
                *n_used as usize,
                *n_ff_exp as usize,
            );
            // Expert-parallel (multi-GPU EP) band: under EP this rank's bound expert banks
            // (`gate_exps`/`up_exps`/`down_exps`) hold ONLY experts `[ep_lo, ep_lo+n_expert_local)`
            // of the global `n_expert`. The router GEMV + `moe_topk` below still run over the FULL
            // `n_expert` (the router weight is replicated, so every rank makes the identical global
            // top-k selection); a `moe_ep_band_remap` right after top-k rewrites the selected ids
            // into this rank's LOCAL shard indices (out-of-band → id 0, weight 0) so the expert
            // GEMV/GEMM stages index the local bank (`n_expert_local` distinct experts) and the
            // weighted combine drops the assignments this rank doesn't own. The EP backend then
            // all-reduces every rank's partial `dst`. `None` (single-device) ⇒ `n_expert_local ==
            // n_expert`, no remap ⇒ byte-identical to before this field existed.
            let (ep_lo, n_expert_local) =
                ep_band.map_or((0u32, n_expert), |(b, nl)| (b, nl as usize));
            // Fused gate_up_exps stores BOTH roles per expert ([ne, 2*nff, n_expert]) — the id-native
            // dtype check below reads `up_exps` too, but the call site binds it to the SAME handle as
            // `gate_exps` when fused (never separately read), so the dtype check still holds.
            // `down_exps` is ALWAYS width-`nff` per expert (unaffected by a fused gate/up) — its own
            // stride, used by the per-token path below (the batched path never sees `fused_gate_up`,
            // guarded above, so reusing `stride` there for gate/up/down alike stays correct).
            let stride = if *fused_gate_up { 2 * nff } else { nff } * ne;
            let down_stride = nff * ne;
            let (gdt, udt, ddt) = (
                graph.desc(*gate_exps).dtype,
                graph.desc(*up_exps).dtype,
                graph.desc(*down_exps).dtype,
            );
            if !(crate::linear::native_id_kernel_name(gdt).is_some()
                && crate::linear::native_id_kernel_name(udt).is_some()
                && crate::linear::native_id_kernel_name(ddt).is_some())
            {
                return Err(be(
                    "vulkan adapter: MoeFfn expert banks need an id-native quant format",
                ));
            }
            let rows = graph.desc(*x).numel() / ne;
            // ── BATCHED MoE FFN (rows > 1: the seam's prefill chunks AND DiffusionGemma's canvas
            // denoise): GPU-resident expert routing (top-k → bucket count/scan/scatter, all
            // on-GPU) + a prologue that writes per-expert INDIRECT dispatch args from the counts —
            // so the whole expert loop records with NO host readback (indirect dispatch sizes the
            // GEMMs from the on-GPU counts). Gate/up AND down each independently accept
            // Q4_K/Q5_K/Q6_K/Q8_0/Q5_0/Q5_1/Q2_K/Q3_K (split OR fused gate/up; Q5_0 is what the
            // shipped diffusiongemma-26B-A4B-it-GGUF's down banks use; Q5_1 is what the shipped
            // gemma-4-26B-A4B-it-GGUF's down banks use (29/30 layers); Q5_K/Q6_K is what
            // unsloth-dynamic Qwen3.6-MoE quants mix into most layers' gate/up/down banks;
            // Q2_K/Q3_K is Llama-4-Scout's shipped gate/up (Q2_K) and down (Q3_K) — every dtype
            // routes through the SAME dtype-generic `matmul_mmq_experts` dp4a kernel table, so
            // there's no per-role dtype restriction beyond that shared set — MXFP4/NVFP4 joined it
            // via the IQ4_NL signed-codebook treatment, IQ2_S/IQ3_S (the UD-IQ3_S expert pair) via
            // shared-LUT grid staging. The remaining non-mmq formats (IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS,
            // ternary, floats — see `MOE_MMQ_DTYPES`'s DELIBERATE EXCLUSIONS doc) route through the
            // per-token path below regardless of role.
            //
            // Fused gate_up (diffusion-gemma): native block formats can't be split at an
            // arbitrary row offset without block-alignment gymnastics (Q4_K's superblocks straddle
            // 256-element runs), so instead of two GEMMs at different `w_off`s we run ONE GEMM
            // over the whole [ne, 2*nff] expert slice (`gu_width` below) and split gate/up in the
            // activation kernel — `gelu_mul_fused`/`silu_mul_fused` already implement exactly that
            // split (gate half first, up half second per row), reused unchanged from the per-token
            // path. Split gate/up (qwen3moe): unchanged two-GEMM shape.
            //
            // Gated on `rows > moe_small_m_threshold()` (not `rows > 1`): tiny prefill chunks (e.g.
            // `pp4`) take the small-m fast path below instead — see its doc for why.
            // ALSO gated on `caps.i8_dot`: the batched path's expert GEMM (`matmul_mmq_experts`,
            // below) is dp4a int8 ONLY — no coopmat, no scalar sibling. A device lacking packed
            // integer dot product falls through to the small-m path unconditionally instead (its
            // `linear_native_id_multi` id-indexed GEMVs are plain dequant-in-shader, no dp4a) —
            // correct for any `rows`, just without the batched path's cross-token weight-bank
            // reuse (a real perf cost for large-batch MoE prefill on such hardware). The tuning
            // switch `moe.int8_experts` turns the same arms off on a device that has the dot. A
            // gate/up or down width the expert GEMMs' column tile does not divide takes it too
            // (`infr_core::tensor::moe_expert_gemm_widths_ok`: they cover whole tiles only and
            // would leave the rest of the output unwritten). The small-m path is correct at any
            // row count but was measured only up to `infr_core::tensor::MOE_SMALL_M_CHUNK_CAP`
            // rows, and a full default chunk through it can hang the GPU (see
            // `moe_small_m_threshold`), so the seam caps such a model's prefill chunk at that
            // height; this arm does not bound `rows` itself.
            let gu_width = if *fused_gate_up { 2 * nff } else { nff };
            if rows > moe_small_m_threshold(be_)
                && be_.caps().i8_dot
                && be_.tuning().moe_int8_experts
                && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne)
            {
                // `matmul_mmq_experts` is dtype-generic (dp4a mmq kernels exist for every dtype in
                // `infr_core::tensor::MOE_MMQ_DTYPES` — that's why `down_ok` already covered the
                // wider set) and role-agnostic (gate/up/down all call the SAME function, just with
                // a different weight handle and stride) — so gate/up get the SAME coverage as
                // down. The uncovered grid i-quants (IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS), ternary (TQ*),
                // and float banks have no dp4a-mmq kernel (deliberate — see `MOE_MMQ_DTYPES`'s
                // EXCLUSIONS doc) and stay out; those experts keep the per-token path below.
                //
                // `MOE_MMQ_DTYPES` is the SINGLE SOURCE OF TRUTH this gate and infr-llama/seam/
                // runner.rs's `moe_mmq_ok` both derive from — see its doc for why a mismatch here
                // either silently falls back to per-token prefill (this gate stricter) or compiles
                // a batched graph this adapter then rejects (that gate stricter), and
                // `moe_mmq_drift_test` (this crate's test suite) for the guard that catches drift.
                let mmq_ok = infr_core::tensor::moe_mmq_ok;
                let down_ok = mmq_ok(ddt);
                let act_ok = if *fused_gate_up {
                    matches!(act, Activation::Silu | Activation::Gelu)
                } else {
                    // qwen3moe/llama4 (the split-gate_up batched callers) ship SiLU only; a non-
                    // fused GELU batched kernel doesn't exist (no caller needs it today).
                    matches!(act, Activation::Silu)
                };
                if !(mmq_ok(gdt) && mmq_ok(udt) && down_ok && act_ok) {
                    return Err(be(format!(
                        "vulkan adapter: batched MoeFfn needs a dtype in \
                         infr_core::tensor::MOE_MMQ_DTYPES for gate/up/down \
                         (+ SiLU, or GELU when fused_gate_up) \
                         (got gate={gdt:?} up={udt:?} \
                         down={ddt:?} act={act:?} fused={fused_gate_up})"
                    )));
                }
                let alu = |n: usize| be_.alloc_uninit(n.max(4), BufferUsage::Activations);
                let n_pairs = rows * n_used;
                let xb = r(*x)?;
                let yb = r(*dst)?;
                // diffusion-gemma's router reads a DIFFERENTLY normalized/scaled row than the
                // experts (see the `Op::MoeFfn` doc); qwen3moe binds the same handle as `x`.
                let rxb = r(*router_x)?;

                // ── SINGLE-DISPATCH-PER-STAGE pipeline over the PACKED bucket layout. The old
                // shape ran every stage per expert (8-way waves of indirect dispatches): ~1050
                // dispatches and ~110 barriers per layer, and at pp512 the launch/serialization
                // overhead — not GEMM math — was ~60% of MoE prefill GPU time (quant 25%,
                // gather+scatter+silu 34%). Instead every stage runs ONCE over all n_pairs
                // packed rows: the expert GEMMs put the expert id on gl_WorkGroupID.y
                // (segment = offsets[e]..+counts[e], worst-case row tiles exit immediately),
                // gather fuses into the activation quant, and a per-token reduce over `inv_pos`
                // (assignment → bucket slot, fixed slot order — deterministic, no atomics)
                // replaces the KWAY per-set dst copies + adds. ~13 dispatches per layer, no
                // indirect args, no host readback.
                //
                // The GEMM As stage reads up to 63 rows past a segment end (garbage, results
                // discarded) — pad the packed row dimension so the LAST expert's overread stays
                // in-bounds.
                let npad = n_pairs.div_ceil(64) * 64 + 64;
                let logits = alu(rows * n_expert * 4)?;
                let ids = alu(n_pairs * 4)?;
                let wts = alu(n_pairs * 4)?;
                // Bucket arrays index the LOCAL expert shard under EP (ids are remapped to
                // `[0, n_expert_local)` right after top-k); `n_expert_local == n_expert` off EP.
                // Device-zeroed by `rec.zero(counts,…)` below (bucket_count accumulates), so the
                // non-blocking `alu` alloc is correct — the blocking zeroing alloc would add one
                // pointless host `queue_wait_idle` per MoE layer for a buffer re-zeroed on-GPU anyway.
                let counts = alu(n_expert_local * 4)?;
                let offsets = alu(n_expert_local * 4)?;
                let fill = alu(n_expert_local * 4)?;
                let bucket_rows = alu(n_pairs * 4)?;
                let bucket_wts = alu(n_pairs * 4)?;
                let inv_pos = alu(n_pairs * 4)?;

                // Packed scratch, POOLED — one set serves every MoE layer in the graph. `gu_width`
                // is the fused gate|up GEMM's output width (2*nff) vs split's (nff); `ue` (the
                // split path's separate up-projection buffer) is unused/unallocated when fused.
                let qa = pooled(pool, be_, "moe_qa", npad * ne)?;
                let qda = pooled(pool, be_, "moe_qda", npad * (ne / 32) * 2)?;
                let qsa = pooled(pool, be_, "moe_qsa", npad * (ne / 32) * 2)?;
                let ge = pooled(pool, be_, "moe_ge", npad * gu_width * 4)?;
                let ue = if *fused_gate_up {
                    None
                } else {
                    Some(pooled(pool, be_, "moe_ue", npad * nff * 4)?)
                };
                let ae = pooled(pool, be_, "moe_ae", npad * nff * 4)?;
                let dqa = pooled(pool, be_, "moe_dqa", npad * nff)?;
                let dda = pooled(pool, be_, "moe_dda", npad * (nff / 32) * 2)?;
                let dsa = pooled(pool, be_, "moe_dsa", npad * (nff / 32) * 2)?;
                let ye = pooled(pool, be_, "moe_ye", npad * ne * 4)?;
                // `quant_q8.experts_hi`: each stage whose GEMMs all have an outlier build quantizes
                // on it and carries each block's outlier remainder (`vec2`, 8 bytes a block).
                let hi = be_.tuning().quant_q8_experts_hi;
                let gu_hi = hi
                    && crate::recorder::moe_mmq_hi_ok(gdt)
                    && (*fused_gate_up || crate::recorder::moe_mmq_hi_ok(udt));
                let down_hi = hi && crate::recorder::moe_mmq_hi_ok(ddt);
                let qha = if gu_hi {
                    Some(pooled(pool, be_, "moe_qha", npad * (ne / 32) * 8)?)
                } else {
                    None
                };
                let dha = if down_hi {
                    Some(pooled(pool, be_, "moe_dha", npad * (nff / 32) * 8)?)
                } else {
                    None
                };

                // Router logits for all rows (on `router_x`, NOT `x`), then GPU routing.
                let rdt = graph.desc(*router).dtype;
                let rw = r(*router)?;
                rec.op_part(Part::Router);
                if native_dense_supported(rdt) {
                    rec.linear_native(rdt, rw, 0, rxb, logits.as_ref(), rows, ne, n_expert);
                } else if matches!(rdt, infr_core::DType::F32) {
                    rec.linear_f32(rw, rxb, logits.as_ref(), rows, ne, n_expert);
                } else {
                    rec.linear(rw, rxb, logits.as_ref(), rows, ne, n_expert);
                }
                rec.op_part(Part::ExpertsGateUp);
                rec.moe_topk(
                    logits.as_ref(),
                    ids.as_ref(),
                    wts.as_ref(),
                    bias_buf,
                    rows,
                    n_expert,
                    n_used,
                    *scale,
                    gating_u32,
                    *norm_w,
                    has_bias,
                    *n_expert_groups,
                    *n_expert_groups_used,
                    hash_buf,
                    hash,
                )?;
                // EP: rewrite the global top-k ids into this rank's local shard indices before the
                // bucket sort (out-of-band → id 0, weight 0 — those assignments bucket harmlessly
                // and the weighted combine drops them). No-op off EP.
                if ep_band.is_some() {
                    rec.moe_ep_band_remap(
                        ids.as_ref(),
                        wts.as_ref(),
                        n_pairs,
                        ep_lo,
                        ep_lo + n_expert_local as u32,
                    );
                }
                rec.zero(counts.as_ref(), n_expert_local);
                // Clear the scatter's `fill` counters here (independent of `counts`) so the parallel
                // clear overlaps the count/scan rather than riding the 1-lane serial scan.
                rec.zero(fill.as_ref(), n_expert_local);
                rec.moe_bucket_count(ids.as_ref(), counts.as_ref(), n_pairs);
                rec.moe_bucket_scan(counts.as_ref(), offsets.as_ref(), n_expert_local);
                // Per-expert down_scale (diffusion-gemma) is baked into `bucket_wts` HERE (the
                // scatter already has the expert id in hand to index it) rather than as a separate
                // post-GEMM pass — `moe_scatter_reduce` then needs no changes at all, and the
                // scale multiply is exactly equivalent to `moe_accumulate_scaled`'s per-token
                // semantics since it's linear in the down output.
                let dsb: Option<&dyn Buffer> = match down_scale {
                    Some(ds) => Some(r(*ds)?),
                    None => None,
                };
                rec.moe_bucket_scatter(
                    ids.as_ref(),
                    wts.as_ref(),
                    offsets.as_ref(),
                    fill.as_ref(),
                    bucket_rows.as_ref(),
                    bucket_wts.as_ref(),
                    inv_pos.as_ref(),
                    dsb,
                    n_pairs,
                    n_used,
                );

                let (gw, dw) = (r(*gate_exps)?, r(*down_exps)?);
                // Gather+quant all assignments into the packed layout in one pass.
                let qh = qha.map(|k| pool[&k].as_ref());
                rec.quant_q8_gather_with(
                    xb,
                    bucket_rows.as_ref(),
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    pool[&qsa].as_ref(),
                    qh,
                    n_pairs,
                    ne,
                );
                // `sact` (the activation's per-block min-correction sums) is only READ by the
                // dtypes in `infr_core::tensor::MOE_MMQ_SACT_DTYPES` (Q4_K/Q5_K/Q5_1/Q4_1) — the
                // rest of `MOE_MMQ_DTYPES` are symmetric (no min term), and Q2_K (also
                // min-carrying) self-computes its own narrower Σx in-shader instead (its 16-elem
                // sub-block is half `sact`'s 32-elem granularity — see
                // `native_gemm_mmq_q2_k.comp`'s doc). Same split `down_needs_sact` already uses
                // below. Mirrored per-role here since gate/up can each independently be any
                // `MOE_MMQ_DTYPES` member.
                let gate_needs_sact = infr_core::tensor::moe_mmq_needs_sact(gdt);
                rec.matmul_mmq_experts_with(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    gate_needs_sact.then(|| pool[&qsa].as_ref()),
                    qh,
                    gw,
                    0,
                    stride,
                    counts.as_ref(),
                    offsets.as_ref(),
                    pool[&ge].as_ref(),
                    rows,
                    ne,
                    gu_width,
                    n_expert_local,
                    n_used,
                );
                if let Some(ue) = ue {
                    // Split (qwen3moe, llama4): the up GEMM reads the same quantized activations
                    // and writes its own buffer — disjoint from the gate GEMM, no barrier needed.
                    let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
                    rec.suppress_sync(true);
                    rec.matmul_mmq_experts_with(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        up_needs_sact.then(|| pool[&qsa].as_ref()),
                        qh,
                        r(*up_exps)?,
                        0,
                        stride,
                        counts.as_ref(),
                        offsets.as_ref(),
                        pool[&ue].as_ref(),
                        rows,
                        ne,
                        nff,
                        n_expert_local,
                        n_used,
                    );
                    rec.suppress_sync(false);
                    // llama4 weight-before-FFN: scale the gate/up GEMM outputs by the packed
                    // per-pair routing weight (`bucket_wts`, indexed the same way `ge`/`ue` are
                    // packed) BEFORE the activation — exact-equivalent to the CPU's input-side
                    // fold (see `moe_weight_scale`'s doc). `moe_scatter_reduce` below is told
                    // `prescaled` so it doesn't apply the weight a second time.
                    if *weight_before {
                        rec.moe_weight_scale(pool[&ge].as_ref(), bucket_wts.as_ref(), n_pairs, nff);
                        rec.moe_weight_scale(pool[&ue].as_ref(), bucket_wts.as_ref(), n_pairs, nff);
                    }
                    rec.silu_mul(
                        pool[&ge].as_ref(),
                        pool[&ue].as_ref(),
                        pool[&ae].as_ref(),
                        n_pairs * nff,
                        *swiglu_clamp,
                    );
                } else {
                    // Fused: `ge` already holds [n_pairs, 2*nff] (gate half first, up half second
                    // per row) from the single wide GEMM above.
                    if *weight_before {
                        rec.moe_weight_scale(
                            pool[&ge].as_ref(),
                            bucket_wts.as_ref(),
                            n_pairs,
                            gu_width,
                        );
                    }
                    match act {
                        Activation::Silu => rec.silu_mul_fused(
                            pool[&ge].as_ref(),
                            pool[&ae].as_ref(),
                            n_pairs,
                            nff,
                            *swiglu_clamp,
                        ),
                        Activation::Gelu => rec.gelu_mul_fused(
                            pool[&ge].as_ref(),
                            pool[&ae].as_ref(),
                            n_pairs,
                            nff,
                            *swiglu_clamp,
                        ),
                        Activation::Sigmoid => {
                            return Err(be(
                                "vulkan adapter: fused_gate_up batched MoeFfn Sigmoid unsupported",
                            ))
                        }
                    }
                }
                let dh = dha.map(|k| pool[&k].as_ref());
                rec.op_part(Part::ExpertsDown);
                rec.quant_q8_with(
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    dh,
                    n_pairs,
                    nff,
                );
                // The min-carrying down formats (Q4_K/Q5_K's K-quant min, Q5_1/Q4_1's legacy min)
                // bind `sact` — the rest of `MOE_MMQ_DTYPES` are symmetric (no min), and Q2_K
                // self-computes its own min term in-shader (see the gate/up `_needs_sact` comment
                // above), same as the per-token path's dtype-gated `sact` use.
                let down_needs_sact = infr_core::tensor::moe_mmq_needs_sact(ddt);
                rec.matmul_mmq_experts_with(
                    ddt,
                    "expert_down",
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    down_needs_sact.then(|| pool[&dsa].as_ref()),
                    dh,
                    dw,
                    0,
                    down_stride,
                    counts.as_ref(),
                    offsets.as_ref(),
                    pool[&ye].as_ref(),
                    rows,
                    nff,
                    ne,
                    n_expert_local,
                    n_used,
                );
                rec.moe_scatter_reduce(
                    pool[&ye].as_ref(),
                    bucket_wts.as_ref(),
                    inv_pos.as_ref(),
                    yb,
                    rows,
                    ne,
                    n_used,
                    *weight_before,
                );
                transient.extend([
                    logits,
                    ids,
                    wts,
                    counts,
                    offsets,
                    fill,
                    bucket_rows,
                    bucket_wts,
                    inv_pos,
                ]);
                return Ok(());
            }
            // ── SMALL-m fast path (`rows` ≤ `moe_small_m_threshold()`, covering decode's rows==1
            // AND tiny prefill chunks like `pp4`): the batched path above pays a near-fixed
            // per-ACTIVE-expert cost — its tiled GEMM streams that expert's FULL weight bank no
            // matter how few rows use it (inherent to any approach — the weight has to be read
            // once if the expert is used at all), but ALSO pays quant_q8_gather + bucket
            // count/scan/scatter and a 64-row-tile GEMM that computes 60+ garbage rows when only
            // 1-8 are real. For a handful of tokens that overhead dominates. Instead: one dispatch
            // per stage computes ALL `rows*n_used` (token, expert) pairs' id-indexed GEMVs
            // directly against the native block format (no int8 quant pass, no bucket sort) —
            // `linear_native_id_multi`'s `rows` widening (see its doc) flattens `(row, slot)` into
            // the same indexing the decode path always used for its single token. Trade-off: an
            // expert used by more than one of the `rows` tokens gets its weight bank re-read once
            // per occurrence (no shared BM=64-row-tile reuse like the batched path gets), so this
            // loses once `rows` grows enough for cross-token expert overlap to matter — hence the
            // threshold (measured; see `moe_small_m_threshold`'s doc).
            //
            // Per-layer scratch rides the per-execute `pool` (same (tag, bytes) key across layers
            // → same buffer; the recorder's hazard tracking serializes the reuse, exactly like the
            // batched arm's packed scratch above), resolved at each use site via `SmB::get(pool)`.
            // Every one of these 7 buffers is FULLY WRITTEN before it is read within this op, so
            // `pooled`'s alloc_uninit is safe (no zero-init needed): the router GEMV writes all
            // `rows*n_expert` logits; `moe_topk` writes all `n_slots = rows*n_used` ids/wts
            // (n_slots is EXACT — every top-k slot is a real assignment, no padding/unrouted rows
            // like the batched path's `npad`); the id-GEMVs write every `n_slots` row of gate/up,
            // act, and y; and `dst` (a separate scratch tensor, not one of these) is explicitly
            // `rec.zero`'d before the accumulate. The previous shape alloc'd 7 FRESH zero-filled
            // buffers per MoE layer per execute — `Backend::alloc`'s calloc contract fills each
            // device-local buffer through a one-shot submit + queue_wait_idle (~27us each), and at
            // qwen3moe's 48 MoE layers that was ~340 fence-waited submits of pure host stall
            // (decode never sees this — record-once replay allocs the pool once).
            // `INFR_NO_MOE_SM_POOL=1` restores the per-layer zeroed allocs (A/B correctness oracle).
            let no_pool = be_.cfg().kernels.vulkan.no_moe_sm_pool;
            let n_slots = rows * n_used;
            let logits = sm_buf(pool, be_, no_pool, "moe_sm_logits", rows * n_expert)?;
            let ids = sm_buf(pool, be_, no_pool, "moe_sm_ids", n_slots)?;
            let wts = sm_buf(pool, be_, no_pool, "moe_sm_wts", n_slots)?;
            // Fused: one [n_slots, 2*nff] gate|up buffer (gate half first, up half second per row —
            // `Op::GatedActFused`'s convention); split: separate [n_slots, nff] gate/up buffers.
            let gubuf = if *fused_gate_up {
                Some(sm_buf(pool, be_, no_pool, "moe_sm_gu", n_slots * 2 * nff)?)
            } else {
                None
            };
            let gbuf = if *fused_gate_up {
                None
            } else {
                Some(sm_buf(pool, be_, no_pool, "moe_sm_g", n_slots * nff)?)
            };
            let ubuf = if *fused_gate_up {
                None
            } else {
                Some(sm_buf(pool, be_, no_pool, "moe_sm_u", n_slots * nff)?)
            };
            let abuf = sm_buf(pool, be_, no_pool, "moe_sm_a", n_slots * nff)?;
            let ybuf = sm_buf(pool, be_, no_pool, "moe_sm_y", n_slots * ne)?;
            // All `sm_buf` allocations are done — from here `pool` is only indexed immutably (via
            // `SmB::get`), so multiple pooled buffers can be resolved at once (the batched arm's
            // `pool[&k]` discipline).
            let xb = r(*x)?;
            // diffusion-gemma's router reads a DIFFERENTLY normalized/scaled row than the experts
            // (see the `Op::MoeFfn` doc); qwen3moe binds the same handle as `x`.
            let rxb = r(*router_x)?;

            // Router logits over all experts, all `rows` tokens in one dispatch.
            let rdt = graph.desc(*router).dtype;
            let rw = r(*router)?;
            rec.op_part(Part::Router);
            if native_dense_supported(rdt) {
                rec.linear_native(rdt, rw, 0, rxb, logits.get(pool), rows, ne, n_expert);
            } else if matches!(rdt, infr_core::DType::F32) {
                // qwen3moe ships the router (ffn_gate_inp) as F32 — the f16 GEMV would read its
                // bytes as f16 garbage and route to arbitrary experts.
                rec.linear_f32(rw, rxb, logits.get(pool), rows, ne, n_expert);
            } else {
                rec.linear(rw, rxb, logits.get(pool), rows, ne, n_expert);
            }
            rec.op_part(Part::ExpertsGateUp);
            // Top-`n_used` per token (gating-dependent weighting), weights pre-scaled by `scale`.
            rec.moe_topk(
                logits.get(pool),
                ids.get(pool),
                wts.get(pool),
                bias_buf,
                rows,
                n_expert,
                n_used,
                *scale,
                gating_u32,
                *norm_w,
                has_bias,
                *n_expert_groups,
                *n_expert_groups_used,
                hash_buf,
                hash,
            )?;
            // EP: rewrite the global top-k ids into this rank's local shard indices (out-of-band →
            // id 0, weight 0). The id-indexed GEMVs below then read the local bank; the weighted
            // `moe_accumulate` drops the zero-weight (out-of-band) slots. No-op off EP.
            if ep_band.is_some() {
                rec.moe_ep_band_remap(
                    ids.get(pool),
                    wts.get(pool),
                    n_slots,
                    ep_lo,
                    ep_lo + n_expert_local as u32,
                );
            }
            let n_act = n_slots * nff;
            if let Some(gubuf) = &gubuf {
                // Fused per-role expert GEMV: ONE dispatch over all rows' [ne, 2*nff] expert slices.
                rec.linear_native_id_multi(
                    gdt,
                    r(*gate_exps)?,
                    ids.get(pool),
                    n_used,
                    stride,
                    xb,
                    false,
                    gubuf.get(pool),
                    ne,
                    2 * nff,
                    rows,
                );
                // llama4 weight-before-FFN: scale the fused gate|up GEMV output by the per-slot
                // routing weight (`wts`, one weight per (token,slot) = one row of `gubuf`) BEFORE
                // the activation — see `moe_weight_scale`'s doc. `moe_accumulate` below is told
                // `prescaled` so it doesn't apply the weight a second time.
                if *weight_before {
                    rec.moe_weight_scale(gubuf.get(pool), wts.get(pool), n_slots, 2 * nff);
                }
                match act {
                    Activation::Silu => rec.silu_mul_fused(
                        gubuf.get(pool),
                        abuf.get(pool),
                        n_slots,
                        nff,
                        *swiglu_clamp,
                    ),
                    Activation::Gelu => rec.gelu_mul_fused(
                        gubuf.get(pool),
                        abuf.get(pool),
                        n_slots,
                        nff,
                        *swiglu_clamp,
                    ),
                    Activation::Sigmoid => {
                        return Err(be(
                            "vulkan adapter: fused_gate_up MoeFfn Sigmoid unsupported",
                        ))
                    }
                }
            } else {
                // Split per-role expert GEMVs: gate/up read the shared row; down reads each slot's act.
                let (gbuf, ubuf) = (gbuf.as_ref().unwrap(), ubuf.as_ref().unwrap());
                rec.linear_native_id_multi(
                    gdt,
                    r(*gate_exps)?,
                    ids.get(pool),
                    n_used,
                    stride,
                    xb,
                    false,
                    gbuf.get(pool),
                    ne,
                    nff,
                    rows,
                );
                rec.linear_native_id_multi(
                    udt,
                    r(*up_exps)?,
                    ids.get(pool),
                    n_used,
                    stride,
                    xb,
                    false,
                    ubuf.get(pool),
                    ne,
                    nff,
                    rows,
                );
                if *weight_before {
                    rec.moe_weight_scale(gbuf.get(pool), wts.get(pool), n_slots, nff);
                    rec.moe_weight_scale(ubuf.get(pool), wts.get(pool), n_slots, nff);
                }
                match act {
                    Activation::Silu => rec.silu_mul(
                        gbuf.get(pool),
                        ubuf.get(pool),
                        abuf.get(pool),
                        n_act,
                        *swiglu_clamp,
                    ),
                    Activation::Sigmoid => rec.mul_sigmoid(
                        gbuf.get(pool),
                        ubuf.get(pool),
                        abuf.get(pool),
                        n_act,
                        0,
                        0,
                        0,
                    ),
                    Activation::Gelu => rec.gelu_mul_off(
                        gbuf.get(pool),
                        ubuf.get(pool),
                        0,
                        0,
                        nff,
                        0,
                        nff,
                        0,
                        abuf.get(pool),
                        n_act,
                    ),
                }
            }
            rec.op_part(Part::ExpertsDown);
            rec.linear_native_id_multi(
                ddt,
                r(*down_exps)?,
                ids.get(pool),
                n_used,
                down_stride,
                abuf.get(pool),
                true,
                ybuf.get(pool),
                nff,
                ne,
                rows,
            );
            // `Op::MoeFfn` dst is the pure FFN output (residual Add is a separate op), but
            // moe_accumulate(_scaled) ADDs — zero dst first.
            let dstb = r(*dst)?;
            rec.zero(dstb, rows * ne);
            match down_scale {
                Some(ds) => rec.moe_accumulate_scaled(
                    ybuf.get(pool),
                    wts.get(pool),
                    ids.get(pool),
                    r(*ds)?,
                    dstb,
                    ne,
                    n_used,
                    rows,
                ),
                None => rec.moe_accumulate(
                    ybuf.get(pool),
                    wts.get(pool),
                    dstb,
                    ne,
                    n_used,
                    rows,
                    *weight_before,
                ),
            }
            // Under the `no_pool` escape these are owned per-layer boxes — drain them into
            // `transient` so the recording outlives them; pooled buffers are no-ops here (owned by
            // `pool`, itself drained into `transient` at the end of the op loop).
            for b in [logits, ids, wts, abuf, ybuf] {
                b.into_transient(transient);
            }
            for b in [gubuf, gbuf, ubuf].into_iter().flatten() {
                b.into_transient(transient);
            }
        }
        Op::Mla {
            q,
            k_cache,
            wk_b,
            wv_b,
            dst,
            rows,
            kv_len,
            n_head,
            q_head_dim,
            kv_lora_rank,
            qk_nope_dim,
            qk_rope_dim,
            v_head_dim,
            scale,
            mask,
            pos,
            theta,
            freq_factors,
            key_bias,
        } => {
            if let Some(b) = key_bias {
                infr_core::graph::check_score_bias(graph, *b, *rows, *kv_len, "Op::Mla key_bias")
                    .map_err(be)?;
            }
            // `mla.comp` holds the absorbed query and the V accumulator in FIXED-size shared
            // arrays, so an over-wide latent would write past them (shared memory is not bounds
            // checked — the symptom is corrupted neighbours or a lost device, not a fault). The
            // kernel cannot refuse the work; this is the last place that can, and it still has the
            // dims to name.
            if *kv_lora_rank + *qk_rope_dim > MLA_MAX_KEY_LEN
                || *kv_lora_rank > MLA_MAX_KV_LORA_RANK
            {
                return Err(be(format!(
                    "vulkan Op::Mla: dims exceed mla.comp's fixed shared arrays — kv_lora_rank \
                     {kv_lora_rank} + qk_rope_dim {qk_rope_dim} = key_len {} (max \
                     {MLA_MAX_KEY_LEN}), kv_lora_rank max {MLA_MAX_KV_LORA_RANK}",
                    *kv_lora_rank + *qk_rope_dim
                )));
            }
            // `mla.comp` reads the latent cache as packed f16 pairs.
            let kdt = graph.desc(*k_cache).dtype;
            if kdt != infr_core::DType::F16 {
                return Err(be(format!(
                    "vulkan Op::Mla: the latent cache must be F16 (mla.comp reads packed f16 \
                     pairs), got {kdt:?}"
                )));
            }
            let key_len = (*kv_lora_rank + *qk_rope_dim) as usize;
            let cap = graph.desc(*k_cache).numel();
            let cache_cap_rows = (cap / key_len.max(1)) as u32;
            // `canvas_lo` rides its own push-constant field rather than sharing `window`: the
            // shader's causal arm reads `window` too (a causal mask with a window narrows `lo`),
            // so one repurposed slot could not carry both meanings.
            let (mask_type, window, canvas_lo) = match mask {
                AttnMask::Causal => (0u32, 0u32, 0u32),
                AttnMask::SlidingWindow(w) => (1u32, *w as u32, 0u32),
                AttnMask::Canvas { lo } => (2u32, 0u32, *lo as u32),
            };
            let ff = freq_factors.map(r).transpose()?;
            let kbias = key_bias.map(r).transpose()?;
            let rf = be_.rope_freq_table(*theta, *qk_rope_dim as usize)?;
            rec.mla(
                r(*q)?,
                r(*k_cache)?,
                r(*wk_b)?,
                r(*wv_b)?,
                r(*dst)?,
                *rows,
                *kv_len,
                *n_head,
                *q_head_dim,
                *kv_lora_rank,
                *qk_nope_dim,
                *qk_rope_dim,
                *v_head_dim,
                *scale,
                *pos,
                mask_type,
                window,
                *theta,
                &*rf,
                cache_cap_rows,
                canvas_lo,
                ff,
                kbias,
            );
        }
        Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst,
            rows,
            kv_len,
            n_head,
            head_dim,
            top_k,
            scale,
            pos,
            block_ratio,
        } => {
            if *block_ratio == 0 {
                return Err(be(
                    "vulkan Op::LightningIndexer: block_ratio 0 — a key covers at least one position",
                ));
            }
            // Every output slot must name a key that exists. llama.cpp clamps at graph-build time
            // (`n_top_k = min(indexer_score->ne[0], n_indexer_top_k)`); the kernel cannot refuse
            // the work, so refuse it here with the dims to name rather than emit a duplicated or
            // sentinel index.
            if *kv_len == 0 || *top_k == 0 {
                return Err(be(format!(
                    "vulkan Op::LightningIndexer: kv_len {kv_len} / top_k {top_k} — an indexer \
                     over no keys selects nothing; the caller skips it (and its TopkMask)"
                )));
            }
            if top_k > kv_len {
                return Err(be(format!(
                    "vulkan Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
                     are not that many keys to name"
                )));
            }
            // The shader reads the indexer cache as u32-packed f16 PAIRS, so a row must not start
            // mid-word.
            if !head_dim.is_multiple_of(2) {
                return Err(be(format!(
                    "vulkan Op::LightningIndexer: head_dim {head_dim} is odd — the f16 cache is \
                     read as u32-packed pairs, which needs an even row width"
                )));
            }
            // Key `j` is row `j` — no ring fold (see `Op::LightningIndexer`'s doc: causal masking
            // makes position 0 eligible for every query, so a wrapped cache has already lost a key
            // this op must score). Refuse one rather than read a row that holds another position.
            let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
            if cap_rows < *kv_len {
                return Err(be(format!(
                    "vulkan Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
                     is {kv_len} — a wrapped indexer cache has already lost keys this op must score"
                )));
            }
            // Score scratch, the `[n_kv, n_tokens]` tensor llama.cpp materializes too. Pooled: one
            // buffer per (rows, kv_len) shape shared by every indexer layer in the graph, since the
            // layers are serialized by dataflow. Fully written by phase 1 before phase 2 reads it.
            let sk = pooled(
                pool,
                be_,
                "lidx_scores",
                (*rows as usize) * (*kv_len as usize) * 4,
            )?;
            rec.lightning_indexer(
                r(*q)?,
                r(*k_cache)?,
                r(*weights)?,
                pool[&sk].as_ref(),
                r(*dst)?,
                *rows,
                *kv_len,
                *n_head,
                *head_dim,
                *top_k,
                *scale,
                *pos,
                *block_ratio,
            );
        }
        Op::TopkMask {
            idx,
            dst,
            rows,
            kv_len,
            top_k,
        } => {
            // Every index the scatter writes must land inside the row. The kernel cannot refuse
            // the dispatch and an out-of-range write into an SSBO is undefined, so refuse here —
            // this is the same bound `Op::LightningIndexer` enforces on its own output.
            if *kv_len == 0 || *top_k == 0 {
                return Err(be(format!(
                    "vulkan Op::TopkMask: kv_len {kv_len} / top_k {top_k} — a mask over no keys \
                     selects nothing; the caller skips it"
                )));
            }
            if top_k > kv_len {
                return Err(be(format!(
                    "vulkan Op::TopkMask: top_k {top_k} exceeds kv_len {kv_len} — the indices \
                     cannot all name keys inside the mask row"
                )));
            }
            rec.topk_mask(r(*idx)?, r(*dst)?, *rows, *kv_len, *top_k);
        }
        Op::HyperConnectMix {
            mixes,
            scale,
            base,
            pre,
            gates,
            rows,
            hc,
            eps,
            n_iter,
        } => {
            hyper_check_hc(*hc, "vulkan Op::HyperConnectMix")?;
            if *n_iter < 1 {
                return Err(be(format!(
                    "vulkan Op::HyperConnectMix: n_iter {n_iter} — Sinkhorn runs at least one \
                     normalisation over src"
                )));
            }
            let g = match gates {
                Some(infr_core::graph::HyperGates { post, comb }) => Some((r(*post)?, r(*comb)?)),
                None => None,
            };
            rec.hyper_mix(
                r(*mixes)?,
                r(*scale)?,
                r(*base)?,
                r(*pre)?,
                g,
                *rows,
                *hc,
                *eps,
                *n_iter,
            );
        }
        Op::HyperConnectPre {
            x,
            weights,
            dst,
            rows,
            hc,
            n_embd,
        } => {
            hyper_check_hc(*hc, "vulkan Op::HyperConnectPre")?;
            rec.hyper_pre(r(*x)?, r(*weights)?, r(*dst)?, *rows, *hc, *n_embd);
        }
        Op::HyperConnectPost {
            x,
            residual,
            post,
            comb,
            dst,
            rows,
            hc,
            n_embd,
        } => {
            hyper_check_hc(*hc, "vulkan Op::HyperConnectPost")?;
            rec.hyper_post(
                r(*x)?,
                r(*residual)?,
                r(*post)?,
                r(*comb)?,
                r(*dst)?,
                *rows,
                *hc,
                *n_embd,
            );
        }
        Op::CompressPool {
            values,
            scores,
            dst,
            blocks,
            window,
            n_embd,
        } => {
            if *window < 1 || *n_embd < 1 {
                return Err(be(format!(
                    "vulkan Op::CompressPool: window {window} / n_embd {n_embd} — a block pools \
                     at least one row of at least one channel"
                )));
            }
            rec.compress_pool(
                r(*values)?,
                r(*scores)?,
                r(*dst)?,
                *blocks,
                *window,
                *n_embd,
            );
        }
        Op::GatherRows {
            src,
            idx,
            dst,
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            fill,
        } => {
            let n_src = infr_core::graph::check_gather_rows(graph, op)
                .map_err(|e| be(format!("vulkan {e}")))?;
            // The shader's flat element index and the row bound are u32.
            if rows.checked_mul(*n).is_none() {
                return Err(be(format!(
                    "vulkan Op::GatherRows: {rows} rows of {n} overflow the kernel's u32 index"
                )));
            }
            rec.gather_rows(
                r(*src)?,
                r(*idx)?,
                r(*dst)?,
                *rows,
                *idx_off,
                *src_stride,
                *src_col,
                *n,
                *group,
                *dst_group_stride,
                *dst_row_off,
                u32::try_from(n_src).unwrap_or(u32::MAX),
                *fill,
            );
        }
    }
    Ok(())
}

/// Refuse a stream count wider than the fixed-size private array `hyper_mix.comp` holds a token's
/// mixing matrix in. The kernel cannot bounds-check itself — an out-of-range private-array write
/// is undefined — so the refusal has to happen here, before the dispatch.
fn hyper_check_hc(hc: u32, what: &str) -> Result<()> {
    let max = infr_core::graph::HYPER_CONNECT_MAX_MULT;
    if hc < 1 || hc > max {
        return Err(be(format!(
            "{what}: hc_mult {hc} outside the supported 1..={max} (every shipped DeepSeek V4 \
             config uses 4; hyper_mix.comp holds a token's whole hc*hc matrix in a private array \
             of HC_MAX*HC_MAX floats)"
        )));
    }
    Ok(())
}

/// Does `execute` replay `plan`, rather than record it statically each call? The plan's own
/// eligibility, unless a pager forces the static path (see [`execute`]): a paged MoE model always,
/// a dense streaming one whose cache cannot hold every block — and a promoted-bank recording is
/// replayed only while the alias map still admits the revision it was made at.
fn replays(be_: &VulkanBackend, plan: &VkDecodePlan) -> bool {
    if !plan.eligible || be_.moe_paged() {
        return false;
    }
    if !be_
        .dense_pager()
        .lock()
        .unwrap()
        .as_ref()
        .is_none_or(crate::pager::DensePagerSession::holds_every_block)
    {
        return false;
    }
    // A promoted bank (plan 14) moves one layer's weights to a buffer the tape's descriptors were
    // not recorded from, and the bound handles do not move, so `bindings_unchanged` cannot see it.
    // Aliases are versioned instead: a recording carries the revision it resolved them at, and an
    // install bumps the map's revision. Only the current revision replays — a tape from another
    // one baked a buffer an install has since replaced, so it can never be replayed. Drop it here
    // so the next execute records at the live revision instead of the plan being stuck on a stale
    // tape forever. With no recording yet, execute would record one now: replayable.
    let map = be_.weight_aliases();
    let mut recorded = plan.replay.lock().unwrap();
    if recorded
        .as_ref()
        .is_some_and(|replay| !map.admits(replay.aliases_rev))
    {
        *recorded = None;
    }
    true
}

/// `Backend::decode_replay_ready`: the decision [`execute`] will make for `plan`, read off the
/// compiled plan so the caller need not mirror it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn decode_replay_ready(be_: &VulkanBackend, plan: &dyn Plan) -> bool {
    plan.as_any()
        .downcast_ref::<VkDecodePlan>()
        .is_some_and(|plan| replays(be_, plan))
}

/// The error for a plan that will not be replayed but was built to be (`Graph::replay_only`). A
/// static walk decodes such a graph at its live position only where it lowers it in the replay's
/// mode ([`graph_decode_refusal`] is `None`); this backstop refuses the plan either way, and the
/// caller builds per-token graphs instead. `Ok` for every other graph.
fn refuse_replay_only(be_: &VulkanBackend, plan: &VkDecodePlan) -> Result<()> {
    if !plan.graph.replay_only {
        return Ok(());
    }
    // The terms of `replays`, in its order: the plan's own eligibility first, so a session that
    // could replay but holds an ineligible graph is told why the graph is ineligible.
    let why = if !plan.eligible {
        decode_refusal(be_, &plan.graph).map_or_else(
            || "the plan was compiled ineligible".to_string(),
            |why| why.to_string(),
        )
    } else if be_.moe_paged() {
        "the loaded model pages its MoE experts".to_string()
    } else {
        "the loaded model streams its dense layers through a cache that cannot hold every block"
            .to_string()
    };
    Err(be(format!(
        "vulkan adapter: refusing to run a graph built for record-once decode replay \
         (Graph::replay_only) on a backend that will not replay it ({why}); build per-token \
         graphs instead"
    )))
}

/// One forward of `plan`, recorded or replayed: [`execute_plan`], counted in the precision log
/// whichever it was, so the log numbers each forward of a graph as the runner ran it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn execute(be_: &VulkanBackend, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
    let plan = plan
        .as_any()
        .downcast_ref::<VkDecodePlan>()
        .ok_or_else(|| be("vulkan adapter: plan is not a VkDecodePlan"))?;
    be_.precision_log().begin_forward(&plan.graph);
    execute_plan(be_, plan, bindings)?;
    be_.precision_log().forwards_ran(1);
    Ok(())
}

fn execute_plan(be_: &VulkanBackend, plan: &VkDecodePlan, bindings: &Bindings) -> Result<()> {
    // Before any recording, and before a replay whose ladder decision may be stale, settle the
    // cache figure the grouped decode reads (plan 26's quiet point).
    settle_llc_for_decode(be_, &plan.graph);
    // A paged model forces the static per-execute path regardless of `plan.eligible`: paged
    // execution needs a host readback between a MoE layer's router/top-k and its expert GEMVs
    // (see `execute_static`'s paged branch), which the record-once replay tape — recorded ONCE
    // with no host round-trip built in — can't express. `Backend::moe_paged`'s doc has the full
    // rationale. `replays` is also what `decode_replay_ready` answers, so a caller that asked never
    // hands this a replay-only graph it will not replay; one that did not ask gets the error from
    // `refuse_replay_only` rather than a static run at the baked position.
    // Dense layer streaming forces the static path for a different reason than MoE (no readback
    // exists — layer order is deterministic): a cache that cannot hold every block re-stages
    // blocks into recycled slots every token, which a record-once tape with its slot addresses
    // frozen at record time cannot follow. A cache that holds every block never moves a block once
    // it is placed, so it replays (see `current_replay`).
    if !replays(be_, plan) {
        refuse_replay_only(be_, plan)?;
        return execute_static(be_, &plan.graph, bindings);
    }

    // Record-once replay: build the recording on the first execute (cache miss), then only refresh
    // `params` from `positions[0]` and resubmit. The runner reuses the SAME bound buffers across the
    // whole decode loop, so the recorded descriptor sets stay valid.
    //
    // A promoted paged expert bank (plan 14) is resolved through `weight_aliases`, and the
    // recording bakes the buffers it resolved. The read side is held across the recording AND the
    // replay submit: an install (which replaces, and drops, the buffers a tape baked) cannot land
    // in between, the same way `execute_static` holds it for a whole static forward.
    let alias_guard = be_.weight_aliases();
    let aliases = (!alias_guard.is_empty()).then_some(&*alias_guard);
    let mut guard = plan.replay.lock().unwrap();
    // `replays` took and released its own read lock, so an install may have landed since: a
    // recording from another revision is not replayed. Drop it and record again under this guard.
    if guard
        .as_ref()
        .is_some_and(|replay| !alias_guard.admits(replay.aliases_rev))
    {
        *guard = None;
    }
    // A rebound buffer makes the recording stale: rebuild it, exactly as a first execute would.
    if guard
        .as_ref()
        .is_some_and(|replay| !bindings_unchanged(replay, bindings))
    {
        *guard = None;
    }
    // A depth that has moved a layer into another ladder band invalidates the tape's group
    // decision: drop it here, and `current_replay` records it again at this position.
    let stale_gqa = match guard.as_ref() {
        Some(replay) if !replay.gqa.is_empty() => {
            let pos = read_pos0(
                be_,
                resolve(&replay.scratch, bindings, None, replay.positions)?,
            )?;
            !gqa_current(be_, replay, kv_len_at(pos))
        }
        _ => false,
    };
    if stale_gqa {
        *guard = None;
    }
    // Held until the replay below has completed (see `current_replay`).
    let _placements = current_replay(be_, &plan.graph, bindings, &mut guard, aliases)?;
    let replay = guard.as_ref().unwrap();
    if !replay.self_advancing {
        // Host fallback (INFR_NO_GPU_POS): pos from positions[0] (decode rows=1); kv_len = pos+1.
        let pos = read_pos0(
            be_,
            resolve(&replay.scratch, bindings, None, replay.positions)?,
        )?;
        let kv_len = pos + 1;
        let mut pbytes = [0u8; 8];
        pbytes[0..4].copy_from_slice(&pos.to_le_bytes());
        pbytes[4..8].copy_from_slice(&kv_len.to_le_bytes());
        be_.upload(replay.params.as_ref(), &pbytes)?;
    }
    replay.recorded.replay()?;
    infr_core::prof::note_untimed_replay(&be_.cfg().prof, 1);
    Ok(())
}

/// Chained decode (`Backend::execute_chain`): replay the record-once recording `n` times in ONE
/// submission — the sampled id flows device-side (the runner bound the sampler output and the
/// embed-gather ids input to one buffer), params self-advance, and the trailing `id_log` writes
/// each iteration's id into the ring. Returns the n ids read from the ring, or `None` when the
/// plan can't chain (ineligible graph, host-pos fallback, no device sampler, or n out of the
/// ring's range) — the caller falls back to per-token `execute`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn execute_chain(
    be_: &VulkanBackend,
    plan: &dyn Plan,
    bindings: &Bindings,
    n: usize,
) -> Result<Option<Vec<u32>>> {
    let Some(plan) = plan.as_any().downcast_ref::<VkDecodePlan>() else {
        return Ok(None);
    };
    // A recording made here files under the chain's first forward; a declined chain counts none.
    be_.precision_log().begin_forward(&plan.graph);
    if !replays(be_, plan) {
        // Declining would hand the caller back to `execute`, which refuses the same plan; say why
        // here, where the caller asked for the replay.
        refuse_replay_only(be_, plan)?;
        return Ok(None);
    }
    settle_llc_for_decode(be_, &plan.graph);
    if n == 0 || n > 64 {
        return Ok(None);
    }
    // Held across the recording and the chain, as in `execute`: an alias install must not land
    // between a resolve and the submit that baked it (plan 14).
    let alias_guard = be_.weight_aliases();
    let aliases = (!alias_guard.is_empty()).then_some(&*alias_guard);
    let mut guard = plan.replay.lock().unwrap();
    // A recording from another alias revision baked a buffer an install replaced (plan 14, slice
    // D). Decline (no step runs) and drop it, so the caller's per-token `execute` records again
    // at the live revision.
    if guard
        .as_ref()
        .is_some_and(|replay| !alias_guard.admits(replay.aliases_rev))
    {
        *guard = None;
        return Ok(None);
    }
    // A rebound buffer makes the recording stale. Decline (no step runs) and drop it, so the
    // caller's per-token `execute` rebuilds it against the new bindings.
    if guard
        .as_ref()
        .is_some_and(|replay| !bindings_unchanged(replay, bindings))
    {
        *guard = None;
        return Ok(None);
    }
    // Another ladder band needs another tape. Decline the chain (nothing has run) and drop the
    // recording; the caller's per-token `execute` records it again at the new depth.
    let stale_gqa = match guard.as_ref() {
        Some(replay) if !replay.gqa.is_empty() => {
            let pos = read_pos0(
                be_,
                resolve(&replay.scratch, bindings, None, replay.positions)?,
            )?;
            !gqa_current(be_, replay, kv_len_at(pos))
        }
        _ => false,
    };
    if stale_gqa {
        *guard = None;
        return Ok(None);
    }
    // Held until the chain below has completed (see `current_replay`). A recording made here reads
    // its first position from the positions buffer, which the caller writes before every chain.
    let _placements = current_replay(be_, &plan.graph, bindings, &mut guard, aliases)?;
    let replay = guard.as_ref().unwrap();
    let (true, Some(ring)) = (replay.self_advancing, replay.ring.as_ref()) else {
        return Ok(None);
    };
    // A chain is ONE submit of `n` back-to-back decode steps, and the GPU hang watchdog is armed
    // per submit — so the chain length is bounded by the same measured budget as the forward-pass
    // splitter. DECLINE the chain (no step runs): returning None hands the caller back to its
    // per-token path for this position, and the caller's sampling stream advances only by the
    // steps a chain ran, so a seeded run's tokens do not move.
    //
    // Normally unreachable — the caller's own clamp already collapses the chain to 1 on any
    // splitting device — but the cap is re-tuned from measurement (`observe_forward`) and can flip
    // under a concurrent request between that clamp and this call.
    if n > replay.recorded.max_chain() {
        return Ok(None);
    }
    // The chunk decodes positions p0+1 ..= p0+n (params[0] = the last decoded position).
    let p0 = read_pos0(be_, replay.params.as_ref())?;
    replay.recorded.replay_n(n)?;
    be_.precision_log()
        .forwards_ran(u32::try_from(n).expect("a chain's length fits a u32"));
    infr_core::prof::note_untimed_replay(&be_.cfg().prof, n as u64);
    let mut rbytes = vec![0u8; 64 * 4];
    be_.download(ring.as_ref(), &mut rbytes)?;
    let ring_u32: &[u32] = bytemuck::cast_slice(&rbytes);
    let ids = (1..=n as u32)
        // `p0` can be the `-1i32 as u32` sentinel from `read_pos0` (no prior decode yet); the `&
        // 63` mask below is applied AFTER the add, so wrapping is the arithmetically correct sum
        // — only the non-wrapping `+` panics in debug on the sentinel.
        .map(|i| ring_u32[(p0.wrapping_add(i) & 63) as usize])
        .collect();
    Ok(Some(ids))
}

/// The slot addresses a decode recording reads its streamed weights at
/// ([`record_decode_replay`]'s `slots`), and the placement epoch they were taken at.
struct StreamedSlots {
    /// `DensePagerSession::placement_epoch` when the addresses were read.
    epoch: u64,
    /// `buffer_identity(weight)` → its slot's arena byte address, for every streamed Linear weight
    /// of the graph.
    addrs: HashMap<usize, u64>,
}

/// The dense session's lock, held by a replay from its epoch check until it has completed.
type PlacementGuard<'a> = std::sync::MutexGuard<'a, Option<crate::pager::DensePagerSession>>;

/// How many times [`current_replay`] re-reads the placements before it gives up: a stale or
/// missing recording takes a staging pass, a recording, and the check that accepts it.
const REPLAY_PREPARE_ATTEMPTS: usize = 4;

/// Leave in `guard` a recording of `graph` that is valid for the current weight placements, making
/// one if there is none, and return the dense session's lock for the caller to hold across the
/// replay's submit and wait (`None` when no weight streams, and nothing to hold).
///
/// A dense streaming session reaches here only while its cache holds every block ([`replays`]).
/// The recording bakes each streamed weight's slot address, which stays right only while no
/// placement changes, so it carries the session's placement epoch and is checked against it, under
/// the session's lock, before every submit: a moved epoch drops it and records again, as a rebound
/// buffer does. Holding that lock until the replay completes is what keeps any `stage` call, for
/// this sequence or another, from landing between the check and the replay (the ordering argument
/// is on `DensePagerSession::stage`). Holding every block, nothing is ever evicted, so the epoch
/// moves only when a block is first placed or a placement is taken back.
///
/// Before recording, every streamed weight of the graph that is not resident yet (a decode that
/// starts on an empty cache, with no prefill before it) is staged in a forward of its own
/// ([`stage_for_replay`]); the addresses are then read without touching the pager.
///
/// A replayed step calls no `stage`, so it moves no recency and counts no hit. Recency decides
/// nothing while every block has a slot (there is no victim to choose), and the counters say what
/// they cover (`DensePagerSession::print_stats_if_enabled`).
///
/// `aliases` is the resident replacement map the caller holds for the whole recording and replay
/// (plan 14, slice D): the recording resolves each promoted expert bank through it and carries its
/// revision, so a recording from another revision is refused by [`replays`] and dropped.
fn current_replay<'a>(
    be_: &'a VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
    guard: &mut Option<DecodeReplay>,
    aliases: Option<&crate::pager::WeightAliases>,
) -> Result<Option<PlacementGuard<'a>>> {
    if !be_.dense_paged() {
        if guard.is_none() {
            *guard = Some(record_decode_replay(be_, graph, bindings, None, aliases)?);
        }
        return Ok(None);
    }
    if be_.take_dense_epoch_move() {
        if let Some(sess) = be_.dense_pager().lock().unwrap().as_mut() {
            sess.force_epoch_move();
        }
    }
    for _ in 0..REPLAY_PREPARE_ATTEMPTS {
        let placements = be_.dense_pager().lock().unwrap();
        let sess = placements
            .as_ref()
            .ok_or_else(|| be("vulkan adapter: the dense streaming session went away"))?;
        let epoch = sess.placement_epoch();
        if guard.as_ref().is_some_and(|r| r.epoch == Some(epoch)) {
            return Ok(Some(placements));
        }
        let mut addrs = HashMap::new();
        let mut missing = Vec::new();
        for wid in streamed_linear_weights(sess, graph, bindings) {
            match sess.resident_addr(wid)? {
                Some(addr) => {
                    addrs.insert(wid, addr);
                }
                None => missing.push(wid),
            }
        }
        // Released before anything below takes it again: staging, and a recording's error path
        // (`forget_staged`).
        drop(placements);
        *guard = None;
        if missing.is_empty() {
            *guard = Some(record_decode_replay(
                be_,
                graph,
                bindings,
                Some(StreamedSlots { epoch, addrs }),
                aliases,
            )?);
        } else {
            stage_for_replay(be_, &missing)?;
        }
    }
    Err(be(format!(
        "vulkan adapter: the streamed weight placements kept changing over \
         {REPLAY_PREPARE_ATTEMPTS} attempts to record the decode replay"
    )))
}

/// Every streamed Linear weight `graph` reads, by `buffer_identity`, each once, in graph order.
fn streamed_linear_weights(
    sess: &crate::pager::DensePagerSession,
    graph: &Graph,
    bindings: &Bindings,
) -> Vec<usize> {
    let mut seen = std::collections::HashSet::new();
    graph
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Linear { weight, .. } => bindings.get(*weight),
            _ => None,
        })
        .map(crate::pager::buffer_identity)
        .filter(|&wid| sess.is_streamed(wid) && seen.insert(wid))
        .collect()
}

/// Stage the blocks of `wids` (streamed weights that are not resident) in a forward of their own,
/// before a decode recording reads them ([`current_replay`]). The copies go through
/// `DensePagerSession::stage` like a static forward's, with its barriers around each, and the
/// forward ends with a blocking submit, so they have run before the recording is replayed.
fn stage_for_replay(be_: &VulkanBackend, wids: &[usize]) -> Result<()> {
    let mut rec = Some(be_.recorder()?);
    let mut ps = PagedStream::default();
    for &wid in wids {
        if let Err(e) = stage_dense_linear(be_, &mut rec, &mut ps, wid) {
            return Err(abort_segment(be_, rec.take(), e));
        }
    }
    submit_wait(
        be_,
        rec.take().expect("segment always Some between stagings"),
    )?;
    ps.drain()
}

/// Take the Linear+Add fusion back from every pair whose Linear weight `streamed` names (by
/// `buffer_identity`): the fused kernels bake a zero weight offset, so the pair runs as the
/// streamed Linear plus the standalone Add (the same arithmetic: the fused kernel only moves the
/// same add in-kernel). The static path and the decode recording both apply it.
fn unfuse_streamed_adds(
    plan: &mut infr_core::fusion::FusionPlan,
    graph: &Graph,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
    streamed: impl Fn(usize) -> bool,
) -> Result<()> {
    let mut unfuse: Vec<usize> = Vec::new();
    for &idx in plan.linear_add.keys() {
        if let Op::Linear { weight, .. } = &graph.ops[idx] {
            // No aliases: only a dense block streams, and an alias replaces a MoE expert bank.
            let w = resolve(scratch, bindings, None, *weight)?;
            if streamed(crate::pager::buffer_identity(w)) {
                unfuse.push(idx);
            }
        }
    }
    for idx in unfuse {
        plan.linear_add.remove(&idx);
        plan.skip.remove(&(idx + 1));
    }
    Ok(())
}

/// Build the record-once decode replay: persistent scratch + params SSBO, one recording via the
/// `_dyn` (params-driven) kernels for the pos-dependent ops. Only called for a [`decode_eligible`]
/// graph.
///
/// `aliases` is the resident replacement map for promoted paged expert banks (plan 14, slice D).
/// The recording bakes the buffers it resolves, so it takes the map — and stamps its
/// [`WeightAliases::revision`] into the recording — under the caller's read lock; a later install
/// moves the revision and [`replays`] refuses the tape. `None` when no alias exists, which is every
/// run that never promotes a layer.
///
/// The returned recording is replayed (not submitted here) — the caller updates `params` and
/// calls `replay()`.
///
/// `slots` is `Some` exactly when the model streams dense weights: every streamed Linear weight the
/// graph reads, at the slot address it is resident at (see [`current_replay`]). The Linear reads
/// the arena there, as `execute_static` does after staging, and no pager state changes. A streamed
/// weight missing from it is an error, never a read of the placeholder buffer.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn record_decode_replay(
    be_: &VulkanBackend,
    graph: &Graph,
    bindings: &Bindings,
    slots: Option<StreamedSlots>,
    aliases: Option<&crate::pager::WeightAliases>,
) -> Result<DecodeReplay> {
    let scratch = alloc_scratch(be_, graph)?;
    // `[pos, kv_len]` — Staging (host-visible mapped) so per-token `upload` is a plain memcpy.
    let params = be_.alloc(8, BufferUsage::Staging)?;
    let positions = graph
        .ops
        .iter()
        .find_map(|op| match op {
            Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
            _ => None,
        })
        .ok_or_else(|| be("vulkan adapter: eligible decode has no positions tensor"))?;
    // The depth the tape is recorded at: every layer's ladder step is chosen from it, and
    // `execute` records the tape again when the live count reaches another band.
    let record_kv_len = kv_len_at(read_pos0(
        be_,
        resolve(&scratch, bindings, aliases, positions)?,
    )?);
    let mut gqa: Vec<crate::gemm::DecodeGqa> = Vec::new();
    let epoch = slots.as_ref().map(|s| s.epoch);
    // Every streamed Linear weight the graph reads, taken under the session's lock once: the walk
    // below checks each Linear against it without locking again.
    let streamed: std::collections::HashSet<usize> = match &slots {
        Some(_) => be_
            .dense_pager()
            .lock()
            .unwrap()
            .as_ref()
            .map(|sess| streamed_linear_weights(sess, graph, bindings))
            .unwrap_or_default()
            .into_iter()
            .collect(),
        None => std::collections::HashSet::new(),
    };
    let mut plan = infr_core::fusion::plan_fusions(graph, &fusion_cfg(be_));
    unfuse_streamed_adds(&mut plan, graph, &scratch, bindings, |wid| {
        streamed.contains(&wid)
    })?;
    let fused_kv_write = plan.kv_write;
    let fused_add = plan.linear_add;
    let mut skip_op = plan.skip;
    // A streamed Linear's slot address; `None` for every other op.
    let streamed_addr = |op: &Op| -> Result<Option<u64>> {
        let (Some(slots), Op::Linear { weight, .. }) = (&slots, op) else {
            return Ok(None);
        };
        let wid = crate::pager::buffer_identity(resolve(&scratch, bindings, aliases, *weight)?);
        match slots.addrs.get(&wid) {
            Some(&addr) => Ok(Some(addr)),
            None if streamed.contains(&wid) => Err(be(
                "vulkan adapter: a decode recording reached a streamed weight that was not \
                 resident when its slot addresses were taken",
            )),
            None => Ok(None),
        }
    };

    let mut transient: Vec<Box<dyn Buffer>> = Vec::new();
    let mut dyn_args: Vec<DynAttnCtx> = Vec::new();
    let mut pool: ScratchPool = HashMap::new();
    // Watchdog splitter (mirrors `execute_static`): the GPU hang watchdog is armed per SUBMIT, so
    // recording the whole decode into ONE command buffer makes it one indivisible watchdog job —
    // fine on a discrete GPU (tens of ms) and fatal on a slow integrated one, where a big-model
    // decode step in a single submit exceeds the ~2 s TDR budget and hard-lasts the device. `cap`
    // (0 = unlimited, the discrete default) bounds the dispatches per segment; each segment becomes
    // a SEPARATE submit at replay (`RecordedCmd::replay`) so the watchdog sees several short jobs
    // instead of one long one. This preserves the `_dyn`/params/ring decode semantics exactly — the
    // identical dispatch stream is just distributed across command buffers, with a seeded global
    // barrier at each continuation segment's head carrying the cross-segment ordering.
    let cap = be_.decode_submit_cap();
    let mut segments: Vec<crate::recorder::RecordedSegment> = Vec::new();
    let mut rec = be_.recorder_persistent()?;
    // Device-side position stream: seed params to [pos0-1, pos0] and record a one-thread
    // increment FIRST — every replay self-advances and the host never writes pos/params again
    // (no dyn kernel reads the `positions` buffer; they all read params). INFR_NO_GPU_POS=1
    // keeps the per-replay host read_pos0 + params upload instead (A/B).
    let self_advancing = be_.cfg().kernels.vulkan.gpu_pos;
    // `Recorder` has no `Drop`, and a closed segment is only freed once it is inside a
    // `RecordedCmd`, so every error from here on must tear both down (see `abort_segment`) rather
    // than leak a command buffer and its descriptor pools. Hence one fallible block.
    let recorded_ops = (|| -> Result<Option<Box<dyn Buffer>>> {
        if self_advancing {
            let pos0 = read_pos0(be_, resolve(&scratch, bindings, aliases, positions)?)?;
            let mut pbytes = [0u8; 8];
            pbytes[0..4].copy_from_slice(&pos0.wrapping_sub(1).to_le_bytes());
            pbytes[4..8].copy_from_slice(&pos0.to_le_bytes());
            be_.upload(params.as_ref(), &pbytes)?;
            // Cross-iteration fence for the chained decode (replay_n submits this recording n times
            // back-to-back): orders iteration i's tail writes (sampled id, id_log) before iteration
            // i+1's head reads (params_advance, EmbedGather). One extra barrier per token — noise.
            rec.global_barrier();
            rec.params_advance(params.as_ref());
        }
        let mode = RopeMode::Dynamic(params.as_ref());
        let mut mmv_memo: Option<(TensorId, usize, usize, &'static str)> = None;
        for (op_idx, op) in graph.ops.iter().enumerate() {
            if skip_op.contains(&op_idx) {
                continue;
            }
            precision_begin(be_, graph, op_idx, op, &fused_kv_write);
            // Split BETWEEN ops, never inside one (a single op can lower to several dispatches sharing
            // transient scratch whose ordering is per-recorder): once the current segment reaches the
            // cap, close it and open a fresh persistent recorder. Its leading `seed_barrier` seeds the
            // cross-segment RAW/WAR ordering that per-recorder hazard tracking (which starts empty)
            // can't otherwise see — every layer reads the residual stream a prior segment wrote. cap ==
            // 0 (discrete) never trips this — ONE segment, byte-identical to the record-once fast path.
            if cap > 0 && rec.dispatches() >= cap {
                let fresh = be_.recorder_persistent()?;
                fresh.seed_barrier();
                let old = std::mem::replace(&mut rec, fresh);
                gqa.extend(old.take_gqa_decisions());
                segments.push(old.end_segment().map_err(|e| be(e.to_string()))?);
            }
            let wsub = streamed_addr(op)?;
            // A promoted paged expert bank (plan 14, slice D) resolves through `aliases` here
            // exactly as the static arm does, so a recording made after the pager retires reads
            // the resident bank rather than the small placeholder.
            if lower_e2b_gate(
                graph,
                op_idx,
                op,
                &rec,
                &scratch,
                bindings,
                wsub.is_some(),
                aliases,
            )? {
                skip_op.insert(op_idx + 1);
                continue;
            }
            lower_op(
                be_,
                graph,
                op_idx,
                op,
                &rec,
                &scratch,
                bindings,
                &fused_kv_write,
                &fused_add,
                &mode,
                record_kv_len,
                &mut transient,
                &mut dyn_args,
                &mut pool,
                &mut mmv_memo,
                wsub,
                aliases,
            )?;
        }
        be_.precision_end();
        for c in dyn_args.drain(..) {
            transient.extend([c.args, c.pm, c.pl, c.pacc]);
        }
        transient.extend(pool.into_values());
        // Chained decode: when the graph ends in a device-side sampler (Argmax/Sample), log each
        // iteration's id into a host-visible ring so `execute_chain` reads the whole chunk in one go.
        Ok(if self_advancing {
            graph
                .ops
                .iter()
                .find_map(|op| match op {
                    Op::Argmax { dst, .. } | Op::Sample { dst, .. } => Some(*dst),
                    _ => None,
                })
                .map(|dst| -> Result<Box<dyn Buffer>> {
                    let rb = be_.alloc(64 * 4, BufferUsage::Readback)?;
                    rec.id_log(
                        params.as_ref(),
                        resolve(&scratch, bindings, aliases, dst)?,
                        rb.as_ref(),
                    );
                    Ok(rb)
                })
                .transpose()?
        } else {
            None
        })
    })();
    let ring = match recorded_ops {
        Ok(ring) => ring,
        Err(e) => {
            drop(crate::recorder::RecordedCmd::from_segments(be_, segments));
            return Err(abort_segment(be_, Some(rec), e));
        }
    };
    // Close the final segment (holds the trailing `id_log`) and assemble the recording. A discrete
    // GPU (cap == 0) never split, so `segments` is exactly this one — a single-segment `RecordedCmd`
    // that replays in one submit, unchanged.
    gqa.extend(rec.take_gqa_decisions());
    match rec.end_segment() {
        Ok(seg) => segments.push(seg),
        Err(e) => {
            drop(crate::recorder::RecordedCmd::from_segments(be_, segments));
            return Err(be(e.to_string()));
        }
    }
    let recorded = crate::recorder::RecordedCmd::from_segments(be_, segments);
    let bound = recorded_bindings(&scratch, bindings);
    // The alias revision this tape resolved its expert banks at (0 when none exist): `replays`
    // refuses it once an install moves the map past it.
    let aliases_rev = aliases.map_or(0, crate::pager::WeightAliases::revision);
    be_.shared
        .decode_recordings
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    Ok(DecodeReplay {
        bound,
        scratch,
        params,
        self_advancing,
        ring,
        positions,
        recorded,
        epoch,
        aliases_rev,
        gqa,
        _transient: transient,
    })
}

/// Tear down the segment being recorded when an op fails to lower, and return the error to
/// propagate.
///
/// `Recorder` has no `Drop` (see `Recorder::free_transient`), so a bare `return Err(..)` out of the
/// op loop leaves that segment's descriptor pools alive and `vkDestroyDevice` reports them —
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
    if let Some(s) = be_.moe_pager().lock().unwrap().as_mut() {
        s.forget_unsubmitted(serial);
    }
    if let Some(s) = be_.dense_pager().lock().unwrap().as_mut() {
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

/// The decode replay's one fusion beyond `plan_fusions`: an f32 `Op::Linear` of at most four rows
/// whose output the next op gates (`Op::GatedAct`, Gelu, strided up: E2B's per-layer inp_gate
/// projection) records as one `e2b_gate` dispatch. Returns whether it fused, in which case the
/// caller skips that next op. The replay recording and [`execute_static`]'s replay-mode walk both
/// call it, so a decode lowers this pair alike whichever of them runs it. `e2b_gate` binds a
/// resident weight, so a `streamed` one keeps the plain Linear.
#[allow(clippy::too_many_arguments)]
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

/// In-flight segments allowed at once. Each one pins a command buffer plus its descriptor
/// pools until the GPU is done reading them, and the devices that split are exactly the
/// memory-tight ones — letting every segment of a forward pile up (6+ on a Qwen3-8B prefill
/// chunk) is what made RADV report `Not enough memory for command submission` on the 2-CU
/// iGPU under the validation layer. Two keeps the pipeline full — the CPU records segment
/// N+1 while the GPU chews N — at a bounded, constant cost. Shared with [`crate::bench`].
pub(crate) const MAX_INFLIGHT: usize = 2;

/// Per-execute static recording: allocate `Internal` scratch fresh, record every op via `lower_op`,
/// submit + wait. Used for prefill batches, every decode the replay cannot serve, and a decode it
/// could serve but is kept off (the `no_replay` knob, a paged MoE model). The first two lower in
/// Static mode (pos as a push constant read from `positions[0]`); the last in the replay's own
/// Dynamic mode, its `params` written from that position.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn execute_static(be_: &VulkanBackend, graph: &Graph, bindings: &Bindings) -> Result<()> {
    be_.note_static_execute();
    let scratch = alloc_scratch(be_, graph)?;

    // Resident replacements for promoted paged expert banks (plan 14). The read lock is taken for
    // this whole forward, which is what keeps a promotion from landing between this snapshot and
    // the paged-or-resident decision below; with no aliases — every run that never promotes — the
    // map is empty, `None` goes down, and each resolved tensor costs one branch and nothing else.
    let aliases = be_.weight_aliases();
    let aliases = if aliases.is_empty() {
        None
    } else {
        Some(&*aliases)
    };

    // RoPE position: the static `qk_norm_rope`/`rope` kernels take a scalar `rope_pos`, but the IR
    // carries a `positions` i32 tensor. Read `positions[0]` (decode rows=1, or the start of a
    // consecutive-prefill run) up front — `read_pos0` reads host-visible (mapped) positions
    // directly (the seam always binds Staging there) and only falls back to the syncing
    // `download` (a one-shot submit + wait) for a device-local buffer.
    let mut rope_pos: HashMap<u32, usize> = HashMap::new();
    for op in &graph.ops {
        let pid = match op {
            Op::Rope { positions, .. } | Op::QkNormRope { positions, .. } => Some(*positions),
            _ => None,
        };
        if let Some(pid) = pid {
            if let std::collections::hash_map::Entry::Vacant(e) = rope_pos.entry(pid.0) {
                e.insert(read_pos0(be_, resolve(&scratch, bindings, None, pid)?)? as usize);
            }
        }
    }

    let mut plan = infr_core::fusion::plan_fusions(graph, &fusion_cfg(be_));
    // Dense layer streaming: no streamed Linear keeps its residual Add fused.
    if let Some(sess) = be_.dense_pager().lock().unwrap().as_ref() {
        unfuse_streamed_adds(&mut plan, graph, &scratch, bindings, |wid| {
            sess.is_streamed(wid)
        })?;
    }
    let fused_kv_write = plan.kv_write;
    let fused_add = plan.linear_add;
    let skip_op = plan.skip;

    // Transient buffers allocated inside the op loop (GEMM/attention/MoE scratch) must outlive the
    // recorder — hold them here so they drop only after `rec.finish()` submits.
    let mut transient: Vec<Box<dyn Buffer>> = Vec::new();

    // `rec` is an `Option` (not a plain binding) because a PAGED `MoeFfn` op may hand the ambient
    // segment off mid-graph: `execute_paged_moe` records the whole MoE op INLINE into it on the
    // no-readback paths, and only rotates (pipelined `finish_nowait`, ring-half backpressure) or
    // blocks (the small-m split's router readback) when residency actually demands it — see
    // `PagedStream`'s doc. Every non-paged graph (the overwhelming common case) never touches any
    // of this and records exactly like before — one recorder, one submit.
    let mut rec = Some(be_.recorder()?);
    // A decode the replay could serve, run here because the `no_replay` knob is set or a pager
    // forbids replay, takes the replay's own lowering, executed once with `params` set from the
    // host as the replay's host fallback sets them. The static `rope`/`store`/`attention` builds
    // are only reassociation-equivalent to the `_dyn` ones, so without this the decode's bits
    // would depend on which path ran it (a paged MoE model's on its VRAM headroom).
    let mut live_pos = None;
    let live_params = match graph_decode_refusal(graph) {
        None => {
            // The first positions tensor in graph order, as the replay takes it.
            let pos = graph
                .ops
                .iter()
                .find_map(|op| match op {
                    Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => {
                        rope_pos.get(&positions.0).copied()
                    }
                    _ => None,
                })
                .ok_or_else(|| be("vulkan adapter: a replayable decode has no positions tensor"))?
                as u32;
            live_pos = Some(pos);
            let params = be_.alloc(8, BufferUsage::Staging)?;
            let mut pbytes = [0u8; 8];
            pbytes[0..4].copy_from_slice(&pos.to_le_bytes());
            pbytes[4..8].copy_from_slice(&(pos + 1).to_le_bytes());
            be_.upload(params.as_ref(), &pbytes)?;
            Some(params)
        }
        Some(_) => None,
    };
    let live_kv_len = live_pos.map_or(0, kv_len_at);
    let mode = match &live_params {
        Some(params) => RopeMode::Dynamic(params.as_ref()),
        None => RopeMode::Static(&rope_pos),
    };
    let mut dyn_args: Vec<DynAttnCtx> = Vec::new();
    let mut pool: ScratchPool = HashMap::new();
    let mut mmv_memo: Option<(TensorId, usize, usize, &'static str)> = None;
    let mut pstream = PagedStream::default();

    // ── submit splitter ───────────────────────────────────────────────────────────────────────
    // The GPU hang watchdog is armed per SUBMIT, so recording the whole forward into ONE command
    // buffer makes the whole forward one indivisible watchdog job. That is fine on a discrete GPU
    // (tens of ms) and fatal on a slow integrated one, where a Qwen3-8B prefill chunk is ~2.05 s
    // of GPU against a device that kills a job at ~2.06 s. `cap` (0 = unlimited, the discrete
    // default) bounds the dispatches per command buffer; segments are submitted WITHOUT waiting
    // and run back-to-back on the queue, so the GPU sees the same uninterrupted stream of work —
    // only the watchdog's view changes, from one long job to several short ones.
    let single_token = graph
        .ops
        .iter()
        .all(|op| !matches!(op, Op::Linear { m, .. } if *m > 1));
    let cap = if single_token {
        be_.decode_submit_cap()
    } else {
        be_.submit_dispatch_cap()
    };
    // The splitter's second bound: the estimated GPU time recorded into the segment
    // (`crate::work`). Only multi-row GEMMs and GEMVs carry an estimate, so a single-token
    // forward never reaches it.
    let work_budget = be_.work_cut_budget_ns();
    // Paged forwards only: see `EarlySubmit`. It reuses the splitter's submit-and-continue
    // below, so its segments are pipelined, windowed and timed exactly like the watchdog's, and
    // `crate::segment_cut` checks the watchdog cap first, so it only ever adds cuts.
    let mut early = EarlySubmit::new(if be_.moe_paged() || be_.dense_paged() {
        be_.cfg().paging.early_submit
    } else {
        0
    });
    let clock = be_.forward_clock();
    let mut submitted_dispatches = 0usize;
    // Submitted-but-unwaited segments, oldest first. They hold command buffers/descriptor pools
    // the GPU is still reading, so they must outlive every buffer they reference — `transient`,
    // `pool` and the scratch arena all live to the end of this function, and the drain below
    // happens before any of them drop.
    let mut segments: std::collections::VecDeque<crate::recorder::PendingSegment> =
        std::collections::VecDeque::new();
    // Graph order with the fused-away indices elided — the shared walk definition
    // (`infr_core::exec::live_ops`). Only the WALK is shared: everything between ops below (the
    // submit splitter, the shutdown poll, the paged-MoE hand-off, the dense-streaming stage) is
    // device-specific and stays here, so this path keeps its own loop body rather than an
    // `OpDispatch`.
    //
    // The op `lower_e2b_gate` folded into the one before it, in a replay-mode walk: `live_ops`
    // borrows the skip set for the whole walk, so the fold is held here rather than added to it.
    let mut fused_away: Option<usize> = None;
    for (op_idx, op) in infr_core::exec::live_ops(&graph.ops, &skip_op) {
        if fused_away == Some(op_idx) {
            continue;
        }
        precision_begin(be_, graph, op_idx, op, &fused_kv_write);
        // ── shutdown (SIGINT/SIGTERM) ─────────────────────────────────────────────────────────
        // Polled HERE — at the op/submit boundary INSIDE the forward — and not merely between
        // tokens, because on the devices that split (§ the splitter above) a single forward is
        // tens of seconds of GPU: a token-boundary-only check would make Ctrl-C during an iGPU
        // prefill sit for a whole forward before it took effect, which is exactly the window in
        // which a impatient second signal (or a `timeout` SIGKILL) kills the process mid-submit
        // and wedges the device. Stopping at an op boundary bounds the wait by ONE segment.
        //
        // A submitted command buffer CANNOT be cancelled, so this is a "stop recording", never a
        // "stop waiting". Two halves:
        //   * the segment being RECORDED right now is not submitted at all — `discard` frees it
        //     (its dispatches are waste: this forward is being abandoned, and handing the driver
        //     more work is the last thing we want while trying to stop);
        //   * everything ALREADY submitted is drained to its fence, exactly as the success path
        //     does. That is the irreducible part of the wait, and it is why the in-flight window
        //     (`MAX_INFLIGHT`) is the real latency bound.
        if shutdown_requested() {
            let partial = rec.take().expect("segment always Some between ops");
            discard_segment(be_, partial).map_err(|e| be(e.to_string()))?;
            for seg in segments {
                seg.wait()?;
            }
            pstream.drain()?;
            // `transient`, `pool`, `dyn_args` and the scratch arena drop AFTER these waits (they
            // are locals of this fn), so nothing the GPU was reading is freed under it.
            return Err(Error::Aborted);
        }
        // Split BETWEEN ops, never inside one: a single op can lower to several dispatches that
        // share transient scratch, and the hazard tracking that orders them is per-recorder.
        // Crossing the cap, or the paged early-submit cadence, therefore closes the segment at the
        // next op boundary.
        let cut = rec.as_ref().and_then(|r| {
            crate::segment_cut(
                r.dispatches(),
                cap,
                r.work_ns(),
                work_budget,
                early.threshold(r.serial()),
            )
        });
        if let Some(cut) = cut {
            be_.note_segment_cut(cut);
            let seg = submit_nowait(be_, rec.take().expect("segment always Some between ops"))?;
            submitted_dispatches += seg.dispatches();
            segments.push_back(seg);
            // Retire the oldest in-flight segment once the window is full. Queue execution is
            // FIFO, so by the time we are recording segment N+2 the GPU has almost always already
            // finished N — in steady state this fence is already signaled and the wait is free.
            while segments.len() > MAX_INFLIGHT {
                let old = segments.pop_front().expect("len > MAX_INFLIGHT >= 0");
                old.wait()?;
            }
            let fresh = be_.recorder()?;
            // Hazard tracking is per-recorder and starts empty, so cross-segment RAW/WAR ordering
            // (every layer reads the residual stream the previous segment wrote) is invisible to
            // it and MUST be seeded explicitly. `vkCmdPipelineBarrier`'s scope spans submission
            // order on the queue, so this one barrier orders the whole segment after everything
            // already submitted.
            fresh.seed_barrier();
            early.cut(fresh.serial());
            rec = Some(fresh);
        }
        // Every error exit below goes through `abort_segment`: the segment being recorded has no
        // `Drop`, so a bare `?` here would leak its descriptor pools.
        if live_params.is_some() {
            let streamed = match op {
                Op::Linear { weight, .. } => match resolve(&scratch, bindings, aliases, *weight) {
                    Ok(w) => {
                        let wid = crate::pager::buffer_identity(w);
                        be_.dense_pager()
                            .lock()
                            .unwrap()
                            .as_ref()
                            .is_some_and(|s| s.is_streamed(wid))
                    }
                    Err(e) => return Err(abort_segment(be_, rec.take(), e)),
                },
                _ => false,
            };
            let segment = rec.as_ref().expect("segment always Some between ops");
            match lower_e2b_gate(
                graph, op_idx, op, segment, &scratch, bindings, streamed, aliases,
            ) {
                Ok(true) => {
                    fused_away = Some(op_idx + 1);
                    continue;
                }
                Ok(false) => {}
                Err(e) => return Err(abort_segment(be_, rec.take(), e)),
            }
        }
        if let Op::MoeFfn { gate_exps, .. } = op {
            // Resolved WITHOUT the aliases: both checks below name the buffer the model BOUND
            // (the placeholder), which is what the pager registers and what the alias map is
            // keyed by. The resident arm resolves it again, through the aliases, when it lowers.
            let gbuf = match resolve(&scratch, bindings, None, *gate_exps) {
                Ok(b) => b,
                Err(e) => return Err(abort_segment(be_, rec.take(), e)),
            };
            let gate_id = crate::pager::buffer_identity(gbuf);
            // An alias is checked FIRST: a promoted layer's bytes are in the resident buffer, so
            // the paged arm must never run for it — even in the window between the alias going in
            // and the layer being unregistered (see `promote_moe_layer`).
            let aliased = aliases.is_some_and(|a| a.get(gate_id).is_some());
            let paged = !aliased
                && be_
                    .moe_pager()
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|s| s.is_paged(crate::pager::Role::Gate, gate_id));
            if paged {
                if let Err(e) = execute_paged_moe(
                    be_,
                    graph,
                    op,
                    &scratch,
                    bindings,
                    &mut pool,
                    &mut rec,
                    &mut pstream,
                ) {
                    return Err(abort_segment(be_, rec.take(), e));
                }
                continue;
            }
        }
        // Dense layer streaming: a `Op::Linear` whose weight buffer is a registered streamed
        // block stages its residency (recorded ring→arena copy, pipelined via the same
        // `PagedStream` rotation the MoE path uses — the CPU's memcpys for later layers overlap
        // the GPU's execution of already-submitted segments), then lowers through the ORDINARY
        // Linear arm with the pool arena + slot element base substituted for the placeholder
        // (see `lower_op`'s `wsub` param). No readbacks anywhere: layer order is deterministic,
        // so every miss is known the moment the op is reached.
        if be_.dense_paged() {
            if let Op::Linear { weight, .. } = op {
                let wid = match resolve(&scratch, bindings, aliases, *weight) {
                    Ok(w) => crate::pager::buffer_identity(w),
                    Err(e) => return Err(abort_segment(be_, rec.take(), e)),
                };
                let streamed = be_
                    .dense_pager()
                    .lock()
                    .unwrap()
                    .as_ref()
                    .is_some_and(|s| s.is_streamed(wid));
                if streamed {
                    let arena_addr = match stage_dense_linear(be_, &mut rec, &mut pstream, wid) {
                        Ok(a) => a,
                        Err(e) => return Err(abort_segment(be_, rec.take(), e)),
                    };
                    if let Err(e) = lower_op(
                        be_,
                        graph,
                        op_idx,
                        op,
                        rec.as_ref().expect("segment always Some between ops"),
                        &scratch,
                        bindings,
                        &fused_kv_write,
                        &fused_add,
                        &mode,
                        live_kv_len,
                        &mut transient,
                        &mut dyn_args,
                        &mut pool,
                        &mut mmv_memo,
                        Some(arena_addr),
                        aliases,
                    ) {
                        return Err(abort_segment(be_, rec.take(), e));
                    }
                    continue;
                }
            }
        }
        if let Err(e) = lower_op(
            be_,
            graph,
            op_idx,
            op,
            rec.as_ref().expect("segment always Some between ops"),
            &scratch,
            bindings,
            &fused_kv_write,
            &fused_add,
            &mode,
            live_kv_len,
            &mut transient,
            &mut dyn_args,
            &mut pool,
            &mut mmv_memo,
            None,
            aliases,
        ) {
            return Err(abort_segment(be_, rec.take(), e));
        }
    }
    be_.precision_end();
    for c in dyn_args.drain(..) {
        transient.extend([c.args, c.pm, c.pl, c.pacc]);
    }
    transient.extend(pool.into_values());
    let last = rec.take().expect("segment always Some at loop end");
    submitted_dispatches += last.total_dispatches();
    let last_serial = last.serial();
    submit_wait(be_, last)?;
    // The blocking finish above waited for the last segment's own fence; waiting each pipelined
    // segment's fence here completes the forward and releases their command buffers (every buffer
    // they referenced outlives this call: pooled scratch in `transient`, ring/tape/arenas on the session).
    for seg in segments {
        seg.wait()?;
    }
    pstream.drain()?;
    if be_.moe_paged() {
        // The session's lock is released at the end of this statement.
        let stopped = be_.moe_pager().lock().unwrap().as_mut().map(|sess| {
            // Every segment up to `last` has been waited above, so every recording has completed.
            sess.fills_copied(last_serial);
            sess.end_forward()
        });
        // Stopping the reader waits for its read in progress: outside the lock, so no other
        // forward waits too.
        drop(stopped);
    }
    // Feed this forward back into the splitter: `finish` waited the last segment and every segment
    // has been waited, so each one's GPU interval is in the clock's sum. See `ForwardClock` for
    // why that, and not this forward's wall time, is what the watchdog bound is judged by.
    clock.observe(be_, submitted_dispatches);
    Ok(())
}

/// The early-submit cadence of a PAGED forward (`paging.early_submit`): when to close the open
/// segment and submit it so the GPU starts on it while the host records the rest.
///
/// A paged forward is re-recorded every token, and as one command buffer the GPU idles until the
/// host has recorded all of it. Every cut costs a submit, a fence, a segment timestamp pair and a
/// full `seed_barrier`, and cutting at a fixed count lost to this cadence on the RX 7900 XTX
/// (`docs/plan/06-pager-eviction.md`, "A paged decode step, host and GPU"). So the threshold starts
/// at the configured count and doubles at every cut: the GPU starts after the first few
/// dispatches, and each segment runs long enough to hide the recording of the next.
///
/// The paging paths also replace the open recorder themselves, and the cadence starts over from
/// the configured count after either. A paged MoE layer that drains the queue for its router
/// readback (`sync_stream`) leaves the GPU idle, so starting over is what the cadence is for. A
/// staging-ring rotation (`rotate_stream`) submits without waiting and leaves the GPU busy, but
/// carrying the cadence on across one instead was measured slower on an evicting paged MoE decode
/// (same plan section), so it starts over there too. A forward therefore takes a logarithmic
/// number of early cuts between two such replacements, not in all.
struct EarlySubmit {
    /// The configured first threshold, `0` = off.
    first: usize,
    /// The open segment's threshold.
    next: usize,
    /// Serial of the recorder the last cut opened ([`Recorder::serial`]); any other open recorder
    /// was opened by the paging paths (`sync_stream`, `rotate_stream`).
    opened: Option<u64>,
}

impl EarlySubmit {
    fn new(first: usize) -> Self {
        Self {
            first,
            next: first,
            opened: None,
        }
    }

    /// The dispatch count at which the open recorder `serial` is cut (`0` = never).
    fn threshold(&mut self, serial: u64) -> usize {
        if self.opened != Some(serial) {
            self.next = self.first;
        }
        self.next
    }

    /// A segment was cut and `fresh_serial` opened in its place.
    fn cut(&mut self, fresh_serial: u64) {
        self.next = self.next.saturating_mul(2);
        self.opened = Some(fresh_serial);
    }
}

/// Get-or-alloc a pooled buffer with an explicit `usage` (unlike [`pooled`], which is always
/// `Activations`) — the paged MoE router-ids scratch needs `Staging` (host-visible, so the
/// small-m split path's readback is a plain mapped memcpy with no extra submit).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn pooled_usage(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    tag: &'static str,
    bytes: usize,
    usage: BufferUsage,
) -> Result<(&'static str, usize)> {
    let key = (tag, bytes.max(4));
    if let std::collections::hash_map::Entry::Vacant(e) = pool.entry(key) {
        e.insert(be_.alloc_uninit(key.1, usage)?);
    }
    Ok(key)
}

/// Host side of the paged-MoE execution stream, per `execute_static` call: the pipelined
/// in-flight segments plus the cursors into the session's upload ring and LUT tape (the buffers
/// live on `MoePagerSession`; every call ends fully drained, so cursors start at zero).
///
/// Ring rotation (`rotate_stream`): when the current ring half can't hold a miss, the ambient
/// recorder is submitted WITHOUT waiting (`Recorder::finish_nowait`) and staging continues into
/// the other half — the CPU's expert memcpys overlap the GPU's execution of the segment just
/// submitted. Before reusing a half, its previous segment's fence is waited (`pending`), which
/// is the whole ring-region-lifetime story: a region is never rewritten until the recording that
/// read it has fully executed.
#[derive(Default)]
struct PagedStream {
    /// Per-ring-half in-flight segment (the one whose recorded copies read that half).
    pending: [Option<crate::recorder::PendingSegment>; 2],
    /// Which ring half `cursor` allocates from.
    half: usize,
    /// Bytes used in the current half.
    cursor: usize,
    /// Words used in the session's LUT tape (reset only after full drains — `sync_stream`).
    tape_cursor: usize,
}

impl PagedStream {
    fn drain(&mut self) -> Result<()> {
        for p in &mut self.pending {
            if let Some(s) = p.take() {
                s.wait()?;
            }
        }
        Ok(())
    }
}

/// Submit the ambient segment without waiting and rotate to the other ring half (fencing out its
/// previous occupant) — the pipelined flush `PagedStream`'s doc describes. The fresh recorder
/// opens with `seed_barrier`: hazard tracking is per-recorder, so ordering against the in-flight
/// segment (pooled-scratch reuse, arena-slot rewrites vs its reads) must be seeded explicitly.
fn rotate_stream<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
) -> Result<()> {
    let seg = submit_nowait(be_, rec.take().expect("segment always Some between ops"))?;
    be_.note_segment_cut(crate::SegmentCut::Rotation);
    ps.pending[ps.half] = Some(seg);
    ps.half ^= 1;
    ps.cursor = 0;
    if let Some(prev) = ps.pending[ps.half].take() {
        prev.wait()?;
    }
    let fresh = be_.recorder()?;
    fresh.seed_barrier();
    *rec = Some(fresh);
    Ok(())
}

/// Blocking submit of the ambient segment + full stream drain — the ONE
/// remaining host sync on the paged path, paid only by a small-m layer whose expert set is not
/// fully resident (its router ids must be read back before its GEMVs can be staged). Both ring
/// halves and the whole tape are reusable afterwards, and so are the background fills' staging
/// slots whose copies went into this segment or an earlier one (`MoePagerSession::fills_copied`).
fn sync_stream<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
) -> Result<()> {
    let last = rec.take().expect("segment always Some between ops");
    let serial = last.serial();
    submit_wait(be_, last)?;
    be_.note_segment_cut(crate::SegmentCut::Drain);
    ps.drain()?; // fences already signaled (see below) — releases their transient objects
    ps.cursor = 0;
    ps.tape_cursor = 0;
    if let Some(sess) = be_.moe_pager().lock().unwrap().as_mut() {
        // The waited segment opens with a global barrier over everything submitted before it
        // (a continuation segment) or is the forward's first (everything earlier was waited), so
        // its completion means every recording up to `last` completed.
        sess.fills_copied(serial);
    }
    *rec = Some(be_.recorder()?);
    Ok(())
}

/// The arms of the non-coopmat tiled prefill GEMM tier (see the NON-COOPMAT doc in `lower_op`'s
/// `Op::Linear` arm): dp4a mmq for integer-coded weights, the fma warptile for float, and the fp32
/// K-quant tile for the K-quants on a device whose int8 dot is emulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NcGemm {
    Mmq,
    Fma,
    /// The fp32 K-quant tile (`native_gemm_kq_fma.comp`): Q4_0/Q4_K/Q6_K weights dequantized
    /// in-shader, for parts without fast int8 dot (GCN) where the dp4a mmq emulation is slow. It
    /// carries the plan [`kq_fma_plan`] checked against the device: tile width and k slices.
    KqFma {
        bn: usize,
        splits: usize,
    },
}

/// The device facts a non-coopmat prefill choice reads: the capability bits, the kernel switches,
/// the resolved tuning, and the widest grid a dispatch may name. Borrowed from a backend in
/// production, and built from plain values in tests so the choice runs without a device.
#[derive(Clone, Copy)]
struct NcTier<'a> {
    caps: &'a infr_core::backend::Capabilities,
    vk: &'a infr_core::config::VulkanCfg,
    tuning: &'a crate::tuning::Tuning,
    /// `maxComputeWorkGroupCount[0]`, the fp32 K-quant tile's grid cap.
    max_x: u32,
    /// Whether [`mrow_arm`] gives up the int8 multi-row GEMV ([`NcTier::demoting_int8_mrow`]).
    demote_int8_mrow: bool,
}

impl<'a> NcTier<'a> {
    fn of(be_: &'a VulkanBackend) -> Self {
        Self {
            caps: be_.caps(),
            vk: &be_.cfg().kernels.vulkan,
            tuning: be_.tuning(),
            max_x: be_.kernel_limits().workgroup_count_x,
            demote_int8_mrow: false,
        }
    }

    /// This tier with [`mrow_arm`] never choosing the int8 multi-row GEMV: its rows take the f32
    /// dequantising one where their band has it and the tiled GEMMs where it does not.
    fn demoting_int8_mrow(self) -> Self {
        Self {
            demote_int8_mrow: true,
            ..self
        }
    }

    /// `of(be_)`, seeing `caps` instead of the device's own where a route changed them
    /// (`gemm_route_caps`).
    fn with_caps(
        be_: &'a VulkanBackend,
        caps: &'a Option<infr_core::backend::Capabilities>,
    ) -> Self {
        match caps {
            Some(caps) => Self {
                caps,
                ..Self::of(be_)
            },
            None => Self::of(be_),
        }
    }
}

/// The capabilities a `dt` Linear's route choice sees, or `None` where the device's own apply: the
/// device without f16 coopmat, when the caller turned the coopmat tier off (`coopmat`), when
/// `gemm.float_coopmat` is off and the weight is F16 or BF16, or when `gemm.quant_coopmat` is off
/// and the weight is any other native format. A device seen that way sends the Linear to the
/// non-coopmat tier (`nc_gemm_choice`): the fma GEMM for a float weight, the dp4a mmq GEMM (or the
/// fp32 K-quant tile) for a quantized one. F32 weights have no coopmat GEMM to switch and only
/// follow `coopmat`.
fn gemm_route_caps(
    caps: &infr_core::backend::Capabilities,
    dt: infr_core::DType,
    float_coopmat: bool,
    quant_coopmat: bool,
    coopmat: bool,
) -> Option<infr_core::backend::Capabilities> {
    use infr_core::DType::{Bf16, F16, F32};
    let switched_off = match dt {
        F16 | Bf16 => !float_coopmat,
        F32 => false,
        _ => !quant_coopmat,
    };
    (!coopmat || switched_off).then(|| infr_core::backend::Capabilities {
        coopmat_f16: None,
        ..caps.clone()
    })
}

/// Whether the fp32 K-quant prefill tile can serve a `Linear` of `dt` at
/// `[m, in_f] x [out_f, in_f]ᵀ` on `t`'s device: a dtype it dequantizes, whole 256-element k blocks
/// from an aligned weight base, a weight the tiled kernels can address, and a plan whose tile and
/// grid the device can build and dispatch.
fn kq_fma_covers(
    t: NcTier<'_>,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    crate::gemm::native_gemm_kq_fma_supported(dt)
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk)
        && kq_fma_plan_for(t, m, in_f, out_f).is_some()
}

/// [`kq_fma_plan`] against `t`'s device.
fn kq_fma_plan_for(t: NcTier<'_>, m: usize, in_f: usize, out_f: usize) -> Option<(usize, usize)> {
    kq_fma_plan(
        m,
        in_f,
        out_f,
        t.caps.compute_units.max(1) as usize,
        t.caps.max_shared_memory_bytes,
        t.max_x,
        KqFmaFill::of(t.tuning),
    )
}

/// How full the fp32 K-quant prefill GEMM's grid must be, in workgroups per compute unit:
/// `gemm_kq_fma.wide_fill_per_cu` before the wide tile is taken, `gemm_kq_fma.split_k_per_cu` as
/// the split-K aim ([`kq_fma_plan`]).
#[derive(Clone, Copy, Debug)]
struct KqFmaFill {
    wide_per_cu: usize,
    split_per_cu: usize,
}

impl KqFmaFill {
    fn of(t: &crate::tuning::Tuning) -> Self {
        Self {
            wide_per_cu: t.gemm_kq_fma_wide_fill_per_cu,
            split_per_cu: t.gemm_kq_fma_split_k_per_cu,
        }
    }
}

/// The DeltaNet kernels an `Op::DeltaNet` of `rows` rows takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeltaNetRoute {
    /// `deltanet_seq` with its norm and gates passes (`Recorder::deltanet_seq_split`).
    Seq,
    /// `deltanet_chunked_split`: the chunked delta rule with its coopmat prep pass split out.
    ChunkedSplit,
    /// The monolithic `deltanet_chunked`.
    Chunked,
    /// The single-token recurrence (`deltanet`, or `deltanet_strided` for a strided source).
    Serial,
}

/// [`DeltaNetRoute`] for `rows` rows at `head_k`/`head_v` under `deltanet.prefill_mode`: one row
/// always takes the recurrence, and each mode falls down the list (seq, chunked split, chunked)
/// past a kernel that cannot serve the shape — `deltanet_seq` needs `head_k == 128` and `head_v`
/// a multiple of its column block, the split prep pass f16 cooperative matrices.
fn deltanet_route(
    mode: crate::tuning::DeltaNetPrefill,
    rows: usize,
    head_k: usize,
    head_v: usize,
    f16_coopmat: bool,
) -> DeltaNetRoute {
    use crate::tuning::DeltaNetPrefill as Mode;
    if rows < 2 || mode == Mode::Serial {
        DeltaNetRoute::Serial
    } else if mode == Mode::Seq
        && head_k == 128
        && head_v.is_multiple_of(crate::recorder::DN_SEQ_NCOL)
    {
        DeltaNetRoute::Seq
    } else if mode != Mode::Chunked && f16_coopmat {
        DeltaNetRoute::ChunkedSplit
    } else {
        DeltaNetRoute::Chunked
    }
}

/// Whether a routed-expert FFN of `rows` rows can run its expert GEMMs on int8 activations: past
/// the small-batch threshold (`moe.small_m`), on a device with the packed int8 dot and with
/// `moe.int8_experts` on, the resident and paged batched arms dot int8-quantized activations
/// against the raw weight blocks. At or below the threshold the small-batch path runs the
/// dequantising f32 GEMVs. Conservative: the batched arms' own shape and activation gates only
/// narrow where this says yes, so a graph they would decline keeps the fp32 tile off too — the
/// safe side.
fn moe_prefill_runs_int8(t: NcTier<'_>, rows: usize) -> bool {
    rows > t.tuning.moe_small_m && t.caps.i8_dot && t.tuning.moe_int8_experts
}

/// The multi-row GEMV arm a `Linear` takes, or `None` when the tiled GEMMs take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MrowArm {
    /// `linear_mmv_mrow_at`: activations quantized to int8, the dp4a dot over the raw weight blocks.
    Int8,
    /// `linear_native_mrow_at`: the f32 dequantising GEMV.
    F32,
}

/// [`MrowArm`] for a `Linear` on `t`'s device at `[m, in_f] x [out_f, in_f]ᵀ` with a `dt` weight:
/// the row bands ([`mrow_bands`], governed by `mmv_mrow.narrow_max_m`, `mmv_mrow.max_m`,
/// `mmv_mrow.wide_out_f_max`, and `mmv_mrow.m16_wide_out_f_max`) and the int8 kernel's own gates —
/// the packed int8 dot, `mmv_mrow.min_m`, `mmv_mrow.min_elems`, `mmv_mrow.max_out_f`, the builds
/// and switches, and which dtype set `Graph::mtp_verify` picks. `None` takes the tiled tier.
fn mrow_arm(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<MrowArm> {
    mrow_arm_from(t, graph, dt, m, in_f, out_f, t.tuning.mmv_mrow_min_m)
}

/// [`mrow_arm`] with the int8 kernel's row floor given as `min_m` instead of `mmv_mrow.min_m`.
fn mrow_arm_from(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    min_m: usize,
) -> Option<MrowArm> {
    let mmv_gate = t.caps.i8_dot
        && t.tuning.mmv_mrow_enabled
        && m >= min_m
        && in_f * out_f >= t.tuning.mmv_mrow_min_elems
        && out_f < t.tuning.mmv_mrow_max_out_f
        && crate::gemm::native_mmv_mrow_kernel_name(dt).is_some()
        && mrow_int8_dtype_ok(t.tuning, dt, graph.mtp_verify)
        && !(graph.mtp_verify && t.tuning.mmv_mw_moe_float && graph.has_routed_experts())
        && t.vk.mmv
        && !t.demote_int8_mrow;
    let mrow_tier = infr_core::tier::linear_tier(
        m,
        out_f,
        &mrow_bands(
            t.tuning.mmv_mrow_wide_out_f_max,
            t.tuning.mmv_mrow_m16_wide_out_f_max,
            t.tuning.mmv_mrow_narrow_max_m,
            t.tuning.mmv_mrow_max_m,
        ),
    );
    let in_band = |b: usize| mrow_tier == infr_core::tier::LinearTier::MultiRow { band: b };
    let mrow16 = in_band(MROW16_BAND)
        && mmv_gate
        && crate::gemm::native_mmv_mrow_m16_kernel_name(dt).is_some()
        && t.vk.mrow16;
    if (in_band(MROW_BAND) || mrow16)
        && in_f.is_multiple_of(32)
        && crate::gemm::native_mrow_kernel_name(dt).is_some()
        && t.vk.mrow
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk)
    {
        if mmv_gate {
            Some(MrowArm::Int8)
        } else {
            Some(MrowArm::F32)
        }
    } else {
        None
    }
}

/// The row count of each int8 multi-row GEMV dispatch that serves a `dt` `Linear` of `m` rows the
/// tiled tier cannot take and the multi-row bands stop short of (`m` past the band maximum), or
/// `None` to leave it on the per-row f32 dequant GEMV. Only `out_f % 64 != 0` can take it:
/// [`mrow_arm_from`] already requires `in_f % 32 == 0`. Taken only where `mmv_mrow.untiled_int8`
/// is on and [`mrow_arm`] gives a full chunk the int8 arm. Such a `Linear` then no longer mixes an
/// int8 prefill phase without a cooperative matrix tier, and [`prefill_is_f32_only`] reads this same
/// rule so the fp32 K-quant tile's demotion takes it together with the in-band int8 arm; another
/// `Linear` of the phase can still run an f32 kernel. A coopmat phase stays f16-operand mixed
/// whatever this returns, which is why the parameter is on only for the device classes measured.
///
/// The rows go in chunks of the returned count, the last one the remainder. The remainder takes
/// the int8 arm whatever `mmv_mrow.min_m` says: that floor is for the rows a band is worth
/// choosing for, and a tail of a longer batch is not that choice. A one-row tail is judged as the
/// two-row band, whose builds serve one row too (the bands start at two rows). Each chunk's
/// activation, scale and output offsets must be a multiple of [`STORAGE_OFFSET_ALIGN`], so a
/// shape whose chunks would land elsewhere stays on the per-row GEMV.
fn untiled_int8_chunk(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<usize> {
    let chunk = t.tuning.mmv_mrow_max_m.min(MROW_BANDS[MROW16_BAND].max_m);
    let tiled_shape = out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    let aligned = [chunk * in_f, chunk * (in_f / 32) * 2, chunk * out_f * 4]
        .iter()
        .all(|bytes| bytes.is_multiple_of(STORAGE_OFFSET_ALIGN));
    let int8_at = |rows: usize, min_m: usize| {
        mrow_arm_from(t, graph, dt, rows, in_f, out_f, min_m) == Some(MrowArm::Int8)
    };
    (t.tuning.mmv_mrow_untiled_int8
        && m > chunk
        && !tiled_shape
        && aligned
        && int8_at(chunk, t.tuning.mmv_mrow_min_m)
        && (m.is_multiple_of(chunk) || int8_at((m % chunk).max(2), 1)))
    .then_some(chunk)
}

/// Whether every prefill computation in `graph` runs on a float arm with the fp32 K-quant tile
/// available: no `Linear` of more than one row takes an int8-activation kernel ([`MrowArm::Int8`],
/// or the dp4a `mmq` tile for a weight [`kq_fma_covers`] cannot serve), and no routed-expert FFN of
/// more than one row runs its batched int8 expert GEMMs ([`moe_prefill_runs_int8`]).
///
/// The fp32 K-quant tile is chosen only there. Mixing f32 prefill Linears with int8-activation ones
/// in one phase measured further from the CPU reference than all-int8 (gemma-3-1b: prefill KL
/// 0.7447 against the Int8 row's 0.52 bound — `docs/testing/gpu-tolerance.md`, "Mixing f32 and int8 prefill
/// Linears", which says the cause is not established beyond that model); plan 23 calls such a
/// phase a defect, never a looser class. Decode rows (`m == 1`) are not part of the phase and do
/// not count.
///
/// A PART of a routed forward (a multi-GPU segment, a layer span) can hold the Linears and not the
/// `MoeFfn`; it is judged by [`Graph::has_routed_experts`] and its own token rows, so the model's
/// int8 experts still refuse the tile there.
fn prefill_is_f32_only(t: NcTier<'_>, graph: &Graph) -> bool {
    let flat = graph.ops.iter().all(|op| match op {
        Op::Linear {
            weight,
            m,
            in_f,
            out_f,
            w_off,
            ..
        } => {
            let (m, in_f, out_f, w_off) = (
                *m as usize,
                *in_f as usize,
                *out_f as usize,
                *w_off as usize,
            );
            if m <= 1 {
                return true;
            }
            let dt = graph.desc(*weight).dtype;
            // `quant_linear` dispatches the int8 `native_mmv_q2_warp_mrow` verify twin ahead of
            // `mrow_arm`, including shapes where `mrow_arm` returns `F32` (e.g. `m = 2 < min_m`) or
            // `None` (e.g. `m = 9..=16` past `m16_wide_out_f_max`).
            let moe_float = t.tuning.mmv_mw_moe_float && graph.has_routed_experts();
            let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk);
            if q2_warp_choice(
                t.caps,
                t.vk,
                t.tuning,
                dt,
                m,
                in_f,
                out_f,
                w_off,
                graph.mtp_verify,
                moe_float,
                breaches,
            )
            .is_some()
            {
                return false;
            }
            // The same holds for the int8 `exp_native_gemv_kq_warp_mrow_i8_*` verify twin
            // (`gemv.kq_warp_act = exp_int8`), also dispatched ahead of `mrow_arm`. Its f32 build
            // is an f32 Linear, which the fall-through below judges like any other f32 Linear (it
            // can only decline the tile, never admit it wrongly).
            let kq_act = kq_warp_act_for(t.caps, t.vk, t.tuning, dt, moe_float);
            if kq_act == crate::gemm::KqWarpAct::ExpInt8
                && kq_warp_choice(
                    t.tuning.gemv_kq_warp,
                    t.tuning.gemv_kq_warp_rows,
                    kq_act,
                    dt,
                    m,
                    in_f,
                    w_off,
                    graph.mtp_verify,
                    breaches,
                )
                .is_some()
            {
                return false;
            }
            match mrow_arm(t, graph, dt, m, in_f, out_f) {
                // The routing sends this row to the int8 multi-row GEMV: the phase is not f32.
                Some(MrowArm::Int8) => return false,
                // …and to the f32 dequant multi-row GEMV when it goes the other way, which the
                // mmq test below would otherwise re-judge (a weight the tile cannot cover, or one
                // under the int8 floor, is f32 here and must not refuse the tile).
                Some(MrowArm::F32) => return true,
                None => {}
            }
            // …and one past the bands the tiled tier cannot take runs the int8 multi-row GEMV in
            // chunks (`untiled_int8_chunk`).
            if untiled_int8_chunk(t, graph, dt, m, in_f, out_f).is_some() {
                return false;
            }
            let gemm_ok = out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
            !(gemm_ok
                && t.vk.mmq_fallback
                && !t.caps.f16_coopmat()
                && t.caps.i8_dot
                && t.tuning.gemm_mmq
                && infr_core::tensor::moe_mmq_ok(dt)
                && !kq_fma_covers(t, dt, m, in_f, out_f, w_off))
        }
        // `x` is a flat `[batch * ne]` activation (the seam's `hn`), so the token rows are its
        // numel over `ne` — the same division the lowering makes below. `shape.first()` would read
        // `batch * ne` and call every real routed prefill an int8 one.
        Op::MoeFfn { x, ne, .. } => {
            let rows = graph.desc(*x).numel() / (*ne as usize).max(1);
            !moe_prefill_runs_int8(t, rows)
        }
        _ => true,
    });
    if !flat {
        return false;
    }
    // A PART of a routed forward can hold the Linears and not the `MoeFfn` (a multi-GPU segment, a
    // layer span), yet the model's experts still run the batched int8 GEMM beside it. Such a graph
    // carries `part_of_routed`, so judge it by its own token rows — every op of a part shares the
    // batch — and refuse the tile there too.
    if graph.has_routed_experts() && !graph.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. })) {
        let rows = graph.ops.iter().find_map(|op| match op {
            Op::Linear { m, .. } if *m > 1 => Some(*m as usize),
            _ => None,
        });
        if rows.is_some_and(|rows| moe_prefill_runs_int8(t, rows)) {
            return false;
        }
    }
    true
}

/// Whether `gemm.kq_fma` makes `graph`'s whole prefill run f32 on `t`'s device: the parameter is
/// on, the non-coopmat tier owns the Linears, and the graph is f32 once [`mrow_arm`] gives up the
/// int8 multi-row GEMV ([`NcTier::demoting_int8_mrow`]). The decision is the graph's, never one
/// Linear's: any Linear still on an int8 arm after the demotion keeps every Linear on today's
/// routes. That is a weight the tile cannot cover that goes to the `mmq` tile (outside the
/// multi-row bands, or one with no f32 multi-row build) or int8 routed experts
/// ([`moe_prefill_runs_int8`]).
///
/// An MTP verify graph is never demoted: its int8 multi-row GEMV is the arm the m = 1 decode runs
/// on the same weights ([`mrow_int8_dtype_ok`]), and verify must stay bit-identical to it, so it
/// keeps today's routes whole. `quant_linear` takes the demotion through [`mrow_tier_of`] and
/// `nc_gemm_choice` reads this same rule.
fn kq_f32_prefill(t: NcTier<'_>, graph: &Graph) -> bool {
    t.tuning.gemm_kq_fma
        && !t.caps.f16_coopmat()
        && t.vk.mmq_fallback
        && prefill_is_f32_only(
            if graph.mtp_verify {
                t
            } else {
                t.demoting_int8_mrow()
            },
            graph,
        )
}

/// `t`, or `t` with [`mrow_arm`] giving up its int8 arm where [`kq_f32_prefill`] makes the whole
/// prefill f32: the tier `quant_linear` asks for a `Linear`'s multi-row arm, which keeps
/// `nc_gemm_choice`'s f32-only test true to what runs. Decode (`m == 1`) and verify graphs keep
/// `t`; decode takes no multi-row arm, so it never scans the graph.
fn mrow_tier_of<'a>(t: NcTier<'a>, graph: &Graph, m: usize) -> NcTier<'a> {
    if m > 1 && !graph.mtp_verify && kq_f32_prefill(t, graph) {
        t.demoting_int8_mrow()
    } else {
        t
    }
}

/// Which non-coopmat tiled GEMM serves a `dt` Linear of `m` rows whose shape passed `gemm_ok`, or
/// `None` when the device has f16 coopmat (the coopmat tier owns it), `INFR_NO_MMQ_FALLBACK`
/// disabled the tier, or no build covers `dt`. Shared by `quant_linear` and `float_linear`. With
/// `gemm.mmq` off the tier keeps `NcGemm::KqFma` and `NcGemm::Fma` but never offers
/// `NcGemm::Mmq`, so a quantised weight falls to the fp32 K-quant tile where it covers the shape
/// and to the scalar GEMV where it does not.
#[allow(clippy::too_many_arguments)]
fn nc_gemm_choice(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    gemm_ok: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<NcGemm> {
    if !gemm_ok || t.caps.f16_coopmat() || !t.vk.mmq_fallback {
        return None;
    }
    // A K-quant tile needs whole superblocks along k and an aligned weight base, and a plan this
    // device can build and dispatch; anything else falls through to the arms below. A weight past
    // the BDA addressing cap is declined too: the tiled GEMMs cannot read it, and the caller's
    // kernel choice for it must be the one it makes with the parameter off. The whole prefill must
    // be f32 first: an int8-activation Linear beside an f32 one is a mixed phase, and the tile is
    // not chosen into one (see `prefill_is_f32_only`). The int8 multi-row GEMV does not count
    // against it, because `kq_f32_prefill` has `quant_linear` take it off every Linear of such a
    // graph.
    let kq_fma = if kq_fma_covers(t, dt, m, in_f, out_f, w_off) && kq_f32_prefill(t, graph) {
        kq_fma_plan_for(t, m, in_f, out_f)
    } else {
        None
    };
    if let Some((bn, splits)) = kq_fma {
        // One slice always fits where the plan's did: the grid only narrows.
        let splits = if t.tuning.gemm_kq_fma_split_k {
            splits
        } else {
            1
        };
        Some(NcGemm::KqFma { bn, splits })
    } else if t.caps.i8_dot && t.tuning.gemm_mmq && infr_core::tensor::moe_mmq_ok(dt) {
        Some(NcGemm::Mmq)
    } else if crate::gemm::native_gemm_fma_kernel_name(dt).is_some() {
        Some(NcGemm::Fma)
    } else {
        None
    }
}

/// A quantised `Op::Linear` weight: where its bytes start, and the buffer holding them when it
/// is resident.
#[derive(Clone, Copy)]
struct QuantWeight<'a> {
    /// The weight's first byte as a 64-bit device address: a resident weight's BDA, or the arena
    /// slot a dense-streaming pool staged it into.
    addr: u64,
    /// The resident weight's buffer, for the few tiers whose kernel binds the weight as a
    /// descriptor rather than reading it by address; `None` for a streamed slot, which those
    /// tiers skip.
    buffer: Option<&'a dyn Buffer>,
}

/// `Op::Linear` on a native quantised weight (`native_dense_supported`, plus any dtype the
/// non-coopmat fma tier reads), resident or streamed: the one routing both take, so a streamed
/// weight runs the kernel its resident twin would for the same shape, device and switches, and
/// only the weight's address differs. Not reached for F16/F32 (`float_linear`) or a fused
/// Linear+Add.
///
/// Where a streamed weight (`w.buffer` is `None`) cannot follow the resident route:
///  • the tiers whose kernel binds the weight buffer — every one of them opt-in: the `_cm8`
///    warptile, the fp8, bf16 and int8 Q8_0 coopmat GEMMs (the last has an arena-addressed build,
///    compiled for its parity test only) — are skipped, and the Linear takes the next tier down
///    (the non-coopmat tier where `_cm8` would run);
///  • the narrow Q4_K dp4a GEMM reads the slot through the arena-addressed build of the same
///    shader (`matmul_mmq_at`);
///  • a tiled GEMM it cannot take (a weight past the u32 addressing cap) keeps the per-row GEMV,
///    where the resident Linear fails loudly.
///
/// The quantised-activation memo (`mmv_memo`, see `lower_op`) holds `quant_q8(x)` only, keyed by
/// the activation tensor and shape, so it is independent of the weight and of where it lives.
/// Staging a streamed weight between two Linears that share `x` records a copy into the arena
/// and nothing that writes the pooled quant scratch, and a segment cut or ring rotation in
/// between keeps that scratch (the pool lives for the whole forward) and orders the new
/// segment after the old with a seeded barrier.
#[allow(clippy::too_many_arguments)]
fn quant_linear(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    w: QuantWeight<'_>,
    w_off: usize,
    x: &TensorId,
    xb: &dyn Buffer,
    y: &dyn Buffer,
    dst: &TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    // Prefill (m>1): a TILED GEMM writes ceil(m/64)*64 rows DIRECTLY into `y` (Internal
    // buffers are row-padded to 64 up front, so no temp/copy). Needs n%64==0, k%32==0.
    //  • Q4_K → mmq (dp4a int8): quantize activations once, integer matmul on the raw
    //    blocks (no per-GEMM weight dequant) — the u4 prefill default.
    //  • other native quants → coopmat `matmul_native` (in-shader dequant).
    //  • f16 (float weights are uploaded as f16) → f16 coopmat `matmul_proj`.
    // Decode (m=1) and non-tileable shapes fall through to the GEMV.
    // Small multi-row batches (m = 2..8: spec-decode verify rows, a short chat-turn
    // suffix prefill) take the multi-row GEMV first — the single-M-tile coopmat GEMM
    // launches only n/64 workgroups (underfills the GPU: measured 51-182 GB/s effective
    // weight stream vs the GEMV class's 292-651 on a 7900 XTX), and the plain GEMV
    // re-streams the weight per row. 7900 XTX, 8B Q4_K shapes: m=2 is 5.6-8.3x the GEMM
    // route, m=4 1.4-4.1x, m=8 1.7-2.6x — EXCEPT very wide n at m>=5 (gate+up n=24576:
    // 384 tiles fill the GPU and the mrow's per-thread m*32-FMA inner loop turns
    // ALU-bound on some shapes), so m=5..8 gates on `out_f <= mmv_mrow.wide_out_f_max`
    // (default 65536). Writes exactly m rows (no padded-dst dance). Formats without an mrow
    // build fall through to the GEMM; INFR_NO_MROW forces the old route (A/B).
    // The multi-row GEMV tier's decision (the row bands, and the int8 kernel's own gates — see
    // `mrow_arm`) is shared with `prefill_is_f32_only`, so the f32-only prefill gate reads the
    // same bands this routing takes.
    // The fp32 K-quant GEMVs (`gemv.kq_fma`): the decode row and the MTP verify batch are
    // dispatched HERE, from one predicate and ahead of every int8 route, so the two cannot land
    // on different numerics. The verify twin is bit-identical to the decode kernel row for row;
    // an int8 decode tier taken first for the same weight (as `mmv_mw_choice` below would, for
    // every weight of 2M elements up on a device with an int8 dot) would leave verify fp32 and
    // decode int8-quantized. The int8 bands' own gates (an accelerated dot, a weight size
    // floor, an output width cutoff) likewise say nothing about what decode took.
    if let Some(wb) = w.buffer {
        if let Some((mode, act)) = kq_warp_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
            let decode = mode == KqFma::Decode;
            match act {
                crate::gemm::KqWarpAct::F32 if decode => {
                    rec.linear_kq_warp(dt, wb, w_off, xb, None, y, in_f, out_f);
                }
                crate::gemm::KqWarpAct::F32 => {
                    rec.linear_kq_warp_mrow(dt, wb, w_off, xb, y, m, in_f, out_f);
                }
                crate::gemm::KqWarpAct::ExpInt8 => {
                    let (tags, memo_tag) = if decode {
                        (Q8_TAGS_DECODE, "mmv")
                    } else {
                        (Q8_TAGS_VERIFY, "mmvr")
                    };
                    // Same x already quantized by the Linear before it? Reuse it (`mmv_memo`).
                    let q8 = quant_q8_pooled(
                        rec,
                        pool,
                        be_,
                        xb,
                        m,
                        in_f,
                        tags,
                        memo_prev == Some((*x, m, in_f, memo_tag)),
                    )?;
                    *mmv_memo = Some((*x, m, in_f, memo_tag));
                    if decode {
                        rec.linear_exp_kq_warp_i8(
                            dt,
                            wb,
                            w_off,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            None,
                            y,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.linear_exp_kq_warp_mrow_i8(
                            dt,
                            wb,
                            w_off,
                            pool[&q8.qa].as_ref(),
                            pool[&q8.dact].as_ref(),
                            y,
                            m,
                            in_f,
                            out_f,
                        );
                    }
                }
            }
            return Ok(());
        }
        match kq_fma_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
            Some(KqFma::Decode) => {
                rec.linear_kq_fma(dt, wb, w_off, xb, None, y, in_f, out_f);
                return Ok(());
            }
            Some(KqFma::Verify) => {
                rec.linear_kq_fma_mrow(dt, wb, w_off, xb, y, m, in_f, out_f);
                return Ok(());
            }
            None => {}
        }
    }
    match q2_warp_gemv(be_, graph, dt, m, in_f, out_f, w_off) {
        Some(Q2Warp::Decode(mode)) => {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmv_qa", in_f)?;
            let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
            let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
            if memo_prev != Some((*x, 1, in_f, "mmv")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    1,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, 1, in_f, "mmv"));
            rec.linear_mmv_q2_warp_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                None,
                y,
                in_f,
                out_f,
                mode,
            );
            return Ok(());
        }
        Some(Q2Warp::Verify(mode)) => {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
            let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
            let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
            if memo_prev != Some((*x, m, in_f, "mmvr")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, m, in_f, "mmvr"));
            rec.linear_mmv_q2_warp_mrow_mode_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                y,
                m,
                in_f,
                out_f,
                mode,
            );
            return Ok(());
        }
        None => {}
    }
    // The multi-row GEMVs index the weight in u32 and are not chunked, so a weight past the
    // addressing cap leaves this tier for the chunked per-row GEMV (`mrow_arm` declines it).
    // `gemm.float_coopmat` off sees a bf16 weight's device as one without f16 coopmat, and
    // `gemm.quant_coopmat` off does the same for every other native format, so the non-coopmat
    // tier takes them (`nc_gemm_choice`).
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        true,
    );
    let nc_tier = NcTier::with_caps(be_, &route_caps);
    let mrow_tier = mrow_tier_of(nc_tier, graph, m);
    if let Some(arm) = mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
        // Int8 dp4a multi-row GEMV: quantize the m activation rows once (`quant_q8`), then
        // integer-dot the raw weight blocks against ALL rows — the dequant mrow's
        // per-sub-block scalar byte-extract dequant is the m-batch GEMV cost on ALU-bound
        // shapes (E2B pp4@d4096: GEMV class 21.0 → 17.0us/op, pp4 366 → 383 t/s). Dtype
        // eligibility is `mrow_int8_dtype_ok(tuning, dt, graph.mtp_verify)`: an MTP-verify
        // batch (`Graph::mtp_verify`) is gated to the SAME dtype set as the m=1 decode
        // tier (`mmv_mw.decode_int8`) — int8 in both streams or in neither, never
        // split (that split IS the Q5_K token-divergence bug; `mmv_mrow_symmetric_q2k_q3k`
        // proves the two kernels agree once both are on). Ordinary prefill instead reads
        // `mmv_mrow.prefill_int8` (default `mrow_int8_prefill_dtypes`: every measured win),
        // independent of the decode set.
        // Gates (tunable via `mmv_mrow.min_m`, `mmv_mrow.min_elems`, `mmv_mrow.max_out_f`,
        // `mmv_mrow.wide_out_f_max`, `mmv_mrow.m16_wide_out_f_max`):
        //  • m >= mmv_mrow.min_m (default 2): admits every multi-row shape including m=2.
        //  • weight >= mmv_mrow.min_elems (default 0): no element-count floor by default.
        //  • out_f < mmv_mrow.max_out_f (default 65536): keeps vocab-sized lm_head projections
        //    off the int8 multi-row GEMV by default.
        //  • out_f <= mmv_mrow.wide_out_f_max (default 65536) for m = 5..=8, and
        //    out_f <= mmv_mrow.m16_wide_out_f_max (default 65536) for m = 9..=16: controls whether
        //    wide projections (such as fused gate+up) stay on multi-row GEMV or move to tiled GEMM.
        // Same INFR_NO_MMV escape as the m=1 mmv (A/B).
        if arm == MrowArm::Int8 {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
            let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
            let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
            // Same x already quantized by the immediately-preceding Linear(s)? Reuse it
            // (see `mmv_memo`'s doc — the take()/restore protocol guarantees nothing
            // rewrote x or the pooled qa in between).
            if memo_prev != Some((*x, m, in_f, "mmvr")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, m, in_f, "mmvr"));
            rec.linear_mmv_mrow_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                None,
                y,
                m,
                in_f,
                out_f,
            );
            return Ok(());
        }
        rec.linear_native_mrow_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        return Ok(());
    }
    // Past the bands, on a shape the tiled tier cannot take: the same int8 kernel and activation
    // prepass over the rows in chunks (`untiled_int8_chunk`), not the per-row f32 GEMV, so a phase
    // without a cooperative matrix tier does not mix data types.
    if let Some(chunk) = untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f) {
        let nblk = in_f / 32;
        let qa = pooled(pool, be_, "mmvr_qa", m * in_f)?;
        let dact = pooled(pool, be_, "mmvr_dact", m * nblk * 2)?;
        let sact = pooled(pool, be_, "mmvr_sact", m * nblk * 2)?;
        if memo_prev != Some((*x, m, in_f, "mmvr")) {
            rec.quant_q8(
                xb,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                m,
                in_f,
            );
        }
        *mmv_memo = Some((*x, m, in_f, "mmvr"));
        rec.linear_mmv_mrow_chunked_at(
            dt,
            w.addr,
            w_off,
            pool[&qa].as_ref(),
            pool[&dact].as_ref(),
            pool[&sact].as_ref(),
            y,
            m,
            chunk,
            in_f,
            out_f,
        );
        return Ok(());
    }
    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    // The whole GEMM tier below (matmul_native*/matmul_proj, the coopmat tiled prefill
    // GEMM) dispatches ONLY coopmat SPIR-V — RADV still executes it on hardware without
    // the feature (silent, no fault), so gating is required, not optional (issue: coopmat
    // dispatch on a device that lacks VK_KHR_cooperative_matrix segfaults on some
    // drivers). `!caps.f16_coopmat` routes to the NON-COOPMAT GEMM tier below (`nc_mmq`/
    // `nc_fma` — real tiled GEMMs with no coopmat SPIR-V), and only past that to the
    // scalar `else` arms (`linear_native`/`linear`/`linear_f32` — the SAME scalar
    // dequant-in-shader kernels the m==1 decode GEMV already uses, generalized to
    // `rows=m`; they dispatch `rows*out_f` (or row-tiled) workgroups with no upper bound
    // on `rows`, so they are a drop-in, just without any weight-reuse-across-rows win).
    // Bit-identical to before when caps are all true.
    // ── 8x8x16 coopmat prefill GEMM tier (Intel Arc/ANV XMX; `caps.f16_coopmat_8x8()` is
    // true only when the device enumerates the 8x8x16 f16 shape AND `gemm.cm8` is on —
    // NEVER on RADV, which enumerates 16x16x16 and keeps the full tier below untouched).
    // Only `native_gemm_warp`'s `_cm8` builds exist at this shape: one fixed
    // NARROW_N+BM32 tile (BN=128, BK=64 → n%128, k%64) over the hot k-quants + Q8_0.
    // Anything it can't cover (dtype without a `_cm8` build, non-dividing shape) keeps
    // falling to the nc_mmq/nc_fma tier — the Arc default this knob A/Bs against.
    // Its kernel binds the weight as a descriptor, so a streamed slot (no buffer) never takes it.
    let cm8_ok = gemm_ok
        && w.buffer.is_some()
        && be_.caps().f16_coopmat_8x8()
        && out_f.is_multiple_of(128)
        && in_f.is_multiple_of(64)
        && crate::gemm::native_gemm_warp_cm8_build_spv(dt).is_some();
    let is_gemm = cm8_ok
        || (gemm_ok
            && route_caps.is_none()
            && be_.caps().f16_coopmat()
            && native_dense_supported(dt));
    // ── NON-COOPMAT prefill GEMM tier (never taken when `caps.f16_coopmat`, except for a bf16
    // weight with `gemm.float_coopmat` off, or a quantized one with `gemm.quant_coopmat` off —
    // zero effect on coopmat-capable defaults). The Intel Arc A770 (Mesa ANV) enumerates f16
    // coopmat only at M=8,N=8,K=16 — `caps.f16_coopmat()` is false there (see lib.rs) — but HAS
    // packed int8 dot, and prefill GEMMs previously fell all the way to the per-row scalar GEMVs
    // (the field-measured 10-30x prefill gap; decode was already at parity).
    // This tier remains the Arc DEFAULT; the opt-in `cm8_ok` XMX tier above takes only
    // the Linears it covers, and only under `gemm.cm8`.
    // Three arms (`nc_gemm_choice`), same padded-dst convention as `is_gemm`:
    //  • `NcGemm::KqFma`: the tuning parameter `gemm.kq_fma` (off unless set; see its rule)
    //    and a Q4_0/Q4_K/Q6_K weight whose plan fits the device (`kq_fma_plan`) → the fp32
    //    K-quant tile (`matmul_kq_fma_at`, native_gemm_kq_fma.comp — f32 activations, no int8
    //    prepass).
    //    A shape it declines takes the arms below.
    //  • `NcGemm::Mmq` (`nc_mmq`): weight dtype in `infr_core::tensor::MOE_MMQ_DTYPES` +
    //    `caps.i8_dot` → the DENSE dp4a mmq GEMM family (`matmul_mmq_at` — the same shader
    //    code the batched MoE expert path already gates on `i8_dot` alone, base-grid
    //    build), fed by the same `quant_q8` activation prepass the coopmat tier's Q4_K-mmq
    //    arm uses.
    //  • `NcGemm::Fma` (`nc_fma`): f16/bf16/f32 weights (no integer codes to dp4a) → the
    //    shared-memory fma warptile (`matmul_fma_at`, native_gemm_fma.comp — no subgroup
    //    ops, no f16 exts; bf16 reads stay native, no f32 upconvert).
    // All read the weight by 64-bit address, so a streamed weight takes the same tier.
    // Exercisable on coopmat hardware via INFR_NO_COOPMAT=1 (lib.rs's force-disable test
    // knob — drops the device feature itself, a faithful simulation). INFR_NO_MMQ_FALLBACK=1
    // disables the WHOLE tier (every arm) for A/B against the scalar floor.
    let nc = nc_gemm_choice(nc_tier, graph, dt, gemm_ok, m, in_f, out_f, w_off);
    // A `>= 2^32`-element weight (a big-vocab lm_head/embed) can only take the CHUNKED GEMV
    // (decode m=1, or the per-input-row GEMV) — the tiled coopmat/nc GEMMs below decode a
    // 64-row weight tile that can't be split into single input rows, so a breach on this
    // path (a multi-row lm_head: MTP speculative verify or all-position logits) must fail
    // loudly, never wrap. Issue #77: covered classes chunk; everything else stays loud.
    let vk = &be_.cfg().kernels.vulkan;
    let tiled = is_gemm || nc.is_some();
    if tiled
        && crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk)
        && (w.buffer.is_none() || m <= MROW_BANDS[MROW16_BAND].max_m)
    {
        // The chunked per-row GEMV instead of failing: it chunks a breaching weight and has no
        // grid cap. A streamed weight takes it at any row count — the route a streamed prefill
        // ran on before it took the tiled GEMMs — and a resident one in the multi-row band,
        // whose own kernels declined the breaching weight above. A resident tiled GEMM past
        // that band stays loud.
        rec.linear_native_routed_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        return Ok(());
    }
    if tiled && crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk) {
        return Err(be(format!(
            "vulkan adapter: output-projection tiled GEMM (m={m}, in_f={in_f}, \
             out_f={out_f}, {dt:?}) reads a >= 2^32-element weight — chunked dispatch \
             covers only m=1 decode and the per-row GEMV (issue #77). This is a multi-row \
             lm_head (speculative verify / all-position logits) on a big-vocab model."
        )));
    }
    if is_gemm {
        // GEMM writes ceil(m/64)*64 rows; `with_padded_dst` writes an Internal (row-padded)
        // `dst` direct and a non-Internal dst (the lm_head `logits` Output) via a padded
        // temp + copy of the m real rows. Same dance as the nc tier.
        with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
            // Q4_K: the 8-warp warptile coopmat GEMM (native_gemm_warp, in-shader dequant)
            // beats mmq dp4a at prefill shapes (161 vs 417µs on [512,1024]×[1024,6144] — the
            // wide tile amortizes staging; RADV can't use int8 WMMA). mmq stays for shapes NO
            // warp tile can cover — n%128≠0 (the NARROW_N tile covers n%128; gemma3-1b's
            // ne=1152 projections sat on scalar mmq at ~10 TF under the old n%256 gate).
            // `gemm.mmq` off also skips mmq for A/B.
            let warp_ok = out_f.is_multiple_of(128)
                && crate::gemm::native_gemm_warp_kernel_name(dt).is_some()
                && be_.cfg().kernels.vulkan.gemm_warp;
            // int8 cooperative-matrix (WMMA) prefill GEMM — MEASUREMENT path, Q8_0 only
            // (crates/infr-vulkan/shaders/native_gemm_i8cm_q8_0.comp). `caps.i8_coopmat` is
            // hardware detection only (see its doc); this dispatch ALSO requires
            // `gemm.i8_coopmat_q8` (default off) because int8 coopmat hung the GPU on an older Mesa
            // despite enumerating fine there too (commit ad82a77) — the toggle keeps that
            // regression class opt-in until a Mesa-version-gated default is warranted. Default
            // behavior (unset) is completely unaffected: this is a new, additive branch ahead of
            // the existing Q4_K-mmq / warp-coopmat / off-tier arms below, which are untouched.
            // fp8 (E4M3) cooperative-matrix (WMMA) prefill GEMM — Q8_0 only
            // (crates/infr-vulkan/shaders/native_gemm_f8cm_q8_0.comp). `caps.f8_coopmat` is
            // hardware enumeration only (RDNA4/Navi44 confirmed, see lib.rs `has_f8_coopmat`);
            // this dispatch ALSO requires `gemm_f8cm.enabled = true` (default off) because — unlike
            // `i8cm_ok` below — this kernel hasn't been run/measured on real fp8-coopmat
            // hardware at all yet (this dev box has none), so the opt-in stays until an RDNA4
            // pass validates correctness. Checked AHEAD of `i8cm_ok`: both are Q8_0-only
            // measurement tiers, so when a caller opts into fp8 it takes priority. Default
            // behavior (unset) is completely unaffected — new, additive branch ahead of the
            // i8cm / Q4_K-mmq / warp-coopmat / off-tier arms below, which are untouched.
            //
            // Shape gate mirrors `warp_ok`'s f16 warptile pick: WIDE (BN=256, BK=32) needs
            // out_f%256==0 && in_f%32==0; NARROW_N (BN=128, BK=64) needs out_f%128==0 &&
            // in_f%64==0 for shapes the wide tile can't cover (n%128 not n%256 — see
            // native_gemm_f8cm_q8_0.comp's -DNARROW_N). Neither divides (e.g. out_f%128!=0, or
            // out_f%128==0 with in_f%64!=0 so narrow's BK=64 can't stage either) -> f8cm_ok is
            // false and the shape falls through to i8cm/mmq/native below, unaffected.
            let f8_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
            let f8_narrow = !f8_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
            let f8cm_ok = matches!(dt, infr_core::DType::Q8_0)
                && be_.caps().f8_coopmat()
                && (f8_wide || f8_narrow)
                && be_.tuning().gemm_f8cm_enabled;
            // `i8_coopmat_ready` is `caps.i8_coopmat()` AND the `gemm.i8_coopmat_q8` opt-in AND the
            // accumulator-layout known-answer probe at init having recognised this driver's layout
            // (see `VulkanBackend::verify_i8_coopmat_layout`): the kernel's in-fragment descale
            // reads accumulator elements at a mapping that is fixed per implementation, so
            // enumeration alone does not make it safe to dispatch, and the recognised layout picks
            // the build the recorder dispatches.
            let i8cm_ok = matches!(dt, infr_core::DType::Q8_0) && be_.i8_coopmat_ready();
            // NATIVE bf16 cooperative-matrix (WMMA) prefill GEMM — the `-DBF16CM` build of the
            // SAME production kernel (crates/infr-vulkan/shaders/native_gemm_warp.comp) that
            // `native_gemm_warp_bf16` (the f16-operand path below) already uses; only the
            // coopmat A/B operand type differs, so it should match that kernel's speed while
            // keeping bf16's full exponent range. `caps.bf16_coopmat` is hardware enumeration
            // only (RDNA4/Navi44 confirmed, see lib.rs `has_bf16_coopmat`); this dispatch ALSO
            // requires `gemm_bf16cm.enabled = true` (default off) because this variant hasn't been
            // run/measured on real bf16-coopmat hardware at all yet (this dev box has none), so
            // the opt-in stays until an RDNA4 pass validates correctness. Default behavior
            // (unset) is completely unaffected: Bf16 keeps routing through the existing
            // `native_dense_supported` arm below (`native_gemm_warp_bf16`, the f16-operand
            // path), byte-identical to before this branch existed. Shape gate mirrors
            // `f8_wide`/`f8_narrow`: WIDE (BN=256, BK=32) needs out_f%256==0 && in_f%32==0;
            // NARROW_N (BN=128, BK=64) needs out_f%128==0 && in_f%64==0.
            let bf16cm_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
            let bf16cm_narrow =
                !bf16cm_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
            let bf16cm_ok = matches!(dt, infr_core::DType::Bf16)
                && be_.caps().bf16_coopmat()
                && (bf16cm_wide || bf16cm_narrow)
                && be_.tuning().gemm_bf16cm_enabled;
            let i8cm_kq_tile = if be_.i8cm_kq_ready() {
                i8cm_kq_choice(
                    dt,
                    m,
                    in_f,
                    out_f,
                    w_off,
                    be_.caps().compute_units,
                    be_.tuning().i8cm_kq_l_fill_per_cu,
                )
            } else {
                None
            };
            // The tiers below that bind the weight buffer run only on a resident weight.
            let bound = |ok: bool| w.buffer.filter(|_| ok);
            if let Some(wb) = bound(cm8_ok) {
                // 8x8x16 `_cm8` warptile (see the `cm8_ok` doc above). First in the chain:
                // when it's true, `caps.f16_coopmat()` is false (the shapes are mutually
                // exclusive), so every 16x16x16 branch below would mis-dispatch — none of
                // their SPIR-V exists at the device's fragment shape.
                rec.matmul_native_cm8(dt, xb, wb, w_off, out, m, in_f, out_f);
            } else if let Some(wb) = bound(f8cm_ok) {
                // E4M3's range is tiny (max normal 448) — unscaled f32 activations overflow to
                // inf/NaN on cast, which is what produced garbage output on the first RDNA4
                // run. `quant_f8_row` pre-scales activations into E4M3's range (one amax/scale
                // per row) before the coopmat GEMM, which descales the output by that same
                // per-row scale in its epilogue. Q8_0 weights are unscaled (see
                // native_gemm_f8cm_q8_0.comp doc — their post-dequant magnitude is expected to
                // already fit E4M3).
                let qa = pooled(pool, be_, "f8cm_qa", m * in_f)?;
                let srow = pooled(pool, be_, "f8cm_srow", m * 4)?;
                rec.quant_f8_row(xb, pool[&qa].as_ref(), pool[&srow].as_ref(), m, in_f);
                // INFR_F8_PREPACK=1 (requires gemm_f8cm.enabled=true too, since it only takes
                // effect inside this arm): bakes the Q8_0 block scale into an E4M3 weight
                // buffer ONCE via `repack_q8_to_f8`, then the GEMM's Bs staging reads that
                // buffer DIRECTLY — no in-shader dqblk. Isolates whether removing the
                // dequant-ALU bottleneck (the SAME cost f16 pays; fp8-dqblk measured 0.73x
                // f16 on RDNA4) lets fp8's 2x WMMA rate win. The E4M3 buffer is pooled
                // per-shape scratch (like every other tier here) and re-repacked on EVERY
                // forward call — a real deployment would cache the repack at load time, not
                // redo it per Linear; this is a per-op profiling isolation path, not the
                // proposed production shape. Unset (default): unchanged dqblk path below,
                // byte-identical to before this branch existed.
                if be_.cfg().kernels.vulkan.f8_prepack {
                    let f8_w8 = pooled(pool, be_, "f8_w8", out_f * in_f)?;
                    rec.repack_q8_to_f8(wb, w_off, pool[&f8_w8].as_ref(), out_f, in_f);
                    rec.matmul_f8cm_q8_0_prepacked(
                        pool[&qa].as_ref(),
                        pool[&srow].as_ref(),
                        pool[&f8_w8].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                    );
                } else {
                    let use_cm2 = crate::gemm::f8cm_coopmat2_ok(be_.caps(), be_.tuning());
                    rec.matmul_f8cm_q8_0(
                        pool[&qa].as_ref(),
                        pool[&srow].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                        use_cm2,
                    );
                }
            } else if let Some(wb) = bound(i8cm_ok) {
                // "Idea 2" measurement (INFR_I8_ROW_SCALE=1, requires the int8 coopmat opt-in too):
                // whole-row (block-invariant) activation scale instead of quant_q8's
                // per-32-block scale — see native_gemm_i8cm_q8_0.comp #ifdef ROW_SCALE /
                // quant_q8_row.comp. Separate pool tag (different buffer size/layout) and a
                // separate kernel pair, so this can be measured and reverted independently of
                // the i8cm baseline path above.
                if be_.cfg().kernels.vulkan.i8_row_scale {
                    let qa = pooled(pool, be_, "i8cm_qa_row", m * in_f)?;
                    let dact_row = pooled(pool, be_, "i8cm_dact_row", m * 2)?;
                    rec.quant_q8_row(xb, pool[&qa].as_ref(), pool[&dact_row].as_ref(), m, in_f);
                    rec.matmul_i8cm_q8_0_rowscale(
                        pool[&qa].as_ref(),
                        pool[&dact_row].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    );
                } else {
                    let nblk = in_f / 32;
                    let qa = pooled(pool, be_, "mmq_qa", m * in_f)?;
                    let dact = pooled(pool, be_, "mmq_dact", m * nblk * 2)?;
                    let sact = pooled(pool, be_, "mmq_sact", m * nblk * 2)?;
                    rec.quant_q8(
                        xb,
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        m,
                        in_f,
                    );
                    rec.matmul_i8cm_q8_0(
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    );
                }
            } else if let Some(wb) = bound(bf16cm_ok) {
                rec.matmul_bf16cm(xb, wb, w_off, out, m, in_f, out_f);
            } else if let Some(tile) = i8cm_kq_tile {
                // int8 cooperative-matrix K-quant GEMM (see `i8cm_kq_choice`): quantize
                // the activations to int8 per 32-block once, then integer WMMA on the
                // raw weight blocks.
                let nblk = in_f / 32;
                let qa = pooled(pool, be_, "mmq_qa", m * in_f)?;
                let dact = pooled(pool, be_, "mmq_dact", m * nblk * 2)?;
                let sact = pooled(pool, be_, "mmq_sact", m * nblk * 2)?;
                if memo_prev != Some((*x, m, in_f, "mmq")) {
                    be_.note_i8cm_kq(crate::I8cmKqEvent::QuantPass);
                    rec.quant_q8(
                        xb,
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        m,
                        in_f,
                    );
                }
                *mmv_memo = Some((*x, m, in_f, "mmq"));
                rec.matmul_i8cm_kq(
                    dt,
                    tile,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    w.addr,
                    w_off,
                    out,
                    m,
                    in_f,
                    out_f,
                );
            } else if matches!(dt, infr_core::DType::Q4K)
                && !warp_ok
                && be_.caps().i8_dot
                && be_.tuning().gemm_mmq
            {
                // mmq (dp4a int8): quantize activations once, integer matmul on raw blocks.
                // Scratch is pooled — every same-shape Linear in the graph reuses one set.
                // Sized to whole 64-row tiles: the mmq shaders stage every row of the last
                // tile, and only the `m` real rows are quantized.
                let nblk = in_f / 32;
                let mpad = m.div_ceil(64) * 64;
                let qa = pooled(pool, be_, "mmq_qa", mpad * in_f)?;
                let dact = pooled(pool, be_, "mmq_dact", mpad * nblk * 2)?;
                let sact = pooled(pool, be_, "mmq_sact", mpad * nblk * 2)?;
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    m,
                    in_f,
                );
                // A streamed slot reads through the arena-addressed build of the same shader.
                match w.buffer {
                    Some(wb) => rec.matmul_mmq_q4k(
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        wb,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    ),
                    None => rec.matmul_mmq_at(
                        dt,
                        pool[&qa].as_ref(),
                        pool[&dact].as_ref(),
                        pool[&sact].as_ref(),
                        w.addr,
                        w_off,
                        out,
                        m,
                        in_f,
                        out_f,
                    ),
                }
            } else {
                // A_GLOBAL f16-A cast / narrow-n split-K / direct tile (`native_warp_gemm`),
                // reading the weight by address. Occupancy note: dropping the As stage shrinks
                // LDS to Bs-only → ~1.5x on the 8B prefill shapes (o proj 29→44 TF). Pool pad
                // rows may hold stale garbage; GEMM rows are independent, and dst pad rows are
                // never read.
                native_warp_gemm(be_, dt, w.addr, w_off, xb, out, m, in_f, out_f, rec, pool)?;
            }
            Ok(())
        })?;
    } else if let Some(kind) = nc {
        // Non-coopmat prefill GEMM tier (see the NON-COOPMAT doc above), reading the weight by
        // address.
        nc_prefill_gemm(
            be_, graph, kind, dt, w.addr, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool,
            transient, memo_prev, mmv_memo,
        )?;
    } else if native_dense_supported(dt) {
        // Decode (m=1) on int-dot-capable K-quants → mmv (see the fused-add branch above).
        // The int8 decode GEMV goes first where `mmv_mw_choice` offers it; otherwise the
        // scalar GEMV (default) or the old mmv (INFR_MMV_DECODE=1).
        // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
        // (`linear_native`, the `else` below) but NOT on this multi-warp int8 dp4a mmv
        // route — route a breaching weight to the chunked path rather than wrap its u32
        // index (issue #77). Which weights breach depends on the chunk caps
        // (`bda_chunk_caps`): at the default caps only lm_head/embed do, a lowered cap
        // can make any dense weight breach.
        let mw = m == 1
            && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
            && !moe_decode_float(be_, graph)
            && mmv_mw_choice(
                be_.caps(),
                &be_.cfg().kernels.vulkan,
                be_.tuning(),
                dt,
                in_f,
                out_f,
                false,
            );
        if mw {
            // FUSE_QUANT opt-in (`mmv_mw.fuse_quant`): inline activation quantization, skip
            // the separate quant_q8 dispatch. Only some dtypes have that build.
            if be_.tuning().mmv_mw_fuse_quant
                && crate::recorder::mmv_mrow_fuseq_variant(
                    &be_.cfg().kernels.vulkan,
                    dt,
                    in_f,
                    false,
                    crate::recorder::MmvO4::of(be_.tuning()),
                )
                .is_some()
            {
                rec.linear_mmv_mrow_fuseq_at(dt, w.addr, w_off, xb, None, y, 1, in_f, out_f);
                return Ok(());
            }
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmv_qa", in_f)?;
            let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
            let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
            if memo_prev != Some((*x, 1, in_f, "mmv")) {
                rec.quant_q8(
                    xb,
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                    1,
                    in_f,
                );
            }
            *mmv_memo = Some((*x, 1, in_f, "mmv"));
            // Same kernel/reduction as the m>=3 verify tier, dispatched at rows=1 — see the
            // fused-add branch above and `mmv_mw_choice`'s doc.
            rec.linear_mmv_mrow_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                None,
                y,
                1,
                in_f,
                out_f,
            );
        } else if m == 1
            && mmv_decode_enabled(&be_.cfg().kernels.vulkan)
            && be_.tuning().mmv_decode_enabled
            && be_.caps().i8_dot
            && in_f.is_multiple_of(32)
            && in_f * out_f >= MMV_MIN_ELEMS
            && crate::gemm::native_mmv_kernel_name(dt, false).is_some()
            // A `>= 2^32`-element lm_head is chunk-covered on the native dequant GEMV
            // (`linear_native`, below) but NOT on this int8 dp4a mmv tier — route a
            // breaching weight to the chunked path rather than wrap its u32 index (issue
            // #77). Which weights breach depends on the chunk caps (`bda_chunk_caps`): at the
            // default caps only lm_head/embed do, a lowered cap can make any dense weight breach.
            && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
        {
            let nblk = in_f / 32;
            let qa = pooled(pool, be_, "mmv_qa", in_f)?;
            let dact = pooled(pool, be_, "mmv_dact", nblk * 2)?;
            let sact = pooled(pool, be_, "mmv_sact", nblk * 2)?;
            rec.quant_q8(
                xb,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                1,
                in_f,
            );
            rec.linear_mmv_at(
                dt,
                w.addr,
                w_off,
                pool[&qa].as_ref(),
                pool[&dact].as_ref(),
                pool[&sact].as_ref(),
                y,
                in_f,
                out_f,
            );
        } else {
            rec.linear_native_routed_at(dt, w.addr, w_off, xb, y, m, in_f, out_f);
        }
    } else {
        // F16/F32 returned through `float_linear` above; nothing else has a Linear kernel.
        return Err(be(format!(
            "vulkan adapter: no Linear kernel reads a {dt:?} weight"
        )));
    }
    Ok(())
}

/// Record one tiled non-coopmat prefill GEMM (`kind`: dp4a mmq, fma warptile or fp32 K-quant
/// tile) reading the weight at the 64-bit address
/// `w_addr` (a resident weight's BDA, or a streamed slot's arena base) plus element offset `w_off`.
/// Same padded-dst dance as every tiled tier (`with_padded_dst`): the GEMM writes ceil(m/64)*64
/// rows. The caller has already checked the grid and `bda_weight_breaches` (refusing the op on the
/// resident path, keeping the GEMV on the streamed one). The dp4a arm quantizes `x` into the
/// pooled `mmq_*` scratch unless `memo_prev` says that scratch already holds it (the
/// `mmv_memo` protocol of `lower_op`), and records that it does.
#[allow(clippy::too_many_arguments)]
fn nc_prefill_gemm(
    be_: &VulkanBackend,
    graph: &Graph,
    kind: NcGemm,
    dt: infr_core::DType,
    w_addr: u64,
    w_off: usize,
    x: &TensorId,
    xb: &dyn Buffer,
    y: &dyn Buffer,
    dst: &TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
) -> Result<()> {
    with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
        match kind {
            NcGemm::Mmq => {
                // Same pooled scratch tags/sizes as the coopmat tier's Q4_K-mmq arm — one shape's
                // scratch serves both, and only one of them runs per Linear.
                let nblk = in_f / 32;
                let mpad = m.div_ceil(64) * 64;
                let qa = pooled(pool, be_, "mmq_qa", mpad * in_f)?;
                let dact = pooled(pool, be_, "mmq_dact", mpad * nblk * 2)?;
                let sact = pooled(pool, be_, "mmq_sact", mpad * nblk * 2)?;
                // Two-code activations (tuning parameter `gemm.mmq_lo`, quant_q8.comp's `-DLO`):
                // the second code and its sum in scratch of their own. A dtype with a `-DACT_LO`
                // build that fits this device reads both codes in one dispatch; the others run
                // their plain GEMM once per code, the second pass on the first code's scale, and
                // add its output scaled down to the second code's step.
                // A format whose GEMM reads the block sum needs a fused build (the plain GEMM
                // cannot take the second code's sum on its scale): every such format has one.
                let kq = dp4a_kq_ok(be_.tuning(), dt, m, in_f, out_f, w_off);
                let kq_lo = kq
                    && crate::gemm::native_gemm_dp4a_kq_lo_spv(dt).is_some()
                    && crate::gemm::dp4a_kq_lo_shared_bytes(dt)
                        <= be_.caps().max_shared_memory_bytes as usize;
                let mmq_lo = crate::gemm::native_gemm_mmq_lo_spv(dt).is_some();
                let lo = be_.tuning().gemm_mmq_lo(dt)
                    && (kq_lo || mmq_lo || !infr_core::tensor::moe_mmq_needs_sact(dt));
                // The dp4a GEMM's two-code build where it fits, else the wide or 64x64 mmq tile.
                let kq = if lo && !kq_lo && mmq_lo { false } else { kq };
                let wide = !kq
                    && mmq_wide_ok(
                        be_.tuning(),
                        be_.caps().max_shared_memory_bytes as usize,
                        dt,
                        lo,
                        m,
                        in_f,
                        out_f,
                        w_off,
                    );
                let fused = lo
                    && if kq {
                        kq_lo
                    } else if wide {
                        true
                    } else {
                        mmq_lo
                    };
                let lo_bufs = if lo {
                    Some((
                        pooled(pool, be_, "mmq_qlo", mpad * in_f)?,
                        pooled(pool, be_, "mmq_slo", mpad * nblk * 4)?,
                    ))
                } else {
                    None
                };
                // Only the two-pass arm needs a second output, so only it pools one.
                let lo_out = if lo && !fused {
                    Some(pooled(pool, be_, "mmq_lo_out", mpad * out_f * 4)?)
                } else {
                    None
                };
                // Its own memo tag: these buffers are sized to whole 64-row tiles, so they are
                // the int8 coopmat arm's (`"mmq"`) only when m happens to be a multiple of 64.
                // The two-code quantizer rounds its first code differently, so it has a tag too.
                let tag = if lo { "mmq_nc_lo" } else { "mmq_nc" };
                if memo_prev != Some((*x, m, in_f, tag)) {
                    match &lo_bufs {
                        Some((qlo, slo)) => rec.quant_q8_lo(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            pool[qlo].as_ref(),
                            pool[slo].as_ref(),
                            m,
                            in_f,
                        ),
                        None => rec.quant_q8(
                            xb,
                            pool[&qa].as_ref(),
                            pool[&dact].as_ref(),
                            pool[&sact].as_ref(),
                            m,
                            in_f,
                        ),
                    }
                }
                *mmv_memo = Some((*x, m, in_f, tag));
                let (q, d, s) = (
                    pool[&qa].as_ref(),
                    pool[&dact].as_ref(),
                    pool[&sact].as_ref(),
                );
                if let (true, Some((qlo, slo))) = (fused, &lo_bufs) {
                    let (ql, sl) = (pool[qlo].as_ref(), pool[slo].as_ref());
                    if kq {
                        rec.matmul_dp4a_kq_lo(
                            dt,
                            [q, d, s],
                            [ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    } else if wide {
                        rec.matmul_mmq_wide_lo_at(
                            dt,
                            be_.tuning().gemm_mmq_wide,
                            [q, d, s, ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.matmul_mmq_lo_at(
                            dt,
                            [q, d, s, ql, sl],
                            w_addr,
                            w_off,
                            out,
                            m,
                            in_f,
                            out_f,
                        );
                    }
                    return Ok(());
                }
                // Each pass reads codes the two-code quantizer wrote where `lo`, so it declares
                // that quantizer: a plain declaration there is a dispatch inconsistent with its
                // inputs in the precision report. Only the 64x64 `mmq` tile runs two-pass: the
                // wide tile is fused whenever `lo`, and every format with a dp4a K-quant GEMM has
                // an `mmq` `_lo` build, which takes it off the dp4a arm above.
                debug_assert!(
                    !lo || !(kq || wide),
                    "the two-pass arm is the 64x64 mmq tile"
                );
                let quant = if lo {
                    crate::precision::Q8_TWO_CODE
                } else {
                    crate::precision::Q8_PLAIN
                };
                let gemm = |q: &dyn Buffer, d: &dyn Buffer, s: &dyn Buffer, o: &dyn Buffer| {
                    if kq {
                        rec.matmul_dp4a_kq(dt, q, d, s, w_addr, w_off, o, m, in_f, out_f);
                    } else if wide {
                        rec.matmul_mmq_wide_at(
                            dt,
                            be_.tuning().gemm_mmq_wide,
                            q,
                            d,
                            s,
                            w_addr,
                            w_off,
                            o,
                            m,
                            in_f,
                            out_f,
                        );
                    } else {
                        rec.matmul_mmq_quant_at(
                            dt, quant, q, d, s, w_addr, w_off, o, m, in_f, out_f,
                        );
                    }
                };
                gemm(q, d, s, out);
                if let (Some((qlo, slo)), Some(lo_out)) = (&lo_bufs, &lo_out) {
                    let lo_out = pool[lo_out].as_ref();
                    gemm(pool[qlo].as_ref(), d, pool[slo].as_ref(), lo_out);
                    // The tiled GEMMs write whole 64-row tiles; only the m real rows are added.
                    rec.add_scaled(
                        lo_out,
                        out,
                        1.0 / crate::recorder::QUANT_Q8_LO_DIV,
                        m * out_f,
                    );
                }
            }
            NcGemm::Fma => rec.matmul_fma_at(dt, xb, w_addr, w_off, out, m, in_f, out_f),
            NcGemm::KqFma { bn, splits } => {
                if splits > 1 {
                    let mpad = m.div_ceil(64) * 64;
                    let pk = pooled(pool, be_, "kq_splitk_part", splits * mpad * out_f * 4)?;
                    rec.matmul_kq_fma_splitk_at(
                        dt,
                        bn,
                        xb,
                        w_addr,
                        w_off,
                        pool[&pk].as_ref(),
                        out,
                        m,
                        in_f,
                        out_f,
                        splits,
                    );
                } else {
                    rec.matmul_kq_fma_at(dt, bn, xb, w_addr, w_off, out, m, in_f, out_f);
                }
            }
        }
        Ok(())
    })
}

/// Tile width and k-slice count of the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`) for
/// an `[m, in_f] x [out_f, in_f]ᵀ` product on a device with `cu` compute units, `shared` bytes of
/// `maxComputeSharedMemorySize` and `max_x` of `maxComputeWorkGroupCount[0]`, or `None` when no
/// build fits that device: no tile's shared memory fits, or the grid is wider than `max_x` even at
/// one k slice (the kernel recovers its tile from `gl_WorkGroupID.x` alone, so its grid cannot be
/// split; k slices past the limit are dropped first). The wide tile is taken only when its shared
/// memory fits and it still gives every compute unit `fill.wide_per_cu` workgroups.
fn kq_fma_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    cu: usize,
    shared: u32,
    max_x: u32,
    fill: KqFmaFill,
) -> Option<(usize, usize)> {
    use crate::gemm::{native_gemm_kq_fma_shared_bytes as shared_bytes, KQ_FMA_BM, KQ_FMA_BN};
    let [narrow, wide] = KQ_FMA_BN;
    let bn = if shared_bytes(wide) <= shared
        && out_f.is_multiple_of(wide)
        && m.div_ceil(KQ_FMA_BM) * (out_f / wide) >= cu * fill.wide_per_cu
    {
        wide
    } else if shared_bytes(narrow) <= shared {
        narrow
    } else {
        return None;
    };
    // Fewer k slices before none: halving keeps every slice K-block aligned.
    let mut splits = kq_fma_split_plan(m, in_f, out_f, bn, cu, fill.split_per_cu);
    while splits > 1 && crate::recorder::kq_fma_grid_x(m, out_f, bn, splits, max_x).is_err() {
        splits /= 2;
    }
    crate::recorder::kq_fma_grid_x(m, out_f, bn, splits, max_x).ok()?;
    Some((bn, splits))
}

/// The most k slices [`kq_fma_split_plan`] gives the fp32 K-quant prefill GEMM.
const KQ_FMA_MAX_SPLITS: usize = 8;

/// Split-K count for the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`): enough k slices
/// (at most [`KQ_FMA_MAX_SPLITS`]) to give each of the device's compute units `per_cu` workgroups
/// at the chosen tile, subject to `in_f % (256 * splits) == 0` so every slice stays K-block
/// aligned. A `per_cu` of 0 always gives one slice.
fn kq_fma_split_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    bn: usize,
    cu: usize,
    per_cu: usize,
) -> usize {
    let grid = (m.div_ceil(crate::gemm::KQ_FMA_BM) * (out_f / bn).max(1)).max(1);
    let mut splits = (cu * per_cu)
        .div_ceil(grid)
        .next_power_of_two()
        .clamp(1, KQ_FMA_MAX_SPLITS);
    while splits > 1 && !in_f.is_multiple_of(256 * splits) {
        splits /= 2;
    }
    splits
}

/// Does the non-coopmat tier's dp4a GEMM for `(dt, m, in_f, out_f, w_off)` take the K-quant
/// register-blocked kernel (`native_gemm_dp4a_kq.comp`) rather than the per-dtype
/// `native_gemm_mmq_*` tile? Only where the tuning parameter `gemm.dp4a_kq` is on. Its shape
/// contract is whole superblocks along k, whole tiles along n, and a 1-D grid inside the
/// guaranteed `maxComputeWorkGroupCount[0]`; at or below `gemm.dp4a_kq_min_rows` (default 64)
/// the smaller mmq tile wastes less.
fn dp4a_kq_ok(
    t: &crate::tuning::Tuning,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    let tile = crate::gemm::DP4A_KQ_TILE;
    t.gemm_dp4a_kq
        && m > t.gemm_dp4a_kq_min_rows
        && crate::gemm::native_gemm_dp4a_kq_spv(dt).is_some()
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && (in_f / 32).is_multiple_of(tile.k_blocks)
        && out_f.is_multiple_of(tile.rows)
        && m.div_ceil(tile.tokens) * (out_f / tile.rows) <= Recorder::MAX_GROUP_COUNT_X as usize
}

/// Does the non-coopmat tier's dp4a GEMM take the wide, low-register `native_gemm_mmq_wide` tile
/// (`gemm.mmq_wide`)? Requires `gemm.mmq_wide != off`, `m >= gemm.mmq_wide_min_m`, `in_f` aligned
/// to 128 (`PQ2_0`) or 64 (all other formats), `out_f % bn == 0`, `w_off` aligned to 256
/// (`Q4_K`/`Q6_K`), 128 (`PQ2_0`), 64 (`Q2_0`), or 32 (`Q5_0`/`Q8_0`), a compiled build for
/// `(dt, tile, lo)`, and shared memory within the device's `max_shared_bytes`.
#[allow(clippy::too_many_arguments)]
fn mmq_wide_ok(
    t: &crate::tuning::Tuning,
    max_shared_bytes: usize,
    dt: infr_core::DType,
    lo: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    let Some(bn) = t.gemm_mmq_wide.bn() else {
        return false;
    };
    let w_align = match dt {
        infr_core::DType::Q4K | infr_core::DType::Q6K => 256,
        infr_core::DType::Pq2_0 => 128,
        infr_core::DType::Q2_0 => 64,
        _ => 32,
    };
    let k_align = if dt == infr_core::DType::Pq2_0 {
        128
    } else {
        64
    };
    m >= t.gemm_mmq_wide_min_m
        && in_f != 0
        && out_f != 0
        && in_f.is_multiple_of(k_align)
        && out_f.is_multiple_of(bn)
        && w_off.is_multiple_of(w_align)
        && crate::gemm::native_gemm_mmq_wide_spv(dt, t.gemm_mmq_wide, lo).is_some()
        && crate::gemm::mmq_wide_shared_bytes(dt, t.gemm_mmq_wide, lo) <= max_shared_bytes
}

/// `Op::Linear` on an F16 or F32 weight whose bytes start at `w_addr`: a resident weight's own
/// BDA address, or the arena slot a dense-streaming pool staged it into. Both callers go through
/// here, so a streamed float weight runs exactly the kernels its resident twin would, in the same
/// routing. Every kernel here takes its weight's base as a 64-bit address — which is why the slot
/// address is all a streamed weight needs — and the split-K warptile and the fma GEMM also take
/// an element offset (`w_off`) on top of it; the GEMVs and `gemm_proj` take none.
///
/// Routing, in order:
///  • f16 prefill on a coopmat device with `gemm.float_coopmat` on (`m > 1`, `out_f % 64`,
///    `in_f % 32`): the narrow-grid split-K warptile where `split_k_plan` asks for it (the
///    DiffusionGemma SC soft-embedding, m=256, k=262144, n=2816: 58 ms/step on the BN=64
///    `gemm_proj` tile at ~6.5 TFLOPS against llama.cpp's 14.1 ms; the F16 decode is exact, see
///    native_decode.glsl FMT_F16), else the coopmat `matmul_proj`.
///  • any float prefill without coopmat, or with `gemm.float_coopmat` off: the non-coopmat fma
///    warptile (`nc_gemm_choice`).
///  • everything else: the f32 GEMV (`linear_f32r` family) or the f16 GEMV (`linear_f16`, or
///    `linear_f16_noext` on a device without `shaderFloat16`).
///
/// `w_off` (`Op::Linear::w_off`, a row-aligned slice): F32 shifts the base address (DeepSeek V4's
/// grouped output projection, `w_off = g * o_lora_rank * in_f`, is the caller; the synthetic V4
/// fixture's f32 `wo_a` is what the CPU-vs-Vulkan parity test runs). F16 is refused rather than
/// approximated: nothing in the tree produces an f16 `w_off`. `linear_f16` and `gemm_proj` have no
/// offset field, so it would be a shifted base address, and `gemm_proj` and `linear_f16_noext`
/// read the weight as u32 words (4-byte `buffer_reference_align`), which an odd-element shift
/// breaks — an alignment rule every route would have to carry, with nothing to test it.
#[allow(clippy::too_many_arguments)]
fn float_linear(
    be_: &VulkanBackend,
    graph: &Graph,
    dt: infr_core::DType,
    w_addr: u64,
    w_off: usize,
    x: &TensorId,
    xb: &dyn Buffer,
    y: &dyn Buffer,
    dst: &TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    memo_prev: Option<(TensorId, usize, usize, &'static str)>,
    mmv_memo: &mut Option<(TensorId, usize, usize, &'static str)>,
    coopmat: bool,
) -> Result<()> {
    let is_f16 = match dt {
        infr_core::DType::F16 => true,
        infr_core::DType::F32 => false,
        _ => {
            return Err(be(format!(
                "vulkan adapter: float Linear dispatch reached with a {dt:?} weight"
            )))
        }
    };
    if w_off != 0 && is_f16 {
        return Err(be(format!(
            "vulkan adapter: Linear w_off on a {dt:?} weight — the f16 Linear routes take no \
             weight offset (see `float_linear`)"
        )));
    }
    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    // Only f16 has a coopmat GEMM (`gemm_proj` stages the weight as f16 for the matrix cores);
    // an f32 prefill on a coopmat device keeps the row-tiled f32 GEMV.
    //
    // A caller that turned the coopmat tier off, or `gemm.float_coopmat` off for an f16 weight,
    // sees the device as one without it, so the non-coopmat tier (the f32-activation fma GEMM for
    // f16) takes the rows.
    let route_caps = gemm_route_caps(
        be_.caps(),
        dt,
        be_.tuning().gemm_float_coopmat,
        be_.tuning().gemm_quant_coopmat,
        coopmat,
    );
    let is_gemm = is_f16 && gemm_ok && route_caps.is_none() && be_.caps().f16_coopmat();
    let nc = nc_gemm_choice(
        NcTier::with_caps(be_, &route_caps),
        graph,
        dt,
        gemm_ok,
        m,
        in_f,
        out_f,
        w_off,
    );
    // The tiled GEMMs decode a 64-row weight tile that cannot be split into single input rows, so a
    // `>= 2^32`-element weight fails loudly there rather than wrap (issue #77).
    if (is_gemm || nc.is_some())
        && crate::recorder::bda_weight_breaches(dt, in_f, out_f, &be_.cfg().kernels.vulkan)
    {
        return Err(be(format!(
            "vulkan adapter: output-projection tiled GEMM (m={m}, in_f={in_f}, out_f={out_f}, \
             {dt:?}) reads a >= 2^32-element weight — chunked dispatch covers only m=1 decode and \
             the per-row GEMV (issue #77). This is a multi-row lm_head (speculative verify / \
             all-position logits) on a big-vocab model."
        )));
    }
    if is_gemm {
        // Same padded-dst dance as every other tiled GEMM (`with_padded_dst`).
        with_padded_dst(be_, graph, rec, dst, y, m, out_f, transient, |out| {
            let splits = be_.split_k_splits(m, in_f, out_f);
            if splits > 1
                && in_f.is_multiple_of(64)
                && crate::gemm::native_gemm_warp_sk_kernel_name(dt).is_some()
                && be_.cfg().kernels.vulkan.gemm_warp
            {
                let mpad = m.div_ceil(64) * 64;
                let pk = pooled(pool, be_, "splitk_part", splits * mpad * out_f * 4)?;
                rec.matmul_native_splitk(
                    dt,
                    xb,
                    w_addr,
                    w_off,
                    pool[&pk].as_ref(),
                    out,
                    m,
                    in_f,
                    out_f,
                    splits,
                    false,
                );
            } else {
                rec.matmul_proj_at(xb, w_addr, out, m, in_f, out_f);
            }
            Ok(())
        })
    } else if let Some(kind) = nc {
        nc_prefill_gemm(
            be_, graph, kind, dt, w_addr, w_off, x, xb, y, dst, m, in_f, out_f, rec, pool,
            transient, memo_prev, mmv_memo,
        )
    } else if !is_f16 {
        // Full-precision projection weight (gemma4 E2B per-layer inp_gate/proj, DeepSeek V4's
        // grouped output projection, an all-f32 checkpoint): the f16 GEMV would read the f32 bytes
        // as f16 garbage.
        //
        // A `w_off` is a row-aligned slice of the weight (`w_off % in_f == 0`, `Op::Linear::w_off`'s
        // contract) expressed as a shifted base ADDRESS, because `linear_f32r.comp` has no offset
        // field. Alignment: the vec4 variant declares a 16-byte-aligned buffer_reference and is only
        // chosen when `in_f % 4 == 0`, and `w_off` is a whole multiple of `in_f`, so `w_off * 4`
        // bytes is a multiple of 16 exactly when that variant can run. The scalar variants need 4,
        // which any f32 element offset satisfies. Asserted rather than assumed — a violation would
        // read misaligned and is not otherwise detectable.
        if !w_off.is_multiple_of(in_f) {
            return Err(be(format!(
                "vulkan adapter: Linear w_off {w_off} is not a whole multiple of in_f {in_f} — the \
                 f32 GEMV addresses a row-aligned weight slice"
            )));
        }
        rec.linear_f32_at(w_addr + (w_off * 4) as u64, xb, y, m, in_f, out_f);
        Ok(())
    } else if be_.caps().f16 {
        rec.linear_at(w_addr, xb, y, m, in_f, out_f);
        Ok(())
    } else {
        // No shaderFloat16 (implies no coopmat too — f16 is a coopmat prerequisite):
        // linear_f16.comp's `float16_t` read needs the Float16 SPIR-V capability the device lacks.
        // linear_f16_noext.comp is the same dispatch shape reading the f16 weight as packed u32
        // words and unpacking via the CORE `unpackHalf2x16` builtin instead — correctness-first,
        // not perf-tuned (no row-tiling).
        rec.linear_f16_noext_at(w_addr, xb, y, m, in_f, out_f);
        Ok(())
    }
}

/// Ensure a streamed dense Linear weight (`wid` — see `pager::buffer_identity`) is resident,
/// staging a miss through the session ring into the ambient segment and rotating the stream
/// (pipelined `finish_nowait` + fenced ring-half swap, exactly `rotate_stream`'s contract) when
/// the current half can't hold it. Returns the resident slot's arena base BYTE address for the
/// streamed dispatch (see `DensePagerSession::stage`, which also records the arena barriers around
/// a copy, and only around a copy). Progress is guaranteed: a ring half holds at least the largest
/// pool slot (asserted at session construction).
fn stage_dense_linear<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    wid: usize,
) -> Result<u64> {
    loop {
        let staged = {
            let mut guard = be_.dense_pager().lock().unwrap();
            let sess = guard
                .as_mut()
                .expect("dense streamed execution requires a session");
            let half_base = ps.half * sess.ring_half_bytes();
            sess.stage(
                rec.as_ref().expect("segment always Some between ops"),
                half_base,
                &mut ps.cursor,
                wid,
            )?
        };
        match staged {
            Some(arena_addr) => return Ok(arena_addr),
            None => rotate_stream(be_, rec, ps)?,
        }
    }
}

/// Stage `ids` (layer-LOCAL) of `buf_id`'s role — recorded ring→arena copies for the misses,
/// rotating the stream whenever the ring half fills (`MoePagerSession::stage_role` never splits
/// one expert across a rotation, so progress per iteration is guaranteed) — then freeze the
/// layer's LUT window in the tape and return its word base. `ids` empty = residency already
/// guaranteed by the caller (`touch_all_hits`); only the window is written.
fn stage_and_window<'a>(
    be_: &'a VulkanBackend,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
    buf_id: usize,
    ids: &[u32],
    n_expert: usize,
    scan: bool,
) -> Result<u32> {
    // One epoch batch per (layer, role) — spans ring rotations (the epoch, not LRU position, is
    // what protects this batch's earlier ids from its later misses on the cold-insert path).
    {
        let mut guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_mut().expect("paged execution requires a session");
        sess.begin_batch(buf_id)?;
    }
    let mut start = 0;
    while start < ids.len() {
        let done = {
            let mut guard = be_.moe_pager().lock().unwrap();
            let sess = guard.as_mut().expect("paged execution requires a session");
            let half_base = ps.half * sess.ring_half_bytes();
            sess.stage_role(
                rec.as_ref().expect("segment always Some between ops"),
                half_base,
                &mut ps.cursor,
                buf_id,
                &ids[start..],
                scan,
            )?
        };
        start += done;
        if start < ids.len() {
            rotate_stream(be_, rec, ps)?;
        }
    }
    let mut guard = be_.moe_pager().lock().unwrap();
    let sess = guard.as_mut().expect("paged execution requires a session");
    sess.lut_window(&mut ps.tape_cursor, buf_id, n_expert)
}

/// Execute ONE paged `Op::MoeFfn`, recording INLINE into the ambient segment wherever residency
/// allows — the host-orchestration rework that removed the old per-layer
/// submit→readback→touch/upload→submit cadence (~4 full-pipeline syncs per layer per ubatch
/// chunk; INFR_PROF_OPS measured the GPU ~89% idle on Scout pp512 under it). Three paths:
///
///   - BATCHED chunks (`rows·n_used >= 3·n_expert`): the router readback is dropped entirely —
///     routing that wide touches every expert of the layer with overwhelming probability
///     (P(expert unrouted) < 1e-8 at the 3x bound), so all `n_expert` are staged up front and
///     the GPU-side bucket count/scan/scatter pipeline needs no host decision at all. The whole
///     chunk records into one submission; misses ride recorded ring→arena copies whose only
///     backpressure is the fenced ring-half rotation (`rotate_stream` — CPU staging overlaps GPU
///     execution instead of serializing with it).
///   - Small-m (decode) layers whose full expert set is resident: `touch_all_hits` (recency
///     upkeep — one group touch per role, O(1), no residency/LUT mutation) + a frozen LUT window,
///     recorded inline — zero host syncs. The residency check is O(1) per role too
///     (`MoePagerSession::all_resident`).
///   - Small-m layers with any absent expert: the ONE remaining blocking sync (`sync_stream`) to
///     read the router's ids — a mapped memcpy, the ids buffer is `Staging` — then routed-only
///     staging into the fresh ambient segment (which stays open for the next layer). Where every
///     role's pool can hold every expert of the model, such a layer also asks the session's
///     background reader for its experts no token routed to (`MoePagerSession::request_fills`),
///     and admits what the reader has ready into free slots just before its sync, until every
///     layer is wholly resident and takes the arm above.
///
/// Every path reads layer-LOCAL expert ids against a frozen per-(layer, role) LUT window in the
/// session's tape (`lut[window + local_id]` — see `MoePagerSession::lut_window`), never the live
/// pool LUT, which later layers' staging keeps mutating while earlier recorded work is still in
/// flight. The arena itself is BDA-addressed (`48ad9c1`): the paged dispatches deref it by 64-bit
/// pointer (`native_weight_addr.glsl`) and deliberately never bind it as a descriptor (binding 0
/// takes a small `lut` filler instead), so the generic buffer hazard tracker (`Recorder::sync`)
/// never sees the read and cannot order it against the ring→arena staging copies on its own.
/// Ordering is instead explicit, mirroring the dense streamer's `arena_stream_barrier` (`36bcbf5`):
/// one WAR `arena_stream_barrier()` before this op's staging begins (orders every prior arena read
/// — this layer's or an earlier one's — before any copy that may overwrite a slot still being
/// read) and one RAW `arena_stream_barrier()` after all of this op's staging completes and before
/// the first dispatch that reads the arena (`matmul_mmq_experts_paged` batched /
/// `linear_native_id_multi_paged` small-m). A rotation's `seed_barrier` additionally covers the
/// cross-segment case (a miss that spills into a fresh ring half); the two `arena_stream_barrier`
/// calls here cover the within-segment case a rotation never reaches.
///
/// Only reached from `execute_static`'s loop, and only for a `MoeFfn` whose `gate_exps` buffer is
/// registered in the backend's `MoePagerSession` (see `pager.rs`'s module doc for why that check —
/// not a graph-level flag — is the paging signal). Mirrors the resident arms' math exactly
/// (batched bucket-scatter mmq pipeline / small-m id-GEMV path), including the fused gate_up
/// shape: a fused `ffn_gate_up_exps` bank (gemma-4 MoE / DiffusionGemma) is registered under
/// `Role::Gate` with a double-width ([ne, 2*nff]) slot, so its GEMV/GEMM reads the same
/// arena+window hop with `out_f = 2*nff` and the activation splits gate|up per row exactly like
/// the resident fused arms. `rows`/`n_used` are general (not hardcoded to llama4's rows=1/
/// n_used=1).
#[allow(clippy::too_many_arguments)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn execute_paged_moe<'a>(
    be_: &'a VulkanBackend,
    graph: &Graph,
    op: &Op,
    scratch: &[Option<Box<dyn Buffer>>],
    bindings: &Bindings,
    pool: &mut ScratchPool,
    rec: &mut Option<Recorder<'a>>,
    ps: &mut PagedStream,
) -> Result<()> {
    use crate::pager::buffer_identity;
    let Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        down_scale,
        fused_gate_up,
        dst,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        scale,
        act,
        gating,
        norm_w,
        weight_before,
        exp_probs_b,
        n_expert_groups,
        n_expert_groups_used,
        swiglu_clamp,
        expert_ids,
        ..
    } = op
    else {
        unreachable!("execute_paged_moe only ever called for an Op::MoeFfn");
    };
    let gating_u32 = match gating {
        infr_core::graph::MoeGating::Softmax => 0u32,
        infr_core::graph::MoeGating::Sigmoid => 1u32,
        infr_core::graph::MoeGating::SqrtSoftplus => 2u32,
    };
    let (ne, n_expert, n_used, nff) = (
        *ne as usize,
        *n_expert as usize,
        *n_used as usize,
        *n_ff_exp as usize,
    );
    // Fused gate_up: the expert slice (and thus the GEMV/GEMM output width) is [ne, 2*nff] —
    // mirrors the resident arms' `gu_width` (`stride` is unused by the paged kernels themselves,
    // the LUT bakes the base; it still shapes the pooled scratch below).
    let gu_width = if *fused_gate_up { 2 * nff } else { nff };
    let (gdt, udt, ddt) = (
        graph.desc(*gate_exps).dtype,
        graph.desc(*up_exps).dtype,
        graph.desc(*down_exps).dtype,
    );
    let rows = graph.desc(*x).numel() / ne;
    let n_slots = rows * n_used;
    // Never an alias: `execute_static` takes this path only for a `MoeFfn` whose gate bank is
    // still registered, and a promoted layer is unregistered after its aliases go in.
    let r = |id: TensorId| resolve(scratch, bindings, None, id);

    // Placeholder bias binding when exp_probs_b is absent (the shader ignores it when has_bias==0).
    let bias_buf: &dyn Buffer = if let Some(epb) = exp_probs_b {
        r(*epb)?
    } else {
        be_.unused_binding()?
    };
    let has_bias = exp_probs_b.is_some();
    // Hash routing through the PAGER is unreached: the pager serves an expert bank too big for
    // VRAM (Llama-4-Scout), and DeepSeek V4's hash layers are not that model. Rather than carry a
    // second untested hash path here, bind the dummy and refuse — the resident arms above are
    // where hash routing is implemented and tested.
    let hash_buf: &dyn Buffer = be_.unused_binding()?;
    if expert_ids.is_some() {
        return Err(be(
            "vulkan adapter: paged MoeFfn does not implement hash routing (expert_ids)",
        ));
    }
    if swiglu_clamp.is_some() && (matches!(act, Activation::Sigmoid) || *weight_before) {
        return Err(be(
            "vulkan adapter: paged MoeFfn swiglu_clamp needs a gated SiLU/GELU with \
             output-side weighting",
        ));
    }

    // ── Router GEMV + top-k, recorded into the AMBIENT segment (no dedicated submit). `ids` is
    // `Staging` (ReBAR device-local host-visible): the layer's bucket and expert-GEMV kernels
    // read it on the GPU, and the ONE remaining host readback — the small-m split path below —
    // is then a mapped memcpy after `sync_stream`, no one-shot copy submit and no fresh readback
    // allocation per layer.
    let logits = pooled(pool, be_, "moe_paged_logits", rows * n_expert * 4)?;
    let ids_key = pooled_usage(
        pool,
        be_,
        "moe_paged_ids",
        n_slots * 4,
        BufferUsage::Staging,
    )?;
    let wts = pooled(pool, be_, "moe_paged_wts", n_slots * 4)?;
    {
        let rc = rec.as_ref().expect("segment always Some between ops");
        let rxb = r(*router_x)?;
        let rw = r(*router)?;
        let rdt = graph.desc(*router).dtype;
        rc.op_part(Part::Router);
        if native_dense_supported(rdt) {
            rc.linear_native(rdt, rw, 0, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
        } else if matches!(rdt, infr_core::DType::F32) {
            rc.linear_f32(rw, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
        } else {
            rc.linear(rw, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
        }
        rc.op_part(Part::ExpertsGateUp);
        rc.moe_topk(
            pool[&logits].as_ref(),
            pool[&ids_key].as_ref(),
            pool[&wts].as_ref(),
            bias_buf,
            rows,
            n_expert,
            n_used,
            *scale,
            gating_u32,
            *norm_w,
            has_bias,
            *n_expert_groups,
            *n_expert_groups_used,
            hash_buf,
            false,
        )?;
    }

    let gate_buf = r(*gate_exps)?;
    let up_buf = r(*up_exps)?;
    let down_buf = r(*down_exps)?;
    let (gate_id, up_id, down_id) = (
        buffer_identity(gate_buf),
        buffer_identity(up_buf),
        buffer_identity(down_buf),
    );

    // ── Residency: pick the staging strategy (see the fn doc), ending with every needed expert
    // resident-at-execution and a frozen per-role LUT window in the session tape.
    let touch_all = rows * n_used >= 3 * n_expert;
    // Layer-LOCAL ids to stage; empty = residency already guaranteed (all-resident inline path).
    let mut stage_ids: Vec<u32> = Vec::new();
    // Whether this layer fills its experts no token has routed to (see below), and its roles'
    // tensors (a fused gate_up bank has no Up source).
    let mut fill = false;
    let roles: &[usize] = if *fused_gate_up {
        &[gate_id, down_id]
    } else {
        &[gate_id, up_id, down_id]
    };
    if touch_all {
        stage_ids = (0..n_expert as u32).collect();
    } else {
        let inline_ok = {
            let guard = be_.moe_pager().lock().unwrap();
            let sess = guard
                .as_ref()
                .expect("execute_static only reaches here when be_.moe_paged() is true");
            sess.all_resident(gate_id, n_expert)
                // Fused gate_up: `up_exps` is the SAME handle as `gate_exps` (never separately
                // read, per `Op::MoeFfn`'s doc) and the bank was registered once under
                // `Role::Gate` — there is no Up source to check or touch.
                && (*fused_gate_up || sess.all_resident(up_id, n_expert))
                && sess.all_resident(down_id, n_expert)
        };
        if inline_ok {
            let mut guard = be_.moe_pager().lock().unwrap();
            let sess = guard.as_mut().expect("checked above");
            sess.touch_all_hits(gate_id, n_expert)?;
            if !*fused_gate_up {
                sess.touch_all_hits(up_id, n_expert)?;
            }
            sess.touch_all_hits(down_id, n_expert)?;
        } else {
            // Fill the layer's other absent experts so that it becomes wholly resident and takes
            // the inline arm above — but only where every role's pool has a slot for every expert
            // registered in it: then a fill never evicts, now or later. With any pool short of
            // that, the layer stays on this arm as before, so a budget that cannot hold the model
            // never fills. What the background reader has ready (any layer's) is admitted HERE:
            // one recorded copy per expert from the reader's staging buffer, into the segment
            // `sync_stream` is about to submit and wait for, so the staging slots are free again
            // once that wait returns. The forward copies no bytes itself.
            {
                let mut guard = be_.moe_pager().lock().unwrap();
                let sess = guard.as_mut().expect("checked above");
                fill = sess.fills_layer(roles);
                if fill {
                    sess.stage_ready_fills(rec.as_ref().expect("segment always Some between ops"))?;
                }
            }
            // Split: the router's routing is host-unknown and some routed expert may be absent —
            // block once, read the ids off the mapped Staging buffer, stage exactly the routed
            // set into the fresh ambient segment (which then stays open for the layers after).
            sync_stream(be_, rec, ps)?;
            let mut id_bytes = vec![0u8; n_slots * 4];
            be_.download(pool[&ids_key].as_ref(), &mut id_bytes)
                .map_err(|e| be(e.to_string()))?;
            stage_ids = bytemuck::cast_slice(&id_bytes).to_vec();
        }
    }
    // WAR: order every arena read recorded so far (this layer's prior roles, or an earlier
    // layer's dispatch still in the ambient segment — a raw pointer deref, invisible to the buffer
    // hazard tracker) before this op's staging copies below, which may overwrite a slot that read
    // still targets. One call covers all three roles' copy loops (`stage_and_window` batches many
    // misses per role); harmless when `stage_ids` is empty (the inline all-resident path records
    // no copies at all).
    rec.as_ref()
        .expect("segment always Some between ops")
        .arena_stream_barrier();
    let gate_w = stage_and_window(be_, rec, ps, gate_id, &stage_ids, n_expert, touch_all)?;
    let up_w = if *fused_gate_up {
        gate_w // never dispatched (no Up GEMV on the fused shape) — placeholder
    } else {
        stage_and_window(be_, rec, ps, up_id, &stage_ids, n_expert, touch_all)?
    };
    let down_w = stage_and_window(be_, rec, ps, down_id, &stage_ids, n_expert, touch_all)?;
    if fill {
        // Ask the reader for this layer's absent experts, now that its routed ones are staged.
        // The reads run off this thread, and a later readback layer admits them — in this
        // forward or a later one.
        let mut guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_mut().expect("checked above");
        sess.request_fills(be_, roles)?;
    }
    // RAW: order every ring→arena copy this op just staged (gate/up/down, TRANSFER writes
    // invisible to the buffer hazard tracker) before the first dispatch below that reads the
    // arena by pointer — covers both the batched `matmul_mmq_experts_paged` arm and the small-m
    // `linear_native_id_multi_paged` arm, whichever this op takes.
    rec.as_ref()
        .expect("segment always Some between ops")
        .arena_stream_barrier();

    // ── BATCHED arm (rows > threshold, Scout's chunked prefill): the same GPU-resident
    // bucket count/scan/scatter → dp4a mmq expert-GEMM pipeline as the resident batched arm
    // (`lower_op`'s `Op::MoeFfn`), with the GEMMs reading the pager arena through the frozen
    // tape window (`matmul_mmq_experts_paged`) instead of a resident bank — recorded INLINE
    // into the ambient segment. Every ROUTED expert is resident-at-execution (the staging above
    // covers all `n_expert` on the touch-all path, or exactly the readback's routed set — up to
    // `n_expert` distinct simultaneously, which the pager budget floor in `seam::mod` guarantees
    // fits); buckets with count 0 never read the window. Gated on the exact dtype set that has
    // `_xpg` kernel builds (`infr_core::tensor::MOE_MMQ_PAGED_DTYPES` — the FULL
    // `MOE_MMQ_DTYPES` set, mirror checked by `moe_mmq_drift_test`) + activation + dp4a
    // support, with `moe.int8_experts` on, at widths the GEMMs' column tile divides
    // (`infr_core::tensor::moe_expert_gemm_widths_ok`); anything else stays on the id-GEMV arm
    // below, which is shape-general (the seam caps such a model's prefill chunk, as for the
    // resident arm).
    {
        let paged_mmq_ok = infr_core::tensor::moe_paged_mmq_ok;
        let act_ok = if *fused_gate_up {
            // Fused callers ship GeGLU (gemma-4 MoE / DiffusionGemma) or SwiGLU — same set the
            // resident fused arm accepts.
            matches!(act, Activation::Silu | Activation::Gelu)
        } else {
            matches!(act, Activation::Silu)
        };
        if rows > moe_small_m_threshold(be_)
            && be_.caps().i8_dot
            && be_.tuning().moe_int8_experts
            && act_ok
            && paged_mmq_ok(gdt)
            && paged_mmq_ok(udt)
            && paged_mmq_ok(ddt)
            && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne)
        {
            let n_pairs = n_slots;
            // The GEMM As stage reads up to 63 rows past a segment end — pad the packed row
            // dimension so the LAST expert's overread stays in-bounds (the resident arm's npad).
            let npad = n_pairs.div_ceil(64) * 64 + 64;
            let counts = pooled(pool, be_, "moe_pgb_counts", n_expert * 4)?;
            let offsets = pooled(pool, be_, "moe_pgb_offsets", n_expert * 4)?;
            let fill = pooled(pool, be_, "moe_pgb_fill", n_expert * 4)?;
            let bucket_rows = pooled(pool, be_, "moe_pgb_brows", n_pairs * 4)?;
            let bucket_wts = pooled(pool, be_, "moe_pgb_bwts", n_pairs * 4)?;
            let inv_pos = pooled(pool, be_, "moe_pgb_ipos", n_pairs * 4)?;
            let qa = pooled(pool, be_, "moe_pgb_qa", npad * ne)?;
            let qda = pooled(pool, be_, "moe_pgb_qda", npad * (ne / 32) * 2)?;
            let qsa = pooled(pool, be_, "moe_pgb_qsa", npad * (ne / 32) * 2)?;
            // Fused: `ge` holds the single wide [n_pairs, 2*nff] gate|up GEMM output (the
            // resident batched fused arm's shape); `ue` is unused/unallocated.
            let ge = pooled(pool, be_, "moe_pgb_ge", npad * gu_width * 4)?;
            let ue = if *fused_gate_up {
                None
            } else {
                Some(pooled(pool, be_, "moe_pgb_ue", npad * nff * 4)?)
            };
            let ae = pooled(pool, be_, "moe_pgb_ae", npad * nff * 4)?;
            let dqa = pooled(pool, be_, "moe_pgb_dqa", npad * nff)?;
            let dda = pooled(pool, be_, "moe_pgb_dda", npad * (nff / 32) * 2)?;
            let dsa = pooled(pool, be_, "moe_pgb_dsa", npad * (nff / 32) * 2)?;
            let ye = pooled(pool, be_, "moe_pgb_ye", npad * ne * 4)?;

            let rec2 = rec.as_ref().expect("segment always Some between ops");
            let xb = r(*x)?;
            rec2.zero(pool[&counts].as_ref(), n_expert);
            // Clear the scatter's `fill` counters here (independent of `counts`) so the parallel
            // clear overlaps the count/scan rather than riding the 1-lane serial scan.
            rec2.zero(pool[&fill].as_ref(), n_expert);
            rec2.moe_bucket_count(pool[&ids_key].as_ref(), pool[&counts].as_ref(), n_pairs);
            rec2.moe_bucket_scan(pool[&counts].as_ref(), pool[&offsets].as_ref(), n_expert);
            let dsb: Option<&dyn Buffer> = match down_scale {
                Some(ds) => Some(r(*ds)?),
                None => None,
            };
            rec2.moe_bucket_scatter(
                pool[&ids_key].as_ref(),
                pool[&wts].as_ref(),
                pool[&offsets].as_ref(),
                pool[&fill].as_ref(),
                pool[&bucket_rows].as_ref(),
                pool[&bucket_wts].as_ref(),
                pool[&inv_pos].as_ref(),
                dsb,
                n_pairs,
                n_used,
            );
            rec2.quant_q8_gather(
                xb,
                pool[&bucket_rows].as_ref(),
                pool[&qa].as_ref(),
                pool[&qda].as_ref(),
                pool[&qsa].as_ref(),
                n_pairs,
                ne,
            );
            {
                let guard = be_.moe_pager().lock().unwrap();
                let sess = guard.as_ref().expect("checked above");
                // Same `MOE_MMQ_SACT_DTYPES` split as the resident arm (gate/up can each
                // independently be any `paged_mmq_ok` member).
                let gate_needs_sact = infr_core::tensor::moe_mmq_needs_sact(gdt);
                rec2.matmul_mmq_experts_paged(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    gate_needs_sact.then(|| pool[&qsa].as_ref()),
                    sess.arena_addr(gate_id)?,
                    sess.slot_bytes(gate_id)? as u32,
                    sess.tape(),
                    gate_w as usize,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ge].as_ref(),
                    rows,
                    ne,
                    gu_width,
                    n_expert,
                    n_used,
                );
                if let Some(ue) = &ue {
                    // The up GEMM reads the same quantized activations and writes its own buffer —
                    // disjoint from the gate GEMM, no barrier needed (resident arm's pattern).
                    rec2.suppress_sync(true);
                    let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
                    rec2.matmul_mmq_experts_paged(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        up_needs_sact.then(|| pool[&qsa].as_ref()),
                        sess.arena_addr(up_id)?,
                        sess.slot_bytes(up_id)? as u32,
                        sess.tape(),
                        up_w as usize,
                        pool[&counts].as_ref(),
                        pool[&offsets].as_ref(),
                        pool[ue].as_ref(),
                        rows,
                        ne,
                        nff,
                        n_expert,
                        n_used,
                    );
                    rec2.suppress_sync(false);
                }
            }
            if *weight_before {
                rec2.moe_weight_scale(
                    pool[&ge].as_ref(),
                    pool[&bucket_wts].as_ref(),
                    n_pairs,
                    gu_width,
                );
                if let Some(ue) = &ue {
                    rec2.moe_weight_scale(
                        pool[ue].as_ref(),
                        pool[&bucket_wts].as_ref(),
                        n_pairs,
                        nff,
                    );
                }
            }
            match &ue {
                // Split: gate and up are separate [n_pairs, nff] buffers.
                Some(ue) => rec2.silu_mul(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    pool[&ae].as_ref(),
                    n_pairs * nff,
                    *swiglu_clamp,
                ),
                // Fused: `ge` already holds [n_pairs, 2*nff] (gate half first, up half second per
                // row) from the single wide GEMM above — the resident batched fused arm's shape.
                None => match act {
                    Activation::Silu => rec2.silu_mul_fused(
                        pool[&ge].as_ref(),
                        pool[&ae].as_ref(),
                        n_pairs,
                        nff,
                        *swiglu_clamp,
                    ),
                    Activation::Gelu => rec2.gelu_mul_fused(
                        pool[&ge].as_ref(),
                        pool[&ae].as_ref(),
                        n_pairs,
                        nff,
                        *swiglu_clamp,
                    ),
                    Activation::Sigmoid => unreachable!("act_ok gate above excludes Sigmoid"),
                },
            }
            rec2.op_part(Part::ExpertsDown);
            rec2.quant_q8(
                pool[&ae].as_ref(),
                pool[&dqa].as_ref(),
                pool[&dda].as_ref(),
                pool[&dsa].as_ref(),
                n_pairs,
                nff,
            );
            {
                let guard = be_.moe_pager().lock().unwrap();
                let sess = guard.as_ref().expect("checked above");
                let down_needs_sact = infr_core::tensor::moe_mmq_needs_sact(ddt);
                rec2.matmul_mmq_experts_paged(
                    ddt,
                    "expert_down",
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    down_needs_sact.then(|| pool[&dsa].as_ref()),
                    sess.arena_addr(down_id)?,
                    sess.slot_bytes(down_id)? as u32,
                    sess.tape(),
                    down_w as usize,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ye].as_ref(),
                    rows,
                    nff,
                    ne,
                    n_expert,
                    n_used,
                );
            }
            rec2.moe_scatter_reduce(
                pool[&ye].as_ref(),
                pool[&bucket_wts].as_ref(),
                pool[&inv_pos].as_ref(),
                r(*dst)?,
                rows,
                ne,
                n_used,
                *weight_before,
            );
            return Ok(()); // recorded inline — the ambient segment stays open
        }
    }

    // ── Small-m id-GEMV arm: the paged expert GEMVs (arena + frozen tape window, LOCAL ids)
    // through the rest of this MoeFfn's math — activation, down-projection, weighted accumulate —
    // exactly mirroring the non-paged small-m arm (including its fused-gate_up shape: one
    // double-width GEMV into a gate|up buffer, split by the fused activation kernel). Recorded
    // inline into the ambient segment like the batched arm above.
    let gbuf = pooled(pool, be_, "moe_paged_g", n_slots * gu_width * 4)?;
    let ubuf = if *fused_gate_up {
        None
    } else {
        Some(pooled(pool, be_, "moe_paged_u", n_slots * nff * 4)?)
    };
    let abuf = pooled(pool, be_, "moe_paged_a", n_slots * nff * 4)?;
    let ybuf = pooled(pool, be_, "moe_paged_y", n_slots * ne * 4)?;
    let n_act = n_slots * nff;
    let rec2 = rec.as_ref().expect("segment always Some between ops");
    let xb = r(*x)?;
    {
        let guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_ref().expect("checked above");
        rec2.linear_native_id_multi_paged(
            gdt,
            sess.arena_addr(gate_id)?,
            sess.slot_bytes(gate_id)? as u32,
            sess.tape(),
            pool[&ids_key].as_ref(),
            n_used,
            gate_w as usize,
            xb,
            false,
            pool[&gbuf].as_ref(),
            ne,
            gu_width,
            rows,
        );
        if let Some(ubuf) = &ubuf {
            rec2.linear_native_id_multi_paged(
                udt,
                sess.arena_addr(up_id)?,
                sess.slot_bytes(up_id)? as u32,
                sess.tape(),
                pool[&ids_key].as_ref(),
                n_used,
                up_w as usize,
                xb,
                false,
                pool[ubuf].as_ref(),
                ne,
                nff,
                rows,
            );
        }
    }
    if *weight_before {
        rec2.moe_weight_scale(pool[&gbuf].as_ref(), pool[&wts].as_ref(), n_slots, gu_width);
        if let Some(ubuf) = &ubuf {
            rec2.moe_weight_scale(pool[ubuf].as_ref(), pool[&wts].as_ref(), n_slots, nff);
        }
    }
    match &ubuf {
        Some(ubuf) => match act {
            Activation::Silu => rec2.silu_mul(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                *swiglu_clamp,
            ),
            Activation::Sigmoid => rec2.mul_sigmoid(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                0,
                0,
                0,
            ),
            Activation::Gelu => rec2.gelu_mul_off(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                nff,
                0,
                nff,
                0,
                pool[&abuf].as_ref(),
                n_act,
            ),
        },
        // Fused: `gbuf` is [n_slots, 2*nff] gate|up rows; the fused activation kernels split it
        // (gate half first, up half second per row — `Op::GatedActFused`'s convention), exactly
        // like the resident small-m fused arm.
        None => match act {
            Activation::Silu => rec2.silu_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                *swiglu_clamp,
            ),
            Activation::Gelu => rec2.gelu_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                *swiglu_clamp,
            ),
            Activation::Sigmoid => {
                return Err(be(
                    "vulkan adapter: fused_gate_up paged MoeFfn Sigmoid unsupported",
                ))
            }
        },
    }
    {
        let guard = be_.moe_pager().lock().unwrap();
        let sess = guard.as_ref().expect("checked above");
        rec2.op_part(Part::ExpertsDown);
        rec2.linear_native_id_multi_paged(
            ddt,
            sess.arena_addr(down_id)?,
            sess.slot_bytes(down_id)? as u32,
            sess.tape(),
            pool[&ids_key].as_ref(),
            n_used,
            down_w as usize,
            pool[&abuf].as_ref(),
            true,
            pool[&ybuf].as_ref(),
            nff,
            ne,
            rows,
        );
    }
    let dstb = r(*dst)?;
    rec2.zero(dstb, rows * ne);
    match down_scale {
        Some(ds) => rec2.moe_accumulate_scaled(
            pool[&ybuf].as_ref(),
            pool[&wts].as_ref(),
            // `down_scale[expert_id]` indexes by the LOCAL id (the layer's own [n_expert] scale
            // array) — the same local-ids buffer the windowed GEMVs read.
            pool[&ids_key].as_ref(),
            r(*ds)?,
            dstb,
            ne,
            n_used,
            rows,
        ),
        None => rec2.moe_accumulate(
            pool[&ybuf].as_ref(),
            pool[&wts].as_ref(),
            dstb,
            ne,
            n_used,
            rows,
            *weight_before,
        ),
    }
    Ok(()) // recorded inline — the ambient segment stays open
}
