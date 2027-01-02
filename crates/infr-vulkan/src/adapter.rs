//! Vulkan adapter for the agnostic `infr_core::Backend` seam: lower a `Graph` of composite ops onto
//! the existing fused Recorder kernels, recorded into one command buffer. Mirrors the CPU
//! interpreter (`infr-llama::seam`) op-for-op, but executes on the GPU — so the SAME model
//! `Graph` runs on either backend. Built incrementally; ops not yet mapped return an error.

use crate::linear::native_dense_supported;
use crate::op_tap::ForwardTap;
use crate::recorder::{FLASH_KV_TILE, NONFA_KV_TILE, Recorder, STORAGE_OFFSET_ALIGN};
use crate::segmenter::{InFlight, SegmentLimits, decode_recording_limits, forward_limits};
use crate::{VulkanBackend, be};
use infr_core::backend::{Bindings, Buffer, BufferUsage, Plan};
use infr_core::error::{Error, Result};
use infr_core::graph::{Activation, AttnMask, Graph, Op, TensorKind};
use infr_core::precision::Part;
use infr_core::shutdown::shutdown_requested;
use infr_core::{Backend, TensorId};
use std::collections::HashMap;
use std::sync::Mutex;

use crate::recorder::RecordedCmd;

mod arena_scratch;
pub use arena_scratch::{FixtureExtraScratch, builtin_fixture_ids, collect_fixture_extra_scratch};
mod bindings;
mod choose;
mod eligibility;
mod exec;
mod exl3_linear;
mod linear_route;
mod lower;
pub use lower::attention_mla::mla_three_step_static_ok;
mod moe_fields;
pub use moe_fields::check_multi_device_fields;
mod paged_handoff;
mod paged_moe;
mod paged_stream;
mod replay;
mod tap_fusions;
#[cfg(test)]
#[path = "adapter/adapter_tests.rs"]
mod tests;

use crate::telemetry::PagedHandoffEvent;
use choose::*;
pub use choose::{
    ATTN_MAX_CHUNKS, ATTN_MROWS_CHUNK, ATTN_PARTIAL_MAX_CHUNK, ATTN_SPLIT, SPLIT_K_END_ROWS,
    mrow_int8_prefill_dtypes,
};
use eligibility::*;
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
use paged_handoff::*;
use paged_moe::*;
use paged_stream::*;
use replay::*;
use tap_fusions::TapFusions;

/// Vulkan-specific compiled plan. Carries the cloned graph (like the old `GraphPlan`) plus, for an
/// eligible single-token decode graph, a lazily-built record-once replay (see [`DecodeReplay`]). An
/// ineligible graph (prefill batch, MLA, attention with sinks/bias/comp, dequant-prepass or
/// decoupled-Q8 KV, f32 in-place Rope, …) re-records every `execute` — the unchanged static path.
pub struct VkDecodePlan {
    pub graph: Graph,
    /// True iff the graph is a single-token decode the params-driven `_dyn` kernels can replay
    /// (see [`decode_eligible`]). Computed once at compile time.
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
    /// The KV cache whose [`crate::pacing::PaceCell`] this decode's pace is kept with: the first
    /// one an attention reads.
    paced_cache: Option<TensorId>,
    /// Every tensor the recording took from `bindings`, with the buffer it was bound to then. The
    /// recorded descriptors still point at those buffers, so a replay with any of them rebound is
    /// not replayed: the recording is dropped and rebuilt against the new bindings.
    bound: Vec<(TensorId, BoundId)>,
    /// The dense streaming session's placement epoch the recording's streamed weight addresses were
    /// read at ([`StreamedSlots::epoch`]); `None` when no weight streams. A replay checks it first
    /// (see [`current_replay`]).
    epoch: Option<u64>,
    /// The `WeightAliases::revision` this recording resolved its expert banks at. An alias install
    /// after it replaced a buffer its descriptors baked, so the tape is replayable only while the
    /// map still admits this revision (see `replays`); `0` for every run that never promotes a layer.
    aliases_rev: u64,
    /// The decode attention group decisions the tape was recorded with (the lowering call inside
    /// the recorder's `attn_decode_replay_kernel` records them), so `execute` can record the tape
    /// again when the live depth moves a layer into another band of
    /// `attn_split.decode_gqa_heads`'s ladder.
    gqa: Vec<crate::kernels::DecodeGqa>,
    /// The decode dispatch cap (`VulkanBackend::decode_submit_cap`) this recording was cut under
    /// (`0` = unlimited). When `observe_forward` tightens the live cap below it (including arming
    /// from `0` to non-zero), the tape is dropped and re-recorded at the tighter segmentation.
    submit_cap: usize,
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
    moe_fields::check_moe_fields(be_, graph)?;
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

/// Read the first `count` `i32` elements from a `positions` buffer. Uses the mapped pointer
/// directly for host-visible `Staging` buffers (zero submit/sync); falls back to `download`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_i32_prefix(be_: &VulkanBackend, buf: &dyn Buffer, count: usize) -> Result<Vec<i32>> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let bytes = count
        .checked_mul(4)
        .ok_or_else(|| be("vulkan adapter: position count overflows byte length"))?;
    if buf.len_bytes() < bytes {
        return Err(be(format!(
            "vulkan adapter: the positions buffer holds {} bytes, fewer than the {bytes} of \
             {count} positions",
            buf.len_bytes()
        )));
    }
    let mut raw = vec![0u8; bytes];
    if let Some(vb) = buf.as_any().downcast_ref::<crate::VkBuffer>()
        && let Some(ptr) = vb.mapped_ptr()
    {
        // A wait that failed may have left its submission running (see `gpu_wait`).
        be_.shared.live()?;
        // SAFETY: `ptr` is the persistent mapping of `vb`, borrowed here, and the check above
        // holds it to `bytes` bytes. No submission still running writes them: every forward,
        // replay and chain waits for its own before it returns, and `live` above refuses
        // once a wait has failed.
        unsafe { std::ptr::copy_nonoverlapping(ptr as *const u8, raw.as_mut_ptr(), bytes) };
    } else {
        be_.download(buf, &mut raw)?;
    }
    Ok(raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect())
}

/// Read `positions[0]` for the record-once decode. The runner writes the position into a host-visible
/// (CpuToGpu) `Staging` buffer via a mapped memcpy each token and no GPU op writes it, so read it
/// straight from the mapping — zero submit/sync. (The generic `download` on a CpuToGpu buffer would
/// allocate a staging buffer + one_shot copy + `queue_wait_idle` EVERY token; on the hot decode loop
/// that per-token full sync is the dominant residual cost.) Falls back to `download` if unmapped.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_pos0(be_: &VulkanBackend, buf: &dyn Buffer) -> Result<u32> {
    let vals = read_i32_prefix(be_, buf, 1)?;
    Ok(vals[0] as u32)
}

/// Read `[0..rows]` from a `positions` buffer and extract its constant non-negative row stride.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn read_rope_pos(be_: &VulkanBackend, buf: &dyn Buffer, rows: usize) -> Result<StaticRopePos> {
    if rows <= 1 {
        return Ok(StaticRopePos {
            base: read_pos0(be_, buf)? as usize,
            step: 1,
        });
    }
    let vals = read_i32_prefix(be_, buf, rows)?;
    let step_i64 = i64::from(vals[1]) - i64::from(vals[0]);
    let Ok(step_u32) = u32::try_from(step_i64) else {
        return Err(be(format!(
            "vulkan adapter: negative or oversized Op::Rope position step {step_i64}"
        )));
    };
    for (r, w) in vals.windows(2).enumerate().skip(1) {
        let diff = i64::from(w[1]) - i64::from(w[0]);
        if diff != step_i64 {
            return Err(be(format!(
                "vulkan adapter: non-uniform Op::Rope positions at row {} (step {diff} != \
                 {step_i64})",
                r + 1
            )));
        }
    }
    Ok(StaticRopePos {
        base: vals[0] as u32 as usize,
        step: step_u32 as usize,
    })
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
            Op::MsaAttention {
                k_cache,
                v_cache,
                n_kv,
                head_dim,
                ..
            } => {
                let row = (*n_kv as usize * *head_dim as usize).max(1);
                let k = graph.desc(*k_cache).numel() / row;
                let v = graph.desc(*v_cache).numel() / row;
                Some(k.min(v))
            }
            Op::MsaIndexer {
                k_cache, head_dim, ..
            } => {
                let row = (*head_dim as usize).max(1);
                Some(graph.desc(*k_cache).numel() / row)
            }
            Op::LightningIndexer {
                k_cache,
                head_dim,
                block_ratio,
                ..
            }
            | Op::LightningIndexerCand {
                k_cache,
                head_dim,
                block_ratio,
                ..
            } => {
                let row = (*head_dim as usize).max(1);
                let cap_rows = graph.desc(*k_cache).numel() / row;
                Some(cap_rows.saturating_mul((*block_ratio as usize).max(1)))
            }
            Op::IndexPoolSelect { kv_len, .. } => Some(*kv_len as usize),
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
    /// A plain backend buffer: the `vk::Buffer` handle, the byte offset of the bound range and
    /// its length, so that a handle that comes back shorter is another buffer.
    Vk(ash::vk::Buffer, usize, usize),
    /// Any other `Buffer` (a multi-GPU wrapper), by object address — no downcast error is built
    /// per token. Address reuse after a free can hide a rebinding, never invent one. Only a
    /// tensor no op touches can have one: a recording is refused any other.
    Other(usize),
}

fn bound_id(b: &dyn Buffer) -> BoundId {
    match b.as_any().downcast_ref::<crate::VkBuffer>() {
        Some(v) => BoundId::Vk(v.buffer, v.sub_offset, v.size),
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

/// Byte size of one element of a dense dtype; refuses block-quantised and other non-dense
/// dtypes whose element offsets do not map linearly to bytes.
fn dense_elem_bytes(op_name: &str, dtype: infr_core::DType) -> Result<usize> {
    dtype.dense_bytes(1).ok_or_else(|| {
        be(format!(
            "vulkan adapter: {op_name} requires a dense dtype, got {dtype:?}"
        ))
    })
}

/// Byte size of one `Internal` activation tensor, with the leading (row) dim padded to a multiple
/// of 64 so the prefill GEMM / flash kernels — which write `ceil(rows/64)*64` output rows — write
/// directly into the buffer.
fn alloc_scratch_bytes(desc: &infr_core::tensor::TensorDesc) -> Result<usize> {
    let numel = desc.numel();
    let padded = match desc.shape.first() {
        Some(&rows) if rows > 0 => rows.div_ceil(64) * 64 * (numel / rows),
        _ => numel,
    };
    let bytes = desc
        .dtype
        .dense_bytes(padded)
        .ok_or_else(|| be("vulkan adapter: internal tensor must be a dense dtype"))?;
    Ok(bytes.max(4))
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
            idx.push(i);
            sizes.push(alloc_scratch_bytes(&decl.desc)?);
        }
    }
    let bufs = be_.alloc_zeroed_batch(&sizes, BufferUsage::Activations)?;
    for (i, buf) in idx.into_iter().zip(bufs) {
        scratch[i] = Some(buf);
    }
    Ok(scratch)
}

/// Open the op at `op_idx` in the precision log; a producer that writes the KV cache itself (a
/// fused RoPE, norm, MLA key row or indexer key row) is filed as the `WriteKv` it absorbed, which
/// the graph still holds and an emulated reference must find: its dispatch rounds the cache's rows
/// to f16 as that store would.
fn precision_begin(
    log: &crate::precision::PrecisionLog,
    graph: &Graph,
    op_idx: usize,
    fused_kv_write: &HashMap<usize, infr_core::fusion::KvWrite>,
    fused_mla_kv: &HashMap<usize, infr_core::fusion::MlaKvNormRope>,
    fused_indexer_kv: &HashMap<usize, infr_core::fusion::IndexerKvWrite>,
) {
    let filed = fused_kv_write
        .get(&op_idx)
        .map(|kv| kv.write_op(op_idx))
        .or_else(|| fused_mla_kv.get(&op_idx).map(|kv| kv.write_op(op_idx)))
        .or_else(|| fused_indexer_kv.get(&op_idx).map(|kv| kv.write_op(op_idx)))
        .unwrap_or(op_idx);
    log.begin_op(graph, filed, &graph.ops[filed]);
}

/// Key indexing one buffer in [`ScratchPool`]: either a pre-planned sub-view inside the forward's
/// activation arena or an on-demand fallback allocation keyed by `(tag, bytes)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(in crate::adapter) enum ScratchKey {
    Arena(usize),
    Pool((&'static str, usize)),
}

/// Per-execute transient-scratch pool: serves pre-planned sub-views from the activation arena
/// when `(op_idx, tag, aligned_bytes)` was planned, and otherwise reuses on-demand allocations by
/// `(tag, bytes)`. Layers are serialized by dataflow and the recorder's hazard tracking turns each
/// rewrite into an ordinary WAR/WAW barrier, so per-tag reuse is safe — and it cuts the held
/// transient VRAM from O(n_layer) to O(1) buffers per tag.
pub(in crate::adapter) struct ScratchPool {
    fallback: HashMap<(&'static str, usize), Box<dyn Buffer>>,
    /// Padded GEMM destinations by size (see [`ScratchPool::take_padded`]); `None` while one is
    /// taken out.
    padded: HashMap<usize, Option<Box<dyn Buffer>>>,
    arena_slots: Vec<Box<dyn Buffer>>,
    planned: HashMap<(usize, &'static str, usize), usize>,
    current_op: usize,
    #[cfg(test)]
    arena_hits: usize,
}

impl ScratchPool {
    /// Create a pool with no planned arena slots (every allocation goes to `fallback`).
    pub(in crate::adapter) fn unplanned() -> Self {
        Self {
            fallback: HashMap::new(),
            padded: HashMap::new(),
            arena_slots: Vec::new(),
            planned: HashMap::new(),
            current_op: 0,
            #[cfg(test)]
            arena_hits: 0,
        }
    }

    /// Create a pool backed by materialized arena sub-views and a `(op_idx, tag, aligned_bytes)`
    /// lookup table into `arena_slots`.
    pub(in crate::adapter) fn with_arena(
        arena_slots: Vec<Box<dyn Buffer>>,
        planned: HashMap<(usize, &'static str, usize), usize>,
    ) -> Self {
        Self {
            fallback: HashMap::new(),
            padded: HashMap::new(),
            arena_slots,
            planned,
            current_op: 0,
            #[cfg(test)]
            arena_hits: 0,
        }
    }

    /// Record which graph op index is currently being lowered so [`pooled`] can match planned
    /// arena entries for this op.
    pub(in crate::adapter) fn set_op(&mut self, op_idx: usize) {
        self.current_op = op_idx;
    }

    /// Drain all owned buffers (fallback allocations, padded destinations and arena sub-views)
    /// into `transient` so they outlive submitted segments until fences complete.
    pub(in crate::adapter) fn drain_into(self, transient: &mut Vec<Box<dyn Buffer>>) {
        transient.extend(self.fallback.into_values());
        transient.extend(self.padded.into_values().flatten());
        transient.extend(self.arena_slots);
    }

    /// Take out the padded GEMM destination of `bytes`, from `alloc` on first use; hand it back
    /// with [`put_padded`](Self::put_padded). Asking again while it is out is refused: one buffer
    /// cannot hold two results. It is never planned in the arena, so it stays one buffer across
    /// ops, from a GEMM's write to the copy back.
    pub(in crate::adapter) fn take_padded<F>(
        &mut self,
        bytes: usize,
        alloc: F,
    ) -> Result<Box<dyn Buffer>>
    where
        F: FnOnce(usize) -> Result<Box<dyn Buffer>>,
    {
        if let Some(slot) = self.padded.get_mut(&bytes) {
            return slot
                .take()
                .ok_or_else(|| be("vulkan adapter: the padded GEMM destination is already taken"));
        }
        let buf = alloc(bytes)?;
        self.padded.insert(bytes, None);
        Ok(buf)
    }

    /// Return a buffer from [`take_padded`](Self::take_padded) for the next op to reuse.
    pub(in crate::adapter) fn put_padded(&mut self, bytes: usize, buf: Box<dyn Buffer>) {
        self.padded.insert(bytes, Some(buf));
    }

    /// Allocate or reuse a buffer in `fallback` with an explicit `usage`, bypassing `planned`
    /// (used for host-visible staging scratch that must stay outside the device-local arena).
    pub(in crate::adapter) fn fallback_usage(
        &mut self,
        be_: &VulkanBackend,
        tag: &'static str,
        bytes: usize,
        usage: BufferUsage,
    ) -> Result<ScratchKey> {
        let key = (tag, bytes.max(4));
        if let std::collections::hash_map::Entry::Vacant(e) = self.fallback.entry(key) {
            e.insert(be_.alloc_uninit(key.1, usage)?);
        }
        Ok(ScratchKey::Pool(key))
    }

    /// Core lookup/allocation shared by [`pooled`] and CPU unit tests.
    pub(in crate::adapter) fn get_or_alloc_with<F>(
        &mut self,
        tag: &'static str,
        bytes: usize,
        alloc: F,
    ) -> Result<ScratchKey>
    where
        F: FnOnce(usize) -> Result<Box<dyn Buffer>>,
    {
        let min_bytes = bytes.max(4);
        let aligned = min_bytes.next_multiple_of(4);
        if let Some(&slot_idx) = self.planned.get(&(self.current_op, tag, aligned)) {
            #[cfg(test)]
            {
                self.arena_hits += 1;
            }
            return Ok(ScratchKey::Arena(slot_idx));
        }
        let key = (tag, min_bytes);
        if let std::collections::hash_map::Entry::Vacant(e) = self.fallback.entry(key) {
            e.insert(alloc(key.1)?);
        }
        Ok(ScratchKey::Pool(key))
    }

    #[cfg(test)]
    pub(in crate::adapter) fn arena_slot(&self, idx: usize) -> Option<&dyn Buffer> {
        self.arena_slots.get(idx).map(Box::as_ref)
    }

    #[cfg(test)]
    pub(in crate::adapter) fn arena_hits(&self) -> usize {
        self.arena_hits
    }

    #[cfg(test)]
    pub(in crate::adapter) fn fallback_len(&self) -> usize {
        self.fallback.len()
    }
}

impl std::ops::Index<&ScratchKey> for ScratchPool {
    type Output = Box<dyn Buffer>;

    fn index(&self, key: &ScratchKey) -> &Self::Output {
        match key {
            ScratchKey::Arena(slot) => &self.arena_slots[*slot],
            ScratchKey::Pool(k) => &self.fallback[k],
        }
    }
}

/// Get-or-alloc the pool buffer for `(tag, bytes)`; returns the key so callers can hold several
/// pool buffers at once via immutable indexing (`pool[&k].as_ref()`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn pooled(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    tag: &'static str,
    bytes: usize,
) -> Result<ScratchKey> {
    // alloc_uninit: every pooled buffer is fully written before read within each op.
    pool.get_or_alloc_with(tag, bytes, |n| {
        be_.alloc_uninit(n, BufferUsage::Activations)
    })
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

/// Weight-dtype predicate for the shared `Linear→Softcap` epilogue fusion (see
/// [`infr_core::fusion::plan_fusions`]): the native quant formats whose `native_gemm_warp` n128
/// A_GLOBAL tile carries a `-DSOFTCAP` build (the opt-in ternary Q2_0/PQ2_0 tiles have none). A
/// route without that build (float weights, the wide/direct/split-K/BM16/BM32 tiles, a non-warp
/// fallback) keeps the pair split.
fn softcap_weight_ok(dt: infr_core::DType) -> bool {
    !matches!(dt, infr_core::DType::Q2_0 | infr_core::DType::Pq2_0)
        && crate::kernels::native_gemm_warp_n128_ag_kernel_name(dt).is_some()
}
static SOFTCAP_WEIGHT_OK: fn(infr_core::DType) -> bool = softcap_weight_ok;

/// This adapter's [`FusionCfg`](infr_core::fusion::FusionCfg): the `Linear→Add` residual fusion
/// (`INFR_FUSE_ADD=0` hatch), the `Linear→Softcap` epilogue fusion (`INFR_FUSE_SOFTCAP=0` hatch)
/// and the `Rope/QkNormRope→WriteKv` KV-write fusion. The adapter hands it to `plan_fusions`,
/// which returns the fused op indices and the absorbed ops to skip.
fn fusion_cfg(be_: &VulkanBackend) -> infr_core::fusion::FusionCfg<'static> {
    fusion_cfg_for(be_.caps(), &be_.cfg().kernels.vulkan)
}

fn fusion_cfg_for(
    caps: &infr_core::backend::Capabilities,
    vk: &infr_core::config::VulkanCfg,
) -> infr_core::fusion::FusionCfg<'static> {
    infr_core::fusion::FusionCfg {
        linear_add: Some(infr_core::fusion::LinearAddCfg {
            weight_ok: if caps.f16 {
                &LINEAR_ADD_WEIGHT_OK
            } else {
                &LINEAR_ADD_WEIGHT_OK_NO_F16
            },
            // `INFR_FUSE_ADD` (config `kernels.vulkan.fuse_add`): off, the fold is
            // off. Prefill `m > 1` pairs fuse where the selected route has a residual epilogue
            // (multi-row GEMVs and the dense mmq / fma prefill GEMMs); a route without one
            // keeps the pair unfused in the lowering.
            enabled: vk.fuse_add,
            allow_prefill: true,
        }),
        kv_write: Some(infr_core::fusion::KvWriteMode::Full),
        add_rms_norm: true,
        moe_add: true,
        shared_expert_add: true,
        rmsnorm_act_quant: true,
        mla_indexer: infr_core::fusion::MlaIndexerFolds {
            mla_kv: true,
            indexer_kv: true,
            rope_gain: true,
            indexer_mask: true,
        },
        softcap: Some(infr_core::fusion::SoftcapCfg {
            weight_ok: &SOFTCAP_WEIGHT_OK,
            // `INFR_FUSE_SOFTCAP` (config `kernels.vulkan.fuse_softcap`): off, the fold is off.
            enabled: vk.fuse_softcap,
        }),
    }
}

/// Static per-row RoPE positions `(base, step)` read from a `(positions, rows)` slice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct StaticRopePos {
    base: usize,
    step: usize,
}

/// How pos-dependent ops (`QkNormRope`, `WriteKv`, `Attention`) are lowered:
/// - `Static`: the classic per-execute recording — the pos is a push constant (read from the
///   `positions` tensor up front into `rope_pos`), the graph's baked `pos`/`kv_len` drive the rest.
/// - `Dynamic`: the record-once path — the `_dyn` kernels read pos/kv_len from the `params` SSBO, so
///   the SAME recording replays across tokens. Taken for a [`decode_eligible`] graph, and by
///   `execute_static` for a graph only the configuration keeps off the replay
///   ([`graph_decode_refusal`] is `None`), so its decode has the replay's bits.
enum RopeMode<'a> {
    Static(&'a HashMap<(u32, u32), StaticRopePos>),
    Dynamic(&'a dyn Buffer),
}

/// Backing [`ScratchKey`]s held by an [`MmvMemo`]: either `quant_q8`'s 3-to-5 int8 activation
/// buffers (`mmv_*`, `mmvr_*`, `mmq_*`) or `native_warp_gemm`'s pre-cast f16 activation buffer
/// (`lin_a16`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::adapter) enum MemoScratch {
    Q8 {
        qa: ScratchKey,
        dact: ScratchKey,
        sact: ScratchKey,
        lo: Option<(ScratchKey, ScratchKey)>,
    },
    F16 {
        a16: ScratchKey,
        srow: Option<ScratchKey>,
    },
    Srow(ScratchKey),
}

/// Pre-converted activation memo: records which activation tensor and shape `(tid, m, in_f, tag)`
/// was converted (`quant_q8` or `store_f16`) AND the exact [`ScratchKey`]s that hold those
/// buffers.
///
/// Checking both the activation identity and every resolved [`ScratchKey`] guarantees a consumer
/// reuses converted activations only when it resolves the exact same backing buffers the producer
/// wrote (same `Arena(slot)` interval or same persistent `Pool(k)` fallback). Any divergence
/// between producer and consumer forces re-conversion instead of reading uninitialized memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::adapter) struct MmvMemo {
    pub(in crate::adapter) tid: TensorId,
    pub(in crate::adapter) m: usize,
    pub(in crate::adapter) in_f: usize,
    pub(in crate::adapter) tag: &'static str,
    pub(in crate::adapter) scratch: MemoScratch,
}

impl MmvMemo {
    /// Construct a memo for a standard 3-buffer [`Q8Act`] (`qa`, `dact`, `sact`).
    pub(in crate::adapter) fn q8(
        tid: TensorId,
        m: usize,
        in_f: usize,
        tag: &'static str,
        act: &Q8Act,
    ) -> Self {
        Self {
            tid,
            m,
            in_f,
            tag,
            scratch: MemoScratch::Q8 {
                qa: act.qa,
                dact: act.dact,
                sact: act.sact,
                lo: None,
            },
        }
    }

    /// Construct a memo for the plain or two-code `mmq` buffers of `nc_gemm` and of an untiled int8
    /// `Linear` (`mmv_mrow.untiled_int8`).
    #[expect(
        clippy::too_many_arguments,
        reason = "activation identity plus its 3-to-5 resolved scratch keys"
    )]
    pub(in crate::adapter) fn mmq(
        tid: TensorId,
        m: usize,
        in_f: usize,
        tag: &'static str,
        qa: ScratchKey,
        dact: ScratchKey,
        sact: ScratchKey,
        lo: Option<(ScratchKey, ScratchKey)>,
    ) -> Self {
        Self {
            tid,
            m,
            in_f,
            tag,
            scratch: MemoScratch::Q8 { qa, dact, sact, lo },
        }
    }

    /// Construct a memo for `native_warp_gemm`'s pre-cast f16 activation buffer (`lin_a16`),
    /// with its optional per-row power-of-two scale buffer (`lin_a16_srow`) when
    /// `gemm.act_scale = row`.
    pub(in crate::adapter) fn f16(
        tid: TensorId,
        m: usize,
        in_f: usize,
        a16: ScratchKey,
        srow: Option<ScratchKey>,
    ) -> Self {
        Self {
            tid,
            m,
            in_f,
            tag: if srow.is_some() {
                "lin_a16_row"
            } else {
                "lin_a16"
            },
            scratch: MemoScratch::F16 { a16, srow },
        }
    }

    /// Construct a memo for `row_scale_f16`'s per-row power-of-two scale buffer (`lin_srow`),
    /// shared across consecutive staged cooperative-matrix Linears reading the same activation.
    pub(in crate::adapter) fn srow(tid: TensorId, m: usize, in_f: usize, srow: ScratchKey) -> Self {
        Self {
            tid,
            m,
            in_f,
            tag: "lin_srow",
            scratch: MemoScratch::Srow(srow),
        }
    }

    /// Whether `prev` matches `current` in both activation identity and every resolved
    /// [`ScratchKey`].
    pub(in crate::adapter) fn can_reuse(prev: Option<Self>, current: Self) -> bool {
        prev == Some(current)
    }
}

/// Residual addition absorbed into a producer's epilogue (`dst = residual + value`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) struct FusedMoeAdd {
    pub(in crate::adapter) residual: TensorId,
    /// The absorbed `Add`'s final output tensor.
    pub(in crate::adapter) dst: TensorId,
    /// `true` when the MoE output was operand `a` (`val + residual`); `false` when it was operand
    /// `b` (`residual + val`). Preserves the `Op::Add` operand order in the epilogue.
    pub(in crate::adapter) dst_is_a: bool,
}

/// Build a [`FusedMoeAdd`] map from a shared plan's `(residual, dst)` entries and operand order.
fn fused_add_map(
    entries: &HashMap<usize, (TensorId, TensorId)>,
    dst_is_a: &std::collections::HashSet<usize>,
) -> HashMap<usize, FusedMoeAdd> {
    entries
        .iter()
        .map(|(&i, &(residual, dst))| {
            (
                i,
                FusedMoeAdd {
                    residual,
                    dst,
                    dst_is_a: dst_is_a.contains(&i),
                },
            )
        })
        .collect()
}

/// Build the adapter's [`FusedMoeAdd`] map from the shared plan's `moe_add` fields.
pub(in crate::adapter) fn fused_moe_add_map(
    plan: &infr_core::fusion::FusionPlan,
) -> HashMap<usize, FusedMoeAdd> {
    fused_add_map(&plan.moe_add, &plan.moe_add_dst_is_a)
}

/// Build the adapter's [`FusedMoeAdd`] map from the shared plan's `shared_expert_add` fields.
pub(in crate::adapter) fn fused_shared_expert_add_map(
    plan: &infr_core::fusion::FusionPlan,
) -> HashMap<usize, FusedMoeAdd> {
    fused_add_map(&plan.shared_expert_add, &plan.shared_expert_add_dst_is_a)
}

/// What one `lower_op` call works on besides the op itself: the arms share it.
struct LowerCtx<'a, 'r> {
    be_: &'a VulkanBackend,
    graph: &'a Graph,
    /// Precomputed EXL3 rotation folds for this forward/recording.
    folds: &'a exl3_linear::Exl3Folds,
    op_idx: usize,
    rec: &'a Recorder<'r>,
    scratch: &'a [Option<Box<dyn Buffer>>],
    bindings: &'a Bindings<'a>,
    fused_kv_write: &'a HashMap<usize, infr_core::fusion::KvWrite>,
    fused_add: &'a HashMap<usize, (TensorId, TensorId)>,
    /// `Add` op indices fused with their following `RmsNorm` (`Op::Add + Op::RmsNorm`).
    fused_add_rms_norm: &'a HashMap<usize, usize>,
    /// `RmsNorm` op indices fused with their following in-place `ActQuant`.
    fused_rmsnorm_act_quant: &'a HashMap<usize, usize>,
    /// `Linear` op indices with an absorbed in-place `Op::Softcap` (`(softcap dst, cap)`).
    fused_softcap: &'a HashMap<usize, (TensorId, f32)>,
    /// `MoeFfn` op indices fused with their following residual `Add`.
    fused_moe_add: &'a HashMap<usize, FusedMoeAdd>,
    /// `MoeSharedExpertAdd` op indices fused with their following residual `Add`.
    fused_shared_expert_add: &'a HashMap<usize, FusedMoeAdd>,
    /// Fused DeepSeek MLA/indexer chains (see [`infr_core::fusion::MlaIndexerFolds`]).
    fused_mla_kv: &'a HashMap<usize, infr_core::fusion::MlaKvNormRope>,
    fused_indexer_kv: &'a HashMap<usize, infr_core::fusion::IndexerKvWrite>,
    fused_rope_gain: &'a HashMap<usize, usize>,
    fused_indexer_mask: &'a HashMap<usize, usize>,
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
    /// Pre-converted activation memo: `Some` when a pooled scratch buffer already holds the
    /// converted `x` for `(x, m, in_f, tag)` — `quant_q8(x)` in `{mmvr,mmv,mmq,mmq_nc}_*` or
    /// `store_f16(x)` in `lin_a16` (for `native_warp_gemm`'s `A_GLOBAL` path). Consecutive
    /// same-`x` Linears (fused-QKV offset GEMVs, gate+up, separate Q/K/V GEMMs) then skip the
    /// repeated conversion — which drops both the extra dispatches and the WAR hazard (rewriting
    /// the scratch buffer → barrier against the previous reader) that would otherwise serialize
    /// sibling Linears. `take()`n at the top of every `lower_op` call: ONLY the branches that fill
    /// a pool — and non-aliasing ops accepted by [`preserves_mmv_memo`] (such as `Op::AddBias`
    /// with `dst != x`, which touches neither `x` nor any pooled scratch) — restore it, so any
    /// other op in between (which may rewrite `x` — e.g. next layer's RmsNorm into the same
    /// scratch id) invalidates the memo by construction, and the pool tag keeps one branch from
    /// trusting another's scratch.
    mmv_memo: &'a mut Option<MmvMemo>,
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
    /// `linear::dense_stream_supported` dtypes, streamed or resident — a streamed weight's fused
    /// Linear+Add reads its slot's arena address through the same `_at` residual recorders, and a
    /// weight without a device address at all is refused.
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

/// Whether `op` leaves `memo_tid` untouched and writes no pooled activation scratch
/// (`mmv_*`/`mmvr_*`/`mmq_*`/`lin_a16`), so `LowerCtx::mmv_memo` stays valid across it.
///
/// Only `Op::AddBias` on a different destination tensor is preserved: in Qwen2-style Q/K/V
/// projections, `AddBias(q, qb -> q)` sits between `Linear(hn -> q)` and `Linear(hn -> k)`,
/// mutating only `q` and touching no `ScratchPool` buffer, so `quant_q8(hn)` or `store_f16(hn)`
/// remains valid for `k` and `v`.
fn preserves_mmv_memo(op: &Op, memo_tid: TensorId) -> bool {
    matches!(op, Op::AddBias { dst, .. } if *dst != memo_tid)
}

/// Whether this device lowers a fused self-conditioning softmax GEMM
/// ([`Op::SoftmaxLinear`](infr_core::graph::Op::SoftmaxLinear)) for a `rows`-row canvas of
/// `vocab` logits projected to `ne` dims ([`Backend::sc_softmax_linear`]): the device's route
/// for that shape is the wide float FMA tile, which has the `-DSC_SOFT` build.
pub fn sc_softmax_linear_plan(
    be_: &VulkanBackend,
    rows: usize,
    vocab: usize,
    ne: usize,
) -> Option<(usize, usize)> {
    linear_route::sc_softmax_linear_plan(
        be_.caps(),
        &be_.cfg().kernels.vulkan,
        be_.tuning(),
        be_.kernel_limits().workgroup_count[0],
        rows,
        vocab,
        ne,
    )
}

/// Whether the device `tuning` tunes, with shared-memory limit `max_shared`, serves one routed
/// layer's `Op::MoeFfn` — whose expert banks, activation, shape and rows are `gemm` — from its
/// batched fp32 K-quant MoE expert GEMM (`gemm.kq_fma`): the arm gate the lowering picks the arm
/// with ([`lower::moe::batched_kq_fma_ok`]) and the seam's prefill chunk cap asks
/// ([`Backend::moe_experts_kq_fma`]), so the two cannot disagree about which arm runs a chunk.
pub fn moe_experts_kq_fma_ok(
    tuning: &crate::tuning::Tuning,
    max_shared: u32,
    gemm: &infr_core::backend::MoeExpertGemm,
) -> bool {
    lower::moe::batched_kq_fma_ok(
        tuning,
        max_shared,
        gemm.gate_dtype,
        gemm.up_dtype,
        gemm.down_dtype,
        gemm.act,
        gemm.fused_gate_up,
        gemm.ungated,
        gemm.ne,
        gemm.nff,
        gemm.gate_up_width(),
        gemm.rows,
    )
}

/// Lower ONE graph op into the recorder. Shared by the static (`execute_static`) and record-once
/// (`record_decode_replay`) paths — only the three pos-dependent ops branch on `mode`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn lower_op(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    // Taken before any arm runs; see `LowerCtx::mmv_memo`.
    let memo_prev = cx.mmv_memo.take();
    if let Some(memo) = memo_prev
        && preserves_mmv_memo(op, memo.tid)
    {
        *cx.mmv_memo = Some(memo);
    }
    match op {
        Op::Add { .. } if cx.fused_add_rms_norm.contains_key(&cx.op_idx) => {
            lower::norm_rope::add_rmsnorm(cx, op)
        }
        Op::Add { .. } => lower::arithmetic::add(cx, op),
        Op::AddBias { .. } => lower::arithmetic::add_bias(cx, op),
        Op::MulVec { .. } => lower::arithmetic::mul_vec(cx, op),
        Op::Hadamard { .. } | Op::HadamardPerm { .. } => lower::arithmetic::hadamard(cx, op),
        Op::Scale { .. } => lower::arithmetic::scale(cx, op),
        Op::Copy { .. } => lower::copy::copy(cx, op),
        Op::CopyStrided { .. } => lower::copy::copy_strided(cx, op),
        Op::GatedAct { .. } => lower::gated_act::gated_act(cx, op),
        Op::GatedActFused { .. } => lower::gated_act::gated_act_fused(cx, op),
        Op::Softcap { .. } => lower::arithmetic::softcap(cx, op),
        Op::EmbedGather { .. } => lower::gather::embed_gather(cx, op),
        Op::GatherI32 { .. } => lower::gather::gather_i32(cx, op),
        Op::ActQuant { .. } => lower::norm_rope::act_quant(cx, op),
        Op::RmsNorm { .. } => lower::norm_rope::rmsnorm(cx, op),
        Op::RmsNormAdd { .. } => lower::norm_rope::rmsnorm_add(cx, op),
        Op::LayerNorm { .. } => lower::norm_rope::layernorm(cx, op),
        Op::Softmax { .. } => lower::norm_rope::softmax(cx, op),
        Op::SoftmaxLinear { .. } => lower::softmax_linear::softmax_linear(cx, op),
        Op::QkNormRope { .. } => lower::norm_rope::qk_norm_rope(cx, op),
        Op::Rope { .. } => lower::norm_rope::rope(cx, op),
        Op::QkNorm { .. } => lower::norm_rope::qk_norm(cx, op),
        Op::GatedRmsNorm { .. } => lower::norm_rope::gated_rmsnorm(cx, op),
        Op::HyperConnectMix { .. } => lower::norm_rope::hyper_connect_mix(cx, op),
        Op::HyperConnectPre { .. } => lower::norm_rope::hyper_connect_pre(cx, op),
        Op::HyperConnectPost { .. } => lower::norm_rope::hyper_connect_post(cx, op),
        Op::HyperConnectPreGated { .. } => lower::hyper::hyper_connect_pre_gated(cx, op),
        Op::HyperConnectPostGated { .. } => lower::hyper::hyper_connect_post_gated(cx, op),
        Op::HyperConnectMixIndep { .. } => lower::hyper::hyper_connect_mix_indep(cx, op),
        Op::HyperConnectPostIndep { .. } => lower::hyper::hyper_connect_post_indep(cx, op),
        Op::Silu { .. } => lower::arithmetic::silu(cx, op),
        Op::ReluSquared { .. } => lower::arithmetic::relu_squared(cx, op),
        Op::Xielu { .. } => lower::arithmetic::xielu(cx, op),
        Op::GaussianTopk { .. } => lower::arithmetic::gaussian_topk(cx, op),
        Op::MatchMagnitude { .. } => lower::hyper::match_magnitude(cx, op),
        Op::AltupPredict { .. } => lower::hyper::altup_predict(cx, op),
        Op::Gelu { .. } => lower::arithmetic::gelu(cx, op),
        Op::GeluErf { .. } => lower::arithmetic::gelu_erf(cx, op),
        Op::PleGate { .. } => lower::hyper::ple_gate(cx, op),
        Op::AttnRes { .. } => lower::hyper::attn_res(cx, op),
        Op::Mamba2 { .. } => lower::recurrent::mamba2(cx, op),
        Op::MsaIndexer { .. } => lower::msa::msa_indexer(cx, op),
        Op::MsaAttention { .. } => lower::msa::msa_attention(cx, op),
        Op::IndexPool { .. } => lower::index_pool::index_pool(cx, op),
        Op::IndexPoolSelect { .. } => lower::index_pool::index_pool_select(cx, op),
        Op::Ssmax { .. } => lower::attention::ssmax(cx, op),
        Op::Conv1dSilu { .. } => lower::recurrent::conv1d_silu(cx, op),
        Op::ShortConv { .. } => lower::recurrent::short_conv(cx, op),
        Op::DeltaNet { .. } => lower::recurrent::deltanet(cx, op),
        Op::Kda { .. } => lower::recurrent::kda(cx, op),
        Op::Penalties { .. } => lower::sample::penalties(cx, op),
        Op::Sample { .. } => lower::sample::sample(cx, op),
        Op::EbSample { .. } => lower::sample::eb_sample(cx, op),
        Op::ExpSparseSoft { .. } => lower::sample::exp_sparse_soft(cx, op),
        Op::Argmax { .. } => lower::sample::argmax(cx, op),
        Op::ArgmaxProb { .. } => lower::sample::argmax_prob(cx, op),
        Op::MoeSharedExpertAdd { .. } => lower::moe::moe_shared_expert_add(cx, op),
        Op::MoeRoute { .. } => lower::moe::moe_route(cx, op),
        Op::MoeFfn { .. } => lower::moe::moe_ffn(cx, op, memo_prev),
        Op::Linear { .. } => lower::linear::linear(cx, op, memo_prev),
        Op::AttnTemp { .. } => lower::attention::attn_temp(cx, op),
        Op::WriteKv { .. } => lower::attention::write_kv(cx, op),
        Op::Attention { .. } => lower::attention::attention(cx, op),
        Op::HeadGate { .. } => lower::attention::head_gate(cx, op),
        Op::Mla { .. } => lower::attention_mla::mla(cx, op),
        Op::LightningIndexer { .. } => lower::attention_mla::lightning_indexer(cx, op),
        Op::LightningIndexerCand { .. } => lower::attention_mla::lightning_indexer_cand(cx, op),
        Op::TopkMask { .. } => lower::attention_mla::topk_mask(cx, op),
        Op::CompressPool { .. } => lower::attention_mla::compress_pool(cx, op),
        Op::GatherRows { .. } => lower::attention_mla::gather_rows(cx, op),
    }
}

/// Tear down the segment being recorded when a forward stops on an error, an op that fails to
/// lower or a setup step ahead of the first one, and return the error to propagate.
///
/// `Recorder`'s `Drop` frees its own Vulkan handles, while `abort_segment` still explicitly
/// discards it so `discard_segment` takes back any weight-pager placements staged into it. The
/// partial recording is waste (the forward is being abandoned), so it is discarded rather than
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
