//! Single-command-buffer forward recorder. Records many op dispatches (linear, rmsnorm,
//! rope, attention, silu_mul, add) into ONE command buffer with a conservative global
//! compute→compute barrier between each, then submits once on `finish()`. This collapses
//! the ~per-op submit+wait round-trips (the real bottleneck) to one per forward.
//!
//! Buffers are caller-owned `Box<dyn Buffer>` (from `Backend::alloc`); the recorder only
//! binds them. Reuses the cached kernels in `VulkanShared.kernels`.

use std::cell::RefCell;
use std::collections::HashSet;

use ash::vk;

use crate::precision::{self as om, Q8_OUTLIER, Q8_PLAIN, Q8_ROW, Q8_TWO_CODE};
use infr_core::precision::{Part, Precision, Rounds};
use infr_core::{backend::Buffer, error::Result};

use super::gpu_wait::SubmitDesc;
use super::ops::ComputeKernel;
use super::{as_vk_buf, be, Backing, VkBuffer, VulkanBackend};

mod attention;
#[cfg(test)]
mod chunk_math_tests;
mod exl3;
#[cfg(test)]
mod exl3_tests;
mod linear;
mod matmul;
#[cfg(test)]
#[path = "recorder/recorder_tests.rs"]
mod tests;
mod work_cut;
use work_cut::{account_work, WatchStamps};
mod choose;
#[cfg(test)]
use choose::gemm_proj_warp;
use choose::{
    expert_stride_bytes, f32_mo_tpo_log2, flash_kernel, gemm_proj_kernel, gemm_warp_tile_choice,
    gemm_warp_use_wide_off, kq_warp_math, moe_mmq_desc, moe_mmq_tile_choice, native_id_sg_choice,
    native_rm_choice, native_sg_choice, nonfa_pv_warp, nonfa_qk_warp,
};
pub(crate) use choose::{
    flash_bm, flash_fold_plan, flash_reg_br, flash_warp_on, kq_fma_gemv_rows,
    mmv_mrow_fuseq_variant, mmv_mrow_variant, moe_mmq_hi_ok, MmvO4,
};
#[cfg(test)]
pub(crate) use choose::{
    flash_fold_tile_shared_bytes, flash_kernel_name, flash_own_tile_shared_bytes,
    flash_reg_tile_shared_bytes, flash_tile_shared_bytes,
};

/// Coopmat prefill shmem-staging mode for `attention_prefill_flash` (Levers 2 & 5,
/// kv-decode-perf-levers). `Off` = the default direct coopMatLoad from the bound descriptor.
/// `Stage` (`attn_flash.stage`) stages the f16 K/V tile into shmem and coopMatLoads from there.
/// `Dequant(dt)` (`attn_flash.dequant`) decodes the quantized GGUF block cache `dt` to f16 in the
/// stage, skipping the dequant_kv_f16 prepass. Both route through `attn_flash_partial`'s staged
/// builds and force the split-K partial+combine path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FlashStage {
    Off,
    Stage,
    Dequant(infr_core::DType),
}

/// State columns carried per subgroup by the token-serial DeltaNet scan; must match
/// `deltanet_seq.comp`'s `NCOL`.
///
/// Raising NCOL cuts the redundant k̂/q̂ cache re-reads (every column-workgroup of a head reads the
/// same row each token, ~1.07 GB/layer of L2 traffic at NCOL=1) and lets the NCOL reductions
/// pipeline — but it divides the wave count by NCOL, and this kernel is latency-bound, so the two
/// effects fight and the curve has an interior optimum. Measured, Ornith-35B pp512, scan total over
/// the 30 DeltaNet layers: NCOL=1 → 10.07ms (2048 waves), NCOL=2 → 8.29ms (1024), NCOL=4 → 9.42ms
/// (512), NCOL=8 → 14.06ms (256, register pressure). NOTE this is NOT a bandwidth-bound kernel: the
/// 4x traffic cut from NCOL=1→4 bought only ~6%, which is what ruled the bandwidth theory out.
pub(crate) const DN_SEQ_NCOL: usize = 2;

/// The batched-MoE expert GEMMs' default column tile ([`infr_core::tensor::MOE_EXPERT_GEMM_TILE_N`],
/// `BN` in the `native_gemm_mmq_*` EXPERT_GRID builds; the wide `_xp128`/`_xp32w` builds double
/// it). The kernels cover `n` in whole tiles only and write nothing past the last one, so `n` must
/// be a multiple of the tile a dispatch picks: [`Recorder::matmul_mmq_experts`] and
/// [`Recorder::matmul_mmq_experts_paged`] refuse one that is not, and the adapter's batched
/// `MoeFfn` arms send such a shape to the small-m id-GEMV path instead
/// ([`infr_core::tensor::moe_expert_gemm_widths_ok`]).
pub(crate) const MOE_EXPERT_BN: usize = infr_core::tensor::MOE_EXPERT_GEMM_TILE_N;

/// The chunk `hadamard.comp`'s narrow build (`HAD_S`) holds: the widest block it serves.
const HADAMARD_NARROW_BLOCK: usize = 128;
/// Ceiling on `n_expert` for the GPU MoE top-k router. It is the host's copy of `moe_topk.comp`'s
/// `ssel_adj` capacity, which that shader sizes from its own chunked-scan headroom; the selection
/// scan indexes every expert unconditionally, so a model above this would write and read past the
/// array — undefined behaviour rather than a refusal. `moe_topk_shader_ceiling_matches_host` is
/// what keeps the two from drifting.
const MOE_TOPK_MAX_EXPERTS: usize = 1024;

/// Ceiling on `n_expert_groups` for the GPU router's group-limited routing: the host's copy of
/// `moe_topk.comp`'s `MOE_TOPK_MAX_GROUPS`, the size of the private per-group arrays the shader
/// indexes by group without a bound check. `moe_topk_group_bound_matches_host` keeps the two
/// together.
const MOE_TOPK_MAX_GROUPS: u32 = 64;

/// Upper bound on the number of buffers any single recorded dispatch binds (the widest kernel
/// binds ≤ ~9). Sizes the stack scratch arrays in `dispatch3`/`dispatch_indirect`/`bind_descriptors`
/// so those hot recording paths never touch the heap; a `debug_assert` guards the bound.
const MAX_DISPATCH_BINDINGS: usize = 16;

/// Reject a native-block dispatch whose K axis is off the 32-element sub-block grid.
///
/// Every `native_decode.glsl` consumer walks K as `nsub = in_f / 32` whole 32-element sub-blocks —
/// the `native_gemv*`, `native_mmv*` and `embed_gather` shader families. That integer division
/// turns an off-grid K into a wrong answer with nothing to notice it by. A ragged `in_f % 32`
/// drops the leftover elements from the dot product; `in_f < 32` runs ZERO iterations, and because
/// the GEMV kernels write their accumulator unconditionally, the dispatch completes cleanly and
/// stores an exact `0.0` over every output — measured, not inferred: a BF16 id-GEMV at `in_f = 8`
/// overwrote a `-7.0` sentinel with zeros while the host reference was ~3.1. No driver error, no
/// validation-layer message, no seam error, and no zero-init check can tell it from a real answer.
/// (`embed_gather` differs in shape only — it writes inside the sub-block loop, so a short row
/// leaves `dst` untouched instead — not in consequence.) The prefill MMQ GEMMs
/// (`native_gemm_mmq_*`, `native_gemm_i8cm_q8_0`) floor K the same way (`nblk = k / BLK`, with
/// every `BLK` dividing 32), so their `matmul_*` entry points assert it too.
///
/// No GGUF reaches either case — quant block sizes are 32/64/128/256, and every float projection
/// width in a real model is 32-aligned — so this guards the floor rather than lifting it with a
/// masked tail block across the whole shader family. A hard `assert!` and not a `debug_assert!`:
/// the failure being guarded is a plausible-looking RELEASE-build result, which is exactly what a
/// debug-only check does not catch. Cost is two integer ops in front of a GPU dispatch.
#[track_caller]
fn assert_native_k(kernel: &str, in_f: usize) {
    assert!(
        in_f != 0 && in_f.is_multiple_of(32),
        "{kernel}: native-block K must be a nonzero multiple of 32 (got in_f={in_f}) — the \
         shaders loop `nsub = in_f / 32` whole sub-blocks, so an off-grid K silently drops the \
         tail, and in_f < 32 silently yields all-zero output"
    );
}

/// Threads per `rope.comp` workgroup, one per (token, head): a rope grid is this many times fewer
/// workgroups than the (token, head) pairs it covers. MIRRORS the shader's `local_size_x`;
/// `rope_wg_matches_shader` fails on a drift.
pub(crate) const ROPE_WG: usize = 64;

/// Threads per `attn.comp` workgroup, one per (token, head), as [`ROPE_WG`] is for rope.
/// MIRRORS the shader's `local_size_x`; `attention_wg_matches_shader` fails on a drift.
pub(crate) const ATTENTION_WG: usize = 64;

/// Threads per `splitk_reduce.comp` workgroup, one per output element.
/// MIRRORS the shader's `local_size_x`; `splitk_reduce_wg_matches_shader` fails on a drift.
pub(crate) const SPLITK_REDUCE_WG: usize = 64;

/// Threads per `moe_ep_band_remap.comp` workgroup, one per packed (token, slot) assignment.
/// MIRRORS the shader's `local_size_x`; `moe_ep_band_remap_wg_matches_shader` fails on a drift.
pub(crate) const MOE_EP_BAND_REMAP_WG: usize = 64;

/// 32-element blocks `quant_q8.comp` quantizes per workgroup, one subgroup each. MIRRORS the
/// shader's `QUANT_Q8_BLOCKS_PER_WG`; `quant_q8_blocks_per_wg_matches_shader` fails on a drift.
pub(crate) const QUANT_Q8_BLOCKS_PER_WG: usize = 8;

/// How far a block's largest activation must stand above every other one for `quant_q8.comp`'s
/// `-DHI` build to carry it apart (the CPU's `HI_RATIO`, at one outlier per 32-element block).
/// MIRRORS the shader's `QUANT_Q8_HI_RATIO`; `quant_q8_hi_ratio_matches_shader` fails on a drift.
pub(crate) const QUANT_Q8_HI_RATIO: f32 = infr_core::emulate::HI_RATIO;

/// The second code of the two-code activations (`quant_q8.comp`'s `-DLO`) counts in steps of a
/// block's `dact / QUANT_Q8_LO_DIV`; its consumers scale its term by the reciprocal. MIRRORS the
/// shaders' `quant_lo.glsl`; `quant_q8_lo_div_matches_shader` fails on a drift.
pub(crate) const QUANT_Q8_LO_DIV: f32 = infr_core::emulate::LO_DIV;

/// The u32 addressing-unit caps a single dense weight (or one output-row chunk of it) must stay
/// under: `< 2^32` ELEMENTS (in-kernel element/word indices are u32 — see native_weight_addr.glsl)
/// AND `< 2^32` BYTES (the `wi << 2` word→byte offset inside `arena_word` is also u32). Chunked
/// dispatch (see [`Recorder::dispatch_gemv_chunked`]) splits an over-cap dense output projection
/// (lm_head / embed) into output-row ranges each strictly under BOTH — the DISPATCH-level answer to
/// a `>= 2^32`-element tensor that does NOT widen any in-kernel index (widening per-element indices
/// to u64 was measured at a 2.4x RDNA3 regression — see the resident-BDA campaign). Both default to
/// `2^32`; `INFR_BDA_CHUNK_ELEMS` / `INFR_BDA_CHUNK_BYTES` (`kernels.vulkan.bda_chunk_{elems,bytes}`)
/// lower them to FORCE a normal model's lm_head/embed to split so the always-1-chunk path can be
/// proven bitwise-identical to the split one on real hardware.
///
/// This pair used to be two `AtomicU64` cells seeded from the environment on first read
/// (`cap_from_env`) — a memo, and therefore unsettable from a test. The caps are now
/// resolved ONCE per `Recorder` at construction (`Recorder::bda_chunk_elem_cap` /
/// `bda_chunk_byte_cap` fields, hoisted from the backend's `Config`) and passed down, so nothing
/// reads the environment and nothing latches process-wide.
const BDA_CHUNK_UNIT_MAX: u64 = 1 << 32;

/// Whether [`Recorder::embed_gather`] must fold each row into the table's 64-bit base instead of
/// addressing the table by a u32 element offset: when the table's ELEMENT count reaches
/// `elem_cap` (the `ids*ne` element base wraps) or its BYTE size reaches `byte_cap` (the byte and
/// word offsets the decode computes from that element base, e.g. `wi << 2` in `arena_word`, wrap
/// first for any format of more than a byte per element: f16/bf16 at half the element cap, Q8_0
/// a little sooner than the element cap). Driving this off the caps — not
/// a hardcoded 2^32 — lets `INFR_BDA_CHUNK_ELEMS` / `INFR_BDA_CHUNK_BYTES` force the fold path on a
/// normal model, so the forced-chunking proof exercises BOTH the lm_head GEMV split and this embed
/// fold in one run.
fn embed_gather_folds(vocab: usize, ne: usize, row_stride: usize, caps: (u64, u64)) -> bool {
    let (elem_cap, byte_cap) = caps;
    (vocab as u64) * (ne as u64) >= elem_cap || (vocab as u64) * (row_stride as u64) >= byte_cap
}

/// The flat workgroup grid of the dense tiled GEMMs without matrix units
/// ([`Recorder::matmul_mmq_at`], [`Recorder::matmul_fma_at`], [`Recorder::matmul_mmq_q4k`],
/// [`Recorder::matmul_mmq_q6k`]): one workgroup per square output tile of the kernels' BM = BN.
/// Recorded through `Recorder::dispatch_wide`, so a count past the x limit takes the 2-D split
/// and the shaders rebuild the flat tile index.
pub(crate) fn nc_gemm_groups(m: usize, n: usize) -> usize {
    /// The kernels' output tile edge (`native_gemm_mmq*` / `native_gemm_fma.comp`).
    const TILE: usize = 64;
    m.div_ceil(TILE) * (n / TILE)
}

/// The x workgroup count of the batched-MoE expert GEMMs' grid ([`Recorder::matmul_mmq_experts`]
/// and its paged twin) — `rows` worst-case row tiles of `bm` times the `bn`-wide column tiles of
/// `n` — or, as the error, that count when it is past `max_x`. Their `.y` is the expert id, so
/// that grid cannot take `dispatch_wide`'s 2-D split, and a wider one must be refused rather than
/// truncated by a driver that enforces the limit.
fn expert_grid_x(
    rows: usize,
    bm: usize,
    n: usize,
    bn: usize,
    max_x: u32,
) -> std::result::Result<u32, usize> {
    let gx = rows.div_ceil(bm) * (n / bn);
    if gx <= max_x as usize {
        Ok(gx as u32)
    } else {
        Err(gx)
    }
}

/// `(elem_cap, byte_cap)` from a backend's Vulkan config. `None` (unset) = the real u32 cap.
/// Values below `MIN_BDA_CHUNK_CAP` (`0` and `1`) are refused at config load from every source,
/// and [`check_bda_chunk_cap`] refuses a cap too small to split any breaching dense weight at
/// model load. A weight that reaches a cap is split into output-row chunks in the dense GEMV; the
/// embedding gather folds rows into the 64-bit base instead (`embed_gather_folds`).
pub(crate) fn bda_chunk_caps(vk: &infr_core::config::VulkanCfg) -> (u64, u64) {
    (
        vk.bda_chunk_elems.unwrap_or(BDA_CHUNK_UNIT_MAX),
        vk.bda_chunk_bytes.unwrap_or(BDA_CHUNK_UNIT_MAX),
    )
}

// In-process cap override for the chunked-vs-unchunked GPU parity test (recorder `mod tests`).
// Scoped to the calling thread (recording is synchronous on the test thread), so it is race-free
// under parallel test execution and cannot be seen by any other test. NOT the environment and NOT
// a config layer: the test drives ONE backend and has to flip the caps between two recordings on
// it, which a per-backend `Config` cannot express. Compiled only under `cfg(test)`.
#[cfg(test)]
thread_local! {
    static TEST_CHUNK_CAP: std::cell::Cell<Option<(u64, u64)>> = const { std::cell::Cell::new(None) };
}
// The grids dispatched on this test thread while a capture is open, each with its kernel: what
// `Recorder::dispatch3` and the eager `VulkanBackend::run_kernel` asked for, so a test can pin the
// workgroup count a dispatch site computes. Thread-scoped like `TEST_CHUNK_CAP`, and off (`None`)
// until a test opens a capture. Compiled only under `cfg(test)`.
#[cfg(test)]
pub(crate) type TestGrids = Vec<(&'static str, [u32; 3])>;
#[cfg(test)]
thread_local! {
    static TEST_GRIDS: std::cell::RefCell<Option<TestGrids>> =
        const { std::cell::RefCell::new(None) };
}
#[cfg(test)]
pub(crate) fn note_test_grid(kernel: &'static str, grid: [u32; 3]) {
    TEST_GRIDS.with(|g| {
        if let Some(v) = g.borrow_mut().as_mut() {
            v.push((kernel, grid));
        }
    });
}
/// Run `f` and return what it returned with every grid it dispatched on this thread, in order.
#[cfg(test)]
pub(crate) fn capture_test_grids<R>(f: impl FnOnce() -> R) -> (R, TestGrids) {
    let prev = TEST_GRIDS.with(|g| g.replace(Some(Vec::new())));
    let r = f();
    let grids = TEST_GRIDS.with(|g| g.replace(prev)).unwrap_or_default();
    (r, grids)
}
#[cfg(test)]
fn test_chunk_cap_override() -> Option<(u64, u64)> {
    TEST_CHUNK_CAP.with(|c| c.get())
}
#[cfg(test)]
fn with_bda_chunk_caps<R>(elem_cap: u64, byte_cap: u64, f: impl FnOnce() -> R) -> R {
    let prev = TEST_CHUNK_CAP.with(|c| c.replace(Some((elem_cap, byte_cap))));
    let r = f();
    TEST_CHUNK_CAP.with(|c| c.set(prev));
    r
}

/// Whether a `[out_f, in_f]` dense weight read at within-tensor element offset `w_base` breaches
/// either u32 addressing cap and therefore needs chunked dispatch. Cheap (two multiplies and two
/// comparisons against already-resolved caps, no allocation, no env lookup) so it sits on the decode
/// hot path in front of the LITERAL original single dispatch — the always-on chunk loop runs exactly
/// one iteration (this returns `false`) for every current model.
fn bda_gemv_needs_chunk(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    w_base: usize,
    caps: (u64, u64),
) -> bool {
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    let whole_elems = w_base as u64 + (out_f as u64) * (in_f as u64);
    // Row bytes are exact only when a row and slice offset are whole numbers of blocks (always
    // true for a real weight); if somehow not, fall back to the element cap alone rather than
    // mis-estimate bytes.
    let whole_bytes = if in_f.is_multiple_of(block_elems) && w_base.is_multiple_of(block_elems) {
        ((w_base / block_elems) as u64 + (out_f as u64) * ((in_f / block_elems) as u64))
            * (block_bytes as u64)
    } else {
        0
    };
    whole_elems >= caps.0 || whole_bytes >= caps.1
}

/// Load-time guard for the BDA chunk caps (`kernels.vulkan.bda_chunk_elems` and
/// `kernels.vulkan.bda_chunk_bytes`). For a `[out_f, in_f]` dense weight, if it breaches either
/// active cap, checks that both caps can split the weight along `out_f` into at least one
/// `BDA_CHUNK_ROW_ALIGN`-aligned group of rows — returning an `Err` naming the config key and
/// the minimum required value instead of panicking later when the GEMV is recorded.
pub fn check_bda_chunk_cap(
    name: &str,
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    vk: &infr_core::config::VulkanCfg,
) -> std::result::Result<(), String> {
    let (elem_cap, byte_cap) = bda_chunk_caps(vk);
    if !bda_gemv_needs_chunk(dtype, in_f, out_f, 0, (elem_cap, byte_cap)) {
        return Ok(());
    }
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    if !in_f.is_multiple_of(block_elems) {
        return Err(format!(
            "weight tensor {name}: in_f {in_f} is not a whole number of {dtype:?} blocks \
             ({block_elems}), so it cannot be split under the BDA addressing caps"
        ));
    }
    let row_elems = in_f as u64;
    let row_bytes = ((in_f / block_elems) * block_bytes) as u64;
    let min_elem_cap = (BDA_CHUNK_ROW_ALIGN as u64)
        .saturating_mul(row_elems)
        .saturating_add(1);
    let min_byte_cap = (BDA_CHUNK_ROW_ALIGN as u64)
        .saturating_mul(row_bytes)
        .saturating_add(1);
    if elem_cap < min_elem_cap {
        return Err(format!(
            "weight tensor {name} ([{out_f}, {in_f}] {dtype:?}) breaches the BDA addressing cap, \
             but `kernels.vulkan.bda_chunk_elems` ({elem_cap}) is too small to split it into \
             {BDA_CHUNK_ROW_ALIGN}-row chunks (minimum: {min_elem_cap})"
        ));
    }
    if byte_cap < min_byte_cap {
        return Err(format!(
            "weight tensor {name} ([{out_f}, {in_f}] {dtype:?}) breaches the BDA addressing cap, \
             but `kernels.vulkan.bda_chunk_bytes` ({byte_cap}) is too small to split it into \
             {BDA_CHUNK_ROW_ALIGN}-row chunks (minimum: {min_byte_cap})"
        ));
    }
    Ok(())
}

/// Whether a `[out_f, in_f]` dense weight breaches a u32 addressing cap (at slice offset 0). The
/// tiled-GEMM prefill tiers (coopmat / nc_mmq / nc_fma) cannot be
/// output-row chunked the way the GEMV can (their 64-row M-tile is not decomposable into single
/// input rows), so a breaching weight on those paths — a multi-row lm_head, i.e. MTP speculative
/// verify or an all-position-logits request on a big-vocab model — must fail LOUDLY rather than
/// wrap. The adapter guards the GEMM dispatch with this. (Decode m=1 and the per-row GEMV ARE
/// chunk-covered — see [`Recorder::dispatch_gemv_chunked`].)
pub(crate) fn bda_weight_breaches(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    vk: &infr_core::config::VulkanCfg,
) -> bool {
    #[cfg(test)]
    if let Some(caps) = test_chunk_cap_override() {
        return bda_gemv_needs_chunk(dtype, in_f, out_f, 0, caps);
    }
    bda_gemv_needs_chunk(dtype, in_f, out_f, 0, bda_chunk_caps(vk))
}

/// The maximum output-row count of a `[out_f, in_f]` weight per addressing unit. See [`OutRowChunk`].
const BDA_CHUNK_ROW_ALIGN: usize = 64;

/// A storage-buffer descriptor offset that is a multiple of this is valid on any device: it is the
/// Vulkan spec's largest `minStorageBufferOffsetAlignment`.
pub(crate) const STORAGE_OFFSET_ALIGN: usize = 256;

/// The `(first row, row count)` of each chunk of `chunk` rows that `m` rows split into, the last
/// one the remainder.
pub(crate) fn row_chunks(m: usize, chunk: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..m)
        .step_by(chunk)
        .map(move |row0| (row0, chunk.min(m - row0)))
}

/// Workgroups one `native_gemm_kq_fma` dispatch records — row tiles × column tiles × k slices —
/// or, as the error, that count when it is past `max_x`. The kernel recovers the flat id from
/// `gl_WorkGroupID.x` alone (the k slice is the top of it), so this grid records through plain
/// `Recorder::dispatch`, NOT `dispatch_wide`'s 2-D split: a wider one must be refused rather than
/// truncated by a driver that enforces the limit. The adapter's plan (`kq_fma_plan`) asks this
/// first and takes another kernel instead. Same shape as [`expert_grid_x`].
pub(crate) fn kq_fma_grid_x(
    m: usize,
    n: usize,
    bn: usize,
    splits: usize,
    max_x: u32,
) -> std::result::Result<u32, usize> {
    let gx = m.div_ceil(crate::gemm::KQ_FMA_BM) * (n / bn).max(1) * splits;
    if gx <= max_x as usize {
        Ok(gx as u32)
    } else {
        Err(gx)
    }
}

/// One contiguous run of output rows (weight rows / vocab logits) that a chunked dense GEMV
/// dispatches together, plus the BYTE offset of its first row from the tensor's base address (added
/// to the 64-bit arena base so the kernel's per-output element index stays chunk-local and u32).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct OutRowChunk {
    /// First output row (element index into `out_f`) — always a multiple of [`BDA_CHUNK_ROW_ALIGN`]
    /// so the f32 output/activation binding offset `o0 * 4` meets any device's
    /// `minStorageBufferOffsetAlignment` (Vulkan spec max 256 bytes).
    o0: usize,
    /// Number of output rows in this chunk.
    n: usize,
    /// Byte offset of row `o0` (plus any 4-byte-aligned portion of `w_base`) from the tensor base
    /// (`chunk_base = tensor.device_addr() + byte_off`). Always a multiple of 4 so `ArenaWords`
    /// keeps its `buffer_reference_align = 4` alignment.
    byte_off: u64,
    /// Residual within-chunk element offset for `pc.w_base`: `0` when `w_base` folds cleanly into
    /// a 4-byte-aligned `byte_off` (all fused-QKV and DSV4 `wo_a` slices), at most 3 blocks when
    /// `w_base`'s byte offset is not 4-byte aligned, or the original `w_base` when no split ran.
    w_base: usize,
}

/// Split the `out_f` output rows of a `[out_f, in_f]` dense weight (at within-tensor element
/// offset `w_base`) into dispatch chunks each strictly under BOTH the element cap (`elem_cap`) and
/// the byte cap (`byte_cap`). Returns a single whole-slice chunk (`o0=0, n=out_f, byte_off=0,
/// w_base`) whenever the slice already fits — the zero-cost path for every current model. Chunk
/// starts are [`BDA_CHUNK_ROW_ALIGN`]-aligned.
///
/// When `w_base` is nonzero (e.g. fused-QKV decode or a quantized DSV4 `wo_a` group) and the slice
/// breaches a cap, the 4-byte-aligned portion of `w_base` is folded into `byte_off` (leaving at
/// most a tiny sub-dword block remainder in `chunk.w_base`).
///
/// Errors (never loops forever) when `in_f` or `w_base` is not a whole number of dtype blocks, or
/// when a single aligned group of rows cannot fit under the active caps.
fn bda_out_f_chunks(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    w_base: usize,
    elem_cap: u64,
    byte_cap: u64,
) -> std::result::Result<Vec<OutRowChunk>, String> {
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    if !in_f.is_multiple_of(block_elems) {
        return Err(format!(
            "chunk-split: in_f {in_f} is not a whole number of {dtype:?} blocks ({block_elems})"
        ));
    }
    if !w_base.is_multiple_of(block_elems) {
        return Err(format!(
            "chunk-split: w_base {w_base} is not a whole number of {dtype:?} blocks ({block_elems})"
        ));
    }
    let row_elems = in_f as u64;
    let row_bytes = ((in_f / block_elems) * block_bytes) as u64;
    let base_blocks = w_base / block_elems;
    let base_bytes = (base_blocks as u64) * (block_bytes as u64);
    let whole_elems = w_base as u64 + (out_f as u64) * row_elems;
    let whole_bytes = base_bytes + (out_f as u64) * row_bytes;
    if whole_elems < elem_cap && whole_bytes < byte_cap {
        return Ok(vec![OutRowChunk {
            o0: 0,
            n: out_f,
            byte_off: 0,
            w_base,
        }]);
    }
    // Fold the 4-byte-aligned prefix of `w_base` into `byte_off` (matching `ArenaWords`'s
    // `buffer_reference_align = 4`), leaving any sub-dword block remainder in `chunk.w_base`.
    let blocks_per_dword = match block_bytes % 4 {
        0 => 1,
        2 => 2,
        _ => 4,
    };
    let aligned_blocks = (base_blocks / blocks_per_dword) * blocks_per_dword;
    let rem_blocks = base_blocks - aligned_blocks;
    let folded_base_bytes = (aligned_blocks as u64) * (block_bytes as u64);
    let rem_w_base = rem_blocks * block_elems;
    let rem_bytes = (rem_blocks as u64) * (block_bytes as u64);
    if rem_w_base as u64 + (out_f as u64) * row_elems < elem_cap
        && rem_bytes + (out_f as u64) * row_bytes < byte_cap
    {
        return Ok(vec![OutRowChunk {
            o0: 0,
            n: out_f,
            byte_off: folded_base_bytes,
            w_base: rem_w_base,
        }]);
    }
    // Rows per chunk under each cap (strict `<`), then floored to the row alignment so every chunk
    // start keeps the output/x binding offset device-aligned. A zero row size (impossible for a
    // real weight — guarded only so the division can't trap) imposes no limit.
    let by_elem = elem_cap
        .saturating_sub(1 + rem_w_base as u64)
        .checked_div(row_elems)
        .unwrap_or(u64::MAX);
    let by_byte = byte_cap
        .saturating_sub(1 + rem_bytes)
        .checked_div(row_bytes)
        .unwrap_or(u64::MAX);
    let max_rows = (by_elem.min(by_byte) as usize) / BDA_CHUNK_ROW_ALIGN * BDA_CHUNK_ROW_ALIGN;
    if max_rows == 0 {
        return Err(format!(
            "chunk-split: a single dense output row (in_f={in_f}, {row_bytes} bytes, {dtype:?}) \
             cannot be split under the addressing caps (elems {elem_cap}, bytes {byte_cap}) — this \
             tensor needs a wider addressing scheme, not chunking"
        ));
    }
    let mut chunks = Vec::with_capacity(out_f.div_ceil(max_rows));
    let mut o0 = 0usize;
    while o0 < out_f {
        chunks.push(OutRowChunk {
            o0,
            n: max_rows.min(out_f - o0),
            byte_off: folded_base_bytes + (o0 as u64) * row_bytes,
            w_base: rem_w_base,
        });
        o0 += max_rows;
    }
    Ok(chunks)
}

/// Which causal depthwise conv a shared conv dispatch records: qwen35's conv + SiLU
/// (`Op::Conv1dSilu`) or LFM's gated short convolution (`Op::ShortConv`, the `-DSHORTCONV` builds
/// of the same shaders).
#[derive(Clone, Copy)]
enum ConvKind {
    Silu,
    Short,
}

pub struct Recorder<'a> {
    be: &'a VulkanBackend,
    cmd: std::cell::Cell<vk::CommandBuffer>,
    /// Descriptor pools, GROWN on exhaustion (a batched-MoE prefill chunk records ~50k dispatches
    /// — far beyond any fixed max_sets). The last entry is the active pool; `alloc_set` appends a
    /// fresh one on ERROR_OUT_OF_POOL_MEMORY. Empty on the push-descriptor path, which never
    /// allocates a set.
    pools: std::cell::RefCell<Vec<vk::DescriptorPool>>,
    /// Buffers written since the last barrier (for read-after-write / write-after-write detection).
    dirty_writes: RefCell<HashSet<vk::Buffer>>,
    /// Buffers read since the last barrier (for write-after-read detection).
    dirty_reads: RefCell<HashSet<vk::Buffer>>,
    /// Whether any un-barriered write was produced by a transfer (copy) rather than a shader.
    dirty_transfer: std::cell::Cell<bool>,
    barriers: RefCell<usize>,
    /// Set while recording an indirect dispatch so `sync` widens the barrier to cover the
    /// indirect-command read of GPU-written dispatch args.
    indirect_pending: std::cell::Cell<bool>,
    /// Debug knobs, resolved ONCE at construction from the backend's `Config` — `debug.no_barrier`,
    /// `debug.full_barrier`, `prof.stages`. Per-dispatch paths read these fields, never a
    /// config tree walk and never the environment.
    no_barrier: bool,
    full_barrier: bool,
    stages: bool,
    /// Per-op GPU timestamp profiling (INFR_PROF_OPS): a timestamp before EVERY dispatch — labeled
    /// automatically with the dispatched kernel's name at the `dispatch3`/`dispatch_indirect`
    /// chokepoints — plus one at finish. No manual stamp calls; aggregation by label happens at
    /// report time.
    prof_ops: bool,
    /// INFR_PROF_OP_SHAPES (on top of INFR_PROF_OPS): GEMV/GEMM dispatches get shape-itemized labels
    /// (`kind:mM:KxN`) instead of the bare kernel name. Read once at construction.
    op_shapes: bool,
    query_pool: vk::QueryPool,
    /// Two timestamps bracketing this command buffer's GPU execution (index 0 written first,
    /// index 1 by `finish`/`finish_nowait`), for the submit splitter's GPU-time measurement
    /// (`crate::ForwardClock`). Null on a persistent recorder or when the queue writes no
    /// timestamps; the completed segment then counts as untimed.
    seg_query_pool: std::cell::Cell<vk::QueryPool>,
    ts_labels: RefCell<Vec<&'static str>>,
    /// Dispatches past the query-pool capacity: counted (and reported) instead of stamped.
    ts_dropped: std::cell::Cell<usize>,
    /// Every decode attention group decision this recording made
    /// ([`Self::attn_decode_replay_kernel`]), which the recorded decode tape keeps to tell when
    /// the live depth has moved a layer into another ladder band.
    gqa: RefCell<Vec<crate::gemm::DecodeGqa>>,
    /// One-shot prof_ops label override: the NEXT dispatch's timestamp uses this instead of the
    /// kernel name, then clears it. Lets a caller attribute a generic kernel (e.g. the lm_head
    /// GEMM vs a projection, expert gate_up vs down) to a distinct bucket without per-op API
    /// plumbing.
    next_label: std::cell::Cell<Option<&'static str>>,
    /// Record-once: when set, the command buffer is begun resubmittable (no ONE_TIME_SUBMIT) and
    /// `finish_record` hands back its cmd buffer + pool (a [`RecordedCmd`]) instead of submitting and
    /// freeing — so the caller can replay it across tokens.
    persistent: bool,
    /// Creation time — INFR_PROF prints the host record time vs the submit+GPU wait in `finish`.
    t0: std::time::Instant,
    /// See [`Self::suppress_sync`]: while set, `sync` accumulates hazards without emitting.
    suppress: std::cell::Cell<bool>,
    /// Dispatches recorded into THIS command buffer so far (counted at the `stamp` chokepoint).
    /// The submit splitter reads it to decide when the segment has grown to the device's cap —
    /// see `VulkanShared::submit_dispatch_cap` and `adapter::execute_static`.
    dispatches: std::cell::Cell<usize>,
    /// The first and last kernel recorded into this command buffer, so a submit that never
    /// completes can be named (`gpu_wait::SubmitDesc`).
    first_op: std::cell::Cell<Option<&'static str>>,
    last_op: std::cell::Cell<Option<&'static str>>,
    /// `last_op` before the newest dispatch: a dispatch cut into ranges can open a new command
    /// buffer before its first range, and the one it leaves must not name it.
    prev_last_op: std::cell::Cell<Option<&'static str>>,
    /// `kernels.vulkan.bda_chunk_elems` / `_bytes`, HOISTED here at construction (they used
    /// to be two env-seeded `AtomicU64` memos). Read on the decode GEMV path via
    /// [`Self::chunk_caps`].
    bda_chunk_elem_cap: u64,
    bda_chunk_byte_cap: u64,
    /// Process-unique id of this recording (see [`Self::serial`]).
    serial: u64,
    /// The work bound (`crate::work`): what the next dispatch costs, said by the op recording it
    /// ([`Self::work_next`]) and consumed by that dispatch.
    work_next: std::cell::Cell<Option<crate::work::WorkTag>>,
    /// Estimated GPU time of the dispatches recorded here so far, in ns: the submit splitter's
    /// work trigger ([`Self::work_ns`]).
    work_ns: std::cell::Cell<u64>,
    /// The dispatches timed for the work estimate (`crate::work::WorkModel::watch`).
    watch: RefCell<WatchStamps>,
    /// The estimated work recorded into this command buffer, by kernel, for the model to set
    /// against the buffer's measured GPU time (`crate::work::WorkModel::calibrate`).
    seg_work: RefCell<crate::work::SegmentWork>,
    /// An error met while recording that a dispatch method cannot return: a submit made in the
    /// middle of an op failed ([`Self::rollover`]), an expert GEMM's grid was refused
    /// ([`Self::expert_grid_x_or_refuse`]), or the `DISPATCH_BASE` twin of a dispatch being cut
    /// could not be built ([`VulkanBackend::dispatch_base_pipeline`]). The open command buffer is
    /// then never submitted, and finishing the recorder returns this.
    failed: RefCell<Option<infr_core::error::Error>>,
    /// Command buffers this recorder already submitted itself, oldest first: a dispatch cut into
    /// ranges puts each range in its own submit ([`Self::rollover`]). Finishing the recorder waits
    /// for them before anything that could free what they use.
    flushed: RefCell<std::collections::VecDeque<PendingSegment>>,
    /// Dispatches in every command buffer this recorder submitted itself, whether still in
    /// `flushed` or already waited for.
    flushed_dispatches: std::cell::Cell<usize>,
    /// The backend records what each dispatch computes in (`precision`): read once here, so a
    /// recorder of a backend that does not pays one bool per dispatch.
    math_on: bool,
}

/// Intern a profiling shape label, leaking each DISTINCT string at most ONCE and handing back the
/// same `&'static str` for every later occurrence.
///
/// WHY AN INTERNER AND NOT `Box::leak`. The timestamp-label plumbing wants a `&'static str`, and
/// the obvious way to satisfy that from a `format!` is `Box::leak`. But the shape itemizers that
/// build these labels ([`Recorder::label_gemv`] / [`Recorder::label_gemm`]) run at RECORD time,
/// not at graph-build time: `execute_static` re-walks `for op in &graph.ops` and re-records every
/// dispatch on EVERY execute. A per-call `Box::leak` therefore leaked one small string per op per
/// forward pass — on a ~400-op graph at 50 tok/s that is ~20k leaked strings a second, on the
/// order of tens of MB per minute, growing without bound for as long as the profile runs. The
/// `next_label.get().is_none()` guard did not help: it only skips labels that an explicit
/// `label_next` already claimed, it is not a shape registry.
///
/// The set of DISTINCT shape strings a model produces is tiny and fixed — a few dozen, one per
/// (kernel, m, k, n) combination in the graph — so interning turns an unbounded per-token leak
/// into a bounded one-time cost, while keeping the `&'static str` the label plumbing needs.
///
/// The `Mutex` is fine here: this function is only ever reached under INFR_PROF_OP_SHAPES. The
/// non-profiling path never calls it, never formats a string, and never touches this lock —
/// callers check `self.op_shapes` first. A poisoned lock is recovered rather than propagated: a
/// panic elsewhere must not turn profiling into a second, unrelated crash.
fn intern_label(s: String) -> &'static str {
    static INTERN: std::sync::LazyLock<std::sync::Mutex<HashSet<&'static str>>> =
        std::sync::LazyLock::new(|| std::sync::Mutex::new(HashSet::new()));
    let mut set = INTERN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&hit) = set.get(s.as_str()) {
        return hit;
    }
    let leaked: &'static str = Box::leak(s.into_boxed_str());
    set.insert(leaked);
    leaked
}

/// K/V rows per tile the flash prefill kernels load (their BN): they read K up to `kv_len`
/// rounded up to this (V past `kv_len` they stage as zeros instead).
pub(crate) const FLASH_KV_TILE: usize = 64;

/// The shared-memory slab the `-DSTAGE` flash builds hold in place of the masked V tiles
/// (`KVstg[BN*32]` f16).
const FLASH_STAGE_SLAB_BYTES: u32 = 64 * 32 * 2;

/// Shared memory `attn_flash_sg` takes: a 1024-float slab for each of its 4 subgroups. It fits
/// every Vulkan device (16 KB is the guaranteed minimum), so the recorder does not check it.
#[cfg(test)]
const FLASH_SG_SHARED_BYTES: u32 = 4 * 1024 * 4;

/// K/V rows the non-FA prefill pads `kv_len` to (the 8-warp `attn_qk`'s BN). `attn_qk` reads K up
/// to it; `attn_pv` reads no V row at or past `kv_len`.
pub(crate) const NONFA_KV_TILE: usize = 256;
// `attn_softmax` overwrites each row's scores with its f16 P chunk by chunk of 256 keys, which is
// safe only when every row is a whole number of such chunks.
const _: () = assert!(NONFA_KV_TILE.is_multiple_of(256));

/// Source of [`Recorder::serial`].
static NEXT_SERIAL: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    pub(crate) fn new(backend: &'a VulkanBackend) -> Result<Self> {
        Self::new_inner(backend, false)
    }

    /// A recorder whose command buffer is resubmittable (no ONE_TIME_SUBMIT). `finish_record` returns
    /// a [`RecordedCmd`] the caller can replay instead of re-recording. Profiling is disabled on this
    /// path (the recorder is gone after recording, so per-replay timestamps can't be reported).
    pub(crate) fn new_persistent(backend: &'a VulkanBackend) -> Result<Self> {
        Self::new_inner(backend, true)
    }

    fn new_inner(backend: &'a VulkanBackend, persistent: bool) -> Result<Self> {
        // A poisoned backend records nothing (see `gpu_wait`).
        backend.shared.live()?;
        // Nothing recorded here may run before a weight upload still being copied in.
        backend.shared.settle_staging_ring()?;
        let device = &backend.shared.device;
        let cmd_pool = *backend.shared.cmd_pool.lock().unwrap();
        let cmd = unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(cmd_pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .map_err(|e| be(format!("alloc cmd buffer: {e}")))?[0];
        // Clean up any Vulkan handles already created if a later fallible step returns `Err`
        // (avoids VUID-vkDestroyDevice-device-05137 on partial-init failure).
        struct InitGuard<'b> {
            shared: &'b crate::VulkanShared,
            cmd: vk::CommandBuffer,
            pools: Vec<vk::DescriptorPool>,
            query_pool: vk::QueryPool,
            armed: bool,
        }
        impl Drop for InitGuard<'_> {
            fn drop(&mut self) {
                if !self.armed {
                    return;
                }
                let device = &self.shared.device;
                unsafe {
                    if self.query_pool != vk::QueryPool::null() {
                        device.destroy_query_pool(self.query_pool, None);
                    }
                    for p in self.pools.drain(..) {
                        device.destroy_descriptor_pool(p, None);
                    }
                    let cmd_pool = *self
                        .shared
                        .cmd_pool
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    device.free_command_buffers(cmd_pool, &[self.cmd]);
                }
            }
        }
        let mut init_guard = InitGuard {
            shared: &backend.shared,
            cmd,
            pools: Vec::new(),
            query_pool: vk::QueryPool::null(),
            armed: true,
        };
        let begin_flags = if persistent {
            // SIMULTANEOUS_USE: the chained decode submits the SAME recorded command buffer n
            // times in one vkQueueSubmit (see RecordedCmd::replay_n) — the buffer must be legal
            // in the pending state more than once.
            vk::CommandBufferUsageFlags::SIMULTANEOUS_USE
        } else {
            vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
        };
        unsafe {
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(begin_flags),
            )
        }
        .map_err(|e| be(format!("begin cmd buffer: {e}")))?;

        // Big pool: one descriptor set per recorded op. Push descriptors record every binding into
        // the command buffer and never allocate a set, so that path creates no pool at all.
        if backend.shared.push_descriptor.is_none() {
            init_guard.pools.push(Self::new_desc_pool(device)?);
        }

        // Per-DISPATCH stamps (auto-labels): a batched prefill chunk can record tens of
        // thousands of dispatches; 64k × 8 B = 512 KiB of query pool, profiling runs only.
        // Overflow is counted (`ts_dropped`) and reported, never UB.
        const MAX_TS: u32 = Recorder::<'_>::MAX_TS;
        // No per-op profiling on the persistent (replayed) path — the recorder is dropped after
        // recording, so it can't report timestamps for replays.
        // `profiling_suppressed` is the non-env suppression path (see `infr_prof_rt`): benches /
        // warmups toggle it around untimed work instead of mutating the `INFR_PROF_OPS` env var.
        let profcfg = &backend.cfg().prof;
        let dbgcfg = &backend.cfg().debug;
        let (bda_chunk_elem_cap, bda_chunk_byte_cap) =
            bda_chunk_caps(&backend.cfg().kernels.vulkan);
        let prof_ops = infr_core::prof::enabled(profcfg) && !persistent;
        let op_shapes = prof_ops && profcfg.op_shapes;
        let query_pool = if prof_ops {
            let qp = unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(MAX_TS),
                    None,
                )
            }
            .map_err(|e| be(format!("create query pool: {e}")))?;
            init_guard.query_pool = qp;
            Self::reset_queries(backend, cmd, qp, MAX_TS);
            qp
        } else {
            vk::QueryPool::null()
        };
        // BOTTOM_OF_PIPE on both stamps: a timestamp is written once every PREVIOUSLY SUBMITTED
        // command has finished that stage, so stamp 0 lands when this segment can actually start
        // (after the segment queued ahead of it), not while that one is still running — the
        // per-segment intervals then tile the queue instead of overlapping.
        let seg_query_pool = if persistent {
            vk::QueryPool::null()
        } else {
            Self::open_segment_stamps(backend, cmd)
        };
        let pools = std::mem::take(&mut init_guard.pools);
        init_guard.armed = false;

        Ok(Self {
            be: backend,
            cmd: std::cell::Cell::new(cmd),
            pools: std::cell::RefCell::new(pools),
            dirty_writes: RefCell::new(HashSet::new()),
            dirty_reads: RefCell::new(HashSet::new()),
            dirty_transfer: std::cell::Cell::new(false),
            barriers: RefCell::new(0),
            indirect_pending: std::cell::Cell::new(false),
            no_barrier: dbgcfg.no_barrier,
            full_barrier: dbgcfg.full_barrier,
            stages: profcfg.stages,
            prof_ops,
            op_shapes,
            query_pool,
            seg_query_pool: std::cell::Cell::new(seg_query_pool),
            ts_labels: RefCell::new(Vec::new()),
            ts_dropped: std::cell::Cell::new(0),
            gqa: RefCell::new(Vec::new()),
            next_label: std::cell::Cell::new(None),
            persistent,
            t0: std::time::Instant::now(),
            suppress: std::cell::Cell::new(false),
            dispatches: std::cell::Cell::new(0),
            first_op: std::cell::Cell::new(None),
            last_op: std::cell::Cell::new(None),
            prev_last_op: std::cell::Cell::new(None),
            bda_chunk_elem_cap,
            bda_chunk_byte_cap,
            serial: NEXT_SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            work_next: std::cell::Cell::new(None),
            work_ns: std::cell::Cell::new(0),
            watch: RefCell::new(WatchStamps::default()),
            seg_work: RefCell::new(crate::work::SegmentWork::default()),
            failed: RefCell::new(None),
            flushed: RefCell::new(std::collections::VecDeque::new()),
            flushed_dispatches: std::cell::Cell::new(0),
            math_on: backend.precision_log().on(),
        })
    }

    /// Process-unique id of this recording. Unlike the command buffer handle, never reused, so
    /// state noted against a recording (the weight pagers' staged placements) can be matched to
    /// the one that is later discarded rather than to an earlier, submitted one.
    pub(crate) fn serial(&self) -> u64 {
        self.serial
    }

    /// The Vulkan kernel-tier config this recorder steers on — BORROWED off the backend that
    /// created it, never cloned and never re-resolved. Every per-op / per-dispatch knob below
    /// reads through here instead of `std::env::var`.
    #[inline]
    pub(crate) fn vk(&self) -> &infr_core::config::VulkanCfg {
        &self.be.cfg().kernels.vulkan
    }

    /// The backend's resolved tuning set (the native-GEMV routing among it), borrowed.
    #[inline]
    fn tuning(&self) -> &crate::tuning::Tuning {
        self.be.tuning()
    }

    /// The decode attention group decisions made into this recording, drained: a recorded decode
    /// tape keeps them so it can re-record when the live depth changes a band.
    pub(crate) fn take_gqa_decisions(&self) -> Vec<crate::gemm::DecodeGqa> {
        self.gqa.borrow_mut().drain(..).collect()
    }

    /// The `(elem, byte)` u32 addressing caps for chunked dense GEMV dispatch — the two values
    /// hoisted at construction. The `cfg(test)` arm is the chunk-parity test's thread-local
    /// override (see [`with_bda_chunk_caps`]); production compiles to two field reads.
    #[inline]
    fn chunk_caps(&self) -> (u64, u64) {
        #[cfg(test)]
        if let Some(caps) = test_chunk_cap_override() {
            return caps;
        }
        (self.bda_chunk_elem_cap, self.bda_chunk_byte_cap)
    }

    /// Reset a new query pool's first `n` queries: from the host when `hostQueryReset` is enabled,
    /// so a timestamp the GPU never writes (its command buffer discarded by a watchdog reset)
    /// reads as reliably unavailable — a query never reset is in an undefined state, and the
    /// in-command-buffer reset would be discarded with the rest. In the command buffer otherwise.
    /// A segment's two-stamp pool with its opening stamp written into `cmd`, or null when the queue
    /// writes no timestamps or the pool cannot be created (untimed is a supported state: the
    /// forward falls back to wall time, so a failed create degrades instead of failing).
    fn open_segment_stamps(backend: &VulkanBackend, cmd: vk::CommandBuffer) -> vk::QueryPool {
        if backend.shared.segment_ts_period.is_none() {
            return vk::QueryPool::null();
        }
        let device = &backend.shared.device;
        match unsafe {
            device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )
        } {
            Ok(qp) => {
                Self::reset_queries(backend, cmd, qp, 2);
                unsafe {
                    device.cmd_write_timestamp(cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, qp, 0);
                }
                qp
            }
            Err(_) => vk::QueryPool::null(),
        }
    }

    fn reset_queries(backend: &VulkanBackend, cmd: vk::CommandBuffer, qp: vk::QueryPool, n: u32) {
        let device = &backend.shared.device;
        unsafe {
            if backend.shared.host_query_reset {
                device.reset_query_pool(qp, 0, n);
            } else {
                device.cmd_reset_query_pool(cmd, qp, 0, n);
            }
        }
    }

    /// Dispatches recorded into this command buffer so far — the submit splitter's trigger.
    pub fn dispatches(&self) -> usize {
        self.dispatches.get()
    }

    /// Dispatches recorded through this recorder in all: the open command buffer's and those of
    /// every buffer it already submitted itself (a dispatch cut into ranges, `work_cut`). What a
    /// forward reports for the recorder it finishes with a blocking [`Self::finish`];
    /// `PendingSegment::dispatches` is the same total for one finished without waiting.
    pub fn total_dispatches(&self) -> usize {
        self.dispatches.get() + self.flushed_dispatches.get()
    }

    /// This command buffer as a failed wait names it.
    fn submit_desc(&self) -> SubmitDesc {
        SubmitDesc {
            dispatches: self.dispatches.get(),
            first: self.first_op.get(),
            last: self.last_op.get(),
        }
    }

    /// Disjoint-batch barrier suppression: while ON, recorded dispatches accumulate hazard state
    /// but emit NO pipeline barriers. For batches whose members are KNOWN to touch disjoint
    /// regions of the same buffers (the batched-MoE per-expert stage loop — 128 experts' gathers
    /// all write `xe`, each at its routed offset). Leave the batch's FIRST dispatch unsuppressed
    /// so the stage orders after its producers, and turn suppression OFF after the batch (the
    /// next normal dispatch then fences the whole batch with ONE barrier).
    pub fn suppress_sync(&self, on: bool) {
        self.suppress.set(on);
    }

    /// The next dispatch computes in `p` (the precision report, `crate::precision`). Each dispatch of
    /// matrix or attention arithmetic is preceded by it where its kernel is chosen; the mark is
    /// taken by the one dispatch after it.
    pub(crate) fn math(&self, p: Precision) {
        if self.math_on {
            self.be
                .precision_log()
                .mark_next(crate::precision::Mark::Math(p));
        }
    }

    /// The next dispatch does no matrix or attention arithmetic of its own but rounds what it
    /// writes as `r` (an activation quantize, an f16 store, a KV store or dequantize): the
    /// precision log holds the dispatches that read it to their declared precision.
    pub(crate) fn rounds(&self, r: Rounds) {
        if self.math_on {
            self.be
                .precision_log()
                .mark_next(crate::precision::Mark::Rounds(r));
        }
    }

    /// The open op's later dispatches lower `part` of it (a routed-expert FFN's router or expert
    /// GEMMs), until the op closes.
    pub(crate) fn op_part(&self, part: Part) {
        if self.math_on {
            self.be.precision_log().set_part(part);
        }
    }

    /// The next dispatch does no matrix or attention arithmetic of its own and rounds nothing (a
    /// reduce or combine, plumbing): [`Self::math`]'s counterpart, so a dispatch with no mark
    /// shows as untagged in the precision report.
    pub(crate) fn neutral(&self) {
        if self.math_on {
            self.be
                .precision_log()
                .mark_next(crate::precision::Mark::Neutral);
        }
    }

    /// Override the label of the NEXT dispatch's timestamp (INFR_PROF_OPS). Consumed once — a
    /// pre-set override wins over the automatic kernel-name label AND over the shape itemizers
    /// below. No-op without prof_ops.
    pub fn label_next(&self, label: &'static str) {
        if self.prof_ops {
            self.next_label.set(Some(label));
        }
    }

    /// Shape-itemize the next GEMV-class dispatch: with INFR_PROF_OP_SHAPES set (on top of
    /// INFR_PROF_OPS), its label becomes `kind:mM:in_fxout_f` (e.g. `mmvr:m4:1536x24576`) instead of
    /// the bare kernel name, splitting the bucket per route and per projection shape. This is
    /// what made the E2B pp4 63%-GEMV attribution actionable (llama.cpp's perf logger itemizes
    /// per shape; a flat bucket didn't). A pending `label_next` override wins. Profiling-only:
    /// without `op_shapes` this does nothing at all — no format, no lock, no allocation.
    fn label_gemv(&self, kind: &'static str, rows: usize, in_f: usize, out_f: usize) {
        if self.op_shapes && self.next_label.get().is_none() {
            let s = intern_label(format!("{kind}:m{rows}:{in_f}x{out_f}"));
            self.next_label.set(Some(s));
        }
    }

    /// Shape-itemize the next GEMM-class dispatch (`kernel:mM:kxn` under INFR_PROF_OP_SHAPES —
    /// same rationale as [`label_gemv`](Self::label_gemv)). Profiling-only; zero work when
    /// `op_shapes` is off.
    fn label_gemm(&self, kernel: &'static str, m: usize, k: usize, n: usize) {
        if self.op_shapes && self.next_label.get().is_none() {
            let s = intern_label(format!("{kernel}:m{m}:{k}x{n}"));
            self.next_label.set(Some(s));
        }
    }

    /// Sets per descriptor-pool tranche.
    const DESC_POOL_MAX_SETS: u32 = 4096;
    /// Upper bound on STORAGE_BUFFER bindings any single recorded dispatch uses (the widest kernel
    /// binds ≤ ~9; 12 leaves headroom). The tranche is sized so its sets and its descriptors
    /// exhaust TOGETHER: a set-count-limited pool with fewer descriptors (the old
    /// `descriptor_count: 16384` against `max_sets: 4096` = 4 descriptors/set) ran dry on
    /// descriptors at ~2048 heavily-bound sets — half its set capacity — doubling how often
    /// `alloc_set` has to grow the chain.
    const DESC_POOL_MAX_BINDINGS_PER_SET: u32 = 12;

    /// Create one descriptor pool tranche (the chain grows by these on exhaustion).
    fn new_desc_pool(device: &ash::Device) -> Result<vk::DescriptorPool> {
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: Self::DESC_POOL_MAX_SETS * Self::DESC_POOL_MAX_BINDINGS_PER_SET,
        }];
        unsafe {
            device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(Self::DESC_POOL_MAX_SETS)
                    .pool_sizes(&pool_sizes),
                None,
            )
        }
        .map_err(|e| be(format!("create recorder pool: {e}")))
    }

    /// Allocate a descriptor set from the active pool, growing the chain when it runs dry.
    fn alloc_set(&self, layout: vk::DescriptorSetLayout) -> vk::DescriptorSet {
        let device = &self.be.shared.device;
        let try_alloc = |pool: vk::DescriptorPool| unsafe {
            device.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(std::slice::from_ref(&layout)),
            )
        };
        let cur = *self.pools.borrow().last().expect("≥1 descriptor pool");
        match try_alloc(cur) {
            Ok(sets) => sets[0],
            Err(vk::Result::ERROR_OUT_OF_POOL_MEMORY | vk::Result::ERROR_FRAGMENTED_POOL) => {
                let fresh = Self::new_desc_pool(device).expect("grow descriptor pool");
                self.pools.borrow_mut().push(fresh);
                try_alloc(fresh).expect("alloc descriptor set (fresh pool)")[0]
            }
            Err(e) => panic!("alloc descriptor set: {e}"),
        }
    }

    /// Query-pool capacity (timestamps per recorder). Stamps past `MAX_TS - 1` (one slot is
    /// reserved for the closing timestamp in `finish`) are dropped and counted.
    const MAX_TS: u32 = 65536;

    /// Record a profiling timestamp (BOTTOM_OF_PIPE) tagged with an op label, if INFR_PROF_OPS.
    /// Called automatically at the dispatch chokepoints with the kernel name — op methods no
    /// longer stamp by hand (use [`label_next`](Self::label_next) to override a too-generic
    /// kernel name).
    fn stamp(&self, label: &'static str, buffers: &[vk::DescriptorBufferInfo], n_out: usize) {
        // Every dispatch funnels through here, so this is also where the recorder counts them —
        // the submit splitter (`Recorder::dispatches`) needs the count whether or not INFR_PROF_OPS
        // is on — and where the precision log files them, with the buffers they bind.
        self.dispatches.set(self.dispatches.get() + 1);
        if self.math_on {
            let mut keys = [(0u64, 0u64); MAX_DISPATCH_BINDINGS];
            for (k, b) in keys.iter_mut().zip(buffers) {
                *k = (vk::Handle::as_raw(b.buffer), b.offset);
            }
            self.be
                .precision_log()
                .dispatched(label, &keys[..buffers.len()], n_out);
        }
        if self.first_op.get().is_none() {
            self.first_op.set(Some(label));
        }
        self.prev_last_op.set(self.last_op.replace(Some(label)));
        if !self.prof_ops {
            return;
        }
        let label = self.next_label.take().unwrap_or(label);
        let idx = self.ts_labels.borrow().len() as u32;
        if idx >= Self::MAX_TS - 1 {
            self.ts_dropped.set(self.ts_dropped.get() + 1);
            return;
        }
        unsafe {
            self.be.shared.device.cmd_write_timestamp(
                self.cmd.get(),
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.query_pool,
                idx,
            );
        }
        self.ts_labels.borrow_mut().push(label);
    }

    /// Emit a global compute/transfer barrier only if `reads`/`writes` collide with work recorded
    /// since the last barrier (RAW / WAR / WAW). Independent dispatches then overlap on the GPU.
    /// `dst_transfer` = this op consumes via a transfer (copy) rather than a compute shader.
    /// Returns once any required barrier is recorded; updates the hazard-tracking sets.
    fn sync(&self, reads: &[vk::Buffer], writes: &[vk::Buffer], dst_transfer: bool) {
        if self.no_barrier {
            return;
        }
        // Suppressed (disjoint-batch) dispatch: accumulate the hazard state but emit NO barrier —
        // the caller guarantees this dispatch touches only regions disjoint from the batch's other
        // members (per-expert MoE stage loop). The batch's first dispatch runs unsuppressed, so
        // the stage as a whole still orders after its producers; the NEXT unsuppressed dispatch
        // sees the accumulated dirty state and fences the whole batch at once.
        if self.suppress.get() {
            self.dirty_reads.borrow_mut().extend(reads.iter().copied());
            self.dirty_writes
                .borrow_mut()
                .extend(writes.iter().copied());
            return;
        }
        let dw = self.dirty_writes.borrow();
        let dr = self.dirty_reads.borrow();
        let raw = self.full_barrier || reads.iter().any(|b| dw.contains(b));
        let waw = writes.iter().any(|b| dw.contains(b));
        let war = writes.iter().any(|b| dr.contains(b));
        drop(dw);
        drop(dr);
        if raw || waw || war {
            // Access flags must only name flags supported by a stage present in the paired stage
            // mask (VUID-vkCmdPipelineBarrier-srcAccessMask-02815 / -dstAccessMask-02816) — e.g.
            // TRANSFER_WRITE/TRANSFER_READ are only valid alongside PipelineStageFlags::TRANSFER.
            // The old code set the access masks unconditionally (always including the TRANSFER
            // bits) while only conditionally widening the STAGE masks, so a pure compute→compute
            // barrier (the common case) claimed TRANSFER_WRITE/TRANSFER_READ access against a
            // COMPUTE_SHADER-only stage mask — a real spec violation RADV tolerates but Intel's
            // Mesa ANV validation layer (and, per spec, any conformant driver) rejects. Build both
            // masks from the SAME conditions so they can never drift apart again.
            let mut src = vk::PipelineStageFlags::COMPUTE_SHADER;
            let mut src_access = vk::AccessFlags::SHADER_WRITE;
            if self.dirty_transfer.get() {
                src |= vk::PipelineStageFlags::TRANSFER;
                src_access |= vk::AccessFlags::TRANSFER_WRITE;
            }
            let mut dst = vk::PipelineStageFlags::COMPUTE_SHADER;
            let mut dst_access = vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE;
            if dst_transfer {
                dst |= vk::PipelineStageFlags::TRANSFER;
                dst_access |= vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE;
            }
            if self.indirect_pending.get() {
                // The consumer reads GPU-written dispatch args: cover the indirect-command read.
                dst |= vk::PipelineStageFlags::DRAW_INDIRECT;
                dst_access |= vk::AccessFlags::INDIRECT_COMMAND_READ;
            }
            let mb = vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access);
            unsafe {
                self.be.shared.device.cmd_pipeline_barrier(
                    self.cmd.get(),
                    src,
                    dst,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            self.dirty_writes.borrow_mut().clear();
            self.dirty_reads.borrow_mut().clear();
            self.dirty_transfer.set(false);
            *self.barriers.borrow_mut() += 1;
        }
        self.dirty_reads.borrow_mut().extend(reads.iter().copied());
        self.dirty_writes
            .borrow_mut()
            .extend(writes.iter().copied());
    }

    fn dispatch(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        groups: u32,
    ) {
        self.dispatch3(k, buffers, n_out, push, groups, 1, 1);
    }

    /// The spec-guaranteed-minimum `VkPhysicalDeviceLimits::maxComputeWorkGroupCount[0]` (every
    /// conformant Vulkan implementation supports at least this many workgroups in dimension 0).
    /// Used as the safe split point below rather than threading the ACTUAL queried device limit
    /// through every GEMV call site — RDNA3/most desktop GPUs report a much larger x-limit, but an
    /// Intel A770 (Mesa ANV) enforces exactly the guaranteed minimum, and a wide GEMV (a
    /// ~150k-vocab lm_head, or `rows * gate_up_intermediate` at multi-row prefill) can dispatch
    /// past it in one dimension — the segfault-adjacent bug this splits around.
    pub(crate) const MAX_GROUP_COUNT_X: u32 = 65_535;

    /// Dispatch a FLAT `n`-workgroup 1-D grid, splitting into a safe 2-D grid
    /// (`MAX_GROUP_COUNT_X` × `ceil(n / MAX_GROUP_COUNT_X)`) whenever `n` would otherwise exceed
    /// the guaranteed limit. Every paired shader recovers the flat index as
    /// `gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x` (identical to `gl_WorkGroupID.x`
    /// when `gy == 1`, i.e. a total no-op for every dispatch that already fit in one dimension) and
    /// bounds-checks it against the true element count, since `gx * gy` can overshoot `n` when
    /// `n` isn't a multiple of `gx` — those padding workgroups must return immediately without
    /// touching any buffer. The split is taken on every device, not only those that enforce the
    /// guaranteed minimum, and real shapes reach it: a dense 4096-wide model's default prefill
    /// chunk already gives `quant_q8` a wider grid.
    fn dispatch_wide(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        n: u32,
    ) {
        let (gx, gy) = Self::wide_grid(n, Self::split_point_x());
        if gy == 1 {
            self.dispatch3(k, buffers, n_out, push, gx, 1, 1);
        } else {
            let max_x = gx;
            if self.be.cfg().debug.wide_dispatch {
                tracing::info!(
                    "[infr] dispatch_wide SPLIT kernel={:?} n={n} -> gx={max_x} gy={gy}",
                    k.name,
                );
            }
            #[cfg(test)]
            tests::WIDE_SPLITS.with(|c| c.set(c.get() + 1));
            self.dispatch3(k, buffers, n_out, push, max_x, gy, 1);
        }
    }

    /// The `(x, y)` grid [`dispatch_wide`](Self::dispatch_wide) records for `n` workgroups with the
    /// x dimension capped at `max_x`: `(n, 1)` when it fits, else `max_x` columns and as many rows
    /// as cover `n` (the last row's tail being padding workgroups).
    pub(crate) fn wide_grid(n: u32, max_x: u32) -> (u32, u32) {
        if n <= max_x {
            (n, 1)
        } else {
            (max_x, n.div_ceil(max_x))
        }
    }

    /// Where [`dispatch_wide`](Self::dispatch_wide) splits: always
    /// [`MAX_GROUP_COUNT_X`](Self::MAX_GROUP_COUNT_X) outside this crate's unit tests. Those can
    /// lower it, because a device whose real limit is far above the guaranteed minimum (RADV)
    /// never splits a grid small enough to test, so neither the split nor the paired shader's
    /// index recovery would otherwise run.
    pub(crate) fn split_point_x() -> u32 {
        #[cfg(test)]
        if let Some(x) = tests::WIDE_SPLIT_AT.with(std::cell::Cell::get) {
            return x;
        }
        Self::MAX_GROUP_COUNT_X
    }

    /// Bind `k`'s pipeline and all of `buffers` to descriptor set 0. `VK_KHR_push_descriptor`
    /// (when the device has it) records the bindings straight into the command buffer with one
    /// `cmd_push_descriptor_set` call — no host-side descriptor-pool allocation or
    /// `vkUpdateDescriptorSets` syscall, which the pooled path below pays on EVERY dispatch. That
    /// per-dispatch churn measured as a real chunk of the host-side (non-GPU-timestamped) gap at
    /// small-m shapes (many-op graphs where GPU busy time is small — class 4 in
    /// docs/perf/playbook.md's bottleneck taxonomy). Falls back to the pooled alloc_set +
    /// update_descriptor_sets + cmd_bind_descriptor_sets sequence when the extension is
    /// unavailable; `k.ds_layout` was built to match (see `ops.rs`).
    fn bind_descriptors(&self, k: ComputeKernel, buffers: &[vk::DescriptorBufferInfo]) {
        let device = &self.be.shared.device;
        unsafe {
            device.cmd_bind_pipeline(self.cmd.get(), vk::PipelineBindPoint::COMPUTE, k.pipeline)
        };
        let n = buffers.len();
        debug_assert!(
            n <= MAX_DISPATCH_BINDINGS,
            "dispatch binds {n} buffers; raise MAX_DISPATCH_BINDINGS (currently {MAX_DISPATCH_BINDINGS})"
        );
        // Stack-built descriptor writes (binding counts are statically ≤ ~9) — no per-dispatch
        // `Vec` heap churn on this host-bound recording path (a batched MoE prefill chunk records
        // tens of thousands of dispatches).
        let mut ds_writes: [vk::WriteDescriptorSet; MAX_DISPATCH_BINDINGS] =
            std::array::from_fn(|_| vk::WriteDescriptorSet::default());
        if let Some(pd) = &self.be.shared.push_descriptor {
            for i in 0..n {
                ds_writes[i] = vk::WriteDescriptorSet::default()
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffers[i..i + 1]);
            }
            unsafe {
                pd.cmd_push_descriptor_set(
                    self.cmd.get(),
                    vk::PipelineBindPoint::COMPUTE,
                    k.pipeline_layout,
                    0,
                    &ds_writes[..n],
                );
            }
        } else {
            let set = self.alloc_set(k.ds_layout);
            for i in 0..n {
                ds_writes[i] = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffers[i..i + 1]);
            }
            unsafe {
                device.update_descriptor_sets(&ds_writes[..n], &[]);
                device.cmd_bind_descriptor_sets(
                    self.cmd.get(),
                    vk::PipelineBindPoint::COMPUTE,
                    k.pipeline_layout,
                    0,
                    &[set],
                    &[],
                );
            }
        }
    }

    /// Like [`Self::dispatch`], but the workgroup count comes from `args` (a GPU-written
    /// `[gx,gy,gz]` u32 triple at offset 0 — vkCmdDispatchIndirect). `args` joins the hazard reads
    /// so the barrier after its producer covers the indirect-command read (the barrier's dst stage
    /// widens to DRAW_INDIRECT whenever an indirect consumer follows).
    fn dispatch_indirect(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        args: vk::Buffer,
        args_off: u64,
    ) {
        // Auto-label (INFR_PROF_OPS): every dispatch stamps a timestamp tagged with its kernel name
        // — the chokepoint knows the kernel, so no op method needs a manual stamp call. Placed
        // before `sync` so a barrier's cost lands in the op it fences (same as the old
        // stamp-at-op-start convention). One `prof_ops` branch when profiling is off.
        self.stamp(k.name, buffers, n_out);
        let stale = self.work_next.take();
        debug_assert!(
            stale.is_none(),
            "an indirect dispatch was tagged for the work bound"
        );
        let n = buffers.len();
        debug_assert!(
            n <= MAX_DISPATCH_BINDINGS,
            "indirect dispatch binds {n} buffers"
        );
        let split = n - n_out;
        // Stack scratch (no per-dispatch `Vec`): reads get `args` appended (the indirect-command
        // read joins the hazard reads), writes are the trailing `n_out` bindings.
        let mut all_reads: [vk::Buffer; MAX_DISPATCH_BINDINGS + 1] =
            [vk::Buffer::null(); MAX_DISPATCH_BINDINGS + 1];
        for (i, b) in buffers[..split].iter().enumerate() {
            all_reads[i] = b.buffer;
        }
        all_reads[split] = args;
        let mut write_bufs: [vk::Buffer; MAX_DISPATCH_BINDINGS] =
            [vk::Buffer::null(); MAX_DISPATCH_BINDINGS];
        for (i, b) in buffers[split..].iter().enumerate() {
            write_bufs[i] = b.buffer;
        }
        self.indirect_pending.set(true);
        self.sync(&all_reads[..split + 1], &write_bufs[..n_out], false);
        self.indirect_pending.set(false);
        self.bind_descriptors(k, buffers);
        let device = &self.be.shared.device;
        unsafe {
            if k.push_size > 0 {
                device.cmd_push_constants(
                    self.cmd.get(),
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            device.cmd_dispatch_indirect(self.cmd.get(), args, args_off);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn dispatch3(
        &self,
        k: ComputeKernel,
        buffers: &[vk::DescriptorBufferInfo],
        n_out: usize,
        push: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        // Auto-label (INFR_PROF_OPS): see `dispatch_indirect` — kernel-name timestamp per dispatch.
        self.stamp(k.name, buffers, n_out);
        // The last `n_out` bound buffers are outputs; the rest are inputs. Inputs keep in-place
        // buffers (e.g. rope x==y) so a RAW from a prior op is still seen. Handles are copied into
        // one stack array (no per-dispatch `Vec`); reads/writes are then just subslices of it.
        let n = buffers.len();
        debug_assert!(n <= MAX_DISPATCH_BINDINGS, "dispatch binds {n} buffers");
        let split = n - n_out;
        let mut handles: [vk::Buffer; MAX_DISPATCH_BINDINGS] =
            [vk::Buffer::null(); MAX_DISPATCH_BINDINGS];
        for (i, b) in buffers.iter().enumerate() {
            handles[i] = b.buffer;
        }
        self.sync(&handles[..split], &handles[split..n], false);
        self.bind_descriptors(k, buffers);
        let device = &self.be.shared.device;

        unsafe {
            if k.push_size > 0 {
                device.cmd_push_constants(
                    self.cmd.get(),
                    k.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
        }
        #[cfg(test)]
        note_test_grid(k.name, [gx, gy, gz]);
        self.record_dispatch(k, buffers, push, [gx, gy, gz]);
    }

    /// `&dyn Buffer` → `vk::DescriptorBufferInfo` — the SOLE choke point every dispatch call site in
    /// this file goes through before a buffer lands in a descriptor binding. An ordinary buffer
    /// binds `(offset=0, range=WHOLE_SIZE)` as always. A resident-BDA sub-tensor (`Buffer::device_addr`
    /// returns `Some`) is a logical byte range of a shared multi-GiB arena block — a `WHOLE_SIZE`
    /// bind would describe the whole BLOCK, not the tensor, so instead this binds the tensor's own
    /// `(sub_offset, range)`. The range is padded up to the next 256-byte word (some kernels read
    /// weight bytes as packed u32 words via the byte chokepoint `rb()`, which would clip the last
    /// partial word at a tight `range = size`) and clamped to the block's own end so it never reads
    /// past the arena's real allocation — the 256-byte pad can't run into a LATER tensor's data
    /// either, since the bump allocator aligns every sub-tensor start to that same 256 bytes. Every
    /// range fits `u32` (checked below): a tensor whose range would exceed 4 GiB cannot be bound at
    /// all (`maxStorageBufferRange` caps it) and must go via the `-DSTREAMED` device-address twin
    /// instead — see `Buffer::device_addr`'s doc and `Backing::BdaSub`.
    /// `&dyn Buffer` → `&VkBuffer` for the recorder's binding/handle helpers, PANICKING on a
    /// foreign buffer.
    ///
    /// The crate-level [`as_vk_buf`] is fallible (a checked `Any` downcast) precisely so a
    /// mis-routed buffer — `infr multi` runs several backends in one process — is a clean error
    /// instead of a reinterpreted pointer handed to the driver. The recorder cannot take that
    /// `Result` all the way out: `vkb` alone appears at ~360 sites, nearly all of them inside
    /// `&[vk::DescriptorBufferInfo]` array literals in dispatch bodies, and there is no error
    /// channel in that expression position. So the fallibility stops HERE, in one place, and turns
    /// into a panic that carries `as_vk_buf`'s full message.
    ///
    /// That is still the whole point of the change: the failure moves from silent memory
    /// corruption (a foreign struct's leading bytes read as a `vk::Buffer` handle + offsets, then
    /// dispatched — undiagnosable, arbitrarily far from the routing bug) to an immediate, named
    /// abort at the exact buffer that was mis-routed. Cost on the success path is one `TypeId`
    /// compare; the message is only formatted in the failure branch.
    fn vk_of(b: &dyn Buffer) -> &VkBuffer {
        match as_vk_buf(b) {
            Ok(v) => v,
            Err(e) => panic!("recorder: {e}"),
        }
    }

    fn vkb(b: &dyn Buffer) -> vk::DescriptorBufferInfo {
        let vb = Self::vk_of(b);
        let Backing::BdaSub(block) = &vb.backing else {
            return vk::DescriptorBufferInfo {
                buffer: vb.buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            };
        };
        let block_len = block.buf.size as u64;
        let range = (vb.size as u64)
            .next_multiple_of(256)
            .min(block_len - vb.sub_offset as u64);
        // Checked in RELEASE too, and against the limit this DEVICE reported rather than the 4 GiB
        // a `u32` range field could hold (see `crate::max_storage_buffer_range`): a bind past
        // `maxStorageBufferRange` is a VUID violation whose consequence is whatever the driver
        // does with an out-of-range descriptor, and the old debug-only assert never ran in the
        // builds that ship. One compare on a path that already does two.
        let range_cap = crate::max_storage_buffer_range() as u64;
        // This device's limit sits far above every tensor a test can allocate, so the unit tests
        // lower it on their own thread to see the assert fire.
        #[cfg(test)]
        let range_cap = tests::VKB_RANGE_CAP
            .with(std::cell::Cell::get)
            .unwrap_or(range_cap);
        assert!(
            range <= range_cap,
            "resident-BDA sub-tensor range ({range} bytes) exceeds this device's \
             maxStorageBufferRange ({range_cap}) — this tensor must be read through its 64-bit \
             device_addr() via a -DSTREAMED twin, never bound as a descriptor"
        );
        vk::DescriptorBufferInfo {
            buffer: vb.buffer,
            offset: vb.sub_offset as u64,
            range,
        }
    }

    /// `b` at the handle and offset [`Self::vkb`] binds it at, without its range checks: how a
    /// transfer names the buffer it writes to the precision log.
    fn bound_at(b: &dyn Buffer) -> vk::DescriptorBufferInfo {
        let vb = Self::vk_of(b);
        vk::DescriptorBufferInfo {
            buffer: vb.buffer,
            offset: vb.precision_key().1,
            range: vk::WHOLE_SIZE,
        }
    }

    /// [`Self::vkb`] with a leading f32-element offset, for binding one OUTPUT-row sub-range of an
    /// ordinary activation buffer (`x` / residual / `y`) during chunked dense dispatch (see
    /// [`Self::dispatch_gemv_chunked`]). The byte offset stays 256-byte aligned by construction —
    /// chunk starts are [`BDA_CHUNK_ROW_ALIGN`]-aligned and, at m>1, `in_f`/`out_f` are asserted
    /// multiples of that alignment — so it meets any device's `minStorageBufferOffsetAlignment`
    /// (Vulkan spec max 256). `elem_off == 0` reproduces [`Self::vkb`] exactly for an ordinary
    /// buffer, keeping the no-chunk fast path byte-identical. Never called on a resident-BDA weight
    /// sub-tensor (those are read by 64-bit address, not bound).
    fn vkb_off(b: &dyn Buffer, elem_off: usize) -> vk::DescriptorBufferInfo {
        let vb = Self::vk_of(b);
        debug_assert!(
            !matches!(vb.backing, Backing::BdaSub(_)),
            "vkb_off is for ordinary activation buffers, not resident-BDA weight sub-tensors"
        );
        vk::DescriptorBufferInfo {
            buffer: vb.buffer,
            offset: (elem_off as u64) * 4,
            range: vk::WHOLE_SIZE,
        }
    }

    /// [`Self::vkb`] starting `byte_off` bytes into an ordinary activation buffer, for binding one
    /// row-range of a batch. A non-zero offset must be a multiple of [`STORAGE_OFFSET_ALIGN`].
    fn vkb_bytes(b: &dyn Buffer, byte_off: usize) -> vk::DescriptorBufferInfo {
        if byte_off == 0 {
            return Self::vkb(b);
        }
        assert!(
            byte_off.is_multiple_of(STORAGE_OFFSET_ALIGN),
            "row-range binding offset {byte_off} is not device-aligned"
        );
        vk::DescriptorBufferInfo {
            offset: byte_off as u64,
            ..Self::vkb_off(b, 0)
        }
    }

    /// Chunked twin of one `dispatch_wide` GEMV: when a `[out_f, in_f]` dense weight (at the
    /// default caps only lm_head/embed) breaches a u32 addressing cap, split the dispatch into
    /// output-row chunks — each under BOTH caps, its weight read from the pre-offset base
    /// `arena_addr + chunk.byte_off` (u64 base, u32 in-kernel indices, NO widening) — and, at m>1,
    /// into single input rows so every sub-dispatch writes a CONTIGUOUS slice of `y` bound at its
    /// own offset. Bitwise-identical to the single big dispatch: each output row's dot-product
    /// reduction is independent of how the output rows are partitioned across dispatches. The
    /// caller has already ruled out the no-chunk case with [`bda_gemv_needs_chunk`], so this only
    /// runs on a genuinely over-cap projection.
    /// `residual` present ⇒ the fused-add binding order `[filler, x, residual, y]`; absent ⇒
    /// `[filler, x, y]`. `grid(chunk_n)` gives the workgroup count for a `chunk_n`-row chunk at ONE
    /// input row. `push` carries `in_f` (`[4..8]`) unchanged; this overwrites `rows` (`[0..4]` →
    /// 1), `out_f` (`[8..12]`), `w_base` (`[12..16]`) and the arena base (`[16..24]`).
    #[allow(clippy::too_many_arguments)]
    fn dispatch_gemv_chunked(
        &self,
        k: ComputeKernel,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        mut push: [u8; 24],
        grid: impl Fn(u32) -> u32,
    ) {
        let (elem_cap, byte_cap) = self.chunk_caps();
        let chunks = bda_out_f_chunks(dtype, in_f, out_f, w_base, elem_cap, byte_cap)
            .expect("chunked dense GEMV cannot split this weight");
        if rows > 1 {
            // Per-row binding offsets (r*in_f for x, r*out_f for y/residual) must stay
            // 256-byte aligned; the chunk-start alignment only covers o0.
            assert!(
                in_f.is_multiple_of(BDA_CHUNK_ROW_ALIGN)
                    && out_f.is_multiple_of(BDA_CHUNK_ROW_ALIGN),
                "chunked dense GEMV at m>1 needs in_f/out_f multiples of {BDA_CHUNK_ROW_ALIGN} to \
                 keep every per-row binding offset device-aligned (in_f={in_f}, out_f={out_f})"
            );
        }
        if self.be.cfg().debug.bda_chunk {
            tracing::info!(
                "[infr] dispatch_gemv_chunked {dtype:?} rows={rows} in_f={in_f} out_f={out_f} \
                 -> {} chunks (caps: elems {elem_cap}, bytes {byte_cap})",
                chunks.len(),
            );
        }
        // Each sub-dispatch is a single input row.
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        // Every sub-dispatch runs the one kernel the caller marked (the precision report).
        let mark = self
            .math_on
            .then(|| self.be.precision_log().pending())
            .flatten();
        for r in 0..rows {
            for c in &chunks {
                if let Some(m) = mark {
                    self.be.precision_log().mark_next(m);
                }
                let base = arena_addr + c.byte_off;
                push[8..12].copy_from_slice(&(c.n as u32).to_ne_bytes());
                push[12..16].copy_from_slice(&(c.w_base as u32).to_ne_bytes());
                push[16..20].copy_from_slice(&(base as u32).to_ne_bytes());
                push[20..24].copy_from_slice(&((base >> 32) as u32).to_ne_bytes());
                let out_off = r * out_f + c.o0;
                let xb = Self::vkb_off(x, r * in_f);
                let yb = Self::vkb_off(y, out_off);
                match residual {
                    Some(res) => self.dispatch_wide(
                        k,
                        &[Self::vkb(x), xb, Self::vkb_off(res, out_off), yb],
                        1,
                        &push,
                        grid(c.n as u32),
                    ),
                    None => {
                        self.dispatch_wide(k, &[Self::vkb(x), xb, yb], 1, &push, grid(c.n as u32))
                    }
                }
            }
        }
    }

    /// `&dyn Buffer` → raw `vk::Buffer` handle, for the few call sites that consume the handle with
    /// EXPLICIT byte offsets rather than a descriptor binding: `dispatch_indirect`'s `args` buffer
    /// (`vkCmdDispatchIndirect`), [`Self::copy`] (`vkCmdCopyBuffer`), and [`Self::zero`]
    /// (`vkCmdFillBuffer`). Unlike `vkb`, no sub-range is encoded in the return value — each of
    /// those call sites is responsible for adding the buffer's `sub_offset` into its own offset
    /// arithmetic (a resident-BDA sub-tensor's logical byte 0 lives at `sub_offset` within the
    /// shared arena block; `args` is always ordinary scratch, so `dispatch_indirect` skips it).
    fn vk_handle(b: &dyn Buffer) -> vk::Buffer {
        Self::vk_of(b).buffer
    }

    /// Pinned subgroup size for the decode GEMV/reduction family (`caps.sg_pref`: 16 on Intel,
    /// 32 everywhere else — see the caps field doc). Every other pinned kernel stays at 32.
    fn sgp(&self) -> u32 {
        self.be.caps().sg_pref
    }

    /// Whether the decode GEMV family should use its `-DSG=16` SPIR-V twins (`sg_pref == 16`).
    fn sg16(&self) -> bool {
        self.sgp() == 16
    }

    /// E2B per-layer inp_gate: fused f32 GEMV + GELU activation * strided up-read.
    /// `dst[r,o] = gelu(sum_k x[r,k] * w[o,k]) * up[up_off + r*up_stride + o]`.
    /// Scalar MROW=4 kernel computing the same math as a separate Linear(f32) + GatedAct(gelu,
    /// stride). Not claimed bit-identical to that pair: each output is reduced over a
    /// shared-memory tree, in a different order from the f32 GEMV's reduction.
    /// Resident-BDA route: `w.device_addr()` `Some` forks to the `-DSTREAMED` twin (the only
    /// weight build — see [`Self::e2b_gate_at`]'s doc).
    pub fn e2b_gate(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        up: &dyn Buffer,
        up_off: usize,
        up_stride: usize,
        y: &dyn Buffer,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: e2b_gate requires a u64 BDA device address");
        self.e2b_gate_at(arena_addr, x, up, up_off, up_stride, y, m, in_f, out_f);
    }

    /// Arena-addressed body of [`Self::e2b_gate`] (weight read through a typed 64-bit
    /// buffer_reference — see `shaders/e2b_gate.comp`'s STREAMED doc). Binding 0 (the old
    /// resident build's weight SSBO) takes a harmless FILLER (`x`). Production routes here
    /// through [`Self::e2b_gate`] (the weight's own BDA address); parity tests call it directly
    /// with an explicit arena address.
    pub fn e2b_gate_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        up: &dyn Buffer,
        up_off: usize,
        up_stride: usize,
        y: &dyn Buffer,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let k = self
            .be
            .kernel("e2b_gate", crate::gemm::e2b_gate_spv(), 4, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(up_off as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(up_stride as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = out_f as u32 * (m as u32).div_ceil(4);
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(up), Self::vkb(y)],
            1,
            &push,
            groups,
        );
    }

    /// Probe-only sequential-read kernel (`bw_scan.comp`): every thread streams consecutive vec4
    /// words, so the read is one linear run and the result is this device's read-only bandwidth
    /// ceiling. Nothing in production dispatches it.
    pub fn bw_scan_at(&self, src: &dyn Buffer, dst: &dyn Buffer, n_vec4: usize, groups: usize) {
        let kern = self.be.kernel("bw_scan", crate::gemm::bw_scan_spv(), 2, 4);
        let mut push = [0u8; 4];
        push[0..4].copy_from_slice(&(n_vec4 as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            groups as u32,
        );
    }

    /// Probe-only checksum read (`bw_check.comp`): [`Self::bw_scan_at`]'s linear read, folded into
    /// a position-dependent integer checksum per thread, so the placement probe (`uma_probe.rs`)
    /// can check what the device read while it times the read. Nothing in production dispatches
    /// it.
    #[cfg(test)]
    pub(crate) fn bw_check_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n_vec4: usize,
        groups: usize,
    ) {
        let kern = self
            .be
            .kernel("bw_check", crate::gemm::bw_check_spv(), 2, 4);
        let mut push = [0u8; 4];
        push[0..4].copy_from_slice(&(n_vec4 as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            groups as u32,
        );
    }

    /// What [`Self::bw_check_at`] leaves per thread over the first `n_vec4` vec4s of `words` at
    /// `groups` workgroups of 256: the host's side of the probes' checksum comparison.
    #[cfg(test)]
    pub(crate) fn bw_check_expected(words: &[u32], n_vec4: usize, groups: usize) -> Vec<[u32; 4]> {
        let threads = groups * 256;
        let mut out = vec![[0u32; 4]; threads];
        for (i, v) in words[..n_vec4 * 4].as_chunks::<4>().0.iter().enumerate() {
            for (o, w) in out[i % threads].iter_mut().zip(v) {
                *o ^= w.wrapping_add(i as u32);
            }
        }
        out
    }

    /// The last-level cache sweep's read (`bw_check.comp` built with `-DSWEEP`): `passes` reads of
    /// the first `n_vec4` words of `src` in one dispatch (see `crate::llc`).
    pub(crate) fn bw_sweep_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n_vec4: usize,
        passes: usize,
        groups: usize,
    ) {
        let kern = self
            .be
            .kernel("bw_sweep", crate::gemm::bw_sweep_spv(), 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_vec4 as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(passes as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            groups as u32,
        );
    }

    /// Gather + dequantize embedding rows (`Op::EmbedGather`): `dst[r,:] = table[ids[r],:] *
    /// scale`. One workgroup per row; per-format decode from native_decode.glsl. Caller gates on
    /// `crate::gemm::embed_gather_kernel_name`. Refuses a table that needs the 64-bit row fold
    /// (see `embed_gather_folds`) but whose row stride is not word-aligned.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather(
        &self,
        dtype: infr_core::DType,
        table: &dyn Buffer,
        ids: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        scale: f32,
    ) -> Result<()> {
        let arena_addr = table
            .device_addr()
            .expect("resident-BDA weight: embed_gather requires a u64 BDA embedding table address");
        // A table past the u32 addressing caps (a 256k-vocab frontier model; see
        // `embed_gather_folds`) would wrap the shader's u32 row base or its byte offsets — pass the
        // row byte stride so it folds `ids` into the 64-bit table base instead (issue #77). Every
        // current table fits u32 → `row_bytes = 0` → the shader keeps its original element-offset
        // path, byte-identical (incl. gemma's non-word-aligned quant rows, which the 64-bit fold
        // could not honor). The fold requires a word-aligned row stride; a table that needs the
        // fold without one — or is forced onto it by lowered `INFR_BDA_CHUNK_*` caps — is refused.
        let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
        assert!(
            ne.is_multiple_of(block_elems),
            "embed_gather: table row (ne={ne}) is not a whole number of {dtype:?} blocks ({block_elems})"
        );
        let row_stride = (ne / block_elems) * block_bytes;
        let vocab = table.len_bytes() / row_stride.max(1);
        let row_bytes = if embed_gather_folds(vocab, ne, row_stride, self.chunk_caps()) {
            if !row_stride.is_multiple_of(4) {
                return Err(be(format!(
                    "embed_gather: a {dtype:?} table past the u32 addressing caps (vocab={vocab}, \
                     ne={ne}, or caps lowered by INFR_BDA_CHUNK_ELEMS / INFR_BDA_CHUNK_BYTES) has \
                     a non-word-aligned row stride ({row_stride} bytes) — the 64-bit row fold it \
                     needs would misalign the buffer_reference reads; this table is unsupported"
                )));
            }
            row_stride as u32
        } else {
            0 // fits u32: keep the original element-offset gather path
        };
        if row_bytes != 0 && self.be.cfg().debug.bda_chunk {
            tracing::info!(
                "[infr] embed_gather {dtype:?} vocab={vocab} ne={ne} -> 64-bit row-base fold \
                 (row_bytes={row_bytes})"
            );
        }
        self.embed_gather_at(
            dtype, arena_addr, ids, dst, rows, ne, scale, row_bytes, vocab,
        );
        Ok(())
    }

    /// `-DSTREAMED` twin of [`Self::embed_gather`] (slice A5 build-variant: see
    /// `crate::gemm::embed_gather_spv`). The token-embedding table is read from a
    /// resident `bufferDeviceAddress` arena instead of a bound SSBO — binding 0 (the resident
    /// build's weight SSBO) takes a harmless FILLER (`ids`) since the arena is never bound as a
    /// descriptor. `row_bytes` is the mode selector (0 = element-offset gather for a u32-fitting
    /// table; nonzero = 64-bit row-base fold for a table past the u32 addressing caps — see the
    /// `.comp` PC doc).
    /// `n_rows` is the table's row count: an id at or past it gathers a zero row instead of
    /// reading past the arena.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_gather_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        ids: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        scale: f32,
        row_bytes: u32,
        n_rows: usize,
    ) {
        // The shader gathers in whole 32-element sub-blocks (`nsub = ne / 32`), so a ragged tail of
        // `ne % 32` elements is left unwritten (uninitialized embedding rows) and `ne < 32` writes
        // nothing at all — the same silent-zeros class as the GEMV families, guarded the same way
        // (see [`assert_native_k`], which also says why this is a hard assert and not debug-only).
        assert_native_k("embed_gather_at (row width ne)", ne);
        let (name, spv) = crate::gemm::embed_gather_spv(dtype).expect("embed_gather streamed spv");
        let k = self.be.kernel(name, spv, 3, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&scale.to_ne_bytes());
        // Arena base BYTE address (lo/hi split — a uvec2 avoids the 8-byte push alignment a
        // uint64_t member forces; see native_weight_addr.glsl), appended before row_bytes.
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&row_bytes.to_ne_bytes());
        // Saturating: a table of 2^32 rows or more is never out of range by this test.
        push[24..28].copy_from_slice(&u32::try_from(n_rows).unwrap_or(u32::MAX).to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(ids), Self::vkb(ids), Self::vkb(dst)],
            1,
            &push,
            rows as u32,
        );
    }

    /// I32 lookup-table row gather (`gather_i32.comp`, `Op::GatherI32`):
    /// `dst[r, j] = table[ids[r], j]`, integers copied verbatim. One thread per output element.
    ///
    /// The table is BOUND (not read through the resident-BDA arena like [`Self::embed_gather`]'s):
    /// `ffn_gate_tid2eid` is `n_expert_used * n_vocab` dwords, far inside `maxStorageBufferRange`,
    /// which `Self::vkb` asserts for a resident-BDA sub-tensor anyway.
    pub fn gather_i32(
        &self,
        table: &dyn Buffer,
        ids: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
    ) {
        let k = self
            .be
            .kernel("gather_i32", crate::gemm::gather_i32_spv(), 3, 12);
        // The table's LOGICAL row count, not what the bound range holds: the allocator rounds a
        // buffer up, so the shader's own `table.length()` would admit ids into the padding.
        let n_rows = table.len_bytes() / 4 / ne.max(1);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&u32::try_from(n_rows).unwrap_or(u32::MAX).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(table), Self::vkb(ids), Self::vkb(dst)],
            1,
            &push,
            (rows * ne).div_ceil(64) as u32,
        );
    }

    /// Fused RMSNorm + in-place add: `dst[r*..] += rmsnorm(x)[r*..] * w`. One workgroup per row.
    /// Replaces the RmsNorm + Add dispatch pair (E2B per-layer projection tail).
    pub fn rmsnorm_add(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self
            .be
            .kernel_sg("rmsnorm_add", crate::gemm::rmsnorm_add_spv(), 3, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(dst)],
            1,
            &push,
            rows as u32,
        );
    }

    /// DeepSeek V4 hyper-connection coefficients (`hyper_mix.comp`, `Op::HyperConnectMix`): one
    /// thread per token computes `pre`, and — when `gates` is `Some((post, comb))` — `post` plus
    /// the Sinkhorn-normalised `hc x hc` mixing matrix. `mix_dim` is `(2 + hc)*hc` with gates and
    /// `hc` without (`build_hc_head`'s narrower `mixes`).
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_mix(
        &self,
        mixes: &dyn Buffer,
        scale: &dyn Buffer,
        base: &dyn Buffer,
        pre: &dyn Buffer,
        gates: Option<(&dyn Buffer, &dyn Buffer)>,
        rows: u32,
        hc: u32,
        eps: f32,
        n_iter: u32,
    ) {
        let mut bufs = vec![
            Self::vkb(mixes),
            Self::vkb(scale),
            Self::vkb(base),
            Self::vkb(pre),
        ];
        let mix_dim = match gates {
            Some((post, comb)) => {
                bufs.push(Self::vkb(post));
                bufs.push(Self::vkb(comb));
                (2 + hc) * hc
            }
            None => hc,
        };
        let (name, spv) = match gates {
            Some(_) => ("hyper_mix_gates", crate::gemm::hyper_mix_gates_spv()),
            None => ("hyper_mix", crate::gemm::hyper_mix_spv()),
        };
        let k = self.be.kernel(name, spv, bufs.len(), 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&hc.to_ne_bytes());
        push[8..12].copy_from_slice(&mix_dim.to_ne_bytes());
        push[12..16].copy_from_slice(&eps.to_ne_bytes());
        push[16..20].copy_from_slice(&n_iter.to_ne_bytes());
        // `pre` and (with gates) `post` + `comb` are the writes — the trailing bindings.
        let n_out = if gates.is_some() { 3 } else { 1 };
        self.neutral();
        self.dispatch(k, &bufs, n_out, &push, rows.div_ceil(64));
    }

    /// DeepSeek V4 hyper-connection stream collapse (`hyper_pre.comp`, `Op::HyperConnectPre`):
    /// `dst[t, i] = Σ_h x[t, h, i] * w[t, h]`, one thread per output element.
    pub fn hyper_pre(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        hc: u32,
        n_embd: u32,
    ) {
        let total = rows * n_embd;
        let k = self
            .be
            .kernel("hyper_pre", crate::gemm::hyper_pre_spv(), 3, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&hc.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    /// DeepSeek V4 hyper-connection stream re-expansion (`hyper_post.comp`,
    /// `Op::HyperConnectPost`): `dst[t, d, i] = x[t,i]*post[t,d] + Σ_src res[t,src,i]*comb[t,
    /// d + hc*src]`, one thread per output element.
    #[allow(clippy::too_many_arguments)]
    pub fn hyper_post(
        &self,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        post: &dyn Buffer,
        comb: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        hc: u32,
        n_embd: u32,
    ) {
        let total = rows * hc * n_embd;
        let k = self
            .be
            .kernel("hyper_post", crate::gemm::hyper_post_spv(), 5, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&hc.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(residual),
                Self::vkb(post),
                Self::vkb(comb),
                Self::vkb(dst),
            ],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    /// DeepSeek V4 compressor source gather (`gather_rows.comp`, `Op::GatherRows`): f32 rows by
    /// i32 index, `n` columns from `src_col`, into the grouped destination rows the op's doc
    /// defines. One thread per output element. `n_src` is the source's logical row count; an index
    /// at or past it, or a negative one, writes `fill`.
    #[allow(clippy::too_many_arguments)]
    pub fn gather_rows(
        &self,
        src: &dyn Buffer,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        idx_off: u32,
        src_stride: u32,
        src_col: u32,
        n: u32,
        group: u32,
        dst_group_stride: u32,
        dst_row_off: u32,
        n_src: u32,
        fill: f32,
    ) {
        let total = rows * n;
        let k = self
            .be
            .kernel("gather_rows", crate::gemm::gather_rows_spv(), 3, 40);
        let mut push = [0u8; 40];
        for (i, v) in [
            rows,
            idx_off,
            src_stride,
            src_col,
            n,
            group,
            dst_group_stride,
            dst_row_off,
            n_src,
            fill.to_bits(),
        ]
        .into_iter()
        .enumerate()
        {
            push[i * 4..i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(idx), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    /// DeepSeek V4 compressor pooling (`compress_pool.comp`, `Op::CompressPool`): per channel,
    /// softmax `scores` over the `window` axis and average `values` under it. One thread per
    /// output element (`blocks * n_embd`), each walking its own window.
    pub fn compress_pool(
        &self,
        values: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        blocks: u32,
        window: u32,
        n_embd: u32,
    ) {
        let total = blocks * n_embd;
        let k = self
            .be
            .kernel("compress_pool", crate::gemm::compress_pool_spv(), 3, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&window.to_ne_bytes());
        push[4..8].copy_from_slice(&n_embd.to_ne_bytes());
        push[8..12].copy_from_slice(&total.to_ne_bytes());
        // `dispatch_wide`, not `dispatch`: one thread per output element puts `blocks*n_embd`
        // over `MAX_GROUP_COUNT_X` on a real V4 context (a CSA layer's block count is
        // `ceil(n_ctx/4)`), and the shader recovers the flat index across the 2-D split.
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(values), Self::vkb(scores), Self::vkb(dst)],
            1,
            &push,
            total.div_ceil(64),
        );
    }

    pub fn rmsnorm(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        // 256-thread subgroup kernel (requiredSubgroupSize=32): more load/store parallelism and a
        // single barrier vs the 64-thread WGSL shared-tree. ~2.6× faster as a kernel.
        //
        // DECODE (rows==1) takes the -DWIDE twin instead. The kernel is one-workgroup-per-row, so
        // rows==1 is a SINGLE workgroup: at 256 threads that is 8 wave32s on one WGP with a ~21 KB
        // row, i.e. memory-LATENCY bound with barely any requests in flight. Profiled on
        // gemma-4-31B (dim 5376) it cost 10.5 us/dispatch — vs ~1.2 us for `add` over the SAME
        // vector, which fans out to dim/64 workgroups — and 301 dispatches/token made it 8.9% of
        // ALL decode GPU time. WIDE keeps the one workgroup (the reduction can't be split without a
        // second dispatch) but runs it 1024-wide with vec4 loads: 4x the waves x 4x the bytes per
        // request. Gate is exactly the decode hidden-norm shape — prefill (rows>1) already fills
        // the GPU with row-workgroups, and the per-head Q/K/V norms (rows=n_head, small dim) would
        // just idle 3/4 of the lanes, so both keep the 256-thread build. A device whose compute
        // limits cannot hold the 1024-wide workgroup decodes on the 256-thread build too: same
        // bindings, same push block, same result.
        let wide = rows == 1
            && self.be.tuning().rmsnorm_wide
            && dim >= self.be.tuning().rmsnorm_wide_min_dim
            && dim.is_multiple_of(4)
            && self
                .be
                .kernel_limits()
                .admits(crate::gemm::rmsnorm_wide_spv());
        let k = if wide {
            self.be
                .kernel_sg("rmsnorm_wide", crate::gemm::rmsnorm_wide_spv(), 3, 12, 32)
        } else {
            self.be
                .kernel_sg("rmsnorm", crate::gemm::rmsnorm_spv(), 3, 12, 32)
        };
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// WEIGHTLESS RMSNorm: `y[i] = x[i] * inversesqrt(mean(x²) + eps)`, one workgroup per row
    /// (`rmsnorm.comp`'s -DNO_WEIGHT build) — `Op::QkNorm { weight: None }`, deepseek4's bare
    /// per-head `ggml_rms_norm` on Q. Same reduction as [`Self::rmsnorm`], one binding fewer.
    pub fn rmsnorm_nw(&self, x: &dyn Buffer, y: &dyn Buffer, rows: usize, dim: usize, eps: f32) {
        let k = self
            .be
            .kernel_sg("rmsnorm_nw", crate::gemm::rmsnorm_nw_spv(), 2, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Mean-centred LayerNorm: `y[i] = (x[i] - mean) * inversesqrt(var + eps) * w[i] + b[i]` per
    /// row (`layernorm.comp`, `Op::LayerNorm`) — deepseek32's `indexer_k_norm`, the only non-RMS
    /// norm in the family. One workgroup per row, like [`Self::rmsnorm`], but two cooperative
    /// reductions instead of one (the mean has to land before the variance sum can start).
    pub fn layernorm(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        b: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self
            .be
            .kernel_sg("layernorm", crate::gemm::layernorm_spv(), 4, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(b), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Like [`Self::rmsnorm`], but `x`/`y` are f16 instead of f32 (`rmsnorm.comp`'s -DF16IO build)
    /// — llama4's post-rope weightless Q/K L2-norm (`Op::QkNorm` in-place on the f16 rope scratch,
    /// `x == dst`). `w` stays f32 either way.
    pub fn rmsnorm_f16(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self
            .be
            .kernel_sg("rmsnorm_f16", crate::gemm::rmsnorm_f16_spv(), 3, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// Fused per-head RMSNorm + SiLU gate multiply: `y[i] = rmsnorm(x)[i] * silu(z[i])`, one
    /// workgroup per (row, head) — `rmsnorm.comp`'s -DGATE build (`Op::GatedRmsNorm`, qwen35
    /// DeltaNet z-gate). Same reduction as `rmsnorm`; `z` must be the SAME shape/layout as `x`
    /// (`rows*dim` flat, indexed identically — see `Op::GatedRmsNorm`'s doc). Removes the
    /// read-after-write barrier a separate `rmsnorm`→`silu_mul` pair would need (GatedAct reading
    /// QkNorm's freshly-written output).
    #[allow(clippy::too_many_arguments)]
    pub fn rmsnorm_gate(
        &self,
        x: &dyn Buffer,
        w: &dyn Buffer,
        z: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
        eps: f32,
    ) {
        let k = self
            .be
            .kernel_sg("rmsnorm_gate", crate::gemm::rmsnorm_gate_spv(), 4, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&eps.to_ne_bytes());
        // Binding order MUST be x, w, z, y (matches the shader's -DGATE layout) — `y` last so the
        // hazard tracker's `n_out=1` marks only the true output as written (see the shader's doc).
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(w), Self::vkb(z), Self::vkb(y)],
            1,
            &push,
            rows as u32, // one workgroup per row (cooperative reduction)
        );
    }

    /// Row-wise softmax: `y[r,:] = softmax(x[r,:] * scale)` over `dim` columns, one workgroup per
    /// row (diffusion-gemma's in-graph self-conditioning — see docs/models/diffusion-gemma.md's Phase-B
    /// and the reference's `dg_canvas_embed`). Same 256-thread subgroup-reduction shape as
    /// `rmsnorm` — `dim` here is the vocab, so the cooperative reduction matters just as much.
    pub fn softmax(&self, x: &dyn Buffer, y: &dyn Buffer, rows: usize, dim: usize, scale: f32) {
        let k = self
            .be
            .kernel_sg("softmax", crate::gemm::softmax_spv(), 2, 12, 32);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch(k, &[Self::vkb(x), Self::vkb(y)], 1, &push, rows as u32);
    }

    /// Like [`Self::softmax`], but the scale comes from `scale_buf[0]` (a 1-element device buffer,
    /// host-updated via a tiny 4-byte `upload` between calls) instead of a push constant — the
    /// DiffusionGemma denoise self-conditioning path uses this to vary the softmax temperature
    /// every step on a plan compiled/cached ONCE (see `Op::Softmax::scale_buf`'s doc and
    /// docs/models/diffusion-gemma.md's Phase-B). `USE_SCALE_BUF`-compiled variant of the same shader.
    pub fn softmax_dyn(
        &self,
        x: &dyn Buffer,
        scale_buf: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        dim: usize,
    ) {
        let k = self
            .be
            .kernel_sg("softmax_dyn", crate::gemm::softmax_dyn_spv(), 3, 8, 32);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(dim as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(x), Self::vkb(scale_buf), Self::vkb(y)],
            1,
            &push,
            rows as u32,
        );
    }

    /// RoPE in place is allowed (`x` and `y` may be the same buffer). `pos_offset` shifts the
    /// absolute position of the first row (for cached decode).
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        pos_offset: usize,
        // YaRN per-pair frequency divisors (`rope_dim/2` floats) — binds at 2, after `freqs`, and
        // selects the `rope_ff` kernel build (compile-time presence; the plain `rope` build has no
        // ff binding).
        freq_factors: Option<&dyn Buffer>,
        // NEOX split-half pairing instead of the interleaved NORM one (`Op::Rope::neox`) — a
        // second compile-time build rather than a push-constant branch, so the existing NORM
        // pipelines and their push layout are untouched.
        neox: bool,
        // De-rope: negate `sin`, leave `cos` (`Op::Rope::backward` / `ggml_rope_ext_back`). Same
        // compile-time-build treatment as `neox`. NORM only — deepseek4's de-rope is NORM, and a
        // build nothing dispatches is a build nothing tests, so the adapter refuses neox+backward.
        backward: bool,
    ) {
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        // [24..28] out_base: 0 (in-place f32 rope has no output shift)
        match freq_factors {
            Some(ff) => {
                let k = if neox {
                    self.be
                        .kernel("rope_ff_neox", crate::gemm::rope_ff_neox_spv(), 4, 28)
                } else if backward {
                    self.be
                        .kernel("rope_ff_back", crate::gemm::rope_ff_back_spv(), 4, 28)
                } else {
                    self.be.kernel("rope_ff", crate::gemm::rope_ff_spv(), 4, 28)
                };
                self.neutral();
                self.dispatch_wide(
                    k,
                    // ff BEFORE y: the trailing `n_out` bindings are the hazard-tracked writes,
                    // and `y` (index 3) must be that write — binding ff last would mark the
                    // read-only divisors as written and leave `y` untracked (same race as mla_ff).
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = if neox {
                    self.be
                        .kernel("rope_neox", crate::gemm::rope_neox_spv(), 3, 28)
                } else if backward {
                    self.be
                        .kernel("rope_back", crate::gemm::rope_back_spv(), 3, 28)
                } else {
                    self.be.kernel("rope", crate::gemm::rope_spv(), 3, 28)
                };
                self.neutral();
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// Interleaved (llama NORM) RoPE writing f16 — the llama q/k analogue of `qk_norm_rope`'s
    /// f16 output: `out_base` shifts the output row (0 for the Q scratch; `pos` for the fused
    /// K cache write via the kv_write peephole). `freq_factors` (`rope_dim/2` per-pair angle
    /// divisors — the llama3 `rope_freqs.weight`) selects the `rope_f16_ff` build and binds
    /// before `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self
                    .be
                    .kernel("rope_f16_ff", crate::gemm::rope_f16_ff_spv(), 4, 28);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16", crate::gemm::rope_f16_spv(), 3, 28);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// Record-once variant of [`Self::rope_f16`]: pos from `params`; `out_base_mul` is the 0/1
    /// multiplier the shader scales by pos (1 -> write cache row pos, 0 -> row 0 of the Q scratch).
    /// `freq_factors` binds after `params` (the `rope_f16_dyn_ff` build).
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16_dyn(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        out_base_mul: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k =
                    self.be
                        .kernel("rope_f16_dyn_ff", crate::gemm::rope_f16_dyn_ff_spv(), 5, 28);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16_dyn", crate::gemm::rope_f16_dyn_spv(), 4, 28);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    // ── #74 slice 3: KV-cache u64/BDA store + dequant-read `_at` twins ──────────────────────────
    // Each `_at` forks to the `-DKV_BDA` build (writes the DEST cache / reads the SOURCE cache by the
    // 64-bit `addr`) but keeps the KV buffer BOUND at its original slot as an INERT descriptor: a BDA
    // access is invisible to `Recorder::sync`'s descriptor hazard tracker, so the bound-at-write-slot
    // dst (store) / bound-at-read-slot src (dequant) is exactly what still orders the store→(later)
    // read barrier — the write-side analog of the slice-1 inert read bind. `n_buf`/`n_out` are
    // UNCHANGED from the bound sibling (the KV binding stays in the reads|writes split); only the push
    // grows by the addr uvec2 (lo/hi). Production forks here from adapter.rs when the KV buffer exposes
    // a device address; bit-identical to the bound dispatch (store_f16 stays dual-arm — its f32-cast
    // dequant read writes a non-KV Activations scratch that has none → bound).

    /// `-DKV_BDA` twin of [`Self::rope_f16`]: writes the f16 K cache at `y_addr`. `y` stays bound
    /// at its (last) slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16_at(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        pos_offset: usize,
        out_base: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[32..36].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k =
                    self.be
                        .kernel("rope_f16_ff_bda", crate::gemm::rope_f16_ff_bda_spv(), 4, 36);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(ff), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("rope_f16_bda", crate::gemm::rope_f16_bda_spv(), 3, 36);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::rope_f16_dyn`]: writes the f16 K cache at `y_addr` (pos from
    /// `params`). `y` stays bound at its (last) slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_f16_dyn_at(
        &self,
        x: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        t: usize,
        n_heads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_heads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[32..36].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "rope_f16_dyn_ff_bda",
                    crate::gemm::rope_f16_dyn_ff_bda_spv(),
                    5,
                    36,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
            None => {
                let k = self.be.kernel(
                    "rope_f16_dyn_bda",
                    crate::gemm::rope_f16_dyn_bda_spv(),
                    4,
                    36,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(params),
                        Self::vkb(freqs),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (t * n_heads).div_ceil(ROPE_WG) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope`]: writes the fused K cache at `y_addr`. `y` stays
    /// bound at its (last) write slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        freq_factors: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        // [32..36] kcap: dyn-only, zero here.
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k = self.be.kernel(
                    "qk_norm_rope_ff_bda",
                    crate::gemm::qk_norm_rope_ff_bda_spv(),
                    5,
                    44,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(nw),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
            None => {
                let k = self.be.kernel(
                    "qk_norm_rope_bda",
                    crate::gemm::qk_norm_rope_bda_spv(),
                    4,
                    44,
                );
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_interleaved`]: writes the fused K cache at `y_addr`.
    /// `y` stays bound at slot 2 (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_interleaved_at(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        src_stride: usize,
    ) {
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_bda",
            crate::gemm::qk_norm_rope_interleaved_bda_spv(),
            4,
            44,
        );
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(qg), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_dyn`]: writes the fused K cache at `y_addr` (pos from
    /// `params`). `y` stays bound at its (last) write slot (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_dyn_at(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        kcap: usize,
    ) {
        let k = match ff {
            Some(_) => self.be.kernel(
                "qk_norm_rope_dyn_ff_bda",
                crate::gemm::qk_norm_rope_dyn_ff_bda_spv(),
                6,
                44,
            ),
            None => self.be.kernel(
                "qk_norm_rope_dyn_bda",
                crate::gemm::qk_norm_rope_dyn_bda_spv(),
                5,
                44,
            ),
        };
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] rope_pos: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(kcap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        match ff {
            Some(f) => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(f),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
            None => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
        }
    }

    /// `-DKV_BDA` twin of [`Self::qk_norm_rope_interleaved_dyn`]: writes the fused K cache at
    /// `y_addr` (pos from `params`). `y` stays bound at slot 3 (inert) for the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_interleaved_dyn_at(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        y_addr: u64,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        src_stride: usize,
    ) {
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_dyn_bda",
            crate::gemm::qk_norm_rope_interleaved_dyn_bda_spv(),
            5,
            44,
        );
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] rope_pos: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(y_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((y_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qg),
                Self::vkb(nw),
                Self::vkb(params),
                Self::vkb(freqs),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// Qwen3 QK-norm + RoPE over `x[rows, nheads, hd]` → `y` at rows `out_base..`. `nw` is the
    /// per-head \[hd\] norm weight. (q: out_base=0; k: out_base=pos so it lands in the cache.)
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        // gemma4 full-attention layers: per-pair RoPE frequency divisors (`Some`); `None` = normal
        // RoPE (qwen3 / gemma3 / gemma4 SWA layers).
        freq_factors: Option<&dyn Buffer>,
    ) {
        // 36 bytes: the trailing `kcap` (ring row capacity) is dyn-only and stays 0 here — the
        // STATIC fused-K cache write pre-mods its baked `out_base` row in the adapter instead.
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        match freq_factors {
            Some(ff) => {
                let k =
                    self.be
                        .kernel("qk_norm_rope_ff", crate::gemm::qk_norm_rope_ff_spv(), 5, 36);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[
                        Self::vkb(x),
                        Self::vkb(nw),
                        Self::vkb(freqs),
                        Self::vkb(ff),
                        Self::vkb(y),
                    ],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
            None => {
                let k = self
                    .be
                    .kernel("qk_norm_rope", crate::gemm::qk_norm_rope_spv(), 4, 36);
                self.rounds(Rounds::F16);
                self.dispatch_wide(
                    k,
                    &[Self::vkb(x), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
                    1,
                    &push,
                    (rows * nheads) as u32,
                );
            }
        }
    }

    /// Fused QkNormRope reading from an INTERLEAVED q+g buffer (stride = nh*2*hd per row,
    /// query for head h at offset h*2*hd). Eliminates per-head CopyStrided dispatches for
    /// qwen35 attention layers (768 dispatches on 27B, 204 on 4B).
    pub fn qk_norm_rope_interleaved(
        &self,
        qg: &dyn Buffer, // interleaved q+g [rows, nh*2*hd]
        nw: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        src_stride: usize, // per-row stride in the qg buffer = nh*2*hd
    ) {
        let k = self.be.kernel(
            "qk_norm_rope_interleaved",
            crate::gemm::qk_norm_rope_interleaved_spv(),
            4,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&(rope_pos as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(out_base as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[Self::vkb(qg), Self::vkb(nw), Self::vkb(freqs), Self::vkb(y)],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    /// Fused QkNormRope reading from interleaved buffer, Dynamic/record-once variant.
    /// Same as qk_norm_rope_interleaved but with USE_PARAMS: pos from SSBO for decode replay.
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_interleaved_dyn(
        &self,
        qg: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        src_stride: usize,
    ) {
        let k = self.be.kernel(
            "qk_norm_rope_interleaved_dyn",
            crate::gemm::qk_norm_rope_interleaved_dyn_spv(),
            5,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        push[20..24].copy_from_slice(&0u32.to_ne_bytes()); // unused rope_pos
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qg),
                Self::vkb(nw),
                Self::vkb(params),
                Self::vkb(freqs),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * nheads) as u32,
        );
    }

    // ---- Record-once decode variants (`_dyn`) ----
    // These read the per-token `pos`/`kv_len` from a host-updated `params` SSBO ([pos, kv_len] u32)
    // instead of push constants, so the decode command buffer can be recorded once and replayed every
    // token (only `params` + the embedding change). Used ONLY by the GPU-resident decode path; every
    // other caller keeps the push-constant kernels. `params` is inserted before the output(s) so the
    // recorder's reads|writes split stays output-last.

    /// QK-norm + RoPE, pos from `params`. `out_base_mul` = 0 for Q (write to a temp), 1 for K (write
    /// to the cache at row pos).
    #[allow(clippy::too_many_arguments)]
    pub fn qk_norm_rope_dyn(
        &self,
        x: &dyn Buffer,
        nw: &dyn Buffer,
        params: &dyn Buffer,
        ff: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        // The per-pair frequencies (`rope_dim/2` floats): `VulkanBackend::rope_freq_table`
        // for `theta` and `rope_dim`, the CPU reference's own table.
        freqs: &dyn Buffer,
        out_base_mul: usize,
        eps: f32,
        // Fused-K cache write only: the cache's ROW capacity — an SWA ring cache writes row
        // `pos % kcap` (identity on a full-context cache). 0 (no modulo) for the Q write.
        kcap: usize,
    ) {
        // With freq_factors (gemma4 full-attention layers) `ff` binds at 4, after `freqs`, and the
        // output shifts to 5 — same PC layout either way.
        let k = match ff {
            Some(_) => self.be.kernel(
                "qk_norm_rope_dyn_ff",
                crate::gemm::qk_norm_rope_dyn_ff_spv(),
                6,
                36,
            ),
            None => self.be.kernel(
                "qk_norm_rope_dyn",
                crate::gemm::qk_norm_rope_dyn_spv(),
                5,
                36,
            ),
        };
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nheads as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(rope_dim as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&theta.to_ne_bytes());
        // [20..24] rope_pos: unused (from params)
        push[24..28].copy_from_slice(&(out_base_mul as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&eps.to_ne_bytes());
        push[32..36].copy_from_slice(&(kcap as u32).to_ne_bytes());
        self.rounds(Rounds::F16);
        match ff {
            Some(f) => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(f),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
            None => self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(nw),
                    Self::vkb(params),
                    Self::vkb(freqs),
                    Self::vkb(y),
                ],
                1,
                &push,
                (rows * nheads) as u32,
            ),
        }
    }

    /// Record a buffer→buffer copy of `bytes` from `src[src_offset..]` into `dst[dst_offset..]`.
    pub fn copy(
        &self,
        src: &dyn Buffer,
        src_offset: usize,
        dst: &dyn Buffer,
        dst_offset: usize,
        bytes: usize,
    ) {
        // Vulkan rejects a 0-byte `vkCmdCopyBuffer` region (`VUID-VkBufferCopy-size-01988`).
        if bytes == 0 {
            return;
        }
        // Transfer chokepoint: previously un-stamped, so copy time silently landed in the
        // preceding label's bucket. Distinct from the `copy_strided` compute kernel.
        self.neutral();
        self.stamp("copy_buffer", &[Self::bound_at(dst)], 1);
        let device = &self.be.shared.device;
        // `cmd_copy_buffer` takes raw handles + explicit byte offsets, not a descriptor — go
        // through `vk_handle`, not `vkb` (whose sub-range `DescriptorBufferInfo` doesn't apply
        // here). A resident-BDA sub-tensor's logical byte 0 sits at `sub_offset` within its shared
        // arena block, so that offset joins the caller's — for every ordinary buffer it is 0 and
        // this is the plain copy it always was.
        let src_h = Self::vk_handle(src);
        let dst_h = Self::vk_handle(dst);
        let src_sub = Self::vk_of(src).sub_offset;
        let dst_sub = Self::vk_of(dst).sub_offset;
        self.sync(&[src_h], &[dst_h], true);
        self.dirty_transfer.set(true);
        unsafe {
            device.cmd_copy_buffer(
                self.cmd.get(),
                src_h,
                dst_h,
                &[vk::BufferCopy {
                    src_offset: (src_offset + src_sub) as u64,
                    dst_offset: (dst_offset + dst_sub) as u64,
                    size: bytes as u64,
                }],
            );
        }
    }

    /// Fused SwiGLU over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]`. `clamp` is DeepSeek
    /// V4's per-layer SwiGLU limit (`Op::GatedActFused::swiglu_clamp`); `None` for every other arch.
    pub fn silu_mul_fused(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let k = self
            .be
            .kernel("silu_mul_fused", crate::gemm::silu_mul_fused_spv(), 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[12..16].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        // Thread-per-element kernel (local_size 64) — dispatch element-count/64 workgroups.
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gu), Self::vkb(y)],
            1,
            &push,
            ((rows * nff) as u32).div_ceil(64),
        );
    }

    /// Fused GeGLU (GELU tanh-approx gate) over a combined `gu` `[rows, 2*nff]` → `y` `[rows, nff]`.
    /// Same layout/dispatch as [`Self::silu_mul_fused`]; gemma uses GELU instead of SiLU.
    pub fn gelu_mul_fused(
        &self,
        gu: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        nff: usize,
        clamp: Option<f32>,
    ) {
        let k = self
            .be
            .kernel("gelu_mul_fused", crate::gemm::gelu_mul_fused_spv(), 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nff as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[12..16].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        // Thread-per-element kernel (local_size 64) — dispatch element-count/64 workgroups.
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gu), Self::vkb(y)],
            1,
            &push,
            ((rows * nff) as u32).div_ceil(64),
        );
    }

    /// SwiGLU over separate contiguous `gate`/`up` buffers. `clamp` is DeepSeek V4's per-layer
    /// SwiGLU limit (`Op::GatedAct::swiglu_clamp`); `None` for every other arch.
    pub fn silu_mul(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        clamp: Option<f32>,
    ) {
        let k = self
            .be
            .kernel("silu_mul", crate::gemm::silu_mul_spv(), 3, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(u32::from(clamp.is_some())).to_ne_bytes());
        push[32..36].copy_from_slice(&clamp.unwrap_or(0.0).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gate), Self::vkb(up), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Gated-DeltaNet recurrence, one token (qwen35 SSM). The persistent `state` buffer
    /// `[nv*kd*vd]` is updated in place; `out` is `[nv*vd]`. One workgroup per value head; the
    /// `nk` q/k heads are tiled up to `nv`. See shaders/deltanet.comp.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) {
        // The shader caches each column block's state [kd, 32] in shared memory (`ss[128*32]`), so kd
        // must be ≤ 128. qwen35 uses kd=128; assert so a larger head_k_dim fails loudly instead of
        // corrupting LDS.
        debug_assert!(
            kd <= 128,
            "deltanet shared-state block assumes kd ≤ 128, got {kd}"
        );
        let kern = self
            .be
            .kernel("deltanet", crate::gemm::deltanet_spv(), 9, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        push[24..28].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        // One workgroup per (value head, block of 32 state columns); local_size_x=32.
        let n_blk = vd.div_ceil(32);
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(v),
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &push,
            (nv * n_blk) as u32,
        );
    }

    /// Strided DeltaNet: q/k/v read from same source buffer at offsets 0, nk*kd, 2*nk*kd.
    /// Env-gated via INFR_DELTA_STRIDED=1. Push constants 32B (adds src_stride to standard).
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_strided(
        &self,
        q: &dyn Buffer, // all three are the same convout buffer when strided
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
        src_stride: usize,
    ) {
        debug_assert!(kd <= 128);
        let kern = self.be.kernel(
            "deltanet_strided",
            crate::gemm::deltanet_strided_spv(),
            9,
            32,
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        push[24..28].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        push[28..32].copy_from_slice(&(src_stride as u32).to_ne_bytes());
        let n_blk = vd.div_ceil(32);
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(v),
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2,
            &push,
            (nv * n_blk) as u32,
        );
    }

    /// CHUNKED gated-DeltaNet (chunkwise delta rule, C=32, one chunk when rows < 32): per 32-token
    /// chunk the recurrence collapses to dense matmuls + one unit-lower-triangular solve, so the
    /// state is traversed ⌈rows/32⌉ times instead of `rows`. Same signature/bindings as `deltanet`;
    /// math validated against the sequential form in tests/chunked_delta_math.rs (including a
    /// partial-chunk case). Use for rows ≥ 2 — prefill AND the MTP verify batch (m≈2-19 rows), which
    /// measurably beats the sequential kernel down to rows=2 (rows==1 decode keeps the sequential
    /// kernel; see the call site in adapter.rs for why). See shaders/deltanet_chunked.comp.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_chunked(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) {
        debug_assert!(
            kd <= 128,
            "deltanet_chunked LDS chunk tiles assume kd ≤ 128, got {kd}"
        );
        let kern = self.be.kernel(
            "deltanet_chunked",
            crate::gemm::deltanet_chunked_spv(),
            9,
            28,
        );
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&eps.to_ne_bytes());
        push[24..28].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        // One workgroup per (value head, block of 32 state columns); local_size_x=256.
        // (COLS=16 was tried for occupancy and REGRESSED 2670→3668µs — the per-block duplicated
        // A/Wq dots dominate; that's what the split prep+scan variant hoists out.)
        let n_blk = vd.div_ceil(32);
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(v),
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &push,
            (nv * n_blk) as u32,
        );
    }

    /// Chunked gated-DeltaNet prefill, SPLIT variant (prep + gates + scan): the chunk-parallel
    /// work (q/k normalization, intra-chunk D=K̂K̂ᵀ / Dq=Q̂K̂ᵀ dot matrices, gates) is hoisted into
    /// two fully-parallel passes, so the sequential scan pass does ONLY state-coupled work — which
    /// parallelizes cleanly over small column blocks (COLS=16 → nv·(vd/16) workgroups). The
    /// monolithic `deltanet_chunked` duplicated that shared work per column block (~37% of it).
    /// Scratch (caller-alloc'd, alloc_uninit-safe — every read slot is written by prep/gates):
    /// kn/qn [rows·nk·kd] f32, dk/dq [nchunk·nk·C·C] f32, betag/gg [nchunk·nv·C] f32, C=32.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_chunked_split(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        kn: &dyn Buffer,
        qn: &dyn Buffer,
        dk: &dyn Buffer,
        dq: &dyn Buffer,
        betag: &dyn Buffer,
        gg: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) {
        debug_assert!(kd <= 128, "deltanet split assumes kd ≤ 128, got {kd}");
        debug_assert!(
            kd.is_multiple_of(16),
            "deltanet_prep's coopmat D/Dq tiles assume kd a multiple of 16, got {kd}"
        );
        let nchunk = rows.div_ceil(32);
        // pass 1: prep — (chunk, k-head) grid. kernel_sg: the D/Dq dot matrices are computed via
        // coopmat (RDNA3 needs requiredSubgroupSize=32 pinned for coopmat correctness).
        let kp = self
            .be
            .kernel_sg("deltanet_prep", crate::gemm::deltanet_prep_spv(), 6, 20, 32);
        let mut p1 = [0u8; 20];
        p1[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nk as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(kd as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&eps.to_ne_bytes());
        p1[16..20].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(k),
                Self::vkb(kn),
                Self::vkb(qn),
                Self::vkb(dk),
                Self::vkb(dq),
            ],
            4, // kn, qn, dk, dq
            &p1,
            (nchunk * nk) as u32,
        );
        // pass 2: gates — (chunk, value-head) grid. Pinned to requiredSubgroupSize=32 (like the
        // rest of the DeltaNet family) so the 32-lane workgroup is exactly one subgroup and the
        // prefix log-decay scan can use subgroupInclusiveAdd.
        let kg = self.be.kernel_sg(
            "deltanet_gates",
            crate::gemm::deltanet_gates_spv(),
            6,
            8,
            32,
        );
        let mut p2 = [0u8; 8];
        p2[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kg,
            &[
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(betag),
                Self::vkb(gg),
            ],
            2, // betag, gg
            &p2,
            (nchunk * nv) as u32,
        );
        // pass 3: scan — (value head, column block) grid, sequential over chunks inside
        let ks = self
            .be
            .kernel_sg("deltanet_scan", crate::gemm::deltanet_scan_spv(), 9, 20, 32);
        let mut p3 = [0u8; 20];
        p3[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p3[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        p3[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        p3[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        p3[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        let n_blk = vd.div_ceil(8); // COLS=8, keep in sync with deltanet_scan.comp
        self.neutral();
        self.dispatch(
            ks,
            &[
                Self::vkb(v),
                Self::vkb(kn),
                Self::vkb(qn),
                Self::vkb(dk),
                Self::vkb(dq),
                Self::vkb(betag),
                Self::vkb(gg),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &p3,
            (nv * n_blk) as u32,
        );
    }

    /// Token-serial gated-DeltaNet prefill with the state column REGISTER-resident (norm + gates +
    /// seq). This is the default prefill path at `kd == 128`; `deltanet_chunked_split` remains the
    /// fallback (and the `deltanet.prefill_mode = chunked_split` A/B).
    ///
    /// The chunked delta rule does not actually do less arithmetic than the plain recurrence (~420M
    /// vs ~402M FMA per layer at qwen35/Ornith dims) — it only shortens the dependency chain, and it
    /// pays for that with LDS-resident state, unrollable-blocking runtime trip counts, ~96 workgroup
    /// barriers, and just nv·(vd/8)=256 workgroups. This form keeps the state in registers, uses
    /// single-subgroup workgroups (zero barriers; the two kd-contractions are subgroupAdd), and
    /// launches nv·vd = 2048 workgroups at the same total thread count. See deltanet_seq.comp.
    ///
    /// Scratch (caller-alloc'd, alloc_uninit-safe — every read slot is written by norm/gates):
    /// kn/qn `[rows·nk·kd]` f32, bet/dec `[rows·nv]` f32. No dk/dq — the D/Dq chunk dot matrices
    /// exist only for the chunked triangular solve, which this path does not perform.
    #[allow(clippy::too_many_arguments)]
    pub fn deltanet_seq_split(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        blog: &dyn Buffer,
        alpha: &dyn Buffer,
        acoef: &dyn Buffer,
        dtbias: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        kn: &dyn Buffer,
        qn: &dyn Buffer,
        bet: &dyn Buffer,
        dec: &dyn Buffer,
        rows: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) {
        debug_assert_eq!(
            kd, 128,
            "deltanet_seq assumes kd == 128 (RPL=4 register shards); caller must fall back"
        );
        debug_assert!(
            vd.is_multiple_of(DN_SEQ_NCOL),
            "deltanet_seq's NCOL={DN_SEQ_NCOL} column blocking needs NCOL | vd, got vd={vd}"
        );
        // pass 1: norm — (token, k-head) grid, 32 lanes each
        let kn_k = self
            .be
            .kernel_sg("deltanet_norm", crate::gemm::deltanet_norm_spv(), 4, 20, 32);
        let mut p1 = [0u8; 20];
        p1[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nk as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(kd as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&eps.to_ne_bytes());
        p1[16..20].copy_from_slice(&(1.0f32 / (kd as f32).sqrt()).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            kn_k,
            &[Self::vkb(q), Self::vkb(k), Self::vkb(kn), Self::vkb(qn)],
            2, // kn, qn
            &p1,
            (rows * nk) as u32,
        );
        // pass 2: gates — flat rows·nv grid, 256 threads per workgroup
        let kg = self.be.kernel(
            "deltanet_gates_seq",
            crate::gemm::deltanet_gates_seq_spv(),
            6,
            8,
        );
        let mut p2 = [0u8; 8];
        p2[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            kg,
            &[
                Self::vkb(blog),
                Self::vkb(alpha),
                Self::vkb(acoef),
                Self::vkb(dtbias),
                Self::vkb(bet),
                Self::vkb(dec),
            ],
            2, // bet, dec
            &p2,
            (rows * nv).div_ceil(256) as u32,
        );
        // pass 3: seq scan — one 32-lane workgroup per (value head, state column)
        let ks = self
            .be
            .kernel_sg("deltanet_seq", crate::gemm::deltanet_seq_spv(), 7, 20, 32);
        let mut p3 = [0u8; 20];
        p3[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p3[4..8].copy_from_slice(&(nv as u32).to_ne_bytes());
        p3[8..12].copy_from_slice(&(nk as u32).to_ne_bytes());
        p3[12..16].copy_from_slice(&(kd as u32).to_ne_bytes());
        p3[16..20].copy_from_slice(&(vd as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            ks,
            &[
                Self::vkb(kn),
                Self::vkb(qn),
                Self::vkb(v),
                Self::vkb(bet),
                Self::vkb(dec),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &p3,
            (nv * (vd / DN_SEQ_NCOL)) as u32,
        );
    }

    /// Causal depthwise conv1d + SiLU, one token (qwen35 SSM input conv). The per-channel history
    /// `state` `[(kconv-1)*cc]` is updated in place; `out` is `[cc]`. See shaders/conv1d_silu.comp.
    /// Resident-BDA route: `w.device_addr()` `Some` forks to the `-DSTREAMED` twin (the only
    /// weight build — see [`Self::conv1d_silu_at`]'s doc).
    pub fn conv1d_silu(
        &self,
        qkv: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: conv1d_silu requires a u64 BDA device address");
        self.conv1d_silu_at(qkv, arena_addr, state, out, rows, cc, kconv);
    }

    /// BATCH depthwise conv1d + SiLU (rows ≥ kconv-1): pass 1 computes ALL rows·cc outputs in
    /// parallel from the virtual sequence [state ‖ qkv] (the sequential kernel walked the rows
    /// one by one, shuffling the history each token); pass 2 rebuilds the history from the last
    /// kconv-1 input rows. The recorder's hazard tracking orders pass 2 after pass 1 (pass 1
    /// reads the old state pass 2 overwrites). See shaders/conv1d_silu_par.comp / conv1d_shift.comp.
    /// Resident-BDA route: `w.device_addr()` `Some` forks pass 1 to the `-DSTREAMED` twin (the
    /// only weight build — see [`Self::conv1d_silu_batch_at`]'s doc); pass 2 never reads the
    /// weight, so it is unaffected.
    pub fn conv1d_silu_batch(
        &self,
        qkv: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: conv1d_silu_batch requires a u64 BDA device address");
        self.conv1d_silu_batch_at(qkv, arena_addr, state, out, rows, cc, kconv);
    }

    /// Arena-addressed body of [`Self::conv1d_silu`] (the qwen35 SSM input conv weight read
    /// through a typed 64-bit buffer_reference — see `shaders/conv1d_silu.comp`'s STREAMED doc).
    /// Binding 1 (the old resident build's weight SSBO) takes a harmless FILLER (`qkv`).
    /// Production routes here through [`Self::conv1d_silu`] (the weight's own BDA address);
    /// parity tests call it directly with an explicit arena address.
    pub fn conv1d_silu_at(
        &self,
        qkv: &dyn Buffer,
        arena_addr: u64,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        self.conv_seq_at(ConvKind::Silu, qkv, arena_addr, state, out, rows, cc, kconv);
    }

    /// LFM's gated short convolution (`Op::ShortConv`), token-serial: `bcx` is the
    /// `[rows, 3*cc]` B | C | X in-projection, `out` `[rows, cc]` is C ⊙ conv(B ⊙ X), and the
    /// history `state` `[(kconv-1)*cc]` (of B ⊙ X) is updated in place. The `-DSHORTCONV` build of
    /// `shaders/conv1d_silu.comp`, weight read through its BDA address like [`Self::conv1d_silu`].
    pub fn shortconv(
        &self,
        bcx: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: shortconv requires a u64 BDA device address");
        self.conv_seq_at(
            ConvKind::Short,
            bcx,
            arena_addr,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// [`Self::shortconv`] for `rows ≥ kconv-1`: every output in parallel, then the history
    /// rebuilt from the last `kconv-1` rows — the [`Self::conv1d_silu_batch`] two-pass shape.
    pub fn shortconv_batch(
        &self,
        bcx: &dyn Buffer,
        w: &dyn Buffer,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: shortconv_batch requires a u64 BDA device address");
        self.conv_batch_at(
            ConvKind::Short,
            bcx,
            arena_addr,
            state,
            out,
            rows,
            cc,
            kconv,
        );
    }

    /// The token-serial conv dispatch [`Self::conv1d_silu_at`] and [`Self::shortconv`] share;
    /// `kind` picks the shader build.
    #[allow(clippy::too_many_arguments)]
    fn conv_seq_at(
        &self,
        kind: ConvKind,
        qkv: &dyn Buffer,
        arena_addr: u64,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        let kern = match kind {
            ConvKind::Silu => self
                .be
                .kernel("conv1d_silu", crate::gemm::conv1d_silu_spv(), 4, 20),
            ConvKind::Short => self
                .be
                .kernel("shortconv", crate::gemm::shortconv_spv(), 4, 20),
        };
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            kern,
            &[
                Self::vkb(qkv),
                Self::vkb(qkv),
                Self::vkb(state),
                Self::vkb(out),
            ],
            2, // state (in/out) + out
            &push,
            (cc as u32).div_ceil(256),
        );
    }

    /// Arena-addressed body of [`Self::conv1d_silu_batch`]'s pass-1 dispatch (see
    /// `shaders/conv1d_silu_par.comp`'s STREAMED doc). Pass 2 (`conv1d_shift`) never reads the
    /// weight, so it stays the same dispatch regardless of the weight's residency — both legs
    /// share it. Binding 1 takes a harmless FILLER (`qkv`). Production routes here through
    /// [`Self::conv1d_silu_batch`] (the weight's own BDA address); parity tests call it directly
    /// with an explicit arena address.
    pub fn conv1d_silu_batch_at(
        &self,
        qkv: &dyn Buffer,
        arena_addr: u64,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        self.conv_batch_at(ConvKind::Silu, qkv, arena_addr, state, out, rows, cc, kconv);
    }

    /// The two-pass batch conv dispatch [`Self::conv1d_silu_batch_at`] and
    /// [`Self::shortconv_batch`] share; `kind` picks the shader builds.
    #[allow(clippy::too_many_arguments)]
    fn conv_batch_at(
        &self,
        kind: ConvKind,
        qkv: &dyn Buffer,
        arena_addr: u64,
        state: &dyn Buffer,
        out: &dyn Buffer,
        rows: usize,
        cc: usize,
        kconv: usize,
    ) {
        debug_assert!(rows >= kconv - 1, "the batch conv needs rows ≥ kconv-1");
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let k1 = match kind {
            ConvKind::Silu => {
                self.be
                    .kernel("conv1d_silu_par", crate::gemm::conv1d_silu_par_spv(), 4, 20)
            }
            ConvKind::Short => {
                self.be
                    .kernel("shortconv_par", crate::gemm::shortconv_par_spv(), 4, 20)
            }
        };
        self.neutral();
        self.dispatch_wide(
            k1,
            &[
                Self::vkb(qkv),
                Self::vkb(qkv),
                Self::vkb(state),
                Self::vkb(out),
            ],
            1, // out only (state is read-only here)
            &push,
            ((rows * cc) as u32).div_ceil(256),
        );
        let mut push2 = [0u8; 12];
        push2[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push2[4..8].copy_from_slice(&(cc as u32).to_ne_bytes());
        push2[8..12].copy_from_slice(&(kconv as u32).to_ne_bytes());
        let k2 = match kind {
            ConvKind::Silu => {
                self.be
                    .kernel("conv1d_shift", crate::gemm::conv1d_shift_spv(), 2, 12)
            }
            ConvKind::Short => {
                self.be
                    .kernel("shortconv_shift", crate::gemm::shortconv_shift_spv(), 2, 12)
            }
        };
        self.neutral();
        self.dispatch_wide(
            k2,
            &[Self::vkb(qkv), Self::vkb(state)],
            1, // state out
            &push2,
            (((kconv - 1) * cc) as u32).div_ceil(256),
        );
    }

    /// Batched strided row copy in ONE dispatch (word granularity): `rows` slices of `nw` u32
    /// words, `dst[dst_off + r*dst_stride + ..nw] = src[src_off + r*src_stride + ..nw]` (all in
    /// words). Replaces the per-row copy-command loop for Op::CopyStrided — at rows=512 that was
    /// 512 vkCmdCopyBuffer + hazard checks per split op, dwarfing the bytes moved.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_strided(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        nw: usize,
        src_off: usize,
        src_stride: usize,
        dst_off: usize,
        dst_stride: usize,
    ) {
        let kern = self
            .be
            .kernel("copy_strided", crate::gemm::copy_strided_spv(), 2, 24);
        let mut push = [0u8; 24];
        for (i, v) in [rows, nw, src_off, src_stride, dst_off, dst_stride]
            .iter()
            .enumerate()
        {
            push[i * 4..i * 4 + 4].copy_from_slice(&(*v as u32).to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(
            kern,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((rows * nw) as u32).div_ceil(256),
        );
    }

    /// Elementwise sigmoid gate: `y[i] = a[i] * sigmoid(b[i])` (Qwen3-Next attention output gate).
    /// `gate_stride_elements`, `gate_row_width`, `gate_block_width`: interleaved gate buffer params.
    /// All zero = flat gate read.
    pub fn mul_sigmoid(
        &self,
        a: &dyn Buffer,
        b: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        gate_stride_el: usize,
        gate_row_width: usize,
        gate_block_width: usize,
    ) {
        let kern = self
            .be
            .kernel("mul_sigmoid", crate::gemm::mul_sigmoid_spv(), 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(gate_stride_el as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(gate_block_width as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            kern,
            &[Self::vkb(a), Self::vkb(b), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Per-head sigmoid gate (`Op::HeadGate`): `y[i] = x[i] * sigmoid(g[i / head_dim])` over `n`
    /// elements, `g` holding one logit per head per row. See shaders/head_gate.comp.
    pub fn head_gate(
        &self,
        x: &dyn Buffer,
        g: &dyn Buffer,
        y: &dyn Buffer,
        n: usize,
        head_dim: usize,
    ) {
        let kern = self
            .be
            .kernel("head_gate", crate::gemm::head_gate_spv(), 3, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(head_dim as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(g), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(256),
        );
    }

    /// GeGLU with separate gate/up buffers: `y[i] = gelu(gate[i]) * up[idx(i)]` (GELU
    /// tanh-approx). `up_off_bytes` lets a layer-major slice of a larger buffer be read in place
    /// (gemma4 per-layer-embd gate: `gelu(inp_gate·hidden) * inp_per_layer[il]`).
    /// `up_stride_bytes` is the per-row byte stride when reading from a wider row-major tensor;
    /// 0 means rows are tightly packed. `row_width` is the element count per row.
    pub fn gelu_mul_off(
        &self,
        gate: &dyn Buffer,
        up: &dyn Buffer,
        up_off_bytes: usize,
        up_stride_bytes: usize,
        row_width: usize,
        gate_stride_bytes: usize,
        gate_row_width: usize,
        gate_block_width: usize,
        y: &dyn Buffer,
        n: usize,
    ) {
        let k = self
            .be
            .kernel("gelu_mul", crate::gemm::gelu_mul_spv(), 3, 36);
        // The strided GeGLU shares silu_mul.comp (`-DGELU`), so it pushes that kernel's FULL
        // params — the trailing `do_clamp`/`limit` pair included, left zero here: no caller clamps
        // through this form (gemma4's per-layer-embd gate), and a short push would leave the
        // shader reading whatever the last dispatch left in those two words.
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&((up_off_bytes / 4) as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&((up_stride_bytes / 4) as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(row_width as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((gate_stride_bytes / 4) as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(gate_row_width as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((gate_block_width / 4) as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(gate), Self::vkb(up), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Whether the id-indexed native GEMV (GPU-resident MoE routing) supports this expert format.
    pub fn native_id_supported(dtype: infr_core::DType) -> bool {
        crate::linear::native_id_kernel_name(dtype).is_some()
    }

    /// GPU MoE router top-k for `n_tokens` tokens (one workgroup per token): top-`n_used` over each
    /// token's `logits[n_expert]` → selected expert `ids` + `wts` (per token, `n_used` each), all in
    /// VRAM (no host round-trip). `scale` = routing scale. `gating` (0 = softmax, 1 = sigmoid) and
    /// `norm_w` (renormalize the selected weights to sum to 1) select the weighting formula —
    /// qwen3moe/qwen35moe/diffusion-gemma pass (softmax, true); llama4 passes (sigmoid, false).
    /// Bound-buffer order matters: `dispatch` treats the last `n_out` buffers as writes, so the two
    /// WRITTEN buffers (`ids`, `wts`) must occupy the trailing slots for the hazard tracker to see
    /// the `ids` write; `bias` is read-only.
    ///
    /// Refuses `n_expert` above `MOE_TOPK_MAX_EXPERTS` rather than dispatching a shader that would
    /// run off its routing scratch.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_topk(
        &self,
        logits: &dyn Buffer,
        ids: &dyn Buffer,
        wts: &dyn Buffer,
        bias: &dyn Buffer,
        n_tokens: usize,
        n_expert: usize,
        n_used: usize,
        scale: f32,
        gating: u32,
        norm_w: bool,
        has_bias: bool,
        n_expert_groups: u32,
        n_expert_groups_used: u32,
        hash_ids: &dyn Buffer,
        hash: bool,
    ) -> Result<()> {
        if n_expert > MOE_TOPK_MAX_EXPERTS {
            return Err(be(format!(
                "moe_topk: n_expert ({n_expert}) exceeds the GPU router's ceiling of \
                 MOE_TOPK_MAX_EXPERTS ({MOE_TOPK_MAX_EXPERTS}) — moe_topk.comp's ssel_adj scratch \
                 is sized for this many experts and would corrupt routing above it"
            )));
        }
        if n_used > n_expert {
            return Err(be(format!(
                "moe_topk: n_used ({n_used}) exceeds n_expert ({n_expert}) — moe_topk.comp's \
                 per-slot selection scratch holds at most n_expert ids"
            )));
        }
        // Group-limited routing engages at more than one group with at least one kept (the
        // shader's own test). It splits the experts into equal runs of `n_expert / groups`, so a
        // remainder would sit outside every group, and indexes per-group arrays of a fixed size.
        if n_expert_groups > 1 && n_expert_groups_used > 0 {
            if n_expert_groups > MOE_TOPK_MAX_GROUPS {
                return Err(be(format!(
                    "moe_topk: n_expert_groups ({n_expert_groups}) exceeds the GPU router's \
                     ceiling of MOE_TOPK_MAX_GROUPS ({MOE_TOPK_MAX_GROUPS})"
                )));
            }
            if !n_expert.is_multiple_of(n_expert_groups as usize) {
                return Err(be(format!(
                    "moe_topk: n_expert ({n_expert}) is not divisible by n_expert_groups \
                     ({n_expert_groups}) — group-limited routing needs equal expert groups"
                )));
            }
        }
        let k = self
            .be
            .kernel("moe_topk", crate::gemm::moe_topk_spv(), 5, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(n_expert as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&scale.to_ne_bytes());
        push[12..16].copy_from_slice(&gating.to_ne_bytes());
        push[16..20].copy_from_slice(&(norm_w as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(has_bias as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&n_expert_groups.to_ne_bytes());
        push[28..32].copy_from_slice(&n_expert_groups_used.to_ne_bytes());
        push[32..36].copy_from_slice(&(hash as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[
                Self::vkb(logits),
                Self::vkb(bias),
                Self::vkb(hash_ids),
                Self::vkb(ids),
                Self::vkb(wts),
            ],
            2,
            &push,
            n_tokens as u32,
        );
        Ok(())
    }

    /// Expert-parallel (multi-GPU EP) band remap: after the replicated router `moe_topk`, rewrite
    /// this rank's copy of the GLOBAL top-k `ids` into LOCAL expert-shard indices for the band
    /// `[lo, hi)` (`id-lo` in-band; `0` out-of-band) and zero the out-of-band `wts`, so THIS rank's
    /// expert GEMVs/GEMMs compute only its owned experts and the weighted combine drops the rest.
    /// `n = rows * n_used` packed (token, slot) assignments. Both buffers are read-modify-write. See
    /// `moe_ep_band_remap.comp` and `Op::MoeFfn`'s `ep_band`.
    pub fn moe_ep_band_remap(
        &self,
        ids: &dyn Buffer,
        wts: &dyn Buffer,
        n: usize,
        lo: u32,
        hi: u32,
    ) {
        let k = self.be.kernel(
            "moe_ep_band_remap",
            crate::gemm::moe_ep_band_remap_spv(),
            2,
            12,
        );
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&lo.to_ne_bytes());
        push[8..12].copy_from_slice(&hi.to_ne_bytes());
        // ids + wts are both read-modify-write — bind both in the WRITE slots (n_out = 2) so the
        // downstream expert GEMVs get a RAW barrier against this rewrite.
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(ids), Self::vkb(wts)],
            2,
            &push,
            n.div_ceil(MOE_EP_BAND_REMAP_WG) as u32,
        );
    }

    /// llama4 weight-before-FFN: in-place per-row scale `y[row*width+i] *= w[row]` — applied to the
    /// gate/up projection OUTPUT (before the activation), exact-equivalent to the CPU's
    /// input-side fold since gate/up are linear (see `Op::MoeFfn`'s `weight_before` doc and the
    /// shader comment). `n_rows`/`w` are at whatever granularity `y` is packed at (small-m: n_slots
    /// = rows*n_used; batched: n_pairs bucket-sorted assignments).
    pub fn moe_weight_scale(&self, y: &dyn Buffer, w: &dyn Buffer, n_rows: usize, width: usize) {
        let k = self.be.kernel(
            "moe_weight_scale",
            crate::gemm::moe_weight_scale_spv(),
            2,
            8,
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(width as u32).to_ne_bytes());
        // w first, y LAST: dispatch3 hazard-tracks the last n_out buffers as writes — y is the
        // read-modify-write target, so it must sit in the write slot or the downstream activation
        // kernel races the in-place scale (shader bindings match this order).
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(w), Self::vkb(y)],
            1,
            &push,
            ((n_rows * width) as u32).div_ceil(64),
        );
    }

    /// Greedy argmax over `[rows, n]` logits → token ids (u32) in `out_id[0..rows]`. Lets greedy
    /// decode (rows == 1) and the MTP verify accept (rows == m, issue #31) read back 4 bytes/row
    /// instead of the whole vocab logits.
    pub fn argmax(
        &self,
        logits: &dyn Buffer,
        part: &dyn Buffer,
        out_id: &dyn Buffer,
        n: usize,
        rows: usize,
    ) {
        // Two-stage (see argmax.comp): 256 slice partials in parallel across the GPU, then a
        // one-workgroup reduce. `part` = 512 f32 scratch (vals + idx bit-patterns), reused across
        // rows — the hazard tracker orders row r+1's partial pass after row r's reduce (WAR).
        // Rows loop sequentially (m is small, 2-7 for MTP); a single-workgroup whole-vocab scan
        // measured 18% SLOWER than the download it replaced, so each row keeps the full
        // 256-workgroup two-stage shape.
        let k1 = self
            .be
            .kernel("argmax_part", crate::gemm::argmax_part_spv(), 2, 8);
        let k2 = self.be.kernel("argmax", crate::gemm::argmax_spv(), 2, 8);
        for row in 0..rows {
            let mut p1 = [0u8; 8];
            p1[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
            p1[4..8].copy_from_slice(&((row * n) as u32).to_ne_bytes());
            self.neutral();
            self.dispatch(k1, &[Self::vkb(logits), Self::vkb(part)], 1, &p1, 256);
            let mut p2 = [0u8; 8];
            p2[0..4].copy_from_slice(&256u32.to_ne_bytes());
            p2[4..8].copy_from_slice(&(row as u32).to_ne_bytes());
            self.neutral();
            self.dispatch(k2, &[Self::vkb(part), Self::vkb(out_id)], 1, &p2, 1);
        }
    }

    /// Fused single-row argmax + softmax top-1 probability (`Op::ArgmaxProb`) — the MTP
    /// draft-loop accept (issue #33 follow-up to [`Recorder::argmax`]'s VERIFY-side fusion,
    /// de35727): `out_id[0]`/`out_prob[0]` read back 8 bytes total instead of the `[n]` logits row
    /// plus the host argmax + `sum exp` scan it replaces (measured the dominant per-step draft
    /// cost, not the download itself — see `Op::ArgmaxProb`'s doc). Two-stage, the SAME
    /// 256-workgroup-partials -> 1-workgroup-merge shape as `argmax`, with an online-softmax
    /// `sum_exp` carried alongside the (max, idx) reduction (see argmax_prob.comp). Single row
    /// only — the draft loop self-chains one token at a time.
    pub fn argmax_prob(
        &self,
        logits: &dyn Buffer,
        part: &dyn Buffer,
        out_id: &dyn Buffer,
        out_prob: &dyn Buffer,
        n: usize,
    ) {
        let k1 = self.be.kernel(
            "argmax_prob_part",
            crate::gemm::argmax_prob_part_spv(),
            2,
            4,
        );
        let k2 = self
            .be
            .kernel("argmax_prob", crate::gemm::argmax_prob_spv(), 3, 4);
        let p1 = (n as u32).to_ne_bytes();
        self.neutral();
        self.dispatch(k1, &[Self::vkb(logits), Self::vkb(part)], 1, &p1, 256);
        let p2 = 256u32.to_ne_bytes();
        // TWO output buffers (`out_id` AND `out_prob`) — `n_out` must be 2, not 1, or the hazard
        // tracker's `dispatch3` split treats `out_id` as a READ (see that fn's doc), so a LATER op
        // in the SAME graph that reads `out_id` (issue #33's chained draft loop feeds it straight
        // into the next step's `Op::EmbedGather` `ids`) gets no RAW barrier against this write —
        // previously harmless because nothing downstream of a fused `id_prob` ever read `out_id`
        // within the same `execute()` call (the caller always downloaded it after a full
        // queue-idle `execute`), until `build_mtp_draft_chain_graph` did exactly that.
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(part), Self::vkb(out_id), Self::vkb(out_prob)],
            2,
            &p2,
            1,
        );
    }

    /// Emit an UNCONDITIONAL full compute→compute memory barrier. The chained decode replays one
    /// recording back-to-back in a single submission — commands from consecutive replays may
    /// otherwise overlap (the hazard tracker only orders dispatches WITHIN a recording), so a
    /// global barrier at the top of the recording fences iteration i's tail writes (sampled id,
    /// params) from iteration i+1's head reads.
    pub fn global_barrier(&self) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
    }

    /// Full COMPUTE↔TRANSFER memory+execution barrier for the dense-streaming BDA arena. The
    /// streamed GEMV reads the arena by 64-bit pointer (native_weight_addr.glsl), so the buffer-based
    /// hazard tracker (`sync`) never sees the read — the ordering MUST be recorded explicitly around
    /// the ring→arena staging copies, the way the paged MoE flow orders its own pointer-read arena.
    /// Bracketing each miss's copy with this barrier gives both directions in one primitive:
    ///   • RAW — the ring→arena copy (`TRANSFER_WRITE`) is visible to the reading dispatch
    ///     (`SHADER_READ`) `TRANSFER`→`COMPUTE_SHADER`;
    ///   • WAR — a prior dispatch's arena read (`SHADER_READ`) completes before a later copy
    ///     overwrites that slot (`TRANSFER_WRITE`) `COMPUTE_SHADER`→`TRANSFER`.
    /// It is a full compute/transfer barrier, so it also stops independent dispatches on either
    /// side from overlapping. The dense pager records it only around a copy and never for a block
    /// that is already resident (`pager::DensePagerSession::stage` argues why a hit needs none).
    /// The paged MoE path (`adapter::execute_paged_moe`) still records one before and one after
    /// each paged `MoeFfn`'s staging whether or not that staging copied anything, and
    /// `MoePagerSession::stage_ready_fills` brackets the fills it admits.
    pub fn arena_stream_barrier(&self) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            )
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
        self.be.note_arena_barrier();
    }

    /// Log the sampled token id into the chained-decode ring: `ring[params[0] & 63] = id[0]`.
    /// Recorded LAST in the decode replay (after Argmax/Sample wrote `id`) — the host reads the
    /// whole chunk's ids from the ring after ONE n-replay submission.
    pub fn id_log(&self, params: &dyn Buffer, id: &dyn Buffer, ring: &dyn Buffer) {
        let k = self.be.kernel("id_log", crate::gemm::id_log_spv(), 3, 0);
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(params), Self::vkb(id), Self::vkb(ring)],
            1,
            &[],
            1,
        );
    }

    /// Advance the decode-replay `params` SSBO on the device: `[pos, kv_len] -> [pos+1, pos+2]`.
    /// Recorded FIRST in the decode replay so the position stream never leaves the GPU.
    pub fn params_advance(&self, params: &dyn Buffer) {
        let k = self
            .be
            .kernel("params_advance", crate::gemm::params_advance_spv(), 1, 0);
        self.neutral();
        self.dispatch(k, &[Self::vkb(params)], 1, &[], 1);
    }

    /// Largest `top_k` the GPU stochastic sampler handles; above this the caller samples on the host.
    pub const SAMPLE_KMAX: usize = crate::gemm::SAMPLE_KMAX;

    /// Vocab-scale GPU stochastic sampling (`Op::Sample`): temperature + top-k + top-p over `n`
    /// logits → token id in `out_id[0]`, with the uniform draw read from the 1-float `u` BUFFER
    /// (record-once replayable — the host rewrites 4 bytes per token). Two-stage (see
    /// sample_topk.comp); `cand` = 2*256*top_k f32 scratch. Requires `2 <= top_k <= SAMPLE_KMAX`.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_topk(
        &self,
        logits: &dyn Buffer,
        cand: &dyn Buffer,
        u: &dyn Buffer,
        out_id: &dyn Buffer,
        n: usize,
        top_k: usize,
        temp: f32,
        top_p: f32,
    ) {
        debug_assert!((2..=Self::SAMPLE_KMAX).contains(&top_k));
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&temp.to_ne_bytes());
        push[12..16].copy_from_slice(&top_p.to_ne_bytes());
        let k1 = self.be.kernel(
            "sample_topk_part",
            crate::gemm::sample_topk_part_spv(),
            2,
            16,
        );
        self.neutral();
        self.dispatch(k1, &[Self::vkb(logits), Self::vkb(cand)], 1, &push, 256);
        let mut push2 = [0u8; 16];
        push2[0..4].copy_from_slice(&(256u32 * top_k as u32).to_ne_bytes());
        push2[4..16].copy_from_slice(&push[4..16]);
        let k2 = self
            .be
            .kernel("sample_topk", crate::gemm::sample_topk_spv(), 3, 16);
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(cand), Self::vkb(u), Self::vkb(out_id)],
            1,
            &push2,
            1,
        );
    }

    /// Vocab-scale GPU stochastic sampling for the CHAINED/record-once decode replay (`Op::Sample`
    /// under `RopeMode::Dynamic`): identical to [`Recorder::sample_topk`], but stage 2 reads its
    /// uniform draw from the 64-slot `u` ring at `u_buf[params[0] & 63]` instead of `u_buf[0]` —
    /// the same ring geometry `id_log` keys its ring on, so ONE recording replays correctly whether
    /// the caller drives it singly (`execute`) or chained (`execute_chain`, N replays/submission),
    /// consuming the host RNG stream in lockstep with the per-token host sampler either way.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_topk_chain(
        &self,
        logits: &dyn Buffer,
        cand: &dyn Buffer,
        u: &dyn Buffer,
        params: &dyn Buffer,
        out_id: &dyn Buffer,
        n: usize,
        top_k: usize,
        temp: f32,
        top_p: f32,
    ) {
        debug_assert!((2..=Self::SAMPLE_KMAX).contains(&top_k));
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&temp.to_ne_bytes());
        push[12..16].copy_from_slice(&top_p.to_ne_bytes());
        let k1 = self.be.kernel(
            "sample_topk_part",
            crate::gemm::sample_topk_part_spv(),
            2,
            16,
        );
        self.neutral();
        self.dispatch(k1, &[Self::vkb(logits), Self::vkb(cand)], 1, &push, 256);
        let mut push2 = [0u8; 16];
        push2[0..4].copy_from_slice(&(256u32 * top_k as u32).to_ne_bytes());
        push2[4..16].copy_from_slice(&push[4..16]);
        // Binding order matches sample_topk.comp's CHAIN layout: cand(0), u_buf(1), params(2),
        // out_id(3) — `params` is a READ so it sits before the write (`dispatch`'s hazard tracker
        // treats the trailing `n_out` bound buffers as writes).
        let k2 = self.be.kernel(
            "sample_topk_chain",
            crate::gemm::sample_topk_chain_spv(),
            4,
            16,
        );
        self.neutral();
        self.dispatch(
            k2,
            &[
                Self::vkb(cand),
                Self::vkb(u),
                Self::vkb(params),
                Self::vkb(out_id),
            ],
            1,
            &push2,
            1,
        );
    }

    /// GPU stochastic sampling over `n` logits → token id in `out_id[0]`: temperature + top-k +
    /// top-p (nucleus) via a radix N-ary select, inverse-CDF sampled with the host-drawn uniform `u`.
    /// Requires `2 ≤ top_k ≤ SAMPLE_KMAX`. Only the token reads back — the vocab logits stay in VRAM.
    pub fn sample(
        &self,
        logits: &dyn Buffer,
        out_id: &dyn Buffer,
        n: usize,
        top_k: usize,
        temp: f32,
        top_p: f32,
        u: f32,
    ) {
        let k = self
            .be
            .kernel("moe_sample", crate::gemm::moe_sample_spv(), 2, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(top_k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&temp.to_ne_bytes());
        push[12..16].copy_from_slice(&top_p.to_ne_bytes());
        push[16..20].copy_from_slice(&u.to_ne_bytes());
        self.neutral();
        self.dispatch(k, &[Self::vkb(logits), Self::vkb(out_id)], 1, &push, 1);
    }

    /// DiffusionGemma perf slice 3 (docs/models/diffusion-gemma.md): fused per-canvas-row entropy-bound
    /// sampler reduction — argmax/entropy/CDF-sample over `[rows, dim]` logits, one workgroup per
    /// row. `u` is `rows` host-drawn uniform `[0,1)` floats (the CDF-inversion target draw).
    /// Writes `argmax_out`/`entropy_out`/`sampled_out` (each `[rows]`) — only those tiny arrays
    /// need to leave the GPU, not the `[rows, dim]` logits themselves. See `dg_eb_sample.comp`.
    #[allow(clippy::too_many_arguments)]
    pub fn dg_eb_sample(
        &self,
        logits: &dyn Buffer,
        u: &dyn Buffer,
        argmax_out: &dyn Buffer,
        entropy_out: &dyn Buffer,
        sampled_out: &dyn Buffer,
        rows: usize,
        dim: usize,
        temp_inv: f32,
    ) {
        let k = self
            .be
            .kernel_sg("dg_eb_sample", crate::gemm::dg_eb_sample_spv(), 5, 8, 32);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(dim as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&temp_inv.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k,
            &[
                Self::vkb(logits),
                Self::vkb(u),
                Self::vkb(argmax_out),
                Self::vkb(entropy_out),
                Self::vkb(sampled_out),
            ],
            3,
            &push,
            rows as u32,
        );
    }

    /// Zero a buffer's first `n` 4-byte elements (cmd_fill_buffer) — clears the bucket counters.
    pub fn zero(&self, buf: &dyn Buffer, n: usize) {
        // Transfer chokepoint (see `copy`): previously an un-stamped blind spot.
        self.neutral();
        self.stamp("zero_fill", &[Self::bound_at(buf)], 1);
        // `cmd_fill_buffer` takes a raw handle + explicit byte offset, not a descriptor — go
        // through `vk_handle`, not `vkb`. The fill starts at the buffer's `sub_offset` (0 for every
        // ordinary buffer): a resident-BDA sub-tensor shares its arena block's handle, and a fill
        // at byte 0 would clobber whatever tensor sits at the block's front — same rule as
        // `fill_buf`'s arena arm in lib.rs.
        let buf_h = Self::vk_handle(buf);
        let sub = Self::vk_of(buf).sub_offset;
        self.sync(&[], &[buf_h], true);
        unsafe {
            self.be.shared.device.cmd_fill_buffer(
                self.cmd.get(),
                buf_h,
                sub as u64,
                (n * 4) as u64,
                0,
            );
        }
    }

    /// MoE bucketing pass 1 (count): tally assignments per expert into `counts` (pre-zeroed).
    pub fn moe_bucket_count(&self, tok_ids: &dyn Buffer, counts: &dyn Buffer, n_pairs: usize) {
        let k = self.be.kernel(
            "moe_bucket_count",
            crate::gemm::moe_bucket_count_spv(),
            2,
            4,
        );
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(tok_ids), Self::vkb(counts)],
            1,
            &(n_pairs as u32).to_ne_bytes(),
            (n_pairs as u32).div_ceil(64),
        );
    }

    /// MoE bucketing pass 2 (scan): exclusive prefix sum `counts → offsets`. The scatter's `fill`
    /// counters are zeroed separately (`rec.zero`) so the clear overlaps the count/scan instead of
    /// riding this 1-lane serial pass.
    pub fn moe_bucket_scan(&self, counts: &dyn Buffer, offsets: &dyn Buffer, n_expert: usize) {
        let k = self
            .be
            .kernel("moe_bucket_scan", crate::gemm::moe_bucket_scan_spv(), 2, 4);
        self.neutral();
        self.dispatch(
            k,
            &[Self::vkb(counts), Self::vkb(offsets)],
            1,
            &(n_expert as u32).to_ne_bytes(),
            1,
        );
    }

    /// MoE bucketing pass 3 (scatter): group token rows + weights by expert into `bucket_rows` /
    /// `bucket_wts` (each expert's run starts at `offsets[e]`). `dscale`, when given, is a
    /// per-expert weight (diffusion-gemma's `ffn_down_exps.scale`) baked into `bucket_wts` at
    /// scatter time — the scatter already has the expert id (`e`) in hand to index it, so this
    /// is a free multiply here vs. a separate post-GEMM pass, and `moe_scatter_reduce` needs no
    /// changes at all (it just sums already-scaled weights). Equivalent to the per-token path's
    /// `moe_accumulate_scaled` since the scale is linear in the down output.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_bucket_scatter(
        &self,
        tok_ids: &dyn Buffer,
        tok_wts: &dyn Buffer,
        offsets: &dyn Buffer,
        fill: &dyn Buffer,
        bucket_rows: &dyn Buffer,
        bucket_wts: &dyn Buffer,
        inv_pos: &dyn Buffer,
        dscale: Option<&dyn Buffer>,
        n_pairs: usize,
        n_used: usize,
    ) {
        let (name, spv): (_, _) = match dscale {
            Some(_) => (
                "moe_bucket_scatter_scaled",
                crate::gemm::moe_bucket_scatter_scaled_spv(),
            ),
            None => ("moe_bucket_scatter", crate::gemm::moe_bucket_scatter_spv()),
        };
        let nb = if dscale.is_some() { 8 } else { 7 };
        let k = self.be.kernel(name, spv, nb, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n_pairs as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        let mut bufs = vec![Self::vkb(tok_ids), Self::vkb(tok_wts), Self::vkb(offsets)];
        if let Some(ds) = dscale {
            bufs.push(Self::vkb(ds));
        }
        bufs.extend_from_slice(&[
            Self::vkb(fill),
            Self::vkb(bucket_rows),
            Self::vkb(bucket_wts),
            Self::vkb(inv_pos),
        ]);
        self.neutral();
        self.dispatch_wide(k, &bufs, 4, &push, (n_pairs as u32).div_ceil(64));
    }

    /// Fused gather+quant for the batched MoE pipeline: quantize `n_slots` BUCKET rows (each
    /// reading its source token row via `bucket_rows`) straight into the packed expert-grouped
    /// layout — one dispatch replaces the per-expert gather and per-expert quant stages.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_q8_gather(
        &self,
        a: &dyn Buffer,
        bucket_rows: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        n_slots: usize,
        k_dim: usize,
    ) {
        self.quant_q8_gather_with(a, bucket_rows, qa, dact, sact, None, n_slots, k_dim);
    }

    /// [`Self::quant_q8_gather`], on the outlier quantizer (`quant_q8.comp`'s `-DHI` build) when
    /// `hres` is given: a block whose largest activation stands over `QUANT_Q8_HI_RATIO` times
    /// above the rest carries its remainder and lane there (`[n_slots, k_dim/32]` `vec2`, 8 bytes
    /// a block, written for such blocks only) and is marked by the sign bit of its `dact`, which
    /// therefore only [`Self::matmul_mmq_experts_with`] can read. `None` is the plain build.
    #[allow(clippy::too_many_arguments)]
    pub fn quant_q8_gather_with(
        &self,
        a: &dyn Buffer,
        bucket_rows: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        hres: Option<&dyn Buffer>,
        n_slots: usize,
        k_dim: usize,
    ) {
        let (name, spv) = match hres {
            None => ("quant_q8_gather", crate::gemm::quant_q8_gather_spv()),
            Some(_) => ("quant_q8_gather_hi", crate::gemm::quant_q8_gather_hi_spv()),
        };
        // `hres` last when given; the plain build binds the first five (no allocation per call).
        let all = [
            Self::vkb(a),
            Self::vkb(bucket_rows),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(hres.unwrap_or(sact)),
        ];
        let bufs = &all[..5 + usize::from(hres.is_some())];
        let kq = self.be.kernel_sg(name, spv, bufs.len(), 12, 32);
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&(n_slots as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k_dim as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&32u32.to_ne_bytes());
        self.rounds(Rounds::ActInt8(if hres.is_some() {
            Q8_OUTLIER
        } else {
            Q8_PLAIN
        }));
        self.dispatch_wide(
            kq,
            bufs,
            bufs.len() - 2,
            &p,
            (n_slots * (k_dim / 32)).div_ceil(QUANT_Q8_BLOCKS_PER_WG) as u32,
        );
    }

    /// The x workgroup count of the expert GEMM `name` ([`expert_grid_x`] at this device's
    /// `maxComputeWorkGroupCount[0]`, `KernelLimits::workgroup_count_x`), or `None` once the
    /// refusal is kept for finishing the recorder to return: the dispatch is not recorded, and the
    /// open command buffer never runs. An `n` that is not a whole number of `bn`-column tiles is
    /// refused too: the grid would cover only the whole tiles (none at all below one tile), and
    /// the columns past them would keep whatever the output buffer held.
    fn expert_grid_x_or_refuse(
        &self,
        name: &str,
        dtype: infr_core::DType,
        rows: usize,
        bm: usize,
        n: usize,
        bn: usize,
    ) -> Option<u32> {
        if !n.is_multiple_of(bn) {
            self.fail(be(format!(
                "vulkan recorder: batched-MoE expert GEMM {name} ({dtype:?}) covers its output \
                 width in whole {bn}-column tiles, and n={n} is not a multiple of {bn}"
            )));
            return None;
        }
        let max_x = self.be.kernel_limits().workgroup_count_x;
        match expert_grid_x(rows, bm, n, bn, max_x) {
            Ok(gx) => Some(gx),
            Err(gx) => {
                self.fail(be(format!(
                    "vulkan recorder: batched-MoE expert GEMM {name} (rows={rows}, n={n}, \
                     {dtype:?}) needs {gx} workgroups in one grid dimension, past this device's \
                     maxComputeWorkGroupCount[0] of {max_x} — run prefill in smaller batches (a \
                     smaller INFR_UBATCH)"
                )));
                None
            }
        }
    }

    /// Batched-MoE epilogue: `dst[t] = Σ_s bucket_wts[p]·y_all[p]` over the token's `n_used`
    /// assignments (p = inv_pos[t·n_used+s]) — fixed slot order, deterministic, no atomics, and
    /// dst is written directly (no zero + per-expert accumulate passes). `prescaled` (llama4's
    /// weight-before-FFN): `bucket_wts` was already folded into the packed activations upstream
    /// (`moe_weight_scale`) — sum `y_all` unweighted instead of multiplying by `bucket_wts` again.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_scatter_reduce(
        &self,
        y_all: &dyn Buffer,
        bucket_wts: &dyn Buffer,
        inv_pos: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        ne: usize,
        n_used: usize,
        prescaled: bool,
    ) {
        let k = self.be.kernel(
            "moe_scatter_reduce",
            crate::gemm::moe_scatter_reduce_spv(),
            4,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(prescaled as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(y_all),
                Self::vkb(bucket_wts),
                Self::vkb(inv_pos),
                Self::vkb(dst),
            ],
            1,
            &push,
            ((rows * ne) as u32).div_ceil(64),
        );
    }

    /// Quantize f32 activations `a` \[m,k\] → int8 `qa` \[m,k\] + per-32-block f16 `dact`/`sact`
    /// ([m, k/32]) for the dp4a mmq matmul. (Pass 1 of mmq, reusable standalone.)
    pub fn quant_q8(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        self.quant_q8_with(a, qa, dact, sact, None, m, k);
    }

    /// [`Self::quant_q8`], on the outlier quantizer when `hres` (`[m, k/32]` `vec2`) is given:
    /// see [`Self::quant_q8_gather_with`].
    #[allow(clippy::too_many_arguments)]
    pub fn quant_q8_with(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        hres: Option<&dyn Buffer>,
        m: usize,
        k: usize,
    ) {
        let (name, spv) = match hres {
            None => ("quant_q8", crate::gemm::quant_q8_spv()),
            Some(_) => ("quant_q8_hi", crate::gemm::quant_q8_hi_spv()),
        };
        // `hres` last when given; the plain build binds the first four (no allocation per call).
        let all = [
            Self::vkb(a),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(hres.unwrap_or(sact)),
        ];
        let bufs = &all[..4 + usize::from(hres.is_some())];
        let kq = self.be.kernel_sg(name, spv, bufs.len(), 12, 32);
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&32u32.to_ne_bytes());
        self.rounds(Rounds::ActInt8(if hres.is_some() {
            Q8_OUTLIER
        } else {
            Q8_PLAIN
        }));
        self.dispatch_wide(
            kq,
            bufs,
            bufs.len() - 1,
            &p,
            (m * (k / 32)).div_ceil(QUANT_Q8_BLOCKS_PER_WG) as u32,
        );
    }

    /// [`Self::quant_q8`] with the second code of the two-code activations (`quant_q8.comp`'s
    /// `-DLO`): `qa`/`dact`/`sact` the first code (rounded against the f16 scale it is read with),
    /// its scale and sum; `qlo` \[m,k\] the second code, in steps of
    /// `dact / QUANT_Q8_LO_DIV`; `slo` (\[m, k/32\], f32) what `sact` and the second code
    /// leave of each block's sum, in units of that same step (`dact / QUANT_Q8_LO_DIV`).
    #[allow(clippy::too_many_arguments)]
    pub fn quant_q8_lo(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        qlo: &dyn Buffer,
        slo: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        let bufs = [
            Self::vkb(a),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
            Self::vkb(qlo),
            Self::vkb(slo),
        ];
        let kq = self.be.kernel_sg(
            "quant_q8_lo",
            crate::gemm::quant_q8_lo_spv(),
            bufs.len(),
            12,
            32,
        );
        let mut p = [0u8; 12];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&32u32.to_ne_bytes());
        self.rounds(Rounds::ActInt8(Q8_TWO_CODE));
        self.dispatch_wide(
            kq,
            &bufs,
            bufs.len() - 1,
            &p,
            (m * (k / 32)).div_ceil(QUANT_Q8_BLOCKS_PER_WG) as u32,
        );
    }

    /// Weighted accumulate of all selected experts' down outputs into hidden:
    /// `hidden[row*ne+i] += Σ_slot wts[row*n_used+slot] * down[(row*n_used+slot)*ne + i]`. Folds the
    /// per-expert axpys into one op. `rows` widens this to independent tokens via grid.y (the MoE
    /// small-m fast path — see `Op::MoeFfn` in adapter.rs); `rows == 1` is the original decode call.
    /// `prescaled` (llama4's weight-before-FFN): `wts` was already folded into the gate/up
    /// activations upstream (`moe_weight_scale`) — sum `down` unweighted instead of multiplying by
    /// `wts` again.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_accumulate(
        &self,
        down: &dyn Buffer,
        wts: &dyn Buffer,
        hidden: &dyn Buffer,
        ne: usize,
        n_used: usize,
        rows: usize,
        prescaled: bool,
    ) {
        let k = self
            .be
            .kernel("moe_accumulate", crate::gemm::moe_accumulate_spv(), 3, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(prescaled as u32).to_ne_bytes());
        self.neutral();
        self.dispatch3(
            k,
            &[Self::vkb(down), Self::vkb(wts), Self::vkb(hidden)],
            1,
            &push,
            (ne as u32).div_ceil(64),
            rows as u32,
            1,
        );
    }

    /// `acc += wts[slot] * x` (indexed axpy) — the scale is read from a GPU buffer (the on-GPU router
    /// weights), so the weighted MoE expert accumulate needs no host scale.
    pub fn add_scaled_id(
        &self,
        x: &dyn Buffer,
        wts: &dyn Buffer,
        slot: usize,
        acc: &dyn Buffer,
        n: usize,
    ) {
        let k = self
            .be
            .kernel("add_scaled_id", crate::gemm::add_scaled_id_spv(), 3, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(slot as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(wts), Self::vkb(acc)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// `acc += scale * x` (axpy), in place into `acc`. Accumulates weighted MoE expert outputs into
    /// the resident hidden state on the GPU (chained across experts via WAW barriers on `acc`).
    /// In-place elementwise scalar multiply: `y[i] *= scale` for `i < n` (gemma4 layer output scale).
    pub fn scale(&self, y: &dyn Buffer, scale: f32, n: usize) {
        let k = self.be.kernel("scale", crate::gemm::scale_spv(), 1, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(y)], 1, &push, (n as u32).div_ceil(64));
    }

    /// Elementwise softcap `y[i] = cap·tanh(x[i]/cap)` (gemma final-logit / attn softcap). In-place
    /// safe — bind `x == y`.
    pub fn softcap(&self, x: &dyn Buffer, y: &dyn Buffer, cap: f32, n: usize) {
        let k = self.be.kernel("softcap", crate::gemm::softcap_spv(), 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&cap.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    pub fn add_scaled(&self, x: &dyn Buffer, acc: &dyn Buffer, scale: f32, n: usize) {
        let k = self
            .be
            .kernel("add_scaled", crate::gemm::add_scaled_spv(), 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&scale.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(acc)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Elementwise add; in place allowed (`a` may equal `y`).
    pub fn add(&self, a: &dyn Buffer, b: &dyn Buffer, y: &dyn Buffer, n: usize) {
        let k = self.be.kernel("add", crate::gemm::add_spv(), 3, 4);
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(a), Self::vkb(b), Self::vkb(y)],
            1,
            &(n as u32).to_ne_bytes(),
            (n as u32).div_ceil(64),
        );
    }

    /// Broadcast bias add: `y[i] = x[i] + bias[i % n]` over `rows*n` elements (Qwen2 q/k/v `Wx+b`).
    pub fn add_bias(
        &self,
        x: &dyn Buffer,
        bias: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
    ) {
        let total = (rows * n) as u32;
        let k = self
            .be
            .kernel("add_bias", crate::gemm::add_bias_spv(), 3, 8);
        let mut pc = (n as u32).to_ne_bytes().to_vec();
        pc.extend_from_slice(&total.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(bias), Self::vkb(y)],
            1,
            &pc,
            total.div_ceil(64),
        );
    }

    /// Broadcast multiply: `dst[i] = x[i] * vec[i % n]` over `total = rows*n` elements
    /// (diffusion-gemma's router input scale — the multiplicative twin of `add_bias`).
    pub fn mul_vec(&self, x: &dyn Buffer, vec: &dyn Buffer, y: &dyn Buffer, rows: usize, n: usize) {
        let total = (rows * n) as u32;
        let k = self.be.kernel("mul_vec", crate::gemm::mul_vec_spv(), 3, 8);
        let mut pc = (n as u32).to_ne_bytes().to_vec();
        pc.extend_from_slice(&total.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(vec), Self::vkb(y)],
            1,
            &pc,
            total.div_ceil(64),
        );
    }

    /// Prism's block Walsh-Hadamard transform over `rows` rows of `n` (`Op::Hadamard`, whose
    /// geometry `infr_core::graph::check_hadamard` has checked); in place allowed (`x` may equal
    /// `y`). Refuses an element count past the shader's `uint` index rather than truncating it.
    #[allow(clippy::too_many_arguments)]
    pub fn hadamard(
        &self,
        x: &dyn Buffer,
        signs: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
        block: usize,
        inverse: bool,
    ) -> Result<()> {
        let Some(total) = rows.checked_mul(n).and_then(|t| u32::try_from(t).ok()) else {
            return Err(be(format!(
                "hadamard: {rows} rows of {n} elements exceed hadamard.comp's u32 element index"
            )));
        };
        let blocks = total / block as u32;
        // The build is fixed by the block alone: the narrow one takes chunks of
        // `HADAMARD_NARROW_BLOCK` elements, so it serves the blocks that fit it, several to a
        // workgroup; the wide one takes a workgroup per block.
        let (name, spv, chunk) = if block <= HADAMARD_NARROW_BLOCK {
            (
                "hadamard_s128",
                crate::gemm::hadamard_narrow_spv(),
                HADAMARD_NARROW_BLOCK,
            )
        } else {
            ("hadamard", crate::gemm::hadamard_spv(), block)
        };
        let k = self.be.kernel(name, spv, 3, 16);
        let mut pc = Vec::with_capacity(16);
        for w in [n as u32, block as u32, u32::from(inverse), blocks] {
            pc.extend_from_slice(&w.to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(signs), Self::vkb(y)],
            1,
            &pc,
            (total as usize).div_ceil(chunk) as u32,
        );
        Ok(())
    }

    /// qwen35moe shared-expert combine: `dst[r,c] = moe[r,c] + sigmoid(gate[r]) * shexp[r,c]` over
    /// `total = rows*n` elements — `gate` is a length-`rows` buffer (one raw pre-sigmoid logit per
    /// row), broadcast across each row's `n` columns (the row-broadcast twin of `mul_vec`'s
    /// column broadcast). See `Op::MoeSharedExpertAdd`'s doc.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_shared_expert_add(
        &self,
        moe: &dyn Buffer,
        shexp: &dyn Buffer,
        gate: &dyn Buffer,
        dst: &dyn Buffer,
        rows: usize,
        n: usize,
    ) {
        let total = (rows * n) as u32;
        let k = self.be.kernel(
            "moe_shared_expert_add",
            crate::gemm::moe_shared_expert_add_spv(),
            4,
            8,
        );
        let mut pc = (n as u32).to_ne_bytes().to_vec();
        pc.extend_from_slice(&total.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(moe),
                Self::vkb(shexp),
                Self::vkb(gate),
                Self::vkb(dst),
            ],
            1,
            &pc,
            total.div_ceil(64),
        );
    }

    /// Like [`Self::moe_accumulate`], but scales each selected expert's down output by a per-expert
    /// weight BEFORE the weighted sum: `hidden[row*ne+i] += sum_slot wts[row*n_used+slot] *
    /// dscale[ids[row*n_used+slot]] * down[(row*n_used+slot)*ne+i]` (diffusion-gemma
    /// `ffn_down_exps.scale`). `ids` is the same expert-id buffer `moe_topk` filled. `rows` widens
    /// this to independent tokens via grid.y (the MoE small-m fast path); `rows == 1` is the
    /// original per-token call.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_accumulate_scaled(
        &self,
        down: &dyn Buffer,
        wts: &dyn Buffer,
        ids: &dyn Buffer,
        dscale: &dyn Buffer,
        hidden: &dyn Buffer,
        ne: usize,
        n_used: usize,
        rows: usize,
    ) {
        let k = self.be.kernel(
            "moe_accumulate_scaled",
            crate::gemm::moe_accumulate_scaled_spv(),
            5,
            8,
        );
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(ne as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n_used as u32).to_ne_bytes());
        self.neutral();
        self.dispatch3(
            k,
            &[
                Self::vkb(down),
                Self::vkb(wts),
                Self::vkb(ids),
                Self::vkb(dscale),
                Self::vkb(hidden),
            ],
            1,
            &push,
            (ne as u32).div_ceil(64),
            rows as u32,
            1,
        );
    }

    /// Free the recorder's transient Vulkan objects — the query pool (if any), the command buffer,
    /// and every descriptor-pool tranche. `Recorder` has no `Drop` (by design — the arena pools
    /// would otherwise be reported live at `vkDestroyDevice`), so `finish`/`finish_nowait` must
    /// call this on BOTH their success AND their `?`-error exits (as `discard` and a failed
    /// `end_segment` do); a bare early return would leak these — and it leaks precisely on
    /// device-lost, exactly when those live pools then trip `vkDestroyDevice`. Call once per
    /// recorder.
    fn free_transient(&self) {
        let device = &self.be.shared.device;
        // A command buffer this recorder already submitted may still read its descriptor pools
        // and write its profiling timestamps (`query_pool`, shared by every buffer of the
        // recorder): wait for those before anything is destroyed. A failed wait poisoned the
        // backend, and then nothing is freed, as after any failed wait (see `gpu_wait`).
        if self.drain_flushed().is_err() {
            return;
        }
        unsafe {
            // query_pool is null unless prof_ops created one; the null check is equivalent to `prof_ops`.
            if self.query_pool != vk::QueryPool::null() {
                device.destroy_query_pool(self.query_pool, None);
            }
            if self.seg_query_pool.get() != vk::QueryPool::null() {
                device.destroy_query_pool(self.seg_query_pool.get(), None);
            }
            self.watch.borrow_mut().destroy(device);
            let cmd_pool = *self
                .be
                .shared
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            device.free_command_buffers(cmd_pool, &[self.cmd.get()]);
            for p in self.pools.borrow().iter() {
                device.destroy_descriptor_pool(*p, None);
            }
        }
    }

    /// End recording, submit once, wait, and release transient objects.
    pub fn finish(self) -> Result<()> {
        self.finish_timed().map(|_| ())
    }

    /// [`Self::finish`], returning the segment's GPU time in nanoseconds: the interval between
    /// its opening and closing timestamps, as `account_segment` measures it for the submit
    /// splitter. `None` when the segment was untimed (the queue family writes no timestamps) or
    /// the stamps could not be read.
    ///
    /// Only the last segment is timed: command buffers the recorder already submitted at a
    /// `rollover` are not included.
    pub fn finish_timed(self) -> Result<Option<u64>> {
        if let Err(e) = self.settle() {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
        let device = &self.be.shared.device;
        let t_record = self.t0.elapsed();
        if self.stages {
            tracing::info!("[prof] barriers emitted = {}", self.barriers.borrow());
        }
        // Final timestamp so the last op has an interval to close.
        if self.prof_ops {
            let idx = self.ts_labels.borrow().len() as u32;
            unsafe {
                device.cmd_write_timestamp(
                    self.cmd.get(),
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.query_pool,
                    idx,
                );
            }
        }
        self.stamp_segment_end();
        // Each fallible step frees the transient objects before propagating — see `free_transient`.
        if let Err(e) = unsafe { crate::end_for_host(device, self.cmd.get()) } {
            self.free_transient();
            return Err(be(format!("end cmd: {e}")));
        }
        let desc = self.submit_desc();
        // The wait fence rides on this submit, so waiting adds no submit. A submit that failed
        // with an ordinary error queued nothing and its objects are freed; any failure that
        // poisons the backend (a failed wait, a lost device) leaves them to the GPU that may
        // still be running them: leaked, never freed (see `gpu_wait`).
        let submitted = std::time::Instant::now();
        let waited = self.be.shared.submit_wait(
            &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&self.cmd.get()))],
            &|| format!("a forward submitted as one command buffer of {desc}"),
        );
        if let Err(e) = waited {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
        // Remembered only now: a failed submit or wait names this segment itself.
        let recent = self.be.shared.note_segment_submitted_at(desc, submitted);
        // A missing closing stamp poisons the backend (see `account_segment`); what the reset
        // discarded is leaked like any other failed wait.
        let gpu_ns = account_segment(&self.be.shared, self.seg_query_pool.get(), desc, recent)?;
        account_work(
            &self.be.shared,
            &mut self.watch.borrow_mut(),
            &self.seg_work.borrow(),
            gpu_ns,
        );
        if self.stages {
            tracing::info!(
                "[prof] record={:.1}ms submit+gpu={:.1}ms",
                t_record.as_secs_f64() * 1e3,
                (self.t0.elapsed() - t_record).as_secs_f64() * 1e3,
            );
        }
        // Report BEFORE freeing (report_timestamps reads the query pool); `free_transient` then
        // destroys it. Order matches the old success path.
        if self.prof_ops {
            self.report_timestamps();
        }
        self.free_transient();
        Ok(gpu_ns)
    }

    /// Abandon a partially recorded command buffer WITHOUT submitting it, releasing exactly what
    /// [`Self::finish`] releases (command buffer, descriptor pools, query pool) — the shutdown path
    /// (`adapter::execute_static`'s abort on the `infr_core::shutdown` latch).
    ///
    /// The point is that the work recorded so far is WASTE: the forward it belongs to is being
    /// abandoned, so nothing will ever read what those dispatches would write. Submitting it anyway
    /// (the obvious `finish()`) would add a whole segment of GPU time to how long Ctrl-C takes —
    /// and would hand the driver more work at the exact moment we are trying to stop giving it any.
    /// Dropping the recorder instead is not an option: it has no `Drop`, so its descriptor pools
    /// would outlive it and `vkDestroyDevice` would (rightly) be reported as destroying a device
    /// with live pools.
    ///
    /// Only the NOT-yet-submitted buffer is abandoned. Anything already on the queue is still
    /// drained by the caller — a submitted command buffer cannot be cancelled, only waited on.
    pub fn discard(self) -> Result<()> {
        // Freed even when ending fails: an early return would leak the command buffer and pools.
        let ended = unsafe { self.be.shared.device.end_command_buffer(self.cmd.get()) };
        self.free_transient();
        ended.map_err(|e| be(format!("end cmd: {e}")))
    }

    /// [`Self::finish`]'s pipelined twin: end recording and submit WITHOUT waiting, returning a
    /// `PendingSegment` whose `PendingSegment::wait` blocks on a fence and releases the
    /// command buffer / descriptor pools. The paged-MoE executor uses this to keep staging the
    /// next segment's expert uploads on the CPU while the GPU chews the one just submitted
    /// (`adapter::execute_paged_moe`'s ring rotation). Profiling recorders (INFR_PROF /
    /// INFR_PROF_OPS) degrade to the blocking [`Self::finish`] — their reports need completed
    /// timestamps — and hand back an already-drained segment, so callers need no special case.
    ///
    /// The NEXT recorder on this queue must open with [`Self::seed_barrier`]: hazard tracking is
    /// per-recorder, so cross-submission RAW/WAR ordering (scratch reuse, arena-slot rewrites vs
    /// a prior segment's reads) is otherwise invisible to it.
    pub fn finish_nowait(self) -> Result<PendingSegment> {
        if let Err(e) = self.check_failed() {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
        let desc = self.submit_desc();
        let earlier_dispatches = self.flushed_dispatches.get();
        if self.stages || self.prof_ops {
            let shared = std::sync::Arc::clone(&self.be.shared);
            let drained_gpu_ns = self.finish_timed()?;
            return Ok(PendingSegment {
                drained_gpu_ns,
                shared,
                fence: None,
                cmd: vk::CommandBuffer::null(),
                pools: Vec::new(),
                seg_query_pool: vk::QueryPool::null(),
                watch: WatchStamps::default(),
                work: crate::work::SegmentWork::default(),
                earlier: Vec::new(),
                earlier_dispatches,
                desc,
                recent: 0,
            });
        }
        let device = &self.be.shared.device;
        self.stamp_segment_end();
        // On SUCCESS the cmd buffer + pools are handed to the returned `PendingSegment` (freed in
        // its `wait`); on every ERROR exit we own them still and must free them here (`Recorder`
        // has no `Drop`) — see `free_transient`.
        if let Err(e) = unsafe { crate::end_for_host(device, self.cmd.get()) } {
            self.free_transient();
            return Err(be(format!("end cmd: {e}")));
        }
        if let Err(e) = self.be.shared.live() {
            self.free_transient();
            return Err(e);
        }
        let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(f) => f,
            Err(e) => {
                self.free_transient();
                return Err(be(format!("create fence: {e}")));
            }
        };
        let submit =
            unsafe {
                device.queue_submit(
                    self.be.shared.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(std::slice::from_ref(&self.cmd.get()))],
                    fence,
                )
            };
        if let Err(e) = submit {
            // Poison BEFORE touching transient handles: on `ERROR_DEVICE_LOST` the backend is
            // poisoned immediately and in-flight / transient objects are leaked rather than freed.
            let err = self
                .be
                .shared
                .submit_failed(e, &format!("a forward segment of {desc}"));
            if !self.be.shared.poisoned() {
                unsafe { device.destroy_fence(fence, None) };
                self.free_transient();
            }
            return Err(err);
        }
        Ok(PendingSegment {
            drained_gpu_ns: None,
            shared: std::sync::Arc::clone(&self.be.shared),
            fence: Some(fence),
            cmd: self.cmd.get(),
            pools: self.pools.borrow().clone(),
            seg_query_pool: self.seg_query_pool.get(),
            watch: std::mem::take(&mut *self.watch.borrow_mut()),
            work: std::mem::take(&mut *self.seg_work.borrow_mut()),
            earlier: self.flushed.borrow_mut().drain(..).collect(),
            earlier_dispatches,
            desc,
            recent: self.be.shared.note_segment_submitted(desc),
        })
    }

    /// Write the segment's closing GPU timestamp (index 1 of `seg_query_pool`), the last command
    /// before the command buffer ends. No-op on an untimed recorder.
    fn stamp_segment_end(&self) {
        if self.seg_query_pool.get() != vk::QueryPool::null() {
            unsafe {
                self.be.shared.device.cmd_write_timestamp(
                    self.cmd.get(),
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.seg_query_pool.get(),
                    1,
                );
            }
        }
    }

    /// Unconditional global compute+transfer barrier — the mandatory FIRST command of a recorder
    /// that continues a [`Self::finish_nowait`]-submitted stream. Hazard tracking starts empty per
    /// recorder, so the ordering between this segment's dispatches/copies and the in-flight
    /// previous segment's (pooled scratch reuse, pager arena-slot rewrites after reads) must be
    /// seeded explicitly; `vkCmdPipelineBarrier`'s scope spans submission order on the queue, so
    /// this one barrier orders the whole segment after everything already submitted.
    pub fn seed_barrier(&self) {
        let mb = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
            );
        unsafe {
            self.be.shared.device.cmd_pipeline_barrier(
                self.cmd.get(),
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
        *self.barriers.borrow_mut() += 1;
    }

    /// End recording WITHOUT submitting, returning ONE resubmittable [`RecordedSegment`] — the
    /// building block of a [`RecordedCmd`]. Only meaningful for a `new_persistent` recorder; the
    /// descriptor sets bind the (persistent) decode buffers, so replays stay valid as long as those
    /// buffers live.
    ///
    /// A decode recording that must be watchdog-split records several segments back to back
    /// (`adapter::record_decode_replay`): each continuation recorder opens with [`Self::seed_barrier`]
    /// and its own segment is a SEPARATE submit at replay time, so no single submit can trip the
    /// per-submit GPU hang watchdog. A discrete GPU records the whole decode into one segment.
    pub(crate) fn end_segment(self) -> Result<RecordedSegment> {
        if let Err(e) = self.settle() {
            if !self.be.shared.poisoned() {
                self.free_transient();
            }
            return Err(e);
        }
        if self.stages {
            tracing::info!("[prof] barriers emitted = {}", self.barriers.borrow());
        }
        if let Err(e) = unsafe { crate::end_for_host(&self.be.shared.device, self.cmd.get()) } {
            self.free_transient();
            return Err(be(format!("end cmd: {e}")));
        }
        Ok(RecordedSegment {
            cmd: self.cmd.get(),
            pools: self.pools.borrow().clone(),
            desc: self.submit_desc(),
        })
    }

    /// End recording WITHOUT submitting, returning a single-segment [`RecordedCmd`] the caller can
    /// replay across tokens (skipping per-token re-recording). The one-segment shape is the tuned
    /// fast path taken by every discrete GPU; a device that watchdog-splits its decode builds a
    /// multi-segment [`RecordedCmd`] from `Self::end_segment` instead.
    pub fn finish_record(self) -> Result<RecordedCmd> {
        let shared = std::sync::Arc::clone(&self.be.shared);
        let seg = self.end_segment()?;
        Ok(RecordedCmd::from_shared_segments(shared, vec![seg]))
    }

    /// Read back per-dispatch timestamps and print GPU time aggregated by label (the kernel
    /// name, unless overridden via [`label_next`](Self::label_next) or the shape itemizers).
    /// Each label's total also feeds the process-wide aggregate (`infr_prof_rt::gpu_add`),
    /// printed once at exit — and merged with the host-side function table when the binary was
    /// ALSO built with `--features profile`.
    fn report_timestamps(&self) {
        let labels = self.ts_labels.borrow();
        let n = labels.len();
        if n == 0 {
            return;
        }
        if self.ts_dropped.get() > 0 {
            tracing::warn!(
                "[prof_ops] WARNING: {} dispatches past the {}-timestamp query pool went unstamped",
                self.ts_dropped.get(),
                Self::MAX_TS,
            );
        }
        // Read without waiting, with availability: after a hang-watchdog reset the fence signals
        // although stamps were never written, and a `WAIT` read of those never returns (see
        // `account_segment`).
        let mut stamps = vec![[0u64; 2]; n + 1];
        let read = unsafe {
            self.be.shared.device.get_query_pool_results(
                self.query_pool,
                0,
                &mut stamps,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
            )
        };
        let missing = stamps.iter().filter(|s| s[1] == 0).count();
        if !matches!(read, Ok(()) | Err(vk::Result::NOT_READY)) || missing > 0 {
            tracing::warn!(
                "[prof_ops] WARNING: no per-op report for this submit: {missing} of {} timestamps \
                 were never written ({read:?})",
                n + 1
            );
            return;
        }
        let ticks: Vec<u64> = stamps.iter().map(|s| s[0]).collect();
        let period = unsafe {
            self.be
                .shared
                .instance
                .get_physical_device_properties(self.be.shared.physical_device)
        }
        .limits
        .timestamp_period; // ns per tick
                           // Accounted, aggregated and printed by the shared reporter (`infr_core::prof::OpProf`),
                           // which is where the `gpu_add` fold into the process-wide exit table now happens too — the
                           // same code path metal and the cpu backend report through, so the three tables are
                           // column-for-column comparable.
        let mut p = infr_core::prof::OpProf::new("vulkan", infr_core::prof::Unit::Device);
        for i in 0..n {
            let us = (ticks[i + 1].wrapping_sub(ticks[i]) as f64) * period as f64 / 1000.0;
            p.add(labels[i], us);
        }
        p.flush();
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// Start recording a single-submit forward.
    pub fn recorder(&self) -> Result<Recorder<'_>> {
        Recorder::new(self)
    }

    /// Start recording a resubmittable forward — `finish_record` returns a [`RecordedCmd`] to replay.
    pub fn recorder_persistent(&self) -> Result<Recorder<'_>> {
        Recorder::new_persistent(self)
    }
}

/// One resubmittable command buffer of a [`RecordedCmd`] (from [`Recorder::end_segment`]). Owns
/// its command buffer + descriptor pools (whose sets bind the persistent decode buffers); a
/// `RecordedCmd` frees them all on drop after the GPU drains.
pub(crate) struct RecordedSegment {
    cmd: vk::CommandBuffer,
    pools: Vec<vk::DescriptorPool>,
    /// Dispatches recorded into this one segment, and its first and last kernel.
    desc: SubmitDesc,
}

/// A pre-recorded, resubmittable decode step (from [`Recorder::finish_record`], or accumulated from
/// `Recorder::end_segment` on a splitting device). Replaying it skips per-token re-recording in
/// the GPU-resident decode loop.
///
/// The step is one or more `RecordedSegment`s. A discrete GPU (no submit cap) records the whole
/// decode into ONE segment and replays it in a single submit — the tuned fast path, unchanged. A
/// device that must split its forward against the per-submit GPU hang watchdog records the decode
/// across several watchdog-sized segments (`adapter::record_decode_replay`), and [`Self::replay`]
/// submits each SEPARATELY so no single submit is ever the whole (potentially >2 s) decode. The
/// same `_dyn`/params/ring decode semantics are preserved either way — splitting only distributes
/// the identical dispatch stream across command buffers, with a seeded global barrier at each
/// segment head carrying cross-segment ordering.
pub struct RecordedCmd {
    shared: std::sync::Arc<crate::VulkanShared>,
    /// One (discrete) or several (watchdog-split) resubmittable segments, in execution order.
    segments: Vec<RecordedSegment>,
    /// Dispatches in ONE replay of the WHOLE recording (summed across segments). `replay_n(n)` puts
    /// `n` copies of a single-segment recording into one submit, so this is what bounds a chain
    /// against the GPU hang watchdog — see `Self::max_chain`.
    dispatches: usize,
}

impl RecordedCmd {
    pub(crate) fn from_shared_segments(
        shared: std::sync::Arc<crate::VulkanShared>,
        segments: Vec<RecordedSegment>,
    ) -> Self {
        let dispatches = segments.iter().map(|s| s.desc.dispatches).sum();
        Self {
            shared,
            segments,
            dispatches,
        }
    }

    /// `n` replays of this recording as a failed wait names them.
    fn replay_desc(&self, n: usize) -> String {
        let desc = SubmitDesc {
            dispatches: self.dispatches * n,
            first: self.segments.first().and_then(|s| s.desc.first),
            last: self.segments.last().and_then(|s| s.desc.last),
        };
        format!(
            "{n} decode replay(s) of {} segment(s), {desc}",
            self.segments.len()
        )
    }

    /// Assemble a (possibly multi-segment) recording — the watchdog-split decode path.
    pub(crate) fn from_segments(
        be_: &crate::VulkanBackend,
        segments: Vec<RecordedSegment>,
    ) -> Self {
        Self::from_shared_segments(std::sync::Arc::clone(&be_.shared), segments)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl RecordedCmd {
    /// The longest chain `replay_n` may be given on this device: `n` copies of the recording go
    /// into ONE submit, and the GPU hang watchdog is armed per submit, so an unbounded chain is
    /// the same device-lost trap the forward-pass splitter exists to close (on the surveyed 2-CU
    /// iGPU a decode step is ~213 ms, so the old ceiling of 64 would have been ~13.6 s in a single
    /// command buffer). Bounded by the SAME measured dispatch cap the splitter uses; `usize::MAX`
    /// (no bound) on a device that never splits, which is every discrete GPU. A multi-segment
    /// recording only exists on a splitting device whose decode already EXCEEDS the cap, so this
    /// returns 1 there — `replay_n` never packs copies of a split decode.
    pub fn max_chain(&self) -> usize {
        let cap = self
            .shared
            .submit_dispatch_cap
            .load(std::sync::atomic::Ordering::Relaxed);
        let prefill_only = self
            .shared
            .split_prefill_only
            .load(std::sync::atomic::Ordering::Relaxed);
        if cap == 0 || prefill_only || self.dispatches == 0 {
            return usize::MAX;
        }
        // Always at least one: a single decode step is indivisible, and it is short enough on
        // every device we have measured.
        (cap / self.dispatches).max(1)
    }

    /// Resubmit the recording `n` times back to back and wait once — the chained decode's n
    /// iterations. On the single-segment (discrete) fast path this is ONE queue submission of `n`
    /// copies (legal via SIMULTANEOUS_USE); the recording's leading global barrier orders
    /// consecutive iterations. Callers must clamp `n` to [`Self::max_chain`] — see
    /// `adapter::execute_chain`. A multi-segment (watchdog-split) recording only ever reaches here
    /// with `n == 1` (its `max_chain` is 1), and each iteration is a full `Self::replay`.
    pub fn replay_n(&self, n: usize) -> Result<()> {
        let [seg] = &self.segments[..] else {
            // Watchdog-split recording: replay the whole (already per-segment-split) decode n times.
            for _ in 0..n {
                self.replay()?;
            }
            return Ok(());
        };
        let cmds = vec![seg.cmd; n];
        // The wait fence rides on the replay's own submit: no extra submit per token.
        self.shared
            .submit_wait(&[vk::SubmitInfo::default().command_buffers(&cmds)], &|| {
                self.replay_desc(n)
            })
    }

    /// Resubmit the recording and wait for completion. Each segment is a SEPARATE `vkQueueSubmit`,
    /// so the GPU hang watchdog — armed per submit — sees a split decode as several short jobs
    /// running back-to-back on the queue rather than one long one. The segments still execute in
    /// submission order and each continuation segment's leading `seed_barrier` carries the
    /// cross-segment RAW/WAR memory dependency (a pipeline barrier's first scope spans everything
    /// submitted earlier on the same queue). A discrete GPU has exactly ONE segment, so this is a
    /// single submit + wait — byte-identical to the record-once fast path.
    ///
    /// A submit that fails part-way still waits for the segments submitted before it, so the
    /// recording has stopped running when this returns either way: a caller holding a lock until
    /// the replay is over (the dense streaming replay, `adapter::current_replay`) holds it that
    /// long on the error path too. On a lost device the wait returns at once with its own error,
    /// and every wait is bounded (`gpu_wait`), so the lock is never held forever.
    pub fn replay(&self) -> Result<()> {
        self.shared.live()?;
        let device = &self.shared.device;
        let (last, head) = self
            .segments
            .split_last()
            .expect("a recording has at least one segment");
        for seg in head {
            let submitted = unsafe {
                device.queue_submit(
                    self.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&seg.cmd))],
                    vk::Fence::null(),
                )
            };
            if let Err(e) = submitted {
                let err = self.shared.submit_failed(e, &self.replay_desc(1));
                return Err(
                    match self.shared.wait_queue_idle(&|| {
                        format!(
                            "the segments submitted before a failed {}",
                            self.replay_desc(1)
                        )
                    }) {
                        Ok(()) => err,
                        Err(w) => be(format!(
                            "{err} (and the wait for the segments submitted before it: {w})"
                        )),
                    },
                );
            }
        }
        // The wait fence rides on the last segment's own submit: no extra submit per token. That
        // segment opens with a global barrier over the ones before it (`seed_barrier`), so its
        // completion is the whole recording's.
        self.shared.submit_wait(
            &[vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&last.cmd))],
            &|| self.replay_desc(1),
        )
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Drop for RecordedCmd {
    fn drop(&mut self) {
        // A replay that never completed may still be executing these command buffers: on a
        // failed wait they are leaked, not freed (see `gpu_wait`).
        let idle = self
            .shared
            .wait_queue_idle(&|| format!("{} before freeing it", self.replay_desc(1)));
        if idle.is_err() {
            return;
        }
        let device = &self.shared.device;
        unsafe {
            let cmd_pool = *self
                .shared
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for seg in &self.segments {
                device.free_command_buffers(cmd_pool, &[seg.cmd]);
                for p in &seg.pools {
                    device.destroy_descriptor_pool(*p, None);
                }
            }
        }
    }
}

/// A submitted-but-unwaited segment from [`Recorder::finish_nowait`]: holds the fence its submit
/// signals plus the transient objects (command buffer, descriptor pools) that must outlive GPU
/// execution. [`Self::wait`] blocks on the fence and releases everything; `Drop` does the same
/// (best-effort) so an error path can never free a command buffer the GPU still owns.
pub struct PendingSegment {
    /// The GPU time of a segment `finish_nowait` already drained (a profiling recorder degrades
    /// to the blocking finish), which `wait_timed` then reports; `None` otherwise.
    drained_gpu_ns: Option<u64>,
    shared: std::sync::Arc<crate::VulkanShared>,
    /// `None` = already drained (the profiling degrade path in `finish_nowait`, or after `wait`).
    fence: Option<vk::Fence>,
    cmd: vk::CommandBuffer,
    pools: Vec<vk::DescriptorPool>,
    /// The recorder's `seg_query_pool`, read and destroyed once the fence signals.
    seg_query_pool: vk::QueryPool,
    /// The recorder's timed dispatches, read into the work estimate once the fence signals.
    watch: WatchStamps,
    /// The estimated work recorded into this command buffer, set against its GPU time once the
    /// fence signals.
    work: crate::work::SegmentWork,
    /// Command buffers the same recorder submitted before this one ([`Recorder::rollover`]) and
    /// has not waited for, oldest first: waited before this one, which holds the descriptor pools
    /// they use.
    earlier: Vec<PendingSegment>,
    /// Dispatches in every command buffer the same recorder submitted before this one, waited
    /// for or not.
    earlier_dispatches: usize,
    /// Dispatches this segment carried — the submit splitter sums them across a forward to feed
    /// `VulkanBackend::observe_forward` — and its first and last kernel, for a failed wait.
    desc: SubmitDesc,
    /// Its id among the segments a later failure reports (`VulkanShared::note_segment_submitted`).
    recent: u64,
}

impl PendingSegment {
    /// Dispatches recorded into this segment's command buffer, and into those the same recorder
    /// submitted before it.
    pub fn dispatches(&self) -> usize {
        self.desc.dispatches + self.earlier_dispatches
    }
}

impl PendingSegment {
    /// Block until the segment's GPU work completes, then release its transient objects.
    pub fn wait(mut self) -> Result<()> {
        self.drain().map(|_| ())
    }

    /// [`Self::wait`], returning this segment's own GPU time in nanoseconds (not that of the
    /// earlier segments its recorder rolled over), as [`Recorder::finish_timed`] does: `None`
    /// for an untimed segment.
    pub fn wait_timed(mut self) -> Result<Option<u64>> {
        self.drain()
    }

    fn drain(&mut self) -> Result<Option<u64>> {
        for seg in std::mem::take(&mut self.earlier) {
            seg.wait()?;
        }
        let Some(fence) = self.fence.take() else {
            return Ok(self.drained_gpu_ns.take()); // already drained
        };
        let desc = self.desc;
        self.shared
            .wait_fences(&[fence], &|| format!("a forward segment of {desc}"))?;
        // Only reached once the segment completed: a failed wait (above, or a backend already
        // poisoned) returns first and leaks the command buffer, pools and fence the GPU may still
        // be using (see `gpu_wait`).
        let gpu_ns = account_segment(&self.shared, self.seg_query_pool, desc, self.recent)?;
        account_work(&self.shared, &mut self.watch, &self.work, gpu_ns);
        let device = &self.shared.device;
        unsafe {
            if self.seg_query_pool != vk::QueryPool::null() {
                device.destroy_query_pool(self.seg_query_pool, None);
                self.seg_query_pool = vk::QueryPool::null();
            }
            device.destroy_fence(fence, None);
            let cmd_pool = *self
                .shared
                .cmd_pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            device.free_command_buffers(cmd_pool, &[self.cmd]);
            for p in self.pools.drain(..) {
                device.destroy_descriptor_pool(p, None);
            }
        }
        Ok(gpu_ns)
    }
}

/// Add one segment's GPU interval to the backend's running sum (or count it untimed) — the input
/// `crate::ForwardClock` judges a forward by — once its fence has signalled. `qp` is that
/// segment's two-stamp pool, null when it was recorded untimed; it is only read here, never
/// destroyed. Returns the interval in ns, `None` for an untimed segment.
///
/// The stamps double as a completion check. A signalled fence does not prove the work ran: after a
/// hang-watchdog reset (Windows TDR, an engine timeout) AMD's Windows driver signalled the fence of
/// a forward on the integrated GPU after about 6 s, and a `WAIT` read of its stamps then never
/// returned, spinning a core (`docs/internals/dispatch.md` section 0b). So the stamps are read
/// WITHOUT waiting, and a closing stamp (the segment's last command) missing after the fence
/// signalled poisons the backend: whatever that segment should have written cannot be trusted. A
/// lost device met by the read poisons it too. Nothing else has this check: an untimed segment (a
/// queue without timestamps), a decode replay (`RecordedCmd`: persistent recorders carry no
/// stamps), a one-shot or staging copy. Dropped work there is reported only by the next submit
/// (`docs/backlog.md` B222).
fn account_segment(
    shared: &crate::VulkanShared,
    qp: vk::QueryPool,
    desc: SubmitDesc,
    recent: u64,
) -> Result<Option<u64>> {
    use std::sync::atomic::Ordering;
    let Some(period) = shared
        .segment_ts_period
        .filter(|_| qp != vk::QueryPool::null())
    else {
        shared.untimed_segments.fetch_add(1, Ordering::Relaxed);
        return Ok(None);
    };
    // (value, availability) per stamp.
    let mut ticks = [[0u64; 2]; 2];
    let read = unsafe {
        shared.device.get_query_pool_results(
            qp,
            0,
            &mut ticks,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
        )
    };
    match read {
        Ok(()) | Err(vk::Result::NOT_READY) if ticks[0][1] != 0 && ticks[1][1] != 0 => {
            let ticks =
                crate::work::ticks_between(ticks[0][0], ticks[1][0], shared.segment_ts_bits);
            let ns = (ticks as f64 * period as f64) as u64;
            shared.segment_gpu_ns.fetch_add(ns, Ordering::Relaxed);
            shared.note_segment_ran(recent, ns);
            Ok(Some(ns))
        }
        Ok(()) | Err(vk::Result::NOT_READY) => {
            Err(shared.work_dropped(&format!("a forward segment of {desc}")))
        }
        Err(vk::Result::ERROR_DEVICE_LOST) => Err(shared.device_lost(&format!(
            "reading the closing timestamp of a forward segment of {desc}"
        ))),
        // Any other failure only costs this segment its timing, as before.
        Err(_) => {
            shared.untimed_segments.fetch_add(1, Ordering::Relaxed);
            Ok(None)
        }
    }
}

impl Drop for PendingSegment {
    fn drop(&mut self) {
        let _ = self.drain();
    }
}
