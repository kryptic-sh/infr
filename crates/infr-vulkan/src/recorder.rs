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

mod exl3;
#[cfg(test)]
mod exl3_tests;
mod work_cut;
use work_cut::{account_work, WatchStamps};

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

/// `matmul_mmq_experts`' BM=64 → BM=32 row-tile and BN=64 → BN=128 column-tile selection,
/// governed by `moe_mmq.{bm32_max_avg_rows, wide_bn_max_k, wide_bn_small_tile}` (defaults 24,
/// 1024, true). Returns `(small_tile, wide_bn)`.
fn moe_mmq_tile_choice(
    t: &crate::tuning::Tuning,
    dtype: infr_core::DType,
    rows: usize,
    k: usize,
    n: usize,
    n_expert: usize,
    n_used: usize,
) -> (bool, bool) {
    let avg_rows = rows.saturating_mul(n_used) / n_expert.max(1);
    let small_tile = t.moe_mmq_bm32_max_avg_rows > 0 && avg_rows <= t.moe_mmq_bm32_max_avg_rows;
    let wide_bn_ok = if small_tile {
        t.moe_mmq_wide_bn_small_tile
    } else {
        t.moe_mmq_wide_bn_max_k > 0 && k <= t.moe_mmq_wide_bn_max_k
    };
    let wide_bn = n.is_multiple_of(2 * MOE_EXPERT_BN)
        && wide_bn_ok
        && matches!(dtype, infr_core::DType::Q4K | infr_core::DType::Q6K);
    (small_tile, wide_bn)
}

/// The batched-MoE expert GEMMs' default column tile ([`infr_core::tensor::MOE_EXPERT_GEMM_TILE_N`],
/// `BN` in the `native_gemm_mmq_*` EXPERT_GRID builds; the wide `_xp128`/`_xp32w` builds double
/// it). The kernels cover `n` in whole tiles only and write nothing past the last one, so `n` must
/// be a multiple of the tile a dispatch picks: [`Recorder::matmul_mmq_experts`] and
/// [`Recorder::matmul_mmq_experts_paged`] refuse one that is not, and the adapter's batched
/// `MoeFfn` arms send such a shape to the small-m id-GEMV path instead
/// ([`infr_core::tensor::moe_expert_gemm_widths_ok`]).
pub(crate) const MOE_EXPERT_BN: usize = infr_core::tensor::MOE_EXPERT_GEMM_TILE_N;

/// Whether `matmul_native_off` takes the wide BN=256 warp tile instead of narrow BN=128,
/// governed by `gemm_warp.wide_min_grid` (default 128).
fn gemm_warp_use_wide_off(t: &crate::tuning::Tuning, m: usize, n: usize) -> bool {
    let wide_grid = m.div_ceil(64) * (n / 256).max(1);
    n.is_multiple_of(256) && wide_grid >= t.gemm_warp_wide_min_grid
}

/// Dense warp-GEMM (`matmul_native_f16a` / `matmul_native_f32a`) tile selection, governed by
/// `gemm_warp.{wide_tile, wide_min_grid, bm32_max_m, bm16_max_m}` (a `max_m` of 0 turns its tier
/// off). Returns `(use_wide, small_bm, bm16)`.
fn gemm_warp_tile_choice(t: &crate::tuning::Tuning, m: usize, n: usize) -> (bool, bool, bool) {
    let wide_grid = m.div_ceil(64) * (n / 256).max(1);
    let use_wide =
        n.is_multiple_of(256) && wide_grid >= t.gemm_warp_wide_min_grid && t.gemm_warp_wide_tile;
    let small_bm = !use_wide && t.gemm_warp_bm32_max_m > 0 && m <= t.gemm_warp_bm32_max_m;
    let bm16 = small_bm && t.gemm_warp_bm16_max_m > 0 && m <= t.gemm_warp_bm16_max_m;
    (use_wide, small_bm, bm16)
}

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

/// Rows-per-workgroup for the multi-output-row decode GEMV, or `None` to keep the RM=1 path.
/// The RM variant packs RM output rows into one workgroup (RM× the in-flight weight streams per
/// wave) to feed enough MLP at low `out_f`, where the RM=1 grid (out_f workgroups) is too shallow
/// to hide DRAM latency — the big GEMVs (lm_head/gate+up, out_f ≥ ~16k) already saturate on RM=1
/// so they stay there. Only Q4_K/Q6_K have RM builds ([`crate::gemm::native_rm_streamed_build_spv`]).
/// Tunable for A/B through the `gemv_rm.*` tuning parameters (`gemv_rm.enabled = false` forces
/// the RM=1 path, `gemv_rm.rows` = 2|4 the factor, `gemv_rm.min_out`/`max_out` the out_f gate).
///
/// `t` is the backend's resolved tuning set, borrowed — a field read per GEMV, never a lookup.
fn native_rm_choice(
    dtype: infr_core::DType,
    out_f: usize,
    t: &crate::tuning::Tuning,
) -> Option<u32> {
    use infr_core::DType::*;
    if !matches!(dtype, Q4K | Q6K) || !t.gemv_rm_enabled {
        return None;
    }
    let max_out = t.gemv_rm_max_out;
    // Below ~2k outputs the RM=1 grid is already shallow; halving it starves the machine (k/v,
    // out_f=1024, regressed in the cold A/B), so those stay on RM=1.
    let min_out = t.gemv_rm_min_out;
    if out_f > max_out || out_f < min_out {
        return None;
    }
    let rm = t.gemv_rm_rows;
    (rm == 2 || rm == 4).then_some(rm)
}

/// NUM_ROWS for the reassociation-tolerant subgroup decode GEMV (`native_gemv_sg.comp`), or `None`
/// to keep the bit-identical tree/RM path. The subgroup form (wave32 + subgroupAdd, NR output rows)
/// keeps 32×NR weight-load requests in flight per wave — the extra MLP that the shallow low-out_f
/// projection grid (q/k/v/o/down) needs to saturate DRAM. It REORDERS the accumulation (not
/// bit-identical), so it is gated to the latency-starved projection BAND ONLY: the big lm_head /
/// gate+up GEMVs (out_f ≥ ~16k) already saturate on the tree kernel and subgroupAdd measured a ~20%
/// occupancy regression there. Q6_K ONLY (see below) — no Q4_K SG build exists.
/// Tuning: `gemv_sg.enabled = false` forces the tree/RM path; `gemv_sg.rows`=2|4|8 sets NR;
/// `gemv_sg.min_out`/`max_out` set the band.
fn native_sg_choice(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    t: &crate::tuning::Tuning,
) -> Option<u32> {
    use infr_core::DType::*;
    // Q6_K ONLY: the heavier Q6_K decode (210-byte super-blocks, more unpack ALU) is where wave32 +
    // subgroupAdd's lower register/barrier overhead nets out. SG regressed against the tree/RM
    // kernel on Q4_K; it has not been measured against the `gemv.variant` builds (no Q4_K SG build
    // ships, though the shader takes any `FMT_*`). Q6_K also loses below out_f≈2048 (attn_v,
    // out_f=1024: grid too shallow) and above the band (lm_head, out_f=151936: already peak on the
    // tree kernel + subgroupAdd occupancy regression) — so the band is the out_f≈4096 Q6_K
    // projections (ffn_down / o). Default NR=2 (best at every winning shape).
    if !matches!(dtype, Q6K) || !t.gemv_sg_enabled {
        return None;
    }
    // wave32 lanes stride 32-elem sub-blocks; in_f must be a multiple of 32 (all projections are).
    if !in_f.is_multiple_of(32) {
        return None;
    }
    let min_out = t.gemv_sg_min_out;
    let max_out = t.gemv_sg_max_out;
    if out_f < min_out || out_f > max_out {
        return None;
    }
    let nr = t.gemv_sg_rows;
    matches!(nr, 2 | 4 | 8).then_some(nr)
}

/// NUM_ROWS for the reassociation-tolerant subgroup id-indexed decode GEMV
/// (`native_gemv_id_multi_sg.comp`), or `None` to keep the tree id kernel. Same projection-band
/// discipline as [`native_sg_choice`], but covers BOTH Q6_K (Qwen3-30B expert down, out_f≈2048 —
/// the largest SG win of all decode shapes) AND Q5_K (Qwen3.6-A3B UD-quant stores most expert downs
/// as Q5_K at the same out_f≈2048 shape; A/B-confirmed a win — Q4_K idm already saturates and stays
/// on the tree). Kept independent of `native_sg_choice` so the byte-identical dense SG path is
/// untouched. Tuning: `gemv_id_sg.enabled = false` forces the tree id path (id-only escape);
/// `gemv_sg.enabled = false` disables BOTH the dense and id SG routes; `gemv_id_sg.min_out` /
/// `max_out` / `rows` set this route's own band and NR.
fn native_id_sg_choice(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    t: &crate::tuning::Tuning,
) -> Option<u32> {
    use infr_core::DType::*;
    if !t.gemv_id_sg_enabled || !t.gemv_sg_enabled {
        return None;
    }
    // Heavy K-quant decodes only (Q6_K/Q5_K): the extra unpack ALU is where wave32 + subgroupAdd's
    // lower register/barrier overhead nets out. Q4_K's tree id kernel already saturates (SG regressed).
    //
    // IQ3_S joins on the SAME band and the same NR=2 default: its expert DOWN projection is exactly
    // the out_f≈2048 shape the band was cut for, and the grid codebook makes it the heaviest unpack
    // of the set. NR rows/workgroup also amortizes `grid_init()`'s per-workgroup LDS staging of the
    // codebook, which the one-row-per-workgroup tree kernel pays in full for every output row —
    // measured on Qwen3.6-35B-A3B-UD-IQ3_S tg64: native_idm_iq3s 42.0 → 34.8ms, tg128 135.6 → 137.5.
    //
    // IQ2_S is deliberately NOT here. Its expert gate/up is the mirrored shape (in_f=2048,
    // out_f=512), and out_f=512 both falls under this band AND is where the SG route loses badly:
    // forced on (MINOUT=512), native_idm_iq2s went 49.8 → 117.2ms (NR=2) / 85.8ms (NR=4) / 86.8ms
    // (NR=8), dragging tg128 136 → 121-127. A 32-lane workgroup has to stage the same 8 KB table
    // with half the tree kernel's threads, and 8 KB of LDS on a single-wave workgroup collapses
    // occupancy — the staging amortization NR buys never pays that back. Eliminating the staging
    // (codebook in an L2-resident BUFFER instead of per-workgroup LDS) is the real fix for the
    // gate/up shape and is NOT what this tier does; ablating grid_init() outright measured
    // native_idm_iq2s 49.8 → 23.3ms, i.e. ~50ms of a 505ms decode still on the table.
    if !matches!(dtype, Q6K | Q5K | Iq3S) {
        return None;
    }
    // wave32 lanes stride 32-elem sub-blocks; in_f must be a multiple of 32 (all projections are).
    if !in_f.is_multiple_of(32) {
        return None;
    }
    if out_f < t.gemv_id_sg_min_out || out_f > t.gemv_id_sg_max_out {
        return None;
    }
    let nr = t.gemv_id_sg_rows;
    matches!(nr, 2 | 4 | 8).then_some(nr)
}

/// Converts an element-space per-expert stride to the per-expert BYTE stride the STREAMED
/// (resident-BDA arena) id-indexed/expert-grid kernels apply on the 64-bit pointer (`w_addr +=
/// uint64_t(ex) * uint64_t(pc.m)` / `arena + uint64_t(ids[slot]) * uint64_t(stride)`) — see
/// `native_gemv_id.comp`'s and the `native_gemm_mmq_*.comp` family's `#elif defined(STREAMED)`
/// docs. `stride` is always a whole number of the dtype's GGUF blocks (weight strides never split
/// a block), so `stride_bytes = stride / block_elems * block_bytes` is exact.
fn expert_stride_bytes(dtype: infr_core::DType, stride: usize) -> u32 {
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    debug_assert!(
        stride.is_multiple_of(block_elems),
        "expert stride {stride} is not a whole number of {dtype:?} blocks ({block_elems} elems/block)"
    );
    let bytes = (stride / block_elems) * block_bytes;
    // The kernels index this byte stride as u32 (`arena + uint64_t(ids[slot]) * uint64_t(stride)`
    // promotes to 64-bit, but the stride VALUE itself rides a u32 push-constant). A per-expert
    // slice >= 4 GiB would truncate here into a coherent-but-wrong pointer — the same class of
    // bug as the old u32 element-space multiply. `bda_weight_alloc`'s byte cap already rejects
    // any single arena tensor this large, so this only ever fires on a geometry bug upstream.
    debug_assert!(
        bytes < u32::MAX as usize,
        "per-expert byte stride {bytes} ({dtype:?}) exceeds the u32 addressing unit (4 GiB)"
    );
    bytes as u32
}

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

/// A batched-MoE expert-GEMM kernel variant: `(kernel name, SPIR-V)`.
type MmqKern = (&'static str, &'static [u32]);

/// ONE dtype-keyed source of truth for batched-MoE expert-GEMM kernel selection, driving BOTH the
/// resident (`_xp`) dispatch in [`Recorder::matmul_mmq_experts`] and the paged (`_xpg`) one in
/// [`Recorder::matmul_mmq_experts_paged`]. Each previously carried its own ~180-line dtype→kernel
/// match whose covered set and `unreachable!` arms had to be hand-kept in sync — a dtype added to
/// one but not the other would silently `unreachable!` at runtime. Here the two share this single
/// `match dtype`, so the set can't drift; the callers pick the variant (tile/wide) and apply the
/// paged +1 LUT binding. `resident_nb` is the resident binding count; paged is always
/// `resident_nb + 1`, and the outlier-reading resident builds (`xp_hi`) also `+ 1`, for the
/// remainders. `moe_mmq_table_matches_frozen_names` (in `#[cfg(test)]`) freezes the whole
/// mapping so a refactor can't change any `(name, nb)` the two old tables produced.
struct MoeMmqDesc {
    /// Resident (`_xp`) STORAGE_BUFFER binding count; the paged (`_xpg`) build adds one for the LUT.
    resident_nb: usize,
    /// Resident non-wide: `_xp` (big BM=64 tile) / `_xp32` (small BM=32 tile).
    xp: MmqKern,
    xp32: MmqKern,
    /// Resident wide-BN (`_xp128` big-tile / `_xp32w` small-tile) — Q4_K/Q6_K only, else `None`.
    /// The caller only reads this when `wide_bn`, which it only sets for Q4_K/Q6_K.
    xp_wide: Option<(MmqKern, MmqKern)>,
    /// Paged: `_xpg` (big-tile) / `_xpg32` (small-tile).
    xpg: MmqKern,
    xpg32: MmqKern,
    /// Resident builds reading the outlier quantizer's remainders (`-DACT_HI`, the tuning
    /// parameter `quant_q8.experts_hi`) — Q4_K/Q6_K only, else `None`.
    xp_hi: Option<MoeMmqHi>,
}

/// The `-DACT_HI` twins of a resident row's four tiles ([`MoeMmqDesc::xp_hi`]).
struct MoeMmqHi {
    xp: MmqKern,
    xp32: MmqKern,
    xp128: MmqKern,
    xp32w: MmqKern,
}

/// Whether the batched expert GEMM of `dtype` has a build reading the outlier quantizer's
/// remainders ([`Recorder::matmul_mmq_experts_with`]).
pub(crate) fn moe_mmq_hi_ok(dtype: infr_core::DType) -> bool {
    moe_mmq_desc(dtype).is_some_and(|d| d.xp_hi.is_some())
}

/// The single dtype→kernel table (see [`MoeMmqDesc`]). `None` for any dtype outside the mmq set.
fn moe_mmq_desc(dtype: infr_core::DType) -> Option<MoeMmqDesc> {
    use crate::gemm as g;
    use infr_core::DType as D;
    let d = match dtype {
        D::Q4K => MoeMmqDesc {
            resident_nb: 7,
            xp: ("native_gemm_mmq_q4k_xp", g::native_gemm_mmq_q4k_xp_spv()),
            xp32: (
                "native_gemm_mmq_q4k_xp32",
                g::native_gemm_mmq_q4k_xp32_spv(),
            ),
            xp_wide: Some((
                (
                    "native_gemm_mmq_q4k_xp128",
                    g::native_gemm_mmq_q4k_xp128_spv(),
                ),
                (
                    "native_gemm_mmq_q4k_xp32w",
                    g::native_gemm_mmq_q4k_xp32w_spv(),
                ),
            )),
            xpg: ("native_gemm_mmq_q4k_xpg", g::native_gemm_mmq_q4k_xpg_spv()),
            xpg32: (
                "native_gemm_mmq_q4k_xpg32",
                g::native_gemm_mmq_q4k_xpg32_spv(),
            ),
            xp_hi: Some(MoeMmqHi {
                xp: (
                    "native_gemm_mmq_q4k_xp_hi",
                    g::native_gemm_mmq_q4k_xp_hi_spv(),
                ),
                xp32: (
                    "native_gemm_mmq_q4k_xp32_hi",
                    g::native_gemm_mmq_q4k_xp32_hi_spv(),
                ),
                xp128: (
                    "native_gemm_mmq_q4k_xp128_hi",
                    g::native_gemm_mmq_q4k_xp128_hi_spv(),
                ),
                xp32w: (
                    "native_gemm_mmq_q4k_xp32w_hi",
                    g::native_gemm_mmq_q4k_xp32w_hi_spv(),
                ),
            }),
        },
        D::Q6K => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q6k_xp", g::native_gemm_mmq_q6k_xp_spv()),
            xp32: (
                "native_gemm_mmq_q6k_xp32",
                g::native_gemm_mmq_q6k_xp32_spv(),
            ),
            xp_wide: Some((
                (
                    "native_gemm_mmq_q6k_xp128",
                    g::native_gemm_mmq_q6k_xp128_spv(),
                ),
                (
                    "native_gemm_mmq_q6k_xp32w",
                    g::native_gemm_mmq_q6k_xp32w_spv(),
                ),
            )),
            xpg: ("native_gemm_mmq_q6k_xpg", g::native_gemm_mmq_q6k_xpg_spv()),
            xpg32: (
                "native_gemm_mmq_q6k_xpg32",
                g::native_gemm_mmq_q6k_xpg32_spv(),
            ),
            xp_hi: Some(MoeMmqHi {
                xp: (
                    "native_gemm_mmq_q6k_xp_hi",
                    g::native_gemm_mmq_q6k_xp_hi_spv(),
                ),
                xp32: (
                    "native_gemm_mmq_q6k_xp32_hi",
                    g::native_gemm_mmq_q6k_xp32_hi_spv(),
                ),
                xp128: (
                    "native_gemm_mmq_q6k_xp128_hi",
                    g::native_gemm_mmq_q6k_xp128_hi_spv(),
                ),
                xp32w: (
                    "native_gemm_mmq_q6k_xp32w_hi",
                    g::native_gemm_mmq_q6k_xp32w_hi_spv(),
                ),
            }),
        },
        D::Q8_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q8_0_xp", g::native_gemm_mmq_q8_0_xp_spv()),
            xp32: (
                "native_gemm_mmq_q8_0_xp32",
                g::native_gemm_mmq_q8_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q8_0_xpg",
                g::native_gemm_mmq_q8_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q8_0_xpg32",
                g::native_gemm_mmq_q8_0_xpg32_spv(),
            ),
        },
        D::Q5_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q5_0_xp", g::native_gemm_mmq_q5_0_xp_spv()),
            xp32: (
                "native_gemm_mmq_q5_0_xp32",
                g::native_gemm_mmq_q5_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q5_0_xpg",
                g::native_gemm_mmq_q5_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q5_0_xpg32",
                g::native_gemm_mmq_q5_0_xpg32_spv(),
            ),
        },
        D::Q5K => MoeMmqDesc {
            resident_nb: 7,
            xp: ("native_gemm_mmq_q5k_xp", g::native_gemm_mmq_q5k_xp_spv()),
            xp32: (
                "native_gemm_mmq_q5k_xp32",
                g::native_gemm_mmq_q5k_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: ("native_gemm_mmq_q5k_xpg", g::native_gemm_mmq_q5k_xpg_spv()),
            xpg32: (
                "native_gemm_mmq_q5k_xpg32",
                g::native_gemm_mmq_q5k_xpg32_spv(),
            ),
        },
        D::Q5_1 => MoeMmqDesc {
            resident_nb: 7,
            xp: ("native_gemm_mmq_q5_1_xp", g::native_gemm_mmq_q5_1_xp_spv()),
            xp32: (
                "native_gemm_mmq_q5_1_xp32",
                g::native_gemm_mmq_q5_1_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q5_1_xpg",
                g::native_gemm_mmq_q5_1_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q5_1_xpg32",
                g::native_gemm_mmq_q5_1_xpg32_spv(),
            ),
        },
        D::Q2K => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q2_k_xp", g::native_gemm_mmq_q2_k_xp_spv()),
            xp32: (
                "native_gemm_mmq_q2_k_xp32",
                g::native_gemm_mmq_q2_k_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q2_k_xpg",
                g::native_gemm_mmq_q2_k_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q2_k_xpg32",
                g::native_gemm_mmq_q2_k_xpg32_spv(),
            ),
        },
        D::Q3K => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q3_k_xp", g::native_gemm_mmq_q3_k_xp_spv()),
            xp32: (
                "native_gemm_mmq_q3_k_xp32",
                g::native_gemm_mmq_q3_k_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q3_k_xpg",
                g::native_gemm_mmq_q3_k_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q3_k_xpg32",
                g::native_gemm_mmq_q3_k_xpg32_spv(),
            ),
        },
        D::Q4_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q4_0_xp", g::native_gemm_mmq_q4_0_xp_spv()),
            xp32: (
                "native_gemm_mmq_q4_0_xp32",
                g::native_gemm_mmq_q4_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q4_0_xpg",
                g::native_gemm_mmq_q4_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q4_0_xpg32",
                g::native_gemm_mmq_q4_0_xpg32_spv(),
            ),
        },
        D::Q4_1 => MoeMmqDesc {
            resident_nb: 7,
            xp: ("native_gemm_mmq_q4_1_xp", g::native_gemm_mmq_q4_1_xp_spv()),
            xp32: (
                "native_gemm_mmq_q4_1_xp32",
                g::native_gemm_mmq_q4_1_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q4_1_xpg",
                g::native_gemm_mmq_q4_1_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q4_1_xpg32",
                g::native_gemm_mmq_q4_1_xpg32_spv(),
            ),
        },
        D::Iq4Nl => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_iq4_nl_xp",
                g::native_gemm_mmq_iq4_nl_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_iq4_nl_xp32",
                g::native_gemm_mmq_iq4_nl_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_iq4_nl_xpg",
                g::native_gemm_mmq_iq4_nl_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_iq4_nl_xpg32",
                g::native_gemm_mmq_iq4_nl_xpg32_spv(),
            ),
        },
        D::Iq4Xs => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_iq4_xs_xp",
                g::native_gemm_mmq_iq4_xs_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_iq4_xs_xp32",
                g::native_gemm_mmq_iq4_xs_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_iq4_xs_xpg",
                g::native_gemm_mmq_iq4_xs_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_iq4_xs_xpg32",
                g::native_gemm_mmq_iq4_xs_xpg32_spv(),
            ),
        },
        D::Iq2S => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_iq2_s_xp",
                g::native_gemm_mmq_iq2_s_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_iq2_s_xp32",
                g::native_gemm_mmq_iq2_s_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_iq2_s_xpg",
                g::native_gemm_mmq_iq2_s_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_iq2_s_xpg32",
                g::native_gemm_mmq_iq2_s_xpg32_spv(),
            ),
        },
        D::Iq3S => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_iq3_s_xp",
                g::native_gemm_mmq_iq3_s_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_iq3_s_xp32",
                g::native_gemm_mmq_iq3_s_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_iq3_s_xpg",
                g::native_gemm_mmq_iq3_s_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_iq3_s_xpg32",
                g::native_gemm_mmq_iq3_s_xpg32_spv(),
            ),
        },
        D::Mxfp4 => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_mxfp4_xp",
                g::native_gemm_mmq_mxfp4_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_mxfp4_xp32",
                g::native_gemm_mmq_mxfp4_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_mxfp4_xpg",
                g::native_gemm_mmq_mxfp4_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_mxfp4_xpg32",
                g::native_gemm_mmq_mxfp4_xpg32_spv(),
            ),
        },
        D::Nvfp4 => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_nvfp4_xp",
                g::native_gemm_mmq_nvfp4_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_nvfp4_xp32",
                g::native_gemm_mmq_nvfp4_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_nvfp4_xpg",
                g::native_gemm_mmq_nvfp4_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_nvfp4_xpg32",
                g::native_gemm_mmq_nvfp4_xpg32_spv(),
            ),
        },
        D::Q2_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q2_0_xp", g::native_gemm_mmq_q2_0_xp_spv()),
            xp32: (
                "native_gemm_mmq_q2_0_xp32",
                g::native_gemm_mmq_q2_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q2_0_xpg",
                g::native_gemm_mmq_q2_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q2_0_xpg32",
                g::native_gemm_mmq_q2_0_xpg32_spv(),
            ),
        },
        D::Pq2_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_pq2_0_xp",
                g::native_gemm_mmq_pq2_0_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_pq2_0_xp32",
                g::native_gemm_mmq_pq2_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_pq2_0_xpg",
                g::native_gemm_mmq_pq2_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_pq2_0_xpg32",
                g::native_gemm_mmq_pq2_0_xpg32_spv(),
            ),
        },
        _ => return None,
    };
    Some(d)
}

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

/// Does the int8 dp4a multi-row GEMV take its four-outputs-per-workgroup build (`-DOUTS4`) for
/// activation rows of width `in_f`? A discrete GPU takes it below 2048 wide, where the
/// two-output layout leaves lanes of the workgroup idle; an integrated GPU at every width, where
/// it measured faster at every LFM3-1.7B decode shape on the RDNA2 iGPU (the per-op timings are
/// in the CHANGELOG and backlog B188).
fn mmv_o4(vk: &infr_core::config::VulkanCfg, in_f: usize, o4: MmvO4) -> bool {
    vk.mmv_o4 && (in_f < o4.max_in_f || o4.all_widths)
}

/// When [`mmv_o4`] takes the four-outputs build: the `mmv_mrow.o4_max_in_f` and
/// `mmv_mrow.o4_all_widths` tuning parameters (the latter on by default on an integrated GPU),
/// and whether its Q4_K builds take their packed-metadata twin (`mmv_mrow.q4k_packed_meta`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MmvO4 {
    /// Below this input width.
    pub max_in_f: usize,
    /// At every width.
    pub all_widths: bool,
    /// The Q4_K builds read each super-block header with one 16-byte load.
    pub q4k_packed_meta: bool,
}

impl MmvO4 {
    pub(crate) fn of(t: &crate::tuning::Tuning) -> Self {
        Self {
            max_in_f: t.mmv_o4_max_in_f,
            all_widths: t.mmv_o4_all_widths,
            q4k_packed_meta: t.mmv_q4k_packed_meta,
        }
    }
}

/// The int8 dp4a multi-row GEMV build [`Recorder::linear_mmv_mrow_at`] dispatches for `rows`
/// activation rows of width `in_f` on an `integrated` GPU or not, under `vk`'s layout knobs
/// (`mmv_o4`, `mmv_m4`; see [`mmv_o4`]), with or without the fused residual:
/// `(kernel name, SPIR-V, outputs per workgroup)`. `None` when no
/// such build exists, so a tier gate that asks this before choosing the kernel can never pick a
/// variant the recorder would then fail to find — the variant tables are sparse (the residual
/// builds exist only at `m4`, none at all for some dtypes, and rows past 8 have no residual twin).
pub(crate) fn mmv_mrow_variant(
    vk: &infr_core::config::VulkanCfg,
    dtype: infr_core::DType,
    rows: usize,
    in_f: usize,
    res: bool,
    o4: MmvO4,
) -> Option<(&'static str, &'static [u32], u32)> {
    if rows > 8 {
        if res {
            return None;
        }
        return crate::gemm::native_mmv_mrow_m16_spv(dtype).map(|(n, s)| (n, s, 2));
    }
    let packed_meta = o4.q4k_packed_meta;
    let o4 = mmv_o4(vk, in_f, o4);
    let m4 = rows <= 4 && vk.mmv_m4;
    // Q4_K's OUTS4 builds have a packed-metadata twin: same dots, same lanes, one 16-byte header
    // load instead of the six or eight byte reads of `d`, `dmin` and the sub-block's scale bytes.
    // `mmv_mrow.q4k_packed_meta` A/Bs the pair.
    if o4 && dtype == infr_core::DType::Q4K && packed_meta {
        if let Some((n, s)) = crate::gemm::native_mmv_mrow_q4k_meta_spv(m4, res) {
            return Some((n, s, 4));
        }
    }
    crate::gemm::native_mmv_mrow_variant_spv(dtype, o4, m4, res)
        .map(|(n, s)| (n, s, if o4 { 4 } else { 2 }))
}

/// The FUSE_QUANT (`mmv_mw.fuse_quant`) twin of [`mmv_mrow_variant`] for a single decode row —
/// the build [`Recorder::linear_mmv_mrow_fuseq`] dispatches. Only a few dtypes have one; `None`
/// sends the caller to the separate-`quant_q8` route.
pub(crate) fn mmv_mrow_fuseq_variant(
    vk: &infr_core::config::VulkanCfg,
    dtype: infr_core::DType,
    in_f: usize,
    res: bool,
    o4: MmvO4,
) -> Option<(&'static str, &'static [u32], u32)> {
    let o4 = mmv_o4(vk, in_f, o4);
    crate::gemm::native_mmv_mrow_variant_fuseq_spv(dtype, o4, true, res)
        .map(|(n, s)| (n, s, if o4 { 4 } else { 2 }))
}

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

/// `(elem_cap, byte_cap)` from a backend's Vulkan config. `None` (unset) = the real u32 cap. A set
/// value is used as given: only the environment refuses a value below `MIN_CHUNK_CAP` (at config
/// load). A `0` underflows `elem_cap - 1` in `bda_out_f_chunks` (a debug build panics, a release
/// build drops the element limit), and a cap too small for one `BDA_CHUNK_ROW_ALIGN` group of rows
/// of a weight that reaches it panics in `dispatch_gemv_chunked`, from any source. A weight that
/// reaches a cap is split into output-row chunks in the dense GEMV; the embedding gather folds
/// rows into the 64-bit base instead (`embed_gather_folds`).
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
    // Row bytes are exact only when a row is a whole number of blocks (always true for a real weight
    // row); if it somehow isn't, fall back to the element cap alone rather than mis-estimate bytes.
    let whole_bytes = if in_f.is_multiple_of(block_elems) {
        (out_f as u64) * ((in_f / block_elems) as u64) * (block_bytes as u64)
    } else {
        0
    };
    whole_elems >= caps.0 || whole_bytes >= caps.1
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
    /// Byte offset of row `o0` from the tensor base (`chunk_base = tensor.device_addr() + byte_off`).
    byte_off: u64,
}

/// Split the `out_f` output rows of a `[out_f, in_f]` dense weight into dispatch chunks each
/// strictly under BOTH the element cap (`elem_cap`) and the byte cap (`byte_cap`). Returns a single
/// whole-tensor chunk (`o0=0, n=out_f, byte_off=0`) whenever the tensor already fits — the
/// zero-cost path for every current model. Chunk starts are [`BDA_CHUNK_ROW_ALIGN`]-aligned.
///
/// Errors (never loops forever) when a SINGLE output row already breaches a cap —
/// `in_f >= elem_cap` or one row `>= byte_cap`, or a forced cap so small it can't hold even one
/// aligned group of rows.
/// A nonzero `w_base` (a fused-QKV slice offset) on a breaching tensor is rejected: the chunk base
/// folds into the 64-bit arena address, leaving `w_base` for the shader's per-output index, and
/// mixing a breaching tensor with a nonzero slice offset is not wired. At the default caps only
/// lm_head/embed breach, at `w_base == 0`; a lowered cap can make other weights breach, and a
/// sliced one can carry a nonzero `w_base`.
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
    let row_elems = in_f as u64;
    let row_bytes = ((in_f / block_elems) * block_bytes) as u64;
    let whole_elems = w_base as u64 + (out_f as u64) * row_elems;
    let whole_bytes = (out_f as u64) * row_bytes;
    if whole_elems < elem_cap && whole_bytes < byte_cap {
        return Ok(vec![OutRowChunk {
            o0: 0,
            n: out_f,
            byte_off: 0,
        }]);
    }
    if w_base != 0 {
        return Err(format!(
            "chunk-split: a breaching weight with a nonzero slice offset (w_base={w_base}) is \
             unsupported — the chunk base folds into the 64-bit arena address"
        ));
    }
    // Rows per chunk under each cap (strict `<`), then floored to the row alignment so every chunk
    // start keeps the output/x binding offset device-aligned. A zero row size (impossible for a
    // real weight — guarded only so the division can't trap) imposes no limit.
    let by_elem = (elem_cap - 1).checked_div(row_elems).unwrap_or(u64::MAX);
    let by_byte = (byte_cap - 1).checked_div(row_bytes).unwrap_or(u64::MAX);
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
            byte_off: (o0 as u64) * row_bytes,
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

/// Shared memory a `bm`-row coopmat flash prefill tile needs: the default builds' bound
/// ([`crate::FLASH_SHARED_PER_ROW`] a row), or the `-DSTAGE` builds' 908 a row plus their slab.
pub(crate) fn flash_tile_shared_bytes(bm: u32, staged: bool) -> u32 {
    if staged {
        908 * bm + FLASH_STAGE_SLAB_BYTES
    } else {
        bm * crate::FLASH_SHARED_PER_ROW
    }
}

/// Shared memory a `bm`-row `attn_flash_own` tile needs ([`crate::FLASH_OWN_SHARED_PER_ROW`] a
/// row): the loop-carried O accumulators hold no `Os` slab.
pub(crate) fn flash_own_tile_shared_bytes(bm: u32) -> u32 {
    bm * crate::FLASH_OWN_SHARED_PER_ROW
}

/// Shared memory a `br`-row register-O flash tile (`attn_flash_reg`) needs.
pub(crate) fn flash_reg_tile_shared_bytes(br: u32) -> u32 {
    br * crate::FLASH_REG_SHARED_PER_ROW
}

/// The query-row tile `attention_prefill_flash` takes for `n` rows on a device with `shared`
/// bytes of shared memory: 16 for small `attn_flash_own` (`row_own`) prefills (`n <= 16`), 64
/// where the 64-row tile fits, the rows fill it and `attn_flash.force_bm32` is off, else 32 (with
/// no check that 32 fits: docs/backlog.md B-FLASH-STAGE-32K). `row_own` is the `attn_flash_own`
/// build's smaller tile (no `Os` slab, and the only unfolded family with a 16-row build).
pub(crate) fn flash_bm(shared: u32, n: usize, force_bm32: bool, row_own: bool) -> u32 {
    if row_own && n <= 16 {
        return 16;
    }
    let need = if row_own {
        flash_own_tile_shared_bytes(64)
    } else {
        flash_tile_shared_bytes(64, false)
    };
    if !force_bm32 && shared >= need && n >= 64 {
        64
    } else {
        32
    }
}

/// Shared memory a `bm`-row GQA-folded `attn_flash_own` tile needs
/// ([`crate::FLASH_OWN_FOLD_SHARED_PER_ROW`] a row): identical to the unfolded accumulator-O
/// build because Q is staged through `Ps` in `BN`-column passes before the KV loop.
pub(crate) fn flash_fold_tile_shared_bytes(bm: u32) -> u32 {
    bm * crate::FLASH_OWN_FOLD_SHARED_PER_ROW
}

/// The GQA-folded flash prefill's tile and split count for a prefill of `rows` query rows over
/// `nh`/`nkv` heads at `kv_len` keys, on a device with `shared` bytes of shared memory and
/// `compute_units` compute units (0 = unknown), or `None` where the fold does not apply: the
/// switch off, 64+ rows (a full unfolded tile already), a span under the flash floor, a head
/// group the tile cannot hold, insufficient shared memory, or a grid too small to cover the device
/// even at the fold's split ceiling.
///
/// The tile is the build the folded rows fill: `rows * g` (with `g = nh/nkv`) reaching 64 takes
/// the 64-row build unless `attn_flash.force_bm32` or the shared-memory limit holds it to 32;
/// 32 and 8+ folded rows take the 32- and 16-row builds when they fit shared memory. The split
/// count comes from [`crate::tuning::AttnSplit::fold_count`], because the fold shrinks the plain
/// grid to one workgroup a (query tile, KV head).
pub(crate) fn flash_fold_plan(
    tuning: &crate::tuning::Tuning,
    shared: u32,
    compute_units: u32,
    rows: usize,
    nh: usize,
    nkv: usize,
    kv_len: usize,
) -> Option<(u32, u32)> {
    if !tuning.flash_gqa_fold
        || !(2..64).contains(&rows)
        || kv_len < tuning.flash_min_kv_deep
        || nkv == 0
    {
        return None;
    }
    let g = nh.checked_div(nkv)?;
    // A tile row alternates heads of one token only when the group divides the tile; and a
    // single-head group has nothing to fold.
    if g < 2 || !nh.is_multiple_of(nkv) {
        return None;
    }
    let folded = rows.checked_mul(g)?;
    let bm =
        if folded >= 64 && !tuning.flash_force_bm32 && shared >= flash_fold_tile_shared_bytes(64) {
            64
        } else if folded >= 32 && shared >= flash_fold_tile_shared_bytes(32) {
            32
        } else if folded >= 8 && shared >= flash_fold_tile_shared_bytes(16) {
            16
        } else {
            return None;
        };
    if g > bm as usize || !(bm as usize).is_multiple_of(g) {
        return None;
    }
    let tpt = bm / g as u32;
    let base_wg = (rows as u32).div_ceil(tpt) * nkv as u32;
    let n_splits = tuning.flash.fold_count(
        base_wg,
        kv_len as u32,
        compute_units,
        tuning.flash_fold_max_splits,
        tuning.flash_fold_kv_per_split,
    );
    if compute_units > 0 && base_wg * n_splits < compute_units {
        return None;
    }
    Some((bm, n_splits))
}

/// Whether the f16 projection GEMM (`matmul_proj_at`) takes the 8-warp BN=256 `gemm_proj_warp`
/// over the 64x64 `gemm_proj`: an output width of whole 256-column tiles and at least
/// `gemm_proj.warp_min_m` rows.
fn gemm_proj_warp(t: &crate::tuning::Tuning, m: usize, n: usize) -> bool {
    m >= t.gemm_proj_warp_min_m && n.is_multiple_of(256)
}

/// The f16 projection GEMM kernel `matmul_proj_at` dispatches for `m` rows over `n` columns: the
/// tile [`gemm_proj_warp`] picks, in its `gemm.coopmat_fresh_acc` twin where that switch is on.
fn gemm_proj_kernel(t: &crate::tuning::Tuning, m: usize, n: usize) -> &'static str {
    match (gemm_proj_warp(t, m, n), t.gemm_coopmat_fresh_acc) {
        (true, false) => "gemm_proj_warp",
        (true, true) => "gemm_proj_warp_fa",
        (false, false) => "gemm_proj",
        (false, true) => "gemm_proj_fa",
    }
}

/// The flash prefill partial `attention_prefill_flash` dispatches for the plain build `plain`: its
/// `attn_flash.fresh_acc` twin where that switch is on and the build has one, else `plain`.
fn flash_kernel(
    t: &crate::tuning::Tuning,
    plain: (&'static str, &'static [u32]),
) -> (&'static str, &'static [u32]) {
    if t.flash_fresh_acc {
        crate::gemm::attn_flash_fresh_acc_spv(plain.0).unwrap_or(plain)
    } else {
        plain
    }
}

/// The name [`flash_kernel`] gives the plain build `plain`.
#[cfg(test)]
pub(crate) fn flash_kernel_name(t: &crate::tuning::Tuning, plain: &'static str) -> &'static str {
    flash_kernel(t, (plain, &[])).0
}

/// Rows per workgroup of the fp32 K-quant decode GEMV (`native_gemv_kq_fma`) on a device with `cu`
/// compute units: `gemv_kq_fma.rows` when it names 4 or 8, else the heuristic. A workgroup runs
/// `nr/4 * in_f/256` items over 8 slots; 8 rows only when that fills the last pass clearly better
/// than 4 and still leaves `gemv_kq_fma.min_wg_per_cu` workgroups per compute unit.
pub(crate) fn kq_fma_gemv_rows(
    t: &crate::tuning::Tuning,
    cu: usize,
    in_f: usize,
    out_f: usize,
) -> usize {
    if matches!(t.gemv_kq_fma_rows, 4 | 8) {
        return t.gemv_kq_fma_rows;
    }
    let cu = cu.max(1);
    let fill = |nr: usize| {
        let items = nr / 4 * (in_f / 256).max(1);
        items as f64 / (items.div_ceil(8) * 8) as f64
    };
    let wgs8 = out_f.div_ceil(8);
    if fill(8) >= fill(4) * 1.1 && wgs8 >= t.gemv_kq_fma_min_wg_per_cu * cu {
        8
    } else {
        4
    }
}

/// log2 of the threads per output of the one-row `linear_f32_mo` GEMV: `gemv_f32.mo_tpo_log2`
/// when set, else 64 threads, or 32 when a row is too short to give each thread two vec4s.
fn f32_mo_tpo_log2(t: &crate::tuning::Tuning, in_f: usize) -> u32 {
    t.gemv_f32_mo_tpo_log2
        .unwrap_or(if in_f / 4 >= 128 { 6 } else { 5 })
}

/// Whether the hd=128 coopmat flash prefill may take the register-tiled warp builds: the tuning
/// parameter `attn_flash.warp`. The adapter's fold plan (which sizes the partials scratch) and the
/// recorder's build pick both read it, so the two cannot disagree.
pub(crate) fn flash_warp_on(t: &crate::tuning::Tuning) -> bool {
    t.flash_warp
}

/// The non-flash coopmat attention prefill's Q·Kᵀ build: the 8-warp BN=256 `attn_qk_warp` under
/// `attn_nonfa.qk_warp`, else the 4-warp `attn_qk`.
fn nonfa_qk_warp(t: &crate::tuning::Tuning) -> bool {
    t.nonfa_qk_warp
}

/// The non-flash coopmat attention prefill's P·V build: the 8-warp BN=128 `attn_pv_warp` at a
/// head dim that is a multiple of 128 under `attn_nonfa.pv_warp`, else the 4-warp `attn_pv`,
/// which also takes every other head dim.
fn nonfa_pv_warp(t: &crate::tuning::Tuning, hd: u32) -> bool {
    hd.is_multiple_of(128) && t.nonfa_pv_warp
}

/// The query-row tile `attention_prefill_flash_reg` takes on a device with `shared` bytes of
/// shared memory: 128 where it fits, else 64 (with no check that 64 fits).
pub(crate) fn flash_reg_br(shared: u32) -> u32 {
    if shared >= flash_reg_tile_shared_bytes(128) {
        128
    } else {
        64
    }
}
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
    /// input row. `push` carries `in_f` (`[4..8]`) and `w_base` (`[12..16]`) unchanged; this
    /// overwrites `rows` (`[0..4]` → 1), `out_f` (`[8..12]`) and the arena base (`[16..24]`).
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

    /// `y[rows,out] = x[rows,in] · Wᵀ` (W stored `[out,in]`). Resident-BDA route: `w.device_addr()`
    /// `Some` means `w` is a sub-tensor of a `bufferDeviceAddress` arena block (see
    /// `Buffer::device_addr`'s doc) — always fork to the `-DSTREAMED` twin here rather than binding
    /// it, addressing the weight by its 64-bit pointer instead. This big-matmul weight family is
    /// exactly the case a bind can't cover unconditionally (a fused/wide weight's range can exceed
    /// `maxStorageBufferRange`/4 GiB), so streamed stays the required/preferred path regardless of
    /// `Self::vkb`'s sub-range bind support for the small unforked weight consumers elsewhere.
    pub fn linear(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear requires a u64 BDA device address");
        self.linear_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// `y[rows,out] = x[rows,in] · Wᵀ` (W stored `[out,in]` f16) — the `!caps.f16` tier: same shape
    /// as [`Self::linear`] but the weight buffer is read as packed u32 + `unpackHalf2x16` instead
    /// of a `float16_t` SSBO element, so it needs no shaderFloat16/Float16 SPIR-V capability. See
    /// `linear_f16_noext.comp`. Correctness-first — not row-tiled like the f32 mrow variants.
    pub fn linear_f16_noext(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_f16_noext requires a u64 BDA device address");
        self.linear_f16_noext_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// f32-weight GEMV `y = x·Wᵀ` — full-precision projection weights (gemma4 E2B's per-layer
    /// inp_gate/proj and qwen3moe's router ship as F32; reading them through the f16 kernel
    /// produced garbage). Dispatches the `linear_f32r` family (see
    /// [`Self::linear_f32_at`]'s mrow/vec4 tile pick) — these weights are small, so the
    /// simple kernels are fine. (The old eager thread-per-output `linear_f32.comp` is deleted;
    /// see build.rs's note where its entry used to live.)
    pub fn linear_f32(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_f32 requires a u64 BDA device address");
        self.linear_f32_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// Arena-addressed body of [`Self::linear`] (f16 weight via a typed 64-bit buffer_reference).
    /// Binding 0 takes a FILLER (`x`). Production routes here through [`Self::linear`] (the
    /// weight's own BDA address); parity tests call it directly with an explicit arena address.
    pub fn linear_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        if crate::gemm::f16_coopvec_gemv_ok(
            self.be.caps(),
            self.tuning(),
            rows,
            in_f,
            out_f,
            arena_addr,
        ) {
            let (name, spv) = crate::gemm::native_f16_coopvec_spv(false);
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 3, 20);
            let mut push = [0u8; 20];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
            push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
            push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
            self.math(om::f16_operand(infr_core::DType::F16));
            self.dispatch_wide(
                k,
                &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
                1,
                &push,
                (out_f / 16).div_ceil(64) as u32,
            );
            return;
        }
        self.label_gemv("lin_f16", rows, in_f, out_f);
        let k = self
            .be
            .kernel("linear_f16", crate::gemm::linear_f16_spv(), 3, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_f16_noext`] (slice A4). Parity-test entry.
    pub fn linear_f16_noext_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        self.label_gemv("lin_f16_noext_streamed", rows, in_f, out_f);
        let k = self.be.kernel(
            "linear_f16_noext",
            crate::gemm::linear_f16_noext_spv(),
            3,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// bf16-weight GEMV `y = x·Wᵀ` (`linear_bf16.comp`) — recorder-level twin of the eager
    /// `ops::linear_bf16` (which owns its host round-trip); exists so the streamed parity test can
    /// drive the resident kernel in a recorded submit. One workgroup per `(row, output)`, split
    /// into a 2-D grid past the guaranteed grid width.
    pub fn linear_bf16(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_bf16 requires a u64 BDA device address");
        self.linear_bf16_at(arena_addr, x, y, rows, in_f, out_f);
    }

    /// `-DSTREAMED` twin of the bf16 GEMV (`linear_bf16.comp`; slice A4). Parity-test entry.
    pub fn linear_bf16_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        self.label_gemv("lin_bf16", rows, in_f, out_f);
        let k = self
            .be
            .kernel("linear_bf16", crate::gemm::linear_bf16_spv(), 3, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// Which f32 GEMV build [`Self::linear_f32_at`] dispatches for `rows` × `in_f` when the
    /// weight's address is 16-byte aligned — public so the parity test can assert the shape it
    /// meant to cover actually reached that kernel. (`linear_f32_mo` reads the weight as aligned
    /// vec4s; at an unaligned address [`Self::linear_f32_at`] takes the `linear_f32r` build this
    /// would name with `gemv.kq_fma` off.)
    ///
    /// One row with a vec4-wide `in_f` takes `linear_f32_mo` where the tuning parameter
    /// `gemv.kq_fma` is on (devices without an accelerated int8 dot), else `linear_f32r_v4`.
    /// The two escapes govern different things: `INFR_NO_F32_MROW` (`f32_mrow`) turns off the
    /// ROW-TILED builds (several rows per workgroup, `rows > 1`), `INFR_NO_F32_V4` (`f32_v4`) the
    /// vec4 K stream. The one-row vec4 build has no row tiling, so only the vec4 escape reaches it.
    /// It exists because the MoE router GEMV sits on decode's critical path once per layer and
    /// launches only out_f workgroups (64 on ERNIE-4.5-21B-A3B), so it is latency-bound like the
    /// small-m prefill shapes the vec4 tiles were made for: measured 12.0 → 4.5 us per call on the
    /// RX 7900 XTX with `INFR_PROF_OPS`.
    pub fn linear_f32_kernel(&self, rows: usize, in_f: usize) -> &'static str {
        let v4 = in_f.is_multiple_of(4) && self.vk().f32_v4;
        let mrow = rows > 1 && self.vk().f32_mrow;
        if rows == 1 && v4 && self.tuning().gemv_kq_fma {
            "linear_f32_mo"
        } else if rows == 1 && v4 {
            "linear_f32r_v4"
        } else if mrow && v4 && rows <= 4 {
            "linear_f32r_mrow4_v4"
        } else if mrow && v4 {
            "linear_f32r_mrow8_v4"
        } else if mrow {
            "linear_f32r_mrow8"
        } else {
            "linear_f32r"
        }
    }

    /// Decode (m=1) f32 GEMV over `linear_f32_mo.comp` with `2^tpo_log2` threads per output
    /// (`tpo_log2` at most 8). Requires `in_f % 4 == 0` and a 16-byte-aligned `arena_addr`. The
    /// grid is one workgroup per `256 >> tpo_log2` outputs, split into two dimensions past the
    /// guaranteed grid width, which a vocabulary-sized `out_f` reaches.
    pub fn linear_f32_mo_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        tpo_log2: u32,
    ) {
        debug_assert!(in_f.is_multiple_of(4) && arena_addr.is_multiple_of(16) && tpo_log2 <= 8);
        self.label_gemv("lin_f32_mo", 1, in_f, out_f);
        let k = self
            .be
            .kernel("linear_f32_mo", crate::gemm::linear_f32_mo_spv(), 3, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&tpo_log2.to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let per_wg = 256usize >> tpo_log2;
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            out_f.div_ceil(per_wg) as u32,
        );
    }

    /// Arena-addressed body of [`Self::linear_f32`] — mirrors the eager dispatcher's mrow/vec4
    /// variant routing (same env escapes) so parity comparisons land on the same kernel.
    /// Production routes here through [`Self::linear_f32`] (the weight's own BDA address); parity
    /// tests call it directly with an explicit arena address.
    pub fn linear_f32_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let mut name = self.linear_f32_kernel(rows, in_f);
        if name == "linear_f32_mo" {
            if arena_addr.is_multiple_of(16) {
                let tpo_log2 = f32_mo_tpo_log2(self.tuning(), in_f);
                self.linear_f32_mo_at(arena_addr, x, y, in_f, out_f, tpo_log2);
                return;
            }
            name = "linear_f32r_v4";
        }
        self.label_gemv("lin_f32_streamed", rows, in_f, out_f);
        let (spv, groups) = match name {
            "linear_f32r_v4" => (crate::gemm::linear_f32r_v4_spv(), out_f as u32),
            "linear_f32r_mrow4_v4" => (
                crate::gemm::linear_f32r_mrow4_v4_spv(),
                (out_f * rows.div_ceil(4)) as u32,
            ),
            "linear_f32r_mrow8_v4" => (
                crate::gemm::linear_f32r_mrow8_v4_spv(),
                (out_f * rows.div_ceil(8)) as u32,
            ),
            "linear_f32r_mrow8" => (
                crate::gemm::linear_f32r_mrow8_spv(),
                (out_f * rows.div_ceil(8)) as u32,
            ),
            _ => (crate::gemm::linear_f32r_spv(), (rows * out_f) as u32),
        };
        let k = self.be.kernel(name, spv, 3, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_WEIGHT_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            groups,
        );
    }

    /// Arena-addressed body of [`Self::linear_add`] (fused-residual f16 GEMV, `linear_res.comp`).
    /// Production routes here through [`Self::linear_add`] (the weight's own BDA address); parity
    /// tests call it directly with an explicit arena address.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_at(
        &self,
        arena_addr: u64,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        if crate::gemm::f16_coopvec_gemv_ok(
            self.be.caps(),
            self.tuning(),
            rows,
            in_f,
            out_f,
            arena_addr,
        ) {
            let (name, spv) = crate::gemm::native_f16_coopvec_spv(true);
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 4, 20);
            let mut push = [0u8; 20];
            push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
            push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
            push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
            push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
            push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
            self.math(om::f16_operand(infr_core::DType::F16));
            self.dispatch_wide(
                k,
                &[
                    Self::vkb(x),
                    Self::vkb(x),
                    Self::vkb(residual),
                    Self::vkb(y),
                ],
                1,
                &push,
                (out_f / 16).div_ceil(64) as u32,
            );
            return;
        }
        let k = self
            .be
            .kernel("linear_res", crate::gemm::linear_res_spv(), 4, 20);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(x),
                Self::vkb(x),
                Self::vkb(residual),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * out_f) as u32,
        );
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

    /// Prefill projection GEMM: `c[m,n] = a[m,k] · Wᵀ` on the matrix cores (coopmat). `a` is f32;
    /// `wq` is the f16 weight, packed 2/u32. `c` MUST be allocated `ceil(m/64)*64` rows (the kernel
    /// writes padded rows as 0). `n%64==0`, `k%32==0`.
    pub fn matmul_proj(
        &self,
        a: &dyn Buffer,
        wq: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = wq
            .device_addr()
            .expect("resident-BDA weight: matmul_proj requires a u64 BDA device address");
        self.matmul_proj_at(a, arena_addr, c, m, k, n);
    }

    /// `-DSTREAMED` twin of [`Self::matmul_proj`] (the coopmat f16 projection GEMM: see
    /// `gemm_proj.comp`'s STREAMED doc). Same arena-by-address convention as
    /// [`Self::matmul_mmq_at`] — the resident build's weight-SSBO slot (binding 1) takes a
    /// harmless FILLER (`a`) since the arena is never bound as a descriptor. The adapter's
    /// `float_linear` dispatches it for resident and streamed f16 weights alike.
    pub fn matmul_proj_at(
        &self,
        a: &dyn Buffer,
        arena_addr: u64,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let name = gemm_proj_kernel(self.tuning(), m, n);
        let (spv, tiles_n) = match name {
            "gemm_proj_warp" => (crate::gemm::gemm_proj_warp_spv(), n / 256),
            "gemm_proj_warp_fa" => (crate::gemm::gemm_proj_warp_fa_spv(), n / 256),
            "gemm_proj" => (crate::gemm::gemm_proj_spv(), n / 64),
            "gemm_proj_fa" => (crate::gemm::gemm_proj_fa_spv(), n / 64),
            other => unreachable!("gemm_proj_kernel named `{other}`"),
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 3, 20, 32);
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(64) * tiles_n) as u32; // both kernels use BM=64
        self.math(om::f16_operand(infr_core::DType::F16));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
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

    /// Native-block projection GEMM `c = a · Wᵀ` for prefill: raw GGUF blocks dequantized in-shader
    /// during coopmat tiled staging (decode-once per weight element, reused across the 64-row tile).
    /// `c` is allocated `ceil(m/64)*64` rows. Requires `n%64==0`, `k%32==0`.
    pub fn matmul_native(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let w_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_native requires a u64 BDA device address");
        self.matmul_native_off(dtype, a, w_addr, 0, c, m, k, n);
    }

    /// Native-block tiled coopmat GEMM reading the weight from element offset `w_base` — lets one
    /// stacked MoE expert tensor serve all experts (`w_base = expert_id * out_f * in_f`), so each
    /// expert weight is decoded ONCE and reused across the 64-row tile (vs the per-row GEMV re-read).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_native_off(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        // The weight's 64-bit base address: a resident weight's own BDA address
        // (`w.device_addr()`), or a dense-pager streamed block's slot base in the pager arena (see
        // adapter.rs `quant_linear`). The picked tile reads the weight by this address
        // (native_weight_addr.glsl); it is never bound as a descriptor.
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        // Large-warptile variant (8-warp BM=64×BN=256): 4× the math per staged A-row / decoded
        // W-column vs the 64×64 tile, and the extra warps hide the dequant latency. Needs k%32;
        // only the hot formats are compiled — everything else stays on the 64×64 kernel.
        // Tile pick: the wide BN=256 tile when its grid fills the device, else the NARROW BN=128
        // tile (same per-thread math, 2× the workgroups) — n=1024/2048 GEMMs underfilled a 96-wg
        // part at 5-9 TFLOPS with the wide tile. INFR_NO_GEMM_WARP forces the 64×64 tile (A/B).
        // Empirically the wide tile only wins once its own grid saturates (~2× device capacity).
        let use_wide = gemm_warp_use_wide_off(self.tuning(), m, n);
        // `Some(bn)` selects a warptile (BN=256 wide or BN=128 narrow) for `dtype`; `None` falls
        // back to the 64×64 kernel. The getters report tile availability only — weights are read by
        // 64-bit address via the `_streamed` twin below, so no resident SPV is loaded here.
        let warp = if k.is_multiple_of(32) && self.vk().gemm_warp {
            if use_wide {
                crate::gemm::native_gemm_warp_kernel_name(dtype).map(|_| 256usize)
            } else if n.is_multiple_of(128) && k.is_multiple_of(64) {
                // The narrow tile's k-stage is 64 wide with no tail guard.
                crate::gemm::native_gemm_warp_n128_kernel_name(dtype).map(|_| 128usize)
            } else {
                None
            }
        } else {
            None
        };
        // Resident tile NAME the arena-addressed `_streamed` twin keys off (`native_gemm_spv`
        // below) — the pick stays 1:1 with the resident tables, but nothing binds a resident SSBO.
        let name = match (warp, dtype) {
            (Some(256), infr_core::DType::Bf16) => "native_gemm_warp_bf16",
            (Some(256), infr_core::DType::Q3K) => "native_gemm_warp_q3k",
            (Some(256), infr_core::DType::Q5_0) => "native_gemm_warp_q5_0",
            (Some(256), infr_core::DType::Q5_1) => "native_gemm_warp_q5_1",
            (Some(256), infr_core::DType::Iq4Nl) => "native_gemm_warp_iq4nl",
            (Some(256), infr_core::DType::Iq4Xs) => "native_gemm_warp_iq4xs",
            (Some(256), infr_core::DType::Q2K) => "native_gemm_warp_q2k",
            (Some(256), infr_core::DType::Q4_0) => "native_gemm_warp_q4_0",
            (Some(256), infr_core::DType::Q4K) => "native_gemm_warp_q4k",
            (Some(256), infr_core::DType::Q5K) => "native_gemm_warp_q5k",
            (Some(256), infr_core::DType::Q6K) => "native_gemm_warp_q6k",
            (Some(256), infr_core::DType::Q8_0) => "native_gemm_warp_q8_0",
            (Some(_), infr_core::DType::Bf16) => "native_gemm_warp_bf16_n128",
            (Some(_), infr_core::DType::Q3K) => "native_gemm_warp_q3k_n128",
            (Some(_), infr_core::DType::Q5_0) => "native_gemm_warp_q5_0_n128",
            (Some(_), infr_core::DType::Q5_1) => "native_gemm_warp_q5_1_n128",
            (Some(_), infr_core::DType::Iq4Nl) => "native_gemm_warp_iq4nl_n128",
            (Some(_), infr_core::DType::Iq4Xs) => "native_gemm_warp_iq4xs_n128",
            (Some(_), infr_core::DType::Q2K) => "native_gemm_warp_q2k_n128",
            (Some(_), infr_core::DType::Q4_0) => "native_gemm_warp_q4_0_n128",
            (Some(_), infr_core::DType::Q4K) => "native_gemm_warp_q4k_n128",
            (Some(_), infr_core::DType::Q5K) => "native_gemm_warp_q5k_n128",
            (Some(_), infr_core::DType::Q6K) => "native_gemm_warp_q6k_n128",
            (Some(_), infr_core::DType::Q8_0) => "native_gemm_warp_q8_0_n128",
            _ => crate::linear::native_gemm_kernel_name(dtype),
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        // The weight is read by its 64-bit address (`w_addr`): the SAME tile the name pick chose,
        // arena base appended to the push, `a` bound as the binding-1 filler (the kernel reads the
        // weight by address, never an SSBO — the arena is NEVER bound as a descriptor).
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 24;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
        let groups_n = match warp {
            Some(bn) => n / bn,
            None => n / 64,
        };
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(64) * groups_n) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push[..push_size as usize],
            groups,
        );
    }

    /// 8x8x16-fragment coopmat warptile GEMM (`_cm8` builds — Intel Arc/ANV XMX). One fixed tile:
    /// NARROW_N+BM32 (BM=32, BN=128, BK=64) with CM_M=CM_N=8 fragments, 128 threads pinned at
    /// subgroup size 16 (XMX/DPAS is SIMD16-native; 8 subgroups keep the kernel's 8-warp index
    /// math). Caller (the adapter's `cm8_ok` gate) guarantees: the device's selected f16 coopmat
    /// shape is 8x8x16 (`caps.f16_coopmat_8x8()` — never true on RADV), n%128==0, k%64==0, and
    /// the `_cm8` SPIR-V exists for `dtype`. No wide/split-K/A_GLOBAL variants yet — this is the
    /// minimal plumbing-proof tier; widen after the first A770/B580 A/B reports.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_native_cm8(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = crate::gemm::native_gemm_warp_cm8_build_spv(dtype).expect("cm8 GEMM spv");
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 3, 16, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=32 row tiles × BN=128 column tiles (the kernel zero-pads A rows past `m`; C pad rows
        // land in the adapter's ceil(m/64)*64-row padded dst, same convention as the 16x16x16
        // warptiles).
        let groups = (m.div_ceil(32) * (n / 128)) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// [`matmul_native_off`](Self::matmul_native_off) with A already converted to f16 (padded to
    /// ceil(m/64)·64 rows) — the A_GLOBAL warptiles coopMatLoad A straight from global, dropping
    /// the As stage/LDS (occupancy 2→3 wgs/WGP: ~1.5x on the 8B shapes). Same tile pick as the
    /// f32 path; caller guarantees k%64==0 for the narrow tile (k%32==0 for the wide one),
    /// n%128==0 and that the _ag SPIR-V exists for `dtype`
    /// (`native_gemm_warp_ag_kernel_name(dtype).is_some()`). Numerics are bit-identical to the f32
    /// path: the staging loop rounded A to f16 anyway, and the MMA order is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_native_f16a(
        &self,
        dtype: infr_core::DType,
        a16: &dyn Buffer,
        // The weight's 64-bit base address — see `matmul_native_off`'s `w_addr` doc.
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        // The BN=128 (n128) ag tile beats the BN=256 (wide) ag tile on EVERY shape this decision
        // can reach, measured on RDNA3 (7900 XTX): the wide tile's WN=64 → 2×4 = 8 accumulator
        // coopmat frags per warp cost enough VGPRs to drop occupancy, and the wide-square n=4096
        // shapes (o-proj, down) land at exactly ceil(m/64)·(n/256) = 128 workgroups — one
        // under-filled wave on the 48-WGP part. Halving the N tile doubles the workgroups AND
        // halves the accumulator footprint.
        //
        // The old gate `use_wide = wide_grid >= 128` had the crossover BACKWARDS: the
        // `wide_n128_crossover_sweep` bench shows n128 wins across the whole wide_grid >= 128
        // regime (the ONLY regime the old gate picked wide) — 8B o 40→70 TF, gate+up 53→77 TF,
        // down 42→73 TF, and the shallow-k small-model shapes too (1152×13824 43→68 TF,
        // 1024×6144 53→69 TF). The wide tile only edges n128 on wide_grid < 128 (small-N) shapes,
        // which the old code ALREADY routed to n128 and which production sends to split-K anyway —
        // so no shape reachable here prefers wide. In-model pp512: 8B +27%, qwen35-4B +10%,
        // gemma-4-E2B +10%; gemma-3-1b/qwen3-0.6b flat (their hot GEMMs are Q5_0 off this path /
        // split-K). Bit-identical to the wide tile (both BK=64, same k-accumulation order).
        // `gemm_warp.wide_tile` restores the old BN=256 tile for A/B.
        let (use_wide, small_bm, bm16) = gemm_warp_tile_choice(self.tuning(), m, n);
        let bm16 = bm16
            .then(|| crate::gemm::native_gemm_warp_n128_ag_bm16_kernel_name(dtype))
            .flatten();
        let bm32 = small_bm
            .then(|| crate::gemm::native_gemm_warp_n128_ag_bm32_kernel_name(dtype))
            .flatten();
        // Resident A_GLOBAL tile NAME the `_streamed` twin keys off — the weight is read by 64-bit
        // address, so nothing binds a resident SSBO; the getters report the tile name/availability.
        assert!(
            use_wide || k.is_multiple_of(64),
            "matmul_native_f16a: the narrow tile stages k 64 at a time (got k={k})"
        );
        let (name, bn, bm): (&str, usize, usize) = if use_wide {
            (
                crate::gemm::native_gemm_warp_ag_kernel_name(dtype).expect("ag name"),
                256,
                64,
            )
        } else if let Some(name) = bm16 {
            (name, 128, 16)
        } else if let Some(name) = bm32 {
            (name, 128, 32)
        } else {
            (
                crate::gemm::native_gemm_warp_n128_ag_kernel_name(dtype).expect("ag n128 name"),
                128,
                64,
            )
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        // Weight read by its 64-bit address (`w_addr`): the picked A_GLOBAL tile, arena base
        // appended to the push, `a16` doubles as the binding-1 filler.
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 24;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(bm) * (n / bn)) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            &[Self::vkb(a16), Self::vkb(a16), Self::vkb(c)],
            1,
            &push[..push_size as usize],
            groups,
        );
    }

    /// [`matmul_native_f16a`](Self::matmul_native_f16a) with f32 activations read directly — no
    /// separate `store_f16` pass. The `_direct` kernel variants stage f32→f16 to As shared memory
    /// and coopMatLoad from there. Same tile shapes as the n128_ag family (BM=64/32/16, BN=128,
    /// BK=64). Requires `n%128==0`, `k%64==0`, and that the `_direct` SPIR-V exists for `dtype`
    /// (`native_gemm_warp_n128_direct_kernel_name(dtype).is_some()`). Numerics: the f32→f16 cast
    /// is the same rounding the old `store_f16` pass did, so the GEMM is bit-identical to the
    /// store_f16 + n128_ag path.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_native_f32a(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer, // [M, K] f32 activations (NOT pre-converted)
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        // Same tile-selection as the A_GLOBAL path: n128 always (wide_grid gate irrelevant here —
        // the _direct variants are only n128, and wide_grid≥128 never fires at the m these hit).
        let (_use_wide, small_bm, bm16) = gemm_warp_tile_choice(self.tuning(), m, n);
        let bm16 = bm16
            .then(|| crate::gemm::native_gemm_warp_n128_direct_bm16_kernel_name(dtype))
            .flatten();
        let bm32 = small_bm
            .then(|| crate::gemm::native_gemm_warp_n128_direct_bm32_kernel_name(dtype))
            .flatten();
        assert!(
            k.is_multiple_of(64),
            "matmul_native_f32a: the narrow tile stages k 64 at a time (got k={k})"
        );
        let (name, bm): (&str, usize) = if let Some(name) = bm16 {
            (name, 16)
        } else if let Some(name) = bm32 {
            (name, 32)
        } else {
            (
                crate::gemm::native_gemm_warp_n128_direct_kernel_name(dtype)
                    .expect("_direct kernel name"),
                64,
            )
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 24;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(bm) * (n / 128)) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            // Binding 0 is the f32 activation buffer; binding 1 filler bound to a (inert, the
            // weight is read by device address); binding 2 is the output.
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push[..push_size as usize],
            groups,
        );
    }

    /// SPLIT-K narrow-warptile GEMM: `splits` k-partials into `partials` ([splits, mpad, n] f32),
    /// then the deterministic fixed-order reduce into `c`. The occupancy fix for narrow-n GEMMs
    /// with deep k (o/down projections: n = n_embd, k = 2-3·n_embd — 64 workgroups on a 96-wg
    /// part with the plain tile). Requires n%128==0, k%64==0; caller sizes `partials` to
    /// `splits · ceil(m/64)·64 · n · 4` bytes. `a_is_f16`: A is the caller's f16 cast-copy
    /// (padded rows) and the A_GLOBAL tile is used — see [`matmul_native_f16a`](Self::matmul_native_f16a).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_native_splitk(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        // The weight's 64-bit base address — see `matmul_native_off`'s `w_addr` doc. Only the
        // k-partial GEMM reads the weight; the reduce pass (partials→c) is unchanged.
        w_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
        a_is_f16: bool,
    ) {
        // NB: `dense_small_m_row_tile_bench` also probed a BM=32 tile here (mirroring
        // `matmul_native_f16a`'s small-m gate) and found a NET LOSS across the whole m≈4-64
        // sweep on every sk_ag shape tested (down/attn_out/kv/q_proj/o_small) — split-K's own
        // `splits` dimension already fans this GEMM out across enough extra workgroups to fill
        // the device, so a smaller row tile only adds fixed per-workgroup cost (barrier/staging)
        // without an occupancy win to pay for it. BM=64 stays unconditional here; the win lives
        // in `matmul_native_f16a` (the non-split-K n128_ag family), which had no such fill floor.
        // Resident split-K tile NAME the `_streamed` twin keys off — the weight is read by 64-bit
        // address, so nothing binds a resident SSBO; the getters report the tile name/availability.
        assert!(
            k.is_multiple_of(64),
            "matmul_native_splitk: the narrow tile stages k 64 at a time (got k={k})"
        );
        let name = if a_is_f16 {
            crate::gemm::native_gemm_warp_sk_ag_kernel_name(dtype).expect("split-k ag name")
        } else {
            crate::gemm::native_gemm_warp_sk_kernel_name(dtype).expect("split-k name")
        };
        let name = crate::gemm::native_gemm_routed_name(name, self.tuning().gemm_coopmat_fresh_acc);
        self.label_gemm(name, m, k, n);
        // Weight read by its 64-bit address (`w_addr`): the picked split-K tile, arena base
        // appended AFTER the splits/mpad fields, `a` doubles as the binding-1 filler.
        let (kname, kspv) = crate::gemm::native_gemm_spv(name);
        let push_size: u32 = 32;
        let mpad = m.div_ceil(64) * 64;
        let kern = self.be.kernel_sg(kname, kspv, 3, push_size, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(splits as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(mpad as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = ((mpad / 64) * (n / 128) * splits) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::f16_operand(dtype));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(partials)],
            1,
            &push[..push_size as usize],
            groups,
        );
        // reduce: out[i] = Σ_s partials[s·plane + i]
        self.label_gemm("splitk_reduce", m, k, n);
        let rk = self
            .be
            .kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
        let n_elems = mpad * n;
        let mut rp = [0u8; 12];
        rp[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        rp[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
        rp[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            rk,
            &[Self::vkb(partials), Self::vkb(c)],
            1,
            &rp,
            (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
        );
    }

    /// Tiled Q4_K dp4a (mmq) GEMM for a stacked expert: `c = qa·W[w_base]ᵀ` using hardware int8
    /// dot-product (activations pre-quantized via `quant_q8`). `c` is `ceil(m/64)*64` rows. Faster
    /// than the coopmat-f16 `matmul_native` for u4 weights (the dense path's default for u4).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_q4k(
        &self,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_mmq_q4k", k);
        self.label_gemm("native_gemm_mmq_q4k", m, k, n);
        let kern = self.be.kernel(
            "native_gemm_mmq_q4k",
            crate::gemm::native_gemm_mmq_q4k_spv(),
            5,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(w),
                Self::vkb(c),
            ],
            1,
            &push,
            groups,
        );
    }

    /// Packed-int8-dot prefill GEMM for a K-quant weight (`native_gemm_dp4a_kq.comp`), the
    /// non-coopmat tier's K-quant arm: `c[m, n] = qa·Wᵀ` with `qa`/`dact`/`sact` from
    /// [`Self::quant_q8`] and the weight read by its 64-bit device address `w_addr` from element
    /// `w_base`. Writes only the `m` real rows of `c`; the shape contract is asserted here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_dp4a_kq(
        &self,
        dtype: infr_core::DType,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_dp4a_kq_codes(dtype, [qa, dact, sact], None, w_addr, w_base, c, m, k, n);
    }

    /// [`Self::matmul_dp4a_kq`] on the two-code activations (`quant_q8_lo`): `lo` is the second
    /// code and its sum (`[qlo, slo]`), dotted in the same dispatch against the same staged weight
    /// blocks (`-DACT_LO`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_dp4a_kq_lo(
        &self,
        dtype: infr_core::DType,
        codes: [&dyn Buffer; 3],
        lo: [&dyn Buffer; 2],
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_dp4a_kq_codes(dtype, codes, Some(lo), w_addr, w_base, c, m, k, n);
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_dp4a_kq_codes(
        &self,
        dtype: infr_core::DType,
        codes: [&dyn Buffer; 3],
        lo: Option<[&dyn Buffer; 2]>,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = match lo {
            None => crate::gemm::native_gemm_dp4a_kq_spv(dtype),
            Some(_) => crate::gemm::native_gemm_dp4a_kq_lo_spv(dtype),
        }
        .unwrap_or_else(|| panic!("matmul_dp4a_kq: no dp4a K-quant build for {dtype:?}"));
        let tile = crate::gemm::DP4A_KQ_TILE;
        assert!(
            k.is_multiple_of(256) && w_base.is_multiple_of(256),
            "{name}: k ({k}) and w_base ({w_base}) must be whole K-quant superblocks"
        );
        assert!(
            n.is_multiple_of(tile.rows) && (k / 32).is_multiple_of(tile.k_blocks),
            "{name}: n ({n}) or k ({k}) is off the tile"
        );
        self.label_gemm(name, m, k, n);
        self.be.note_linear_tier(crate::LinearTierEvent::Dp4aKq);
        let mut bufs: Vec<vk::DescriptorBufferInfo> = codes.iter().map(|b| Self::vkb(*b)).collect();
        if let Some(lo) = lo {
            bufs.extend(lo.iter().map(|b| Self::vkb(*b)));
        }
        bufs.push(Self::vkb(c));
        let kern = self.be.kernel(name, spv, bufs.len(), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(tile.tokens) * (n / tile.rows)) as u32;
        self.tag_gemm(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(if lo.is_some() { Q8_TWO_CODE } else { Q8_PLAIN }));
        self.dispatch(kern, &bufs, 1, &push, groups);
    }

    /// int8 cooperative-matrix prefill GEMM for a K-quant (`Q2_K`–`Q6_K`), `Q2_0`, `PQ2_0`,
    /// `IQ4_NL`, `IQ4_XS`, `Q8_0`, `Q4_0` or `Q4_1` weight
    /// (`native_gemm_i8cm_kq.comp`): `c[m, n] = qa·Wᵀ` with `qa`/`dact`/`sact` from
    /// [`Self::quant_q8`] and the weight read by its 64-bit device address `w_addr` from element
    /// `w_base`. Writes only the `m` real rows of `c`. The adapter dispatches it only once the
    /// accumulator-layout probe has recognised this device's layout
    /// (`VulkanBackend::i8cm_kq_ready`), which picks the build; the shape contract is asserted
    /// here.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_i8cm_kq(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::I8cmTile,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) =
            crate::gemm::native_gemm_i8cm_kq_spv(dtype, tile, self.be.i8cm_build_layout())
                .unwrap_or_else(|| panic!("matmul_i8cm_kq: no int8 coopmat build for {dtype:?}"));
        let block_align = match dtype {
            infr_core::DType::Q8_0
            | infr_core::DType::Q4_0
            | infr_core::DType::Q4_1
            | infr_core::DType::Iq4Nl => 32,
            infr_core::DType::Q2_0 => 64,
            infr_core::DType::Pq2_0 => 128,
            _ => 256,
        };
        assert!(
            k.is_multiple_of(block_align) && w_base.is_multiple_of(block_align),
            "{name}: k ({k}) and w_base ({w_base}) must be whole weight blocks ({block_align})"
        );
        assert!(
            n.is_multiple_of(tile.rows()) && (k / 32).is_multiple_of(tile.k_blocks()),
            "{name}: n ({n}) or k ({k}) is off the {tile:?} tile"
        );
        self.label_gemm(name, m, k, n);
        self.be.note_i8cm_kq(match tile {
            crate::gemm::I8cmTile::L => crate::I8cmKqEvent::LargeTile,
            crate::gemm::I8cmTile::M => crate::I8cmKqEvent::MediumTile,
        });
        let kern = self.be.kernel_sg(name, spv, 4, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(w_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((w_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(tile.tokens()) * (n / tile.rows())) as u32;
        self.tag_gemm(crate::work::Family::Matrix, m, k, n);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch(
            kern,
            &[
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(c),
            ],
            1,
            &push,
            groups,
        );
    }

    /// int8 cooperative-matrix (WMMA) prefill GEMM for Q8_0 weights — MEASUREMENT kernel, gated by
    /// the adapter behind `VulkanBackend::i8_coopmat_ready` (`gemm.i8_coopmat_q8` +
    /// `caps.i8_coopmat` + the accumulator-layout probe having RECOGNISED this driver's layout; see
    /// `native_gemm_i8cm_q8_0.comp` for the design doc: 16x16 tile per workgroup, per-Q8_0-block
    /// int32 WMMA dot + in-fragment scale epilogue). The layout gate is the ADAPTER's, not this
    /// method's — a direct caller (the `parity`-feature resident-vs-streamed test) dispatches the
    /// kernel deliberately and compares two spellings of it against each other, which stays
    /// meaningful whatever the fragment layout is. `qa`/`dact` from `quant_q8`. `c` is
    /// `ceil(m/64)*64` rows (same padding convention as `matmul_native_off`). Requires `n%16==0`,
    /// `k%32==0`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_i8cm_q8_0(
        &self,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_i8cm_q8_0", k);
        let (name, spv) = crate::gemm::native_gemm_i8cm_q8_0_spv(self.be.i8cm_build_layout());
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=128 (see the shader header): one workgroup covers 128 rows x 16 cols.
        let groups = (m.div_ceil(128) * (n / 16)) as u32;
        self.math(om::int8(Q8_PLAIN));
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// `-DSTREAMED` twin of [`Self::matmul_i8cm_q8_0`]: the raw Q8_0 weight bytes read through an
    /// inline 64-bit buffer_reference into the resident arena (`native_gemm_i8cm_q8_0.comp`'s
    /// STREAMED doc) instead of the bound binding-2 SSBO. The resident build's weight-SSBO slot
    /// takes a harmless FILLER (`qa`) since the arena is never bound as a descriptor — same
    /// convention as [`Self::matmul_proj_at`]. Not wired into any production dispatch (verified: no
    /// non-test caller) — it exists ONLY so a parity test can exercise the `_streamed` SPV
    /// directly, so it is compiled out of a normal build (`parity` feature / `test`). Kept `pub`
    /// (not `pub(crate)`) because its sole caller is the `weight_addr_parity` INTEGRATION test,
    /// which links the crate externally.
    #[cfg(any(test, feature = "parity"))]
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_i8cm_q8_0_at(
        &self,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_i8cm_q8_0_at", k);
        let (name, spv) =
            crate::gemm::native_gemm_i8cm_q8_0_streamed_spv(self.be.i8cm_build_layout());
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        // BM=128 (see the shader header): one workgroup covers 128 rows x 16 cols.
        let groups = (m.div_ceil(128) * (n / 16)) as u32;
        self.math(om::int8(Q8_PLAIN));
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(qa), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// "Idea 2" measurement variant of `matmul_i8cm_q8_0`: `dact_row` is ONE f16 scale per row
    /// (whole-K, from `quant_q8_row`) instead of per-32-block — coarser precision, but lets the
    /// shader pull the activation scale out of its per-block sum. Gated by `INFR_I8_ROW_SCALE=1`
    /// (see `native_gemm_i8cm_q8_0.comp` #ifdef ROW_SCALE).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_i8cm_q8_0_rowscale(
        &self,
        qa: &dyn Buffer,
        dact_row: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_i8cm_q8_0_rowscale", k);
        let (name, spv) =
            crate::gemm::native_gemm_i8cm_q8_0_rowscale_spv(self.be.i8cm_build_layout());
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let groups = (m.div_ceil(128) * (n / 16)) as u32;
        self.math(om::int8(Q8_ROW));
        self.dispatch(
            kern,
            &[
                Self::vkb(qa),
                Self::vkb(dact_row),
                Self::vkb(w),
                Self::vkb(c),
            ],
            1,
            &push,
            groups,
        );
    }

    /// fp8 (E4M3) cooperative-matrix (WMMA) prefill GEMM for Q8_0 weights — gated by the adapter
    /// behind `gemm_f8cm.enabled=true` + `caps.f8_coopmat` (see `native_gemm_f8cm_q8_0.comp` for the
    /// design doc: this is the SAME 256-thread/8-warp warptile as `native_gemm_warp`'s f16 GEMM,
    /// fp8-typed — a DIRECT matmul, no per-block int rescale like `matmul_i8cm_q8_0` needs). `qa`
    /// is the PRE-SCALED fp8 activation buffer from `quant_f8_row` (E4M3's range is tiny — raw f32
    /// activations must be range-scaled before the cast or they overflow to inf/NaN), `srow` is
    /// its per-row f32 descale factor, applied to the output in the shader's epilogue. `c` is
    /// `ceil(m/64)*64` rows (same padding convention as `matmul_native`). Picks the WIDE (BN=256,
    /// BK=32) tile when `n%256==0`, else the NARROW_N (BN=128, BK=64) tile — mirrors
    /// `matmul_native_off`'s self-contained wide/narrow pick; the caller (adapter.rs `f8cm_ok`)
    /// already checked shape eligibility for one of these before calling in. Requires `k%32==0`
    /// (wide) or `k%64==0` (narrow). Correctness UNVALIDATED on hardware without fp8 coopmat.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_f8cm_q8_0(
        &self,
        qa: &dyn Buffer,
        srow: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        use_cm2: bool,
    ) {
        let wide = n.is_multiple_of(256);
        let (name, spv, bn) = match (use_cm2, wide) {
            (true, true) => (
                "native_gemm_f8cm_cm2_q8_0",
                crate::gemm::native_gemm_f8cm_cm2_q8_0_spv(),
                256,
            ),
            (true, false) => (
                "native_gemm_f8cm_cm2_q8_0_n128",
                crate::gemm::native_gemm_f8cm_cm2_q8_0_n128_spv(),
                128,
            ),
            (false, true) => (
                "native_gemm_f8cm_q8_0",
                crate::gemm::native_gemm_f8cm_q8_0_spv(),
                256,
            ),
            (false, false) => (
                "native_gemm_f8cm_q8_0_n128",
                crate::gemm::native_gemm_f8cm_q8_0_n128_spv(),
                128,
            ),
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=64 (both tiles): one workgroup covers 64 rows x `bn` cols.
        let groups = (m.div_ceil(64) * (n / bn)) as u32;
        self.math(om::FP8);
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(w), Self::vkb(srow), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// NATIVE bf16 cooperative-matrix (WMMA) prefill GEMM: `c = a · Wᵀ`, `a` f32 activations, `w`
    /// raw bf16 weight (native_decode.glsl FMT_BF16), gated by the adapter behind
    /// `gemm_bf16cm.enabled=true` + `caps.bf16_coopmat`. This is the `-DBF16CM` build of the SAME
    /// production `native_gemm_warp.comp` kernel `native_gemm_warp_bf16` (the f16-operand path)
    /// uses — only the coopmat A/B operand type differs (bfloat16_t, so FMT_BF16 weights are not
    /// narrowed to f16); staging/tiling/epilogue are byte-for-byte the same tuned warptile, so this
    /// should match `native_gemm_warp_bf16`'s speed while keeping bf16's full exponent range (see
    /// `native_gemm_warp.comp`'s BF16CM doc). `c` is `ceil(m/64)*64` rows (same padding convention
    /// as `matmul_native`). Picks the WIDE (BN=256, BK=32) tile when `n%256==0`, else the NARROW_N
    /// (BN=128, BK=64) tile — mirrors `matmul_f8cm_q8_0`'s wide/narrow pick; the caller
    /// (adapter.rs `bf16cm_ok`) already checked shape eligibility for one of these before calling
    /// in. Requires `k%32==0` (wide) or `k%64==0` (narrow). No A_GLOBAL variant (mirrors
    /// `native_gemm_warp_bf16`, which also has none). Correctness UNVALIDATED on hardware without
    /// bf16 coopmat.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_bf16cm(
        &self,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let wide = n.is_multiple_of(256);
        let (name, spv, bn) = if wide {
            (
                "native_gemm_warp_bf16cm",
                crate::gemm::native_gemm_warp_bf16cm_spv(),
                256,
            )
        } else {
            (
                "native_gemm_warp_bf16cm_n128",
                crate::gemm::native_gemm_warp_bf16cm_n128_spv(),
                128,
            )
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 3, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // BM=64 (both tiles): one workgroup covers 64 rows x `bn` cols.
        let groups = (m.div_ceil(64) * (n / bn)) as u32;
        self.math(om::bf16_operand(infr_core::DType::Bf16));
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// `-DPREPACK` measurement variant of `matmul_f8cm_q8_0`: `w8` is a PRE-PACKED E4M3 weight
    /// buffer (from `repack_q8_to_f8`, block scale already baked in) instead of raw Q8_0 blocks —
    /// the Bs staging in `native_gemm_f8cm_q8_0.comp` reads it DIRECTLY, no in-shader dqblk. Tests
    /// whether removing that dequant-ALU cost (the SAME cost f16 pays, which is why fp8-dqblk
    /// measured 0.73x f16 on RDNA4) lets fp8's 2x WMMA rate actually win. `qa`/`srow` are the
    /// SAME pre-scaled fp8 activations / per-row descale `matmul_f8cm_q8_0` uses (from
    /// `quant_f8_row`) — only the weight path differs. `w8` is always its own base (element 0):
    /// the adapter repacks into a per-shape pooled scratch buffer every call (see adapter.rs
    /// `f8cm_ok`'s INFR_F8_PREPACK arm), so no `w_base` parameter is needed (the push constant's
    /// `w_base` field is unused under `-DPREPACK`, kept at 0 only to share the push-const layout).
    /// `c` is `ceil(m/64)*64` rows, same convention as `matmul_f8cm_q8_0`. Gated by
    /// `gemm_f8cm.enabled=true` + `INFR_F8_PREPACK=1`. Correctness UNVALIDATED on hardware without fp8
    /// coopmat.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_f8cm_q8_0_prepacked(
        &self,
        qa: &dyn Buffer,
        srow: &dyn Buffer,
        w8: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let wide = n.is_multiple_of(256);
        let (name, spv, bn) = if wide {
            (
                "native_gemm_f8cm_q8_0_prepack",
                crate::gemm::native_gemm_f8cm_q8_0_prepack_spv(),
                256,
            )
        } else {
            (
                "native_gemm_f8cm_q8_0_prepack_n128",
                crate::gemm::native_gemm_f8cm_q8_0_prepack_n128_spv(),
                128,
            )
        };
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel_sg(name, spv, 4, 16, 32);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&0u32.to_ne_bytes()); // w_base: unused under -DPREPACK
                                                           // BM=64 (both tiles): one workgroup covers 64 rows x `bn` cols.
        let groups = (m.div_ceil(64) * (n / bn)) as u32;
        self.math(om::FP8);
        self.dispatch(
            kern,
            &[Self::vkb(qa), Self::vkb(w8), Self::vkb(srow), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// Prepack a Q8_0 weight tensor into E4M3 (`w8`), block scale BAKED IN — decode-once via
    /// `dqblk` (see `repack_q8_to_f8.comp`), producing the weight buffer
    /// `matmul_f8cm_q8_0_prepacked` reads directly. `w` is the Q8_0 SOURCE weight buffer, `w_base`
    /// the usual element-offset convention into it (fused-QKV slices / stacked-MoE expert offset);
    /// `w8` is written starting at element 0 (the caller's pooled per-shape scratch — see
    /// adapter.rs `f8cm_ok`'s INFR_F8_PREPACK arm). `w8` is `[n, k]` E4M3, 1 byte/elem. Gated by
    /// `gemm_f8cm.enabled=true` + `INFR_F8_PREPACK=1`. Repacks EVERY call (no cross-call weight cache)
    /// — a real deployment would cache the repack at load time; this is a per-op profiling
    /// isolation path.
    pub fn repack_q8_to_f8(
        &self,
        w: &dyn Buffer,
        w_base: usize,
        w8: &dyn Buffer,
        n: usize,
        k: usize,
    ) {
        let kern = self
            .be
            .kernel("repack_q8_to_f8", crate::gemm::repack_q8_to_f8_spv(), 2, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let total_blocks = ((n * k) / 32) as u32;
        let groups = total_blocks.div_ceil(256);
        self.rounds(Rounds::WeightFp8);
        self.dispatch_wide(kern, &[Self::vkb(w), Self::vkb(w8)], 1, &push, groups);
    }

    /// `-DSTREAMED` twin of [`Self::repack_q8_to_f8`]: the Q8_0 source is read through
    /// `native_weight_addr.glsl`'s `NW()` chokepoint into the resident arena instead of the bound
    /// binding-0 SSBO (`repack_q8_to_f8.comp`'s STREAMED doc). The vacated binding-0 slot takes a
    /// harmless FILLER (`w8`, the only other buffer this dispatch touches) since the arena is never
    /// bound as a descriptor. Not wired into any production dispatch (verified: no non-test caller)
    /// — it exists ONLY so a parity test can exercise the `_streamed` SPV directly, so it is
    /// compiled out of a normal build (`parity` feature / `test`). Kept `pub` (not `pub(crate)`)
    /// because its sole caller is the `weight_addr_parity` INTEGRATION test, which links the crate
    /// externally.
    #[cfg(any(test, feature = "parity"))]
    #[allow(clippy::too_many_arguments)]
    pub fn repack_q8_to_f8_at(
        &self,
        arena_addr: u64,
        w_base: usize,
        w8: &dyn Buffer,
        n: usize,
        k: usize,
    ) {
        let kern = self.be.kernel(
            "repack_q8_to_f8_streamed",
            crate::gemm::repack_q8_to_f8_streamed_spv(),
            2,
            20,
        );
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let total_blocks = ((n * k) / 32) as u32;
        let groups = total_blocks.div_ceil(256);
        self.rounds(Rounds::WeightFp8);
        self.dispatch_wide(kern, &[Self::vkb(w8), Self::vkb(w8)], 1, &push, groups);
    }

    /// Row-wise (whole-K) fp8 (E4M3) activation quantize pass — the activation-scaling step for
    /// `matmul_f8cm_q8_0` (see `quant_f8_row.comp`): ONE f32 scale per row (`srow[m]`), computed
    /// from the row's amax and applied so activations land inside E4M3's +-448 range before the
    /// f32->fp8 cast. Structurally mirrors `quant_q8_row` (one workgroup per row, 256 threads),
    /// but the scale is a pure range rescale (`amax/448`), not a fixed-point quant step.
    pub fn quant_f8_row(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        srow: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        let kq = self
            .be
            .kernel_sg("quant_f8_row", crate::gemm::quant_f8_row_spv(), 3, 8, 32);
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds(Rounds::ActFp8);
        self.dispatch(
            kq,
            &[Self::vkb(a), Self::vkb(qa), Self::vkb(srow)],
            2,
            &p,
            m as u32,
        );
    }

    /// Row-wise (whole-K) int8 activation quantize pass — int8-coopmat GEMM "Idea 2" measurement
    /// variant (see `quant_q8_row.comp` / `native_gemm_i8cm_q8_0.comp`): ONE f16 scale per row
    /// (`dact_row[m]`) instead of `quant_q8`'s per-32-block scale, coarser but block-invariant so
    /// the i8cm kernel can pull it out of its per-block sum. Gated by `INFR_I8_ROW_SCALE=1`; used
    /// only by the int8-coopmat GEMM path, `quant_q8` (every other int8 kernel) is untouched.
    pub fn quant_q8_row(
        &self,
        a: &dyn Buffer,
        qa: &dyn Buffer,
        dact_row: &dyn Buffer,
        m: usize,
        k: usize,
    ) {
        let (name, spv) = crate::gemm::quant_q8_row_build_spv(self.sg16());
        let kq = self.be.kernel_sg(name, spv, 3, 8, self.sgp());
        let mut p = [0u8; 8];
        p[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(k as u32).to_ne_bytes());
        self.rounds(Rounds::ActInt8(Q8_ROW));
        self.dispatch(
            kq,
            &[Self::vkb(a), Self::vkb(qa), Self::vkb(dact_row)],
            2,
            &p,
            m as u32,
        );
    }

    /// Tiled Q6_K dp4a (mmq) GEMM for a stacked expert (the MoE down projection): `c = qa·W[w_base]ᵀ`
    /// using hardware int8 dot-product (activations pre-quantized via `quant_q8`; the per-block sum is
    /// unused — Q6_K is symmetric, no min). `c` is `ceil(m/64)*64` rows. Faster than the coopmat-f16
    /// `matmul_native` for u6 weights. Requires `n%64`, and `k%256` so every weight row starts on a
    /// Q6_K superblock (the shader addresses rows by whole 210-byte blocks); `assert_native_k`
    /// enforces only `k%32`, which every Q6_K tensor's `k%256` satisfies.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_q6k(
        &self,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_mmq_q6k", k);
        self.label_gemm("native_gemm_mmq_q6k", m, k, n);
        let kern = self.be.kernel(
            "native_gemm_mmq_q6k",
            crate::gemm::native_gemm_mmq_q6k_spv(),
            4,
            16,
        );
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(w), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// [`Self::matmul_mmq_at`] on the two-code activations (`quant_q8_lo`): one dispatch of the
    /// dtype's `-DACT_LO` tile (`crate::gemm::native_gemm_mmq_lo_spv`), which dots both codes
    /// against each staged weight tile and adds the second code's term after the first's. `lo` is
    /// `[qa, dact, sact, qlo, slo]`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_lo_at(
        &self,
        dtype: infr_core::DType,
        lo: [&dyn Buffer; 5],
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_mmq_lo_at", k);
        let (name, spv) = crate::gemm::native_gemm_mmq_lo_spv(dtype)
            .expect("matmul_mmq_lo_at: dtype gated by native_gemm_mmq_lo_spv");
        let [qa, dact, sact, qlo, slo] = lo;
        let needs_sact = infr_core::tensor::moe_mmq_needs_sact(dtype);
        self.label_gemm(name, m, k, n);
        // The weight slot takes a filler (`qa`), as in `matmul_mmq_at`.
        let bufs: Vec<vk::DescriptorBufferInfo> = if needs_sact {
            [qa, dact, sact, qa, qlo, slo, c].map(Self::vkb).to_vec()
        } else {
            [qa, dact, qa, qlo, c].map(Self::vkb).to_vec()
        };
        let kern = self.be.kernel(name, spv, bufs.len(), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(Q8_TWO_CODE));
        self.dispatch_wide(kern, &bufs, 1, &push, groups);
    }

    /// [`Self::matmul_mmq_at`] reading a bound weight buffer `w` at its own BDA address. No
    /// production caller: the adapter's `nc_prefill_gemm` (the resident non-coopmat tier and the
    /// streamed route alike) calls `matmul_mmq_at` with the address itself. Kept for the parity
    /// tests that hold a weight buffer rather than an address.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq(
        &self,
        dtype: infr_core::DType,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_mmq requires a u64 BDA device address");
        self.matmul_mmq_at(dtype, qa, dact, sact, arena_addr, w_base, c, m, k, n);
    }

    /// Dtype-generic DENSE dp4a (mmq) tiled GEMM: `c = qa·W[w_base]ᵀ` for ANY
    /// `infr_core::tensor::MOE_MMQ_DTYPES` member, the weight read by 64-bit address `arena_addr`
    /// (a resident weight's BDA or a streamed pool slot's arena base). The adapter's
    /// `nc_prefill_gemm` dispatches it for the non-coopmat prefill tier (`NcGemm::Mmq`: no usable
    /// f16 coopmat, packed int8 dot present — Intel Arc/ANV, integrated GPUs) and for a streamed
    /// Q4_K Linear on a coopmat device that no warp tile covers. Builds come from
    /// `crate::gemm::native_gemm_mmq_dense_spv`: activations pre-quantized via `quant_q8`, `c` is
    /// `ceil(m/64)*64` rows, requires `n%64`, `k%32`. `sact` (the per-32-block Σx term) is
    /// always passed but bound ONLY for the min-carrying dtypes
    /// (`infr_core::tensor::moe_mmq_needs_sact` — the same SSOT the `_xp` expert dispatch uses;
    /// Q2_K self-computes its narrower Σx in-shader). Same arena-by-address convention as
    /// [`Self::linear_native_at`]: the weight SSBO slot takes a small FILLER (`qa`), since the
    /// arena is never bound as a descriptor.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_at(
        &self,
        dtype: infr_core::DType,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_mmq_quant_at(
            dtype, Q8_PLAIN, qa, dact, sact, arena_addr, w_base, c, m, k, n,
        );
    }

    /// [`Self::matmul_mmq_at`] on codes the quantizer `quant` wrote, which its tag declares: the
    /// plain quantizer's, or one code of the two-code activations, which `gemm.mmq_lo`'s two-pass
    /// arm reads one pass at a time.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_mmq_quant_at(
        &self,
        dtype: infr_core::DType,
        quant: infr_core::precision::Int8Quant,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        assert_native_k("matmul_mmq_at", k);
        let (name, spv) = crate::gemm::native_gemm_mmq_dense_spv(dtype)
            .expect("matmul_mmq_at: dtype gated by native_gemm_mmq_dense_spv");
        let needs_sact = infr_core::tensor::moe_mmq_needs_sact(dtype);
        self.label_gemm(name, m, k, n);
        let nb = if needs_sact { 5 } else { 4 };
        let kern = self.be.kernel(name, spv, nb, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact)];
        if needs_sact {
            bufs.push(Self::vkb(sact));
        }
        bufs.extend_from_slice(&[Self::vkb(qa), Self::vkb(c)]);
        self.math(om::int8(quant));
        self.dispatch_wide(kern, &bufs, 1, &push, groups);
    }

    /// Wide, low-register non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide.comp`):
    /// `c[m, n] = qa·W[w_base]ᵀ` with `tile` in `{Tile128x64, Tile128x128}` and weights read by
    /// 64-bit BDA address `arena_addr`. Writes only the `m` real rows of `c`; activation reads
    /// clamp to `m - 1` so 64-row-padded `mmq_*` scratch stays in bounds.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_mmq_wide_at(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::MmqWideTile,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.matmul_mmq_wide_codes(
            dtype,
            tile,
            [qa, dact, sact],
            None,
            arena_addr,
            w_base,
            c,
            m,
            k,
            n,
        );
    }

    /// [`Self::matmul_mmq_wide_at`] on two-code activations (`quant_q8_lo`, `-DACT_LO`): `lo` is
    /// `[qa, dact, sact, qlo, slo]`, dotted in one dispatch against each staged weight tile.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn matmul_mmq_wide_lo_at(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::MmqWideTile,
        lo: [&dyn Buffer; 5],
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let [qa, dact, sact, qlo, slo] = lo;
        self.matmul_mmq_wide_codes(
            dtype,
            tile,
            [qa, dact, sact],
            Some([qlo, slo]),
            arena_addr,
            w_base,
            c,
            m,
            k,
            n,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn matmul_mmq_wide_codes(
        &self,
        dtype: infr_core::DType,
        tile: crate::gemm::MmqWideTile,
        codes: [&dyn Buffer; 3],
        lo: Option<[&dyn Buffer; 2]>,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = crate::gemm::native_gemm_mmq_wide_spv(dtype, tile, lo.is_some())
            .unwrap_or_else(|| {
                panic!(
                    "matmul_mmq_wide: no build for ({dtype:?}, {tile:?}, lo={})",
                    lo.is_some()
                )
            });
        let bm = tile.bm().expect("enabled tile has bm");
        let bn = tile.bn().expect("enabled tile has bn");
        let w_align = match dtype {
            infr_core::DType::Q4K | infr_core::DType::Q6K => 256,
            infr_core::DType::Pq2_0 => 128,
            infr_core::DType::Q2_0 => 64,
            _ => 32,
        };
        let k_align = if dtype == infr_core::DType::Pq2_0 {
            128
        } else {
            64
        };
        assert!(
            m > 0 && k != 0 && k.is_multiple_of(k_align) && n != 0 && n.is_multiple_of(bn),
            "{name}: invalid shape (m={m}, k={k}, n={n}, bn={bn}, k_align={k_align})"
        );
        assert!(
            w_base.is_multiple_of(w_align),
            "{name}: w_base ({w_base}) must be a multiple of {w_align}"
        );
        let [qa, dact, sact] = codes;
        let is_q4k = dtype == infr_core::DType::Q4K;
        let mut bufs = Vec::with_capacity(6);
        bufs.push(Self::vkb(qa));
        bufs.push(Self::vkb(dact));
        if is_q4k {
            bufs.push(Self::vkb(sact));
        }
        if let Some([qlo, slo]) = lo {
            bufs.push(Self::vkb(qlo));
            if is_q4k {
                bufs.push(Self::vkb(slo));
            }
        }
        bufs.push(Self::vkb(c));
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel(name, spv, bufs.len(), 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (m.div_ceil(bm) * (n / bn)) as u32;
        self.tag_gemm_wide(crate::work::Family::Int8, m, k, n);
        self.math(om::int8(if lo.is_some() { Q8_TWO_CODE } else { Q8_PLAIN }));
        self.dispatch_wide(kern, &bufs, 1, &push, groups);
    }

    /// One dispatch of the fp32 K-quant tile over all `splits` k slices: row tiles × column tiles
    /// × slices workgroups, the slice in the top of the workgroup id. Slice `s` writes its
    /// `ceil(m/64)*64 x n` plane at offset `s * ceil(m/64)*64 * n` of `dst`; with `splits == 1`
    /// that is the direct tile, written straight into `dst`. Bindings: `a` at 0, `a` again at 1
    /// as a filler (the weight is read by its 64-bit address from the push constants), `dst` at 2.
    /// Returns whether the dispatch was recorded: `false` once the grid is past the device's x
    /// limit, which fails the recording by name.
    #[allow(clippy::too_many_arguments)]
    fn kq_fma_slices_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        dst: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) -> bool {
        let (name, spv) = crate::gemm::native_gemm_kq_fma_spv(dtype, bn)
            .expect("kq_fma_slices_at: dtype/tile gated by native_gemm_kq_fma_spv");
        debug_assert!(n.is_multiple_of(bn) && k.is_multiple_of(256) && w_base.is_multiple_of(256));
        debug_assert!(splits >= 1 && k.is_multiple_of(256 * splits));
        let max_x = self.be.kernel_limits().workgroup_count_x;
        let groups = match kq_fma_grid_x(m, n, bn, splits, max_x) {
            Ok(gx) => gx,
            Err(gx) => {
                self.fail(be(format!(
                    "vulkan recorder: fp32 K-quant prefill GEMM {name} (m={m}, k={k}, n={n}, \
                     t{bn}, {splits} k-slice(s)) needs {gx} workgroups in one grid dimension, past \
                     this device's maxComputeWorkGroupCount[0] of {max_x} — run prefill in smaller \
                     batches (a smaller INFR_UBATCH)"
                )));
                return false;
            }
        };
        self.label_gemm(name, m, k, n);
        self.tag_gemm(crate::work::Family::FloatTile, m, k, n);
        let kern = self.be.kernel(name, spv, 3, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&(splits as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(dst)],
            1,
            &push,
            groups,
        );
        true
    }

    /// Arena-addressed body of [`Self::matmul_kq_fma`]: the direct tile, one dispatch, no
    /// partials. The streamed twin has no separate entry because the adapter always has the
    /// weight's 64-bit address here (resident BDA or pool arena slot).
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, c, m, k, n, 1);
    }

    /// Split-K twin of [`Self::matmul_kq_fma_at`]: `kq_fma_slices_at` over `splits` k
    /// slices into `partials`, then one `splitk_reduce` pass summing the planes in order. All
    /// slices ride one dispatch (the slice index is the top of the workgroup id), so they stay
    /// co-resident and overlap; a grid that underfills the device therefore still fills it.
    /// Requires `k % (256*splits)` so every slice stays K-block aligned, and `splits > 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma_splitk_at(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        debug_assert!(splits > 1);
        if !self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, partials, m, k, n, splits) {
            return;
        }
        let mpad = m.div_ceil(64) * 64;
        self.label_gemm("splitk_reduce", m, k, n);
        let rk = self
            .be
            .kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
        let n_elems = mpad * n;
        let mut rp = [0u8; 12];
        rp[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        rp[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
        rp[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        // One thread per output element: a tall chunk of a wide output passes the guaranteed
        // `maxComputeWorkGroupCount[0]` even where the GEMM's own tile grid stays inside it.
        self.neutral();
        self.dispatch_wide(
            rk,
            &[Self::vkb(partials), Self::vkb(c)],
            1,
            &rp,
            (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
        );
    }

    /// Arena-addressed body of [`Self::matmul_fma`] (see `crate::gemm::native_gemm_fma_spv`):
    /// the weight read by 64-bit address `arena_addr` (a resident weight's BDA or a streamed pool
    /// slot's arena base). The vacated binding-1 slot takes a FILLER (`a`). The production entry:
    /// the adapter's `nc_prefill_gemm` calls it for the non-coopmat tier's `NcGemm::Fma` arm,
    /// resident and streamed alike.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_fma_at(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        arena_addr: u64,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let (name, spv) = crate::gemm::native_gemm_fma_spv(dtype)
            .expect("matmul_fma_at: dtype gated by native_gemm_fma_spv");
        self.label_gemm(name, m, k, n);
        let kern = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(m as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = nc_gemm_groups(m, n) as u32;
        self.tag_gemm_wide(crate::work::Family::FloatTile, m, k, n);
        self.math(if dtype == infr_core::DType::F32 {
            om::F32_WEIGHT_LINEAR
        } else {
            om::F32_LINEAR
        });
        self.dispatch_wide(
            kern,
            &[Self::vkb(a), Self::vkb(a), Self::vkb(c)],
            1,
            &push,
            groups,
        );
    }

    /// Decode (m=1) K-quant GEMV on f32 activations (`native_gemv_kq_fma.comp`): `y = x·Wᵀ`, or
    /// `y = residual + x·Wᵀ` with `residual`. Q4_K/Q6_K, `in_f % 256 == 0`, `w_base % 256 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_fma(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let nr = self.kq_fma_gemv_rows(in_f, out_f);
        self.linear_kq_fma_nr(dtype, w, w_base, x, residual, y, in_f, out_f, nr);
    }

    /// Rows per workgroup for [`Self::linear_kq_fma`] on this device: the module's
    /// `kq_fma_gemv_rows` rule applied to this backend's tuning and compute units.
    pub fn kq_fma_gemv_rows(&self, in_f: usize, out_f: usize) -> usize {
        kq_fma_gemv_rows(
            self.tuning(),
            self.be.caps().compute_units as usize,
            in_f,
            out_f,
        )
    }

    /// [`Self::linear_kq_fma`] at an explicit `nr` (4 or 8) rows per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_fma_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_fma requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_fma_spv(dtype, residual.is_some(), nr)
            .expect("linear_kq_fma: dtype/nr gated by native_gemv_kq_fma_spv");
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` (16 on Intel, 32 elsewhere; wave64 overrides to 64/VW_HALVES) so the
        // decode kernel and its multi-row verify twin always compile at the same subgroup width
        // and execute the exact same reduction tree (bit-identical row for row).
        let kern = self.be.kernel_sg(name, spv, 3, 20, self.sgp());
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let r = residual.unwrap_or(x);
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(r), Self::vkb(y)],
            1,
            &push,
            out_f.div_ceil(nr) as u32,
        );
    }

    /// Multi-row K-quant GEMV on f32 activations (`native_gemv_kq_fma_mrow.comp`): `y = x·Wᵀ`
    /// for `rows` input rows, MR=4 rows per workgroup sharing each superblock's weight-word
    /// load — the MTP-verify shape on the emulated-dot tier, where decode runs
    /// [`Self::linear_kq_fma`]. Per-row float op order matches the m=1 kernel exactly
    /// (bit-identical row-for-row — see the shader header). No fused-residual build: nothing
    /// fuses above m=1. Q4_K/Q6_K, `in_f % 256 == 0`, `w_base % 256 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_fma_mrow(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let nr = self.kq_fma_gemv_rows(in_f, out_f);
        self.linear_kq_fma_mrow_nr(dtype, w, w_base, x, y, rows, in_f, out_f, nr);
    }

    /// [`Self::linear_kq_fma_mrow`] at an explicit `nr` (4 or 8) output columns per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_fma_mrow_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_fma_mrow requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_fma_mrow_spv(dtype, nr)
            .expect("linear_kq_fma_mrow: dtype/nr gated by native_gemv_kq_fma_mrow_spv");
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, rows, in_f, out_f);
        // Match `linear_kq_fma_nr`'s subgroup pin so verify and decode always share the same
        // subgroup width and reduction tree.
        let kern = self.be.kernel_sg(name, spv, 2, 24, self.sgp());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let tiles = out_f.div_ceil(nr) as u32;
        let groups = rows.div_ceil(4) as u32;
        // The work bound: a GEMV over several rows, its flat index recovered the
        // `dispatch_wide` way.
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            tiles * groups,
        );
    }

    /// 1-warp (32-lane) decode (m=1) K-quant GEMV on f32 activations (`native_gemv_kq_warp.comp`):
    /// `y = x·Wᵀ`, or `y = residual + x·Wᵀ` with `residual`. Q4_K/Q6_K, `in_f % 256 == 0`,
    /// `w_base % 256 == 0`. Uses `gemv.kq_warp_rows` (2 or 4) output rows per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_warp(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let nr = self.tuning().gemv_kq_warp_rows;
        self.linear_kq_warp_nr(dtype, w, w_base, x, residual, y, in_f, out_f, nr);
    }

    /// [`Self::linear_kq_warp`] at an explicit `nr` (2 or 4) rows per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_warp_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_warp requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_warp_spv(dtype, residual.is_some(), nr)
            .expect("linear_kq_warp: dtype/nr gated by native_gemv_kq_warp_spv");
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` (16 on Intel, 32 elsewhere; wave64 overrides to 64/VW_WHOLE) so the
        // decode kernel and its multi-row verify twin always compile at the same subgroup width
        // and execute the exact same reduction tree (bit-identical row for row).
        let kern = self.be.kernel_sg(name, spv, 3, 20, self.sgp());
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let r = residual.unwrap_or(x);
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(r), Self::vkb(y)],
            1,
            &push,
            out_f.div_ceil(nr) as u32,
        );
    }

    /// Multi-row MTP-verify twin of [`Self::linear_kq_warp`] (`native_gemv_kq_warp_mrow.comp`):
    /// `y = x·Wᵀ` for `rows` input rows, MR=4 rows per workgroup sharing each superblock's
    /// weight-word load. Bit-identical row-for-row to [`Self::linear_kq_warp`] at the same `nr`.
    /// Q4_K/Q6_K, `in_f % 256 == 0`, `w_base % 256 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_warp_mrow(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let nr = self.tuning().gemv_kq_warp_rows;
        self.linear_kq_warp_mrow_nr(dtype, w, w_base, x, y, rows, in_f, out_f, nr);
    }

    /// [`Self::linear_kq_warp_mrow`] at an explicit `nr` (2 or 4) output columns per workgroup.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_kq_warp_mrow_nr(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        nr: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_kq_warp_mrow requires a u64 BDA device address");
        let (name, spv) = crate::gemm::native_gemv_kq_warp_mrow_spv(dtype, nr)
            .expect("linear_kq_warp_mrow: dtype/nr gated by native_gemv_kq_warp_mrow_spv");
        debug_assert!(in_f.is_multiple_of(256) && w_base.is_multiple_of(256));
        self.label_gemv(name, rows, in_f, out_f);
        // Match `linear_kq_warp_nr`'s subgroup pin so verify and decode always share the same
        // subgroup width and reduction tree.
        let kern = self.be.kernel_sg(name, spv, 2, 24, self.sgp());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let tiles = out_f.div_ceil(nr) as u32;
        let groups = rows.div_ceil(4) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            kern,
            &[Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            tiles * groups,
        );
    }
    /// Non-coopmat float-weight prefill GEMM (the "fma-warp" tier): `c = a·W[w_base]ᵀ`, `a` f32
    /// activations, `w` raw f16/bf16/f32 words read NATIVELY (bf16 keeps its full exponent
    /// range — bits shifted `<<16` into f32 registers, never narrowed to f16, and no upconverted
    /// weight copy). Shared-memory fma warptile (BM=64×BN=64×BK=32, 256 threads, TM=TN=4 register
    /// block — see `native_gemm_fma.comp` for the Intel Arc design constraints: no subgroup
    /// ops, no f16 extensions, 16.5 KB LDS, modest registers). Beats the per-row scalar GEMVs by
    /// amortizing each weight element across the 64-row tile, does NOT need to beat coopmat.
    /// `c` is `ceil(m/64)*64` rows (the usual padded-GEMM convention). Requires `n%64`, `k%32`.
    ///
    /// This wrapper reads a bound weight buffer `w` at its own BDA address and has no production
    /// caller: the adapter's non-coopmat tier (`NcGemm::Fma`, `!caps.f16_coopmat`) calls
    /// [`Self::matmul_fma_at`] with the address itself. Kept for the parity tests that hold a
    /// weight buffer rather than an address.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_fma(
        &self,
        dtype: infr_core::DType,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_fma requires a u64 BDA device address");
        self.matmul_fma_at(dtype, a, arena_addr, w_base, c, m, k, n);
    }

    /// fp32 K-quant prefill GEMM for GPUs without fast int8 dot (`native_gemm_kq_fma.comp`):
    /// `c = a·W[w_base]ᵀ`, Q4_K/Q6_K/Q4_0 weights dequantized in-shader, `c` padded to
    /// `ceil(m/64)*64` rows. Requires `n % bn == 0` and `k % 256 == 0`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_kq_fma requires a u64 BDA device address");
        self.kq_fma_slices_at(dtype, bn, a, arena_addr, w_base, c, m, k, n, 1);
    }

    /// [`Self::matmul_kq_fma`] over `splits` k slices with a reduce pass — see
    /// [`Self::matmul_kq_fma_splitk_at`] for the shape requirements and the reason it exists.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_kq_fma_splitk(
        &self,
        dtype: infr_core::DType,
        bn: usize,
        a: &dyn Buffer,
        w: &dyn Buffer,
        w_base: usize,
        partials: &dyn Buffer,
        c: &dyn Buffer,
        m: usize,
        k: usize,
        n: usize,
        splits: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_kq_fma_splitk requires a u64 BDA device address");
        self.matmul_kq_fma_splitk_at(
            dtype, bn, a, arena_addr, w_base, partials, c, m, k, n, splits,
        );
    }

    /// Native-block dequant GEMV `y = x·Wᵀ`. Raw GGUF block bytes in `w` (padded to u32); format
    /// identified by `dtype`. Dispatch `rows*out_f` workgroups. Reads the weight from element offset
    /// `w_base` (pass `0` for the whole tensor) — lets one stacked MoE expert tensor serve all
    /// experts (`w_base = expert_id * out_f * in_f`).
    ///
    /// Resident-BDA route (`w.device_addr()` is `Some`): no single `_streamed` twin mirrors this
    /// dispatcher's own SG → variant → RM → plain precedence the way [`Self::linear_add_native`]'s
    /// twin ([`Self::linear_add_native_at`]) does — each branch's kernel has its OWN
    /// `_streamed` twin instead (see [`Self::linear_native_sg_at`],
    /// [`Self::linear_native_rm_v2_at`], [`Self::linear_native_rm_at`],
    /// [`Self::linear_native_at`]), built per-kernel in slice A1. This fork replicates the
    /// SAME precedence by hand, calling each streamed twin at the exact point its resident
    /// counterpart would fire — the build tables are 1:1 mirrored (verified against `gemm.rs`), so
    /// every branch reachable here has a streamed kernel to route to.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_native requires a u64 BDA device address");
        self.linear_native_routed_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f);
    }

    /// [`Self::linear_native`] for a weight read by 64-bit address `arena_addr` alone (a resident
    /// weight's BDA, or a streamed slot's arena base): the same SG → RM-v2 → RM → plain precedence,
    /// so a streamed weight takes the GEMV its resident twin would.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_routed_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        // bf16 decode where `gemv.kq_fma` is on: the dedicated reduction GEMV measured about 5x
        // the generic dequant GEMV's bandwidth on the device that parameter defaults on for.
        // Skip this shortcut when an opt-in native_gemv_bf16 variant (`gemv.bf16_dot` or
        // `gemv.subgroup_rotate`) is active so the opt-in kernel is actually dispatched.
        if rows == 1
            && self.tuning().gemv_kq_fma
            && dtype == infr_core::DType::Bf16
            && crate::gemm::bf16_gemv_variant(self.be.caps(), self.tuning())
                == crate::gemm::Bf16GemvVariant::Default
            && w_base.is_multiple_of(2)
            && out_f <= Self::MAX_GROUP_COUNT_X as usize
        {
            self.linear_bf16_at(arena_addr + 2 * w_base as u64, x, y, 1, in_f, out_f);
            return;
        }
        // Replicate the resident SG → RM-v2 → RM → plain precedence, routing each branch to its own
        // `_streamed` twin (the build tables are 1:1 mirrored — see `linear_native`'s doc). Every
        // branch reachable here has a streamed kernel to route to.
        if rows == 1 {
            if let Some(nr) = native_sg_choice(dtype, in_f, out_f, self.tuning()) {
                if crate::gemm::native_sg_streamed_build_spv(dtype, false, nr, self.sg16())
                    .is_some()
                {
                    self.linear_native_sg_at(dtype, arena_addr, w_base, x, y, in_f, out_f, nr);
                    return;
                }
            }
            if let Some(v) = &self.tuning().gemv_variant {
                if crate::gemm::native_rm_v2_streamed_build_spv(v, dtype, false).is_some() {
                    self.linear_native_rm_v2_at(v, dtype, arena_addr, w_base, x, y, in_f, out_f);
                    return;
                }
            }
            if let Some(rm) = native_rm_choice(dtype, out_f, self.tuning()) {
                if crate::gemm::native_rm_streamed_build_spv(dtype, false, rm).is_some() {
                    self.linear_native_rm_at(dtype, arena_addr, w_base, x, y, in_f, out_f, rm);
                    return;
                }
            }
        }
        self.linear_native_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f);
    }

    /// Dense layer-streaming GEMV (`native_gemv.comp -DSTREAMED`): `y = x·Wᵀ` where the weight
    /// lives in a `bufferDeviceAddress` arena pool (see [`crate::pager::DensePagerSession`])
    /// addressed by `arena_addr` — the resident slot's base BYTE address — NOT a bound SSBO. This
    /// lifts the ~4 GiB `maxStorageBufferRange` cap the resident/SSBO GEMV binding has. `w_base` is
    /// the op's own WITHIN-slot element offset (a fused-QKV slice, usually 0), added to the
    /// per-output index exactly as the resident path does. The plain arm of
    /// [`Self::linear_native_routed_at`], and the per-row fallback (the rows loop re-streams the
    /// weight per row) a weight past the u32 addressing cap takes at m > 1, since it chunks.
    ///
    /// The arena is read purely by the `arena_addr` push constant — it is NEVER bound as a
    /// descriptor (a `WHOLE_SIZE` binding of this multi-GiB pager arena would re-impose
    /// `maxStorageBufferRange` and trip a descriptor-range VUID, exactly what pins the SSBO path at
    /// ~4 GiB — unlike the smaller resident-BDA weight arena's sub-tensors, whose tight
    /// `(sub_offset, range)` binds via `Self::vkb` stay well under the cap and are bound routinely).
    /// Binding 0 (the resident build's weight SSBO) takes a small read-only FILLER (`x`) so the
    /// descriptor set stays fully written — same convention as the MoE `-DPAGED` dispatch, which
    /// fills binding 0 with `lut`, not the giant arena (see [`Self::linear_native_id_paged`]). The
    /// ring→arena copy vs pointer-read hazard is ordered explicitly by
    /// [`Self::arena_stream_barrier`] around the copy at the staging site (the pointer read is
    /// invisible to the buffer hazard tracker).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_native_at", in_f);
        self.label_gemv("gemv_streamed", rows, in_f, out_f);
        let (name, spv, math) = if dtype == infr_core::DType::Bf16 {
            let v = crate::gemm::bf16_gemv_variant(self.be.caps(), self.tuning());
            let (name, spv) = crate::gemm::native_bf16_build_spv(v, false);
            let math = if v == crate::gemm::Bf16GemvVariant::Bf16Dot {
                om::bf16_operand(infr_core::DType::Bf16)
            } else {
                om::F32_LINEAR
            };
            (name, spv, math)
        } else {
            let (name, spv) = crate::gemm::native_streamed_build_spv(dtype, false)
                .expect("native streamed GEMV spv");
            (name, spv, om::F32_LINEAR)
        };
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        // Arena base BYTE address (lo/hi split — a uvec2 avoids the 8-byte push alignment a
        // uint64_t member forces; see native_weight_addr.glsl). `w_base` rides on top unchanged.
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        // Chunked dispatch when the weight breaches a u32 addressing cap (a `>= 2^32`-element
        // lm_head/embed); the always-on check is `false` for every current model, taking the
        // literal single dispatch below unchanged.
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(math);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                rows,
                in_f,
                out_f,
                push,
                |n| n,
            );
            return;
        }
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        // Binding 0 = `x` (small filler, unread by the STREAMED shader); 1 = x; 2 = y (the sole
        // write, kept LAST so `dispatch_wide`'s tail-n_out split marks it the write).
        self.math(math);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// Multi-row native GEMV (`2 <= rows <= 8`): the GEMV's out_f-wide cooperative-over-K grid,
    /// each workgroup decoding a weight sub-block ONCE and dotting it against every row — the
    /// spec-decode verify / short-suffix-prefill shape, where the single-M-tile coopmat GEMM
    /// underfills the GPU (measured 51-182 GB/s effective vs the GEMV's 292-651 on a 7900 XTX)
    /// and the plain GEMV re-streams the weight per row. Same push layout as the GEMV; `w_off`
    /// (fused-QKV slices) rides `w_base`. Caller gates on `crate::gemm::native_mrow_kernel_name`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_mrow(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!((2..=8).contains(&rows));
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_native_mrow requires a u64 BDA device address");
        self.linear_native_mrow_at(dtype, arena_addr, w_base, x, y, rows, in_f, out_f);
    }

    /// `-DSTREAMED` twin of [`Self::linear_native_mrow`] (slice A1 build-variant: see
    /// `crate::gemm::native_mrow_spv`). Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a
    /// small FILLER (`x`) since the arena is never bound as a descriptor. The adapter's
    /// `quant_linear` dispatches it for resident and streamed weights alike.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_mrow_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!((2..=8).contains(&rows));
        assert_native_k("linear_native_mrow_at", in_f);
        self.label_gemv("mrow_streamed", rows, in_f, out_f);
        self.be
            .note_linear_tier(crate::LinearTierEvent::MrowDequant);
        let (name, spv, math) = if dtype == infr_core::DType::Bf16 {
            let v = crate::gemm::bf16_gemv_variant(self.be.caps(), self.tuning());
            let (name, spv) = crate::gemm::native_mrow_bf16_spv(v);
            let math = if v == crate::gemm::Bf16GemvVariant::Bf16Dot {
                om::bf16_operand(infr_core::DType::Bf16)
            } else {
                om::F32_LINEAR
            };
            (name, spv, math)
        } else {
            let (name, spv) =
                crate::gemm::native_mrow_spv(dtype).expect("native mrow streamed spv");
            (name, spv, om::F32_LINEAR)
        };
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(math);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            out_f as u32,
        );
    }

    /// `-DSTREAMED` twin of the reassociation-tolerant subgroup+NUM_ROWS decode GEMV
    /// (`native_gemv_sg.comp`, slice A1 build-variant: see `crate::gemm::native_sg_streamed_build_spv`).
    /// `m=1` decode only (matches the resident SG route's own gate); `nr` ∈ {2,4,8}. Dispatched
    /// through [`Self::linear_native_routed_at`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_sg_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        nr: u32,
    ) {
        assert_native_k("linear_native_sg_at", in_f);
        self.label_gemv("gemv_sg_streamed", 1, in_f, out_f);
        let (name, spv) = crate::gemm::native_sg_streamed_build_spv(dtype, false, nr, self.sg16())
            .expect("native sg streamed spv");
        let k = self.be.kernel_sg(name, spv, 3, 24, self.sgp());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes()); // rows: SG serves m=1 decode only
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(om::F32_LINEAR);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                1,
                in_f,
                out_f,
                push,
                |n| n.div_ceil(nr),
            );
            return;
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (out_f as u32).div_ceil(nr),
        );
    }

    /// `-DSTREAMED` twin of the multi-output-row decode GEMV (`native_gemv_rm.comp`, slice A1
    /// build-variant: see `crate::gemm::native_rm_streamed_build_spv`). `m=1` decode only (matches
    /// the resident RM route's own gate); `rm` ∈ {2,4}. Dispatched through
    /// [`Self::linear_native_routed_at`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_rm_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rm: u32,
    ) {
        assert_native_k("linear_native_rm_at", in_f);
        self.label_gemv("gemv_rm_streamed", 1, in_f, out_f);
        let (name, spv) = crate::gemm::native_rm_streamed_build_spv(dtype, false, rm)
            .expect("native rm streamed spv");
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes()); // rows: RM serves m=1 decode only
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(om::F32_LINEAR);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                1,
                in_f,
                out_f,
                push,
                |n| n.div_ceil(rm),
            );
            return;
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (out_f as u32).div_ceil(rm),
        );
    }

    /// `-DSTREAMED` twin of an experimental RM kernel variant (`native_gemv_rm_v2.comp`, slice A1
    /// build-variant: see `crate::gemm::native_rm_v2_streamed_build_spv`). `m=1` decode only, `RM=2`
    /// fixed (all current variant builds). Dispatched through [`Self::linear_native_routed_at`]
    /// when a GEMV variant is configured.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_rm_v2_at(
        &self,
        variant: &str,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_native_rm_v2_at", in_f);
        self.label_gemv("gemv_rm_v2_streamed", 1, in_f, out_f);
        let (name, spv) = crate::gemm::native_rm_v2_streamed_build_spv(variant, dtype, false)
            .expect("native rm_v2 streamed spv");
        let k = self.be.kernel(name, spv, 3, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes()); // rows: rm_v2 serves m=1 decode only
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        if bda_gemv_needs_chunk(dtype, in_f, out_f, w_base, self.chunk_caps()) {
            self.math(om::F32_LINEAR);
            self.dispatch_gemv_chunked(
                k,
                dtype,
                arena_addr,
                w_base,
                x,
                None,
                y,
                1,
                in_f,
                out_f,
                push,
                |n| n.div_ceil(2),
            );
            return;
        }
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(y)],
            1,
            &push,
            (out_f as u32).div_ceil(2),
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv`] (slice A2 build-variant: see
    /// `crate::gemm::native_mmv_spv`). Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a
    /// small FILLER (`qa`) since the arena is never bound as a descriptor. The adapter's
    /// `quant_linear` dispatches it (the opt-in m=1 int8 decode GEMV) for resident and streamed
    /// weights alike.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_mmv_at", in_f);
        self.label_gemv("mmv_streamed", 1, in_f, out_f);
        let (name, spv) =
            crate::gemm::native_mmv_spv(dtype, false).expect("native mmv streamed spv");
        let k = self.be.kernel(name, spv, 5, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qa),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(y),
            ],
            1,
            &push,
            (out_f as u32).div_ceil(2),
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv_mrow`] (slice A2 build-variant: see
    /// `crate::gemm::native_mmv_mrow_variant_spv`). Mirrors the resident dispatcher's
    /// o4/m4/m16 routing EXACTLY (same env escapes) so a parity test comparing the two at the same
    /// shape lands on the same layout variant. `residual`: fused `y = residual + x·Wᵀ`, same
    /// legality rule as the resident dispatcher (`rows == 1` only — asserted; never legal at the
    /// `rows > 8` m16 tier). Binding count grows 5→6 when `Some`, same shape as
    /// [`Self::linear_mmv_mrow`]'s res arm — the arena address still rides the FILLER'd binding 0,
    /// residual inserted right before the trailing `y` write.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!((1..=16).contains(&rows));
        debug_assert!(
            residual.is_none() || rows == 1,
            "fused residual is decode-only (rows=1)"
        );
        assert_native_k("linear_mmv_mrow_at", in_f);
        self.label_gemv("mmvr_streamed", rows, in_f, out_f);
        if rows > 1 {
            self.be.note_linear_tier(crate::LinearTierEvent::MrowInt8);
        }
        let res = residual.is_some();
        // Callers gate on this same lookup (`mmv_mrow_variant`), so a miss is a caller bug.
        let (name, spv, outs) = mmv_mrow_variant(
            self.vk(),
            dtype,
            rows,
            in_f,
            res,
            MmvO4::of(self.be.tuning()),
        )
        .unwrap_or_else(|| {
            panic!(
                "linear_mmv_mrow_at: no int8 mrow build for {dtype:?} rows={rows} \
                     in_f={in_f} residual={res} under the mmv_o4/mmv_m4 knobs"
            )
        });
        let groups = (out_f as u32).div_ceil(outs);
        let nbind = if res { 6 } else { 5 };
        let k = self.be.kernel(name, spv, nbind, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let mut bufs = vec![
            Self::vkb(qa),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
        ];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(y));
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(k, &bufs, 1, &push, groups);
    }

    /// 1-warp (32-lane) int8 dp4a `Q2_0` / `PQ2_0` decode GEMV (`native_mmv_q2_warp.comp`):
    /// `y = x·Wᵀ`, or `y = residual + x·Wᵀ` with `residual`. Uses `mmv_mw.q2_warp` (`nr2`,
    /// `k16_nr1`, or `k16_nr2`). Requires `in_f` and `w_base` aligned to the format's block size
    /// (`64` for `Q2_0`, `128` for `PQ2_0`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let mode = self.tuning().mmv_q2_warp;
        self.linear_mmv_q2_warp_mode_at(
            dtype, arena_addr, w_base, qa, dact, residual, y, in_f, out_f, mode,
        );
    }

    /// [`Self::linear_mmv_q2_warp_at`] at an explicit [`crate::gemm::Q2WarpMode`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_mode_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        mode: crate::gemm::Q2WarpMode,
    ) {
        let outs = mode
            .outputs_per_wg()
            .expect("linear_mmv_q2_warp_mode_at: Q2WarpMode::Off cannot be dispatched");
        let (name, spv) = crate::gemm::native_mmv_q2_warp_spv(dtype, mode, residual.is_some())
            .expect("linear_mmv_q2_warp_mode_at: (dtype, mode) gated by native_mmv_q2_warp_spv");
        let align = if dtype == infr_core::DType::Pq2_0 {
            128
        } else {
            64
        };
        debug_assert!(in_f.is_multiple_of(align) && w_base.is_multiple_of(align));
        self.label_gemv(name, 1, in_f, out_f);
        // Pin `sg_pref` so decode and its multi-row MTP-verify twin always compile at the same
        // subgroup width and execute the exact same reduction tree (bit-identical row for row).
        let kern = self.be.kernel_sg(name, spv, 4, 20, self.sgp());
        let mut push = [0u8; 20];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let r = residual.unwrap_or(qa);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(r), Self::vkb(y)],
            1,
            &push,
            out_f.div_ceil(outs) as u32,
        );
    }

    /// Multi-row MTP-verify twin of [`Self::linear_mmv_q2_warp_at`]
    /// (`native_mmv_q2_warp_mrow.comp`): `y = x·Wᵀ` for `rows` input rows, MR=4 input rows per
    /// workgroup sharing each 32-element sub-block's load and unpack. Bit-identical row-for-row to
    /// [`Self::linear_mmv_q2_warp_at`] at the same `(dtype, Q2WarpMode)`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_mrow_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let mode = self.tuning().mmv_q2_warp;
        self.linear_mmv_q2_warp_mrow_mode_at(
            dtype, arena_addr, w_base, qa, dact, y, rows, in_f, out_f, mode,
        );
    }

    /// [`Self::linear_mmv_q2_warp_mrow_at`] at an explicit [`crate::gemm::Q2WarpMode`].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_q2_warp_mrow_mode_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
        mode: crate::gemm::Q2WarpMode,
    ) {
        let outs = mode
            .outputs_per_wg()
            .expect("linear_mmv_q2_warp_mrow_mode_at: Q2WarpMode::Off cannot be dispatched");
        let (name, spv) = crate::gemm::native_mmv_q2_warp_mrow_spv(dtype, mode).expect(
            "linear_mmv_q2_warp_mrow_mode_at: (dtype, mode) gated by native_mmv_q2_warp_mrow_spv",
        );
        let align = if dtype == infr_core::DType::Pq2_0 {
            128
        } else {
            64
        };
        debug_assert!(in_f.is_multiple_of(align) && w_base.is_multiple_of(align));
        self.label_gemv(name, rows, in_f, out_f);
        if rows > 1 {
            self.be.note_linear_tier(crate::LinearTierEvent::MrowInt8);
        }
        // Match `linear_mmv_q2_warp_mode_at`'s subgroup pin so verify and decode always share the
        // same subgroup width and reduction tree.
        let kern = self.be.kernel_sg(name, spv, 3, 24, self.sgp());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let tiles = out_f.div_ceil(outs) as u32;
        let groups = rows.div_ceil(4) as u32;
        if rows > 1 {
            self.work_next(
                crate::work::Family::Gemv,
                crate::work::gemm_flops(rows, in_f, out_f),
                crate::work::Split::WideGrid,
            );
        }
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            kern,
            &[Self::vkb(qa), Self::vkb(dact), Self::vkb(y)],
            1,
            &push,
            tiles * groups,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv_mw`] (slice A2 build-variant: see
    /// `crate::gemm::native_mmv_mw_spv`). `residual`: fused `y = residual + x·Wᵀ`,
    /// same convention as the resident fn — the `_res_streamed` SPV already exists in the build
    /// table (see `native_mmv_mw_spv`'s `res` column), this wrapper just wasn't
    /// exposing it until the resident-BDA routing fork in [`Self::linear_mmv_mw`] needed it (a
    /// non-unified-mmv-row1 GPU can reach the fused-add peephole on a wave32-native device with a
    /// resident-BDA weight).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mw_at(
        &self,
        dtype: infr_core::DType,
        warps: u32,
        arena_addr: u64,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_mmv_mw_at", in_f);
        self.label_gemv("mmv_mw_streamed", 1, in_f, out_f);
        let res = residual.is_some();
        let (name, spv) = crate::gemm::native_mmv_mw_spv(dtype, res, warps, self.sg16())
            .expect("native mmv_mw streamed spv");
        let nbind = if res { 6 } else { 5 };
        let k = self.be.kernel_sg(name, spv, nbind, 24, self.sgp());
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let mut bufs = vec![
            Self::vkb(qa),
            Self::vkb(qa),
            Self::vkb(dact),
            Self::vkb(sact),
        ];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(y));
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(warps));
    }

    /// Multi-row int8 dp4a GEMV (`1 <= rows <= 16`): [`Self::linear_native_mrow`]'s shape with
    /// `native_mmv.comp`'s integer-dot math — the weight sub-block is unpacked once into packed
    /// int8 words and dp4a'd against every row's pre-quantized activation block (`qa`/`dact`/
    /// `sact` from [`Self::quant_q8`] over `rows` rows). NUM_ROWS=2 outputs per workgroup
    /// (grid = ceil(out_f/2)). Caller gates on `crate::gemm::native_mmv_mrow_kernel_name`.
    ///
    /// `rows == 1` is not a special case: it is THE m=1 decode kernel now (see
    /// `native_mmv_mrow.comp`'s header). A row's math depends only on its own `qa`/`dact`/`sact`
    /// slice and is bit-identical whether `rows` is 1 or 16 — same threads, same sub-block
    /// striding, same accumulation order, same subgroupAdd width — which is exactly the guarantee
    /// `mmv_row1_bit_identical` proves and MTP token-identity needs. `residual`: fused
    /// `y = residual + x·Wᵀ` (only legal at `rows == 1`, the decode Linear+Add fusion — asserted)
    /// or `None` for the plain `y = x·Wᵀ` write used at every `rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!((1..=16).contains(&rows));
        debug_assert!(
            residual.is_none() || rows == 1,
            "fused residual is decode-only (rows=1)"
        );
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv_mrow requires a u64 BDA device address");
        self.linear_mmv_mrow_at(
            dtype, arena_addr, w_base, qa, dact, sact, residual, y, rows, in_f, out_f,
        );
    }

    /// FUSE_QUANT variant of [`Self::linear_mmv_mrow`] — reads f32 activations directly and
    /// quantizes per 32-block inline, saving the separate `quant_q8` dispatch. Same push layout
    /// and BDA weight convention, but bindings are reduced (no qa/dact/sact buffers).
    /// Opt-in behind `mmv_mw.fuse_quant`; Q4_K/Q6_K only.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow_fuseq(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        x: &dyn Buffer, // [rows, in_f] f32 activations
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv_mrow_fuseq requires a u64 BDA device address");
        self.linear_mmv_mrow_fuseq_at(dtype, arena_addr, w_base, x, residual, y, rows, in_f, out_f);
    }

    /// [`Self::linear_mmv_mrow_fuseq`] for a weight read by 64-bit address `arena_addr` alone (a
    /// resident weight's BDA, or a streamed slot's arena base).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mrow_fuseq_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        w_base: usize,
        x: &dyn Buffer, // [rows, in_f] f32 activations
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        debug_assert!(
            (1..=4).contains(&rows),
            "FUSE_QUANT is decode-only (rows<=4)"
        );
        debug_assert!(
            residual.is_none() || rows == 1,
            "fused residual is decode-only (rows=1)"
        );
        let res = residual.is_some();
        // Callers gate on this same lookup (`mmv_mrow_fuseq_variant`), so a miss is a caller bug.
        let (name, spv, outs) =
            mmv_mrow_fuseq_variant(self.vk(), dtype, in_f, res, MmvO4::of(self.be.tuning()))
                .unwrap_or_else(|| {
                    panic!(
                        "linear_mmv_mrow_fuseq: no FUSE_QUANT build for {dtype:?} residual={res}"
                    )
                });
        let nbind: usize = if res { 3 } else { 2 };
        let k = self.be.kernel(name, spv, nbind, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let groups = (out_f as u32).div_ceil(outs);
        let mut bufs = vec![Self::vkb(x)];
        if let Some(r) = residual {
            bufs.push(Self::vkb(r));
        }
        bufs.push(Self::vkb(y));
        // FILLER: the fused kernel has only 2-3 bindings but the BDA-read weight's SSBO slot
        // (binding 0) must still be a legal descriptor. x is already at binding 0 — ok.
        self.math(om::INT8_FUSED);
        self.dispatch_wide(k, &bufs, 1, &push, groups);
    }

    /// Native-block dequant GEMV with fused residual add: `y = residual + x·Wᵀ`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_native(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_add_native requires a u64 BDA device address");
        self.linear_add_native_at(dtype, arena_addr, x, residual, y, rows, in_f, out_f);
    }

    /// `-DSTREAMED` twin of [`Self::linear_add_native`] (fused-residual native dequant GEMV).
    /// Mirrors the resident dispatcher's SG → variant → RM → plain-GEMV routing precedence EXACTLY
    /// (same heuristics, same env escapes) so a parity test comparing the two at the same shape
    /// lands on the same kernel. Same arena-by-address convention as
    /// [`Self::linear_native_at`] — binding 0 (the resident build's weight SSBO) takes a small
    /// FILLER (`x`) since the arena is never bound as a descriptor; `arena_lo`/`arena_hi` are
    /// appended LAST to the push block, after the resident `w_base` slot (always 0 — the residual
    /// native GEMV is not used for stacked experts). Reached through [`Self::linear_add_native`]
    /// for a resident weight; a streamed weight never takes the fused Linear+Add yet (adapter.rs's
    /// `execute_static` unfuses it).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_native_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_add_native_at", in_f);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        // push[12..16] = w_base, 0 (residual native GEMV is not used for stacked experts).
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let bufs = [
            Self::vkb(x),
            Self::vkb(x),
            Self::vkb(residual),
            Self::vkb(y),
        ];
        // Reassociation-tolerant subgroup route — precedence over RM, mirrors linear_add_native.
        if rows == 1 {
            if let Some(nr) = native_sg_choice(dtype, in_f, out_f, self.tuning()) {
                if let Some((name, spv)) =
                    crate::gemm::native_sg_streamed_build_spv(dtype, true, nr, self.sg16())
                {
                    let k = self.be.kernel_sg(name, spv, 4, 24, self.sgp());
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(nr));
                    return;
                }
            }
        }
        // Multi-output-row route — mirrors linear_add_native's variant-then-RM fallback.
        if rows == 1 {
            if let Some(v) = &self.tuning().gemv_variant {
                if let Some((name, spv)) =
                    crate::gemm::native_rm_v2_streamed_build_spv(v, dtype, true)
                {
                    let rm: u32 = 2;
                    let k = self.be.kernel(name, spv, 4, 24);
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(rm));
                    return;
                }
            }
            if let Some(rm) = native_rm_choice(dtype, out_f, self.tuning()) {
                if let Some((name, spv)) =
                    crate::gemm::native_rm_streamed_build_spv(dtype, true, rm)
                {
                    let k = self.be.kernel(name, spv, 4, 24);
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, (out_f as u32).div_ceil(rm));
                    return;
                }
            }
        }
        let (name, spv, math) = if dtype == infr_core::DType::Bf16 {
            let v = crate::gemm::bf16_gemv_variant(self.be.caps(), self.tuning());
            let (name, spv) = crate::gemm::native_bf16_build_spv(v, true);
            let math = if v == crate::gemm::Bf16GemvVariant::Bf16Dot {
                om::bf16_operand(infr_core::DType::Bf16)
            } else {
                om::F32_LINEAR
            };
            (name, spv, math)
        } else {
            let (name, spv) = crate::gemm::native_streamed_build_spv(dtype, true)
                .expect("native streamed GEMV res spv");
            (name, spv, om::F32_LINEAR)
        };
        let k = self.be.kernel(name, spv, 4, 24);
        self.math(math);
        self.dispatch_wide(k, &bufs, 1, &push, (rows * out_f) as u32);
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

    /// Int8 dp4a decode GEMV (m=1): `y = x·Wᵀ` with `x` pre-quantized via [`Self::quant_q8`]
    /// (qa/dact/sact). NUM_ROWS=2 — one workgroup per 2 consecutive outputs (`ceil(out_f/2)`
    /// grid), the activation block read once for both. `w_base` = element offset (fused-QKV
    /// slices). Caller gates on `crate::gemm::native_mmv_kernel_name`.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv requires a u64 BDA device address");
        self.linear_mmv_at(dtype, arena_addr, w_base, qa, dact, sact, y, in_f, out_f);
    }

    /// Int8 dp4a decode GEMV with fused residual add: `y = residual + x·Wᵀ` (see
    /// [`Self::linear_mmv`]).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_mmv(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_add_mmv requires a u64 BDA device address");
        self.linear_add_mmv_at(dtype, arena_addr, qa, dact, sact, residual, y, in_f, out_f);
    }

    /// `-DSTREAMED` twin of [`Self::linear_add_mmv`] (fused-residual int8 dp4a decode GEMV). Same
    /// arena-by-address / FILLER convention as [`Self::linear_mmv_at`] — binding 0 (the
    /// resident build's weight SSBO) takes a small FILLER (`qa`) since the arena is never bound as a
    /// descriptor; `residual` is inserted right before the trailing `y` write (6 bindings total, vs
    /// the plain arm's 5), and `arena_lo`/`arena_hi` are appended LAST to the push block. Reached
    /// through [`Self::linear_add_mmv`] for a resident weight; a streamed weight never takes the
    /// fused Linear+Add yet (adapter.rs's `execute_static` unfuses it).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add_mmv_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_add_mmv_at", in_f);
        self.label_gemv("mmv_add_streamed", 1, in_f, out_f);
        let (name, spv) =
            crate::gemm::native_mmv_spv(dtype, true).expect("native mmv res streamed spv");
        let k = self.be.kernel(name, spv, 6, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&1u32.to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        // push[12..16] = w_base, 0 (the residual GEMV never reads stacked experts).
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qa),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(residual),
                Self::vkb(y),
            ],
            1,
            &push,
            (out_f as u32).div_ceil(2),
        );
    }

    /// Multi-warp int8 dp4a decode GEMV (`native_mmv_mw.comp`, `warps` rows/block, subgroupAdd).
    /// Wave32-native GPUs only. `res` selects the fused-residual variant (extra `residual` binding).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_mw(
        &self,
        dtype: infr_core::DType,
        warps: u32,
        w: &dyn Buffer,
        w_base: usize,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        residual: Option<&dyn Buffer>,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_mmv_mw requires a u64 BDA device address");
        self.linear_mmv_mw_at(
            dtype, warps, arena_addr, w_base, qa, dact, sact, residual, y, in_f, out_f,
        );
    }

    /// `y = residual + x·Wᵀ` (fused residual add). `residual` and `y` may be the same buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_add(
        &self,
        w: &dyn Buffer,
        x: &dyn Buffer,
        residual: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_add requires a u64 BDA device address");
        self.linear_add_at(arena_addr, x, residual, y, rows, in_f, out_f);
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

    /// MLA attention (DeepSeek V2/V3 absorbed form). One workgroup per (token, head) — the dispatch
    /// below is `rows * n_head` groups — and that group's 128 lanes cooperate on the one head's
    /// math. The KV cache holds ONE row per token (key_length = kv_lora_rank + qk_rope_dim wide).
    ///
    /// The kernel's `sq`/`sv` shared arrays are fixed-size; the caller must have checked the dims
    /// against `adapter::MLA_MAX_KEY_LEN` / `adapter::MLA_MAX_KV_LORA_RANK` (the `Op::Mla` arm of
    /// `lower_op` does) — a wider latent overruns shared memory here with no diagnostic.
    #[allow(clippy::too_many_arguments)]
    pub fn mla(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        wk_b: &dyn Buffer,
        wv_b: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        q_head_dim: u32,
        kv_lora_rank: u32,
        qk_nope_dim: u32,
        qk_rope_dim: u32,
        v_head_dim: u32,
        scale: f32,
        pos: u32,
        mask_type: u32,
        window: u32,
        theta: f32,
        // The internal q_pe rope's per-pair frequencies (`qk_rope_dim/2` floats):
        // `VulkanBackend::rope_freq_table` for `theta` and `qk_rope_dim`.
        freqs: &dyn Buffer,
        cache_cap_rows: u32,
        // `AttnMask::Canvas { lo }`'s lower bound. Read by the shader on `mask_type == 2` only;
        // pass 0 for the causal and sliding-window masks, which derive their own `lo`.
        canvas_lo: u32,
        // YaRN per-pair frequency divisors for the internal q_pe rope (`qk_rope_dim/2` floats) —
        // selects the `-DFREQ_FACTORS` kernel build (a compile-time presence; the plain `mla`
        // build has no ff binding).
        freq_factors: Option<&dyn Buffer>,
        // deepseek32's additive `[rows, kv_len]` top-k score mask — selects the `-DKEY_BIAS`
        // build. Independent of `freq_factors`, hence the four kernels. Both optional reads bind
        // BEFORE `dst`, which must stay the trailing (hazard-tracked write) binding.
        key_bias: Option<&dyn Buffer>,
    ) {
        let mut push = [0u8; 60];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&q_head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&kv_lora_rank.to_ne_bytes());
        push[20..24].copy_from_slice(&qk_nope_dim.to_ne_bytes());
        push[24..28].copy_from_slice(&qk_rope_dim.to_ne_bytes());
        push[28..32].copy_from_slice(&v_head_dim.to_ne_bytes());
        push[32..36].copy_from_slice(&scale.to_ne_bytes());
        push[36..40].copy_from_slice(&pos.to_ne_bytes());
        push[40..44].copy_from_slice(&mask_type.to_ne_bytes());
        push[44..48].copy_from_slice(&window.to_ne_bytes());
        push[48..52].copy_from_slice(&theta.to_ne_bytes());
        push[52..56].copy_from_slice(&cache_cap_rows.to_ne_bytes());
        push[56..60].copy_from_slice(&canvas_lo.to_ne_bytes());
        // The optional reads bind BEFORE dst: the hazard tracker treats the trailing `n_out`
        // bindings as writes, and `dst` must be the tracked one — binding ff/kbias last would mark
        // read-only buffers as written and leave `dst` untracked (no barrier before the
        // wo-projection read → nondeterminism).
        let mut bufs = vec![
            Self::vkb(q),
            Self::vkb(k_cache),
            Self::vkb(wk_b),
            Self::vkb(wv_b),
            Self::vkb(freqs),
        ];
        bufs.extend(freq_factors.map(Self::vkb));
        bufs.extend(key_bias.map(Self::vkb));
        bufs.push(Self::vkb(dst));
        let sg = crate::gemm::mla_sg_tier(self.be.tuning(), self.be.caps());
        let (name, spv) = crate::gemm::mla_kernel(sg, freq_factors.is_some(), key_bias.is_some());
        // The `-DMLA_SG` builds read `gl_SubgroupID` and index a `MLA_NSG`-wide shared array, both
        // sized from the pinned width — so they go through `kernel_sg`, which sets
        // `requiredSubgroupSize` AND `REQUIRE_FULL_SUBGROUPS`. The scalar builds need neither and
        // keep the unpinned pipeline they have always had.
        let k = if sg {
            self.be
                .kernel_sg(name, spv, bufs.len(), 60, crate::gemm::MLA_SG_WIDTH)
        } else {
            self.be.kernel(name, spv, bufs.len(), 60)
        };
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(k, &bufs, 1, &push, rows * n_head);
    }

    /// Expand `Op::LightningIndexer`'s `[rows, top_k]` key indices into the additive `[rows,
    /// kv_len]` f32 score mask `Recorder::mla`'s `key_bias` adds (`topk_mask.comp`,
    /// `Op::TopkMask`): one workgroup per query row, `-inf` fill then a scatter of `0.0`.
    pub fn topk_mask(
        &self,
        idx: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        top_k: u32,
    ) {
        let k = self
            .be
            .kernel("topk_mask", crate::gemm::topk_mask_spv(), 2, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&top_k.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(idx), Self::vkb(dst)], 1, &push, rows);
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

    /// DeepSeek V3.2 lightning indexer (`lightning_indexer.comp`, `Op::LightningIndexer`): scores
    /// every cached key against the row's indexer heads and writes the top-`top_k` key indices.
    /// One workgroup per query row — the dispatch below is `rows` groups, and each group's 256
    /// lanes split the KEY axis.
    ///
    /// `scores` is caller-provided scratch of at least `rows * kv_len` f32s; the kernel fills it
    /// (phase 1) and reads it back (phase 2), so it must not alias anything else live. It is
    /// counted as a written binding alongside `dst` so the hazard tracker barriers it.
    #[allow(clippy::too_many_arguments)]
    pub fn lightning_indexer(
        &self,
        q: &dyn Buffer,
        k_cache: &dyn Buffer,
        w: &dyn Buffer,
        scores: &dyn Buffer,
        dst: &dyn Buffer,
        rows: u32,
        kv_len: u32,
        n_head: u32,
        head_dim: u32,
        top_k: u32,
        scale: f32,
        pos: u32,
        block_ratio: u32,
    ) {
        let k = self.be.kernel(
            "lightning_indexer",
            crate::gemm::lightning_indexer_spv(),
            5,
            32,
        );
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&rows.to_ne_bytes());
        push[4..8].copy_from_slice(&kv_len.to_ne_bytes());
        push[8..12].copy_from_slice(&n_head.to_ne_bytes());
        push[12..16].copy_from_slice(&head_dim.to_ne_bytes());
        push[16..20].copy_from_slice(&top_k.to_ne_bytes());
        push[20..24].copy_from_slice(&scale.to_ne_bytes());
        push[24..28].copy_from_slice(&pos.to_ne_bytes());
        push[28..32].copy_from_slice(&block_ratio.to_ne_bytes());
        self.neutral();
        self.dispatch_wide(
            k,
            &[
                Self::vkb(q),
                Self::vkb(k_cache),
                Self::vkb(w),
                Self::vkb(scores),
                Self::vkb(dst),
            ],
            2, // scores + dst are both written
            &push,
            rows,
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

    /// Cached attention: q `[q_len,nh,hd]` (abs positions `pos_offset..`) over the K/V cache
    /// `[kv_len,nkv,hd]`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        // Sliding-window attention: a query at abs pos `p` attends only keys `j > p - window`.
        // `0` = full causal (llama/qwen3 + gemma full-attention layers).
        window: usize,
        // QK scale: `> 0` overrides the default 1/√hd (gemma4 passes 1.0). `0.0` = default.
        scale: f32,
        // Per-side planar Q8_0 KV read (K and V independent). `cap` = total cache elements (planar
        // scales base), unused when both are f16.
        k_q8: bool,
        v_q8: bool,
        cap: usize,
    ) {
        let (name, spv) = match (k_q8, v_q8) {
            (false, false) => ("attn_kv", crate::gemm::attn_kv_spv()),
            (true, false) => ("attn_kv_kq8", crate::gemm::attn_kv_kq8_spv()),
            (false, true) => ("attn_kv_vq8", crate::gemm::attn_kv_vq8_spv()),
            (true, true) => ("attn_kv_q8", crate::gemm::attn_kv_q8_spv()),
        };
        let kern = self.be.kernel(name, spv, 4, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(o)],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv`] plus per-head ATTENTION SINKS (`attn_kv.comp`'s -DSINKS build,
    /// `Op::Attention::sinks`): `sinks[nh]` f32 binds at slot 3 (output last at 4), and each head's
    /// sink logit joins the softmax max and denominator without contributing a value row.
    ///
    /// f16 KV, bound, static — no Q8/BDA/params twins, so the adapter must have already refused
    /// those shapes. Doing it that way (rather than adding SINKS to every tier) keeps the sinks
    /// arithmetic in ONE kernel; deepseek4's wiring slice can widen it if the perf demands.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_sinks(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        sinks: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let kern = self
            .be
            .kernel("attn_kv_sinks", crate::gemm::attn_kv_sinks_spv(), 5, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            // `o` LAST: the trailing `n_out` bindings are the hazard-tracked writes, so the sinks
            // weight must bind before it (same rule as `rope_ff`'s divisors and `mla_bias`).
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(sinks),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv`] plus an additive per-(row, key) score BIAS (`attn_kv.comp`'s
    /// -DBIAS build, `Op::Attention::key_bias`): `bias[q_len, kv_len]` f32 binds at slot 3 (output
    /// last at 4), added to each key's scaled score before the softmax max — deepseek4 CSA's top-k
    /// mask. Same f16-KV-only, static, bound restriction as [`Self::attn_kv_sinks`].
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_bias(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        bias: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let kern = self
            .be
            .kernel("attn_kv_bias", crate::gemm::attn_kv_bias_spv(), 5, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(bias),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv_sinks`] plus [`Self::attn_kv_bias`]'s score bias, both at once
    /// (`attn_kv.comp`'s `-DSINKS -DBIAS` build) — DeepSeek V4's CSA layers, which carry
    /// `attn_sinks` AND the lightning indexer's top-k mask on the SAME attention. `sinks[nh]` binds
    /// at slot 3, `bias[q_len, kv_len]` at slot 4, output last at 5.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_sinks_bias(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        sinks: &dyn Buffer,
        bias: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let kern = self.be.kernel(
            "attn_kv_sinks_bias",
            crate::gemm::attn_kv_sinks_bias_spv(),
            6,
            36,
        );
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(sinks),
                Self::vkb(bias),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// [`Self::attn_kv`] plus DeepSeek V4's COMPRESSED key segment (`attn_kv.comp`'s
    /// `-DCOMP` builds, `Op::Attention::comp`): `comp[comp_len, nkv*hd]` f16 is attended after the
    /// raw keys in the same online softmax, block `j` visible to the row at `p` iff
    /// `j < (p + 1) / comp_ratio`, and serves as its own values. `sinks[nh]` (optional) binds at
    /// slot 3, then `comp`, then the optional `comp_bias[q_len, comp_len]` f32, output last.
    ///
    /// Same f16-KV-only, static, bound restriction as [`Self::attn_kv_sinks`]; the raw-side
    /// bias of [`Self::attn_kv_bias`] has no `-DCOMP` twin.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_comp(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        sinks: Option<&dyn Buffer>,
        comp: &dyn Buffer,
        comp_bias: Option<&dyn Buffer>,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        cap: usize,
        comp_len: u32,
        comp_ratio: u32,
    ) {
        let (name, spv) = match (sinks.is_some(), comp_bias.is_some()) {
            (false, false) => ("attn_kv_comp", crate::gemm::attn_kv_comp_spv()),
            (false, true) => ("attn_kv_comp_bias", crate::gemm::attn_kv_comp_bias_spv()),
            (true, false) => ("attn_kv_comp_sinks", crate::gemm::attn_kv_comp_sinks_spv()),
            (true, true) => (
                "attn_kv_comp_sinks_bias",
                crate::gemm::attn_kv_comp_sinks_bias_spv(),
            ),
        };
        let mut bufs = vec![Self::vkb(q), Self::vkb(kc), Self::vkb(vc)];
        bufs.extend(sinks.map(Self::vkb));
        bufs.push(Self::vkb(comp));
        bufs.extend(comp_bias.map(Self::vkb));
        // `o` LAST: the trailing binding is the hazard-tracked write.
        bufs.push(Self::vkb(o));
        let kern = self.be.kernel(name, spv, bufs.len(), 44);
        let mut push = [0u8; 44];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&comp_len.to_ne_bytes());
        push[40..44].copy_from_slice(&comp_ratio.to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(kern, &bufs, 1, &push, (q_len * nh) as u32);
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv`] (#74 slice 1): reads the K/V cache by 64-bit device
    /// address (`k_addr`/`v_addr`, kv_addr.glsl) instead of the bound SSBOs at slots 1/2. Bit-
    /// identical to the bound build (proven by kv_addr_parity.rs); production forks here from
    /// adapter.rs when both KV buffers report a `device_addr` (attn_kv stays dual-arm: the
    /// quantized-KV-prefill scalar read off the Activations dequant scratch has none → bound). Push
    /// grows by k_lo/k_hi/v_lo/v_hi (uvec2 splits, avoiding 8-byte push alignment).
    ///
    /// `kc`/`vc` are still bound at slots 1/2 as INERT descriptors the shader never reads — solely so
    /// `Recorder::sync`'s hazard tracker still sees the KV read and orders it after the store kernel's
    /// write (a BDA pointer read is invisible to that descriptor-based tracker — the dropped-barrier
    /// class fixed for the MoE pager in 843a759). `k_addr`/`v_addr` need not equal
    /// `kc`/`vc`.device_addr(): the parity test parks the SAME cache behind a non-zero prefix and
    /// passes base+prefix, while binding the prefixed buffer for the hazard edge.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
    ) {
        let (name, spv) = match (k_q8, v_q8) {
            (false, false) => ("attn_kv_bda", crate::gemm::attn_kv_bda_spv()),
            (true, false) => ("attn_kv_kq8_bda", crate::gemm::attn_kv_kq8_bda_spv()),
            (false, true) => ("attn_kv_vq8_bda", crate::gemm::attn_kv_vq8_bda_spv()),
            (true, true) => ("attn_kv_q8_bda", crate::gemm::attn_kv_q8_bda_spv()),
        };
        // n_buf stays 4 (q, K, V, o): slots 1/2 keep the KV binds the -DKV_BDA shader ignores — see
        // the doc above (hazard-tracking only), mirroring the weight side's linear_f16 filler bind.
        let kern = self.be.kernel(name, spv, 4, 52);
        let mut push = [0u8; 52];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        push[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(o)],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// Non-FA prefill attention: clean coopmat QK → row softmax → coopmat PV (ollama's approach).
    /// `q`=\[mpad,nh,hd\] f16, `kc`/`vc`=\[kv_len,nkv,hd\] f16, `attn`=\[mpad,nh*hd\] f32 out, `s`=
    /// \[nh,mpad,kv_pad\] f32 scratch (mpad=ceil(n/64)*64, kv_pad=ceil(kv_len/256)*256; the
    /// softmax overwrites each row's scores with its f16 P), or f16 under `f16_scores` (half the
    /// scratch, f16 scores as the tier stored them before the f32 ones). `pos_offset` is the
    /// absolute position of query row 0 (for causal masking).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_nonfa(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        s: &dyn Buffer,
        pv_part: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale: f32,
        f16_scores: bool,
    ) {
        let mpad = (n.div_ceil(64) * 64) as u32;
        // kv padded to NONFA_KV_TILE; extra cols are masked in softmax (and their V is not read by
        // attn_pv). Still %64 so the 4-warp fallback + softmax + attn_pv are unaffected.
        let kv_pad = (kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE) as u32;
        // attn_qk loads every K row up to kv_pad unguarded (softmax masks the scores past kv_len);
        // past the buffer that is undefined. attn_pv reads no V row at or past kv_len.
        let kv_bytes = kv_pad as usize * nkv * hd * 2;
        debug_assert!(
            kc.len_bytes() >= kv_bytes,
            "attention_prefill_nonfa: K ({} B) must cover the {kv_pad}-row padded read \
             ({kv_bytes} B)",
            kc.len_bytes(),
        );
        // The kernels write every score of the padded [nh, mpad, kv_pad] tile, and index P as f16
        // elements (`p_mul` per score slot) in 32 bits.
        let score_size = if f16_scores { 2 } else { 4 };
        let p_mul = score_size as u32 / 2;
        let score_bytes = nh * mpad as usize * kv_pad as usize * score_size;
        assert!(
            s.len_bytes() >= score_bytes,
            "attention_prefill_nonfa: the scores scratch ({} B) must hold the {score_bytes}-byte \
             padded tile",
            s.len_bytes(),
        );
        assert!(
            u32::try_from(score_bytes / 2).is_ok(),
            "attention_prefill_nonfa: the f16 P index of a {score_bytes}-byte tile overflows 32 bits",
        );
        let hdu = hd as u32;
        // scale override: >0 uses the caller's value (gemma4 = 1.0, QK-norm controls magnitude);
        // 0 keeps the default 1/√hd (qwen3, gemma3).
        let scale = if scale > 0.0 {
            scale
        } else {
            1.0f32 / (hd as f32).sqrt()
        };

        // stage 1: S = scale·Q·Kᵀ. 8-warp/256-thread warptile (BN=256, matches ollama's mul_mm)
        // unless `attn_nonfa.qk_warp` = false forces the 4-warp/2×2 attn_qk.
        let qk_warp = nonfa_qk_warp(self.be.tuning());
        let (qk_name, qk_spv, qk_bn) = match (qk_warp, f16_scores) {
            (true, false) => ("attn_qk_warp", crate::gemm::attn_qk_warp_spv(), 256u32),
            (true, true) => (
                "attn_qk_warp_s16",
                crate::gemm::attn_qk_warp_s16_spv(),
                256u32,
            ),
            (false, false) => ("attn_qk", crate::gemm::attn_qk_spv(), 64u32),
            (false, true) => ("attn_qk_s16", crate::gemm::attn_qk_s16_spv(), 64u32),
        };
        let three_pass = if f16_scores {
            om::ATTN_THREE_PASS_S16
        } else {
            om::ATTN_THREE_PASS
        };
        let kqk = self.be.kernel_sg(qk_name, qk_spv, 3, 24, 32);
        let mut p = [0u8; 24];
        p[0..4].copy_from_slice(&mpad.to_ne_bytes());
        p[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        p[8..12].copy_from_slice(&hdu.to_ne_bytes());
        p[12..16].copy_from_slice(&(nh as u32).to_ne_bytes());
        p[16..20].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p[20..24].copy_from_slice(&scale.to_ne_bytes());
        let qk_tiles = (mpad / 64) * (kv_pad / qk_bn);
        self.math(three_pass);
        self.dispatch3(
            kqk,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(s)],
            1,
            &p,
            qk_tiles,
            1,
            nh as u32,
        );

        // stage 2: row softmax (causal + optional sliding window), scores S → f16 P, in place
        let ksm = if f16_scores {
            self.be.kernel(
                "attn_softmax_s16",
                crate::gemm::attn_softmax_s16_spv(),
                1,
                20,
            )
        } else {
            self.be
                .kernel("attn_softmax", crate::gemm::attn_softmax_spv(), 2, 20)
        };
        let sm_buffers = [Self::vkb(s), Self::vkb(s)];
        let mut ps = [0u8; 20];
        ps[0..4].copy_from_slice(&mpad.to_ne_bytes());
        ps[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        ps[8..12].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        ps[12..16].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        ps[16..20].copy_from_slice(&(window as u32).to_ne_bytes());
        self.rounds(Rounds::ProbsF16);
        self.dispatch3(
            ksm,
            &sm_buffers[..if f16_scores { 1 } else { 2 }],
            1,
            &ps,
            mpad,
            1,
            nh as u32,
        );

        // stage 3: O = P·V  (one coopmat GEMM per head). Split-K when under-occupied: at high ctx
        // mpad is small so the base workgroup count ((mpad/64)*(hd/64)*nh) is far below the GPU's
        // capacity while each grinds a huge kv reduction → split the kv dim across gl_WorkGroupID.y
        // into partials, then sum them.
        let pv_base_wg = (mpad / 64) * (hdu / 64) * nh as u32;
        // The `attn_pv.*` tuning parameters: a fixed count (`attn_pv.splits`, never 0 here — 0
        // selects the policy), else the adaptive policy.
        let n_splits = self.be.tuning().pv.count(pv_base_wg, kv_pad);
        let ksplit = kv_pad.div_ceil(n_splits).div_ceil(32) * 32;
        // 8-warp/256-thread PV warptile (BN=128=hd, matches ollama's mul_mm) when hd%128; else the
        // 4-warp/2×2 attn_pv (also handles hd<128, e.g. hd=64). `attn_nonfa.pv_warp` = false
        // forces the 4-warp.
        let pv_warp = nonfa_pv_warp(self.be.tuning(), hdu);
        let (pv_name, pv_spv, pv_bn) = if pv_warp {
            ("attn_pv_warp", crate::gemm::attn_pv_warp_spv(), 128u32)
        } else {
            ("attn_pv", crate::gemm::attn_pv_spv(), 64u32)
        };
        // attn_pv{,_warp}.comp derive `tilesN = hd/BN` as a comment-only precondition: hd<BN
        // div-by-zeros, a non-multiple hd truncates and never covers the top dims. All shipped head
        // dims are BN-multiples (64/128/256), so this never fires — it pins the invariant at dispatch.
        debug_assert!(
            hdu.is_multiple_of(pv_bn),
            "attn_pv: hd ({hdu}) must be a multiple of BN ({pv_bn}); tilesN=hd/BN would truncate dims / div-by-zero"
        );
        let kpv = self.be.kernel_sg(pv_name, pv_spv, 3, 44, 32);
        let mut pp = [0u8; 44];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&kv_pad.to_ne_bytes());
        pp[8..12].copy_from_slice(&hdu.to_ne_bytes());
        pp[12..16].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&n_splits.to_ne_bytes());
        pp[24..28].copy_from_slice(&ksplit.to_ne_bytes());
        pp[28..32].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[32..36].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[36..40].copy_from_slice(&(window as u32).to_ne_bytes());
        pp[40..44].copy_from_slice(&p_mul.to_ne_bytes());
        let pv_tiles = (mpad / 64) * (hdu / pv_bn);
        let pv_out = if n_splits == 1 { attn } else { pv_part };
        self.math(three_pass);
        self.dispatch3(
            kpv,
            &[Self::vkb(s), Self::vkb(vc), Self::vkb(pv_out)],
            1,
            &pp,
            pv_tiles,
            n_splits,
            nh as u32,
        );
        if n_splits > 1 {
            // sum the per-split partials → attn
            let total = mpad * nh as u32 * hdu;
            let kr = self
                .be
                .kernel("attn_pv_reduce", crate::gemm::attn_pv_reduce_spv(), 2, 8);
            let mut pr = [0u8; 8];
            pr[0..4].copy_from_slice(&total.to_ne_bytes());
            pr[4..8].copy_from_slice(&n_splits.to_ne_bytes());
            self.neutral();
            self.dispatch_wide(
                kr,
                &[Self::vkb(pv_part), Self::vkb(attn)],
                1,
                &pr,
                total.div_ceil(256),
            );
        }
    }

    /// Flash-attention prefill: fused QK→softmax→PV, no materialized S buffer. `q`=\[mpad,nh,hd\] f16,
    /// `kc`/`vc`=\[kv_len,nkv,hd\] f16, `attn`=\[mpad,nh*hd\] f32 out. `pos_offset` = abs position of row
    /// 0 (causal). Split-K over kv for occupancy at high ctx (few q tiles): each (q-tile, head, split)
    /// emits an online-softmax partial into `po`/`pm`/`pl`, merged by attn_flash_combine. Scratch
    /// (caller, sized for ≤8 splits): `po` = 8·mpad·nh·hd f32, `pm`/`pl` = 8·mpad·nh f32. n_splits==1
    /// → single fused kernel writing `attn` directly (no scratch touched).
    ///
    /// `stage` (Levers 2 & 5): `Off` = the default (direct coopMatLoad from bound descriptor, f16
    /// `kc`/`vc`). `Dequant(dt)` (Lever 2) decodes the QUANTIZED GGUF block cache (dt) to f16 in the
    /// QK/PV stage — the caller passes the cache directly and skips the dequant_kv_f16 prepass; on the
    /// warp-eligible hd==128 geometry it uses the register-tiled `attn_flash_warp_deq_*` build (keeps
    /// the fast kernel), else the `attn_flash_partial` staged build. `Stage` (Lever 5, f16) has builds
    /// only for `attn_flash_partial`, so it alone forces the split-K partial+combine path (no fused
    /// `attn_flash`, no `attn_flash_warp`). Both staged modes still use partial+combine at n_splits==1.
    ///
    /// `attn_flash.gqa_fold` sends eligible small-m GQA calls (bound `Off` path at hd 128 with
    /// warp enabled, where `flash_fold_plan` activates) to the folded `attn_flash_own` build
    /// (`attn_flash_own_fold{,_bm32,_bm16}`), taking precedence over `attn_flash.sg_rows` and
    /// `attn_flash.row_own` while keeping unfolded prefill on those builds. Scratch must be sized
    /// for the resolved split count (up to `attn_flash.fold_max_splits` when folded, else
    /// `ATTN_PREFILL_MAX_SPLITS`).
    ///
    /// `attn_flash.coopmat2` (with `caps.coopmat2` and the f16 coopmat tier) sends the bound `Off`
    /// path at hd 128 with the warp kernel enabled to `attn_flash_cm2` (64 rows a workgroup,
    /// in-fragment softmax), taking precedence over `attn_flash.gqa_fold`, `attn_flash.sg_rows` and
    /// `attn_flash.row_own`.
    ///
    /// `attn_flash.sg_rows` sends the bound `Off` path at hd 128 with the warp kernel enabled to
    /// `attn_flash_sg` (64 rows a workgroup, each subgroup owning 16, bit-identical to
    /// `attn_flash_warp{,_bm32}` and `attn_flash_own`), taking precedence over `attn_flash.row_own`
    /// and `attn_flash_warp`; every other path (another head dim, `kv_addr`, `Stage`, `Dequant`,
    /// `attn_flash.warp = false`) keeps the build it takes
    /// with the parameter off.
    ///
    /// `scale` multiplies the raw Q·K score; `0.0` takes the kernel's own `1/√hd`, the arithmetic
    /// every caller before the parameter ran (the convention of the other attention kernels'
    /// `scale` push constant).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_flash(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        stage: FlashStage,
        // #74 slice 4 resurrection: Some((k_addr, v_addr)) → read the KV cache by 64-bit device address
        // (kv_addr.glsl coopMatLoad base) via the `_bda` builds, opt-in (`attn_flash.kv_bda`) from
        // the adapter. None → bound descriptors, EXACTLY as before. Only honored on the split-K Off
        // path (partial/warp) — the fused single-kernel `attn_flash` and the Stage/Dequant
        // experimental builds have no BDA arm, so they stay bound even when this is Some. kc/vc are
        // ALWAYS bound (inert under BDA) so Recorder::sync keeps the KV store→read hazard edge.
        kv_addr: Option<(u64, u64)>,
        scale: f32,
    ) {
        let mpad = (n.div_ceil(64) * 64) as u32;
        // The `Off` builds load whole K tiles straight from the bound buffer with no kv_len guard
        // (their V tiles past kv_len are staged as zeros, attn_flash_vtile.glsl; the staged builds
        // guard both), so K must cover the padded rows.
        if matches!(stage, FlashStage::Off) {
            let kv_bytes = kv_len.div_ceil(FLASH_KV_TILE) * FLASH_KV_TILE * nkv * hd * 2;
            debug_assert!(
                kc.len_bytes() >= kv_bytes,
                "attention_prefill_flash: K ({} B) must cover the tile-padded read ({kv_bytes} B)",
                kc.len_bytes(),
            );
        }
        let base_wg = (mpad / 64) * nh as u32;
        // `attn_flash.splits`, else the `attn_flash.*` policy.
        let unfolded_splits = self.be.tuning().flash.count(base_wg, kv_len as u32);
        // hd=128 → register-blocked partial (always via partial+combine). Other hd → the
        // 4-subgroup path: single fused kernel for n_splits==1, else the scalar partial.
        //
        // The warp partial's shared scratch is bm*972 B (Ss+Ps+Os+mrow/lrow/corr and the masked
        // V tiles, BN=64/HD=128): bm=64 → 62208 B (needs 64 KB, e.g. RADV); bm=32 → 31104 B (fits
        // NVIDIA 48 KB / MoltenVK 32 KB). A full tile takes bm=64 when the device's
        // maxComputeSharedMemorySize allows it, unless `attn_flash.force_bm32` holds it to bm=32;
        // anything else takes bm=32, with no check that it fits (the `-DSTAGE` bm=32 builds need
        // 33152 B: docs/backlog.md B-FLASH-STAGE-32K).
        // `attn_flash.force_bm32` forces the small (31104 B) tile even on a 64 KB device: a tuning
        // row sets it where the small tile is the faster one (bit-identical output), and a test
        // pins it so the bm=32 shaders run on any GPU.
        let force_bm32 = self.be.tuning().flash_force_bm32;
        // `attn_flash.warp = false` routes to the non-warp partial. Both
        // warp and non-warp paths have a bm=32 build (at most 31104 B) that fits sub-64 KB
        // devices, so the knob is honored everywhere — no longer forced back to warp on NVIDIA /
        // MoltenVK.
        // Dequant-in-flash (Lever 2) now has a WARP build (attn_flash_warp_deq_*), so `Dequant` also
        // keeps the fast register-tiled warp path here — it no longer forfeits warp to the ~2x-slower
        // `attn_flash_partial` (kv-decode-perf-levers). `Stage` (Lever 5, f16) still has builds only
        // for the split-K `attn_flash_partial`, so it alone forces that path (no fused `attn_flash`).
        let warp = matches!(stage, FlashStage::Off | FlashStage::Dequant(_))
            && hd == 128
            && flash_warp_on(self.be.tuning());
        let bound_off_warp = warp && matches!(stage, FlashStage::Off) && kv_addr.is_none();
        // The dequant builds decode the quantized cache and stage K and V as f16.
        let kv = om::kv_inline(match stage {
            FlashStage::Dequant(dt) => Some(dt),
            _ => None,
        });
        // `attn_flash.coopmat2`: the bound f16 warp path takes the VK_NV_cooperative_matrix2
        // build (64 rows a workgroup, clamped K/V loads), ahead of the fold, `sg_rows` and
        // `row_own`; every other path keeps its build.
        let cm2 =
            bound_off_warp && crate::gemm::flash_coopmat2_ok(self.be.caps(), self.be.tuning());
        // Plan 27 S1: `attn_flash.row_own` takes the accumulator-O build, which has no BDA twin —
        // an address-read KV cache keeps the shared-O `_bda` build.
        let row_own = bound_off_warp && !cm2 && self.be.tuning().flash_row_own;
        // Plan 27 S5: the GQA fold picks its own tile (the build the folded rows fill) and split
        // count (raised to refill the grid the fold shrank). When it activates it takes precedence
        // over `attn_flash.sg_rows` and `attn_flash.row_own`; unfolded calls keep their own route.
        let fold = if bound_off_warp && !cm2 {
            flash_fold_plan(
                self.be.tuning(),
                self.be.max_shared_memory_bytes(),
                self.be.caps().compute_units,
                n,
                nh,
                nkv,
                kv_len,
            )
        } else {
            None
        };
        let n_splits = fold.map_or(unfolded_splits, |(_, splits)| splits);
        // Partial tiles (rows < 64, the small-m deep-kv tier) take BM=32 (or BM=16 for row_own at
        // n <= 16): less padded-row waste and less shared scratch. Full tiles (rows >= 64) keep
        // the device-based pick — BM=64 wins there when shared fits.
        let bm = match fold {
            Some((bm, _)) => bm,
            None if cm2 => 64,
            None => flash_bm(self.be.max_shared_memory_bytes(), n, force_bm32, row_own),
        };
        // Each workgroup covers `bm` query rows → mpad/bm×nh groups (mpad is 64-aligned → /16, /32
        // exact). Folded, a workgroup covers bm/g tokens of one KV head: ceil(rows/(bm/g))×nkv
        // groups, so the padding tokens do not dispatch.
        let tile_wg = match fold {
            Some((bm, _)) => (n as u32).div_ceil(bm / (nh / nkv) as u32) * nkv as u32,
            None => (mpad / bm) * nh as u32,
        };
        if n_splits == 1 && !warp && matches!(stage, FlashStage::Off) {
            let (fname, fspv): (&'static str, &[u32]) = if bm == 32 {
                ("attn_flash_bm32", crate::gemm::attn_flash_bm32_spv())
            } else {
                ("attn_flash", crate::gemm::attn_flash_spv())
            };
            let k = self.be.kernel_sg(fname, fspv, 4, 28, 32);
            let mut p = [0u8; 28];
            p[0..4].copy_from_slice(&mpad.to_ne_bytes());
            p[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
            p[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
            p[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
            p[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
            p[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
            p[24..28].copy_from_slice(&scale.to_ne_bytes());
            self.math(om::attn_flash(kv, kv));
            self.dispatch(
                k,
                &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
                1,
                &p,
                tile_wg,
            );
            return;
        }
        // split-K partials
        debug_assert!(
            po.len_bytes() >= n_splits as usize * mpad as usize * nh * hd * 4
                && pm.len_bytes() >= n_splits as usize * mpad as usize * nh * 4
                && pl.len_bytes() >= n_splits as usize * mpad as usize * nh * 4,
            "attention_prefill_flash: partials scratch too small for {n_splits} splits \
             (po={} B, pm={} B, pl={} B)",
            po.len_bytes(),
            pm.len_bytes(),
            pl.len_bytes(),
        );
        let ksplit = (kv_len as u32).div_ceil(n_splits).div_ceil(64) * 64;
        // BDA is only wired for the Off (f16) split-K path — the Stage/Dequant experimental builds have
        // no `_bda` twin (a separate, mutually-exclusive flag family). So opt into BDA only when Off.
        let bda = kv_addr.is_some() && matches!(stage, FlashStage::Off);
        // hd=128 → register-blocked warp partial; else the 4-subgroup partial. Each picks its
        // bm-sized shared build (at most bm*972 B, FLASH_SHARED_PER_ROW) and covers tile_wg groups.
        // `attn_flash.sg_rows`: the bound f16 warp path takes the build whose subgroups each own
        // 16 rows, 64 rows a workgroup whatever the tile pick (bit-identical to either tile),
        // taking precedence over `attn_flash.row_own` and `attn_flash_warp` — except when
        // `attn_flash.gqa_fold` activates for a small-m GQA call, which takes the folded build.
        let sg_rows = fold.is_none()
            && !cm2
            && warp
            && !bda
            && matches!(stage, FlashStage::Off)
            && self.be.tuning().flash_sg_rows;
        let tile_wg = if sg_rows {
            (mpad / 64) * nh as u32
        } else {
            tile_wg
        };
        let (pname, pspv): (&'static str, &[u32]) = match stage {
            FlashStage::Off if fold.is_some() => {
                crate::gemm::attn_flash_own_fold_spv(fold.expect("checked").0)
            }
            FlashStage::Off if cm2 => ("attn_flash_cm2", crate::gemm::attn_flash_cm2_spv()),
            FlashStage::Off if sg_rows => ("attn_flash_sg", crate::gemm::attn_flash_sg_spv()),
            FlashStage::Stage => crate::gemm::attn_flash_partial_stage_spv(bm == 32),
            // Dequant on the warp-eligible geometry keeps the register-tiled warp path; otherwise
            // (hd!=128 impossible here, or `attn_flash.warp = false`) falls to the split-K partial
            // build.
            FlashStage::Dequant(dt) if warp => crate::gemm::attn_flash_warp_deq_spv(dt, bm == 32)
                .expect("attention_prefill_flash: no warp dequant-in-flash build for KV dtype"),
            FlashStage::Dequant(dt) => crate::gemm::attn_flash_partial_deq_spv(dt, bm == 32)
                .expect("attention_prefill_flash: no dequant-in-flash build for KV dtype"),
            FlashStage::Off => {
                if row_own {
                    crate::gemm::attn_flash_own_spv(bm)
                } else {
                    match (warp, bm, bda) {
                        (true, 32, true) => (
                            "attn_flash_warp_bm32_bda",
                            crate::gemm::attn_flash_warp_bm32_bda_spv(),
                        ),
                        (true, 32, false) => (
                            "attn_flash_warp_bm32",
                            crate::gemm::attn_flash_warp_bm32_spv(),
                        ),
                        (true, _, true) => (
                            "attn_flash_warp_bda",
                            crate::gemm::attn_flash_warp_bda_spv(),
                        ),
                        (true, _, false) => ("attn_flash_warp", crate::gemm::attn_flash_warp_spv()),
                        (false, 32, true) => (
                            "attn_flash_partial_bm32_bda",
                            crate::gemm::attn_flash_partial_bm32_bda_spv(),
                        ),
                        (false, 32, false) => (
                            "attn_flash_partial_bm32",
                            crate::gemm::attn_flash_partial_bm32_spv(),
                        ),
                        (false, _, true) => (
                            "attn_flash_partial_bda",
                            crate::gemm::attn_flash_partial_bda_spv(),
                        ),
                        (false, _, false) => {
                            ("attn_flash_partial", crate::gemm::attn_flash_partial_spv())
                        }
                    }
                }
            }
        };
        // BDA grows the push by four u32 (k_lo/k_hi/v_lo/v_hi) after the 8 base fields and the
        // scale; bound keeps those 9 words.
        let plen: usize = if bda { 52 } else { 36 };
        let (pname, pspv) = flash_kernel(self.be.tuning(), (pname, pspv));
        let kp = self.be.kernel_sg(pname, pspv, 6, plen as u32, 32);
        let mut pp = [0u8; 52];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[24..28].copy_from_slice(&n_splits.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        pp[32..36].copy_from_slice(&scale.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr.filter(|_| bda) {
            pp[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            pp[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            pp[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            pp[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::attn_flash(kv, kv));
        self.dispatch3(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(po),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp[..plen],
            tile_wg,
            n_splits,
            1,
        );
        // combine → attn
        let kc2 = self.be.kernel_sg(
            "attn_flash_combine",
            crate::gemm::attn_flash_combine_spv(),
            4,
            16,
            32,
        );
        let mut pc2 = [0u8; 16];
        pc2[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pc2[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        pc2[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        pc2[12..16].copy_from_slice(&n_splits.to_ne_bytes());
        self.neutral();
        self.dispatch(
            kc2,
            &[Self::vkb(po), Self::vkb(pm), Self::vkb(pl), Self::vkb(attn)],
            1,
            &pc2,
            mpad * nh as u32,
        );
    }

    /// Non-coopmat shared-memory fma flash-attention prefill (`attn_nc_fa.comp`, adapter.rs
    /// `nc_fa_ok` — the Intel Arc tier): fused tile QK^T → online softmax → PV, one workgroup per
    /// (BM-row query tile, head), no subgroup ops, no pinned subgroup size, no scratch buffers.
    /// Handles causal + sliding-window masks, ring KV caches (position → row via the `cap` push
    /// constant, attn_partial's mapping), caller scale (0 → 1/√hd) and GQA. f16 KV only (the
    /// adapter dequants quantized KV to the f16 ring-layout scratch before rows>1 attention).
    /// `q`/`attn` rows need NOT be tile-padded: pad rows stage zeros / are never written. The
    /// P·V loop's shape is the backend's `attn_nc_fa.pv_unroll8`; `attn_nc_fa.gqa_heads` lets a
    /// workgroup take 2 or 4 heads of one kv group (narrowed by `gemm::attn_gqa_heads`),
    /// bit-identical to the one-head tiles, and `attn_nc_fa.rows = 64` doubles a GQA tile's rows
    /// where `gemm::attn_nc_fa_rows` allows it, bit-identical to 32 (for finite inputs).
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_nc_fa(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        rows: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos: usize,
        window: usize,
        scale: f32,
        cap: usize,
    ) {
        let gqa = crate::gemm::attn_gqa_heads(self.tuning().attn_nc_fa_gqa_heads, nh, nkv);
        let rows64 = crate::gemm::attn_nc_fa_rows(
            self.tuning().attn_nc_fa_rows,
            gqa,
            hd,
            self.be.max_shared_memory_bytes(),
        );
        let (name, spv, bm) =
            crate::gemm::attn_nc_fa_spv(hd, self.tuning().attn_nc_fa_pv_unroll8, gqa, rows64)
                .expect("attention_prefill_nc_fa: hd gated <= 512");
        let k = self.be.kernel(name, spv, 4, 36);
        let mut p = [0u8; 36];
        p[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        p[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        p[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        p[20..24].copy_from_slice(&(pos as u32).to_ne_bytes());
        p[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p[28..32].copy_from_slice(&scale.to_ne_bytes());
        p[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        // One workgroup per (query tile of bm / gqa rows, group of gqa heads; gqa divides nh),
        // reading only `gl_WorkGroupID`.
        let groups = (rows.div_ceil(bm / gqa) * (nh / gqa)) as u32;
        // QK^T and PV over at most `kv_len` keys, two FLOPs per multiply-add.
        if rows > 1 {
            self.work_next(
                crate::work::Family::FloatTile,
                4 * rows as u64 * kv_len as u64 * hd as u64 * nh as u64,
                crate::work::Split::Flat,
            );
        }
        self.math(om::ATTN_F32);
        self.dispatch(
            k,
            &[Self::vkb(q), Self::vkb(kc), Self::vkb(vc), Self::vkb(attn)],
            1,
            &p,
            groups,
        );
    }

    /// FlashAttention-2 register-O prefill (Br=128, per-thread register accumulator → no \[Br\]\[HD\]
    /// shared O; 2× the query tile of the shared-Os flash → fewer q-tiles). hd MUST be 128 and the
    /// caller MUST allocate q/attn/po to mpad128 = ceil(n/128)*128 rows. Split-K → partials → combine.
    #[allow(clippy::too_many_arguments)]
    pub fn attention_prefill_flash_reg(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        // #74 slice 4 resurrection: Some((k_addr, v_addr)) → read KV by device address via the `_bda`
        // builds (kc/vc stay bound inert for the store→read hazard edge); None → bound, as before.
        kv_addr: Option<(u64, u64)>,
    ) {
        // Register-O shared = BR*FLASH_REG_SHARED_PER_ROW: BR=128 → 62976 B (needs 64 KB); BR=64 →
        // 31488 B (NVIDIA 48 KB / MoltenVK 32 KB). BR=128 where it fits, else BR=64, with no
        // check that BR=64 fits.
        let br = flash_reg_br(self.be.max_shared_memory_bytes());
        self.attention_prefill_flash_reg_br(
            q, kc, vc, attn, po, pm, pl, n, kv_len, nh, nkv, hd, pos_offset, kv_addr, br,
        );
    }

    /// [`Self::attention_prefill_flash_reg`] with the row tile `br` (128 or 64) given, so a test
    /// can run the BR=64 build on a device whose shared memory would pick 128.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_prefill_flash_reg_br(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        attn: &dyn Buffer,
        po: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        n: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        kv_addr: Option<(u64, u64)>,
        br: u32,
    ) {
        // mpad is 128-aligned → divisible by both BR tiles.
        let mpad = (n.div_ceil(128) * 128) as u32;
        let base_wg = (mpad / br) * nh as u32;
        // `attn_flash.splits`, else the `attn_flash.*` policy.
        let n_splits = self.be.tuning().flash.count(base_wg, kv_len as u32);
        let ksplit = (kv_len as u32).div_ceil(n_splits).div_ceil(64) * 64;
        let bda = kv_addr.is_some();
        let (rname, rspv): (&'static str, &[u32]) = match (br == 64, bda) {
            (true, true) => (
                "attn_flash_reg_br64_bda",
                crate::gemm::attn_flash_reg_br64_bda_spv(),
            ),
            (true, false) => (
                "attn_flash_reg_br64",
                crate::gemm::attn_flash_reg_br64_spv(),
            ),
            (false, true) => ("attn_flash_reg_bda", crate::gemm::attn_flash_reg_bda_spv()),
            (false, false) => ("attn_flash_reg", crate::gemm::attn_flash_reg_spv()),
        };
        let plen: usize = if bda { 48 } else { 32 };
        let kp = self.be.kernel_sg(rname, rspv, 6, plen as u32, 32);
        let mut pp = [0u8; 48];
        pp[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pp[4..8].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        pp[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        pp[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        pp[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        pp[20..24].copy_from_slice(&(pos_offset as u32).to_ne_bytes());
        pp[24..28].copy_from_slice(&n_splits.to_ne_bytes());
        pp[28..32].copy_from_slice(&ksplit.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            pp[32..36].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            pp[36..40].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            pp[40..44].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            pp[44..48].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_FLASH);
        self.dispatch3(
            kp,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(po),
                Self::vkb(pm),
                Self::vkb(pl),
            ],
            3,
            &pp[..plen],
            base_wg,
            n_splits,
            1,
        );
        let kc2 = self.be.kernel_sg(
            "attn_flash_combine",
            crate::gemm::attn_flash_combine_spv(),
            4,
            16,
            32,
        );
        let mut pc2 = [0u8; 16];
        pc2[0..4].copy_from_slice(&mpad.to_ne_bytes());
        pc2[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        pc2[8..12].copy_from_slice(&(hd as u32).to_ne_bytes());
        pc2[12..16].copy_from_slice(&n_splits.to_ne_bytes());
        self.neutral();
        self.dispatch(
            kc2,
            &[Self::vkb(po), Self::vkb(pm), Self::vkb(pl), Self::vkb(attn)],
            1,
            &pc2,
            mpad * nh as u32,
        );
    }

    /// Cast-copy f32 `src[0..n]` → f16 `dst[off..off+n]`: activations into an f16 GEMM operand, an
    /// f32 KV cache into an f16 scratch, a cross-dtype copy.
    pub fn store_f16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize, off: usize) {
        self.store_f16_cast(src, dst, n, off, 0, Rounds::F16)
    }

    /// [`Self::store_f16`] into the f16 KV cache, with a SOURCE element offset — the second half
    /// of a KV write that crosses an SWA ring cache's wrap boundary reads the source's tail
    /// (`src[src_off..]`).
    pub fn store_f16_off(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_off: usize,
    ) {
        let kv = om::kv_store(false, infr_core::DType::F16);
        self.store_f16_cast(src, dst, n, off, src_off, kv)
    }

    /// The f32 → f16 cast of [`Self::store_f16`] and [`Self::store_f16_off`], its dispatch marked
    /// as rounding `rounds`.
    fn store_f16_cast(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_off: usize,
        rounds: Rounds,
    ) {
        let k = self
            .be
            .kernel("store_f16", crate::gemm::store_f16_spv(), 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only (ring row modulo), zero here.
        self.rounds(rounds);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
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

    /// `-DKV_BDA` twin of [`Self::store_f16_off`]: writes the f16 cache at `dst_addr`. `dst` stays
    /// bound at slot 1 as the inert write descriptor keeping the store→read barrier.
    #[allow(clippy::too_many_arguments)]
    pub fn store_f16_off_at(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        off: usize,
        src_off: usize,
    ) {
        let k = self
            .be
            .kernel("store_f16_bda", crate::gemm::store_f16_bda_spv(), 2, 24);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_off as u32).to_ne_bytes());
        // [12..16] cap: dyn-only, zero here.
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// `-DKV_BDA` twin of [`Self::store_f16_dyn`]: writes the f16 cache at `dst_addr` (row from
    /// `params`). `dst` stays bound at slot 2 (inert) for the store→read barrier.
    pub fn store_f16_dyn_at(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        dst_addr: u64,
        n: usize,
        cap_rows: usize,
    ) {
        let k = self.be.kernel(
            "store_f16_dyn_bda",
            crate::gemm::store_f16_dyn_bda_spv(),
            3,
            24,
        );
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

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

    /// Quantize `src[src_off..src_off+n]` → the Vulkan planar Q8_0 KV cache at element offset
    /// `off`. `cap` = total cache elements (the scales region begins at byte `cap`). `src_f16`
    /// selects the f16-source variant (the un-fused roped K staging); f32 otherwise (the V
    /// projection). `n`/`off`/`src_off` are block-aligned (KV row width is a multiple of 32);
    /// `src_off` > 0 only for the second half of a write crossing an SWA ring cache's wrap.
    #[allow(clippy::too_many_arguments)]
    pub fn store_q8(
        &self,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        cap: usize,
        src_f16: bool,
        src_off: usize,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the planar-Q8 KV cache) is written by device address; it
        // stays bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("store_q8: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = if src_f16 {
            ("store_q8_f16", crate::gemm::store_q8_f16_spv())
        } else {
            ("store_q8", crate::gemm::store_q8_spv())
        };
        // Pinned like `quant_q8`: the block scale is one `subgroupMax` over the 32-lane workgroup.
        let k = self.be.kernel_sg(name, spv, 2, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(src_off as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        // One workgroup (32 lanes) per 32-element block.
        self.rounds(om::kv_store(src_f16, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32) / 32,
        );
    }

    /// Record-once decode variant of [`Recorder::store_q8`]: the write offset is `p_pos*n` (one KV
    /// row at the token's position), `p_pos` read from the `params` SSBO so the buffer replays.
    pub fn store_q8_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the planar-Q8 KV cache) is written by device address; it
        // stays bound at slot 2 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("store_q8_dyn: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = if src_f16 {
            ("store_q8_f16_dyn", crate::gemm::store_q8_f16_dyn_spv())
        } else {
            ("store_q8_dyn", crate::gemm::store_q8_dyn_spv())
        };
        let k = self.be.kernel_sg(name, spv, 3, 24, 32);
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        // [4..8] off: unused (from params). [12..16] src_off: always 0 here (a single decode row
        // never crosses the ring wrap). The kernel derives the ring row capacity from cap/n.
        push[8..12].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, infr_core::DType::Q8_0));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32) / 32,
        );
    }

    /// Expand `n` elements of the planar Q8_0 cache → an f16 buffer (dequant the KV prefix so the
    /// f16 flash / non-FA prefill kernels can read it; the persistent cache stays Q8). `cap` = total
    /// cache elements (the planar scales region base).
    pub fn dequant_q8_f16(&self, src: &dyn Buffer, dst: &dyn Buffer, n: usize, cap: usize) {
        // #74 (slice 5): BDA-only. `src` (the planar-Q8 KV cache) is read by device address; it stays
        // bound at slot 0 as an inert descriptor so Recorder::sync keeps the store→dequant-read barrier.
        let src_addr = src.device_addr().expect(
            "dequant_q8_f16: KV cache src must have a device address (BufferUsage::KvCache)",
        );
        let k = self
            .be
            .kernel("dequant_q8_f16", crate::gemm::dequant_q8_f16_spv(), 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(src_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((src_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Quantize `src[0..n]` → the standard GGUF-block KV cache of `dt` at element offset `off` (one
    /// thread per 32-block). `src_f16` = f16 source (roped K); f32 otherwise (V).
    pub fn quant_kv(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the GGUF-block KV cache) is written by device address; it
        // stays bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst
            .device_addr()
            .expect("quant_kv: KV cache dst must have a device address (BufferUsage::KvCache)");
        let (name, spv) = crate::gemm::quant_kv_kernel(dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 32) as u32).div_ceil(64),
        );
    }

    /// Quantize `src[0..n]` → a TurboQuant KV cache of `dt` at element offset `off` (one thread per
    /// 128-block: L2-norm + WHT + centroid). `src_f16` = f16 K source; f32 V otherwise.
    pub fn quant_turbo(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        let (name, spv) = crate::gemm::quant_turbo_kernel(dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 8);
        let mut push = [0u8; 8];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 128) as u32).div_ceil(64),
        );
    }

    /// Expand `n` elements of a TurboQuant KV cache of `dt` → an f16 buffer (unpack + inverse WHT).
    /// One thread per 128-block.
    pub fn dequant_turbo_f16(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
    ) {
        let (name, spv) = crate::gemm::dequant_turbo_kernel(dt);
        let k = self.be.kernel(name, spv, 2, 4);
        let mut push = [0u8; 4];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            ((n / 128) as u32).div_ceil(64),
        );
    }

    /// Cast-store `src[0..n]` → a DENSE KV cache of `dst_dt` (F32/Bf16) at element offset `off`.
    /// `src_f16` = f16 source (roped K); f32 otherwise (V). One thread per element.
    pub fn store_kv_dense(
        &self,
        dst_dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        off: usize,
        src_f16: bool,
    ) {
        // #74 (slice 5): BDA-only. `dst` (the dense KV cache) is written by device address; it stays
        // bound at slot 1 as an inert descriptor so Recorder::sync keeps the store→read barrier.
        let dst_addr = dst.device_addr().expect(
            "store_kv_dense: KV cache dst must have a device address (BufferUsage::KvCache)",
        );
        let (name, spv) = crate::gemm::store_kv_dense_kernel(dst_dt, src_f16);
        let k = self.be.kernel(name, spv, 2, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(off as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(dst_addr as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&((dst_addr >> 32) as u32).to_ne_bytes());
        self.rounds(om::kv_store(src_f16, dst_dt));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Expand `n` elements of a standard-GGUF-block KV cache of `dt` → an f16 buffer (reuses the
    /// native_decode `dq()`), so the f16 attention can read a quantized KV prefix. One thread/element.
    pub fn dequant_kv_f16(
        &self,
        dt: infr_core::DType,
        src: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
    ) {
        // #74 (slice 5): BDA-only. `src` (the GGUF-block KV cache) is read by device address; it stays
        // bound at slot 0 as an inert descriptor so Recorder::sync keeps the store→dequant-read barrier.
        let src_addr = src.device_addr().expect(
            "dequant_kv_f16: KV cache src must have a device address (BufferUsage::KvCache)",
        );
        let (name, spv) = crate::gemm::dequant_kv_kernel(dt);
        let k = self.be.kernel(name, spv, 2, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(src_addr as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&((src_addr >> 32) as u32).to_ne_bytes());
        self.rounds(Rounds::KvDequantF16);
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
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

    /// Flash-decoding attention (q_len==1): split the KV range into `n_chunks` chunks of `chunk`,
    /// compute per-chunk softmax partials in parallel (`pm`/`pl`/`pacc`), then combine into `o`.
    /// Parallelizes attention across `nh*n_chunks` workgroups so it stays fast at long context.
    /// Bound-SSBO K/V reads (bindings 1/2). See [`Self::attn_kv_split_at`] for the #74-slice-2
    /// pointer-read twin.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        canvas_lo: Option<usize>,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        batched: bool,
    ) {
        self.attn_kv_split_impl(
            q, kc, vc, o, pm, pl, pacc, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, scale,
            window, canvas_lo, k_q8, v_q8, cap, batched, None, None,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split`] (#74 slice 2): the flash-decoding partial pass
    /// reads the K/V cache by 64-bit device address (`k_addr`/`v_addr`, kv_addr.glsl) instead of the
    /// bound SSBOs at slots 1/2. Bit-identical to the bound build (proven by kv_addr_parity.rs). `kc`/
    /// `vc` stay BOUND at 1/2 as INERT descriptors the `-DKV_BDA` shader never reads — solely so
    /// `Recorder::sync`'s hazard tracker still orders this read after the KV store's write (a BDA read
    /// is invisible to the descriptor tracker). The combine pass (pass 2) reads no KV and is unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        canvas_lo: Option<usize>,
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        batched: bool,
        // Lever 1: `Some(dt)` routes pass 1 through the mainline-INLINE `attn_partial` build for the
        // low-bit block quant `dt` (K and V share the dtype) — the cache is read/dequanted in-kernel,
        // no dequant→f16 prepass. Requires the BDA base (this `_at` method); `None` keeps f16/Q8.
        kv_ml: Option<infr_core::DType>,
    ) {
        self.attn_kv_split_impl(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            rows,
            pos,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            canvas_lo,
            k_q8,
            v_q8,
            cap,
            batched,
            Some((k_addr, v_addr)),
            kv_ml,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_kv_split_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        // Small-m generalization: `rows` query rows at absolute positions pos..pos+rows-1 (decode
        // = 1 row at kv_len-1). Row r's causal end is pos+r+1; workgroup y picks the row; the
        // partial scratch and `o` are [rows*nh, ...] row-major — the combine treats (rows*nh) as
        // its head count unchanged, and o IS the [rows, nh, hd] dst.
        rows: usize,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // DiffusionGemma canvas denoise (docs/models/diffusion-gemma.md, `AttnMask::Canvas`): every row
        // attends the SAME fixed bidirectional `[lo, kv_len)`, overriding BOTH the per-row causal
        // end (`qpos1 = pos+row+1` → `kv_len`) and the sliding-window `lo` formula. Rides the
        // shader's otherwise-dead `rows` push-constant slot (see `attn_partial.comp`: the
        // dispatch grid already encodes the row via `gl_WorkGroupID.y`, so the field was never
        // read) as `lo+1` (0 = disabled) — no push-constant layout change, no effect on any
        // existing (non-canvas) caller.
        canvas_lo: Option<usize>,
        // Per-side planar Q8_0 KV read (K and V independent). Planar `cap` = total cache elements
        // (the scales-region base), unused when both are f16.
        k_q8: bool,
        v_q8: bool,
        cap: usize,
        // Rows-batched pass 1 (attn_partial_mrows_c256, K/V once per 4-row group): the caller
        // gates on rows/kv_len/hd (see the adapter's `batched_attn`) and MUST pass chunk <= 256.
        // Mutually exclusive with `canvas_lo` (the adapter's `batched_attn` gate excludes Canvas).
        batched: bool,
        // #74 slice 2: Some((k_addr, v_addr)) routes pass 1's K/V reads through the `-DKV_BDA`
        // attn_partial twins (kv_addr.glsl device-address reads); None keeps the bound-SSBO bindings.
        // kc/vc stay bound at slots 1/2 either way for the store→read hazard edge.
        kv_addr: Option<(u64, u64)>,
        // Lever 1: `Some(dt)` → mainline-INLINE decode build (reads the compact block quant directly,
        // no dequant→f16 prepass). Only ever set with `kv_addr` Some (inline decode needs the BDA
        // base) and with `k_q8`/`v_q8`/`batched` false (mainline is a distinct read path).
        kv_ml: Option<infr_core::DType>,
    ) {
        let bda = kv_addr.is_some();
        let group = nh / nkv;
        let rows_x = self.be.tuning().attn_split_rows_x
            && rows > 1
            && !batched
            && kv_ml.is_none()
            && !k_q8
            && !v_q8
            && rows.saturating_mul(group) <= u16::MAX as usize
            && n_chunks <= u16::MAX as usize
            && nkv <= u16::MAX as usize;
        // pass 1: per-chunk partials (subgroup-reduction QK; needs requiredSubgroupSize=32). Each
        // f16 variant has a `_bda` twin selected when `kv_addr` is Some (device-address K/V reads)
        // and a `-DROWS_X` (`_rx`) twin when `attn_split.rows_x` is enabled on a static rows > 1
        // dispatch (grid `(rows * group, n_chunks, nkv)`).
        let (p1name, p1spv) = if let Some(dt) = kv_ml {
            // Lever 1: mainline low-bit KV decode reads the cache INLINE (per-format FMT build).
            debug_assert!(bda && !k_q8 && !v_q8 && !batched);
            crate::gemm::attn_partial_ml_kernel(dt, crate::gemm::attn_hd_spec_disabled(self.vk()))
        } else {
            match (k_q8, v_q8) {
                (false, false) if crate::gemm::attn_hd_spec_disabled(self.vk()) => {
                    match (bda, rows_x) {
                        (true, true) => (
                            "attn_partial_nohd_bda_rx",
                            crate::gemm::attn_partial_nohd_bda_rx_spv(),
                        ),
                        (true, false) => (
                            "attn_partial_nohd_bda",
                            crate::gemm::attn_partial_nohd_bda_spv(),
                        ),
                        (false, true) => (
                            "attn_partial_nohd_rx",
                            crate::gemm::attn_partial_nohd_rx_spv(),
                        ),
                        (false, false) => {
                            ("attn_partial_nohd", crate::gemm::attn_partial_nohd_spv())
                        }
                    }
                }
                (false, false) if bda && rows_x => (
                    "attn_partial_bda_rx",
                    crate::gemm::attn_partial_bda_rx_spv(),
                ),
                (false, false) if bda => ("attn_partial_bda", crate::gemm::attn_partial_bda_spv()),
                (false, false) if rows_x => ("attn_partial_rx", crate::gemm::attn_partial_rx_spv()),
                (false, false) => ("attn_partial", crate::gemm::attn_partial_spv()),
                (true, false) if bda => (
                    "attn_partial_kq8_bda",
                    crate::gemm::attn_partial_kq8_bda_spv(),
                ),
                (true, false) => ("attn_partial_kq8", crate::gemm::attn_partial_kq8_spv()),
                (false, true) if bda => (
                    "attn_partial_vq8_bda",
                    crate::gemm::attn_partial_vq8_bda_spv(),
                ),
                (false, true) => ("attn_partial_vq8", crate::gemm::attn_partial_vq8_spv()),
                (true, true) if bda => (
                    "attn_partial_q8_bda",
                    crate::gemm::attn_partial_q8_bda_spv(),
                ),
                (true, true) => ("attn_partial_q8", crate::gemm::attn_partial_q8_spv()),
            }
        };
        // Rows-BATCHED pass 1 (`attn_mrows.mode`, see the adapter's `batched_attn_ok`): one
        // workgroup per (head, chunk) — or per `attn_mrows.gqa_heads` heads of one kv head and
        // chunk — streams K/V ONCE for a 4-row group — one subgroupAdd(vec4) per key (per head),
        // scores staged in LDS. The occupancy sweep on a 7900 XTX (pp4@d16384) was
        // monotone in LDS — 22KB (RB=8) 188 t/s, 11KB (RB=4) 325, 7KB (RB=4 + c256) 456, vs the
        // per-row grid's 548 — but even at 7KB the design beats per-row only in a NARROW band:
        // rows >= ~12 AND deep kv (pp16@d16384 832 -> 925, pp32 963 -> 1123; pp4-8 lose or wash,
        // pp16@d4096 loses). On RDNA3 the per-row grid's rows-x extra workgroups fill the DRAM
        // queue better than the batched form's rows-/ bandwidth saving, so the spec-verify band
        // (m <= 8) keeps per-row. If the m >= 12-at-depth band ever matters, route here on
        // (rows, kv_len) — or better, build the LDS-staged K-TILE kernel (per-thread full dots,
        // no cross-lane reductions), which is how llama.cpp wins that cell (1056 t/s).
        // The batched kernel is built `attn_partial_mrows_c256` (-DSC_MAX=256u): its `sc[NS*SC]`
        // score slab holds only SC=256 keys per (head, row) slot, so a chunk > 256 would overrun
        // `sc` (nothing clamps the `sc[k*SC + (j-j0)]` write index in-shader). Pin chunk <= 256 =
        // SC_MAX here.
        debug_assert!(!batched || (chunk <= 256 && hd <= 128 && !k_q8 && !v_q8 && rows >= 2));
        // The lanes of the subgroup the batched kernel is pinned to (`attn_mrows.subgroup`, already
        // 32 where the device cannot pin 16); decode and the per-row grid keep `ATTN_DECODE_DSW`.
        let mrows_sg = self.tuning().attn_mrows_subgroup;
        // Query heads of one kv head a rows-batched workgroup takes (`attn_mrows.gqa_heads`): the
        // `-DGQA_G` builds, whose grid has nh/mrows_gqa workgroups per chunk.
        let mrows_gqa = if batched {
            crate::gemm::attn_mrows_gqa_heads(
                self.tuning().attn_mrows_gqa_heads,
                nh,
                nkv,
                self.be.max_shared_memory_bytes(),
                mrows_sg,
            )
        } else {
            1
        };
        let (p1name, p1spv) = if batched {
            crate::gemm::attn_mrows_kernel(mrows_gqa, bda, mrows_sg)
                .expect("attn_mrows_gqa_heads returns a built count")
        } else {
            (p1name, p1spv)
        };
        // B7 slice 3a — DECODE-ONLY pass 1 (`attn_decode.comp`). Same chunk policy, same pm/pl/pacc
        // layout, same 60-byte BDA push, same 6 bindings, so this is a kernel swap; pass 2 below is
        // untouched. The grid is attn_partial's unless a `-DGQA_G` build takes several heads per
        // workgroup (`gqa` below), which divides its head count. It is `attn_partial_bda`'s hd=128
        // f16 inner loop with every other arm deleted, which is worth 120 → 96 VGPRs and 4.75 →
        // 2.75 KB LDS (occupancy 12 → 16 waves/SIMD). The reduction is the same plain
        // `subgroupAdd`, so the output is BIT-identical — `tests/attn_decode_parity.rs` asserts
        // that on raw bits.
        //
        // Every condition below is an arm no member of the specialized family has. Two axes ARE
        // covered (slice 3b): the head dim, via the `hd` argument to `attn_decode_kernel` (128 /
        // 256 / 512 have their own builds, anything else falls back), and sliding-window, via the
        // `-DSWA -DRING` builds.
        //
        // The ring-cache condition is the subtle one: `attn_partial` maps position j to cache row
        // `j % (cap/(nkv*hd))` whenever `cap` is nonzero, and the NON-`SWA` builds assume the
        // identity. `window == 0` already implies a full-context (non-ring) cache — only
        // sliding-window layers are allocated as rings (`seam::mod`'s `window + ubatch` sizing) —
        // but the row bound is checked rather than inferred, since a wrong answer here is silent
        // garbage rather than a crash. `window > 0` needs no such check: those builds carry the
        // modulo, which is the identity when the cache happens to be full-context.
        let ring_safe = window > 0 || cap == 0 || pos < cap / (nkv * hd);
        let decode_only = !batched
            && self.be.tuning().attn_decode_enabled
            && bda
            && kv_ml.is_none()
            && !k_q8
            && !v_q8
            && rows == 1
            && canvas_lo.is_none()
            && chunk <= crate::attn_chunk::ATTN_DECODE_MAX_CHUNK
            && ring_safe
            // INFR_NO_ATTN_HD=1 exists to A/B the hd 256/512 specialization against the general
            // runtime-hd4 loops; the family's hd256/hd512 builds ARE that specialization, so honor
            // the knob by falling back to `attn_partial_nohd_bda` for those dims. hd == 128 is
            // unaffected by NO_HD_SPEC either way.
            && (hd == 128 || !crate::gemm::attn_hd_spec_disabled(self.vk()));
        // Query heads per workgroup: the `-DGQA_G` builds take several heads of one kv head, so
        // the grid below has nh/gqa workgroups per chunk.
        let gqa = if decode_only {
            let schedule = &self.tuning().attn_decode_gqa_heads;
            let size =
                crate::gemm::decode_kv_bytes(kv_len, nkv, hd, if k_q8 || v_q8 { 1 } else { 2 });
            // A fixed value needs no figure; reading it here is what can run the cache sweep, so
            // `execute` settles it before recording (plan 26's quiet point).
            let llc = if schedule.is_fixed() {
                0
            } else {
                self.be.llc().bytes.unwrap_or(0)
            };
            crate::gemm::attn_decode_gqa_heads(schedule, nh, nkv, hd, window, size, llc)
        } else {
            1
        };
        let fast = if decode_only {
            crate::gemm::attn_decode_kernel(hd, window > 0, false, gqa)
        } else {
            None
        };
        let gqa = if fast.is_some() { gqa } else { mrows_gqa };
        let (p1name, p1spv) = fast.unwrap_or((p1name, p1spv));
        // The -DKV_BDA push grows by k_lo/k_hi/v_lo/v_hi (uvec2 splits) → 60 bytes; the bound push is
        // the base 44. n_buf stays 6 (q, kc, vc, pm, pl, pacc): kc/vc are inert-but-bound under BDA.
        let plen: usize = if bda { 60 } else { 44 };
        let p1_sg = if batched {
            mrows_sg
        } else {
            crate::gemm::ATTN_DECODE_DSW
        };
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, plen as u32, p1_sg);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        // `rows` is dead in `attn_partial.comp` (this slot carries `canvas_lo+1`, 0 = disabled,
        // instead — see `canvas_lo`'s doc above) but `attn_partial_mrows.comp` (the `batched`
        // kernel) genuinely reads it (`rb = min(RB, pc.rows - row0)`, the short-last-row-group
        // clamp) — canvas is never batched (the adapter's `batched_attn` gate excludes Canvas),
        // so keep sending the real row count there.
        debug_assert!(!batched || canvas_lo.is_none());
        let rows_field = if batched {
            rows as u32
        } else {
            canvas_lo.map(|lo| lo as u32 + 1).unwrap_or(0)
        };
        p1[40..44].copy_from_slice(&rows_field.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        // Row-major grid (`attn_split.rows_x`): `(rows * group, n_chunks, nkv)`.
        // Default grid: batched `y = 4-row group`; per-row `y = row`.
        let (gx, gy, gz) = if rows_x {
            ((rows * group) as u32, n_chunks as u32, nkv as u32)
        } else {
            (
                (nh / gqa * n_chunks) as u32,
                (if batched { rows.div_ceil(4) } else { rows }) as u32,
                1,
            )
        };
        self.math(om::attn_f32(om::kv_inline(kv_ml), om::kv_inline(kv_ml)));
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            gx,
            gy,
            gz,
        );
        // pass 2: combine — split each (row, head)'s hd outputs across `ntile` workgroups for
        // occupancy. The combine is row-agnostic: rows*nh independent [n_chunks] partial sets.
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&((rows * nh) as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            (rows * nh) as u32 * ntile,
        );
    }

    /// PROBE (B7 slice 1) — LDS-staged **K-tile** flash-decoding pass 1 + the stock `attn_combine`.
    ///
    /// Measurement-only alternative to [`Self::attn_kv_split_at`]'s pass 1: `attn_ktile.comp`
    /// stages a tile of K in shared memory with coalesced global reads and gives each THREAD a
    /// whole 128-dim dot, so `attn_partial`'s per-key cross-lane `subgroupAdd` — 59% of decode GPU
    /// time at d32768 — disappears. It writes `pm`/`pl`/`pacc` in exactly `attn_partial`'s layout,
    /// so pass 2 is the same `attn_combine` dispatch byte for byte.
    ///
    /// **Nothing in production calls this**, and nothing should until the probe shows a win: the
    /// only caller is `tests/attn_ktile_probe.rs`. `cfg` picks the tile configuration (0 = 64-key
    /// tile, 1 = 64-key unpadded LDS rows [bank-conflict A/B], 2 = 128-key tile, 3 = 64-key tile
    /// staging half the head dim per pass).
    ///
    /// Specialization asserted below (the kernel handles nothing else — `attn_kv_split_at`
    /// remains the general path): `hd == 128`, `rows == 1`, f16 K/V by device address, causal,
    /// `window == 0`, no canvas, no Q8, no ring cache, `chunk <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_ktile_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        cfg: u32,
    ) {
        assert_eq!(hd, 128, "attn_ktile probe is hd=128 only");
        assert!(chunk <= 512, "attn_ktile probe: sc[] holds 512 keys");
        assert!(nh.is_multiple_of(nkv), "attn_ktile probe: nh % nkv != 0");
        let (p1name, p1spv) = match cfg {
            0 => ("attn_ktile_w64", crate::gemm::attn_ktile_w64_spv()),
            1 => (
                "attn_ktile_w64_nopad",
                crate::gemm::attn_ktile_w64_nopad_spv(),
            ),
            2 => ("attn_ktile_w128", crate::gemm::attn_ktile_w128_spv()),
            3 => (
                "attn_ktile_w64_dw32",
                crate::gemm::attn_ktile_w64_dw32_spv(),
            ),
            _ => panic!("attn_ktile probe: unknown cfg {cfg}"),
        };
        // Same 60-byte `-DKV_BDA` push block attn_partial uses, packed identically (the shader
        // reuses that layout verbatim); `window`/`cap`/`rows` stay 0 — the probe's specialization.
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, 60, 32);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1,
            (nh * n_chunks) as u32,
            1,
            1,
        );
        // pass 2: the STOCK combine, unchanged (rows == 1).
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = 4u32;
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// PROBE (B7 slice 2) — `attn_partial`'s hd==128 QK loop at a PARAMETERIZED reduction width,
    /// plus the stock `attn_combine`.
    ///
    /// The shipped pass 1 gives all 32 lanes of a wave one key and reduces its 128-dim dot with a
    /// full `subgroupAdd` (reduction width 32, one key in flight per wave); the declined k-tile
    /// probe was width 1. `attn_partial_dsplit.comp` makes the width a build-time constant, so
    /// `width` lanes cooperate on one key (`subgroupClusteredAdd(., width)`) and `32/width` keys
    /// are in flight. Grid, chunk policy and the pm/pl/pacc layout are `attn_partial`'s exactly —
    /// pass 2 is the same `attn_combine` dispatch — so this A/Bs directly against
    /// [`Self::attn_kv_split_at`]. `wg` picks the workgroup size (64 = shipped 2 waves,
    /// 128 = llama.cpp's 4).
    ///
    /// **Nothing in production calls this**, and nothing should until the probe shows a win: the
    /// only caller is `tests/attn_dsplit_probe.rs`.
    ///
    /// Specialization asserted below (identical to the k-tile probe's): `hd == 128`, `rows == 1`,
    /// f16 K/V by device address, causal, `window == 0`, no canvas, no Q8, no ring cache,
    /// `chunk <= 512`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dsplit_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        pos: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        width: u32,
        wg: u32,
    ) {
        assert_eq!(hd, 128, "attn_dsplit probe is hd=128 only");
        assert!(chunk <= 512, "attn_dsplit probe: sc[] holds 512 keys");
        assert!(nh.is_multiple_of(nkv), "attn_dsplit probe: nh % nkv != 0");
        let (p1name, p1spv) = match (width, wg) {
            (1, 64) => ("attn_dsplit_w1", crate::gemm::attn_dsplit_w1_spv()),
            (2, 64) => ("attn_dsplit_w2", crate::gemm::attn_dsplit_w2_spv()),
            (4, 64) => ("attn_dsplit_w4", crate::gemm::attn_dsplit_w4_spv()),
            (8, 64) => ("attn_dsplit_w8", crate::gemm::attn_dsplit_w8_spv()),
            (16, 64) => ("attn_dsplit_w16", crate::gemm::attn_dsplit_w16_spv()),
            (32, 64) => ("attn_dsplit_w32", crate::gemm::attn_dsplit_w32_spv()),
            (1, 128) => (
                "attn_dsplit_w1_wg128",
                crate::gemm::attn_dsplit_w1_wg128_spv(),
            ),
            (2, 128) => (
                "attn_dsplit_w2_wg128",
                crate::gemm::attn_dsplit_w2_wg128_spv(),
            ),
            (4, 128) => (
                "attn_dsplit_w4_wg128",
                crate::gemm::attn_dsplit_w4_wg128_spv(),
            ),
            (8, 128) => (
                "attn_dsplit_w8_wg128",
                crate::gemm::attn_dsplit_w8_wg128_spv(),
            ),
            (16, 128) => (
                "attn_dsplit_w16_wg128",
                crate::gemm::attn_dsplit_w16_wg128_spv(),
            ),
            (32, 128) => (
                "attn_dsplit_w32_wg128",
                crate::gemm::attn_dsplit_w32_wg128_spv(),
            ),
            _ => panic!("attn_dsplit probe: unknown (width {width}, wg {wg})"),
        };
        // Same 60-byte `-DKV_BDA` push block attn_partial uses, packed identically (the shader
        // reuses that layout verbatim); `window`/`cap`/`rows` stay 0 — the probe's specialization.
        let k1 = self.be.kernel_sg(p1name, p1spv, 6, 60, 32);
        let mut p1 = [0u8; 60];
        p1[0..4].copy_from_slice(&(kv_len as u32).to_ne_bytes());
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[36..40].copy_from_slice(&(pos as u32).to_ne_bytes());
        p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch3(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1,
            (nh * n_chunks) as u32,
            1,
            1,
        );
        // pass 2: the STOCK combine, unchanged (rows == 1).
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = 4u32;
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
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

    /// Cast-copy f32 `src[0..n]` → f16 `dst[row*n..]` (one KV row at position pos from `params`;
    /// `cap_rows` = the cache's row capacity, so an SWA ring cache writes row `pos % cap_rows` —
    /// identity on a full-context cache).
    pub fn store_f16_dyn(
        &self,
        src: &dyn Buffer,
        params: &dyn Buffer,
        dst: &dyn Buffer,
        n: usize,
        cap_rows: usize,
    ) {
        let k = self
            .be
            .kernel("store_f16_dyn", crate::gemm::store_f16_dyn_spv(), 3, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(n as u32).to_ne_bytes());
        // [4..8] off: unused (computed as (pos % cap)*n from params). [8..12] src_off: 0.
        push[12..16].copy_from_slice(&(cap_rows as u32).to_ne_bytes());
        self.rounds(om::kv_store(false, infr_core::DType::F16));
        self.dispatch_wide(
            k,
            &[Self::vkb(src), Self::vkb(params), Self::vkb(dst)],
            1,
            &push,
            (n as u32).div_ceil(64),
        );
    }

    /// Causal GQA over the KV cache (q_len==1), pos_offset from `params`.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_dyn(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        params: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        window: usize,
        // Q8_0 KV cache (K==V==q8): planar dequant-on-read variant. `false` = f16 cache.
        q8: bool,
        // Planar Q8 scales region base = total cache elements (`cap`). Unused when `q8` is false.
        cap: usize,
    ) {
        let (name, spv) = if q8 {
            ("attn_kv_dyn_q8", crate::gemm::attn_kv_dyn_q8_spv())
        } else {
            ("attn_kv_dyn", crate::gemm::attn_kv_dyn_spv())
        };
        let kern = self.be.kernel(name, spv, 5, 36);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        // [4..8] kv_len: unused
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_dyn`] (#74 slice 1): record-once decode attention that
    /// reads the K/V cache by 64-bit device address (`k_addr`/`v_addr`). The KV cache buffers are
    /// persistent across the replay, so their addresses are stable — baked into the recorded push
    /// constants, replay-safe. `kc`/`vc` stay bound at slots 1/2 as inert descriptors purely for the
    /// hazard edge (see [`Self::attn_kv_at`]). Push grows by k_lo/k_hi/v_lo/v_hi.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_dyn_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        params: &dyn Buffer,
        o: &dyn Buffer,
        q_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        let (name, spv) = if q8 {
            ("attn_kv_dyn_q8_bda", crate::gemm::attn_kv_dyn_q8_bda_spv())
        } else {
            ("attn_kv_dyn_bda", crate::gemm::attn_kv_dyn_bda_spv())
        };
        let kern = self.be.kernel(name, spv, 5, 52);
        let mut push = [0u8; 52];
        push[0..4].copy_from_slice(&(q_len as u32).to_ne_bytes());
        // [4..8] kv_len: unused (from params)
        push[8..12].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(hd as u32).to_ne_bytes());
        // [20..24] pos_offset: unused (from params)
        push[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&scale.to_ne_bytes());
        push[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        push[36..40].copy_from_slice(&(k_addr as u32).to_ne_bytes());
        push[40..44].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
        push[44..48].copy_from_slice(&(v_addr as u32).to_ne_bytes());
        push[48..52].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        self.math(om::ATTN_F32);
        self.dispatch_wide(
            kern,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(o),
            ],
            1,
            &push,
            (q_len * nh) as u32,
        );
    }

    /// Split-K decode attention, kv_len from `params`. `chunk`/`n_chunks` stay push constants (they
    /// define the dispatch structure; the caller re-records when they change).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dyn(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q, kc, vc, o, pm, pl, pacc, params, nh, nkv, hd, chunk, n_chunks, scale, window, None,
        )
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dyn`] (#74 slice 2): the plain record-once
    /// split-K partial pass reading K/V by 64-bit device address. Bit-identical to the bound build;
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors for the store→read hazard edge.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dyn_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
    ) {
        self.attn_kv_split_dyn_inner(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            params,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            Some((k_addr, v_addr)),
        )
    }

    /// Record the split-K replay prologue ONCE per execute: derives the live chunk count from the
    /// params SSBO's kv_len and writes `args = [wg_per_chunk·live, 1, 1, live]` — the indirect
    /// dispatch args and combine loop bound that every subsequent
    /// [`Self::attn_kv_split_dynac`] in the same execute shares (kv_len is the same for every
    /// layer of a token). `wg_per_chunk` is the pass-1 workgroups per chunk: the query heads
    /// divided by [`Self::attn_split_replay_gqa_heads`] for those passes.
    pub fn attn_live_prologue(
        &self,
        params: &dyn Buffer,
        args: &dyn Buffer,
        wg_per_chunk: usize,
        chunk: usize,
        window: usize,
    ) {
        let kl = self
            .be
            .kernel("attn_live", crate::gemm::attn_live_spv(), 2, 12);
        let mut p0 = [0u8; 12];
        p0[0..4].copy_from_slice(&(wg_per_chunk as u32).to_ne_bytes());
        p0[4..8].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p0[8..12].copy_from_slice(&(window as u32).to_ne_bytes());
        self.neutral();
        self.dispatch(kl, &[Self::vkb(params), Self::vkb(args)], 1, &p0, 1);
    }

    /// SELF-CHUNKING variant for record-once REPLAY over a growing kv_len. A one-thread prologue
    /// (`attn_live`) derives the adaptive chunk (~32 chunks/head, 64..512, floored by the baked
    /// minimum `chunk`) from the LIVE kv_len and writes the partial pass's INDIRECT dispatch args
    /// (`args`, ≥16 bytes: \[gx,gy,gz,live\]) — so one recorded plan launches exactly one
    /// workgroup per live chunk and per pass-1 head group at every depth (no dead workgroups
    /// shallow, no re-record deep). The combine
    /// loops the prologue's live count. `n_chunks` is only the pm/pl/pacc scratch STRIDE/capacity
    /// (cap.div_ceil(chunk), ≤1024).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dynac(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        self.attn_kv_split_dynac_impl(
            q, kc, vc, o, pm, pl, pacc, params, args, kv_len, nh, nkv, hd, chunk, n_chunks, scale,
            window, q8, cap, None,
        );
    }

    /// `-DKV_BDA` twin of [`Self::attn_kv_split_dynac`] (#74 slice 2) — the HOTTEST decode read
    /// path (record-once replay). Pass 1 reads K/V by 64-bit device address (`k_addr`/`v_addr`);
    /// `kc`/`vc` stay bound at slots 1/2 as inert descriptors purely for the store→read hazard edge.
    /// Bit-identical to the bound build. The caches persist across replay, so their addresses are
    /// stable in the baked push.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_kv_split_dynac_at(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        k_addr: u64,
        v_addr: u64,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        q8: bool,
        cap: usize,
    ) {
        self.attn_kv_split_dynac_impl(
            q,
            kc,
            vc,
            o,
            pm,
            pl,
            pacc,
            params,
            args,
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            window,
            q8,
            cap,
            Some((k_addr, v_addr)),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_kv_split_dynac_impl(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        args: &dyn Buffer,
        // The layer's live depth, for a ladder-valued `attn_split.decode_gqa_heads`; 0 when the
        // caller does not know it (auto then keeps one head).
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // Q8_0 KV cache (K==V==q8): coalesced planar Q8 read variant. `false` = f16 cache.
        q8: bool,
        // Planar Q8 scales region base = total cache elements (`cap`). Unused when `q8` is false.
        cap: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
    ) {
        let bda = kv_addr.is_some();
        // pass 1: self-chunking partials, workgroup count from `args` (the caller records ONE
        // `attn_live_prologue` per (nh, chunk, window, gqa) key — kv_len is identical for every
        // layer of a token, so the args buffer is shared across same-key attention ops instead of
        // re-derived per layer). Each f16 variant has a `_bda` device-address twin.
        let (p1name, p1spv) = match (q8, crate::gemm::attn_hd_spec_disabled(self.vk()), bda) {
            (true, _, false) => (
                "attn_partial_dynac_q8",
                crate::gemm::attn_partial_dynac_q8_spv(),
            ),
            (true, _, true) => (
                "attn_partial_dynac_q8_bda",
                crate::gemm::attn_partial_dynac_q8_bda_spv(),
            ),
            (false, true, false) => (
                "attn_partial_dynac_nohd",
                crate::gemm::attn_partial_dynac_nohd_spv(),
            ),
            (false, true, true) => (
                "attn_partial_dynac_nohd_bda",
                crate::gemm::attn_partial_dynac_nohd_bda_spv(),
            ),
            (false, false, false) => ("attn_partial_dynac", crate::gemm::attn_partial_dynac_spv()),
            (false, false, true) => (
                "attn_partial_dynac_bda",
                crate::gemm::attn_partial_dynac_bda_spv(),
            ),
        };
        // B7 slice 3a — DECODE-ONLY pass 1 on the REPLAY path (`attn_decode.comp -DUSE_PARAMS
        // -DSELF_CHUNK`). This is the one that matters end-to-end: real decode replays a recorded
        // tape, so a specialization wired only into the static path above measures as zero gain.
        // Its SELF_CHUNK arm re-derives the identical adaptive chunk (`max(pc.chunk,
        // min(max(span/32,64),512))`) from the live kv_len, so the `attn_live` prologue's indirect
        // grid — one workgroup per (query head, chunk), or per (GQA_G heads, chunk) for the
        // `-DGQA_G` builds, whose prologue gets nh/GQA_G — matches the kernel's decomposition.
        // `chunk <= 512` keeps the derived chunk inside the kernel's `sc[512]` slab (the policy's
        // own `min(.., 512)` only binds above the baked floor).
        //
        // Slice 3b widens this to `window > 0` (the `-DSWA -DRING` builds: the window mask floor
        // AND the ring row modulo an SWA layer's `window + ubatch`-row cache needs — this path
        // cannot check the row bound the static gate does, because the replayed kv_len is not known
        // at record time, so covering the ring is a precondition for covering SWA at all) and to
        // hd 256/512 (the `-DDHD4=64/128` builds). Anything else still falls back.
        let fast = self.attn_decode_replay_kernel(kv_len, nh, nkv, hd, chunk, window, q8, bda);
        let (p1name, p1spv) = fast.map_or((p1name, p1spv), |(name, spv, _)| (name, spv));
        // attn_partial.comp's `layout(push_constant) uniform PC {...}` block is declared
        // UNCONDITIONALLY (11 x 4-byte members = 44 bytes) — `pos`/`rows` (offsets 36..44) are
        // dead code under `-DUSE_PARAMS` (never read in the compiled SPIR-V for this variant, see
        // the shader's `#ifdef USE_PARAMS` guard), so a range of 36 looked sufficient. It isn't:
        // vkCreateComputePipelines validates the pipeline layout's range against the shader's
        // declared Block SIZE, not per-member static use (VUID-VkComputePipelineCreateInfo-layout-
        // 10069 — confirmed firing on the 7900 XTX under validation layers: "push constant buffer
        // Block with range [0, 44] which is outside the VkPushConstantRange of [0, 36]"). The
        // range must cover the full declared block; the trailing 8 bytes stay zero and unread.
        // BDA push grows to 60 (k_lo/k_hi/v_lo/v_hi at 44..60); bound stays 44. n_buf stays 7.
        let plen: usize = if bda { 60 } else { 44 };
        let k1 = self
            .be
            .kernel_sg(p1name, p1spv, 7, plen as u32, crate::gemm::ATTN_DECODE_DSW);
        let mut p1 = [0u8; 60];
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        p1[32..36].copy_from_slice(&(cap as u32).to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_F32);
        self.dispatch_indirect(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            Self::vk_handle(args),
            0,
        );

        // pass 2: combine over the live chunks
        let k2 = self.be.kernel(
            "attn_combine_live",
            crate::gemm::attn_combine_live_spv(),
            5,
            16,
        );
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
                Self::vkb(args),
                Self::vkb(o),
            ],
            1,
            &p2,
            nh as u32 * ntile,
        );
    }

    /// The replay pass 1's decode-only `attn_decode` build and the query heads each of its
    /// workgroups takes, or `None` when the shape keeps the general `attn_partial` builds. The one
    /// place that decision is made, so the kernel [`Self::attn_kv_split_dynac_impl`] records
    /// and the grid [`Self::attn_live_prologue`] writes for it cannot disagree. It records nothing
    /// itself: [`Self::attn_decode_replay_kernel`] wraps it for the lowering call.
    #[allow(clippy::too_many_arguments)]
    fn attn_decode_replay_decision(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        if !self.be.tuning().attn_decode_enabled
            || !bda
            || q8
            || chunk > crate::attn_chunk::ATTN_DECODE_MAX_CHUNK
            // INFR_NO_ATTN_HD=1 A/Bs the hd 256/512 specialization; the family's hd256/hd512
            // builds ARE it, so leave those dims on `attn_partial_dynac_nohd_bda` when it is set.
            || (hd != 128 && crate::gemm::attn_hd_spec_disabled(self.vk()))
        {
            return None;
        }
        let schedule = &self.tuning().attn_decode_gqa_heads;
        let size = crate::gemm::decode_kv_bytes(kv_len, nkv, hd, if q8 { 1 } else { 2 });
        // A fixed value needs no figure; a ladder without one keeps one head. `execute` settles
        // the figure before recording (plan 26's quiet point).
        let llc = if schedule.is_fixed() {
            0
        } else {
            self.be.llc().bytes.unwrap_or(0)
        };
        let gqa = crate::gemm::attn_decode_gqa_heads(schedule, nh, nkv, hd, window, size, llc);

        let build = crate::gemm::attn_decode_kernel(hd, window > 0, true, gqa);
        build.map(|(n, s)| (n, s, gqa))
    }

    /// [`Self::attn_decode_replay_decision`], recording the group decision this decode tape keeps
    /// ([`Self::take_gqa_decisions`]). Only the lowering call records, so each grouped decode op
    /// adds one entry: [`Self::attn_split_replay_gqa_heads`] asks for the decision without it.
    #[allow(clippy::too_many_arguments)]
    fn attn_decode_replay_kernel(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> Option<(&'static str, &'static [u32], usize)> {
        let decision =
            self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda);
        if let Some((_, _, gqa)) = decision {
            self.gqa.borrow_mut().push(crate::gemm::DecodeGqa {
                nh,
                nkv,
                hd,
                window,
                element: if q8 { 1 } else { 2 },
                heads: gqa,
            });
        }
        decision
    }

    /// The query heads one replay split-K pass-1 workgroup takes for this shape (1 unless the
    /// `attn_split.decode_gqa_heads` builds serve it): the prologue recorded for those passes
    /// ([`Self::attn_live_prologue`]) gets `nh` divided by it. `q8` is a Q8_0 KV cache, `bda`
    /// whether the pass reads K/V by device address ([`Self::attn_kv_split_dynac_at`]).
    #[allow(clippy::too_many_arguments)]
    pub fn attn_split_replay_gqa_heads(
        &self,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        window: usize,
        q8: bool,
        bda: bool,
    ) -> usize {
        self.attn_decode_replay_decision(kv_len, nh, nkv, hd, chunk, window, q8, bda)
            .map_or(1, |(_, _, gqa)| gqa)
    }

    #[allow(clippy::too_many_arguments)]
    fn attn_kv_split_dyn_inner(
        &self,
        q: &dyn Buffer,
        kc: &dyn Buffer,
        vc: &dyn Buffer,
        o: &dyn Buffer,
        pm: &dyn Buffer,
        pl: &dyn Buffer,
        pacc: &dyn Buffer,
        params: &dyn Buffer,
        nh: usize,
        nkv: usize,
        hd: usize,
        chunk: usize,
        n_chunks: usize,
        scale: f32,
        window: usize,
        // #74 slice 2: Some((k_addr, v_addr)) selects the `-DKV_BDA` twins; None keeps bound SSBOs.
        kv_addr: Option<(u64, u64)>,
    ) {
        let bda = kv_addr.is_some();
        let (p1name, p1spv) = match (crate::gemm::attn_hd_spec_disabled(self.vk()), bda) {
            (true, false) => (
                "attn_partial_dyn_nohd",
                crate::gemm::attn_partial_dyn_nohd_spv(),
            ),
            (true, true) => (
                "attn_partial_dyn_nohd_bda",
                crate::gemm::attn_partial_dyn_nohd_bda_spv(),
            ),
            (false, false) => ("attn_partial_dyn", crate::gemm::attn_partial_dyn_spv()),
            (false, true) => (
                "attn_partial_dyn_bda",
                crate::gemm::attn_partial_dyn_bda_spv(),
            ),
        };
        // Same fix as `attn_kv_split_dynac` above: attn_partial.comp's PC block is always 44
        // bytes (60 under -DKV_BDA); a shorter declared range fails
        // VUID-VkComputePipelineCreateInfo-layout-10069 even though `cap`/`pos`/`rows` are dead
        // code in this (`-DUSE_PARAMS`, no `-DSELF_CHUNK`) variant.
        let plen: usize = if bda { 60 } else { 44 };
        let k1 = self.be.kernel_sg(p1name, p1spv, 7, plen as u32, 32);
        let mut p1 = [0u8; 60];
        // [0..4] kv_len: unused (from params)
        p1[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        p1[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        p1[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        p1[16..20].copy_from_slice(&(chunk as u32).to_ne_bytes());
        p1[20..24].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p1[24..28].copy_from_slice(&(window as u32).to_ne_bytes());
        p1[28..32].copy_from_slice(&scale.to_ne_bytes());
        if let Some((k_addr, v_addr)) = kv_addr {
            p1[44..48].copy_from_slice(&(k_addr as u32).to_ne_bytes());
            p1[48..52].copy_from_slice(&((k_addr >> 32) as u32).to_ne_bytes());
            p1[52..56].copy_from_slice(&(v_addr as u32).to_ne_bytes());
            p1[56..60].copy_from_slice(&((v_addr >> 32) as u32).to_ne_bytes());
        }
        self.math(om::ATTN_F32);
        self.dispatch(
            k1,
            &[
                Self::vkb(q),
                Self::vkb(kc),
                Self::vkb(vc),
                Self::vkb(params),
                Self::vkb(pm),
                Self::vkb(pl),
                Self::vkb(pacc),
            ],
            3,
            &p1[..plen],
            (nh * n_chunks) as u32,
        );
        // pass 2: combine (structure-only, unchanged from the push-constant path)
        let k2 = self
            .be
            .kernel("attn_combine", crate::gemm::attn_combine_spv(), 4, 16);
        let ntile = if hd.is_multiple_of(4) { 4u32 } else { 1u32 };
        // attn_combine.comp splits hd as `hdt = hd/ntile`; a non-divisor ntile drops the top
        // hd-ntile*hdt dims (left uninitialized). ntile is 4 only when hd%4==0, else 1, so hd%ntile==0
        // always holds — this pins that invariant at the call site (never fires for shipped hd).
        debug_assert!(
            hd.is_multiple_of(ntile as usize),
            "attn_combine: hd ({hd}) must be a multiple of ntile ({ntile}); hdt=hd/ntile would drop dims"
        );
        let mut p2 = [0u8; 16];
        p2[0..4].copy_from_slice(&(nh as u32).to_ne_bytes());
        p2[4..8].copy_from_slice(&(hd as u32).to_ne_bytes());
        p2[8..12].copy_from_slice(&(n_chunks as u32).to_ne_bytes());
        p2[12..16].copy_from_slice(&ntile.to_ne_bytes());
        self.neutral();
        self.dispatch(
            k2,
            &[Self::vkb(pm), Self::vkb(pl), Self::vkb(pacc), Self::vkb(o)],
            1,
            &p2,
            nh as u32 * ntile,
        );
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

    pub fn attention(
        &self,
        q: &dyn Buffer,
        k: &dyn Buffer,
        v: &dyn Buffer,
        o: &dyn Buffer,
        t: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) {
        let kern = self
            .be
            .kernel("attention", crate::gemm::attention_spv(), 4, 16);
        let mut push = [0u8; 16];
        push[0..4].copy_from_slice(&(t as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(nh as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(nkv as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(hd as u32).to_ne_bytes());
        self.math(om::ATTN_F32_Q);
        self.dispatch_wide(
            kern,
            &[Self::vkb(q), Self::vkb(k), Self::vkb(v), Self::vkb(o)],
            1,
            &push,
            (t * nh).div_ceil(ATTENTION_WG) as u32,
        );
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

    /// ALL experts' mmq GEMMs in ONE dispatch (`gl_WorkGroupID.y` = expert): activation rows are
    /// packed by expert (bucket layout, segment e = offsets\[e\]..+counts\[e\]); the weight bank is
    /// indexed `w_base + e·stride`. Grid x covers the worst-case row tiles (`ceil(rows/BM)` — the
    /// whole chunk landing on one expert); tiles past a segment exit immediately, so the empty
    /// launches cost ~nothing while the dispatch count drops from ~n_expert·stages per layer to
    /// stages. `sact` is Q4_K/Q5_K/Q5_1's min-term row sums (None for Q6_K/Q8_0/Q5_0/Q3_K, which
    /// have no min, AND for Q2_K — also min-carrying, but its 16-elem sub-block is HALF the
    /// activation's 32-elem `sact` granularity, so it self-computes its own 16-wide Σx in-shader
    /// instead of binding this buffer; see `native_gemm_mmq_q2_k.comp`'s doc).
    ///
    /// `rows` is a GRID-SIZING BOUND ONLY (never read by the shader — the kernel derives every
    /// real row range from `counts`/`offsets`): it must be `>=` the largest possible `counts[e]`
    /// over any expert `e`. Pass the CHUNK's TOKEN count (`x.numel()/ne`), not `n_pairs` (=
    /// `tokens·n_used`, the total packed-buffer length) — a top-k router never assigns a token to
    /// the same expert twice, so `counts[e] <= tokens` always (one assignment per token, at most),
    /// an `n_used`×-tighter bound than `n_pairs`. Passing `n_pairs` here is still CORRECT (a valid
    /// superset of row tiles, just with more early-exiting empty ones) but launches `n_used`× the
    /// necessary workgroups — caught during the diffusion-gemma perf campaign (slice 5): DG's
    /// caller was passing `n_pairs` (n_used=8 → 8× the row-tile grid) alongside qwen3moe's caller,
    /// which had the same bug. Fixed at both call sites in `adapter.rs`'s `Op::MoeFfn` lowering.
    ///
    /// `n_used`: NOT read by the shader — used HERE only to pick the row TILE size (BM). The
    /// default kernel tiles M in BM=64 chunks; at small rows-per-expert (Qwen3.6-MoE's 256-expert
    /// pool averages `rows·n_used/n_expert` ≈ 16/expert at pp512) that tile is mostly masked
    /// waste — a full 64-row tile launches, does the full BM×BN×K compute, but only ~16 of the 64
    /// rows are real (the rest are past the expert's segment and their results are discarded at
    /// the store). `rows·n_used/n_expert` (integer division; sum(counts) == rows·n_used == n_pairs
    /// spread evenly is the EXACT mean, not a bound) selects a BM=32 tile
    /// (`native_gemm_mmq_*_xp32`) at or below `moe_mmq.bm32_max_avg_rows` (default 24), halving the average
    /// waste — measured via `moe_expert_grid_bound_bench`'s tile sweep (see its doc): BM=32 wins at
    /// avg~16 (qwen3.6-MoE), BM=64 (unchanged) still wins at avg~32+ (qwen3-30B-A3B, DG) where
    /// tiles are fuller and the smaller tile's extra per-workgroup fixed cost (barrier/staging,
    /// amortized over less work) stops paying for itself. Same K-accumulation order either way —
    /// this is tile GRANULARITY only, so results stay bit-identical to the BM=64 path.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_experts(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        w: &dyn Buffer,
        w_base: usize,
        stride: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        self.matmul_mmq_experts_with(
            dtype, stage, qa, dact, sact, None, w, w_base, stride, counts, offsets, c, rows, k, n,
            n_expert, n_used,
        );
    }

    /// [`Self::matmul_mmq_experts`], on activations from the outlier quantizer when `hres` is
    /// given ([`Self::quant_q8_gather_with`] / [`Self::quant_q8_with`]): each block whose scale
    /// carries the split mark adds its remainder times the weight element at its lane. Q4_K and
    /// Q6_K only (`moe_mmq_hi_ok`); the tile is picked as the plain GEMM's is. `None` is the
    /// plain GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_experts_with(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        hres: Option<&dyn Buffer>,
        w: &dyn Buffer,
        w_base: usize,
        stride: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        assert_native_k("matmul_mmq_experts", k);
        // The stacked expert bank is read from its resident-BDA arena address, never a bound SSBO.
        // `pc.m` is REPURPOSED as the per-expert BYTE stride applied on the pointer
        // (`w_addr += uint64_t(ex) * uint64_t(pc.m)`, see the shaders' STREAMED EXPERT_GRID arm) —
        // [`expert_stride_bytes`] converts the caller's element-space `stride` using the dtype's
        // GGUF block layout. `w_base` passes through unchanged (the small within-bank element
        // offset the shader still adds). The vacated weight-SSBO slot takes a small FILLER (`qa`,
        // same convention as [`Self::matmul_mmq`]) so the binding count/order matches the shader's
        // layout. Push layout matches the shaders' STREAMED PC struct: `m(=stride bytes), n, k,
        // w_base, arena_lo, arena_hi`.
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: matmul_mmq_experts requires a u64 BDA device address");
        let (small_tile, wide_bn) =
            moe_mmq_tile_choice(self.tuning(), dtype, rows, k, n, n_expert, n_used);
        let bm: usize = if small_tile { 32 } else { 64 };
        let bn: usize = if wide_bn {
            2 * MOE_EXPERT_BN
        } else {
            MOE_EXPERT_BN
        };
        // Kernel selection from the SINGLE dtype→kernel table shared with the paged twin (see
        // [`moe_mmq_desc`]) — resident suffix + tile picked here, byte-identical to the old inline
        // match. `wide_bn` is only ever set for Q4_K/Q6_K (see its definition above), which are the
        // only dtypes carrying `xp_wide`.
        let desc = moe_mmq_desc(dtype).unwrap_or_else(|| {
            unreachable!(
                "batched MoE expert GEMM (streamed): the MOE_MMQ_DTYPES set only (Q4_0/Q4_1/Q4_K/\
                 Q5_K/Q6_K/Q8_0/Q5_0/Q5_1/Q2_K/Q3_K/Q2_0/IQ4_NL/IQ4_XS/IQ2_S/IQ3_S/MXFP4/NVFP4)"
            )
        });
        let (name, spv) = if hres.is_some() {
            let hi = desc.xp_hi.as_ref().unwrap_or_else(|| {
                unreachable!("matmul_mmq_experts_with: {dtype:?} has no outlier build")
            });
            match (small_tile, wide_bn) {
                (false, false) => hi.xp,
                (true, false) => hi.xp32,
                (false, true) => hi.xp128,
                (true, true) => hi.xp32w,
            }
        } else if wide_bn {
            let (w128, w32w) = desc
                .xp_wide
                .expect("wide_bn is set only for Q4_K/Q6_K, which carry xp_wide");
            if small_tile {
                w32w
            } else {
                w128
            }
        } else if small_tile {
            desc.xp32
        } else {
            desc.xp
        };
        // Checked before any label is set, so a refused dispatch leaves none pending.
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, bn) else {
            return;
        };
        self.label_next(stage);
        // INFR_PROF_OP_SHAPES: itemize the stage label by tile kernel and shape
        // (`expert_down:native_gemm_mmq_q6k_xp:1536x2560`) — a model mixing down dtypes across
        // layers otherwise lands every layer in one `expert_down` bucket.
        if self.op_shapes {
            self.next_label
                .set(Some(intern_label(format!("{stage}:{name}:{k}x{n}"))));
        }
        let nb = desc.resident_nb + usize::from(hres.is_some());
        let kern = self.be.kernel(name, spv, nb, 24);
        let mut push = [0u8; 24];
        let stride_bytes = expert_stride_bytes(dtype, stride);
        push[0..4].copy_from_slice(&stride_bytes.to_ne_bytes()); // pc.m = per-expert BYTE stride
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(w_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact)];
        if let Some(sa) = sact {
            bufs.push(Self::vkb(sa));
        }
        // The vacated weight-SSBO slot takes a small FILLER (`qa`) — same convention as
        // `matmul_mmq_at`'s dense twin; the arena is read by device address, not this slot.
        bufs.extend_from_slice(&[Self::vkb(qa), Self::vkb(counts), Self::vkb(offsets)]);
        bufs.extend(hres.map(Self::vkb));
        bufs.push(Self::vkb(c));
        self.math(om::int8(if hres.is_some() { Q8_OUTLIER } else { Q8_PLAIN }));
        self.dispatch3(kern, &bufs, 1, &push, gx, n_expert as u32, 1);
    }

    /// [`Self::matmul_mmq_experts`]'s paged twin: `arena` is a `GpuPager` arena (uniform slots)
    /// and `lut` a buffer of resident SLOT INDICES; the kernel resolves each bucket's arena
    /// address as `arena_base + uint64_t(lut[lut_base + expert]) * slot_bytes` instead of
    /// `w_base + expert·stride` (the shaders' `-DPAGED` build — slot indirection through
    /// `w_addr`/`arena_word()` at the `rb()` chokepoint, replacing the old u32-element-space
    /// multiply that overflowed past ~102 Scout-sized slots). `lut`/`lut_base` name a run of
    /// `n_expert` slot indices for exactly this layer — the session's write-once LUT tape window
    /// (`MoePagerSession::lut_window`), frozen at
    /// record time so later staging can't mutate what an in-flight segment reads. The caller must
    /// have staged every ROUTED expert of this layer resident (all of them simultaneously —
    /// buckets run in one dispatch) before recording this; buckets with count 0 exit before any
    /// LUT/weight read, so unrouted experts may be absent (their window entries are whatever the
    /// mirror held — never dereferenced). Covers every dtype `paged_mmq_ok` accepts — the FULL
    /// `MOE_MMQ_DTYPES` set, since
    /// `MOE_MMQ_PAGED_DTYPES` now mirrors it (see adapter.rs's drift-guard doc); `sact` is `Some`
    /// only for the min-carrying dtypes (Q4_K/Q5_K/Q5_1/Q4_1 — the rest are
    /// symmetric-or-self-summed, same `MOE_MMQ_SACT_DTYPES` split the resident twin uses). Tile
    /// selection (BM=64 vs 32) matches the resident twin.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mmq_experts_paged(
        &self,
        dtype: infr_core::DType,
        stage: &'static str,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: Option<&dyn Buffer>,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        lut_base: usize,
        counts: &dyn Buffer,
        offsets: &dyn Buffer,
        c: &dyn Buffer,
        rows: usize,
        k: usize,
        n: usize,
        n_expert: usize,
        n_used: usize,
    ) {
        assert_native_k("matmul_mmq_experts_paged", k);
        let (small_tile, _) =
            moe_mmq_tile_choice(self.tuning(), dtype, rows, k, n, n_expert, n_used);
        let bm: usize = if small_tile { 32 } else { 64 };
        // Kernel selection from the SAME dtype→kernel table as the resident twin (see
        // [`moe_mmq_desc`]): paged uses the `_xpg`/`_xpg32` variants and one MORE binding than
        // resident (the LUT slot — `nb = resident_nb + 1`). Min-carrying dtypes (Q4_K/Q5_K/Q5_1/
        // Q4_1) thus land at 8 bindings, the rest at 7; byte-identical to the old inline match.
        let desc = moe_mmq_desc(dtype).unwrap_or_else(|| {
            unreachable!(
                "paged batched MoE expert GEMM: the MOE_MMQ_PAGED_DTYPES set only \
                 (Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q2_K/Q3_K/Q2_0/Q4_K/Q5_K/Q6_K/IQ4_NL/IQ4_XS/IQ2_S/\
                 IQ3_S/MXFP4/NVFP4)"
            )
        });
        let (name, spv) = if small_tile { desc.xpg32 } else { desc.xpg };
        // Checked before any label is set, so a refused dispatch leaves none pending.
        let Some(gx) = self.expert_grid_x_or_refuse(name, dtype, rows, bm, n, MOE_EXPERT_BN) else {
            return;
        };
        self.label_next(stage);
        let nb = desc.resident_nb + 1;
        let kern = self.be.kernel(name, spv, nb, 28);
        let mut push = [0u8; 28];
        // pc.m unused in the PAGED build (slot bases come from the LUT); pc.w_base carries the
        // layer's LUT window base.
        push[4..8].copy_from_slice(&(n as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        // Arena base address (lo/hi) + per-slot byte stride: the `-DPAGED` mmq shader reads the
        // arena by device address (native_weight_addr.glsl), not through the old WB binding.
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&slot_bytes.to_ne_bytes());
        let mut bufs = vec![Self::vkb(qa), Self::vkb(dact)];
        if let Some(sa) = sact {
            bufs.push(Self::vkb(sa));
        }
        // The old arena WB binding is now unread by the shader (arena is device-address addressed);
        // its descriptor slot takes a harmless filler (`lut` — a valid, small, read-only buffer),
        // keeping the binding count and every subsequent binding number unchanged.
        bufs.extend_from_slice(&[
            Self::vkb(lut),
            Self::vkb(lut),
            Self::vkb(counts),
            Self::vkb(offsets),
            Self::vkb(c),
        ]);
        self.math(om::int8(Q8_PLAIN));
        self.dispatch3(kern, &bufs, 1, &push, gx, n_expert as u32, 1);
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

    /// Id-indexed native-block GEMV `y = x · W[ids[slot]]ᵀ` from a stacked expert tensor (element
    /// stride per expert). Lets GPU-resident MoE decode pick the expert from a GPU buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        ids: &dyn Buffer,
        slot: usize,
        stride: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w
            .device_addr()
            .expect("resident-BDA weight: linear_native_id requires a u64 BDA device address");
        let stride_bytes = expert_stride_bytes(dtype, stride);
        self.linear_native_id_at(
            dtype,
            arena_addr,
            stride_bytes,
            ids,
            slot,
            x,
            y,
            rows,
            in_f,
            out_f,
        );
    }

    /// Multi-slot id GEMV: all `n_used` experts in ONE dispatch → `y` is [n_used, out_f]. The experts
    /// run concurrently (no inter-expert barrier). `x_per_slot`: false → all slots read the same row
    /// `x` (gate/up); true → slot reads `x[slot*in_f..]` (down). Decode FFN fusion.
    ///
    /// `rows`: widens the SAME dispatch to `rows` independent tokens — `ids`/`wts`/`y` become
    /// `[rows, n_used, ...]` flat (the shader splits its flat `slot_global` index back into
    /// `row`/`slot` using `n_used`, so no push-constant change is needed here). `rows == 1` is the
    /// original decode call. This is the MoE small-m fast path (see `Op::MoeFfn` in adapter.rs):
    /// for a handful of prefill tokens it dispatches per-ACTIVE-expert GEMVs over only the routed
    /// rows, instead of the batched path's whole-expert-bank streaming GEMM.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_multi(
        &self,
        dtype: infr_core::DType,
        w: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        stride: usize,
        x: &dyn Buffer,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        let arena_addr = w.device_addr().expect(
            "resident-BDA weight: linear_native_id_multi requires a u64 BDA device address",
        );
        let stride_bytes = expert_stride_bytes(dtype, stride);
        self.linear_native_id_multi_at(
            dtype,
            arena_addr,
            stride_bytes,
            ids,
            n_used,
            x,
            x_per_slot,
            y,
            in_f,
            out_f,
            rows,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_native_id`] (slice A4 build-variant: see
    /// `crate::gemm::native_id_build_spv`). The stacked expert tensor lives at
    /// `arena_addr` in a resident BDA arena; `stride_bytes` is the per-expert BYTE stride the
    /// shader applies on the 64-bit pointer (`w_addr = arena + u64(ids[slot]) * u64(stride_bytes)`)
    /// — the u32 element-space `ids*stride` multiply this replaces wraps past 2^32 elements.
    /// Binding 0 (the resident weight SSBO) takes a small FILLER (`x`). [`Self::linear_native_id`]
    /// forks here when its weight buffer is arena-allocated (`w.device_addr()`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        stride_bytes: u32,
        ids: &dyn Buffer,
        slot: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_native_id_at", in_f);
        self.label_gemv("gemv_id_streamed", rows, in_f, out_f);
        let (name, spv) = crate::gemm::native_id_build_spv(dtype).expect("native id streamed spv");
        let k = self.be.kernel(name, spv, 4, 28);
        let mut push = [0u8; 28];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(slot as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[20..24].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[Self::vkb(x), Self::vkb(x), Self::vkb(ids), Self::vkb(y)],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_native_id_multi`] (slice A4 build-variant: see
    /// `crate::gemm::native_idm_build_spv`). Same BYTE-stride-on-the-pointer convention
    /// as [`Self::linear_native_id_at`]. Mirrors the resident dispatcher's SG routing (m=1
    /// decode, Q6_K/Q5_K/IQ3_S projection band) so a parity test comparing the two at the same
    /// shape lands on the same kernel. [`Self::linear_native_id_multi`] forks here when its weight
    /// buffer is arena-allocated (`w.device_addr()`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_multi_at(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        stride_bytes: u32,
        ids: &dyn Buffer,
        n_used: usize,
        x: &dyn Buffer,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        assert_native_k("linear_native_id_multi_at", in_f);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[16..20].copy_from_slice(&(x_per_slot as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        let bufs = [Self::vkb(x), Self::vkb(x), Self::vkb(ids), Self::vkb(y)];
        // `moe.coopvec`: an F16 expert bank on a VK_NV_cooperative_vector device takes the coopvec
        // build (same push constants and bindings), one invocation per 16 output rows.
        if crate::gemm::moe_f16_coopvec_ok(
            self.be.caps(),
            self.tuning(),
            dtype,
            in_f,
            out_f,
            arena_addr,
            stride_bytes,
        ) {
            let (name, spv) = crate::gemm::native_idm_f16_coopvec_spv();
            self.label_gemv(name, rows, in_f, out_f);
            let k = self.be.kernel(name, spv, 4, 32);
            let groups = crate::gemm::idm_f16_coopvec_groups(rows, n_used, out_f);
            self.math(om::f16_operand(infr_core::DType::F16));
            self.dispatch_wide(k, &bufs, 1, &push, groups);
            return;
        }
        if rows == 1 {
            if let Some(nr) = native_id_sg_choice(dtype, in_f, out_f, self.tuning()) {
                if let Some((name, spv)) =
                    crate::gemm::native_idm_sg_build_spv(dtype, nr, self.sg16())
                {
                    let k = self.be.kernel_sg(name, spv, 4, 32, self.sgp());
                    let groups = (n_used * out_f.div_ceil(nr as usize)) as u32;
                    self.math(om::F32_LINEAR);
                    self.dispatch_wide(k, &bufs, 1, &push, groups);
                    return;
                }
            }
        }
        let (name, spv) =
            crate::gemm::native_idm_build_spv(dtype).expect("native idm streamed spv");
        let k = self.be.kernel(name, spv, 4, 32);
        self.math(om::F32_LINEAR);
        self.dispatch_wide(k, &bufs, 1, &push, (rows * n_used * out_f) as u32);
    }

    /// [`Self::linear_native_id`]'s paged twin: `w` is a `GpuPager` arena (fixed uniform slots, not one
    /// contiguous per-expert tensor) and `lut` a run of per-expert resident SLOT INDICES for
    /// exactly this layer — the kernel sets `w_addr = arena_base + uint64_t(lut[lut_base +
    /// ids[slot_idx]]) * slot_bytes` with the layer-LOCAL expert ids moe_topk produced (no host
    /// global-id rewrite; see `shaders/native_gemv_id.comp`'s `-DPAGED` branch — `lut_base` rides
    /// the otherwise-unused `stride` push slot). `lut` is the session's write-once LUT tape window in the inline paths
    /// (see `MoePagerSession::lut_window`). Always the tree kernel — the SG variant has no paged
    /// build (Q6_K/Q5_K only, gated off; see `native_id_sg_choice`'s doc — a paged model never
    /// reaches that gate today since MoE auto-fit picks the pager only on overflow, but this
    /// keeps the two builds from silently diverging if that changes).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_paged(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        ids: &dyn Buffer,
        slot: usize,
        lut_base: usize,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_native_id_paged", in_f);
        self.label_gemv("gemv_id_paged", rows, in_f, out_f);
        let name =
            crate::linear::native_id_paged_kernel_name(dtype).expect("native id paged kernel");
        let spv = crate::gemm::native_id_paged_build_spv(dtype).expect("native id paged spv");
        let k = self.be.kernel(name, spv, 5, 32);
        let mut push = [0u8; 32];
        push[0..4].copy_from_slice(&(rows as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(slot as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        // Arena base address (lo/hi) + per-slot byte stride: the `-DPAGED` shader reads the arena
        // by device address, not through binding 0 (see native_weight_addr.glsl).
        push[20..24].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[24..28].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&slot_bytes.to_ne_bytes());
        // Binding order MUST match the shader's `-DPAGED` layout (`native_gemv_id.comp`) AND keep
        // `y` last: `dispatch3`'s hazard tracking treats the tail `n_out` buffers as writes and
        // everything before as reads (one contiguous split) — `y` bound before `lut` would get
        // mis-tracked as a read, silently dropping the barrier a later dispatch needs. Binding 0
        // (the old arena SSBO) is now unread by the shader; it takes a harmless filler (`lut`
        // again — a valid, small, read-only buffer) so the descriptor set stays fully written.
        self.math(om::F32_LINEAR);
        self.dispatch_wide(
            k,
            &[
                Self::vkb(lut),
                Self::vkb(x),
                Self::vkb(ids),
                Self::vkb(lut),
                Self::vkb(y),
            ],
            1,
            &push,
            (rows * out_f) as u32,
        );
    }

    /// [`Self::linear_native_id_multi`]'s paged twin — same local-ids + LUT-window hop as
    /// [`Self::linear_native_id_paged`] (`w_addr = arena_base + uint64_t(lut[lut_base + ids[slot]]) *
    /// slot_bytes`), for the decode/small-m all-`n_used`-experts-in-one-dispatch path. Always the
    /// tree kernel (see
    /// [`Self::linear_native_id_paged`]'s doc for why the SG fast path is skipped).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_native_id_multi_paged(
        &self,
        dtype: infr_core::DType,
        arena_addr: u64,
        slot_bytes: u32,
        lut: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        lut_base: usize,
        x: &dyn Buffer,
        x_per_slot: bool,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
        rows: usize,
    ) {
        assert_native_k("linear_native_id_multi_paged", in_f);
        let mut push = [0u8; 36];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&(lut_base as u32).to_ne_bytes());
        push[16..20].copy_from_slice(&(x_per_slot as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&(rows as u32).to_ne_bytes());
        // Arena base address (lo/hi) + per-slot byte stride — see `linear_native_id_paged`.
        push[24..28].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[28..32].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        push[32..36].copy_from_slice(&slot_bytes.to_ne_bytes());
        // `y` last — see `linear_native_id_paged`'s doc on why binding order matters for
        // `dispatch3`'s hazard tracking. Binding 0 (old arena SSBO) is unread; `lut` fills it.
        let bufs = [
            Self::vkb(lut),
            Self::vkb(x),
            Self::vkb(ids),
            Self::vkb(lut),
            Self::vkb(y),
        ];
        let name =
            crate::linear::native_idm_paged_kernel_name(dtype).expect("native idm paged kernel");
        let spv = crate::gemm::native_idm_paged_build_spv(dtype).expect("native idm paged spv");
        let k = self.be.kernel(name, spv, 5, 36);
        self.math(om::F32_LINEAR);
        self.dispatch_wide(k, &bufs, 1, &push, (rows * n_used * out_f) as u32);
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

    /// Multi-slot id-indexed Q4_K dp4a (mmq) GEMV: like `linear_native_id_multi` but using hardware
    /// int8 dot-product against pre-quantized activations (`qa`/`dact`/`sact` from `quant_q8`, shared
    /// across slots). Q4_K weights only. `y` is [n_used, out_f].
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_id_multi_q4k(
        &self,
        w: &dyn Buffer,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        stride: usize,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        let arena_addr = w.device_addr().expect(
            "resident-BDA weight: linear_mmv_id_multi_q4k requires a u64 BDA device address",
        );
        let stride_bytes = expert_stride_bytes(infr_core::DType::Q4K, stride);
        self.linear_mmv_id_multi_q4k_at(
            arena_addr,
            stride_bytes,
            qa,
            dact,
            sact,
            ids,
            n_used,
            y,
            in_f,
            out_f,
        );
    }

    /// `-DSTREAMED` twin of [`Self::linear_mmv_id_multi_q4k`] (slice A4 build-variant: see
    /// `crate::gemm::native_mmv_id_q4k_spv`). Same BYTE-stride-on-the-pointer convention
    /// as [`Self::linear_native_id_at`]; binding 0 takes a small FILLER (`qa`).
    /// [`Self::linear_mmv_id_multi_q4k`] forks here when its weight buffer is arena-allocated
    /// (`w.device_addr()`).
    #[allow(clippy::too_many_arguments)]
    pub fn linear_mmv_id_multi_q4k_at(
        &self,
        arena_addr: u64,
        stride_bytes: u32,
        qa: &dyn Buffer,
        dact: &dyn Buffer,
        sact: &dyn Buffer,
        ids: &dyn Buffer,
        n_used: usize,
        y: &dyn Buffer,
        in_f: usize,
        out_f: usize,
    ) {
        assert_native_k("linear_mmv_id_multi_q4k_at", in_f);
        let k = self.be.kernel(
            "native_mmv_id_q4k",
            crate::gemm::native_mmv_id_q4k_spv(),
            6,
            24,
        );
        let mut push = [0u8; 24];
        push[0..4].copy_from_slice(&(in_f as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(out_f as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_used as u32).to_ne_bytes());
        push[12..16].copy_from_slice(&stride_bytes.to_ne_bytes());
        push[16..20].copy_from_slice(&(arena_addr as u32).to_ne_bytes());
        push[20..24].copy_from_slice(&((arena_addr >> 32) as u32).to_ne_bytes());
        self.math(om::int8(Q8_PLAIN));
        self.dispatch_wide(
            k,
            &[
                Self::vkb(qa),
                Self::vkb(qa),
                Self::vkb(dact),
                Self::vkb(sact),
                Self::vkb(ids),
                Self::vkb(y),
            ],
            1,
            &push,
            (n_used * out_f) as u32,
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

    /// Position-dependent attention temperature over `rows` rows of `n` (`Op::AttnTemp`); in
    /// place allowed (`x` may equal `y`). Refuses an element count past the shader's `uint`
    /// index rather than truncating it.
    #[allow(clippy::too_many_arguments)]
    pub fn attn_temp(
        &self,
        x: &dyn Buffer,
        y: &dyn Buffer,
        rows: usize,
        n: usize,
        pos: u32,
        floor_scale: u32,
        scale: f32,
        offset: u32,
    ) -> Result<()> {
        let Some(total) = rows.checked_mul(n).and_then(|t| u32::try_from(t).ok()) else {
            return Err(be(format!(
                "attn_temp: {rows} rows of {n} elements exceed attn_temp.comp's u32 element index"
            )));
        };
        let k = self
            .be
            .kernel("attn_temp", crate::gemm::attn_temp_spv(), 2, 24);
        let mut pc = Vec::with_capacity(24);
        for w in [n as u32, total, pos, floor_scale, scale.to_bits(), offset] {
            pc.extend_from_slice(&w.to_ne_bytes());
        }
        self.neutral();
        self.dispatch_wide(k, &[Self::vkb(x), Self::vkb(y)], 1, &pc, total.div_ceil(64));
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

#[cfg(test)]
mod chunk_math_tests {
    //! Pure geometry tests for the chunked-dispatch split (`bda_out_f_chunks`) — no GPU. Proves the
    //! output-row chunking stays under both u32 addressing caps, covers every row exactly once,
    //! keeps chunk starts binding-offset aligned, and fails loudly (never loops) on an un-chunkable
    //! single row. This is the math a `>= 2^32`-element lm_head/embed relies on to run at all.
    use super::{bda_out_f_chunks, OutRowChunk, BDA_CHUNK_ROW_ALIGN};
    use infr_core::DType;

    const CAP: u64 = 1 << 32; // the production element/byte cap

    fn assert_covers(
        chunks: &[OutRowChunk],
        out_f: usize,
        in_f: usize,
        dtype: DType,
        byte_cap: u64,
    ) {
        let (be, bb) = infr_gguf::block_layout(dtype);
        let row_bytes = ((in_f / be) * bb) as u64;
        // Contiguous, gap-free cover of [0, out_f) with aligned, cap-respecting chunks.
        let mut next = 0usize;
        for c in chunks {
            assert_eq!(c.o0, next, "chunks must be contiguous");
            assert_eq!(
                c.o0 % BDA_CHUNK_ROW_ALIGN,
                0,
                "chunk start must be row-aligned"
            );
            assert_eq!(
                c.byte_off,
                (c.o0 as u64) * row_bytes,
                "byte_off = o0 * row_bytes"
            );
            assert!(c.n >= 1);
            assert!(
                (c.n as u64) * (in_f as u64) < CAP,
                "chunk elements under the cap"
            );
            assert!(
                (c.n as u64) * row_bytes < byte_cap,
                "chunk bytes under the cap"
            );
            next += c.n;
        }
        assert_eq!(
            next, out_f,
            "chunks must cover every output row exactly once"
        );
    }

    #[test]
    fn whole_tensor_is_one_chunk_at_production_caps() {
        // A real 151936-vocab x 5120 lm_head (778M elems, ~1.5 GiB Q4_K) fits under both caps: one
        // chunk, byte_off 0 — byte-identical to the unchunked dispatch. Every shipping model.
        let c = bda_out_f_chunks(DType::Q4K, 5120, 151936, 0, CAP, CAP).unwrap();
        assert_eq!(
            c,
            vec![OutRowChunk {
                o0: 0,
                n: 151936,
                byte_off: 0
            }]
        );
    }

    #[test]
    fn breaching_lm_head_splits_and_covers() {
        // 262144-vocab x 16384 hidden = 4.295G elems (> 2^32) at Q4_K (~2.3 GiB, under the byte
        // cap): the first plausible real breach. Must split on element boundaries and cover fully.
        let (in_f, out_f) = (16384, 262144);
        let c = bda_out_f_chunks(DType::Q4K, in_f, out_f, 0, CAP, CAP).unwrap();
        assert!(c.len() >= 2, "a 4.3G-element tensor must split");
        assert_covers(&c, out_f, in_f, DType::Q4K, CAP);
    }

    #[test]
    fn exact_cap_and_one_below() {
        // `< cap` is strict: a whole-tensor element count of exactly 2^32 splits; 2^32 - align does
        // not. Use F16 (1 elem/row-unit) with in_f == align so out_f is the element count / align.
        let in_f = BDA_CHUNK_ROW_ALIGN; // 64
        let at_cap = (CAP / in_f as u64) as usize; // out_f * in_f == 2^32 exactly
        let split = bda_out_f_chunks(DType::F16, in_f, at_cap, 0, CAP, u64::MAX).unwrap();
        assert!(split.len() >= 2, "exactly-at-cap must split");
        assert_covers(&split, at_cap, in_f, DType::F16, u64::MAX);
        // One aligned group of rows below the cap still fits in a single chunk.
        let below = bda_out_f_chunks(DType::F16, in_f, at_cap - in_f, 0, CAP, u64::MAX).unwrap();
        assert_eq!(below.len(), 1);
    }

    #[test]
    fn one_over_cap_splits() {
        let in_f = 1024usize;
        let out_f = (CAP / in_f as u64) as usize + 1; // one row past 2^32 elements
        let c = bda_out_f_chunks(DType::F16, in_f, out_f, 0, CAP, u64::MAX).unwrap();
        assert!(c.len() >= 2);
        assert_covers(&c, out_f, in_f, DType::F16, u64::MAX);
    }

    #[test]
    fn non_divisible_row_count_has_remainder_tail() {
        // A forced-small cap that yields max_rows = 640, out_f = 2000 → 640,640,640,80.
        let (in_f, out_f) = (1024usize, 2000usize);
        let elem_cap = 640 * 1024 + 5; // by_elem floor(645/1024*... )-> 640 rows
        let c = bda_out_f_chunks(DType::F16, in_f, out_f, 0, elem_cap as u64, u64::MAX).unwrap();
        assert_covers(&c, out_f, in_f, DType::F16, u64::MAX);
        assert_eq!(
            c.last().unwrap().n,
            out_f % 640,
            "the tail chunk is the remainder"
        );
        assert!(c.last().unwrap().n < 640);
    }

    #[test]
    fn byte_cap_binds_before_element_cap_for_f16() {
        // F16 is 2 bytes/elem, so the 4 GiB byte cap trips at 2^31 elements — half the element cap.
        // With the element cap lifted, chunking is driven purely by bytes.
        let (in_f, out_f) = (2048usize, 1_500_000usize); // 3.07G elems, 6.14 GiB
        let c = bda_out_f_chunks(DType::F16, in_f, out_f, 0, u64::MAX, CAP).unwrap();
        assert!(
            c.len() >= 2,
            "the byte cap must force a split even below the element cap"
        );
        assert_covers(&c, out_f, in_f, DType::F16, CAP);
    }

    #[test]
    fn single_row_too_big_errors_no_infinite_loop() {
        // A single row that already breaches (in_f itself past the element cap) is un-chunkable —
        // it must Err, not loop forever trying to fit a zero-row chunk.
        let huge_in_f = (CAP as usize) + 4096; // one row >= 2^32 elements
        assert!(bda_out_f_chunks(DType::F16, huge_in_f, 10, 0, CAP, u64::MAX).is_err());
        // Same guard under a forced-tiny cap smaller than one aligned group of rows.
        assert!(bda_out_f_chunks(DType::F16, 4096, 10, 0, 4096, u64::MAX).is_err());
    }

    #[test]
    fn nonzero_slice_offset_on_breach_errors() {
        // A breaching tensor with a nonzero within-tensor slice offset (fused-QKV) is unsupported:
        // the chunk base folds into the arena address, so mixing the two must fail loudly rather
        // than mis-address. At the default caps no such tensor exists (only lm_head/embed breach,
        // at w_base 0); a lowered cap can make a sliced weight breach.
        let out_f = (CAP / 1024) as usize + 1;
        assert!(bda_out_f_chunks(DType::F16, 1024, out_f, 512, CAP, u64::MAX).is_err());
        // A nonzero offset on a NON-breaching tensor is fine (the common fused-QKV case).
        assert!(bda_out_f_chunks(DType::F16, 1024, 4096, 512, CAP, CAP).is_ok());
    }

    #[test]
    fn in_f_not_block_multiple_errors() {
        // A row that isn't a whole number of blocks would mis-map byte offsets — reject.
        assert!(bda_out_f_chunks(DType::Q4K, 100, 4096, 0, CAP, CAP).is_err());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::{backend::BufferUsage, Backend};

    thread_local! {
        /// Overrides `Recorder::split_point_x` on this test thread.
        pub(super) static WIDE_SPLIT_AT: std::cell::Cell<Option<u32>> =
            const { std::cell::Cell::new(None) };
        /// How many `dispatch_wide` calls on this test thread took the 2-D split.
        pub(super) static WIDE_SPLITS: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
        /// Overrides the `maxStorageBufferRange` `Recorder::vkb` holds a sub-tensor bind to.
        pub(super) static VKB_RANGE_CAP: std::cell::Cell<Option<u64>> =
            const { std::cell::Cell::new(None) };
    }

    /// The grid `quant_q8`/`quant_q8_gather` are dispatched at is sized by
    /// [`QUANT_Q8_BLOCKS_PER_WG`]; the shader indexes its blocks by its own copy of the number.
    #[test]
    fn quant_q8_blocks_per_wg_matches_shader() {
        let src = include_str!("../shaders/quant_q8.comp");
        let want = format!("#define QUANT_Q8_BLOCKS_PER_WG {QUANT_Q8_BLOCKS_PER_WG}u");
        assert!(src.contains(&want), "quant_q8.comp lacks `{want}`");
    }

    #[test]
    fn rope_wg_matches_shader() {
        let src = include_str!("../shaders/rope.comp");
        let want = format!("layout(local_size_x = {ROPE_WG}, local_size_y = 1, local_size_z = 1)");
        assert!(src.contains(&want), "rope.comp lacks `{want}`");
    }

    #[test]
    fn attention_wg_matches_shader() {
        let src = include_str!("../shaders/attn.comp");
        let want =
            format!("layout(local_size_x = {ATTENTION_WG}, local_size_y = 1, local_size_z = 1)");
        assert!(src.contains(&want), "attn.comp lacks `{want}`");
    }

    #[test]
    fn splitk_reduce_wg_matches_shader() {
        let src = include_str!("../shaders/splitk_reduce.comp");
        let want = format!(
            "layout(local_size_x = {SPLITK_REDUCE_WG}, local_size_y = 1, local_size_z = 1)"
        );
        assert!(src.contains(&want), "splitk_reduce.comp lacks `{want}`");
    }

    /// `splitk_reduce.comp` against a host emulation of its in-order f32 plane sum, bit for bit.
    /// The planes mix magnitudes so order matters.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn splitk_reduce_matches_its_host_sum() {
        let (splits, n_elems) = (8usize, 4096usize);
        let be = VulkanBackend::new().unwrap();
        let mut rng = rngr::Lcg32::new(0x9e37_79b9);
        let parts: Vec<f32> = (0..splits * n_elems)
            .map(|i| {
                let v = (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32 - 0.25;
                if i / n_elems == 0 {
                    v * 1e4
                } else {
                    v
                }
            })
            .collect();
        let want: Vec<f32> = (0..n_elems)
            .map(|i| (0..splits).fold(0f32, |a, s| a + parts[s * n_elems + i]))
            .collect();
        let reversed: Vec<f32> = (0..n_elems)
            .map(|i| {
                (0..splits)
                    .rev()
                    .fold(0f32, |a, s| a + parts[s * n_elems + i])
            })
            .collect();
        assert!(
            want.iter().zip(&reversed).any(|(a, b)| a != b),
            "the planes do not separate the two orders"
        );
        let pb = be.alloc(parts.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(pb.as_ref(), bytemuck::cast_slice(&parts))
            .unwrap();
        let out = be.alloc(n_elems * 4, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        let k = be.kernel("splitk_reduce", crate::gemm::splitk_reduce_spv(), 2, 12);
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        push[4..8].copy_from_slice(&(splits as u32).to_ne_bytes());
        push[8..12].copy_from_slice(&(n_elems as u32).to_ne_bytes());
        rec.dispatch_wide(
            k,
            &[Recorder::vkb(pb.as_ref()), Recorder::vkb(out.as_ref())],
            1,
            &push,
            (n_elems as u32).div_ceil(SPLITK_REDUCE_WG as u32),
        );
        rec.finish().unwrap();
        let mut got = vec![0f32; n_elems];
        be.download(out.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let differ = got
            .iter()
            .zip(want.iter())
            .filter(|(g, w)| g.to_bits() != w.to_bits())
            .count();
        assert_eq!(
            differ, 0,
            "splitk_reduce: {differ} of {n_elems} differ from its host sum"
        );
    }

    #[test]
    fn moe_ep_band_remap_wg_matches_shader() {
        let src = include_str!("../shaders/moe_ep_band_remap.comp");
        let want = format!(
            "layout(local_size_x = {MOE_EP_BAND_REMAP_WG}, local_size_y = 1, local_size_z = 1)"
        );
        assert!(src.contains(&want), "moe_ep_band_remap.comp lacks `{want}`");
    }

    #[test]
    fn quant_q8_lo_div_matches_shader() {
        let src = include_str!("../shaders/quant_lo.glsl");
        let want = format!("#define QUANT_Q8_LO_DIV {QUANT_Q8_LO_DIV:.1}");
        assert!(src.contains(&want), "quant_lo.glsl lacks `{want}`");
    }

    #[test]
    fn quant_q8_hi_ratio_matches_shader() {
        let src = include_str!("../shaders/quant_q8.comp");
        let want = format!("#define QUANT_Q8_HI_RATIO {QUANT_Q8_HI_RATIO:.1}");
        assert!(src.contains(&want), "quant_q8.comp lacks `{want}`");
    }

    /// A backend built on an EXPLICIT Vulkan kernel-tier configuration.
    ///
    /// This is what replaced `EnvGuard::with([("INFR_NO_FLASH_WARP", "1"), …])` in every test
    /// below: the tier knobs are a VALUE handed to `VulkanBackend::new_with`, so nothing is
    /// process-global, nothing has to be restored, and two backends with different tiers can be
    /// live at once (R7). The cost is one device per configuration — these tests already built one
    /// per case. The device is still the one `INFR_DEV` names (see `crate::test_config`).
    fn be_with(f: impl FnOnce(&mut infr_core::config::VulkanCfg)) -> VulkanBackend {
        let mut cfg = crate::test_config();
        f(&mut cfg.kernels.vulkan);
        VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
    }

    /// `be_with` must bind the device `INFR_DEV` names, as `VulkanBackend::new` does. Only
    /// observable with `INFR_DEV` naming a device other than the discrete default.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn be_with_honours_infr_dev() {
        let want = VulkanBackend::new().unwrap().capabilities().name;
        assert_eq!(be_with(|_| {}).capabilities().name, want);
    }

    /// `kernels.vulkan.force_wave64` puts a device that can pin 32 on the wave64 path a GCN part
    /// takes: no cooperative-matrix tier, the subgroup range a wave64-only part reports, and a
    /// subgroup reduction (rmsnorm: `subgroupAdd`, `subgroupElect`, `gl_SubgroupID`,
    /// `gl_NumSubgroups`) still matching the host. Skips on a device that cannot pin 64.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn force_wave64_takes_the_wave64_path() {
        let c = VulkanBackend::new().unwrap().capabilities();
        if !(c.subgroup_min <= 64 && 64 <= c.subgroup_max) {
            eprintln!(
                "skipped: subgroup range [{}, {}]",
                c.subgroup_min, c.subgroup_max
            );
            return;
        }
        let be = be_with(|v| v.force_wave64 = true);
        assert!(be.shared.wave64);
        let c = be.capabilities();
        assert_eq!((c.subgroup_min, c.subgroup_max), (64, 64));
        assert_eq!(
            (c.coopmat_f16, c.coopmat_f8, c.coopmat_i8, c.coopmat_bf16),
            (None, None, None, None),
            "a coopmat fragment spans the whole 64-lane subgroup"
        );
        assert!(
            !c.f4_coopmat,
            "a coopmat fragment spans the whole 64-lane subgroup"
        );
        // 3 rows of 1000: every 256-lane workgroup reduces across all of its subgroups.
        let (rows, dim, eps) = (3usize, 1000usize, 1e-5f32);
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i * 37 % 101) as f32) * 0.02 - 1.0)
            .collect();
        let w: Vec<f32> = (0..dim).map(|i| 1.0 + (i % 7) as f32 * 0.05).collect();
        let got = be.rmsnorm(&x, &w, rows, dim, eps).unwrap();
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let ms = row.iter().map(|v| v * v).sum::<f32>() / dim as f32;
            let scale = 1.0 / (ms + eps).sqrt();
            for i in 0..dim {
                let want = row[i] * scale * w[i];
                let g = got[r * dim + i];
                assert!((g - want).abs() < 1e-4, "row {r} col {i}: {g} vs {want}");
            }
        }
    }

    /// `Recorder::vkb` refuses to bind a resident-BDA sub-tensor whose range passes the device's
    /// `maxStorageBufferRange` — a VUID violation whose consequence is whatever the driver does
    /// with the descriptor — and binds the same tensor once the limit covers it.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn vkb_refuses_a_sub_tensor_past_the_storage_range() {
        let be = be_with(|_| {});
        let w = be.bda_weight_alloc_for_test(4096).unwrap();
        let bind_at = |cap: u64| {
            VKB_RANGE_CAP.with(|c| c.set(Some(cap)));
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                Recorder::vkb(w.as_ref()).range
            }));
            VKB_RANGE_CAP.with(|c| c.set(None));
            r
        };
        assert_eq!(bind_at(4096).expect("a range within the limit binds"), 4096);
        let err = bind_at(1024).expect_err("a range past the limit must be refused");
        let msg = err
            .downcast_ref::<String>()
            .map(String::as_str)
            .unwrap_or_default();
        assert!(msg.contains("maxStorageBufferRange (1024)"), "{msg}");
    }

    /// A device whose compute limits hold the 256-thread `rmsnorm` but not the 1024-wide
    /// `rmsnorm_wide` decodes a wide hidden norm (`rows == 1`, `dim >= 2048`) on the narrow kernel
    /// — the selection asks the same predicate the pipeline build enforces — and gets the right
    /// answer, where choosing the wide kernel regardless would be refused at build.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn rmsnorm_falls_back_to_the_narrow_kernel_on_a_small_device() {
        let be = be_with(|_| {});
        let small = crate::caps::KernelLimits {
            workgroup_invocations: 256,
            workgroup_size: [256, 256, 64],
            ..be.shared.kernel_limits
        };
        assert!(!small.admits(crate::gemm::rmsnorm_wide_spv()));
        assert!(small.admits(crate::gemm::rmsnorm_spv()));
        let (dim, eps) = (4096usize, 1e-6f32);
        let x: Vec<f32> = (0..dim).map(|i| ((i % 23) as f32 - 11.0) * 0.07).collect();
        let w: Vec<f32> = (0..dim).map(|i| 1.0 + (i % 7) as f32 * 0.01).collect();
        let (bx, bw) = (upf32(&be, &x), upf32(&be, &w));
        let by = be.alloc(dim * 4, BufferUsage::Readback).unwrap();
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(Some(small)));
        let rec = be.recorder().unwrap();
        rec.rmsnorm(bx.as_ref(), bw.as_ref(), by.as_ref(), 1, dim, eps);
        rec.finish().unwrap();
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        let mut got = vec![0f32; dim];
        be.download(by.as_ref(), bytemuck::cast_slice_mut(&mut got))
            .unwrap();
        let ms = x.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>() / dim as f64;
        let inv = 1.0 / (ms + f64::from(eps)).sqrt();
        let err = got
            .iter()
            .zip(x.iter().zip(&w))
            .map(|(g, (xv, wv))| (f64::from(*g) - f64::from(*xv) * inv * f64::from(*wv)).abs())
            .fold(0f64, infr_testkit::nan_max64);
        assert!(err < 1e-5, "narrow rmsnorm at dim {dim}: max_err={err:e}");
    }

    /// A kernel refused at build panics (the infallible `kernel` surface, B98) WITHOUT poisoning
    /// the kernel cache: the next kernel request still builds. A panic under the cache lock would
    /// have turned every later request in the process into a `PoisonError` panic.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_refused_kernel_does_not_poison_the_kernel_cache() {
        let be = be_with(|_| {});
        let floor = crate::caps::KernelLimits {
            workgroup_invocations: 128,
            workgroup_size: [128, 128, 64],
            ..be.shared.kernel_limits
        };
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(Some(floor)));
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            be.kernel_sg("rmsnorm_wide", crate::gemm::rmsnorm_wide_spv(), 3, 12, 32)
        }));
        crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
        assert!(
            refused.is_err(),
            "a 1024-wide kernel on a 128-wide device must be refused"
        );
        let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            be.kernel_sg("rmsnorm", crate::gemm::rmsnorm_spv(), 3, 12, 32)
        }));
        assert!(
            built.is_ok(),
            "the kernel cache was left poisoned by the refused build"
        );
    }

    /// A device whose compute limits sit at Vulkan's floor cannot run `rmsnorm_wide`'s workgroup;
    /// the pipeline build refuses it by name, before any Vulkan object exists, rather than handing
    /// the driver a module the spec forbids on that device.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn a_workgroup_past_the_device_limit_is_refused_by_name() {
        let be = be_with(|_| {});
        let floor = crate::caps::KernelLimits {
            workgroup_invocations: 128,
            workgroup_size: [128, 128, 64],
            ..be.shared.kernel_limits
        };
        let err = crate::ops::try_make_compute_kernel(
            &be.shared.device,
            be.shared.pipeline_cache,
            "rmsnorm_wide",
            crate::gemm::rmsnorm_wide_spv(),
            3,
            12,
            Some(32),
            be.shared.push_descriptor.is_some(),
            floor,
            false,
            be.shared.wave64,
        )
        .err()
        .expect("a 1024-wide workgroup on a 128-wide device must be refused")
        .to_string();
        assert!(
            err.contains("rmsnorm_wide") && err.contains("maxComputeWorkGroupSize[x]"),
            "{err}"
        );
    }

    /// The prefill MMQ / int8-coopmat GEMMs floor K to whole 32-element blocks in the shader, so
    /// an off-grid K must be refused at the entry point rather than silently dropping its tail
    /// (or, below one block, producing zeros). Each entry is called with an off-grid `k` and must
    /// panic with `assert_native_k`'s message before anything is dispatched.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn mmq_gemm_entries_reject_off_grid_k() {
        use infr_core::DType;
        let be = be_with(|_| {});
        let buf = || be.alloc(1 << 16, BufferUsage::KvCache).unwrap();
        let (qa, dact, sact, w, c, aux) = (buf(), buf(), buf(), buf(), buf(), buf());
        let (qa, dact, sact, w, c, aux) = (
            qa.as_ref(),
            dact.as_ref(),
            sact.as_ref(),
            w.as_ref(),
            c.as_ref(),
            aux.as_ref(),
        );
        let addr = w.device_addr().unwrap();
        let (m, k, n) = (1, 16usize, 64);
        assert!(
            !k.is_multiple_of(32),
            "k must be off the 32-element block grid"
        );
        let rec = be.recorder().unwrap();
        type Call<'a> = Box<dyn Fn() + 'a>;
        let entries: Vec<(&str, Call)> = vec![
            (
                "matmul_mmq_q4k",
                Box::new(|| rec.matmul_mmq_q4k(qa, dact, sact, w, 0, c, m, k, n)),
            ),
            (
                "matmul_mmq_q6k",
                Box::new(|| rec.matmul_mmq_q6k(qa, dact, w, 0, c, m, k, n)),
            ),
            (
                "matmul_mmq_at",
                Box::new(|| rec.matmul_mmq_at(DType::Q8_0, qa, dact, sact, addr, 0, c, m, k, n)),
            ),
            (
                "matmul_i8cm_q8_0",
                Box::new(|| rec.matmul_i8cm_q8_0(qa, dact, w, 0, c, m, k, n)),
            ),
            (
                "matmul_i8cm_q8_0_at",
                Box::new(|| rec.matmul_i8cm_q8_0_at(qa, dact, addr, 0, c, m, k, n)),
            ),
            (
                "matmul_i8cm_q8_0_rowscale",
                Box::new(|| rec.matmul_i8cm_q8_0_rowscale(qa, dact, w, 0, c, m, k, n)),
            ),
            (
                "matmul_mmq_experts",
                Box::new(|| {
                    rec.matmul_mmq_experts(
                        DType::Q8_0,
                        "test",
                        qa,
                        dact,
                        None,
                        w,
                        0,
                        k * n,
                        aux,
                        aux,
                        c,
                        m,
                        k,
                        n,
                        1,
                        1,
                    )
                }),
            ),
            (
                "matmul_mmq_experts_paged",
                Box::new(|| {
                    rec.matmul_mmq_experts_paged(
                        DType::Q8_0,
                        "test",
                        qa,
                        dact,
                        None,
                        addr,
                        1 << 12,
                        aux,
                        0,
                        aux,
                        aux,
                        c,
                        m,
                        k,
                        n,
                        1,
                        1,
                    )
                }),
            ),
        ];
        for (name, call) in &entries {
            let err = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call))
                .expect_err(&format!("{name}: K = {k} was dispatched"));
            let msg = err
                .downcast_ref::<String>()
                .map(String::as_str)
                .unwrap_or_default();
            assert!(
                msg.contains("native-block K must be a nonzero multiple of 32"),
                "{name}: panicked for another reason: {msg}"
            );
        }
        drop(entries);
        rec.finish().unwrap();
    }

    /// Every flat elementwise dispatcher must go through `dispatch_wide`, and its shader must
    /// recover the flat index from the 2-D grid: a grid past `maxComputeWorkGroupCount[0]` is
    /// otherwise rejected or truncated by a driver that enforces the guaranteed minimum (ANV).
    /// With the split point lowered so these small grids split, each op must take the split and
    /// write exactly the bytes the unsplit grid writes. Every buffer carries `GUARD` sentinel bytes
    /// past its declared size, which must come back unchanged from both runs: a padding workgroup
    /// of the split grid that wrote past the logical end of an output sized to it lands there.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn elementwise_ops_split_wide_grids() {
        use infr_core::DType;
        use std::cell::Cell;
        // Lowered split point. `n_split > 0` below proves each case's grid exceeded it.
        const SPLIT_AT: u32 = 3;
        // Not a multiple of the workgroup width or of `SPLIT_AT`, so the split grid has a ragged
        // last workgroup and padding workgroups after it.
        const N: usize = 64 * 10 + 5;
        // Row-shaped cases. The rope family and `attention` take ROWS tokens of W heads: one
        // thread per (token, head) pair in `ROPE_WG`- / `ATTENTION_WG`-wide workgroups, so their
        // grid is N threads like the elementwise kernels'. Both runs here use one grid, so a grid
        // sized short of the pairs leaves the same rows unwritten in both and passes:
        // `rope_recorder_matches_host` and `attention_recorder_matches_host` hold the sizing to a
        // host reference.
        const ROWS: usize = 5;
        const W: usize = 129;
        const _: () = assert!(ROWS * W == N);
        // The 256-wide kernels need more elements for a grid of the same width.
        const N256: usize = 256 * 10 + 5;
        // Block-per-thread KV quantizers: one thread per 32- or 128-element block.
        const NQ4: usize = 32 * N;
        const NT: usize = 128 * N;
        // One workgroup per 32-element block.
        const NQ8: usize = 32 * 11;
        // `quant_q8`: QUANT_Q8_BLOCKS_PER_WG blocks per workgroup, the last workgroup ragged.
        const NQ8B: usize = 32 * (QUANT_Q8_BLOCKS_PER_WG * 4 + 3);
        // Workgroup-per-unit kernels (attn_kv, qk_norm_rope, linear_bf16).
        const HD: usize = 64;
        const UNITS: usize = 5;
        // `linear_f32_mo` outputs.
        const N_MO: usize = 4 * 10 + 3;
        // `hadamard`: a workgroup per chunk of blocks, three blocks per row, so the last chunk
        // is ragged.
        const HAD_BLOCK: usize = 64;
        const HAD_N: usize = 3 * HAD_BLOCK;
        // `deltanet_gates_seq` runs one thread per (row, value head) in 256-wide workgroups.
        const DN_ROWS: usize = 3 * 256 / 4 + 1;
        // Sentinel bytes after every buffer's declared size.
        const GUARD: usize = 1024;
        const SENTINEL: u32 = 0xDEAD_BEEF;

        enum Fill {
            Data,
            Zero,
            // `i` at word `i`: distinct expert ids and offsets for `moe_bucket_scatter`.
            Iota,
        }
        use BufferUsage::{Activations as Act, KvCache as Kv};
        type Op = Box<dyn Fn(&Recorder, &[&dyn Buffer])>;
        type Bufs = Vec<(usize, Fill, BufferUsage)>;
        let f = |n: usize| (n * 4, Fill::Data, Act);
        let mut cases: Vec<(&str, Bufs, Op)> = vec![
            (
                "add",
                vec![f(N), f(N), f(N)],
                Box::new(|r, b| r.add(b[0], b[1], b[2], N)),
            ),
            (
                "add_scaled",
                vec![f(N), f(N)],
                Box::new(|r, b| r.add_scaled(b[0], b[1], 0.5, N)),
            ),
            ("scale", vec![f(N)], Box::new(|r, b| r.scale(b[0], 1.5, N))),
            (
                "softcap",
                vec![f(N), f(N)],
                Box::new(|r, b| r.softcap(b[0], b[1], 2.0, N)),
            ),
            (
                "add_bias",
                vec![f(N), f(W), f(N)],
                Box::new(|r, b| r.add_bias(b[0], b[1], b[2], ROWS, W)),
            ),
            (
                "mul_vec",
                vec![f(N), f(W), f(N)],
                Box::new(|r, b| r.mul_vec(b[0], b[1], b[2], ROWS, W)),
            ),
            (
                "hadamard",
                vec![f(ROWS * HAD_N), f(HAD_N), f(ROWS * HAD_N)],
                Box::new(|r, b| {
                    r.hadamard(b[0], b[1], b[2], ROWS, HAD_N, HAD_BLOCK, true)
                        .unwrap()
                }),
            ),
            (
                "attn_temp",
                vec![f(N), f(N)],
                Box::new(|r, b| r.attn_temp(b[0], b[1], ROWS, W, 5, 2, 0.1, 1).unwrap()),
            ),
            (
                "moe_shared_expert_add",
                vec![f(N), f(N), f(ROWS), f(N)],
                Box::new(|r, b| r.moe_shared_expert_add(b[0], b[1], b[2], b[3], ROWS, W)),
            ),
            (
                "add_scaled_id",
                vec![f(N), f(4), f(N)],
                Box::new(|r, b| r.add_scaled_id(b[0], b[1], 2, b[2], N)),
            ),
            (
                "silu_mul",
                vec![f(N), f(N), f(N)],
                Box::new(|r, b| r.silu_mul(b[0], b[1], b[2], N, None)),
            ),
            (
                "gelu_mul_off",
                vec![f(N), f(N), f(N)],
                Box::new(|r, b| r.gelu_mul_off(b[0], b[1], 0, 0, N, 0, 0, 0, b[2], N)),
            ),
            (
                "silu_mul_fused",
                vec![f(2 * N), f(N)],
                Box::new(|r, b| r.silu_mul_fused(b[0], b[1], ROWS, W, None)),
            ),
            (
                "gelu_mul_fused",
                vec![f(2 * N), f(N)],
                Box::new(|r, b| r.gelu_mul_fused(b[0], b[1], ROWS, W, None)),
            ),
            (
                "mul_sigmoid",
                vec![f(N), f(N), f(N)],
                Box::new(|r, b| r.mul_sigmoid(b[0], b[1], b[2], N, 0, 0, 0)),
            ),
            (
                "copy_strided",
                vec![f(N256), f(N256)],
                Box::new(|r, b| r.copy_strided(b[0], b[1], 5, 513, 0, 513, 0, 513)),
            ),
            (
                "gather_i32",
                vec![f(W), (ROWS * 4, Fill::Zero, Act), f(N)],
                Box::new(|r, b| r.gather_i32(b[0], b[1], b[2], ROWS, W)),
            ),
            (
                "hyper_pre",
                vec![f(N * 2), f(ROWS * 2), f(N)],
                Box::new(|r, b| r.hyper_pre(b[0], b[1], b[2], ROWS as u32, 2, W as u32)),
            ),
            (
                "hyper_post",
                vec![f(N), f(N * 2), f(ROWS * 2), f(ROWS * 4), f(N * 2)],
                Box::new(|r, b| {
                    r.hyper_post(b[0], b[1], b[2], b[3], b[4], ROWS as u32, 2, W as u32)
                }),
            ),
            (
                "moe_weight_scale",
                vec![f(N), f(ROWS)],
                Box::new(|r, b| r.moe_weight_scale(b[0], b[1], ROWS, W)),
            ),
            (
                "moe_scatter_reduce",
                vec![f(W), f(1), (ROWS * 2 * 4, Fill::Zero, Act), f(N)],
                Box::new(|r, b| r.moe_scatter_reduce(b[0], b[1], b[2], b[3], ROWS, W, 2, false)),
            ),
            (
                "moe_bucket_count",
                vec![(N * 4, Fill::Zero, Act), (4, Fill::Zero, Act)],
                Box::new(|r, b| r.moe_bucket_count(b[0], b[1], N)),
            ),
            (
                "quant_q8",
                vec![f(NQ8B), f(NQ8B), f(NQ8B), f(NQ8B)],
                Box::new(|r, b| r.quant_q8(b[0], b[1], b[2], b[3], 1, NQ8B)),
            ),
            (
                "quant_q8_gather",
                vec![f(NQ8B), (4, Fill::Zero, Act), f(NQ8B), f(NQ8B), f(NQ8B)],
                Box::new(|r, b| r.quant_q8_gather(b[0], b[1], b[2], b[3], b[4], 1, NQ8B)),
            ),
            (
                "store_f16_off",
                vec![f(N), f(N)],
                Box::new(|r, b| r.store_f16_off(b[0], b[1], N, 0, 0)),
            ),
            (
                "store_kv_dense",
                vec![f(N), (N * 4, Fill::Data, Kv)],
                Box::new(|r, b| r.store_kv_dense(DType::F32, b[0], b[1], N, 0, false)),
            ),
            (
                "quant_kv",
                vec![f(NQ4), (NQ4, Fill::Data, Kv)],
                Box::new(|r, b| r.quant_kv(DType::Q4_0, b[0], b[1], NQ4, 0, false)),
            ),
            (
                "dequant_kv_f16",
                vec![(NQ4, Fill::Data, Kv), f(NQ4)],
                Box::new(|r, b| r.dequant_kv_f16(DType::Q4_0, b[0], b[1], NQ4)),
            ),
            (
                "dequant_q8_f16",
                vec![(N * 8, Fill::Data, Kv), f(N)],
                Box::new(|r, b| r.dequant_q8_f16(b[0], b[1], N, N * 4)),
            ),
            (
                "quant_turbo",
                vec![f(NT), (NT, Fill::Data, Kv)],
                Box::new(|r, b| r.quant_turbo(DType::Turbo3, b[0], b[1], NT, 0, false)),
            ),
            (
                "dequant_turbo_f16",
                vec![(NT, Fill::Data, Kv), f(NT)],
                Box::new(|r, b| r.dequant_turbo_f16(DType::Turbo3, b[0], b[1], NT)),
            ),
            (
                "store_q8",
                vec![f(NQ8), (NQ8 * 17 / 16, Fill::Data, Kv)],
                Box::new(|r, b| r.store_q8(b[0], b[1], NQ8, 0, NQ8, false, 0)),
            ),
            (
                "store_q8_dyn",
                vec![
                    f(NQ8),
                    (8, Fill::Zero, Act),
                    (NQ8 * 17 / 16, Fill::Data, Kv),
                ],
                Box::new(|r, b| r.store_q8_dyn(b[0], b[1], b[2], NQ8, NQ8, false)),
            ),
            (
                "store_f16_off_at",
                vec![f(N), (N * 2, Fill::Data, Kv)],
                Box::new(|r, b| {
                    let a = b[1].device_addr().unwrap();
                    r.store_f16_off_at(b[0], b[1], a, N, 0, 0)
                }),
            ),
            (
                "store_f16_dyn_at",
                vec![f(N), (8, Fill::Zero, Act), (N * 2, Fill::Data, Kv)],
                Box::new(|r, b| {
                    let a = b[2].device_addr().unwrap();
                    r.store_f16_dyn_at(b[0], b[1], b[2], a, N, 1)
                }),
            ),
            (
                "store_f16_dyn",
                vec![f(N), (8, Fill::Zero, Act), (N * 2, Fill::Data, Act)],
                Box::new(|r, b| r.store_f16_dyn(b[0], b[1], b[2], N, 1)),
            ),
            (
                "conv1d_silu_par+conv1d_shift",
                // The batch form needs rows >= kconv - 1; both passes then span N256 channels.
                vec![
                    f(3 * N256),
                    (4 * 4 * N256, Fill::Data, Kv),
                    f(3 * N256),
                    f(3 * N256),
                ],
                Box::new(|r, b| {
                    let a = b[1].device_addr().unwrap();
                    r.conv1d_silu_batch_at(b[0], a, b[2], b[3], 3, N256, 4)
                }),
            ),
            (
                "deltanet_norm+deltanet_gates_seq",
                {
                    // `deltanet_seq` needs kd = 128; the norm (one workgroup per row and key
                    // head) and gates passes are the ones under test.
                    let (rows, nv, kd, vd) = (DN_ROWS, 4, 128, DN_SEQ_NCOL);
                    let rn = rows * nv;
                    vec![
                        f(rows * kd),
                        f(rows * kd),
                        f(rn * vd),
                        f(rn),
                        f(rn),
                        f(nv),
                        f(nv),
                        f(nv * kd * vd),
                        f(rn * vd),
                        f(rows * kd),
                        f(rows * kd),
                        f(rn),
                        f(rn),
                    ]
                },
                Box::new(|r, b| {
                    r.deltanet_seq_split(
                        b[0],
                        b[1],
                        b[2],
                        b[3],
                        b[4],
                        b[5],
                        b[6],
                        b[7],
                        b[8],
                        b[9],
                        b[10],
                        b[11],
                        b[12],
                        DN_ROWS,
                        4,
                        1,
                        128,
                        DN_SEQ_NCOL,
                        1e-6,
                    )
                }),
            ),
            (
                "moe_bucket_scatter",
                vec![
                    (N * 4, Fill::Iota, Act),
                    f(N),
                    (N * 4, Fill::Iota, Act),
                    (N * 4, Fill::Zero, Act),
                    f(N),
                    f(N),
                    f(N),
                ],
                Box::new(|r, b| {
                    r.moe_bucket_scatter(b[0], b[1], b[2], b[3], b[4], b[5], b[6], None, N, 1)
                }),
            ),
            (
                "moe_bucket_scatter_scaled",
                vec![
                    (N * 4, Fill::Iota, Act),
                    f(N),
                    (N * 4, Fill::Iota, Act),
                    (N * 4, Fill::Zero, Act),
                    f(N),
                    f(N),
                    f(N),
                    f(N),
                ],
                Box::new(|r, b| {
                    r.moe_bucket_scatter(b[0], b[1], b[2], b[3], b[4], b[5], b[6], Some(b[7]), N, 1)
                }),
            ),
            (
                "rope",
                vec![f(N * 16), f(N * 16)],
                Box::new(|r, b| {
                    r.rope(
                        b[0],
                        b[1],
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        None,
                        false,
                        false,
                    )
                }),
            ),
            (
                "rope_f16",
                vec![f(N * 16), f(N * 8)],
                Box::new(|r, b| {
                    r.rope_f16(
                        b[0],
                        b[1],
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        0,
                        None,
                    )
                }),
            ),
            (
                "rope_f16_ff",
                vec![f(N * 16), f(8), f(N * 8)],
                Box::new(|r, b| {
                    r.rope_f16(
                        b[0],
                        b[2],
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        0,
                        Some(b[1]),
                    )
                }),
            ),
            (
                "rope_f16_dyn",
                vec![f(N * 16), (8, Fill::Zero, Act), f(N * 8)],
                Box::new(|r, b| {
                    r.rope_f16_dyn(
                        b[0],
                        b[1],
                        b[2],
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        None,
                    )
                }),
            ),
            (
                "rope_f16_dyn_ff",
                vec![f(N * 16), (8, Fill::Zero, Act), f(8), f(N * 8)],
                Box::new(|r, b| {
                    r.rope_f16_dyn(
                        b[0],
                        b[1],
                        b[3],
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        Some(b[2]),
                    )
                }),
            ),
            (
                "rope_f16_at",
                vec![f(N * 16), (N * 32, Fill::Data, Kv)],
                Box::new(|r, b| {
                    let a = b[1].device_addr().unwrap();
                    r.rope_f16_at(
                        b[0],
                        b[1],
                        a,
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        0,
                        None,
                    )
                }),
            ),
            (
                "rope_f16_ff_at",
                vec![f(N * 16), f(8), (N * 32, Fill::Data, Kv)],
                Box::new(|r, b| {
                    let a = b[2].device_addr().unwrap();
                    r.rope_f16_at(
                        b[0],
                        b[2],
                        a,
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        0,
                        Some(b[1]),
                    )
                }),
            ),
            (
                "rope_f16_dyn_at",
                vec![f(N * 16), (8, Fill::Zero, Act), (N * 32, Fill::Data, Kv)],
                Box::new(|r, b| {
                    let a = b[2].device_addr().unwrap();
                    r.rope_f16_dyn_at(
                        b[0],
                        b[1],
                        b[2],
                        a,
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        None,
                    )
                }),
            ),
            (
                "rope_f16_dyn_ff_at",
                vec![
                    f(N * 16),
                    (8, Fill::Zero, Act),
                    f(8),
                    (N * 32, Fill::Data, Kv),
                ],
                Box::new(|r, b| {
                    let a = b[3].device_addr().unwrap();
                    r.rope_f16_dyn_at(
                        b[0],
                        b[1],
                        b[3],
                        a,
                        ROWS,
                        W,
                        16,
                        16,
                        1e4,
                        &*r.be.rope_freq_table(1e4, 16).unwrap(),
                        0,
                        Some(b[2]),
                    )
                }),
            ),
            (
                "attention",
                vec![f(N * 16), f(N * 16), f(N * 16), f(N * 16)],
                Box::new(|r, b| r.attention(b[0], b[1], b[2], b[3], ROWS, W, W, 16)),
            ),
            (
                "qk_norm_rope",
                vec![f(UNITS * HD), f(HD), (UNITS * HD * 2, Fill::Data, Act)],
                Box::new(|r, b| {
                    r.qk_norm_rope(
                        b[0],
                        b[1],
                        b[2],
                        UNITS,
                        1,
                        HD,
                        HD,
                        1e4,
                        &*r.be.rope_freq_table(1e4, HD).unwrap(),
                        0,
                        0,
                        1e-6,
                        None,
                    )
                }),
            ),
            (
                "qk_norm_rope_interleaved",
                vec![f(2 * UNITS * HD), f(HD), (UNITS * HD * 2, Fill::Data, Act)],
                Box::new(|r, b| {
                    r.qk_norm_rope_interleaved(
                        b[0],
                        b[1],
                        b[2],
                        UNITS,
                        1,
                        HD,
                        HD,
                        1e4,
                        &*r.be.rope_freq_table(1e4, HD).unwrap(),
                        0,
                        0,
                        1e-6,
                        2 * HD,
                    )
                }),
            ),
            (
                "qk_norm_rope_dyn",
                vec![
                    f(UNITS * HD),
                    f(HD),
                    (8, Fill::Zero, Act),
                    (UNITS * HD * 2, Fill::Data, Act),
                ],
                Box::new(|r, b| {
                    r.qk_norm_rope_dyn(
                        b[0],
                        b[1],
                        b[2],
                        None,
                        b[3],
                        UNITS,
                        1,
                        HD,
                        HD,
                        1e4,
                        &*r.be.rope_freq_table(1e4, HD).unwrap(),
                        0,
                        1e-6,
                        0,
                    )
                }),
            ),
            (
                "qk_norm_rope_at",
                vec![f(UNITS * HD), f(HD), (UNITS * HD * 2, Fill::Data, Kv)],
                Box::new(|r, b| {
                    let a = b[2].device_addr().unwrap();
                    r.qk_norm_rope_at(
                        b[0],
                        b[1],
                        b[2],
                        a,
                        UNITS,
                        1,
                        HD,
                        HD,
                        1e4,
                        &*r.be.rope_freq_table(1e4, HD).unwrap(),
                        0,
                        0,
                        1e-6,
                        None,
                    )
                }),
            ),
            (
                "attn_kv",
                vec![f(UNITS * HD), f(UNITS * HD), f(UNITS * HD), f(UNITS * HD)],
                Box::new(|r, b| {
                    r.attn_kv(
                        b[0], b[1], b[2], b[3], UNITS, UNITS, 1, 1, HD, 0, 0, 0.0, false, false, 0,
                    )
                }),
            ),
            (
                "attn_kv_at",
                vec![
                    f(UNITS * HD),
                    (UNITS * HD * 2, Fill::Data, Kv),
                    (UNITS * HD * 2, Fill::Data, Kv),
                    f(UNITS * HD),
                ],
                Box::new(|r, b| {
                    let (ka, va) = (b[1].device_addr().unwrap(), b[2].device_addr().unwrap());
                    r.attn_kv_at(
                        b[0], b[1], b[2], ka, va, b[3], UNITS, UNITS, 1, 1, HD, 0, 0, 0.0, false,
                        false, 0,
                    )
                }),
            ),
            // Four outputs per workgroup at 64 threads per output: the grid is ragged, and
            // splits with padding workgroups after it.
            (
                "linear_f32_mo_at",
                vec![f(HD), (N_MO * HD * 4, Fill::Data, Kv), f(N_MO)],
                Box::new(|r, b| {
                    let a = b[1].device_addr().unwrap();
                    r.linear_f32_mo_at(a, b[0], b[2], HD, N_MO, 6)
                }),
            ),
            (
                "linear_bf16_at",
                vec![f(UNITS * HD), (HD * 2, Fill::Data, Kv), f(UNITS)],
                Box::new(|r, b| {
                    let a = b[1].device_addr().unwrap();
                    r.linear_bf16_at(a, b[0], b[2], UNITS, HD, 1)
                }),
            ),
            // One workgroup per row: the rmsnorm family.
            (
                "rmsnorm",
                vec![f(N), f(W), f(N)],
                Box::new(|r, b| r.rmsnorm(b[0], b[1], b[2], ROWS, W, 1e-6)),
            ),
            (
                "rmsnorm_nw",
                vec![f(N), f(N)],
                Box::new(|r, b| r.rmsnorm_nw(b[0], b[1], ROWS, W, 1e-6)),
            ),
            (
                "rmsnorm_f16",
                vec![(N * 2, Fill::Data, Act), f(W), (N * 2, Fill::Data, Act)],
                Box::new(|r, b| r.rmsnorm_f16(b[0], b[1], b[2], ROWS, W, 1e-6)),
            ),
            (
                "rmsnorm_gate",
                vec![f(N), f(W), f(N), f(N)],
                Box::new(|r, b| r.rmsnorm_gate(b[0], b[1], b[2], b[3], ROWS, W, 1e-6)),
            ),
            (
                "rmsnorm_add",
                vec![f(N), f(W), f(N)],
                Box::new(|r, b| r.rmsnorm_add(b[0], b[1], b[2], ROWS, W, 1e-6)),
            ),
        ];
        // Pinned to two PV splits so the non-flash prefill attention reaches `attn_pv_reduce`.
        let be = be_with(|v| v.tune.pin("attn_pv.splits", "2"));
        // These two reach their reduce pass only through a GEMM tier the device may lack.
        if be.caps().f16_coopmat() {
            cases.extend::<Vec<(&str, Bufs, Op)>>(vec![
                (
                    "splitk_reduce",
                    vec![
                        f(64),
                        (128 * 64 / 32 * 34, Fill::Data, Kv),
                        f(2 * 64 * 128),
                        f(64 * 128),
                    ],
                    Box::new(|r, b| {
                        let a = b[1].device_addr().unwrap();
                        r.matmul_native_splitk(
                            DType::Q8_0,
                            b[0],
                            a,
                            0,
                            b[2],
                            b[3],
                            1,
                            64,
                            128,
                            2,
                            false,
                        )
                    }),
                ),
                (
                    "attn_pv_reduce",
                    {
                        let (mpad, kv_rows) = (64, NONFA_KV_TILE + 64);
                        vec![
                            f(mpad * HD / 2),
                            f(kv_rows * HD / 2),
                            f(kv_rows * HD / 2),
                            f(mpad * HD),
                            f(mpad * NONFA_KV_TILE),
                            f(8 * mpad * HD),
                        ]
                    },
                    Box::new(|r, b| {
                        r.attention_prefill_nonfa(
                            b[0], b[1], b[2], b[3], b[4], b[5], 64, 64, 1, 1, HD, 0, 0, 0.0, false,
                        )
                    }),
                ),
            ]);
        } else {
            eprintln!(
                "skip: splitk_reduce and attn_pv_reduce need the f16 cooperative matrix tier"
            );
        }
        let run = |bufs: &[(usize, Fill, BufferUsage)], op: &Op, split: Option<u32>| {
            let live: Vec<_> = bufs
                .iter()
                .enumerate()
                .map(|(j, (bytes, fill, usage))| {
                    let b = be.alloc(bytes + GUARD, *usage).unwrap();
                    let words: Vec<u32> = (0..bytes.div_ceil(4))
                        .map(|i| match fill {
                            Fill::Data => (((i * 37 + j * 11) % 97) as f32 * 0.02 - 0.9).to_bits(),
                            Fill::Zero => 0,
                            Fill::Iota => i as u32,
                        })
                        .collect();
                    let mut init = bytemuck::cast_slice::<u32, u8>(&words)[..*bytes].to_vec();
                    init.extend(SENTINEL.to_ne_bytes().iter().cycle().take(GUARD));
                    be.upload(b.as_ref(), &init).unwrap();
                    b
                })
                .collect();
            WIDE_SPLIT_AT.with(|c| c.set(split));
            WIDE_SPLITS.with(|c| c.set(0));
            let rec = be.recorder().unwrap();
            let refs: Vec<&dyn Buffer> = live.iter().map(|b| b.as_ref()).collect();
            op(&rec, &refs);
            rec.finish().unwrap();
            WIDE_SPLIT_AT.with(|c| c.set(None));
            let out: Vec<Vec<u8>> = live
                .iter()
                .zip(bufs)
                .map(|(b, (bytes, ..))| {
                    let mut v = vec![0u8; bytes + GUARD];
                    be.download(b.as_ref(), &mut v).unwrap();
                    v
                })
                .collect();
            (out, WIDE_SPLITS.with(Cell::get))
        };
        let guard_intact = |name: &str, out: &[Vec<u8>], bufs: &Bufs| {
            for (i, (v, (bytes, ..))) in out.iter().zip(bufs).enumerate() {
                let (tail, _) = v[*bytes..].as_chunks::<4>();
                assert!(
                    tail.iter().all(|w| *w == SENTINEL.to_ne_bytes()),
                    "{name}: buffer {i} was written past its declared size"
                );
            }
        };
        for (name, bufs, op) in &cases {
            let (whole, _) = run(bufs, op, None);
            let (split, n_split) = run(bufs, op, Some(SPLIT_AT));
            assert!(n_split > 0, "{name}: the grid was never split");
            guard_intact(name, &whole, bufs);
            guard_intact(name, &split, bufs);
            assert!(
                whole == split,
                "{name}: the split grid wrote different bytes"
            );
        }
    }

    /// Record `op` on `be` with `dispatch_wide`'s split point at `split` (`None` = the real one)
    /// and return how many dispatches took the 2-D split and every grid recorded.
    fn record_counting_grids(
        be: &VulkanBackend,
        split: Option<u32>,
        op: impl FnOnce(&Recorder),
    ) -> (u32, crate::recorder::TestGrids) {
        use std::cell::Cell;
        WIDE_SPLIT_AT.with(|c| c.set(split));
        WIDE_SPLITS.with(|c| c.set(0));
        let ((), grids) = crate::recorder::capture_test_grids(|| {
            let rec = be.recorder().unwrap();
            op(&rec);
            rec.finish().unwrap();
        });
        WIDE_SPLIT_AT.with(|c| c.set(None));
        (WIDE_SPLITS.with(Cell::get), grids)
    }

    /// The grid `dispatch_wide` records for `groups` workgroups at split point `split`.
    fn wide_grid(groups: u32, split: Option<u32>) -> [u32; 3] {
        match split {
            Some(s) if groups > s => [s, groups.div_ceil(s), 1],
            _ => [groups, 1, 1],
        }
    }

    /// A buffer of `bytes` bytes of `usage` holding `0x7FC0` in every 16-bit word: an f16 NaN, and
    /// two of them an f32 NaN, so an element no dispatch wrote fails any bound.
    fn nan_buffer(be: &VulkanBackend, bytes: usize, usage: BufferUsage) -> Box<dyn Buffer> {
        const NAN16: [u8; 2] = 0x7FC0u16.to_ne_bytes();
        let b = be.alloc(bytes, usage).unwrap();
        let fill: Vec<u8> = NAN16.iter().copied().cycle().take(bytes).collect();
        be.upload(b.as_ref(), &fill).unwrap();
        b
    }

    fn download_f32(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
        let mut v = vec![0u8; n * 4];
        be.download(b, &mut v).unwrap();
        v.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_ne_bytes(*c))
            .collect()
    }

    fn download_f16(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
        let mut v = vec![0u8; n * 2];
        be.download(b, &mut v).unwrap();
        v.as_chunks::<2>()
            .0
            .iter()
            .map(|c| half::f16::from_ne_bytes(*c).to_f32())
            .collect()
    }

    /// Every recorder rope dispatch site against `ops::tests::host_rope`, through `dispatch_wide`
    /// at two shapes: one whose last workgroup is ragged, and, with the split point lowered, one
    /// whose grid takes the 2-D split and ends in a padding workgroup. Each output starts NaN, so a
    /// (token, head) pair the grid leaves out fails the bound; the grid each site recorded is
    /// pinned to one thread per pair in `ROPE_WG`-wide workgroups, so a grid too large fails too.
    /// `elementwise_ops_split_wide_grids` cannot catch a short grid: both of its runs use one.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn rope_recorder_matches_host() {
        use crate::ops::tests::host_rope;
        const HD: usize = 16;
        // Short of HD, so the pass-through tail is covered too.
        const RD: usize = 12;
        const THETA: f32 = 1e4;
        // The device's pow/sin/cos against the host's, at positions under 32, on inputs in
        // [-1, 1]: the eager `rope_matches_host`'s bound.
        const TOL_F32: f32 = 1e-4;
        // The f16 builds also round outputs under 2 in magnitude to half precision, half an ulp
        // of which is 2^-11 (4.9e-4) in [1, 2).
        const TOL_F16: f32 = 1e-3;
        const POS: usize = 2;
        // The record-once builds read their position from `params`.
        const P_POS: u32 = 3;
        #[derive(Clone, Copy)]
        enum Out {
            F32,
            F16,
            F16At,
        }
        type RopeOp<'a> = Box<dyn Fn(&Recorder, &dyn Buffer, usize, usize) + 'a>;

        let be = be_with(|_| {});
        let ff: Vec<f32> = (0..RD / 2).map(|i| 1.0 + 0.5 * i as f32).collect();
        let ffb = upf32(&be, &ff);
        let params = be.alloc(8, BufferUsage::Activations).unwrap();
        be.upload(params.as_ref(), bytemuck::cast_slice(&[P_POS, 0]))
            .unwrap();
        let (ffb, params) = (ffb.as_ref(), params.as_ref());
        let rf = be.rope_freq_table(THETA, RD).unwrap();
        let rf = rf.as_ref();
        // (tokens, heads, split point): 143 pairs in three workgroups, the last ragged; then 645
        // pairs in 11 workgroups, split at three into a 3 x 4 grid with one padding workgroup.
        for (t, nh, split) in [(13usize, 11usize, None), (5, 129, Some(3u32))] {
            let n = t * nh * HD;
            let x: Vec<f32> = (0..n)
                .map(|i| ((i * 37) % 101) as f32 * 0.02 - 1.0)
                .collect();
            let xb = upf32(&be, &x);
            let xb = xb.as_ref();
            let rope = |neox, back, ff: bool| -> RopeOp {
                Box::new(move |r, y, t, nh| {
                    let ff = ff.then_some(ffb);
                    r.rope(xb, y, t, nh, HD, RD, THETA, rf, POS, ff, neox, back)
                })
            };
            let cases: Vec<(&str, Out, u32, bool, bool, bool, RopeOp)> = vec![
                (
                    "rope",
                    Out::F32,
                    POS as u32,
                    false,
                    false,
                    false,
                    rope(false, false, false),
                ),
                (
                    "rope_neox",
                    Out::F32,
                    POS as u32,
                    false,
                    true,
                    false,
                    rope(true, false, false),
                ),
                (
                    "rope_back",
                    Out::F32,
                    POS as u32,
                    false,
                    false,
                    true,
                    rope(false, true, false),
                ),
                (
                    "rope_ff",
                    Out::F32,
                    POS as u32,
                    true,
                    false,
                    false,
                    rope(false, false, true),
                ),
                (
                    "rope_ff_neox",
                    Out::F32,
                    POS as u32,
                    true,
                    true,
                    false,
                    rope(true, false, true),
                ),
                (
                    "rope_ff_back",
                    Out::F32,
                    POS as u32,
                    true,
                    false,
                    true,
                    rope(false, true, true),
                ),
                (
                    "rope_f16",
                    Out::F16,
                    POS as u32,
                    false,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        r.rope_f16(xb, y, t, nh, HD, RD, THETA, rf, POS, 0, None)
                    }),
                ),
                (
                    "rope_f16_ff",
                    Out::F16,
                    POS as u32,
                    true,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        r.rope_f16(xb, y, t, nh, HD, RD, THETA, rf, POS, 0, Some(ffb))
                    }),
                ),
                (
                    "rope_f16_dyn",
                    Out::F16,
                    P_POS,
                    false,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        r.rope_f16_dyn(xb, params, y, t, nh, HD, RD, THETA, rf, 0, None)
                    }),
                ),
                (
                    "rope_f16_dyn_ff",
                    Out::F16,
                    P_POS,
                    true,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        r.rope_f16_dyn(xb, params, y, t, nh, HD, RD, THETA, rf, 0, Some(ffb))
                    }),
                ),
                (
                    "rope_f16_bda",
                    Out::F16At,
                    POS as u32,
                    false,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        let a = y.device_addr().unwrap();
                        r.rope_f16_at(xb, y, a, t, nh, HD, RD, THETA, rf, POS, 0, None)
                    }),
                ),
                (
                    "rope_f16_ff_bda",
                    Out::F16At,
                    POS as u32,
                    true,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        let a = y.device_addr().unwrap();
                        r.rope_f16_at(xb, y, a, t, nh, HD, RD, THETA, rf, POS, 0, Some(ffb))
                    }),
                ),
                (
                    "rope_f16_dyn_bda",
                    Out::F16At,
                    P_POS,
                    false,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        let a = y.device_addr().unwrap();
                        r.rope_f16_dyn_at(xb, params, y, a, t, nh, HD, RD, THETA, rf, 0, None)
                    }),
                ),
                (
                    "rope_f16_dyn_ff_bda",
                    Out::F16At,
                    P_POS,
                    true,
                    false,
                    false,
                    Box::new(|r, y, t, nh| {
                        let a = y.device_addr().unwrap();
                        r.rope_f16_dyn_at(xb, params, y, a, t, nh, HD, RD, THETA, rf, 0, Some(ffb))
                    }),
                ),
            ];
            for (name, out, pos0, with_ff, neox, back, op) in &cases {
                let (y, tol) = match out {
                    Out::F32 => (nan_buffer(&be, n * 4, BufferUsage::Activations), TOL_F32),
                    Out::F16 => (nan_buffer(&be, n * 2, BufferUsage::Activations), TOL_F16),
                    Out::F16At => (nan_buffer(&be, n * 2, BufferUsage::KvCache), TOL_F16),
                };
                let (n_split, grids) =
                    record_counting_grids(&be, split, |r| op(r, y.as_ref(), t, nh));
                assert_eq!(n_split > 0, split.is_some(), "{name} {t}x{nh}: split taken");
                let got = match out {
                    Out::F32 => download_f32(&be, y.as_ref(), n),
                    Out::F16 | Out::F16At => download_f16(&be, y.as_ref(), n),
                };
                let ff = with_ff.then_some(&ff[..]);
                let want = host_rope(&x, t, nh, HD, RD, THETA, *pos0 as usize, ff, *neox, *back);
                let worst = got
                    .iter()
                    .zip(&want)
                    .fold(0f32, |a, (g, w)| a.max((g - w).abs()));
                eprintln!("{name} {t}x{nh}: worst |gpu - host| {worst:.3e}");
                for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - w).abs() <= tol,
                        "{name} {t}x{nh}: element {i} (token {}, head {}): {g} vs {w}",
                        i / (nh * HD),
                        i / HD % nh,
                    );
                }
                let groups = (t * nh).div_ceil(ROPE_WG) as u32;
                assert_eq!(
                    grids,
                    [(*name, wide_grid(groups, split))],
                    "{name} {t}x{nh}"
                );
            }
        }
    }

    /// `Recorder::attention` against the per-kernel harness's reference for `attn.comp`
    /// (`kernel_precision::attention::check_online_attention`) at a ragged last workgroup and,
    /// with the split point lowered, through `dispatch_wide`'s 2-D split with a padding workgroup.
    /// The output starts NaN, so a (token, head) pair the grid leaves out fails the bound; the
    /// recorded grid is pinned to one thread per pair in `ATTENTION_WG`-wide workgroups, so a grid
    /// too large fails too.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_recorder_matches_host() {
        use crate::kernel_precision::attention::check_online_attention;
        const HD: usize = 16;
        const NKV: usize = 4;
        let be = be_with(|_| {});
        // (tokens, heads, split point): 156 pairs in three workgroups, the last ragged; then 660
        // pairs in 11 workgroups, split at three into a 3 x 4 grid with one padding workgroup.
        for (t, nh, split) in [(13usize, 12usize, None), (5, 132, Some(3u32))] {
            let q: Vec<f32> = (0..t * nh * HD).map(|i| (i as f32 * 0.013).sin()).collect();
            let k: Vec<f32> = (0..t * NKV * HD)
                .map(|i| (i as f32 * 0.017).cos())
                .collect();
            let v: Vec<f32> = (0..t * NKV * HD)
                .map(|i| ((i * 37) % 101) as f32 * 0.02 - 1.0)
                .collect();
            let (qb, kb, vb) = (upf32(&be, &q), upf32(&be, &k), upf32(&be, &v));
            let o = nan_buffer(&be, t * nh * HD * 4, BufferUsage::Activations);
            let (n_split, grids) = record_counting_grids(&be, split, |r| {
                r.attention(
                    qb.as_ref(),
                    kb.as_ref(),
                    vb.as_ref(),
                    o.as_ref(),
                    t,
                    nh,
                    NKV,
                    HD,
                )
            });
            assert_eq!(n_split > 0, split.is_some(), "{t}x{nh}: split taken");
            let got = download_f32(&be, o.as_ref(), t * nh * HD);
            check_online_attention(&q, &k, &v, (t, nh, NKV, HD), &got)
                .unwrap_or_else(|why| panic!("{t}x{nh}: {why}"));
            let groups = (t * nh).div_ceil(ATTENTION_WG) as u32;
            assert_eq!(grids, [("attention", wide_grid(groups, split))], "{t}x{nh}");
        }
    }

    /// `Recorder::moe_ep_band_remap` against the host remap it implements, over a packed
    /// assignment count whose last workgroup is ragged. Every id starts nonzero and outside
    /// `[0, hi - lo)`, and every weight nonzero, so an assignment the grid leaves out keeps a value
    /// the remap never produces; the recorded grid is pinned to one thread per assignment in
    /// `MOE_EP_BAND_REMAP_WG`-wide workgroups, so a grid too large fails too.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn moe_ep_band_remap_matches_host() {
        // 13 rows of top-8: 104 assignments in two workgroups, the last ragged.
        const N: usize = 13 * 8;
        const N_EXPERT: u32 = 32;
        let (lo, hi) = (8u32, 16u32);
        let be = be_with(|_| {});
        // Ids 1..N_EXPERT: in band for some assignments, below and above it for others.
        let ids: Vec<u32> = (0..N as u32)
            .map(|i| 1 + (i * 7) % (N_EXPERT - 1))
            .collect();
        let wts: Vec<f32> = (0..N).map(|i| 0.1 + i as f32 * 0.01).collect();
        let in_band = |id: u32| (lo..hi).contains(&id);
        assert!(ids.iter().any(|&id| in_band(id)) && ids.iter().any(|&id| !in_band(id)));
        let want_ids: Vec<u32> = ids
            .iter()
            .map(|&id| if in_band(id) { id - lo } else { 0 })
            .collect();
        let want_wts: Vec<f32> = ids
            .iter()
            .zip(&wts)
            .map(|(&id, &w)| if in_band(id) { w } else { 0.0 })
            .collect();
        // The remap's own guard: no starting value equals what the remap writes there.
        assert!(ids.iter().zip(&want_ids).all(|(a, b)| a != b));
        let idb = be.alloc(N * 4, BufferUsage::Activations).unwrap();
        be.upload(idb.as_ref(), bytemuck::cast_slice(&ids)).unwrap();
        let wb = upf32(&be, &wts);
        let (_, grids) = record_counting_grids(&be, None, |r| {
            r.moe_ep_band_remap(idb.as_ref(), wb.as_ref(), N, lo, hi)
        });
        let bits = |v: &[f32]| v.iter().map(|w| w.to_bits()).collect::<Vec<_>>();
        // Ids are read back through the f32 helper's bytes: the remap writes them exactly.
        let got_ids = bits(&download_f32(&be, idb.as_ref(), N));
        let got_wts = download_f32(&be, wb.as_ref(), N);
        assert_eq!(got_ids, want_ids);
        // Exact: the remap copies a weight or writes 0.0.
        assert_eq!(bits(&got_wts), bits(&want_wts));
        let groups = N.div_ceil(MOE_EP_BAND_REMAP_WG) as u32;
        assert_eq!(grids, [("moe_ep_band_remap", [groups, 1, 1])]);
    }

    /// The dense tiled GEMMs without matrix units (`matmul_mmq_at` for every
    /// `MOE_MMQ_DTYPES` build, `matmul_fma_at`, the resident `matmul_mmq_q4k` / `matmul_mmq_q6k`)
    /// record through `dispatch_wide`, and their shaders rebuild the flat tile index from the 2-D
    /// grid. With the split point lowered, each must take the split and write exactly the bytes
    /// the unsplit grid writes, with `GUARD` sentinel bytes past every buffer left unchanged by
    /// both runs. One shape's tile count is a multiple of the split width; the other's is not, so
    /// its split grid ends in padding workgroups, which must exit without writing.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn nc_gemm_split_grid_matches_unsplit() {
        use infr_core::DType;
        use std::cell::Cell;
        // Lowered split point; the GEMM tile is 64x64.
        const SPLIT_AT: u32 = 3;
        const K: usize = 256;
        const N: usize = 2 * 64;
        // 3 and 4 row tiles of 2 column tiles: 6 tiles (two whole rows of the split grid) and 8
        // (a third row holding one padding workgroup). Neither is a whole number of row tiles.
        const MS: [usize; 2] = [2 * 64 + 5, 3 * 64 + 5];
        const _: () = assert!((MS[0].div_ceil(64) * (N / 64)).is_multiple_of(SPLIT_AT as usize));
        const _: () = assert!(!(MS[1].div_ceil(64) * (N / 64)).is_multiple_of(SPLIT_AT as usize));
        const GUARD: usize = 1024;
        const SENTINEL: u32 = 0xDEAD_BEEF;

        let be = be_with(|_| {});
        // Every byte below 0x61, so each f16 / bf16 / fp8 / E8M0 scale and float weight built from
        // them is finite, and an output is a number a misplaced tile would change.
        let fill = |bytes: usize, salt: usize| -> Vec<u8> {
            (0..bytes)
                .map(|i| ((i * 37 + salt * 11) % 97) as u8)
                .collect()
        };
        let alloc = |data: &[u8], usage: BufferUsage| {
            let b = be.alloc(data.len() + GUARD, usage).unwrap();
            let mut init = data.to_vec();
            init.extend(SENTINEL.to_ne_bytes().iter().cycle().take(GUARD));
            be.upload(b.as_ref(), &init).unwrap();
            b
        };
        type Gemm<'a> = Box<dyn Fn(&Recorder, &[&dyn Buffer], usize) + 'a>;
        type Sizes = Box<dyn Fn(usize) -> Vec<usize>>;
        // (name, the device can run it, bytes of each buffer at m rows — the output last, call)
        let mut cases: Vec<(String, bool, Sizes, Gemm)> = Vec::new();
        let i8 = be.caps().i8_dot;
        // qa (int8 rows), dact, sact (f16 per 32-block), weight, c: the activation rows and the
        // output padded to whole 64-row tiles, as the mmq callers allocate them.
        let mmq_bufs = |dt: DType| -> Sizes {
            let (be_, bb) = infr_core::decode_spec::block_layout(dt);
            Box::new(move |m: usize| {
                let mpad = m.div_ceil(64) * 64;
                vec![
                    mpad * K,
                    mpad * K / 32 * 2,
                    mpad * K / 32 * 2,
                    N * K / be_ * bb,
                    mpad * N * 4,
                ]
            })
        };
        for &dt in infr_core::tensor::MOE_MMQ_DTYPES {
            cases.push((
                format!("matmul_mmq_at {dt:?}"),
                i8,
                mmq_bufs(dt),
                Box::new(move |r: &Recorder, b: &[&dyn Buffer], m: usize| {
                    let w = b[3].device_addr().unwrap();
                    r.matmul_mmq_at(dt, b[0], b[1], b[2], w, 0, b[4], m, K, N)
                }),
            ));
        }
        cases.push((
            "matmul_mmq_q4k".into(),
            i8,
            mmq_bufs(DType::Q4K),
            Box::new(|r: &Recorder, b: &[&dyn Buffer], m: usize| {
                r.matmul_mmq_q4k(b[0], b[1], b[2], b[3], 0, b[4], m, K, N)
            }),
        ));
        cases.push((
            "matmul_mmq_q6k".into(),
            i8,
            mmq_bufs(DType::Q6K),
            Box::new(|r: &Recorder, b: &[&dyn Buffer], m: usize| {
                r.matmul_mmq_q6k(b[0], b[1], b[3], 0, b[4], m, K, N)
            }),
        ));
        for dt in [DType::F16, DType::Bf16, DType::F32] {
            cases.push((
                format!("matmul_fma_at {dt:?}"),
                true,
                // a (f32 rows; the kernel stages rows >= m as zeros), weight, c.
                Box::new(move |m: usize| {
                    vec![
                        m * K * 4,
                        N * K * dt.dense_bytes(1).unwrap(),
                        m.div_ceil(64) * 64 * N * 4,
                    ]
                }),
                Box::new(move |r: &Recorder, b: &[&dyn Buffer], m: usize| {
                    let w = b[1].device_addr().unwrap();
                    r.matmul_fma_at(dt, b[0], w, 0, b[2], m, K, N)
                }),
            ));
        }
        let run = |sizes: &[usize], gemm: &Gemm, m: usize, split: Option<u32>| {
            let live: Vec<_> = sizes
                .iter()
                .enumerate()
                .map(|(j, &bytes)| {
                    let usage = if j + 1 == sizes.len() {
                        BufferUsage::Activations
                    } else {
                        BufferUsage::Weights
                    };
                    alloc(&fill(bytes, j), usage)
                })
                .collect();
            WIDE_SPLIT_AT.with(|c| c.set(split));
            WIDE_SPLITS.with(|c| c.set(0));
            let rec = be.recorder().unwrap();
            let refs: Vec<&dyn Buffer> = live.iter().map(|b| b.as_ref()).collect();
            gemm(&rec, &refs, m);
            rec.finish().unwrap();
            WIDE_SPLIT_AT.with(|c| c.set(None));
            let out: Vec<Vec<u8>> = live
                .iter()
                .zip(sizes)
                .map(|(b, bytes)| {
                    let mut v = vec![0u8; bytes + GUARD];
                    be.download(b.as_ref(), &mut v).unwrap();
                    v
                })
                .collect();
            (out, WIDE_SPLITS.with(Cell::get))
        };
        let mut ran = 0;
        for (name, offered, sizes, gemm) in &cases {
            if !offered {
                eprintln!("skip: {name} needs packed int8 dot");
                continue;
            }
            for m in MS {
                let sizes = sizes(m);
                let (whole, n_whole) = run(&sizes, gemm, m, None);
                let (split, n_split) = run(&sizes, gemm, m, Some(SPLIT_AT));
                assert_eq!(n_whole, 0, "{name} m={m}: the grid split below the limit");
                assert!(n_split > 0, "{name} m={m}: the grid was never split");
                for (i, (w, s)) in whole.iter().zip(&split).enumerate() {
                    for (run_name, v) in [("whole", w), ("split", s)] {
                        let (tail, _) = v[sizes[i]..].as_chunks::<4>();
                        assert!(
                            tail.iter().all(|t| *t == SENTINEL.to_ne_bytes()),
                            "{name} m={m}: the {run_name} grid wrote past buffer {i}"
                        );
                    }
                }
                // The output is the last buffer of every case: `c` at index 4 for the mmq GEMMs
                // (after qa, dact, sact, weight) and at index 2 for `matmul_fma_at` (after a,
                // weight). Only its first `sizes[c]` bytes are the GEMM's; the guard follows.
                let c = sizes.len() - 1;
                assert!(
                    whole[c][..sizes[c]] != fill(sizes[c], c)[..],
                    "{name} m={m}: the GEMM left its output as it was"
                );
                assert!(
                    whole[c] == split[c],
                    "{name} m={m}: the split grid wrote different bytes"
                );
                ran += 1;
            }
        }
        assert!(ran > 0, "no GEMM ran");
    }

    /// The batched-MoE expert GEMMs' grid puts the expert id on `.y`, so its x count is refused
    /// one tile past the device's limit rather than split, and the limit itself is accepted.
    /// Known values: Llama 4 Scout's expert up GEMM (`n` = 8192 on 64x64 tiles, 128 column tiles)
    /// passes the spec minimum past 511 row tiles, so a 32,767-row chunk (512 row tiles) is
    /// refused there and runs on a device reporting a higher limit (RADV's is `u32::MAX`).
    #[test]
    fn expert_grid_x_refuses_one_tile_past_the_limit() {
        let spec_min = Recorder::MAX_GROUP_COUNT_X;
        assert_eq!(expert_grid_x(511 * 64, 64, 8192, 64, spec_min), Ok(65_408));
        assert_eq!(
            expert_grid_x(511 * 64 + 1, 64, 8192, 64, spec_min),
            Err(65_536)
        );
        assert_eq!(expert_grid_x(32_767, 64, 8192, 64, spec_min), Err(65_536));
        // 65,535 = 3 * 5 * 17 * 257: 255 row tiles of 257 column tiles is the limit exactly.
        assert_eq!(
            expert_grid_x(255 * 32, 32, 257 * 64, 64, spec_min),
            Ok(spec_min)
        );
        assert_eq!(
            expert_grid_x(255 * 32 + 1, 32, 257 * 64, 64, spec_min),
            Err(65_792)
        );
        // The wide 128-column tile halves the column count.
        assert_eq!(expert_grid_x(1024, 64, 2048, 128, spec_min), Ok(256));

        // A higher limit runs what the spec minimum refuses, and is itself one tile from refusal.
        let higher = 1 << 20;
        assert_eq!(expert_grid_x(32_767, 64, 8192, 64, higher), Ok(65_536));
        assert_eq!(expert_grid_x(8192 * 64, 64, 8192, 64, higher), Ok(higher));
        assert_eq!(
            expert_grid_x(8192 * 64 + 1, 64, 8192, 64, higher),
            Err(higher as usize + 128)
        );
        assert_eq!(expert_grid_x(32_767, 64, 8192, 64, u32::MAX), Ok(65_536));
    }

    /// The fp32 K-quant GEMM's grid is a plain 1-D dispatch (the k slice rides the top of
    /// `gl_WorkGroupID.x`), so past the device's limit it is refused rather than split: a 4096-row
    /// prefill of a 131k-wide output lands one group under the guaranteed minimum, and the same
    /// shape one row tile wider is refused.
    #[test]
    fn kq_fma_grid_x_refuses_a_grid_past_the_limit() {
        let spec_min = Recorder::MAX_GROUP_COUNT_X;
        // m=4096 is 32 row tiles of 128 rows; n is the column count in bn-wide tiles.
        assert_eq!(kq_fma_grid_x(4096, 131_008, 64, 1, spec_min), Ok(65_504));
        assert_eq!(kq_fma_grid_x(4096, 131_072, 64, 1, spec_min), Err(65_536));
        assert_eq!(
            kq_fma_grid_x(4096, 131_072, 64, 1, spec_min + 1),
            Ok(65_536)
        );
        assert_eq!(kq_fma_grid_x(4352, 131_072, 64, 1, spec_min), Err(69_632));
        // A 128-column tile halves the column count; each k slice multiplies the grid back.
        assert_eq!(kq_fma_grid_x(4096, 131_072, 128, 1, spec_min), Ok(32_768));
        assert_eq!(kq_fma_grid_x(4096, 131_072, 128, 2, spec_min), Err(65_536));
        assert_eq!(kq_fma_grid_x(4096, 131_072, 128, 4, spec_min), Err(131_072));
        // Shapes a prefill actually runs are orders of magnitude below the limit.
        assert_eq!(kq_fma_grid_x(512, 4096, 64, 1, spec_min), Ok(256));
        assert_eq!(kq_fma_grid_x(2, 256, 128, 4, spec_min), Ok(8));
    }

    /// `matmul_mmq_experts` refuses its grid against the limit the device reports
    /// (`KernelLimits::workgroup_count_x`, played smaller here through `TEST_KERNEL_LIMITS`): at
    /// the grid's own x count the recording finishes, one group below it the finish returns the
    /// refusal by name. Every bucket count is zero, so an accepted dispatch's workgroups all exit.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn expert_grid_refusal_follows_the_device_limit() {
        use infr_core::DType;
        let be = be_with(|_| {});
        if !be.caps().i8_dot {
            eprintln!("skip: the expert mmq GEMMs need packed int8 dot");
            return;
        }
        // One expert, one used: every row is that expert's, so the 64-row tile is taken. Four
        // row tiles of one column tile.
        const ROWS: usize = 3 * 64 + 1;
        const K: usize = 32;
        const N: usize = 64;
        const GX: u32 = 4;
        let (blk_elems, blk_bytes) = infr_core::decode_spec::block_layout(DType::Q8_0);
        let alloc = |bytes: usize, usage| {
            let b = be.alloc(bytes, usage).unwrap();
            be.upload(b.as_ref(), &vec![0u8; bytes]).unwrap();
            b
        };
        let qa = alloc(ROWS.div_ceil(64) * 64 * K, BufferUsage::Activations);
        let dact = alloc(
            ROWS.div_ceil(64) * 64 * K / 32 * 2,
            BufferUsage::Activations,
        );
        let w = alloc(N * K / blk_elems * blk_bytes, BufferUsage::Weights);
        let counts = alloc(4, BufferUsage::Activations);
        let offsets = alloc(4, BufferUsage::Activations);
        let c = alloc(ROWS * N * 4, BufferUsage::Activations);
        let run = |limit: u32| {
            crate::TEST_KERNEL_LIMITS.with(|l| {
                l.set(Some(crate::caps::KernelLimits {
                    workgroup_count_x: limit,
                    ..be.shared.kernel_limits
                }))
            });
            let rec = be.recorder().unwrap();
            rec.matmul_mmq_experts(
                DType::Q8_0,
                "expert_gateup",
                qa.as_ref(),
                dact.as_ref(),
                None,
                w.as_ref(),
                0,
                N * K,
                counts.as_ref(),
                offsets.as_ref(),
                c.as_ref(),
                ROWS,
                K,
                N,
                1,
                1,
            );
            let res = rec.finish();
            crate::TEST_KERNEL_LIMITS.with(|l| l.set(None));
            res
        };
        run(GX).expect("a grid at the device's limit must run");
        let e = run(GX - 1)
            .expect_err("a grid past the device's limit was dispatched")
            .to_string();
        assert!(
            e.contains("batched-MoE expert GEMM")
                && e.contains(&format!("needs {GX} workgroups"))
                && e.contains(&format!("maxComputeWorkGroupCount[0] of {}", GX - 1)),
            "refused for another reason: {e}"
        );
    }

    /// #4 drift guard: the ONE unified [`moe_mmq_desc`] table must produce, for every dtype in
    /// `MOE_MMQ_DTYPES`, the SAME `(kernel_name, nbind)` the two old hand-synced match tables did —
    /// resident (`_xp`/`_xp32` + Q4_K/Q6_K wide `_xp128`/`_xp32w`) and paged (`_xpg`/`_xpg32`,
    /// `nb = resident_nb + 1`). Golden is an independent stem+nb copy so a name/nb edit in
    /// `moe_mmq_desc` is caught here rather than at a mid-inference `unreachable!`.
    #[test]
    fn moe_mmq_table_matches_frozen_names() {
        use infr_core::DType as D;
        // (dtype, kernel stem, resident binding count) — the frozen snapshot of both old tables.
        let golden: &[(D, &str, usize)] = &[
            (D::Q4_0, "q4_0", 6),
            (D::Q4_1, "q4_1", 7),
            (D::Q5_0, "q5_0", 6),
            (D::Q5_1, "q5_1", 7),
            (D::Q8_0, "q8_0", 6),
            (D::Q2K, "q2_k", 6),
            (D::Q3K, "q3_k", 6),
            (D::Q4K, "q4k", 7),
            (D::Q5K, "q5k", 7),
            (D::Q6K, "q6k", 6),
            (D::Iq4Nl, "iq4_nl", 6),
            (D::Iq4Xs, "iq4_xs", 6),
            (D::Iq2S, "iq2_s", 6),
            (D::Iq3S, "iq3_s", 6),
            (D::Mxfp4, "mxfp4", 6),
            (D::Nvfp4, "nvfp4", 6),
            (D::Q2_0, "q2_0", 6),
            (D::Pq2_0, "pq2_0", 6),
        ];
        // Golden and MOE_MMQ_DTYPES must cover exactly the same set.
        assert_eq!(golden.len(), infr_core::tensor::MOE_MMQ_DTYPES.len());
        for dt in infr_core::tensor::MOE_MMQ_DTYPES {
            assert!(
                golden.iter().any(|(g, _, _)| g == dt),
                "MOE_MMQ_DTYPES member {dt:?} missing from golden"
            );
        }
        let wide = [D::Q4K, D::Q6K];
        for &(dt, stem, nb) in golden {
            let d = moe_mmq_desc(dt).unwrap_or_else(|| panic!("moe_mmq_desc None for {dt:?}"));
            assert_eq!(d.resident_nb, nb, "{dt:?} resident_nb");
            assert_eq!(
                d.xp.0,
                format!("native_gemm_mmq_{stem}_xp").as_str(),
                "{dt:?} xp"
            );
            assert_eq!(
                d.xp32.0,
                format!("native_gemm_mmq_{stem}_xp32").as_str(),
                "{dt:?} xp32"
            );
            // paged variants + the +1 LUT binding are applied by the caller; names must match.
            assert_eq!(
                d.xpg.0,
                format!("native_gemm_mmq_{stem}_xpg").as_str(),
                "{dt:?} xpg"
            );
            assert_eq!(
                d.xpg32.0,
                format!("native_gemm_mmq_{stem}_xpg32").as_str(),
                "{dt:?} xpg32"
            );
            if wide.contains(&dt) {
                let (w128, w32w) = d.xp_wide.expect("Q4_K/Q6_K carry xp_wide");
                assert_eq!(
                    w128.0,
                    format!("native_gemm_mmq_{stem}_xp128").as_str(),
                    "{dt:?} xp128"
                );
                assert_eq!(
                    w32w.0,
                    format!("native_gemm_mmq_{stem}_xp32w").as_str(),
                    "{dt:?} xp32w"
                );
                let hi = d.xp_hi.as_ref().expect("Q4_K/Q6_K carry xp_hi");
                for (got, tile) in [
                    (hi.xp, "xp"),
                    (hi.xp32, "xp32"),
                    (hi.xp128, "xp128"),
                    (hi.xp32w, "xp32w"),
                ] {
                    assert_eq!(
                        got.0,
                        format!("native_gemm_mmq_{stem}_{tile}_hi").as_str(),
                        "{dt:?} {tile}_hi"
                    );
                }
            } else {
                assert!(d.xp_wide.is_none(), "{dt:?} must not carry xp_wide");
                assert!(d.xp_hi.is_none(), "{dt:?} must not carry xp_hi");
            }
        }
        // A dtype outside the mmq set maps to None (drives the callers' `unreachable!`).
        assert!(moe_mmq_desc(D::F32).is_none());
    }

    fn rmsnorm_cpu(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let n = x.len();
        let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let scale = 1.0 / (ss + eps).sqrt();
        (0..n).map(|i| x[i] * scale * w[i]).collect()
    }
    fn dot(w: &[f32], row: usize, ne: usize, x: &[f32]) -> f32 {
        (0..ne).map(|k| w[row * ne + k] * x[k]).sum()
    }
    // ggml NORM-interleaved rope of a head-dim vector in place over the first rope_dim entries.
    fn rope_head(v: &mut [f32], hd: usize, rope_dim: usize, theta: f32, pos: usize) {
        for i in 0..rope_dim / 2 {
            let freq = theta.powf(-2.0 * i as f32 / rope_dim as f32);
            let ang = pos as f32 * freq;
            let (s, co) = (ang.sin(), ang.cos());
            let a = v[2 * i];
            let b = v[2 * i + 1];
            v[2 * i] = a * co - b * s;
            v[2 * i + 1] = a * s + b * co;
        }
        let _ = hd;
    }

    // round f32 → f16 → f32 (matches what the f16 q/k/v buffers store)
    fn r16(v: &[f32]) -> Vec<f32> {
        v.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect()
    }
    // upload f32 values as an f16 buffer
    fn upf16(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
        let bits: Vec<u16> = v
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let b = be.alloc(bits.len() * 2, BufferUsage::Staging).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
        b
    }

    // Reference attention. `window`>0 = sliding-window lower bound (gemma SWA); `scale_in`>0 overrides
    // the default 1/√hd (gemma4 = 1.0). Matches attn_kv.comp and attn_softmax.comp semantics.
    #[allow(clippy::too_many_arguments)]
    fn attn_kv_cpu(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        q_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        window: usize,
        scale_in: f32,
    ) -> Vec<f32> {
        let scale = if scale_in > 0.0 {
            scale_in
        } else {
            1.0 / (hd as f32).sqrt()
        };
        let mut o = vec![0f32; q_len * nh * hd];
        for ti in 0..q_len {
            let abs = pos_offset + ti;
            let lo = if window > 0 && abs + 1 > window {
                abs + 1 - window
            } else {
                0
            };
            for h in 0..nh {
                let kvh = h / (nh / nkv);
                let qb = (ti * nh + h) * hd;
                let mut sc = vec![0f32; abs + 1 - lo]; // valid keys [lo, abs]
                let mut mx = f32::NEG_INFINITY;
                for (jj, scj) in sc.iter_mut().enumerate() {
                    let kb = ((lo + jj) * nkv + kvh) * hd;
                    let d: f32 = (0..hd).map(|x| q[qb + x] * k[kb + x]).sum();
                    *scj = d * scale;
                    mx = mx.max(*scj);
                }
                let mut l = 0f32;
                for s in &sc {
                    l += (s - mx).exp();
                }
                let ob = (ti * nh + h) * hd;
                for (jj, s) in sc.iter().enumerate() {
                    let p = (s - mx).exp() / l;
                    let vb = ((lo + jj) * nkv + kvh) * hd;
                    for x in 0..hd {
                        o[ob + x] += p * v[vb + x];
                    }
                }
            }
        }
        o
    }

    fn run_attn_kv(q_len: usize, kv_len: usize, nh: usize, nkv: usize, hd: usize) {
        let be = VulkanBackend::new().unwrap();
        let pos_offset = kv_len - q_len; // new tokens are the last q_len of the cache
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        // q/k/v are f16 on the GPU; round the reference inputs to f16 too so the test isolates the
        // attention math (not f16 rounding).
        let q = r16(&gen(q_len * nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        let bq = upf16(&be, &q);
        let bk = upf16(&be, &k);
        let bv = upf16(&be, &v);
        let bo = be
            .alloc(q_len * nh * hd * 4, BufferUsage::Readback)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.attn_kv(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            0,     // full causal (no sliding window)
            0.0,   // default 1/√hd scale
            false, // k f16
            false, // v f16
            0,     // cap (unused for f16)
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; q_len * nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        println!("attn_kv q_len={q_len} kv_len={kv_len} max_err={err:e}");
        assert!(err < 5e-3, "attn_kv mismatch: {err}");
    }

    fn run_attn_kv_split(kv_len: usize, nh: usize, nkv: usize, hd: usize, scale: f32, win: usize) {
        let be = VulkanBackend::new().unwrap();
        let _ = be.llc();
        let chunk = 512usize;
        let n_chunks = kv_len.div_ceil(chunk);
        let pos_offset = kv_len - 1; // decode: one new token at the end
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let q = r16(&gen(nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        let bq = upf16(&be, &q);
        let bk = upf16(&be, &k);
        let bv = upf16(&be, &v);
        let bo = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
        let pm = be
            .alloc(nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.attn_kv_split(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            1,          // rows (decode shape)
            kv_len - 1, // pos of the single query row
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            win,
            None,  // canvas_lo: causal decode, not DiffusionGemma canvas
            false, // k f16
            false, // v f16
            0,     // cap (unused for f16)
            false, // batched: decode shape stays on the per-row grid
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let want = attn_kv_cpu(&q, &k, &v, 1, nh, nkv, hd, pos_offset, win, scale);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        println!("attn_kv_split kv_len={kv_len} n_chunks={n_chunks} win={win} max_err={err:e}");
        assert!(err < 5e-3, "split mismatch: {err}");
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attn_kv_split_dynac(
        kv_len: usize,
        cap: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        scale: f32,
        win: usize,
    ) {
        let be = VulkanBackend::new().unwrap();
        // Settle the cache figure before recording (the ladder reads it; the sweep must not run
        // with the recording open).
        let _ = be.llc();
        let chunk = cap.div_ceil(1024).max(64);
        let n_chunks = cap.div_ceil(chunk);
        let pos_offset = kv_len - 1;
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let q = r16(&gen(nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        let bq = upf16(&be, &q);
        let bk = upf16(&be, &k);
        let bv = upf16(&be, &v);
        let bo = be.alloc(nh * hd * 4, BufferUsage::Readback).unwrap();
        let pm = be
            .alloc(nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pl = be
            .alloc(nh * n_chunks * 4, BufferUsage::Activations)
            .unwrap();
        let pacc = be
            .alloc(nh * n_chunks * hd * 4, BufferUsage::Activations)
            .unwrap();
        let params = be.alloc(8, BufferUsage::Activations).unwrap();
        be.upload(
            params.as_ref(),
            bytemuck::cast_slice(&[pos_offset as u32, kv_len as u32]),
        )
        .unwrap();
        let args = be.alloc(16, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        let gqa = rec.attn_split_replay_gqa_heads(kv_len, nh, nkv, hd, chunk, win, false, false);
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, win);
        rec.attn_kv_split_dynac(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pacc.as_ref(),
            params.as_ref(),
            args.as_ref(),
            kv_len,
            nh,
            nkv,
            hd,
            chunk,
            n_chunks,
            scale,
            win,
            false, // f16 KV cache
            0,     // cap (unused for f16)
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let want = attn_kv_cpu(&q, &k, &v, 1, nh, nkv, hd, pos_offset, win, scale);
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        println!(
            "attn_kv_split_dynac kv={kv_len} cap={cap} n_chunks={n_chunks} win={win} max_err={err:e}"
        );
        assert!(err < 5e-3, "dynac split mismatch: {err}");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_kv_split_dynac_matches_cpu() {
        run_attn_kv_split_dynac(20, 68, 16, 8, 128, 0.0, 0); // shallow: 1 live chunk, tiny cap
        run_attn_kv_split_dynac(600, 8065, 9, 3, 64, 0.0, 0); // wide bake, few live
        run_attn_kv_split_dynac(8000, 8065, 16, 8, 128, 0.0, 0); // deep: 32 live chunks
        run_attn_kv_split_dynac(130, 40960, 4, 2, 128, 0.0, 0); // huge cap (chunk floor rises)
                                                                // gemma-family replay shapes: SWA windows (span-chunked grid) + explicit scale.
        run_attn_kv_split_dynac(2050, 8065, 16, 8, 256, 0.0, 512); // gemma3 SWA deep (window << kv)
        run_attn_kv_split_dynac(300, 8065, 16, 8, 256, 0.0, 512); // SWA shallow (kv < window)
        run_attn_kv_split_dynac(700, 8065, 16, 8, 256, 0.0, 640); // window not chunk-aligned
        run_attn_kv_split_dynac(4000, 8065, 8, 2, 512, 1.0, 1024); // gemma4 hd=512, scale=1.0, SWA
        run_attn_kv_split_dynac(900, 8065, 8, 4, 256, 1.0, 0); // gemma4 full-attn (scale only)
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_kv_split_matches_cpu() {
        run_attn_kv_split(600, 9, 3, 64, 0.0, 0); // 2 chunks
        run_attn_kv_split(2050, 9, 3, 64, 0.0, 0); // 5 chunks, partial last
        run_attn_kv_split(8000, 4, 2, 32, 0.0, 0); // 16 chunks
        run_attn_kv_split(830, 16, 2, 256, 0.0, 0); // qwen35 full-attn decode (hd=256 general path)
        run_attn_kv_split(2050, 16, 8, 256, 0.0, 0); // gemma SWA-shape decode (hd=256, GQA 16:8)
        run_attn_kv_split(2050, 16, 8, 256, 0.0, 512); // SWA window (chunks below lo → empty)
        run_attn_kv_split(4000, 8, 2, 512, 1.0, 1024); // gemma4 hd=512, scale=1.0, SWA
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_kv_decode_matches_cpu() {
        // decode: 1 new token over a cache; 2500 exercises multi-tile flash (>TILE=1024)
        run_attn_kv(1, 200, 9, 3, 64);
        run_attn_kv(1, 13, 4, 2, 32);
        run_attn_kv(1, 1, 4, 2, 32);
        run_attn_kv(1, 2500, 9, 3, 64);
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_kv_prefill_matches_cpu() {
        run_attn_kv(17, 17, 9, 3, 64);
        run_attn_kv(40, 1500, 9, 3, 64); // multi-tile prefill (kv_len > TILE)
                                         // gemma4: SWA layers (hd=256, GQA 16:8) and full layers (hd=512, GQA 16:1).
        run_attn_kv(17, 17, 16, 8, 256);
        run_attn_kv(17, 17, 16, 1, 512);
        run_attn_kv(1, 200, 16, 1, 512); // gemma4 full-layer decode
    }

    // upload f32 values as an f32 buffer (qk_norm_rope reads x / nw / freq_factors as f32).
    fn upf32(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
        let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    }

    /// CPU reference for fused per-head QK-norm (RMSNorm over hd) + NEOX RoPE (optional freq_factors).
    #[allow(clippy::too_many_arguments)]
    fn qk_norm_rope_cpu(
        x: &[f32],
        nw: &[f32],
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        rope_pos: usize,
        out_base: usize,
        eps: f32,
        ff: Option<&[f32]>,
    ) -> Vec<f32> {
        let mut y = vec![0f32; (out_base + rows) * nheads * hd];
        let hf = rope_dim / 2;
        for r in 0..rows {
            for h in 0..nheads {
                let ib = (r * nheads + h) * hd;
                let ss: f32 = (0..hd).map(|i| x[ib + i] * x[ib + i]).sum::<f32>() / hd as f32;
                let scale = 1.0 / (ss + eps).sqrt();
                let ob = ((out_base + r) * nheads + h) * hd;
                for p in 0..hf {
                    let (i0, i1) = (p, p + hf);
                    let a = x[ib + i0] * scale * nw[i0];
                    let b = x[ib + i1] * scale * nw[i1];
                    let freq = theta.powf(-2.0 * p as f32 / rope_dim as f32);
                    let mut ang = (rope_pos + r) as f32 * freq;
                    if let Some(ff) = ff {
                        ang /= ff[p];
                    }
                    let (s, c) = (ang.sin(), ang.cos());
                    y[ob + i0] = a * c - b * s;
                    y[ob + i1] = a * s + b * c;
                }
            }
        }
        y
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qk_norm_rope(
        rows: usize,
        nheads: usize,
        hd: usize,
        rope_dim: usize,
        theta: f32,
        rope_pos: usize,
        out_base: usize,
        with_ff: bool,
    ) {
        let be = VulkanBackend::new().unwrap();
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let x = gen(rows * nheads * hd, 1);
        let nw: Vec<f32> = gen(hd, 2).iter().map(|v| v + 1.05).collect(); // ~gemma norm weights near 1
                                                                          // proportional-rope freq_factors: first quarter rotate (1.0), rest unrotated (1e30) — like gemma4
        let ff: Vec<f32> = (0..rope_dim / 2)
            .map(|p| if p < rope_dim / 4 { 1.0 } else { 1e30 })
            .collect();
        let bx = upf32(&be, &x);
        let bnw = upf32(&be, &nw);
        let bff = upf32(&be, &ff);
        let y_len = (out_base + rows) * nheads * hd;
        let by = be.alloc(y_len * 2, BufferUsage::Readback).unwrap(); // f16 out
        let rec = be.recorder().unwrap();
        rec.qk_norm_rope(
            bx.as_ref(),
            bnw.as_ref(),
            by.as_ref(),
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            &*be.rope_freq_table(theta, rope_dim).unwrap(),
            rope_pos,
            out_base,
            1e-6,
            if with_ff { Some(bff.as_ref()) } else { None },
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; y_len * 2];
        be.download(by.as_ref(), &mut bytes).unwrap();
        let got: Vec<f32> = bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| half::f16::from_bits(u16::from_le_bytes(c)).to_f32())
            .collect();
        let want = qk_norm_rope_cpu(
            &x,
            &nw,
            rows,
            nheads,
            hd,
            rope_dim,
            theta,
            rope_pos,
            out_base,
            1e-6,
            if with_ff { Some(&ff) } else { None },
        );
        // compare only the rows the kernel actually wrote (out_base..out_base+rows)
        let mut err = 0f32;
        for r in 0..rows {
            for h in 0..nheads {
                for i in 0..hd {
                    let idx = ((out_base + r) * nheads + h) * hd + i;
                    err = infr_testkit::nan_max(err, (got[idx] - want[idx]).abs());
                }
            }
        }
        println!(
            "qk_norm_rope rows={rows} nheads={nheads} hd={hd} rope_dim={rope_dim} ff={with_ff} max_err={err:e}"
        );
        assert!(err < 1e-2, "qk_norm_rope mismatch: {err}");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn qk_norm_rope_matches_cpu() {
        run_qk_norm_rope(8, 4, 128, 128, 1e6, 0, 0, false); // qwen3 hd=128
        run_qk_norm_rope(8, 4, 256, 256, 1e4, 0, 0, false); // gemma3 hd=256
        run_qk_norm_rope(17, 16, 256, 256, 1e4, 5, 0, false); // gemma4 SWA Q (out_base=0)
        run_qk_norm_rope(17, 8, 256, 256, 1e4, 5, 5, false); // gemma4 SWA K (out_base=pos)
        run_qk_norm_rope(17, 16, 512, 512, 1e6, 5, 0, false); // gemma4 full Q
        run_qk_norm_rope(17, 1, 512, 512, 1e6, 5, 5, false); // gemma4 full K
        run_qk_norm_rope(17, 16, 512, 512, 1e6, 5, 0, true); // gemma4 full Q + freq_factors
        run_qk_norm_rope(17, 1, 512, 512, 1e6, 5, 5, true); // gemma4 full K + freq_factors
    }

    /// The dispatched kernel names of one `attention_prefill_nonfa`: the f16-score builds
    /// (`*_s16`) when `f16_scores` and the f32-score ones otherwise, never both.
    fn assert_nonfa_score_kernels(
        be: &VulkanBackend,
        grids: &crate::recorder::TestGrids,
        f16_scores: bool,
        label: &str,
    ) {
        let (suffix, other) = if f16_scores {
            ("_s16", "")
        } else {
            ("", "_s16")
        };
        let qk = if nonfa_qk_warp(be.tuning()) {
            "attn_qk_warp"
        } else {
            "attn_qk"
        };
        let ran = |name: &str| grids.iter().any(|(k, _)| *k == name);
        for base in [qk, "attn_softmax"] {
            assert!(
                ran(&format!("{base}{suffix}")),
                "{label}: {base}{suffix} did not run"
            );
            assert!(
                !ran(&format!("{base}{other}")),
                "{label}: {base}{other} ran"
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nonfa_matches_cpu() {
        let be = be_with(|_| {});
        if !crate::test_has_f16_coopmat(&be, "attention_prefill_nonfa_matches_cpu") {
            return;
        }
        let split = be_with(|v| v.tune.pin("attn_pv.splits", "4"));
        // Both score layouts: the f32 tile, and the f16 one the deep-chunk fallback takes, whose
        // bound is the same.
        for f16 in [false, true] {
            // hd=128 (qwen3), full causal, default scale — the pre-existing regression cases.
            run_attn_prefill_nonfa(&be, 64, 64, 2, 1, 128, 0, 0.0, f16);
            run_attn_prefill_nonfa(&be, 128, 200, 4, 2, 128, 0, 0.0, f16);
            run_attn_prefill_nonfa(&be, 70, 70, 2, 2, 128, 0, 0.0, f16);
            run_attn_prefill_nonfa(&be, 192, 500, 2, 1, 128, 0, 0.0, f16);
            run_attn_prefill_nonfa(&be, 80, 300, 9, 3, 64, 0, 0.0, f16);
            // gemma: hd=256 (SWA, GQA 16:8) and hd=512 (full, GQA 16:1), with the sliding-window
            // mask and the scale override (gemma4 = 1.0). These are the paths the new routing
            // exercises.
            // gemma4 SWA, gemma4 full, gemma3 SWA, then SWA with non-64-aligned q.
            run_attn_prefill_nonfa(&be, 128, 300, 16, 8, 256, 100, 1.0, f16);
            run_attn_prefill_nonfa(&be, 128, 300, 16, 1, 512, 0, 1.0, f16);
            run_attn_prefill_nonfa(&be, 128, 300, 16, 8, 256, 100, 0.0, f16);
            run_attn_prefill_nonfa(&be, 70, 400, 16, 8, 256, 64, 1.0, f16);
            // Force the split-K PV path (n_splits>1) and verify the partial-sum reduce is correct,
            // incl. with a window (split reduce must respect the softmax mask) and hd=512.
            run_attn_prefill_nonfa(&split, 70, 300, 4, 2, 128, 0, 0.0, f16);
            run_attn_prefill_nonfa(&split, 128, 500, 2, 1, 128, 0, 0.0, f16);
            // SWA, long kv, then hd=512, long kv.
            run_attn_prefill_nonfa(&split, 128, 3000, 16, 8, 256, 200, 1.0, f16);
            run_attn_prefill_nonfa(&split, 128, 3000, 16, 1, 512, 0, 1.0, f16);
        }
    }

    /// A split override of zero falls back to the adaptive policy, like an out-of-range one,
    /// instead of reaching the `ksplit` division.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_zero_split_override_falls_back() {
        let zero = be_with(|v| {
            v.tune.pin("attn_pv.splits", "0");
            v.tune.pin("attn_flash.splits", "0");
        });
        if !crate::test_has_f16_coopmat(&zero, "attention_zero_split_override_falls_back") {
            return;
        }
        run_attn_prefill_nonfa(&zero, 70, 300, 4, 2, 128, 0, 0.0, false);
        run_attn_prefill_flash(&zero, 128, 500, 2, 1, 128);
        run_attn_flash_reg(&zero, 200, 600, 2, 1, 128);
    }

    /// With push descriptors every binding goes into the command buffer, so a recorder there
    /// creates no descriptor pool.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn push_descriptor_recorder_creates_no_pool() {
        let be = be_with(|_| {});
        if be.shared.push_descriptor.is_none() {
            eprintln!(
                "skip: push_descriptor_recorder_creates_no_pool needs VK_KHR_push_descriptor"
            );
            return;
        }
        let y = be.alloc(64 * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.scale(y.as_ref(), 2.0, 64);
        assert!(
            rec.pools.borrow().is_empty(),
            "push-descriptor recorder created a pool"
        );
        rec.finish().unwrap();
    }

    #[allow(clippy::too_many_arguments)]
    fn run_attn_prefill_nonfa(
        be: &VulkanBackend,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        window: usize,
        scale: f32,
        f16_scores: bool,
    ) {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let kv_pad = kv_len.div_ceil(256) * 256; // recorder pads kv to 256 (8-warp attn_qk BN)
        let score_size = if f16_scores { 2 } else { 4 };
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let q = r16(&gen(q_len * nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        let mut qp = q.clone();
        qp.resize(mpad * nh * hd, 0.0);
        // K/V must cover the padded kv (the kernel reads padded rows; softmax masks them).
        let mut kp = k.clone();
        kp.resize((kv_pad + 64) * nkv * hd, 0.0);
        let mut vp = v.clone();
        vp.resize((kv_pad + 64) * nkv * hd, 0.0);
        let bq = upf16(be, &qp);
        let bk = upf16(be, &kp);
        let bv = upf16(be, &vp);
        let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
        let bs = be
            .alloc(nh * mpad * kv_pad * score_size, BufferUsage::Activations)
            .unwrap();
        let bpv = be
            .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        let ((), grids) = crate::recorder::capture_test_grids(|| {
            rec.attention_prefill_nonfa(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                bo.as_ref(),
                bs.as_ref(),
                bpv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                window,
                scale,
                f16_scores,
            )
        });
        assert_nonfa_score_kernels(be, &grids, f16_scores, "attn_prefill_nonfa");
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, window, scale);
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let err = got[..q_len * nh * hd]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        println!(
            "attn_prefill_nonfa q_len={q_len} kv_len={kv_len} f16_scores={f16_scores} \
             max_err={err:e}"
        );
        assert!(err < 5e-3, "attn_prefill_nonfa mismatch: {err}");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_flash_matches_cpu() {
        let be = be_with(|v| v.tune.pin("attn_flash.sg_rows", "false"));
        if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_matches_cpu") {
            return;
        }
        for &(q, kv, nh, nkv, hd) in &[
            (64usize, 64usize, 2usize, 1usize, 128usize),
            (128, 200, 4, 2, 128),
            (70, 70, 2, 2, 128),
            (192, 500, 2, 1, 128),
            (80, 300, 9, 3, 64),
            (448, 2000, 16, 8, 128), // qwen3-shaped, multi-block kv
        ] {
            run_attn_prefill_flash(&be, q, kv, nh, nkv, hd);
        }
        // force the split-K flash path (partial+combine) and verify the merge is correct
        let split = be_with(|v| {
            v.tune.pin("attn_flash.splits", "4");
            v.tune.pin("attn_flash.sg_rows", "false");
        });
        run_attn_prefill_flash(&split, 64, 2000, 16, 8, 128);
        run_attn_prefill_flash(&split, 128, 500, 2, 1, 128);
        // Force the bm=32 tile (otherwise selected on sub-64 KB-shared devices like NVIDIA /
        // MoltenVK, for partial tiles, and where a tuning row sets `attn_flash.force_bm32`) so the
        // small shaders get numeric-parity coverage on any GPU: the fused kernel
        // (hd=64), the warp split-K partial+combine (hd=128), and the non-warp partial
        // (`flash_warp = false`). Without this, a 64 KB device that no such row matches exercises
        // only the bm=64 build.
        let bm32 = be_with(|v| {
            v.tune.pin("attn_flash.force_bm32", "true");
            v.tune.pin("attn_flash.sg_rows", "false");
        });
        run_attn_prefill_flash(&bm32, 80, 300, 9, 3, 64); // fused attn_flash_bm32
        run_attn_prefill_flash(&bm32, 128, 200, 4, 2, 128); // warp partial+combine (bm32)
        run_attn_prefill_flash(&bm32, 448, 2000, 16, 8, 128); // warp, multi-block kv
        let bm32_nowarp = be_with(|v| {
            v.tune.pin("attn_flash.force_bm32", "true");
            v.tune.pin("attn_flash.warp", "false");
        });
        run_attn_prefill_flash(&bm32_nowarp, 128, 500, 2, 1, 128); // non-warp attn_flash_partial_bm32

        // `attn_flash.sg_rows`: attn_flash_sg at one split and at several (the cases above pin it
        // off, so a row that turns it on leaves them on the warp/own builds).
        let sg = be_with(|v| v.tune.pin("attn_flash.sg_rows", "true"));
        run_attn_prefill_flash(&sg, 70, 70, 2, 2, 128);
        run_attn_prefill_flash(&sg, 448, 2000, 16, 8, 128);
        let sg_split = be_with(|v| {
            v.tune.pin("attn_flash.sg_rows", "true");
            v.tune.pin("attn_flash.splits", "4");
        });
        run_attn_prefill_flash(&sg_split, 64, 2000, 16, 8, 128);
        run_attn_prefill_flash(&sg_split, 128, 500, 2, 1, 128);
        assert_eq!(flash_builds(&sg), ["attn_flash_sg"]);
        assert_eq!(flash_builds(&sg_split), ["attn_flash_sg"]);
    }

    /// `attn_flash.coopmat2`: the `VK_NV_cooperative_matrix2` flash partial against the CPU
    /// reference (`run_attn_prefill_flash`'s bound, max abs error < 5e-3 on f16 Q/K/V), at one split
    /// and at several, over GQA, a partial query tile, multi-block kv and kv past the last full
    /// block. Skips without `caps.coopmat2` (no device on the dev box has it): the test an NVIDIA
    /// Ada / Blackwell run validates the build with.
    #[test]
    #[ignore = "requires a Vulkan GPU with VK_NV_cooperative_matrix2"]
    fn attention_prefill_flash_coopmat2_matches_cpu() {
        let be = be_with(|v| v.tune.pin("attn_flash.coopmat2", "true"));
        if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_coopmat2_matches_cpu") {
            return;
        }
        if !be.caps().coopmat2 {
            eprintln!(
                "skip: attention_prefill_flash_coopmat2_matches_cpu needs VK_NV_cooperative_matrix2"
            );
            return;
        }
        // Plain, over GQA, a partial query tile, multi-block kv, kv past the last full block and
        // a small-m deep-kv shape; planted (the two high keys that exercise the correction paths,
        // and with two KV heads or more the +inf key, see `run_attn_prefill_flash_with`) where
        // the prefix before the query rows is long enough for the planted keys to land in an
        // earlier block than the last (kv - q >= 128, as in
        // `attention_prefill_flash_rescale_skip_matches_cpu`).
        for &(q, kv, nh, nkv, hd) in &[
            (64usize, 64usize, 2usize, 1usize, 128usize),
            (128, 200, 4, 2, 128),
            (70, 70, 2, 2, 128),
            (192, 500, 2, 1, 128),
            (448, 2000, 16, 8, 128),
            (16, 2048, 8, 2, 128),
        ] {
            run_attn_prefill_flash(&be, q, kv, nh, nkv, hd);
            if kv - q >= 128 {
                run_attn_prefill_flash_with(&be, q, kv, nh, nkv, hd, true);
            }
        }
        let split = be_with(|v| {
            v.tune.pin("attn_flash.coopmat2", "true");
            v.tune.pin("attn_flash.splits", "4");
        });
        run_attn_prefill_flash(&split, 64, 2000, 16, 8, 128);
        run_attn_prefill_flash(&split, 128, 500, 2, 1, 128);
        run_attn_prefill_flash_with(&split, 64, 2000, 16, 8, 128, true);
        // Precedence: with the GQA fold, `sg_rows` and `row_own` all on, a small-m GQA deep shape
        // the fold would take (8 rows x a group of 4 = 32 folded rows, past `min_kv_deep`) still
        // takes the coopmat2 build.
        let all = be_with(|v| {
            v.tune.pin("attn_flash.coopmat2", "true");
            v.tune.pin("attn_flash.gqa_fold", "true");
            v.tune.pin("attn_flash.sg_rows", "true");
            v.tune.pin("attn_flash.row_own", "true");
        });
        let (rows, kv, nh, nkv) = (8usize, 8192usize, 32usize, 8usize);
        // The same tuning without coopmat2 folds this call, so the case shows coopmat2 overriding
        // the fold rather than a shape the fold would have passed on anyway.
        let mut no_cm2 = all.tuning().clone();
        no_cm2.flash_coopmat2 = false;
        assert!(
            flash_fold_plan(
                &no_cm2,
                all.max_shared_memory_bytes(),
                all.caps().compute_units,
                rows,
                nh,
                nkv,
                kv,
            )
            .is_some(),
            "the precedence shape is not one the GQA fold takes"
        );
        run_attn_prefill_flash(&all, rows, kv, nh, nkv, 128);
        assert_eq!(flash_builds(&be), ["attn_flash_cm2"]);
        assert_eq!(flash_builds(&split), ["attn_flash_cm2"]);
        assert_eq!(flash_builds(&all), ["attn_flash_cm2"]);
    }

    /// One `moe_f16_coopvec_gemv_matches_host` case and the launch shape it is there to take.
    #[derive(Clone, Copy)]
    struct CoopvecMoeCase {
        in_f: usize,
        out_f: usize,
        n_used: usize,
        rows: usize,
        x_per_slot: bool,
        /// `WIDE_SPLIT_AT` for the run (`None`: the real `MAX_GROUP_COUNT_X`).
        split_at: Option<u32>,
        /// The `(x, y)` workgroup grid the dispatch takes.
        grid: (u32, u32),
    }

    /// The fused gate/up shape (`out_f = 2 * n_ff`, shared input) and the down shape (per-slot
    /// input), at one workgroup, several in one row, a 2-D split that divides exactly, and one
    /// with a padding workgroup.
    const COOPVEC_MOE_CASES: &[CoopvecMoeCase] = &[
        // 1 token x 4 slots x 64 tiles = 256 invocations: 4 workgroups in one row.
        CoopvecMoeCase {
            in_f: 128,
            out_f: 1024,
            n_used: 4,
            rows: 1,
            x_per_slot: false,
            split_at: None,
            grid: (4, 1),
        },
        // 3 x 2 x 32 = 192: 3 workgroups.
        CoopvecMoeCase {
            in_f: 128,
            out_f: 512,
            n_used: 2,
            rows: 3,
            x_per_slot: false,
            split_at: None,
            grid: (3, 1),
        },
        // 3 x 4 x 32 = 384: 6 workgroups, split 2 x 3 exactly.
        CoopvecMoeCase {
            in_f: 128,
            out_f: 512,
            n_used: 4,
            rows: 3,
            x_per_slot: false,
            split_at: Some(2),
            grid: (2, 3),
        },
        // 1 x 2 x 8 = 16: one partly filled workgroup.
        CoopvecMoeCase {
            in_f: 256,
            out_f: 128,
            n_used: 2,
            rows: 1,
            x_per_slot: true,
            split_at: None,
            grid: (1, 1),
        },
        // 5 x 4 x 8 = 160: 3 workgroups, split 2 x 2 with one padding workgroup.
        CoopvecMoeCase {
            in_f: 256,
            out_f: 128,
            n_used: 4,
            rows: 5,
            x_per_slot: true,
            split_at: Some(2),
            grid: (2, 2),
        },
    ];

    /// The launch shapes `moe_f16_coopvec_gemv_matches_host` relies on, held on the host with the
    /// recorder's own arithmetic (`idm_f16_coopvec_groups`, `Recorder::wide_grid`), so a case
    /// that stops taking its shape fails here rather than only on a coopvec GPU.
    #[test]
    fn coopvec_moe_cases_take_their_grids() {
        let (mut single, mut row, mut exact_split, mut padded_split) = (false, false, false, false);
        for c in COOPVEC_MOE_CASES {
            let groups = crate::gemm::idm_f16_coopvec_groups(c.rows, c.n_used, c.out_f);
            let max_x = c.split_at.unwrap_or(Recorder::MAX_GROUP_COUNT_X);
            let grid = Recorder::wide_grid(groups, max_x);
            assert_eq!(
                grid, c.grid,
                "in_f={} out_f={} n_used={} rows={}: {groups} workgroups",
                c.in_f, c.out_f, c.n_used, c.rows
            );
            assert_eq!(
                c.split_at.is_some(),
                grid.1 > 1,
                "a lowered split point is only set where it splits"
            );
            single |= groups == 1;
            row |= groups > 1 && grid.1 == 1;
            exact_split |= grid.1 > 1 && grid.0 * grid.1 == groups;
            padded_split |= grid.1 > 1 && grid.0 * grid.1 > groups;
        }
        assert!(single && row && exact_split && padded_split);
    }

    /// `moe.coopvec`: the `VK_NV_cooperative_vector` MoE expert GEMV over an F16 bank against an
    /// f64 host reference on the unrounded f32 activations (what the float `native_idm_f16` path
    /// and the CPU compute). It is meant to catch an addressing error (wrong expert, 16-row tile,
    /// K step or activation row: each an O(1) error per output), not to grade rounding. The bound
    /// is the kernel's own rounding: `x` converted to f16 (a relative error of at most 2^-10 per
    /// term, since an undecorated `OpFConvert` need not round to nearest) plus an f32
    /// accumulation over `in_f` terms (`in_f * 2^-23` relative), both of the row's `sum |x * w|`.
    ///
    /// Covers shared input (the fused gate/up shape, `out_f = 2 * n_ff`) and per-slot input (the
    /// down shape), one token and several, and the launch shapes [`COOPVEC_MOE_CASES`] lists: a
    /// single workgroup, several in one row, and the 2-D grid split (`WIDE_SPLIT_AT` lowered)
    /// both dividing exactly and with a padding workgroup. `coopvec_moe_cases_take_their_grids`
    /// holds those launch shapes on the host. Skips without `caps.coopvec_f16_f32` (no device on
    /// the dev box has it): the test an NVIDIA run validates the build with.
    #[test]
    #[ignore = "requires a Vulkan GPU with VK_NV_cooperative_vector"]
    fn moe_f16_coopvec_gemv_matches_host() {
        let be = be_with(|v| v.tune.pin("moe.coopvec", "true"));
        if !(be.caps().f16 && be.caps().coopvec_f16_f32) {
            eprintln!(
                "skip: moe_f16_coopvec_gemv_matches_host needs VK_NV_cooperative_vector with an \
                 F16-input / F32-result entry"
            );
            return;
        }
        let n_expert = 8usize;
        for case in COOPVEC_MOE_CASES {
            let CoopvecMoeCase {
                in_f,
                out_f,
                n_used,
                rows,
                x_per_slot,
                split_at: split,
                grid,
            } = *case;
            let stride = in_f * out_f;
            let w = r16(&(0..n_expert * stride)
                .map(|i| (((i * 7 + 3) % 31) as f32 - 15.0) * 0.01)
                .collect::<Vec<_>>());
            let wbits: Vec<u16> = w
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();
            let wbuf = be.alloc(wbits.len() * 2, BufferUsage::Weights).unwrap();
            be.upload(wbuf.as_ref(), bytemuck::cast_slice(&wbits))
                .unwrap();
            let n_x = if x_per_slot { rows * n_used } else { rows };
            let x: Vec<f32> = (0..n_x * in_f)
                .map(|i| (((i * 13 + 5) % 23) as f32 - 11.0) * 0.0317)
                .collect();
            let ids: Vec<u32> = (0..rows * n_used)
                .map(|i| ((i * 3 + 1) % n_expert) as u32)
                .collect();
            let xb = upf32(&be, &x);
            let idb = be.alloc(ids.len() * 4, BufferUsage::Staging).unwrap();
            be.upload(idb.as_ref(), bytemuck::cast_slice(&ids)).unwrap();
            let y = be
                .alloc(rows * n_used * out_f * 4, BufferUsage::Readback)
                .unwrap();
            WIDE_SPLIT_AT.with(|c| c.set(split));
            WIDE_SPLITS.with(|c| c.set(0));
            let rec = be.recorder().unwrap();
            rec.linear_native_id_multi(
                infr_core::DType::F16,
                wbuf.as_ref(),
                idb.as_ref(),
                n_used,
                stride,
                xb.as_ref(),
                x_per_slot,
                y.as_ref(),
                in_f,
                out_f,
                rows,
            );
            rec.finish().unwrap();
            WIDE_SPLIT_AT.with(|c| c.set(None));
            let splits = WIDE_SPLITS.with(std::cell::Cell::get);
            assert_eq!(splits > 0, grid.1 > 1, "2-D split taken: {splits}");
            let mut bytes = vec![0u8; rows * n_used * out_f * 4];
            be.download(y.as_ref(), &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            let rel = 2f64.powi(-10) + in_f as f64 * 2f64.powi(-23);
            for sg in 0..rows * n_used {
                let xo = if x_per_slot { sg } else { sg / n_used } * in_f;
                let wo = ids[sg] as usize * stride;
                for o in 0..out_f {
                    let (mut want, mut mag) = (0f64, 0f64);
                    for k in 0..in_f {
                        let p = x[xo + k] as f64 * w[wo + o * in_f + k] as f64;
                        want += p;
                        mag += p.abs();
                    }
                    let err = (got[sg * out_f + o] as f64 - want).abs();
                    assert!(
                        err <= rel * mag,
                        "in_f={in_f} out_f={out_f} rows={rows} x_per_slot={x_per_slot} \
                         slot {sg} out {o}: got {} want {want} (err {err:e}, bound {:e})",
                        got[sg * out_f + o],
                        rel * mag
                    );
                }
            }
        }
        assert!(
            be.shared
                .kernels
                .lock()
                .unwrap()
                .contains_key("native_idm_f16_coopvec"),
            "the F16 bank did not take the coopvec build (is the weight arena 64-byte aligned?)"
        );
    }

    fn run_attn_prefill_flash(
        be: &VulkanBackend,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) {
        run_attn_prefill_flash_with(be, q_len, kv_len, nh, nkv, hd, false);
    }

    /// The flash prefill kernels skip their O rescale for a key block in which every row's
    /// correction is exactly 1.0 (no row's max moved), and take it otherwise. Planted (`run_attn_prefill_flash_with`): two keys scoring far above every
    /// other key, the second a little higher, so the block holding it rescales by a correction
    /// between 0.5 and 1.0 and the later blocks of every row that sees it skip; and, with two
    /// KV heads or more, a `+inf` key in KV head 0 early in the prefix, so
    /// that head's rows take a NaN correction in every later block: that runs the NaN path, but
    /// those rows are NaN whether it skips or rescales, so only their confinement to KV head 0's
    /// query heads is checked. Every row whose reference
    /// is finite is held to the CPU reference, over the builds and splits of
    /// `attention_prefill_flash_matches_cpu`, `attn_flash_sg` among them.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_flash_rescale_skip_matches_cpu() {
        const NAME: &str = "attention_prefill_flash_rescale_skip_matches_cpu";
        let be = be_with(|v| v.tune.pin("attn_flash.sg_rows", "false"));
        if !crate::test_has_f16_coopmat(&be, NAME) {
            return;
        }
        let shapes: &[(usize, usize, usize, usize, usize)] = &[
            (128, 200, 4, 2, 128),
            (70, 700, 2, 2, 128),
            (192, 500, 2, 1, 128),
            (80, 300, 9, 3, 64),
            (448, 2000, 16, 8, 128),
        ];
        for &(q, kv, nh, nkv, hd) in shapes {
            run_attn_prefill_flash_with(&be, q, kv, nh, nkv, hd, true);
        }
        let split = be_with(|v| {
            v.tune.pin("attn_flash.splits", "4");
            v.tune.pin("attn_flash.sg_rows", "false");
        });
        run_attn_prefill_flash_with(&split, 64, 2000, 16, 8, 128, true);
        run_attn_prefill_flash_with(&split, 128, 500, 2, 1, 128, true);
        let bm32 = be_with(|v| {
            v.tune.pin("attn_flash.force_bm32", "true");
            v.tune.pin("attn_flash.sg_rows", "false");
        });
        run_attn_prefill_flash_with(&bm32, 80, 300, 9, 3, 64, true);
        run_attn_prefill_flash_with(&bm32, 448, 2000, 16, 8, 128, true);
        let bm32_nowarp = be_with(|v| {
            v.tune.pin("attn_flash.force_bm32", "true");
            v.tune.pin("attn_flash.warp", "false");
        });
        run_attn_prefill_flash_with(&bm32_nowarp, 128, 500, 2, 1, 128, true);
        let nowarp_split = be_with(|v| {
            v.tune.pin("attn_flash.splits", "3");
            v.tune.pin("attn_flash.warp", "false");
        });
        run_attn_prefill_flash_with(&nowarp_split, 70, 700, 2, 2, 128, true);
        let sg = be_with(|v| v.tune.pin("attn_flash.sg_rows", "true"));
        for &(q, kv, nh, nkv, hd) in shapes.iter().filter(|s| s.4 == 128) {
            run_attn_prefill_flash_with(&sg, q, kv, nh, nkv, hd, true);
        }
        let sg_split = be_with(|v| {
            v.tune.pin("attn_flash.sg_rows", "true");
            v.tune.pin("attn_flash.splits", "4");
        });
        run_attn_prefill_flash_with(&sg_split, 64, 2000, 16, 8, 128, true);
        run_attn_prefill_flash_with(&sg_split, 128, 500, 2, 1, 128, true);
        assert_eq!(flash_builds(&sg), ["attn_flash_sg"]);
        assert_eq!(flash_builds(&sg_split), ["attn_flash_sg"]);
    }

    /// [`run_attn_prefill_flash`], with the rescale plants of
    /// `attention_prefill_flash_rescale_skip_matches_cpu` when `plant` is set.
    #[allow(clippy::too_many_arguments)]
    fn run_attn_prefill_flash_with(
        be: &VulkanBackend,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        plant: bool,
    ) {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(64) * 64;
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let mut q = r16(&gen(q_len * nh * hd, 1));
        let mut k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        // The planted keys score through dimension 0 alone, where every query is 1.0.
        // Two keys far above the rest, `mid` then `big` a few tenths higher, early enough that
        // every row sees both and blocks follow `big` in every row's range.
        let (mid, big) = (pos_offset / 4, pos_offset * 3 / 4);
        let (k_mid, k_big) = (68.0f32, 72.0f32);
        let inf = (nkv >= 2 && pos_offset >= 128).then_some(pos_offset / 2);
        if plant {
            for x in q.chunks_mut(hd) {
                x[0] = 1.0;
            }
            for (j, x) in [(mid, k_mid), (big, k_big)] {
                for kvh in 0..nkv {
                    let b = (j * nkv + kvh) * hd;
                    k[b..b + hd].fill(0.0);
                    k[b] = x;
                }
            }
            if let Some(j) = inf {
                let b = j * nkv * hd;
                k[b..b + hd].fill(0.0);
                k[b] = f32::INFINITY;
            }
        }
        let mut qp = q.clone();
        qp.resize(mpad * nh * hd, 0.0);
        let mut kp = k.clone();
        kp.resize((kv_len + 64) * nkv * hd, 0.0);
        let mut vp = v.clone();
        vp.resize((kv_len + 64) * nkv * hd, 0.0);
        let bq = upf16(be, &qp);
        let bk = upf16(be, &kp);
        let bv = upf16(be, &vp);
        let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
        let po = be
            .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let pmb = be
            .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let plb = be
            .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.attention_prefill_flash(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            FlashStage::Off,
            None,
            0.0,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
        if plant {
            let label = format!("attn_prefill_flash planted q_len={q_len} kv_len={kv_len}");
            // `mid` and `big` outscore every other finite key by a wide margin. So where they
            // fall in different blocks, `big`'s block takes a correction of exp(mid - big),
            // between 0.5 and 1.0 and weighing on `mid`'s large share of O, which a skip there
            // would leave unscaled; and no later block moves the max of a row that sees `big`,
            // so its correction there is exactly exp(0) = 1.0 and the block skips.
            let scale = 1.0 / (hd as f32).sqrt();
            let mut other = f32::NEG_INFINITY;
            for (qi, x) in q.chunks(hd).enumerate() {
                let kvh = (qi % nh) / (nh / nkv);
                for j in (0..kv_len).filter(|&j| j != mid && j != big && Some(j) != inf) {
                    let b = (j * nkv + kvh) * hd;
                    let d: f32 = x.iter().zip(&k[b..b + hd]).map(|(a, c)| a * c).sum();
                    other = other.max(d * scale);
                }
            }
            let corr = ((k_mid - k_big) * scale).exp();
            assert!(
                k_mid * scale - other > 1.0 && (0.5..1.0).contains(&corr),
                "{label}: the planted keys score {} and {} against {other}",
                k_mid * scale,
                k_big * scale
            );
            let (compared, poisoned) =
                finite_rows_match(&label, &got[..q_len * nh * hd], &want, hd, nh, 5e-3, |_| {
                    false
                });
            assert!(compared > 0, "{label}: no row was compared");
            assert!(
                big / 64 < (pos_offset + q_len - 1) / 64,
                "{label}: no key block follows the big key's, so none would skip"
            );
            // The +inf key makes every row of KV head 0's query heads NaN, on the host too.
            assert_eq!(
                poisoned,
                if inf.is_some() { q_len * (nh / nkv) } else { 0 },
                "{label}: the +inf key poisoned an unexpected number of rows"
            );
            println!(
                "{label}: compared {compared} slices, {poisoned} poisoned (keys {mid} and \
                 {big}, +inf key {inf:?})"
            );
            return;
        }
        let err = got[..q_len * nh * hd]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        println!("attn_prefill_flash q_len={q_len} kv_len={kv_len} max_err={err:e}");
        assert!(err < 5e-3, "attn_prefill_flash mismatch: {err}");
    }

    /// Plan 27 S5: the GQA-folded flash prefill (`attn_flash.gqa_fold`), at the deep short-suffix
    /// shapes the tier could not reach before. A tile row is a (token, query head) pair, so a
    /// 2/4/8/16-row suffix fills a 16/32/64-row tile. Each shape is held to the CPU reference,
    /// and the dispatch is checked to be the folded build at the plan's tile, grid and split
    /// count. The folded output is also compared with the unfolded accumulator-O build's on the
    /// same input, reporting the worst |Δ| and the KL between the two per-head output
    /// distributions. That comparison is not a proof the fold ran: where the two split policies
    /// happen to agree on a count, the two builds compute every row identically, and the test
    /// asserts the outputs are then bit-identical.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_flash_gqa_fold_matches_cpu() {
        const NAME: &str = "attention_prefill_flash_gqa_fold_matches_cpu";
        // Leave `attn_flash.sg_rows` at the device default (true on RX 7900 XTX AMD Windows and
        // RX 9060 XT RADV): `gqa_fold` must take precedence over `sg_rows` on small-m GQA calls.
        let be = be_with(|v| {
            v.tune.pin("attn_flash.gqa_fold", "true");
        });
        if !crate::test_has_f16_coopmat(&be, NAME) {
            return;
        }
        // The unfolded arm runs the same kernel without the fold. The row mapping alone moves no
        // bits, so the two outputs differ only where their split boundaries do.
        let plain_be = be_with(|v| {
            v.tune.pin("attn_flash.gqa_fold", "false");
            v.tune.pin("attn_flash.row_own", "true");
            v.tune.pin("attn_flash.sg_rows", "false");
        });
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let hd = 128usize;
        // (rows, keys, nh, nkv, non-finite K/V past kv_len): deep suffixes whose folded rows fill
        // a tile, including multi-tile partial-last-tile shapes (`tile > 0` with `qr0 + qtok >
        // q_len`). The last leaves NaN/∞ in the rows past kv_len, which the masked V read must not
        // take in.
        let cases: &[(usize, usize, usize, usize, bool)] = &[
            (2, 8704, 32, 8, false),
            (4, 8704, 32, 8, false),
            (6, 8704, 32, 8, false),
            (8, 8704, 32, 4, false),
            (10, 8704, 32, 4, false),
            (8, 9000, 32, 4, false),
            (16, 8704, 16, 8, false),
            (8, 8704, 32, 4, true),
        ];
        for &(q_len, kv_len, nh, nkv, stale) in cases {
            let pos_offset = kv_len - q_len;
            let mpad = q_len.div_ceil(64) * 64;
            let q = r16(&gen(q_len * nh * hd, 1));
            let k = r16(&gen(kv_len * nkv * hd, 2));
            let v = r16(&gen(kv_len * nkv * hd, 3));
            let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
            let padrows = kv_len + 128;
            let mut qp = q.clone();
            qp.resize(mpad * nh * hd, 0.0);
            let mut kp = k.clone();
            kp.resize(padrows * nkv * hd, 0.0);
            let mut vp = v.clone();
            vp.resize(padrows * nkv * hd, 0.0);
            if stale {
                for j in kv_len..padrows {
                    let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                    let b = j * nkv * hd;
                    kp[b..b + nkv * hd].fill(x);
                    vp[b..b + nkv * hd].fill(x);
                }
            }
            let run = |be: &VulkanBackend, splits: usize| -> Vec<f32> {
                let bq = upf16(be, &qp);
                let bk = upf16(be, &kp);
                let bv = upf16(be, &vp);
                let bytes = run_flash_bytes_with_splits(
                    be,
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Off,
                    None,
                    splits,
                );
                bytemuck::cast_slice(&bytes).to_vec()
            };
            let (fold_bm, fold_splits) = flash_fold_plan(
                be.tuning(),
                be.max_shared_memory_bytes(),
                be.caps().compute_units,
                q_len,
                nh,
                nkv,
                kv_len,
            )
            .unwrap_or_else(|| {
                panic!("{NAME}: q={q_len} kv={kv_len} nh={nh} nkv={nkv} takes no fold plan")
            });
            let label = format!("{NAME} q={q_len} kv={kv_len} nh={nh} nkv={nkv} bm={fold_bm}");
            // The fold must actually have run: the partial dispatched is the folded build at
            // the plan's tile, over one workgroup a (query tile, KV head) and the plan's splits.
            // The outputs alone cannot show it: where the unfolded build happens to resolve the
            // same split boundaries, the two compute every row in the same order.
            let (got, grids) =
                crate::recorder::capture_test_grids(|| run(&be, fold_splits as usize));
            let (fold_name, _) = crate::gemm::attn_flash_own_fold_spv(fold_bm);
            let fold_wg = (q_len as u32).div_ceil(fold_bm / (nh / nkv) as u32) * nkv as u32;
            let partials: Vec<_> = grids
                .iter()
                .filter(|(k, _)| *k != "attn_flash_combine")
                .collect();
            assert_eq!(
                partials,
                [&(fold_name, [fold_wg, fold_splits, 1])],
                "{label}: the folded partial did not run"
            );
            let folded = &got[..q_len * nh * hd];
            let (compared, _) = finite_rows_match(&label, folded, &want, hd, nh, 5e-3, |_| false);
            assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
            // The scratch is sized for the unfolded ceiling; the split count is what the plain
            // policy resolves, read off the dispatched grid.
            let (plain, plain_grids) = crate::recorder::capture_test_grids(|| {
                run(&plain_be, crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize)
            });
            let plain_parts: Vec<_> = plain_grids
                .iter()
                .filter(|(k, _)| *k != "attn_flash_combine")
                .collect();
            let [&(plain_name, [_, plain_splits, _])] = plain_parts[..] else {
                panic!("{label}: the unfolded arm ran {plain_parts:?}");
            };
            assert!(
                plain_name.starts_with("attn_flash_own") && !plain_name.contains("fold"),
                "{label}: the unfolded arm ran {plain_name}"
            );
            let plain = &plain[..q_len * nh * hd];
            let max_delta = folded
                .iter()
                .zip(plain)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, infr_testkit::nan_max);
            if plain_splits == fold_splits {
                assert_eq!(
                    max_delta, 0.0,
                    "{label}: both arms ran {fold_splits} splits, so the outputs must match bit \
                     for bit"
                );
            }
            // KL between the per-(row, head) softmaxes of the two output vectors, as a second
            // view of how far the fold's bits moved (the kernel's own accuracy check above is
            // against the CPU).
            let mut max_kl = 0.0f64;
            for (a, b) in folded.chunks(hd).zip(plain.chunks(hd)) {
                let (pa, pb) = (softmax64(a), softmax64(b));
                let kl: f64 = pa.iter().zip(&pb).map(|(p, q)| p * (p / q).ln()).sum();
                max_kl = max_kl.max(kl);
            }
            println!(
                "{label}: splits={fold_splits} unfolded splits={plain_splits} max_err={:e} \
                 max|Δ| unfolded={max_delta:e} max KL={max_kl:e}",
                folded
                    .iter()
                    .zip(&want)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0f32, f32::max)
            );
        }
    }

    /// The flash prefill takes any score scale: a YaRN file's `gain/√hd` and gemma4's 1.0 as well
    /// as the default, on the routes the shared flash kernels serve here (the fused kernel, the
    /// split-K partial and warp builds, the 32-row tile, the accumulator-O and subgroup-row
    /// builds, the GQA fold, the staged build and the device-address reads). Each run is held to
    /// the CPU reference at its own scale, the default (`0.0`, the kernels' own `1/√hd`)
    /// included, and the reference must move with the scale by far more than the tolerance, so a
    /// scale the kernel ignored (or a default substituted for it) fails. No comparison against a
    /// host-computed `1/√hd` is made, bit for bit or otherwise: Vulkan does not guarantee a
    /// correctly rounded `sqrt` or divide, so the identity guarantee is the `0.0` route itself,
    /// not an equality that would fail on a driver that rounds differently.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_flash_takes_any_score_scale() {
        const NAME: &str = "attention_prefill_flash_takes_any_score_scale";
        const TOL: f32 = 5e-3;
        let hd = 128usize;
        let default_scale = 1.0 / (hd as f32).sqrt();
        // Bonsai's YaRN gain on the 1/√hd scale (`Config::yarn_score_gain`), and gemma4's 1.0.
        let scales = [1.44 * default_scale, 1.0];
        type Pins = &'static [(&'static str, &'static str)];
        let routes: &[(&str, Pins)] = &[
            ("default", &[]),
            ("row_own", &[("attn_flash.row_own", "true")]),
            ("sg_rows", &[("attn_flash.sg_rows", "true")]),
            ("force_bm32", &[("attn_flash.force_bm32", "true")]),
            ("partial", &[("attn_flash.warp", "false")]),
            (
                "fused",
                &[("attn_flash.warp", "false"), ("attn_flash.splits", "1")],
            ),
            ("kv_bda", &[("attn_flash.kv_bda", "true")]),
        ];
        let gen = |n: usize, salt: u64| -> Vec<f32> {
            (0..n as u64)
                .map(|i| {
                    let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
                })
                .collect()
        };
        // (query rows, keys, nh, nkv, GQA fold): a prefill chunk at depth, and a short deep suffix
        // the fold takes.
        let shapes: &[(usize, usize, usize, usize, bool)] =
            &[(192, 2000, 16, 8, false), (16, 8704, 16, 8, true)];
        let mut ran = 0;
        for &(name, pins) in routes {
            for &(q_len, kv_len, nh, nkv, fold) in shapes {
                let be = be_with(|v| {
                    for (k, val) in pins {
                        v.tune.pin(k, val);
                    }
                    v.tune
                        .pin("attn_flash.gqa_fold", if fold { "true" } else { "false" });
                });
                if !crate::test_has_f16_coopmat(&be, NAME) {
                    return;
                }
                let splits = if fold {
                    flash_fold_plan(
                        be.tuning(),
                        be.max_shared_memory_bytes(),
                        be.caps().compute_units,
                        q_len,
                        nh,
                        nkv,
                        kv_len,
                    )
                    .map_or(8, |(_, n)| n as usize)
                } else {
                    8
                };
                let pos_offset = kv_len - q_len;
                let mpad = q_len.div_ceil(64) * 64;
                let padrows = kv_len + 128;
                let q = r16(&gen(q_len * nh * hd, 1));
                let k = r16(&gen(kv_len * nkv * hd, 2));
                let v = r16(&gen(kv_len * nkv * hd, 3));
                let mut qp = q.clone();
                qp.resize(mpad * nh * hd, 0.0);
                let mut kp = k.clone();
                kp.resize(padrows * nkv * hd, 0.0);
                let mut vp = v.clone();
                vp.resize(padrows * nkv * hd, 0.0);
                let (bq, bk, bv) = (upf16(&be, &qp), upf16_kv(&be, &kp), upf16_kv(&be, &vp));
                let addr = bk.device_addr().zip(bv.device_addr());
                let stages: &[(FlashStage, Option<(u64, u64)>)] = &[
                    (FlashStage::Off, None),
                    (FlashStage::Off, addr),
                    (FlashStage::Stage, None),
                ];
                for &(stage, kv_addr) in stages {
                    let run = |scale: f32| -> Vec<f32> {
                        let (bytes, _) = run_flash_parts_scaled(
                            &be,
                            bq.as_ref(),
                            bk.as_ref(),
                            bv.as_ref(),
                            (q_len, kv_len, nh, nkv, hd, pos_offset),
                            stage,
                            kv_addr,
                            false,
                            splits,
                            scale,
                        );
                        bytemuck::cast_slice::<u8, f32>(&bytes)[..q_len * nh * hd].to_vec()
                    };
                    let label = format!(
                        "{NAME} route={name} q={q_len} kv={kv_len} stage={stage:?} bda={}",
                        kv_addr.is_some()
                    );
                    let want_default =
                        attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
                    let (compared, _) = finite_rows_match(
                        &format!("{label} default scale"),
                        &run(0.0),
                        &want_default,
                        hd,
                        nh,
                        TOL,
                        |_| false,
                    );
                    assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
                    for &scale in &scales {
                        let want =
                            attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, scale);
                        let moved = want
                            .iter()
                            .zip(&want_default)
                            .map(|(a, b)| (a - b).abs())
                            .fold(0f32, f32::max);
                        assert!(
                            moved > 8.0 * TOL,
                            "{label} scale={scale}: the reference barely moves with the scale \
                             ({moved:e}), so the check could not tell it from the default"
                        );
                        let got = run(scale);
                        let (compared, _) = finite_rows_match(
                            &format!("{label} scale={scale}"),
                            &got,
                            &want,
                            hd,
                            nh,
                            TOL,
                            |_| false,
                        );
                        assert_eq!(compared, q_len * nh, "{label}: a reference row was skipped");
                        ran += 1;
                    }
                }
            }
        }
        assert!(ran > 0, "{NAME}: no case ran");
        println!("{NAME}: {ran} scaled runs held to the CPU reference");
    }

    /// A row's per-head softmax in f64, for the fold's KL against the unfolded build.
    fn softmax64(x: &[f32]) -> Vec<f64> {
        let max = x.iter().fold(f64::NEG_INFINITY, |m, &v| m.max(v as f64));
        let e: Vec<f64> = x.iter().map(|&v| ((v as f64) - max).exp()).collect();
        let sum: f64 = e.iter().sum();
        e.iter().map(|v| v / sum).collect()
    }

    /// Run one `attention_prefill_flash` and return the raw f32 output bytes (for BITWISE compares).
    #[allow(clippy::too_many_arguments)]
    fn run_flash_bytes(
        be: &VulkanBackend,
        bq: &dyn Buffer,
        bk: &dyn Buffer,
        bv: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        stage: FlashStage,
        kv_addr: Option<(u64, u64)>,
    ) -> Vec<u8> {
        run_flash_bytes_with_splits(
            be, bq, bk, bv, q_len, kv_len, nh, nkv, hd, pos_offset, stage, kv_addr, 8,
        )
    }

    /// [`run_flash_bytes`] with the partials scratch sized for `splits` (the GQA fold raises the
    /// count past the unfolded ceiling of 8).
    #[allow(clippy::too_many_arguments)]
    fn run_flash_bytes_with_splits(
        be: &VulkanBackend,
        bq: &dyn Buffer,
        bk: &dyn Buffer,
        bv: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        stage: FlashStage,
        kv_addr: Option<(u64, u64)>,
        splits: usize,
    ) -> Vec<u8> {
        let dims = (q_len, kv_len, nh, nkv, hd, pos_offset);
        run_flash_parts_with_splits(be, bq, bk, bv, dims, stage, kv_addr, false, splits).0
    }

    /// The split-K partials of one flash prefill, as the combine reads them: `po`
    /// `[split, mpad, nh, hd]`, `pm` and `pl` `[split, mpad, nh]`, for every scratch split.
    type FlashPartials = (Vec<f32>, Vec<f32>, Vec<f32>);

    /// [`run_flash_bytes`], and with `keep` the partials too. `dims` is
    /// `(q_len, kv_len, nh, nkv, hd, pos_offset)`.
    #[allow(clippy::too_many_arguments)]
    fn run_flash_parts(
        be: &VulkanBackend,
        bq: &dyn Buffer,
        bk: &dyn Buffer,
        bv: &dyn Buffer,
        dims: (usize, usize, usize, usize, usize, usize),
        stage: FlashStage,
        kv_addr: Option<(u64, u64)>,
        keep: bool,
    ) -> (Vec<u8>, Option<FlashPartials>) {
        run_flash_parts_with_splits(be, bq, bk, bv, dims, stage, kv_addr, keep, 8)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_flash_parts_with_splits(
        be: &VulkanBackend,
        bq: &dyn Buffer,
        bk: &dyn Buffer,
        bv: &dyn Buffer,
        dims: (usize, usize, usize, usize, usize, usize),
        stage: FlashStage,
        kv_addr: Option<(u64, u64)>,
        keep: bool,
        splits: usize,
    ) -> (Vec<u8>, Option<FlashPartials>) {
        run_flash_parts_scaled(be, bq, bk, bv, dims, stage, kv_addr, keep, splits, 0.0)
    }

    /// [`run_flash_parts_with_splits`] at the score scale `scale` (`0.0` = the kernel's `1/√hd`).
    #[allow(clippy::too_many_arguments)]
    fn run_flash_parts_scaled(
        be: &VulkanBackend,
        bq: &dyn Buffer,
        bk: &dyn Buffer,
        bv: &dyn Buffer,
        dims: (usize, usize, usize, usize, usize, usize),
        stage: FlashStage,
        kv_addr: Option<(u64, u64)>,
        keep: bool,
        splits: usize,
        scale: f32,
    ) -> (Vec<u8>, Option<FlashPartials>) {
        let (q_len, kv_len, nh, nkv, hd, pos_offset) = dims;
        let mpad = q_len.div_ceil(64) * 64;
        let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
        let usage = if keep {
            BufferUsage::Readback
        } else {
            BufferUsage::Activations
        };
        let po = be.alloc(splits * mpad * nh * hd * 4, usage).unwrap();
        let pmb = be.alloc(splits * mpad * nh * 4, usage).unwrap();
        let plb = be.alloc(splits * mpad * nh * 4, usage).unwrap();
        let rec = be.recorder().unwrap();
        rec.attention_prefill_flash(
            bq,
            bk,
            bv,
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            stage,
            kv_addr,
            scale,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let parts = keep.then(|| {
            let get = |b: &dyn Buffer, n: usize| -> Vec<f32> {
                let mut raw = vec![0u8; n * 4];
                be.download(b, &mut raw).unwrap();
                bytemuck::cast_slice(&raw).to_vec()
            };
            (
                get(po.as_ref(), splits * mpad * nh * hd),
                get(pmb.as_ref(), splits * mpad * nh),
                get(plb.as_ref(), splits * mpad * nh),
            )
        });
        (bytes, parts)
    }

    /// The 32-row warp flash tile (`attn_flash_warp_bm32`, and its `_bda` twin) is bit-identical
    /// to the 64-row one (`attn_flash_warp`, `attn_flash_warp_bda`) on the same device and input,
    /// at the split-K shapes Qwen3-1.7B's prefill takes at depth: 512 query rows, 16 heads over 8
    /// KV heads, hd 128, a non-zero `pos_offset`, and enough keys that the default split policy
    /// takes 2, 4 and 8 splits. The tile only changes how many query rows a workgroup holds; the
    /// kv blocks and fragment order are the same, so any differing byte is a tile bug. This is the
    /// accuracy check behind the tuning rows that force the small tile (`attn_flash.force_bm32`).
    ///
    /// The same comparison holds `attn_flash_own` (`attn_flash.row_own`) to `attn_flash_warp`: it
    /// only moves O from the shared slab into the loop-carried accumulators, with the same
    /// rescale arithmetic, so any differing byte is an accumulator or rescale bug. A shallow, a
    /// deep (≥ 8k keys) and a masked-V shape (non-finite K/V left in the padded rows past
    /// `kv_len`) are all covered. Without a device address the `_bda` leg keeps the shared-O
    /// build, since the accumulator-O kernel has no BDA twin.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_flash_warp_bm32_matches_bm64_bitwise() {
        attn_flash_warp_tiles_bitwise("attn_flash_warp_bm32_matches_bm64_bitwise", false);
    }

    /// [`attn_flash_warp_bm32_matches_bm64_bitwise`] with `attn_flash.fresh_acc` on: the `_fa`
    /// twins of the warp tiles, the accumulator-O build and their BDA builds.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_flash_warp_bm32_fa_matches_bm64_fa_bitwise() {
        attn_flash_warp_tiles_bitwise("attn_flash_warp_bm32_fa_matches_bm64_fa_bitwise", true);
    }

    fn attn_flash_warp_tiles_bitwise(name: &str, fresh_acc: bool) {
        let fresh = if fresh_acc { "true" } else { "false" };
        // Pinned, not left at the defaults: a row may force the small tile or the accumulator-O
        // build on this device.
        let big = be_with(|v| {
            v.tune.pin("attn_flash.force_bm32", "false");
            v.tune.pin("attn_flash.row_own", "false");
            v.tune.pin("attn_flash.sg_rows", "false");
            v.tune.pin("attn_flash.gqa_fold", "false");
            v.tune.pin("attn_flash.fresh_acc", fresh);
        });
        if !crate::test_has_f16_coopmat(&big, name) {
            return;
        }
        let need = 64 * crate::FLASH_SHARED_PER_ROW;
        if big.max_shared_memory_bytes() < need {
            eprintln!(
                "skip: {name} needs {need} B of shared memory for the 64-row tile, the device has {}",
                big.max_shared_memory_bytes()
            );
            return;
        }
        let own = be_with(|v| {
            v.tune.pin("attn_flash.force_bm32", "false");
            v.tune.pin("attn_flash.row_own", "true");
            v.tune.pin("attn_flash.sg_rows", "false");
            v.tune.pin("attn_flash.gqa_fold", "false");
            v.tune.pin("attn_flash.fresh_acc", fresh);
        });
        let small = be_with(|v| {
            v.tune.pin("attn_flash.force_bm32", "true");
            v.tune.pin("attn_flash.row_own", "false");
            v.tune.pin("attn_flash.sg_rows", "false");
            v.tune.pin("attn_flash.gqa_fold", "false");
            v.tune.pin("attn_flash.fresh_acc", fresh);
        });
        assert!(!big.tuning().flash_force_bm32 && !big.tuning().flash_row_own);
        assert!(!own.tuning().flash_force_bm32 && own.tuning().flash_row_own);
        assert!(small.tuning().flash_force_bm32 && !small.tuning().flash_row_own);
        // A hashed fill, so no two heads or rows share a pattern a tile mix-up could hide behind.
        let gen = |n: usize, salt: u64| -> Vec<f32> {
            (0..n as u64)
                .map(|i| {
                    let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
                })
                .collect()
        };
        let (nh, nkv, hd) = (16usize, 8usize, 128usize);
        let mut bda_ran = false;
        // (query rows, keys, non-finite K/V in the padded rows past kv_len)
        let cases: &[(usize, usize, bool)] = &[
            (512, 4608, false),
            (512, 8704, false),
            (500, 8692, false),
            (512, 33280, false),
            (128, 8704, true),
        ];
        for &(q_len, kv_len, stale_kv) in cases {
            let pos_offset = kv_len - q_len;
            let mpad = q_len.div_ceil(64) * 64;
            let base_wg = ((mpad / 64) * nh) as u32;
            let splits = big.tuning().flash.count(base_wg, kv_len as u32);
            assert_eq!(splits, small.tuning().flash.count(base_wg, kv_len as u32));
            assert_eq!(splits, own.tuning().flash.count(base_wg, kv_len as u32));
            assert!(
                splits > 1,
                "q={q_len} kv={kv_len} takes {splits} split(s): the case must exercise split-K"
            );
            let padrows = kv_len + 128;
            let q = r16(&gen(q_len * nh * hd, 1));
            let k = r16(&gen(kv_len * nkv * hd, 2));
            let v = r16(&gen(kv_len * nkv * hd, 3));
            // Buffers belong to the backend that allocated them: each gets its own copy of the
            // same bytes, K/V in KvCache buffers so the BDA builds can read them by address.
            let run = |be: &VulkanBackend| -> (Vec<u8>, Option<Vec<u8>>) {
                let mut qp = q.clone();
                qp.resize(mpad * nh * hd, 0.0);
                let mut kp = k.clone();
                kp.resize(padrows * nkv * hd, 0.0);
                let mut vp = v.clone();
                vp.resize(padrows * nkv * hd, 0.0);
                if stale_kv {
                    // The over-read and the masked V tiles must never let these poison a row.
                    for (buf, salt) in [(&mut kp, 0usize), (&mut vp, 1usize)] {
                        for j in kv_len..padrows {
                            let x = if (j + salt) % 2 == 0 {
                                f32::NAN
                            } else {
                                f32::INFINITY
                            };
                            let b = j * nkv * hd;
                            buf[b..b + nkv * hd].fill(x);
                        }
                    }
                }
                let (bq, bk, bv) = (upf16(be, &qp), upf16_kv(be, &kp), upf16_kv(be, &vp));
                let flash = |addr| {
                    run_flash_bytes(
                        be,
                        bq.as_ref(),
                        bk.as_ref(),
                        bv.as_ref(),
                        q_len,
                        kv_len,
                        nh,
                        nkv,
                        hd,
                        pos_offset,
                        FlashStage::Off,
                        addr,
                    )
                };
                let bound = flash(None);
                let addr = bk.device_addr().zip(bv.device_addr());
                (bound, addr.map(|a| flash(Some(a))))
            };
            let (b64, d64) = run(&big);
            let (bown, down) = run(&own);
            let (b32, d32) = run(&small);
            let out: &[f32] = bytemuck::cast_slice(&b64);
            assert!(
                out[..q_len * nh * hd]
                    .iter()
                    .any(|x| x.is_finite() && *x != 0.0),
                "the 64-row output is degenerate (all zero or NaN) at q={q_len} kv={kv_len}"
            );
            assert!(
                b64 == bown,
                "attn_flash_own differs from attn_flash_warp at q={q_len} kv={kv_len} \
                 ({splits} splits, stale_kv={stale_kv})"
            );
            assert!(
                b64 == b32,
                "attn_flash_warp_bm32 differs from attn_flash_warp at q={q_len} kv={kv_len} \
                 ({splits} splits)"
            );
            match (d64, d32) {
                (Some(d64), Some(d32)) => {
                    assert!(
                        d64 == d32,
                        "attn_flash_warp_bm32_bda differs from attn_flash_warp_bda at q={q_len} \
                         kv={kv_len} ({splits} splits)"
                    );
                    assert!(d64 == b64, "the BDA build differs from the bound one");
                    if let Some(down) = down {
                        // With `row_own` on, the device-address leg falls back to the shared-O
                        // `_bda` build (the accumulator-O kernel has no BDA twin), so this is the
                        // same kernel on two backends: a difference is cross-backend drift.
                        assert_eq!(down, d64, "the BDA leg differs across backends");
                    }
                    bda_ran = true;
                }
                _ => eprintln!("skip: {name} BDA leg, the KV buffers have no device address"),
            }
            println!(
                "{name}: q={q_len} kv={kv_len} splits={splits} stale_kv={stale_kv} \
                 warp/own/bm32 bound and BDA identical"
            );
        }
        // The selector must have sent each backend to the build it names, or the compares above
        // compared a kernel with itself.
        let flash_kernels = |be: &VulkanBackend| -> Vec<&'static str> {
            be.built_kernel_names()
                .into_iter()
                .filter(|n| n.starts_with("attn_flash"))
                .collect()
        };
        let want = |names: &[&'static str]| -> Vec<&'static str> {
            let mut v = vec!["attn_flash_combine"];
            v.extend_from_slice(if bda_ran { names } else { &names[..1] });
            // `built_kernel_names` is sorted, and a twin's suffix reorders its pair.
            v.sort_unstable();
            v
        };
        let routed = |names: [&'static str; 2]| names.map(|n| flash_kernel_name(big.tuning(), n));
        assert_eq!(
            flash_kernels(&big),
            want(&routed(["attn_flash_warp", "attn_flash_warp_bda"]))
        );
        assert_eq!(
            flash_kernels(&own),
            want(&routed(["attn_flash_own", "attn_flash_warp_bda"]))
        );
        assert_eq!(
            flash_kernels(&small),
            want(&routed([
                "attn_flash_warp_bm32",
                "attn_flash_warp_bm32_bda"
            ]))
        );
    }

    /// `attn_flash_sg` (`attn_flash.sg_rows`), whose subgroups each own 16 query rows with O in
    /// registers, is bit-identical to the warp flash tiles (`attn_flash_warp`,
    /// `attn_flash_warp_bm32`) and `attn_flash_own` (`attn_flash.row_own`) on the same device and
    /// input: the same key blocks, split ranges, accumulation orders and softmax include, so any
    /// differing byte is a bug in the new build. Covers the split-K shapes Qwen3-1.7B takes at
    /// depth, one split, key counts off the 64-key grid, query rows off the 64-row grid, and few
    /// rows over many splits, where a split starts past the causal end of some rows. Such a row's
    /// partial for that split keeps the max -1e30, and its sum and O are whatever the blocks its
    /// subgroup ran left (a subgroup skips a split past all of its rows, where the warp tile may
    /// run blocks of it), so they can differ between the builds: the combine must weigh them by
    /// exactly 0, which it does when they are finite and the row has a split with a real max. So
    /// every partial the combine reads is held finite, those dead ones are counted where a case is
    /// built to make them, and every row has a split with a real max.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_flash_sg_matches_warp_bitwise() {
        attn_flash_sg_vs_warp_bitwise("attn_flash_sg_matches_warp_bitwise", false);
    }

    /// [`attn_flash_sg_matches_warp_bitwise`] with `attn_flash.fresh_acc` on everywhere: the
    /// `_fa` twins of `attn_flash_sg`, `attn_flash_warp`, `attn_flash_warp_bm32` and
    /// `attn_flash_own` sum a block's P.V in the same order, so they are bit-identical to each
    /// other as the plain builds are.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_flash_sg_fa_matches_warp_fa_bitwise() {
        attn_flash_sg_vs_warp_bitwise("attn_flash_sg_fa_matches_warp_fa_bitwise", true);
    }

    fn attn_flash_sg_vs_warp_bitwise(name: &str, fresh_acc: bool) {
        let fresh = if fresh_acc { "true" } else { "false" };
        let sg = be_with(|v| {
            v.tune.pin("attn_flash.sg_rows", "true");
            v.tune.pin("attn_flash.fresh_acc", fresh);
        });
        if !crate::test_has_f16_coopmat(&sg, name) {
            return;
        }
        let gen = |n: usize, salt: u64| -> Vec<f32> {
            (0..n as u64)
                .map(|i| {
                    let h = (i ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    ((h >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
                })
                .collect()
        };
        // (force_bm32, row_own, label)
        let refs: &[(&str, &str, &str)] = &[
            ("true", "false", "warp_bm32"),
            ("false", "false", "warp"),
            ("false", "true", "row_own"),
        ];
        let (nh, nkv, hd) = (16usize, 8usize, 128usize);
        // (q_len, kv_len, pinned splits, a split starts past some rows' causal end)
        for &(q_len, kv_len, splits, dead) in &[
            (512usize, 4608usize, None, false),
            (512, 33280, None, false),
            (500, 8692, None, false),
            (70, 70, Some("1"), false),
            (128, 1000, Some("3"), false),
            (192, 777, Some("1"), false),
            (100, 200, Some("8"), true),
            (40, 300, Some("8"), true),
            (150, 400, Some("5"), true),
        ] {
            let pos_offset = kv_len - q_len;
            let mpad = q_len.div_ceil(64) * 64;
            let padrows = kv_len + 128;
            let q = r16(&gen(q_len * nh * hd, 1));
            let k = r16(&gen(kv_len * nkv * hd, 2));
            let v = r16(&gen(kv_len * nkv * hd, 3));
            let run = |be: &VulkanBackend, keep: bool| {
                let mut qp = q.clone();
                qp.resize(mpad * nh * hd, 0.0);
                let mut kp = k.clone();
                kp.resize(padrows * nkv * hd, 0.0);
                let mut vp = v.clone();
                vp.resize(padrows * nkv * hd, 0.0);
                let (bq, bk, bv) = (upf16(be, &qp), upf16(be, &kp), upf16(be, &vp));
                let dims = (q_len, kv_len, nh, nkv, hd, pos_offset);
                run_flash_parts(
                    be,
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    dims,
                    FlashStage::Off,
                    None,
                    keep,
                )
            };
            let with = |extra: &[(&str, &str)], sg_rows: bool| {
                be_with(|t| {
                    t.tune
                        .pin("attn_flash.sg_rows", if sg_rows { "true" } else { "false" });
                    t.tune.pin("attn_flash.fresh_acc", fresh);
                    if let Some(n) = splits {
                        t.tune.pin("attn_flash.splits", n);
                    }
                    for &(key, val) in extra {
                        t.tune.pin(key, val);
                    }
                })
            };
            // Pin `row_own = true` alongside `sg_rows = true` to confirm `sg_rows` takes
            // precedence over `row_own`.
            let sg_be = with(&[("attn_flash.row_own", "true")], true);
            let (got, parts) = run(&sg_be, true);
            assert!(
                sg_be.built_kernel_names().contains(&if fresh_acc {
                    "attn_flash_sg_fa"
                } else {
                    "attn_flash_sg"
                }),
                "{name}: the pin did not route to the sg build"
            );
            let out: &[f32] = bytemuck::cast_slice(&got);
            assert!(
                out[..q_len * nh * hd]
                    .iter()
                    .any(|x| x.is_finite() && *x != 0.0),
                "{name}: degenerate output at q={q_len} kv={kv_len}"
            );
            let n_splits = sg_be
                .tuning()
                .flash
                .count(((mpad / 64) * nh) as u32, kv_len as u32)
                as usize;
            let (po, pm, pl) = parts.unwrap();
            let mut deads = 0;
            for row in 0..mpad {
                for h in 0..nh {
                    let mut real = false;
                    for s in 0..n_splits {
                        let i = (s * mpad + row) * nh + h;
                        let o = &po[i * hd..(i + 1) * hd];
                        assert!(
                            pm[i].is_finite()
                                && pm[i] >= -1e30
                                && pl[i].is_finite()
                                && pl[i] >= 0.0,
                            "{name}: q={q_len} kv={kv_len} split {s} row {row} head {h}: \
                             max {} sum {}",
                            pm[i],
                            pl[i]
                        );
                        assert!(
                            o.iter().all(|x| x.is_finite()),
                            "{name}: q={q_len} kv={kv_len} split {s} row {row} head {h}: \
                             non-finite partial O"
                        );
                        if pm[i] == -1e30 {
                            deads += 1;
                        } else {
                            real = true;
                        }
                    }
                    assert!(
                        real,
                        "{name}: q={q_len} kv={kv_len} row {row} head {h} has no split with a \
                         real max, so the combine would weigh a dead partial"
                    );
                }
            }
            assert_eq!(
                deads > 0,
                dead,
                "{name}: q={q_len} kv={kv_len} ({n_splits} splits): {deads} dead partials"
            );
            for &(bm32, row_own, label) in refs {
                let be = with(
                    &[
                        ("attn_flash.force_bm32", bm32),
                        ("attn_flash.row_own", row_own),
                    ],
                    false,
                );
                let want = run(&be, false).0;
                let n = q_len * nh * hd * 4;
                let diff = got[..n]
                    .chunks(4)
                    .zip(want[..n].chunks(4))
                    .filter(|(a, b)| a != b)
                    .count();
                assert!(
                    diff == 0,
                    "{name}: attn_flash_sg differs from {label} at \
                     q={q_len} kv={kv_len} in {diff} of {} values",
                    n / 4
                );
            }
            println!(
                "{name}: q={q_len} kv={kv_len} ({n_splits} splits, {deads} dead partials) \
                 identical to warp, warp_bm32 and row_own"
            );
        }
    }

    /// Levers 2 & 5 (kv-decode-perf-levers): the shmem-staged `attn_flash_partial` builds compute
    /// BIT-IDENTICALLY to the direct (non-staged) `attn_flash_partial` — they differ ONLY in where
    /// the K/V f16 the coopmat consumes comes from (a direct descriptor coopMatLoad vs a shmem slab
    /// filled by an f16 copy (STAGE) or `native_decode` `dqblk` decode (DEQUANT)); the QK/PV
    /// coopMatMulAdd sequence is the SAME order (kf ascends 0,16,32,48… in both), so anything short
    /// of bitwise equality is a staging/decoding bug, not a tolerance question. Reference is the
    /// DIRECT split-K partial (`attn_flash.warp = false` + forced splits pin Off onto
    /// attn_flash_partial, the same kernel the staged builds fork from — NOT the production
    /// warp/fused default, whose different accumulation order would make a bitwise compare
    /// meaningless).
    ///
    /// Lever 5: staged f16 == direct f16. Lever 2: dequant-in-flash on the quant cache == direct on
    /// the dequant_kv_f16 PREPASS output (proving the in-stage `dqblk` decode reproduces the prepass
    /// f16 exactly, so the prepass can be skipped). GQA (nkv<nh) + multi-BN-block kv + non-zero
    /// pos_offset exercise the head/kv-block addressing (the bound coopmat path has no per-tensor
    /// arena base offset — vkb binds the whole cache — so BDA-style base offset-invariance N/A here).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_flash_stage_dequant_parity() {
        use infr_core::DType;
        // Pin Off onto the DIRECT attn_flash_partial (same kernel the staged builds fork from): no
        // register warp, forced split-K partial+combine (n_splits==1 else takes the fused
        // attn_flash). Staged/Dequant force the partial path themselves but read the same splits. A
        // per-backend `Config` value, not an `EnvGuard`: this test and
        // `attn_flash_warp_dequant_parity` both drive `attn_flash.splits`, and while they were
        // env-global one would clear the knob the other was still running under (both failed
        // together, both passed individually). Two backends, two values, no lock, no restore (R7).
        let be = be_with(|v| {
            v.tune.pin("attn_flash.warp", "false");
            v.tune.pin("attn_flash.splits", "2");
        });
        if !crate::test_has_f16_coopmat(&be, "attn_flash_stage_dequant_parity") {
            return;
        }
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        // finite quant block bytes (every f16 scale field's high byte < 0x40 → finite; codes/qh any)
        let synth = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .map(|i| {
                    ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7) as u8 % 0x40
                })
                .collect::<Vec<u8>>()
        };
        for &(q_len, kv_len, nh, nkv) in &[
            (128usize, 512usize, 8usize, 2usize),
            (64, 256, 4, 4),
            (128, 320, 16, 8),
        ] {
            let hd = 128usize;
            let pos_offset = kv_len - q_len;
            let mpad = q_len.div_ceil(64) * 64;
            let padrows = kv_len + 64; // Off reads tile-pad rows past kv_len (masked; must be finite)
            let bq = {
                let mut v = r16(&gen(q_len * nh * hd, 1));
                v.resize(mpad * nh * hd, 0.0);
                upf16(&be, &v)
            };
            let bk = {
                let mut v = r16(&gen(kv_len * nkv * hd, 2));
                v.resize(padrows * nkv * hd, 0.0);
                upf16(&be, &v)
            };
            let bv = {
                let mut v = r16(&gen(kv_len * nkv * hd, 3));
                v.resize(padrows * nkv * hd, 0.0);
                upf16(&be, &v)
            };
            let direct = run_flash_bytes(
                &be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Off,
                None,
            );
            // sanity: not vacuously all-zero / NaN (a bitwise compare would pass vacuously otherwise)
            let df: &[f32] = bytemuck::cast_slice(&direct);
            assert!(
                df[..q_len * nh * hd]
                    .iter()
                    .any(|x| x.is_finite() && *x != 0.0),
                "reference flash output degenerate (all zero/NaN)"
            );
            // ---- Lever 5: STAGE (f16) == direct ----
            let staged = run_flash_bytes(
                &be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                FlashStage::Stage,
                None,
            );
            assert_eq!(
                direct, staged,
                "`attn_flash.stage` not bit-identical to direct attn_flash_partial \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            // ---- Lever 2: DEQUANT (quant cache) == direct on the dequant_kv_f16 prepass output ----
            let ne = kv_len * nkv * hd;
            for &(dt, blk) in &[
                (DType::Q4_0, 18usize),
                (DType::Q4_1, 20),
                (DType::Q5_0, 22),
                (DType::Q5_1, 24),
            ] {
                let nblk = ne / 32;
                let kq = synth(nblk * blk, 100 + blk);
                let vq = synth(nblk * blk, 200 + blk);
                let bkq = be.alloc(kq.len(), BufferUsage::KvCache).unwrap();
                let bvq = be.alloc(vq.len(), BufferUsage::KvCache).unwrap();
                be.upload(bkq.as_ref(), &kq).unwrap();
                be.upload(bvq.as_ref(), &vq).unwrap();
                // reference: prepass-dequant the quant cache → padded f16 scratch (pad rows stay 0 →
                // finite), then the DIRECT partial reads the scratch.
                let ksc = be
                    .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                    .unwrap();
                let vsc = be
                    .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                    .unwrap();
                {
                    let rec = be.recorder().unwrap();
                    rec.dequant_kv_f16(dt, bkq.as_ref(), ksc.as_ref(), ne);
                    rec.dequant_kv_f16(dt, bvq.as_ref(), vsc.as_ref(), ne);
                    rec.finish().unwrap();
                }
                let deq_ref = run_flash_bytes(
                    &be,
                    bq.as_ref(),
                    ksc.as_ref(),
                    vsc.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Off,
                    None,
                );
                let deq_test = run_flash_bytes(
                    &be,
                    bq.as_ref(),
                    bkq.as_ref(),
                    bvq.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Dequant(dt),
                    None,
                );
                assert_eq!(
                    deq_ref, deq_test,
                    "`attn_flash.dequant` {dt:?} not bit-identical to direct+prepass \
                     (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
                );
                println!("flash dequant parity OK {dt:?} q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
            }
        }
    }

    /// Lever 2 on the WARP kernel (kv-decode-perf-levers): the register-tiled
    /// `attn_flash_warp_deq_*` dequant-in-flash build computes BIT-IDENTICALLY to warp+prepass.
    /// Unlike the partial-parity test above (which pins `attn_flash.warp = false` to compare on
    /// `attn_flash_partial`), this leaves warp ON: both the reference (warp on the dequant_kv_f16
    /// f16 scratch, `Off`) and the test (warp on the quant cache, `Dequant(dt)`) dispatch
    /// `attn_flash_warp[_deq]` — proving the in-stage `dqblk` decode reproduces the prepass f16
    /// exactly AND the staged QK/PV accumulation order (dcol×kf2 in QK, kf in PV) matches the
    /// direct warp path bit-for-bit, so the warp default can skip the prepass while keeping the
    /// fast kernel. Forced splits exercise the split-K partial+combine reduce.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_flash_warp_dequant_parity() {
        use infr_core::DType;
        // Leave warp ON (`flash_warp` default `true`). Force split-K so the warp partial+combine
        // reduce is covered in addition to the n_splits==1 warp path. Its own backend, so the knob
        // cannot collide with `attn_flash_stage_dequant_parity` running in parallel.
        let be = be_with(|v| v.tune.pin("attn_flash.splits", "2"));
        if !crate::test_has_f16_coopmat(&be, "attn_flash_warp_dequant_parity") {
            return;
        }
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        // finite quant block bytes (every f16 scale field's high byte < 0x40 → finite; codes/qh any)
        let synth = |n: usize, seed: usize| -> Vec<u8> {
            (0..n)
                .map(|i| {
                    ((i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7) as u8 % 0x40
                })
                .collect::<Vec<u8>>()
        };
        for &(q_len, kv_len, nh, nkv) in &[
            (128usize, 512usize, 8usize, 2usize),
            (64, 256, 4, 4),
            (128, 320, 16, 8),
        ] {
            let hd = 128usize;
            let pos_offset = kv_len - q_len;
            let mpad = q_len.div_ceil(64) * 64;
            let padrows = kv_len + 64; // warp reads tile-pad rows past kv_len (masked; must be finite)
            let bq = {
                let mut v = r16(&gen(q_len * nh * hd, 1));
                v.resize(mpad * nh * hd, 0.0);
                upf16(&be, &v)
            };
            let ne = kv_len * nkv * hd;
            for &(dt, blk) in &[
                (DType::Q4_0, 18usize),
                (DType::Q4_1, 20),
                (DType::Q5_0, 22),
                (DType::Q5_1, 24),
            ] {
                let nblk = ne / 32;
                let kq = synth(nblk * blk, 100 + blk);
                let vq = synth(nblk * blk, 200 + blk);
                let bkq = be.alloc(kq.len(), BufferUsage::KvCache).unwrap();
                let bvq = be.alloc(vq.len(), BufferUsage::KvCache).unwrap();
                be.upload(bkq.as_ref(), &kq).unwrap();
                be.upload(bvq.as_ref(), &vq).unwrap();
                // reference: prepass-dequant the quant cache → padded f16 scratch (pad rows 0 →
                // finite), then warp (Off) reads the scratch.
                let ksc = be
                    .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                    .unwrap();
                let vsc = be
                    .alloc(padrows * nkv * hd * 2, BufferUsage::Activations)
                    .unwrap();
                {
                    let rec = be.recorder().unwrap();
                    rec.dequant_kv_f16(dt, bkq.as_ref(), ksc.as_ref(), ne);
                    rec.dequant_kv_f16(dt, bvq.as_ref(), vsc.as_ref(), ne);
                    rec.finish().unwrap();
                }
                let warp_ref = run_flash_bytes(
                    &be,
                    bq.as_ref(),
                    ksc.as_ref(),
                    vsc.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Off,
                    None,
                );
                // sanity: not vacuously all-zero / NaN
                let rf: &[f32] = bytemuck::cast_slice(&warp_ref);
                assert!(
                    rf[..q_len * nh * hd]
                        .iter()
                        .any(|x| x.is_finite() && *x != 0.0),
                    "reference warp flash output degenerate (all zero/NaN)"
                );
                let warp_deq = run_flash_bytes(
                    &be,
                    bq.as_ref(),
                    bkq.as_ref(),
                    bvq.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Dequant(dt),
                    None,
                );
                assert_eq!(
                    warp_ref, warp_deq,
                    "warp `attn_flash.dequant` {dt:?} not bit-identical to warp+prepass \
                     (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
                );
                println!(
                    "warp flash dequant parity OK {dt:?} q={q_len} kv={kv_len} nh={nh} nkv={nkv}"
                );
            }
        }
    }

    /// Upload f16 K/V into a `KvCache` buffer (device-addressed → `device_addr()` is `Some`), so the
    /// coopmat flash-prefill `-DKV_COOPMAT_BDA` builds can read it by 64-bit pointer.
    fn upf16_kv(be: &VulkanBackend, v: &[f32]) -> Box<dyn Buffer> {
        let bits: Vec<u16> = v
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let b = be.alloc(bits.len() * 2, BufferUsage::KvCache).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
        b
    }

    /// Run one `attention_prefill_flash_reg` and return the raw f32 output bytes (BITWISE compares).
    #[allow(clippy::too_many_arguments)]
    fn run_flash_reg_bytes(
        be: &VulkanBackend,
        bq: &dyn Buffer,
        bk: &dyn Buffer,
        bv: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        kv_addr: Option<(u64, u64)>,
    ) -> Vec<u8> {
        run_flash_reg_bytes_br(
            be, bq, bk, bv, q_len, kv_len, nh, nkv, hd, pos_offset, kv_addr, None,
        )
    }

    /// [`run_flash_reg_bytes`] with the row tile forced to `br` when given.
    #[allow(clippy::too_many_arguments)]
    fn run_flash_reg_bytes_br(
        be: &VulkanBackend,
        bq: &dyn Buffer,
        bk: &dyn Buffer,
        bv: &dyn Buffer,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        pos_offset: usize,
        kv_addr: Option<(u64, u64)>,
        br: Option<u32>,
    ) -> Vec<u8> {
        let mpad = q_len.div_ceil(128) * 128;
        let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
        let po = be
            .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let pmb = be
            .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let plb = be
            .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        // Unforced, the recorder picks the tile itself, as a model's run does.
        match br {
            None => rec.attention_prefill_flash_reg(
                bq,
                bk,
                bv,
                bo.as_ref(),
                po.as_ref(),
                pmb.as_ref(),
                plb.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                kv_addr,
            ),
            Some(br) => rec.attention_prefill_flash_reg_br(
                bq,
                bk,
                bv,
                bo.as_ref(),
                po.as_ref(),
                pmb.as_ref(),
                plb.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                kv_addr,
                br,
            ),
        }
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        bytes
    }

    /// #74 slice 4 resurrection: the coopmat flash-prefill `-DKV_COOPMAT_BDA` builds (K/V read by 64-bit
    /// device address via kv_addr.glsl `KvMat(k_addr)/(v_addr)`) compute BIT-IDENTICALLY to the bound
    /// descriptor default — the ONLY change is the KV source (a bound-SSBO coopMatLoad vs a
    /// buffer_reference coopMatLoad off the same bytes), the QK/PV coopMatMulAdd order is untouched, so
    /// anything short of bytewise equality is an addressing bug. This is the correctness bar for the
    /// opt-in flag (on RADV/RDNA3 the BDA arm merely regresses perf; it must never change results).
    /// Covers the hd==128 coopmat-prefill kernels gpu_seam hits: the register-O warp default
    /// (`attn_flash_warp`), the split-K partial reduce, the non-warp `attn_flash_partial`, the bm=32
    /// tile, and the (test-only) register-O `attn_flash_reg`. GQA (nkv<nh), multi-BN-block kv, and a
    /// non-zero pos_offset exercise the head/kv addressing the BDA offset must reproduce exactly.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_flash_coopmat_bda_parity() {
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        // The four `attention_prefill_flash` build selections, each as its own backend + tier
        // config, `attn_flash.sg_rows` pinned off so the bound build is the BDA one's twin. These
        // used to be four `EnvGuard` cases over ONE backend; the tiers are now
        // resolved at construction, so a case IS a backend (R7 — no env, no serialization).
        #[allow(clippy::type_complexity)]
        let cases: Vec<(VulkanBackend, &str)> = vec![
            (
                be_with(|v| v.tune.pin("attn_flash.sg_rows", "false")),
                "warp (n_splits default)",
            ),
            (
                be_with(|v| {
                    v.tune.pin("attn_flash.splits", "2");
                    v.tune.pin("attn_flash.sg_rows", "false");
                }),
                "warp split-K partial+combine",
            ),
            (
                be_with(|v| {
                    v.tune.pin("attn_flash.warp", "false");
                    v.tune.pin("attn_flash.splits", "2");
                }),
                "non-warp attn_flash_partial",
            ),
            (
                be_with(|v| {
                    v.tune.pin("attn_flash.force_bm32", "true");
                    v.tune.pin("attn_flash.splits", "2");
                    v.tune.pin("attn_flash.sg_rows", "false");
                }),
                "bm=32 tile",
            ),
        ];
        if !crate::test_has_f16_coopmat(&cases[0].0, "attn_flash_coopmat_bda_parity") {
            return;
        }
        for &(q_len, kv_len, nh, nkv) in &[
            (128usize, 512usize, 8usize, 2usize),
            (64, 256, 4, 4),
            (128, 320, 16, 8),
            (192, 500, 2, 1),
        ] {
            let hd = 128usize;
            let pos_offset = kv_len - q_len;
            // `padrows`: pad rows read past kv_len (masked; must be finite/zero).
            let padrows = kv_len + 128;
            // Buffers belong to the backend that allocated them, so each case makes its own set
            // from the SAME synthetic bytes.
            #[allow(clippy::type_complexity)]
            let mk = |be: &VulkanBackend| -> (
                Box<dyn Buffer>,
                Box<dyn Buffer>,
                Box<dyn Buffer>,
                Option<(u64, u64)>,
            ) {
                let bq = {
                    let mut v = r16(&gen(q_len * nh * hd, 1));
                    v.resize(q_len.div_ceil(128) * 128 * nh * hd, 0.0);
                    upf16(be, &v)
                };
                // K/V in KvCache buffers so both bound and BDA reads hit the same bytes.
                let bk = {
                    let mut v = r16(&gen(kv_len * nkv * hd, 2));
                    v.resize(padrows * nkv * hd, 0.0);
                    upf16_kv(be, &v)
                };
                let bv = {
                    let mut v = r16(&gen(kv_len * nkv * hd, 3));
                    v.resize(padrows * nkv * hd, 0.0);
                    upf16_kv(be, &v)
                };
                let ka = bk
                    .device_addr()
                    .expect("KvCache K must have a device address");
                let va = bv
                    .device_addr()
                    .expect("KvCache V must have a device address");
                (bq, bk, bv, Some((ka, va)))
            };

            for (be, label) in &cases {
                let (bq, bk, bv, addr) = mk(be);
                let bound = run_flash_bytes(
                    be,
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Off,
                    None,
                );
                let bda = run_flash_bytes(
                    be,
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    q_len,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    pos_offset,
                    FlashStage::Off,
                    addr,
                );
                let bf: &[f32] = bytemuck::cast_slice(&bound);
                assert!(
                    bf[..q_len * nh * hd]
                        .iter()
                        .any(|x| x.is_finite() && *x != 0.0),
                    "reference flash output degenerate (all zero/NaN) [{label}]"
                );
                assert_eq!(
                    bound, bda,
                    "`attn_flash.kv_bda` not bit-identical to bound flash [{label}] \
                     (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
                );
                println!(
                    "flash coopmat BDA parity OK [{label}] q={q_len} kv={kv_len} nh={nh} nkv={nkv}"
                );
            }

            // The (test-only) register-O `attn_flash_reg` kernel, bound vs BDA, on the DEFAULT tier.
            let be = &cases[0].0;
            let (bq, bk, bv, addr) = mk(be);
            let reg_bound = run_flash_reg_bytes(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                None,
            );
            let reg_bda = run_flash_reg_bytes(
                be,
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                addr,
            );
            assert_eq!(
                reg_bound, reg_bda,
                "`attn_flash.kv_bda` not bit-identical to bound attn_flash_reg \
                 (q={q_len} kv={kv_len} nh={nh} nkv={nkv})"
            );
            println!("flash_reg coopmat BDA parity OK q={q_len} kv={kv_len} nh={nh} nkv={nkv}");
        }
    }

    /// The non-FA coopmat prefill (`attn_qk` → `attn_softmax` → `attn_pv{,_warp}`) gives a
    /// non-finite V at a masked key no weight wherever the key is masked for all 64 rows of an
    /// `attn_pv` workgroup's tile: at or past `kv_len` (the P·V reads up to `kv_len` rounded to
    /// 256, and a rewind leaves stale rows there), past the causal end of every row of the tile,
    /// or below the window base of every row. Planted: `+inf` and NaN rows of V inside `kv_len`
    /// (past some rows' causal end, below some rows' window base) and non-finite K and V rows
    /// past it. Every row whose reference is finite and whose whole 64-row tile has the planted
    /// keys masked must match the host reference; a key masked for some rows of a tile and live
    /// for others still multiplies its V by P = 0 (docs/backlog.md B-MASKED-V-NAN). Runs
    /// `attn_pv` and `attn_pv_warp`, unsplit and split-K, and checks which kernel ran.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nonfa_masked_nonfinite_v() {
        const NAME: &str = "attention_prefill_nonfa_masked_nonfinite_v";
        let be = |splits: &str, warp: bool| {
            be_with(|v| {
                v.tune.pin("attn_pv.splits", splits);
                v.tune
                    .pin("attn_nonfa.pv_warp", if warp { "true" } else { "false" });
            })
        };
        if !crate::test_has_f16_coopmat(&be("1", true), NAME) {
            return;
        }
        // (kernel that must run, backend, head dim)
        let cases: Vec<(&str, VulkanBackend, usize)> = vec![
            ("attn_pv", be("1", false), 128),
            ("attn_pv", be("3", false), 64),
            ("attn_pv_warp", be("1", true), 256),
            ("attn_pv_warp", be("3", true), 128),
        ];
        for (kernel, be, hd) in &cases {
            let hd = *hd;
            // Both score layouts: the f32 tile, and the f16 one the deep-chunk fallback takes.
            for f16_scores in [false, true] {
                let score_size = if f16_scores { 2 } else { 4 };
                // (q_len, kv_len, nh, nkv, window)
                for &(q_len, kv_len, nh, nkv, window) in &[
                    (100usize, 300usize, 4usize, 2usize, 0usize),
                    (192, 500, 2, 1, 0),
                    (130, 700, 4, 2, 100),
                ] {
                    let pos = kv_len - q_len;
                    let rw = nkv * hd;
                    let mpad = q_len.div_ceil(64) * 64;
                    let kv_pad = kv_len.div_ceil(256) * 256;
                    let rows = kv_pad + 64;
                    let lo = |r: usize| {
                        if window > 0 {
                            (pos + r + 1).saturating_sub(window)
                        } else {
                            0
                        }
                    };
                    let masked = |r: usize, p: usize| p > pos + r || p < lo(r);
                    let (q, k, v) = nc_fa_inputs((q_len, kv_len, nh, nkv, hd, 0, 0.0, None));
                    let mut qp = q.clone();
                    qp.resize(mpad * nh * hd, 0.0);
                    let bq = upf16(be, &qp);
                    // Inside kv_len: past the causal end of the first tile's rows, or (windowed)
                    // below the window base of the second tile's rows. One kind at a time, so the
                    // rows one poisons do not hide the rows the other is masked for.
                    let mut kinds = vec![(pos + 70, f32::INFINITY)];
                    if window > 0 {
                        kinds.push((pos + 64 - window - 5, f32::NAN));
                    }
                    for (planted, inside, stale) in kinds
                        .iter()
                        .flat_map(|&kind| [(Some(kind), false), (Some(kind), true)])
                        .chain([(None, true)])
                        .map(|(kind, stale)| (kind, kind.is_some(), stale))
                    {
                        let mut kc = k.clone();
                        let mut vc = v.clone();
                        if let Some((p, x)) = planted {
                            plant_row(&mut vc, rw, p, x);
                        }
                        let want = attn_kv_cpu(&q, &kc, &vc, q_len, nh, nkv, hd, pos, window, 0.0);
                        kc.resize(rows * rw, 0.0);
                        vc.resize(rows * rw, 0.0);
                        if stale {
                            for j in kv_len..rows {
                                let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                                plant_row(&mut kc, rw, j, x);
                                plant_row(&mut vc, rw, j, x);
                            }
                        }
                        let bk = upf16(be, &kc);
                        let bv = upf16(be, &vc);
                        let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
                        let bs = be
                            .alloc(nh * mpad * kv_pad * score_size, BufferUsage::Activations)
                            .unwrap();
                        let bpv = be
                            .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
                            .unwrap();
                        let rec = be.recorder().unwrap();
                        let ((), grids) = crate::recorder::capture_test_grids(|| {
                            rec.attention_prefill_nonfa(
                                bq.as_ref(),
                                bk.as_ref(),
                                bv.as_ref(),
                                bo.as_ref(),
                                bs.as_ref(),
                                bpv.as_ref(),
                                q_len,
                                kv_len,
                                nh,
                                nkv,
                                hd,
                                pos,
                                window,
                                0.0,
                                f16_scores,
                            )
                        });
                        assert_nonfa_score_kernels(be, &grids, f16_scores, kernel);
                        rec.finish().unwrap();
                        let mut bytes = vec![0u8; mpad * nh * hd * 4];
                        be.download(bo.as_ref(), &mut bytes).unwrap();
                        let got: &[f32] = bytemuck::cast_slice(&bytes);
                        let label = format!(
                            "{kernel} q={q_len} kv={kv_len} nh={nh}/{nkv} hd={hd} win={window} \
                         inside={inside} stale={stale} f16_scores={f16_scores}"
                        );
                        // A planted key must be masked for every row of the row's 64-row tile.
                        let skip = |row: usize| {
                            let t0 = row / 64 * 64;
                            planted.is_some_and(|(p, _)| (t0..t0 + 64).any(|r| !masked(r, p)))
                        };
                        let (compared, poisoned) = finite_rows_match(
                            &label,
                            &got[..q_len * nh * hd],
                            &want,
                            hd,
                            nh,
                            5e-3,
                            skip,
                        );
                        println!("{label}: {compared} slices match, {poisoned} poisoned");
                        assert!(compared > 0, "{label}: no row compared");
                        assert_eq!(poisoned > 0, inside, "{label}: planting");
                    }
                }
            }
            let built = be.shared.kernels.lock().unwrap().contains_key(kernel);
            assert!(built, "{kernel} never ran");
        }
    }

    /// The coopmat flash prefill gives a non-finite V at a masked key no weight wherever the
    /// key is masked for every row a subgroup's P·V tile holds: past `kv_len` (a rewind leaves
    /// stale rows there, and the direct-read arms load whole 16-key tiles), and past the
    /// causal end of all 16 rows of a subgroup. Planted: `+inf` and NaN rows of V inside
    /// `kv_len`, and non-finite K and V rows past it, alone and together. Every row whose
    /// reference is finite and whose 16-row group (the whole tile for the `-DSTAGE` builds,
    /// whose staged block every subgroup shares) ends before the first planted position must
    /// match the host reference. A key inside that group's own causal span still multiplies
    /// its V by P = 0 (docs/backlog.md B-MASKED-V-NAN). Every build is forced through the
    /// knobs: each tile of the direct-read kernels and their `-DKV_COOPMAT_BDA` twins, the
    /// staged f16 and dequant builds, the register-O kernel, and `attn_flash_sg`, with
    /// `attn_flash.sg_rows` also on for builds it has no twin of (hd 64, BDA, staged, dequant,
    /// the non-warp partial), which must keep their own kernel; the `attn_flash.fresh_acc` twins
    /// of the direct-read builds run the same planted inputs. Each case asserts the build
    /// routing really made, which on a device short of shared memory is the small tile
    /// ([`flash_routed_build`]); a build the device cannot hold is listed, not run.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_flash_masked_nonfinite_v() {
        const NAME: &str = "attention_prefill_flash_masked_nonfinite_v";
        #[derive(Clone, Copy)]
        enum Path {
            Flash(FlashStage, bool),
            Reg(bool, Option<u32>),
        }
        use infr_core::DType;
        // Every knob the build pick reads is pinned: a tuning row may force the small tile or the
        // accumulator-O build (`radv-rdna3-flash-row-own`) or `attn_flash_sg`, so all are named.
        let pinned = |splits: &str, bm32: bool, warp: bool, sg_rows: bool, fresh_acc: bool| {
            let on = |b: bool| if b { "true" } else { "false" };
            be_with(|v| {
                v.tune.pin("attn_flash.splits", splits);
                v.tune.pin("attn_flash.force_bm32", on(bm32));
                v.tune.pin("attn_flash.row_own", "false");
                v.tune.pin("attn_flash.sg_rows", on(sg_rows));
                v.tune.pin("attn_flash.gqa_fold", "false");
                v.tune.pin("attn_flash.warp", on(warp));
                v.tune.pin("attn_flash.fresh_acc", on(fresh_acc));
            })
        };
        let be = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, false, false);
        // The same, with `attn_flash.sg_rows` on: its build where it has one, else the build
        // the other knobs pick.
        let be_sg = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, true, false);
        // The same two with `attn_flash.fresh_acc` on: the `_fa` twin where a build has one.
        let be_fa = |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, false, true);
        let be_sg_fa =
            |splits: &str, bm32: bool, warp: bool| pinned(splits, bm32, warp, true, true);
        if !crate::test_has_f16_coopmat(&be("1", false, true), NAME) {
            return;
        }
        let (off, stage) = (FlashStage::Off, FlashStage::Stage);
        let deq = |dt| Path::Flash(FlashStage::Dequant(dt), false);
        let reg = |bda, br| Path::Reg(bda, br);
        let flash = |stage, bda| Path::Flash(stage, bda);
        // (the build the case covers on a device with 64 KB of shared memory, backend, head
        // dim, path). Every tile, BDA, staged, dequant and register-O build is forced through
        // the knobs rather than left to the device's tuning.
        #[allow(clippy::type_complexity)]
        let cases: Vec<(&str, VulkanBackend, usize, Path)> = vec![
            ("attn_flash", be("1", false, true), 64, flash(off, false)),
            (
                "attn_flash_bm32",
                be("1", true, true),
                64,
                flash(off, false),
            ),
            (
                "attn_flash_warp",
                be("2", false, true),
                128,
                flash(off, false),
            ),
            (
                "attn_flash_warp_bda",
                be("2", false, true),
                128,
                flash(off, true),
            ),
            (
                "attn_flash_warp_bm32",
                be("2", true, true),
                128,
                flash(off, false),
            ),
            (
                "attn_flash_warp_bm32_bda",
                be("2", true, true),
                128,
                flash(off, true),
            ),
            (
                "attn_flash_partial",
                be("3", false, false),
                128,
                flash(off, false),
            ),
            (
                "attn_flash_partial_bda",
                be("3", false, false),
                128,
                flash(off, true),
            ),
            (
                "attn_flash_partial_bm32",
                be("2", true, false),
                64,
                flash(off, false),
            ),
            (
                "attn_flash_partial_bm32_bda",
                be("2", true, false),
                128,
                flash(off, true),
            ),
            (
                "attn_flash_partial_stage",
                be("2", false, true),
                128,
                flash(stage, false),
            ),
            (
                "attn_flash_partial_stage_bm32",
                be("2", true, true),
                128,
                flash(stage, false),
            ),
            (
                "attn_flash_warp_deq_q4_0",
                be("2", false, true),
                128,
                deq(DType::Q4_0),
            ),
            (
                "attn_flash_warp_deq_q5_1_bm32",
                be("2", true, true),
                128,
                deq(DType::Q5_1),
            ),
            (
                "attn_flash_partial_deq_q4_1",
                be("2", false, false),
                128,
                deq(DType::Q4_1),
            ),
            (
                "attn_flash_partial_deq_q5_0_bm32",
                be("2", true, false),
                128,
                deq(DType::Q5_0),
            ),
            (
                "attn_flash_warp_fa",
                be_fa("2", false, true),
                128,
                flash(off, false),
            ),
            (
                "attn_flash_warp_bda_fa",
                be_fa("2", false, true),
                128,
                flash(off, true),
            ),
            (
                "attn_flash_warp_bm32_fa",
                be_fa("2", true, true),
                128,
                flash(off, false),
            ),
            (
                "attn_flash_warp_bm32_bda_fa",
                be_fa("2", true, true),
                128,
                flash(off, true),
            ),
            (
                "attn_flash_sg_fa",
                be_sg_fa("2", false, true),
                128,
                flash(off, false),
            ),
            // `attn_flash.fresh_acc` on where a build has no twin: the staged build keeps its own.
            (
                "attn_flash_partial_stage",
                be_fa("2", false, true),
                128,
                flash(stage, false),
            ),
            (
                "attn_flash_sg",
                be_sg("2", false, true),
                128,
                flash(off, false),
            ),
            (
                "attn_flash_sg",
                be_sg("1", true, true),
                128,
                flash(off, false),
            ),
            // `attn_flash.sg_rows` on where attn_flash_sg has no build: the other knobs' pick.
            ("attn_flash", be_sg("1", false, true), 64, flash(off, false)),
            (
                "attn_flash_warp_bda",
                be_sg("2", false, true),
                128,
                flash(off, true),
            ),
            (
                "attn_flash_partial",
                be_sg("3", false, false),
                128,
                flash(off, false),
            ),
            (
                "attn_flash_partial_stage",
                be_sg("2", false, true),
                128,
                flash(stage, false),
            ),
            (
                "attn_flash_warp_deq_q4_0",
                be_sg("2", false, true),
                128,
                deq(DType::Q4_0),
            ),
            (
                "attn_flash_reg",
                be("2", false, true),
                128,
                reg(false, None),
            ),
            (
                "attn_flash_reg_bda",
                be("2", false, true),
                128,
                reg(true, None),
            ),
            (
                "attn_flash_reg_br64",
                be("2", false, true),
                128,
                reg(false, Some(64)),
            ),
            (
                "attn_flash_reg_br64_bda",
                be("2", false, true),
                128,
                reg(true, Some(64)),
            ),
        ];
        let mut covered = Vec::new();
        let mut not_buildable = Vec::new();
        for (intended, be, hd, path) in &cases {
            let (be, hd) = (be, *hd);
            let shared = be.max_shared_memory_bytes();
            // Every shape below has at least 64 rows, so one tile pick serves them all.
            let kernel = flash_routed_build(intended, shared, 64, be.tuning().flash_force_bm32);
            // On a 64 KB device every case runs the build it names.
            if shared >= 64 * 1024 {
                assert_eq!(
                    kernel, *intended,
                    "{intended}: the case's knobs route elsewhere"
                );
            }
            // A build whose shared memory the device lacks cannot be created on it (the
            // `-DSTAGE` 32-row tile on a 32 KB device: docs/backlog.md B-FLASH-STAGE-32K).
            if flash_build_shared_bytes(&kernel) > shared {
                not_buildable.push(kernel);
                continue;
            }
            // Rows a masked key must span to be zeroed: a subgroup's 16, or the whole tile for
            // the `-DSTAGE` builds, whose staged block every subgroup shares.
            let group = if kernel.contains("_stage") || kernel.contains("_deq_") {
                if kernel.contains("_bm32") {
                    32
                } else {
                    64
                }
            } else {
                16
            };
            for &(q_len, kv_len, nh, nkv) in &[
                (100usize, 300usize, 4usize, 2usize),
                (192, 500, 2, 1),
                (64, 200, 4, 4),
            ] {
                let pos = kv_len - q_len;
                let rw = nkv * hd;
                let (q, k, v) = nc_fa_inputs((q_len, kv_len, nh, nkv, hd, 0, 0.0, None));
                let mut qp = q.clone();
                qp.resize(q_len.div_ceil(128) * 128 * nh * hd, 0.0);
                let bq = upf16(be, &qp);
                let rows = kv_len + 128;
                for (inside, stale) in [(true, false), (false, true), (true, true)] {
                    let mut kc = k.clone();
                    let mut vc = v.clone();
                    let first = pos + q_len * 3 / 4;
                    if inside {
                        plant_row(&mut vc, rw, first, f32::INFINITY);
                        plant_row(&mut vc, rw, pos + q_len - 1, f32::NAN);
                    }
                    let want = attn_kv_cpu(&q, &kc, &vc, q_len, nh, nkv, hd, pos, 0, 0.0);
                    kc.resize(rows * rw, 0.0);
                    vc.resize(rows * rw, 0.0);
                    if stale {
                        for j in kv_len..rows {
                            let x = if j % 2 == 0 { f32::NAN } else { f32::INFINITY };
                            plant_row(&mut kc, rw, j, x);
                            plant_row(&mut vc, rw, j, x);
                        }
                    }
                    let (bk, bv, want) = match *path {
                        // A quantized cache: plant a non-finite scale in every block of a row,
                        // and take the reference from the prepass dequant of the same blocks.
                        Path::Flash(FlashStage::Dequant(dt), _) => {
                            let mut kq = quant_rows(dt, rows * rw, 1);
                            let mut vq = quant_rows(dt, rows * rw, 2);
                            if inside {
                                plant_quant_row(&mut vq, dt, rw, first);
                                plant_quant_row(&mut vq, dt, rw, pos + q_len - 1);
                            }
                            if stale {
                                for j in kv_len..rows {
                                    plant_quant_row(&mut kq, dt, rw, j);
                                    plant_quant_row(&mut vq, dt, rw, j);
                                }
                            }
                            let up = |b: &[u8]| {
                                let buf = be.alloc(b.len(), BufferUsage::KvCache).unwrap();
                                be.upload(buf.as_ref(), b).unwrap();
                                buf
                            };
                            let (bk, bv) = (up(&kq), up(&vq));
                            let kf = dequant_to_host(be, dt, bk.as_ref(), kv_len * rw);
                            let vf = dequant_to_host(be, dt, bv.as_ref(), kv_len * rw);
                            let want = attn_kv_cpu(&q, &kf, &vf, q_len, nh, nkv, hd, pos, 0, 0.0);
                            (bk, bv, want)
                        }
                        _ => (upf16_kv(be, &kc), upf16_kv(be, &vc), want),
                    };
                    let addr = Some((bk.device_addr().unwrap(), bv.device_addr().unwrap()));
                    let bytes = match *path {
                        Path::Flash(stage, bda) => run_flash_bytes(
                            be,
                            bq.as_ref(),
                            bk.as_ref(),
                            bv.as_ref(),
                            q_len,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            pos,
                            stage,
                            addr.filter(|_| bda),
                        ),
                        Path::Reg(bda, br) => run_flash_reg_bytes_br(
                            be,
                            bq.as_ref(),
                            bk.as_ref(),
                            bv.as_ref(),
                            q_len,
                            kv_len,
                            nh,
                            nkv,
                            hd,
                            pos,
                            addr.filter(|_| bda),
                            br,
                        ),
                    };
                    let got: &[f32] = bytemuck::cast_slice(&bytes);
                    let label = format!(
                        "{kernel} q={q_len} kv={kv_len} nh={nh}/{nkv} hd={hd} inside={inside} \
                         stale={stale}"
                    );
                    let skip = |row: usize| inside && (row | (group - 1)) + pos >= first;
                    let (compared, poisoned) = finite_rows_match(
                        &label,
                        &got[..q_len * nh * hd],
                        &want,
                        hd,
                        nh,
                        5e-3,
                        skip,
                    );
                    println!("{label}: {compared} slices match, {poisoned} poisoned");
                    assert_eq!(
                        compared > 0,
                        (0..q_len).any(|r| !skip(r)),
                        "{label}: rows compared"
                    );
                    assert_eq!(poisoned > 0, inside, "{label}: planting");
                }
            }
            // The build routing picked: the only flash prefill kernel this case's backend made.
            let built = flash_builds(be);
            assert_eq!(
                built,
                std::slice::from_ref(&kernel),
                "{intended}: routing built {built:?}, expected {kernel}"
            );
            covered.push(kernel);
        }
        println!("covered: {covered:?}");
        println!("not buildable on this device: {not_buildable:?}");
        // Only a device short of shared memory may leave a case out, so an over-estimate of a
        // build's size cannot hide cases where every build fits.
        let shared = cases[0].1.max_shared_memory_bytes();
        assert!(
            not_buildable.is_empty() || shared < 64 * 1024,
            "{not_buildable:?} left out on a {shared} B device"
        );
        assert!(!covered.is_empty());
    }

    /// The flash prefill kernels (not the combine) `be` has built, sorted.
    fn flash_builds(be: &VulkanBackend) -> Vec<String> {
        let mut v: Vec<String> = be
            .shared
            .kernels
            .lock()
            .unwrap()
            .keys()
            .filter(|n| n.starts_with("attn_flash") && **n != "attn_flash_combine")
            .map(|n| n.to_string())
            .collect();
        v.sort();
        v
    }

    /// The build `attention_prefill_flash{,_reg}` routes `intended` to for `n` rows on a device
    /// with `shared` bytes of shared memory and `attn_flash.force_bm32` at `force_bm32`, by the
    /// recorder's own tile picks ([`flash_bm`], [`flash_reg_br`]). `intended` names the build on
    /// a 64 KB device; a `_br64` register-O name is a forced tile and kept.
    fn flash_routed_build(intended: &str, shared: u32, n: usize, force_bm32: bool) -> String {
        if let Some(plain) = intended.strip_suffix("_fa") {
            format!("{}_fa", flash_routed_build(plain, shared, n, force_bm32))
        } else if intended == "attn_flash_sg" {
            intended.to_string()
        } else if let Some(rest) = intended.strip_prefix("attn_flash_reg") {
            if rest.starts_with("_br64") || flash_reg_br(shared) == 128 {
                intended.to_string()
            } else {
                format!("attn_flash_reg_br64{rest}")
            }
        } else {
            let base = intended.replace("_bm32", "").replace("_bm16", "");
            let row_own = base.starts_with("attn_flash_own");
            match flash_bm(shared, n, force_bm32, row_own) {
                64 => base,
                16 => format!("{base}_bm16"),
                _ => {
                    if let Some(stem) = base.strip_suffix("_bda") {
                        format!("{stem}_bm32_bda")
                    } else {
                        format!("{base}_bm32")
                    }
                }
            }
        }
    }

    /// The shared memory the flash prefill build `name` needs, by the recorder's tile sizes
    /// ([`flash_tile_shared_bytes`], [`flash_own_tile_shared_bytes`],
    /// [`flash_fold_tile_shared_bytes`], [`flash_reg_tile_shared_bytes`]).
    fn flash_build_shared_bytes(name: &str) -> u32 {
        // A fresh-accumulator twin has its plain build's shared memory.
        let name = name.strip_suffix("_fa").unwrap_or(name);
        if name.starts_with("attn_flash_reg") {
            flash_reg_tile_shared_bytes(if name.contains("_br64") { 64 } else { 128 })
        } else if name == "attn_flash_sg" {
            FLASH_SG_SHARED_BYTES
        } else if name.starts_with("attn_flash_own") {
            let bm = if name.contains("_bm16") {
                16
            } else if name.contains("_bm32") {
                32
            } else {
                64
            };
            if name.contains("_fold") {
                flash_fold_tile_shared_bytes(bm)
            } else {
                flash_own_tile_shared_bytes(bm)
            }
        } else {
            let bm = if name.contains("_bm32") { 32 } else { 64 };
            flash_tile_shared_bytes(bm, name.contains("_stage") || name.contains("_deq_"))
        }
    }

    /// `attn_flash.fresh_acc` routes each hd=128 coopmat build of the bound and BDA f16 paths to
    /// its `_fa` twin and every other flash build to itself, and off routes every build to
    /// itself.
    #[test]
    fn flash_kernel_routes_the_direct_builds_to_their_twins() {
        let with = |on: bool| crate::tuning::Tuning {
            flash_fresh_acc: on,
            ..Default::default()
        };
        let (off, on) = (with(false), with(true));
        let spv: &[u32] = &[];
        let routed = |t: &crate::tuning::Tuning, n: &'static str| flash_kernel(t, (n, spv)).0;
        let twinned = [
            "attn_flash_sg",
            "attn_flash_own",
            "attn_flash_own_bm32",
            "attn_flash_own_bm16",
            "attn_flash_own_fold",
            "attn_flash_own_fold_bm32",
            "attn_flash_own_fold_bm16",
            "attn_flash_warp",
            "attn_flash_warp_bm32",
            "attn_flash_warp_bda",
            "attn_flash_warp_bm32_bda",
        ];
        for name in twinned {
            assert_eq!(routed(&off, name), name);
            let twin = routed(&on, name);
            assert_eq!(twin, format!("{name}_fa"));
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&twin),
                "`{twin}` is not built"
            );
            // The spv returned is the twin's, not the plain build's.
            let words = crate::gemm::attn_flash_fresh_acc_spv(name)
                .expect("a twin")
                .1;
            assert!(!words.is_empty());
            assert_eq!(flash_kernel(&on, (name, spv)).1.as_ptr(), words.as_ptr());
        }
        for name in [
            "attn_flash",
            "attn_flash_bm32",
            "attn_flash_partial",
            "attn_flash_partial_bm32",
            "attn_flash_partial_bda",
            "attn_flash_partial_stage",
            "attn_flash_partial_stage_bm32",
            "attn_flash_partial_deq_q4_0",
            "attn_flash_warp_deq_q4_0",
            "attn_flash_warp_deq_q5_1_bm32",
            "attn_flash_cm2",
        ] {
            assert_eq!(routed(&off, name), name);
            assert_eq!(routed(&on, name), name);
        }
    }

    /// The GQA fold's tile-fill gate ([`flash_fold_plan`]) and split-count raise
    /// ([`crate::tuning::AttnSplit::fold_count`]): the folded rows (`rows * g`) pick the
    /// 16/32/64-row build they fill, the split count rises to cover the device from the shrunken
    /// grid (including on 32 KB AMD Windows where `attn_flash.sg_rows` is on), and the shapes the
    /// fold cannot fill (or fill too sparsely) decline so the adapter keeps the unfolded row gate.
    #[test]
    fn flash_fold_plan_fills_the_tile_and_the_device() {
        let mut t = crate::tuning::tests::fixture_tuning("rx7900xtx-radv");
        t.flash_gqa_fold = true;
        let (shared, cu) = (64 * 1024, 96u32);
        let plan = |t: &crate::tuning::Tuning, rows, nh, nkv, kv| {
            flash_fold_plan(t, shared, cu, rows, nh, nkv, kv)
        };
        // Qwen3-8B's group is 4 (8 rows × 4 = 32 folded rows → the 32-row build; 2 and 4 rows take
        // the 16-row build); Qwen3-30B-A3B's is 8 (8 rows fill the 64-row build); Qwen3-1.7B's 2
        // (16 rows fill 32, 8 rows fill 16).
        assert_eq!(plan(&t, 8, 32, 8, 32_000).map(|p| p.0), Some(32));
        assert_eq!(plan(&t, 4, 32, 8, 32_000).map(|p| p.0), Some(16));
        assert_eq!(plan(&t, 2, 32, 8, 32_000).map(|p| p.0), Some(16));
        assert_eq!(plan(&t, 8, 32, 4, 32_000).map(|p| p.0), Some(64));
        assert_eq!(plan(&t, 16, 16, 8, 32_000).map(|p| p.0), Some(32));
        assert_eq!(plan(&t, 8, 16, 8, 32_000).map(|p| p.0), Some(16));
        // 1 tile × 4 KV heads is 4 workgroups; CU alignment snaps 32 splits to 24 (96 WGs = 1 × 96
        // CUs) to avoid a 33%-full tail wave.
        let (_, splits) = plan(&t, 8, 32, 4, 32_000).expect("the MoE's 8-row suffix fills a tile");
        assert_eq!(splits, 24);
        assert!(4 * splits >= cu, "the folded grid must cover the device");
        // Qwen3-8B pp2/pp4 at 16k/32k: 1 tile × 8 KV heads = 8 workgroups → CU-aligned to 24
        // splits (192 workgroups = exact 2 × 96 CUs).
        for (rows, kv) in [(2, 16_384), (4, 16_384), (2, 32_768), (4, 32_768)] {
            let (bm, s) = plan(&t, rows, 32, 8, kv).expect("8B pp2/pp4 fills bm16");
            assert_eq!(bm, 16);
            assert_eq!(s, 24);
            assert!(8 * s >= cu);
        }
        // On RX 7900 XTX AMD Windows (32 KB shared, `attn_flash.sg_rows = true` and
        // `attn_flash.gqa_fold = true` by default), the 64-row fold tile (37632 B) does not fit
        // so MoE pp8 drops to bm32 (18816 B, 2 tiles × 4 KV = 8 wg) and aligns splits to 24
        // (192 wg = exact 2 × 96 CUs); unfolded pp64+ returns None so it stays on `attn_flash_sg`.
        let win = crate::tuning::tests::fixture_tuning("rx7900xtx-amdwin");
        assert!(win.flash_sg_rows, "rx7900xtx-amdwin defaults sg_rows on");
        assert!(win.flash_gqa_fold, "rx7900xtx-amdwin defaults gqa_fold on");
        assert_eq!(
            flash_fold_plan(&win, 32 * 1024, cu, 8, 32, 4, 32_768),
            Some((32, 24))
        );
        assert_eq!(
            flash_fold_plan(&win, 32 * 1024, cu, 2, 32, 8, 32_768),
            Some((16, 24))
        );
        assert_eq!(
            flash_fold_plan(&win, 32 * 1024, cu, 64, 32, 8, 32_768),
            None
        );
        // `force_bm32` holds 64-row fold tiles to 32 even at 64 KB.
        t.flash_force_bm32 = true;
        assert_eq!(plan(&t, 8, 32, 4, 32_000).map(|p| p.0), Some(32));
        t.flash_force_bm32 = false;
        // A tiny shared-memory limit (< 16 * 588 = 9408 B) declines cleanly.
        assert_eq!(flash_fold_plan(&t, 8 * 1024, cu, 2, 32, 8, 32_000), None);
        // Declines: the switch off, 64+ rows (a full unfolded tile), a span under the flash
        // floor, an MHA group (nothing to fold), one row, a group that does not divide the tile,
        // and a grid even the split ceiling leaves under the device (one KV head at 8k keys).
        let mut off = t.clone();
        off.flash_gqa_fold = false;
        assert_eq!(flash_fold_plan(&off, shared, cu, 8, 32, 4, 32_000), None);
        assert_eq!(plan(&t, 64, 32, 8, 32_000), None);
        assert_eq!(plan(&t, 8, 32, 8, 8_191), None);
        assert_eq!(plan(&t, 8, 32, 32, 32_000), None);
        assert_eq!(plan(&t, 1, 32, 8, 32_000), None);
        assert_eq!(plan(&t, 3, 12, 4, 32_000), None);
        assert_eq!(plan(&t, 2, 16, 1, 8_192), None);
        // `attn_flash.min_kv_deep` shifts the deep-kv floor of `flash_fold_plan`.
        t.flash_min_kv_deep = 4_096;
        assert_eq!(plan(&t, 8, 32, 8, 4_095), None);
        assert_eq!(plan(&t, 8, 32, 8, 4_096).map(|p| p.0), Some(32));
        t.flash_min_kv_deep = 16_384;
        assert_eq!(plan(&t, 8, 32, 8, 8_192), None);
        assert_eq!(plan(&t, 8, 32, 8, 16_384).map(|p| p.0), Some(32));
        // `attn_flash.fold_max_splits` caps the raised split count: 8B pp2 at 32k keys takes 24
        // splits at the default ceiling, 12 (the CU-wave step) under a ceiling of 16, and the
        // MoE's 4-workgroup grid no longer covers the device, so it declines.
        let tuned = |tune: &str| {
            let mut t =
                crate::tuning::tests::fixture_tuning_env("rx7900xtx-radv", &[("INFR_TUNE", tune)]);
            t.flash_gqa_fold = true;
            t
        };
        assert_eq!(plan(&t, 2, 32, 8, 32_768), Some((16, 24)));
        let cap16 = tuned("attn_flash.fold_max_splits=16");
        assert_eq!(plan(&cap16, 2, 32, 8, 32_768), Some((16, 12)));
        assert_eq!(plan(&cap16, 8, 32, 4, 32_000), None);
        // `attn_flash.fold_kv_per_split` floors the keys a split covers: on 32 CUs, 8B pp2 at 32k
        // keys takes 8 splits at the default 256, 4 at 8192.
        assert_eq!(
            flash_fold_plan(&t, shared, 32, 2, 32, 8, 32_768),
            Some((16, 8))
        );
        let kv8k = tuned("attn_flash.fold_kv_per_split=8192");
        assert_eq!(
            flash_fold_plan(&kv8k, shared, 32, 2, 32, 8, 32_768),
            Some((16, 4))
        );
    }

    /// `attn_flash.warp`, `attn_nonfa.qk_warp` and `attn_nonfa.pv_warp` pick the warp builds by
    /// default, and turning the tuning parameter off takes the 4-warp / non-warp build.
    #[test]
    fn attention_warp_builds_follow_tuning() {
        use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
        let def = fixture_tuning("unknown");
        assert!(flash_warp_on(&def));
        assert!(nonfa_qk_warp(&def));
        assert!(nonfa_pv_warp(&def, 128));
        assert!(nonfa_pv_warp(&def, 256));
        assert!(!nonfa_pv_warp(&def, 64), "hd 64 has no attn_pv_warp tile");

        let off = fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                "attn_flash.warp=false,attn_nonfa.qk_warp=false,attn_nonfa.pv_warp=false",
            )],
        );
        assert!(!flash_warp_on(&off));
        assert!(!nonfa_qk_warp(&off));
        assert!(!nonfa_pv_warp(&off, 128));
    }

    /// `gemm.coopmat_fresh_acc` picks the `_fa` twin of the f16 projection GEMM `matmul_proj_at`
    /// dispatches and leaves the tile pick alone: off (the default) is `gemm_proj` and
    /// `gemm_proj_warp`, on is their twins, at each shape, and every name is a built kernel.
    #[test]
    fn fresh_acc_picks_the_twin_of_the_projection_gemm() {
        use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
        let off = fixture_tuning("unknown");
        let on = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.coopmat_fresh_acc=true")]);
        // Under `gemm_proj.warp_min_m`, at it, and a width that is not whole 256 tiles.
        for (m, n, plain) in [
            (64, 4096, "gemm_proj"),
            (768, 4096, "gemm_proj_warp"),
            (768, 4160, "gemm_proj"),
        ] {
            assert_eq!(gemm_proj_kernel(&off, m, n), plain, "m={m} n={n} off");
            let twin = format!("{plain}_fa");
            assert_eq!(gemm_proj_kernel(&on, m, n), twin, "m={m} n={n} on");
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&twin.as_str()),
                "`{twin}` is not built"
            );
        }
    }

    /// The GEMV and projection-GEMM shape picks read their tuning parameters: at the defaults they
    /// pick what the hardcoded thresholds did, and an override moves the pick.
    #[test]
    fn gemv_and_proj_shape_picks_follow_tuning() {
        use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
        use infr_core::DType::Q6K;
        let def = fixture_tuning("unknown");
        let tuned = |tune: &str| fixture_tuning_env("unknown", &[("INFR_TUNE", tune)]);

        // `gemm_proj.warp_min_m`: 768 rows by default, and the output must be whole 256 tiles.
        assert!(gemm_proj_warp(&def, 768, 4096));
        assert!(!gemm_proj_warp(&def, 767, 4096));
        assert!(!gemm_proj_warp(&def, 768, 4160));
        let proj = tuned("gemm_proj.warp_min_m=256");
        assert!(gemm_proj_warp(&proj, 256, 4096));
        assert!(!gemm_proj_warp(&proj, 255, 4096));

        // `gemv_kq_fma.rows` / `min_wg_per_cu`: at in_f = 768 a 4-row workgroup runs 3 k-items
        // over 8 slots and an 8-row one 6, so 8 rows fill the pass better wherever the grid
        // leaves enough workgroups per CU.
        assert_eq!(kq_fma_gemv_rows(&def, 16, 768, 4096), 8);
        // 512 outputs → 64 eight-row workgroups, under 4 per CU on 32 CUs.
        assert_eq!(kq_fma_gemv_rows(&def, 32, 768, 512), 4);
        let wg2 = tuned("gemv_kq_fma.min_wg_per_cu=2");
        assert_eq!(kq_fma_gemv_rows(&wg2, 32, 768, 512), 8);
        assert_eq!(
            kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=4"), 16, 768, 4096),
            4
        );
        assert_eq!(
            kq_fma_gemv_rows(&tuned("gemv_kq_fma.rows=8"), 32, 768, 512),
            8
        );

        // `gemv_f32.mo_tpo_log2`: 6 for rows of 512+ floats, 5 below, unless pinned.
        assert_eq!(f32_mo_tpo_log2(&def, 512), 6);
        assert_eq!(f32_mo_tpo_log2(&def, 508), 5);
        assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=7"), 512), 7);
        assert_eq!(f32_mo_tpo_log2(&tuned("gemv_f32.mo_tpo_log2=4"), 508), 4);

        // `gemv_id_sg.{min_out, max_out, rows}` govern the expert route on their own: the dense
        // band's parameters no longer move it.
        assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &def), Some(2));
        assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &def), None);
        assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &def), None);
        let id = tuned("gemv_id_sg.min_out=512,gemv_id_sg.max_out=16384,gemv_id_sg.rows=4");
        assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &id), Some(4));
        assert_eq!(native_id_sg_choice(Q6K, 4096, 16384, &id), Some(4));
        let dense = tuned("gemv_sg.min_out=512,gemv_sg.rows=4");
        assert_eq!(native_id_sg_choice(Q6K, 4096, 1024, &dense), None);
        assert_eq!(native_id_sg_choice(Q6K, 4096, 2048, &dense), Some(2));
    }

    /// The recorder's flash tile picks ([`flash_bm`], [`flash_reg_br`]) and sizes on a 32 KB
    /// device (the AMD Windows driver's limit) and a 64 KB one, and [`flash_routed_build`]'s
    /// names for them: the small tiles at 32 KB, the 16-row tile for small `attn_flash_own`
    /// prefills, and the staged 32-row tile unbuildable at 32 KB.
    #[test]
    fn flash_tile_picks_follow_the_shared_limit() {
        let (k32, k64) = (32 * 1024, 64 * 1024);
        assert_eq!(flash_bm(k64, 64, false, false), 64);
        assert_eq!(flash_bm(k64, 63, false, false), 32);
        assert_eq!(flash_bm(k64, 512, true, false), 32);
        assert_eq!(flash_bm(k32, 512, false, false), 32);
        // `row_own` (`attn_flash_own`) has a 16-row build for small prefills (n <= 16); the
        // warp/partial builds only exist at 32 and 64.
        assert_eq!(flash_bm(k64, 16, false, true), 16);
        assert_eq!(flash_bm(k64, 8, false, true), 16);
        assert_eq!(flash_bm(k32, 16, false, true), 16);
        assert_eq!(flash_bm(k64, 17, false, true), 32);
        assert_eq!(flash_bm(k64, 16, false, false), 32);
        // The accumulator-O tile's 37632 B fits a 40 KB device where the shared-O one's 62208 B
        // does not, so the smaller figure is the one the pick must read.
        assert_eq!(flash_bm(40 * 1024, 64, false, false), 32);
        assert_eq!(flash_bm(40 * 1024, 64, false, true), 64);
        assert_eq!(flash_reg_br(k64), 128);
        assert_eq!(flash_reg_br(k32), 64);
        let small = |n| flash_routed_build(n, k32, 64, false);
        assert_eq!(small("attn_flash"), "attn_flash_bm32");
        assert_eq!(small("attn_flash_warp_bda"), "attn_flash_warp_bm32_bda");
        assert_eq!(small("attn_flash_own"), "attn_flash_own_bm32");
        assert_eq!(
            flash_routed_build("attn_flash_own", k64, 16, false),
            "attn_flash_own_bm16"
        );
        assert_eq!(
            small("attn_flash_partial_stage"),
            "attn_flash_partial_stage_bm32"
        );
        assert_eq!(
            small("attn_flash_warp_deq_q4_0"),
            "attn_flash_warp_deq_q4_0_bm32"
        );
        assert_eq!(small("attn_flash_reg"), "attn_flash_reg_br64");
        assert_eq!(small("attn_flash_reg_bda"), "attn_flash_reg_br64_bda");
        assert_eq!(small("attn_flash_reg_br64"), "attn_flash_reg_br64");
        for n in [
            "attn_flash",
            "attn_flash_warp_bda",
            "attn_flash_reg",
            "attn_flash_own",
        ] {
            assert_eq!(flash_routed_build(n, k64, 64, false), n);
        }
        assert_eq!(
            flash_routed_build("attn_flash_partial_bm32_bda", k64, 64, true),
            "attn_flash_partial_bm32_bda"
        );
        assert!(flash_build_shared_bytes("attn_flash_partial_stage_bm32") > k32);
        assert!(flash_build_shared_bytes("attn_flash_warp_bm32_bda") <= k32);
        assert!(flash_build_shared_bytes("attn_flash_reg_br64") <= k32);
        assert_eq!(flash_build_shared_bytes("attn_flash_own"), 64 * 588);
        assert_eq!(flash_build_shared_bytes("attn_flash_own_bm32"), 32 * 588);
        assert_eq!(flash_build_shared_bytes("attn_flash_own_bm16"), 16 * 588);
        assert_eq!(flash_build_shared_bytes("attn_flash_own_fold"), 64 * 588);
        assert_eq!(
            flash_build_shared_bytes("attn_flash_own_fold_bm32"),
            32 * 588
        );
        assert_eq!(
            flash_build_shared_bytes("attn_flash_own_fold_bm16"),
            16 * 588
        );
        for n in [
            "attn_flash_warp",
            "attn_flash_partial_stage",
            "attn_flash_reg",
        ] {
            assert!(flash_build_shared_bytes(n) <= k64, "{n}");
        }
    }

    /// `n` elements of a GGUF block cache of `dt` (Q4_0, Q4_1, Q5_0 or Q5_1) with finite, small
    /// values: a scale of 0.03, a minimum of -0.1 where the format has one, pseudo-random codes.
    fn quant_rows(dt: infr_core::DType, n: usize, salt: usize) -> Vec<u8> {
        use infr_core::DType;
        let (blk, has_m, has_qh) = match dt {
            DType::Q4_0 => (18, false, false),
            DType::Q4_1 => (20, true, false),
            DType::Q5_0 => (22, false, true),
            DType::Q5_1 => (24, true, true),
            _ => unreachable!("quant_rows: {dt:?}"),
        };
        let mut out = Vec::with_capacity(n / 32 * blk);
        for b in 0..n / 32 {
            out.extend_from_slice(&half::f16::from_f32(0.03).to_bits().to_le_bytes());
            if has_m {
                out.extend_from_slice(&half::f16::from_f32(-0.1).to_bits().to_le_bytes());
            }
            // qh (Q5 formats) and the packed codes.
            for i in 0..if has_qh { 20 } else { 16 } {
                out.push((((b * 31 + i * 7 + salt * 13) * 2654435761usize) >> 9) as u8);
            }
        }
        out
    }

    /// Sets the scale of every block of cache row `j` (`rw` elements a row) to `+inf`, so the
    /// row dequantizes to infinities and NaNs.
    fn plant_quant_row(cache: &mut [u8], dt: infr_core::DType, rw: usize, j: usize) {
        let blk = match dt {
            infr_core::DType::Q4_0 => 18,
            infr_core::DType::Q4_1 => 20,
            infr_core::DType::Q5_0 => 22,
            _ => 24,
        };
        for b in j * rw / 32..(j + 1) * rw / 32 {
            cache[b * blk..b * blk + 2]
                .copy_from_slice(&half::f16::INFINITY.to_bits().to_le_bytes());
        }
    }

    /// The first `n` elements of the block cache `src`, through the prepass dequant, on the host.
    fn dequant_to_host(
        be: &VulkanBackend,
        dt: infr_core::DType,
        src: &dyn Buffer,
        n: usize,
    ) -> Vec<f32> {
        let dst = be.alloc(n * 2, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        rec.dequant_kv_f16(dt, src, dst.as_ref(), n);
        rec.finish().unwrap();
        let mut bytes = vec![0u8; n * 2];
        be.download(dst.as_ref(), &mut bytes).unwrap();
        bytemuck::cast_slice::<u8, u16>(&bytes)
            .iter()
            .map(|&b| half::f16::from_bits(b).to_f32())
            .collect()
    }

    /// One `attn_nc_fa` test shape: `(q_len, kv_len, nh, nkv, hd, window, scale, ring rows)`.
    type NcFaShape = (usize, usize, usize, usize, usize, usize, f32, Option<usize>);

    /// The shapes the `attn_nc_fa` tests run: causal / windowed / ring-wrapped / GQA configs on
    /// every HD_MAX build.
    const NC_FA_SHAPES: &[NcFaShape] = &[
        // causal, GQA, rows not a tile multiple (pad-row guards), hd128 build
        (100, 160, 4, 2, 128, 0, 0.0, None),
        // multi-block kv, qwen3-shaped
        (448, 2000, 16, 8, 128, 0, 0.0, None),
        // sliding window on a full-context cache + non-default scale (gemma4 pushes 1.0)
        (100, 300, 4, 2, 128, 64, 1.0, None),
        // hd=64 (BK tail guards: hd < the build's HD_MAX)
        (80, 300, 9, 3, 64, 0, 0.0, None),
        // Head dims off the 64-dim V chunk, hd128 build: 96 leaves the second V chunk half
        // full; 80 leaves a partial QK chunk as well, here windowed.
        (100, 300, 4, 2, 96, 0, 0.0, None),
        (100, 300, 4, 1, 80, 64, 0.0, None),
        // hd256 build at 192: the build's last V chunk lies wholly past the head and is skipped.
        (96, 288, 8, 4, 192, 0, 0.0, None),
        // hd256 build, windowed (gemma4 SWA shape)
        (96, 400, 8, 4, 256, 128, 1.0, None),
        // hd512 build (BM=16 tile)
        (70, 200, 2, 1, 512, 0, 0.0, None),
        // RING cache wrapped past capacity (kv_len > ring rows): window 64, ring 192 —
        // union span (kvend - first tile's window base) = 163 <= 192, the runner's invariant
        (100, 260, 4, 2, 128, 64, 0.0, Some(192)),
        // ring + hd256 + gemma scale
        (96, 288, 8, 4, 256, 96, 1.0, Some(192)),
        // gemma-4-12b mid-prefill ubatch chunk, EXACT runner shapes (INFR_UBATCH=256): SWA layer
        // (hd 256, window 1024, ring = round64(window+ubatch) = 1280, wrapped: kv_len 1536)…
        (256, 1536, 16, 8, 256, 1024, 1.0, Some(1280)),
        // …and the paired global layer (hd 512, BM=16 build, full-context cache, deep pos)
        (256, 1536, 16, 1, 512, 0, 1.0, None),
        // GQA-shared tiles (`attn_nc_fa.gqa_heads`). Four heads per kv head, rows a multiple of
        // neither 8 nor 16 and kv_len of no 64-key block
        (100, 300, 8, 2, 128, 0, 0.0, None),
        // four heads per kv head, windowed: the window base of a 16- or 8-row tile differs from
        // the one-head 32-row tile's, so the block start must come from the latter
        (130, 700, 8, 2, 128, 50, 0.0, None),
        // four heads per kv head on a wrapped ring
        (100, 260, 8, 2, 128, 64, 0.0, Some(192)),
        // hd256 build, four heads per kv head, windowed on a wrapped ring: window + rows = 224
        // <= 256 ring rows, so no row's window reaches a recycled row (the runner's invariant)
        (96, 400, 8, 2, 256, 128, 1.0, Some(256)),
        // hd512 build (BM=16: 4- and 8-row tiles), four heads per kv head, windowed
        (37, 211, 4, 1, 512, 48, 1.0, None),
        // six heads per kv head (gqa_heads 4 narrows to 2), a short partial tile
        (21, 333, 12, 2, 64, 0, 0.0, None),
        // MHA: every gqa_heads value narrows to 1
        (50, 130, 4, 4, 128, 0, 0.0, None),
    ];

    /// A backend opened from the test environment with `attn_nc_fa.pv_unroll8` forced to
    /// `pv_unroll8` and `attn_nc_fa.gqa_heads` to `gqa_heads`, at `attn_nc_fa.rows` 32.
    fn nc_fa_backend(pv_unroll8: bool, gqa_heads: usize) -> VulkanBackend {
        nc_fa_backend_rows(pv_unroll8, gqa_heads, 32)
    }

    /// [`nc_fa_backend`] with `attn_nc_fa.rows` forced to `rows`.
    fn nc_fa_backend_rows(pv_unroll8: bool, gqa_heads: usize, rows: usize) -> VulkanBackend {
        let gqa = gqa_heads.to_string();
        let rows_s = rows.to_string();
        let cfg = infr_testkit::gpu_env::env_config_with_tune(&[
            (
                "attn_nc_fa.pv_unroll8",
                if pv_unroll8 { "true" } else { "false" },
            ),
            ("attn_nc_fa.gqa_heads", gqa.as_str()),
            ("attn_nc_fa.rows", rows_s.as_str()),
        ]);
        let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        assert_eq!(be.tuning().attn_nc_fa_pv_unroll8, pv_unroll8);
        assert_eq!(be.tuning().attn_nc_fa_gqa_heads, gqa_heads);
        assert_eq!(be.tuning().attn_nc_fa_rows, rows);
        be
    }

    /// Whether `be`'s device holds the 64-row `attn_nc_fa` builds' shared memory; says so when not,
    /// for the tests that need those builds to skip.
    fn nc_fa_rows64_fits(be: &VulkanBackend) -> bool {
        let fits = be.max_shared_memory_bytes() >= crate::gemm::NC_FA_ROWS64_SHARED_BYTES;
        if !fits {
            println!(
                "SKIPPED: the device has {} B of shared memory, the 64-row attn_nc_fa builds need {} B",
                be.max_shared_memory_bytes(),
                crate::gemm::NC_FA_ROWS64_SHARED_BYTES
            );
        }
        fits
    }

    /// The `attn_nc_fa` builds `be` has created, sorted.
    fn nc_fa_built(be: &VulkanBackend) -> Vec<&'static str> {
        let mut v: Vec<&str> = be
            .shared
            .kernels
            .lock()
            .unwrap()
            .keys()
            .copied()
            .filter(|n| n.starts_with("attn_nc_fa"))
            .collect();
        v.sort_unstable();
        v
    }

    /// The kernels that take a hyperbolic tangent (`safe_tanh.glsl`) stay finite and match the
    /// host at gate and logit values far past tanh's saturation: the fused GeGLU
    /// (`gelu_mul_fused`), the strided GeGLU (`gelu_mul_off`, `silu_mul.comp -DGELU`) and the
    /// logit softcap. A driver whose `tanh` overflows for a large argument fails it without the
    /// clamp. The E2B gate (`e2b_gate.comp`) is not driven: it reads its weight through a
    /// resident arena this test does not build, and it calls the same helper on the same GELU
    /// expression.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn safe_tanh_saturates_like_tanh() {
        let be = VulkanBackend::new_with(std::sync::Arc::new(crate::test_config())).unwrap();
        let g = [
            0.0f32, 1.0, -1.0, 5.0, 9.0, 12.0, 16.8, -16.8, 30.0, -30.0, 100.0, -100.0,
        ];
        let n = g.len();
        let gelu = |x: f32| 0.5 * x * (1.0 + (0.797_884_6f32 * (x + 0.044715 * x * x * x)).tanh());
        let read = |y: &dyn Buffer| -> Vec<f32> {
            let mut bytes = vec![0u8; n * 4];
            be.download(y, &mut bytes).unwrap();
            bytemuck::cast_slice(&bytes).to_vec()
        };
        let check = |name: &str, got: &[f32], want: &[f32]| {
            for ((x, a), b) in g.iter().zip(got).zip(want) {
                assert!(a.is_finite(), "{name} at {x}: non-finite {a}");
                let err = (a - b).abs() / b.abs().max(1.0);
                assert!(err < 1e-5, "{name} at {x}: GPU {a}, host {b}");
            }
        };
        let want_gelu: Vec<f32> = g.iter().map(|&x| gelu(x)).collect();

        // Fused GeGLU over gate||up, up = 1.
        let mut gu = g.to_vec();
        gu.extend(std::iter::repeat_n(1.0f32, n));
        let gu = upf32(&be, &gu);
        let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        rec.gelu_mul_fused(gu.as_ref(), y.as_ref(), 1, n, None);
        rec.finish().unwrap();
        check("gelu_mul_fused", &read(y.as_ref()), &want_gelu);

        // Strided GeGLU over separate gate and up buffers, read flat.
        let gate = upf32(&be, &g);
        let up = upf32(&be, &vec![1.0f32; n]);
        let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        rec.gelu_mul_off(gate.as_ref(), up.as_ref(), 0, 0, n, 0, 0, 0, y.as_ref(), n);
        rec.finish().unwrap();
        check("gelu_mul_off", &read(y.as_ref()), &want_gelu);

        // Softcap: cap = 1 puts the tanh argument at the values themselves.
        let x = upf32(&be, &g);
        let y = be.alloc(n * 4, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        rec.softcap(x.as_ref(), y.as_ref(), 1.0, n);
        rec.finish().unwrap();
        let want_cap: Vec<f32> = g.iter().map(|x| x.tanh()).collect();
        check("softcap", &read(y.as_ref()), &want_cap);
    }

    /// Non-coopmat fma flash prefill (`attn_nc_fa`): host-reference parity over
    /// [`NC_FA_SHAPES`], in both P·V loop shapes (`attn_nc_fa.pv_unroll8` on and off) and at
    /// every `attn_nc_fa.gqa_heads`, PLUS same-dispatch-3x bitwise determinism (the mmq
    /// barrier-race lesson — goldens can't catch intra-dispatch races). Runs on any GPU: the
    /// kernel uses no coopmat and no subgroup ops.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nc_fa_matches_cpu() {
        // Every configuration sees the same inputs, so each shape's host reference is computed
        // once and checked against all of them.
        let backends: Vec<VulkanBackend> = [true, false]
            .into_iter()
            .flat_map(|pv_unroll8| [1, 2, 4].map(|gqa_heads| nc_fa_backend(pv_unroll8, gqa_heads)))
            .collect();
        for &shape in NC_FA_SHAPES {
            let (q_len, kv_len, nh, nkv, hd, window, scale, _) = shape;
            let (q, k, v) = nc_fa_inputs(shape);
            let want = attn_kv_cpu(
                &q,
                &k,
                &v,
                q_len,
                nh,
                nkv,
                hd,
                kv_len - q_len,
                window,
                scale,
            );
            for be in &backends {
                run_attn_nc_fa(be, shape, (&q, &k, &v), &want);
            }
        }
    }

    /// GQA-shared tiles (`attn_nc_fa.gqa_heads` 2 and 4, the `_g2`/`_g4` builds) agree with the
    /// one-head tiles bit for bit on one device and one input, over every shape in
    /// [`NC_FA_SHAPES`] (partial tiles, kv lengths off the 64-key block, windows, wrapped rings,
    /// every head-dim build, two to sixteen heads per kv head and MHA), in both P·V loop shapes.
    /// Each row's sums run in the same order in both, and the shared tile walks the one-head
    /// tile's key blocks, so no tolerance is owed. It also checks which builds ran: a shape whose
    /// heads per kv head the count does not divide narrows it (`gemm::attn_gqa_heads`).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nc_fa_gqa_is_bit_identical() {
        for pv_unroll8 in [true, false] {
            let one = nc_fa_backend(pv_unroll8, 1);
            for gqa_heads in [2, 4] {
                let shared = nc_fa_backend(pv_unroll8, gqa_heads);
                for &shape in NC_FA_SHAPES {
                    let (q, k, v) = nc_fa_inputs(shape);
                    let want = nc_fa_dispatch(&one, shape, &q, &k, &v, 1).remove(0);
                    let got = nc_fa_dispatch(&shared, shape, &q, &k, &v, 1).remove(0);
                    let mismatch = got
                        .iter()
                        .zip(&want)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    let ndiff = got
                        .iter()
                        .zip(&want)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(
                        mismatch,
                        None,
                        "attn_nc_fa {shape:?} pv_unroll8={pv_unroll8}: gqa_heads={gqa_heads} \
                         differs from 1 at element {mismatch:?} ({ndiff} of {} differ)",
                        got.len()
                    );
                }
                // Every head-dim ceiling ran in its GQA build, some shape fell back to the one-head
                // build, and with 4 some shape narrowed to 2.
                let built = nc_fa_built(&shared);
                let suffix = format!("_g{gqa_heads}");
                let pv = if pv_unroll8 { "" } else { "_pvfull" };
                for ceil in [128, 256, 512] {
                    let name = format!("attn_nc_fa_hd{ceil}{pv}{suffix}");
                    assert!(
                        built.contains(&name.as_str()),
                        "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                    );
                }
                assert!(
                    built.iter().any(|n| !n.contains("_g")),
                    "gqa_heads={gqa_heads}: no shape fell back to the one-head build: {built:?}"
                );
                if gqa_heads == 4 {
                    assert!(
                        built.iter().any(|n| n.ends_with("_g2")),
                        "gqa_heads=4: no shape narrowed to 2: {built:?}"
                    );
                }
            }
            assert!(nc_fa_built(&one).iter().all(|n| !n.contains("_g")));
        }
    }

    /// Shapes the 64-row tile adds to [`NC_FA_SHAPES`]: a windowed layer whose tiles sit deep in
    /// the context, where the block start moves from tile to tile (two heads per kv head, rows a
    /// multiple of neither 32 nor 64, kv_len off the 64-key block), an hd256 prompt off every
    /// boundary, and a wrapped ring with four heads per kv head and a window below the tile.
    const NC_FA_ROWS64_SHAPES: &[NcFaShape] = &[
        (300, 900, 8, 4, 128, 100, 0.0, None),
        (97, 777, 4, 2, 256, 0, 0.0, None),
        (200, 1000, 8, 2, 128, 33, 1.0, Some(320)),
    ];

    /// The 64-row tile (`attn_nc_fa.rows = 64`, the `_r64` builds) agrees with the 32-row tile bit
    /// for bit on one device and one input, over every shape in [`NC_FA_SHAPES`] and
    /// [`NC_FA_ROWS64_SHAPES`] (partial tiles, kv lengths crossing the 64-key block, windows deep
    /// in the context, wrapped rings, every head dim, g1 narrowing and MHA) at `gqa_heads` 2 and
    /// 4, in both P·V loop shapes. Each row's QK, softmax and PV sums run in the same order and its
    /// blocks start where the one-head tile's do, so no tolerance is owed. It also checks the
    /// 64-row builds ran for the shapes that take them, and no 32-row backend ran one.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nc_fa_rows64_is_bit_identical() {
        if !nc_fa_rows64_fits(&VulkanBackend::new().unwrap()) {
            return;
        }
        for pv_unroll8 in [true, false] {
            for gqa_heads in [2, 4] {
                let rows32 = nc_fa_backend_rows(pv_unroll8, gqa_heads, 32);
                let rows64 = nc_fa_backend_rows(pv_unroll8, gqa_heads, 64);
                for &shape in NC_FA_SHAPES.iter().chain(NC_FA_ROWS64_SHAPES) {
                    let (q, k, v) = nc_fa_inputs(shape);
                    let want = nc_fa_dispatch(&rows32, shape, &q, &k, &v, 1).remove(0);
                    let got = nc_fa_dispatch(&rows64, shape, &q, &k, &v, 1).remove(0);
                    let mismatch = got
                        .iter()
                        .zip(&want)
                        .position(|(a, b)| a.to_bits() != b.to_bits());
                    let ndiff = got
                        .iter()
                        .zip(&want)
                        .filter(|(a, b)| a.to_bits() != b.to_bits())
                        .count();
                    assert_eq!(
                        mismatch,
                        None,
                        "attn_nc_fa {shape:?} pv_unroll8={pv_unroll8} gqa_heads={gqa_heads}: \
                         rows=64 differs from 32 at element {mismatch:?} ({ndiff} of {} differ)",
                        got.len()
                    );
                }
                let built = nc_fa_built(&rows64);
                let pv = if pv_unroll8 { "" } else { "_pvfull" };
                for ceil in [128, 256] {
                    let name = format!("attn_nc_fa_hd{ceil}{pv}_g{gqa_heads}_r64");
                    assert!(
                        built.contains(&name.as_str()),
                        "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                    );
                }
                assert!(
                    built.iter().any(|n| !n.ends_with("_r64")),
                    "gqa_heads={gqa_heads}: no shape fell back to a 32-row build: {built:?}"
                );
                assert!(
                    built
                        .iter()
                        .filter(|n| n.contains("hd512"))
                        .all(|n| !n.ends_with("_r64")),
                    "{built:?}"
                );
                assert!(
                    nc_fa_built(&rows32).iter().all(|n| !n.ends_with("_r64")),
                    "a rows=32 backend ran a 64-row build"
                );
            }
        }
    }

    /// Which build and grid `attention_prefill_nc_fa` dispatches: the 32-row GQA build by default
    /// (`attn_nc_fa.rows` 32), the `_r64` twin with the parameter at 64 — one workgroup per 32
    /// rows of each of two heads instead of per 16 — and the 32-row build at 64 where no 64-row
    /// tile exists (one head a workgroup, hd=512). Read from the dispatches the recorder issued,
    /// not from the outputs.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nc_fa_rows_selects_the_build_and_grid() {
        if !nc_fa_rows64_fits(&VulkanBackend::new().unwrap()) {
            return;
        }
        let default = VulkanBackend::new().unwrap();
        assert_eq!(
            default.tuning().attn_nc_fa_rows,
            32,
            "attn_nc_fa.rows is not 32 by default here; unset INFR_TUNE"
        );
        assert_eq!(
            default.tuning().attn_nc_fa_gqa_heads,
            2,
            "attn_nc_fa.gqa_heads is not 2 by default here; unset INFR_TUNE"
        );
        assert!(default.tuning().attn_nc_fa_pv_unroll8);
        let dispatched = |be: &VulkanBackend, shape: NcFaShape| {
            let (q, k, v) = nc_fa_inputs(shape);
            let (_, grids) =
                crate::recorder::capture_test_grids(|| nc_fa_dispatch(be, shape, &q, &k, &v, 1));
            grids
        };
        // (q_len, kv_len, nh, nkv, hd, window, scale, ring): 4 heads per kv head, so both 2 and 4
        // heads a workgroup are taken
        let shape = (100, 300, 8, 2, 128, 0, 0.0, None);
        let rows64 = nc_fa_backend_rows(true, 2, 64);
        for (be, kernel, groups) in [
            // ceil(100 / 16 rows a head) * (8 / 2 heads) workgroups, and ceil(100 / 32) * 4
            (&default, "attn_nc_fa_hd128_g2", 28),
            (&rows64, "attn_nc_fa_hd128_g2_r64", 16),
        ] {
            assert_eq!(
                dispatched(be, shape),
                [(kernel, [groups, 1, 1])],
                "rows={}",
                be.tuning().attn_nc_fa_rows
            );
        }
        // Four heads a workgroup: 8 rows a head at 32, 16 at 64.
        assert_eq!(
            dispatched(&nc_fa_backend_rows(true, 4, 32), shape),
            [("attn_nc_fa_hd128_g4", [13 * 2, 1, 1])]
        );
        assert_eq!(
            dispatched(&nc_fa_backend_rows(true, 4, 64), shape),
            [("attn_nc_fa_hd128_g4_r64", [7 * 2, 1, 1])]
        );
        // hd 256 and the unrolled-whole P·V loop take their own twins.
        assert_eq!(
            dispatched(
                &nc_fa_backend_rows(false, 2, 64),
                (96, 288, 8, 4, 192, 0, 0.0, None)
            ),
            [("attn_nc_fa_hd256_pvfull_g2_r64", [3 * 4, 1, 1])]
        );
        // No 64-row tile: one head a workgroup (MHA narrows gqa_heads to 1) and hd=512.
        assert_eq!(
            dispatched(
                &nc_fa_backend_rows(true, 2, 64),
                (50, 130, 4, 4, 128, 0, 0.0, None)
            ),
            [("attn_nc_fa_hd128", [2 * 4, 1, 1])]
        );
        assert_eq!(
            dispatched(
                &nc_fa_backend_rows(true, 2, 64),
                (70, 200, 2, 1, 512, 0, 0.0, None)
            ),
            [("attn_nc_fa_hd512_g2", [9, 1, 1])]
        );
    }

    /// The two P·V loop shapes of `attn_nc_fa` sum the same products in the same order, so on one
    /// device and one input they agree bit for bit, over every shape in [`NC_FA_SHAPES`] and at
    /// every `attn_nc_fa.gqa_heads`: one dispatch per build, no host reference
    /// (`attention_prefill_nc_fa_matches_cpu` holds both builds to it). Both sides pin
    /// `attn_nc_fa.gqa_heads` and `attn_nc_fa.pv_unroll8`, so a change of either default leaves
    /// the comparison as it is; it also asserts the tuning default is `pv_unroll8 = true`.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nc_fa_pv_unroll_is_bit_identical() {
        assert!(
            VulkanBackend::new().unwrap().tuning().attn_nc_fa_pv_unroll8,
            "attn_nc_fa.pv_unroll8 is off by default here; unset INFR_TUNE"
        );
        for gqa_heads in [1, 2, 4] {
            let unroll8 = nc_fa_backend(true, gqa_heads);
            let full = nc_fa_backend(false, gqa_heads);
            for &shape in NC_FA_SHAPES {
                let (q, k, v) = nc_fa_inputs(shape);
                let want = nc_fa_dispatch(&unroll8, shape, &q, &k, &v, 1).remove(0);
                let got = nc_fa_dispatch(&full, shape, &q, &k, &v, 1).remove(0);
                let mismatch = got
                    .iter()
                    .zip(&want)
                    .position(|(a, b)| a.to_bits() != b.to_bits());
                assert_eq!(
                    mismatch, None,
                    "attn_nc_fa gqa_heads={gqa_heads} {shape:?}: the PV_FULL_UNROLL build \
                     differs at element {mismatch:?}"
                );
            }
            // Which builds each backend created: every head-dim ceiling ran at this GQA width,
            // each in its own loop shape and in no other.
            let g = if gqa_heads > 1 {
                format!("_g{gqa_heads}")
            } else {
                String::new()
            };
            for (be, pv) in [(&unroll8, ""), (&full, "_pvfull")] {
                let built = nc_fa_built(be);
                for ceil in [128, 256, 512] {
                    let name = format!("attn_nc_fa_hd{ceil}{pv}{g}");
                    assert!(
                        built.contains(&name.as_str()),
                        "gqa_heads={gqa_heads}: {name} never ran: {built:?}"
                    );
                }
                assert!(
                    built
                        .iter()
                        .all(|n| n.contains("_pvfull") == !pv.is_empty()),
                    "gqa_heads={gqa_heads}: a build of the other loop shape ran: {built:?}"
                );
            }
        }
    }

    /// Sets every element of cache position `p` (all kv heads, all dims; `rw` = nkv·hd) to `x`.
    fn plant_row(cache: &mut [f32], rw: usize, p: usize, x: f32) {
        cache[p * rw..(p + 1) * rw].fill(x);
    }

    /// Checks `got` against the host reference `want` per (row, head) slice of `hd`: a slice
    /// whose reference is finite must be finite on the GPU and within `tol`; a slice for which
    /// `skip(row)` holds is not compared. Returns how many slices were compared and how many
    /// reference slices are non-finite (the planted values reach those rows legitimately).
    fn finite_rows_match(
        label: &str,
        got: &[f32],
        want: &[f32],
        hd: usize,
        nh: usize,
        tol: f32,
        skip: impl Fn(usize) -> bool,
    ) -> (usize, usize) {
        let (mut compared, mut poisoned) = (0, 0);
        for (s, (g, w)) in got.chunks(hd).zip(want.chunks(hd)).enumerate() {
            if !w.iter().all(|x| x.is_finite()) {
                poisoned += 1;
                continue;
            }
            if skip(s / nh) {
                continue;
            }
            compared += 1;
            let err = g
                .iter()
                .zip(w)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, infr_testkit::nan_max);
            assert!(
                err < tol,
                "{label}: row {} head {}: max_err {err:e} (non-finite: {})",
                s / nh,
                s % nh,
                g.iter().any(|x| !x.is_finite())
            );
        }
        (compared, poisoned)
    }

    /// A key the causal, window or `kv_len` mask removes contributes exactly nothing to
    /// `attn_nc_fa`'s output, so a non-finite V there leaves the row finite, as it leaves the
    /// host reference (which never reads it). Planted: `+inf` and NaN rows of V inside `kv_len`
    /// past some rows' causal end, NaN below a windowed row's base, and non-finite K and V rows
    /// past `kv_len` (what a rewind leaves). Every row whose reference is finite must match it.
    /// Runs every head-dim build in both P·V loop shapes, at every `attn_nc_fa.gqa_heads` and at
    /// both `attn_nc_fa.rows` where a 64-row build exists, and checks those builds ran. The
    /// one-head cases come last, so the others report first.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nc_fa_masked_nonfinite_v() {
        const SHAPES: &[NcFaShape] = &[
            (100, 300, 4, 2, 128, 0, 0.0, None),
            (100, 300, 4, 2, 128, 64, 1.0, None),
            (130, 700, 8, 2, 128, 50, 0.0, None),
            (96, 400, 8, 2, 256, 128, 1.0, None),
            (37, 211, 4, 1, 512, 48, 1.0, None),
            (100, 260, 8, 2, 128, 64, 0.0, Some(192)),
        ];
        let rows64 = nc_fa_rows64_fits(&VulkanBackend::new().unwrap());
        for pv_unroll8 in [true, false] {
            for (gqa_heads, rows) in [(2, 32), (2, 64), (4, 32), (4, 64), (1, 32)] {
                if rows == 64 && !rows64 {
                    continue;
                }
                let be = nc_fa_backend_rows(pv_unroll8, gqa_heads, rows);
                for &shape in SHAPES {
                    let (q_len, kv_len, nh, nkv, hd, window, scale, ring_rows) = shape;
                    let pos = kv_len - q_len;
                    let rw = nkv * hd;
                    let (q, k, v0) = nc_fa_inputs(shape);
                    for (windowed, stale) in
                        [(false, false), (false, true), (true, false), (true, true)]
                    {
                        if windowed && window == 0 {
                            continue;
                        }
                        let mut v = v0.clone();
                        if windowed {
                            // Nine positions below the last row's window base: masked for the
                            // last nine rows, inside the first block their tiles walk, and live
                            // (poisoning them) for the rows from it to nine before the end.
                            plant_row(&mut v, rw, pos + q_len - window - 9, f32::NAN);
                        } else {
                            // Masked for the rows before each, live for the rows from it on.
                            plant_row(&mut v, rw, pos + q_len / 2, f32::INFINITY);
                            plant_row(&mut v, rw, pos + q_len / 4, f32::NAN);
                        }
                        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos, window, scale);
                        // A full-context cache gets 64 rows past kv_len, zero when fresh and
                        // non-finite after a rewind; a ring has no rows past it.
                        let rcap = ring_rows.unwrap_or(kv_len + 64);
                        if stale && ring_rows.is_some() {
                            continue;
                        }
                        let mut kr = vec![0f32; rcap * rw];
                        let mut vr = vec![0f32; rcap * rw];
                        for j in 0..kv_len {
                            let r = j % rcap;
                            kr[r * rw..(r + 1) * rw].copy_from_slice(&k[j * rw..(j + 1) * rw]);
                            vr[r * rw..(r + 1) * rw].copy_from_slice(&v[j * rw..(j + 1) * rw]);
                        }
                        if stale {
                            for j in kv_len..rcap {
                                let x = if j % 2 == 0 {
                                    f32::NAN
                                } else {
                                    f32::NEG_INFINITY
                                };
                                plant_row(&mut kr, rw, j, x);
                                plant_row(&mut vr, rw, j, x);
                            }
                        }
                        let got =
                            nc_fa_dispatch_cache(&be, shape, &q, &kr, &vr, rcap * rw, 1).remove(0);
                        let label = format!(
                            "attn_nc_fa pv_unroll8={pv_unroll8} gqa_heads={gqa_heads} rows={rows} \
                             {shape:?} windowed={windowed} stale={stale}"
                        );
                        let (compared, poisoned) =
                            finite_rows_match(&label, &got, &want, hd, nh, 5e-3, |_| false);
                        println!("{label}: {compared} slices match, {poisoned} poisoned");
                        assert!(compared > 0 && poisoned > 0, "{label}: nothing planted");
                    }
                }
                let built = nc_fa_built(&be);
                let pv = if pv_unroll8 { "" } else { "_pvfull" };
                let g = if gqa_heads > 1 {
                    format!("_g{gqa_heads}")
                } else {
                    String::new()
                };
                for ceil in [128, 256, 512] {
                    let r64 = if rows == 64 && ceil <= 256 {
                        "_r64"
                    } else {
                        ""
                    };
                    let name = format!("attn_nc_fa_hd{ceil}{pv}{g}{r64}");
                    assert!(
                        built.contains(&name.as_str()),
                        "{name} never ran: {built:?}"
                    );
                }
                if rows == 64 {
                    // Every GQA build up to hd 256 is a 64-row one, whatever width the layer
                    // narrowed to.
                    let narrow: Vec<_> = built
                        .iter()
                        .filter(|n| {
                            (n.starts_with("attn_nc_fa_hd128") || n.starts_with("attn_nc_fa_hd256"))
                                && !n.ends_with("_r64")
                        })
                        .collect();
                    assert!(
                        narrow.is_empty(),
                        "32-row builds ran at rows=64: {narrow:?} of {built:?}"
                    );
                }
            }
        }
    }

    /// The rows-batched split-K pass (`attn_partial_mrows_c256`, `attn_mrows.mode`)
    /// sums one V stream into four rows' accumulators, so a key one row masks (past its causal
    /// end, or below its window base) is still read for it with p = 0. A non-finite V there must
    /// leave that row finite, as it leaves the host reference. Planted: `+inf` and NaN rows of V
    /// inside the groups' spans; every row whose reference is finite must match it. Checks the
    /// batched kernel ran.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_kv_split_mrows_masked_nonfinite_v() {
        mrows_masked_nonfinite_v(1, 4, 32);
    }

    /// [`attn_kv_split_mrows_masked_nonfinite_v`] on the 16-lane builds (`attn_mrows.subgroup` 16),
    /// whose masked-key re-sum is its own code: one-, two- and four-head builds. Skipped, and
    /// said so, where the device cannot pin 16 (it then runs the 32-lane builds).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_kv_split_mrows_sg16_masked_nonfinite_v() {
        mrows_masked_nonfinite_v(1, 4, 16);
        mrows_masked_nonfinite_v(2, 4, 16);
        mrows_masked_nonfinite_v(4, 8, 16);
    }

    /// [`attn_kv_split_mrows_masked_nonfinite_v`] on the `-DGQA_G` builds (`attn_mrows.gqa_heads`
    /// 2 over four heads and 4 over eight, two kv heads each): each head's masked-key re-sum
    /// must read its own row's causal end and window base, and the shared build must have run.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_kv_split_mrows_gqa_masked_nonfinite_v() {
        mrows_masked_nonfinite_v(2, 4, 32);
        mrows_masked_nonfinite_v(4, 8, 32);
    }

    /// The body of the three tests above: the batched pass on a backend with
    /// `attn_mrows.gqa_heads` = `gqa_heads` over `nh` heads and two kv heads, against the host
    /// reference, and the build that name selects must have run.
    fn mrows_masked_nonfinite_v(gqa_heads: usize, nh: usize, subgroup: u32) {
        let gqa = gqa_heads.to_string();
        let sg = subgroup.to_string();
        let be = be_with(|cfg| {
            cfg.tune.pin("attn_mrows.gqa_heads", &gqa);
            cfg.tune.pin("attn_mrows.subgroup", &sg);
        });
        assert_eq!(be.tuning().attn_mrows_gqa_heads, gqa_heads);
        if be.tuning().attn_mrows_subgroup != subgroup {
            println!("skipped: this device cannot pin subgroup {subgroup}");
            return;
        }
        // A device whose shared memory cannot hold the build runs the narrower one: say so.
        let max_shared = be.max_shared_memory_bytes();
        let taken = crate::gemm::attn_mrows_gqa_heads(gqa_heads, nh, 2, max_shared, subgroup);
        if crate::gemm::attn_mrows_shared_bytes(gqa_heads, subgroup) > max_shared {
            assert!(taken < gqa_heads, "narrowing ignored {max_shared} bytes");
            println!("skipped: gqa_heads {gqa_heads} needs more than {max_shared} shared bytes");
            return;
        }
        assert_eq!(taken, gqa_heads);
        let (rows, kv_len, nkv, hd, chunk) = (8usize, 600usize, 2usize, 128usize, 256);
        let n_chunks = kv_len.div_ceil(chunk);
        let pos = kv_len - rows;
        let rw = nkv * hd;
        for window in [0usize, 64] {
            // Causal: masked for rows 0-1 of group 0 and row 4 of group 1, live for the rest.
            // Windowed: one below row 5's window base, live for row 4 only.
            let mut plants = vec![(pos + 2, f32::NAN), (pos + 5, f32::INFINITY)];
            if window > 0 {
                plants.push((pos + 5 - window, f32::NAN));
            }
            for &(p, x) in &plants {
                let (q, k, mut v) = nc_fa_inputs((rows, kv_len, nh, nkv, hd, 0, 0.0, None));
                plant_row(&mut v, rw, p, x);
                let want = attn_kv_cpu(&q, &k, &v, rows, nh, nkv, hd, pos, window, 0.0);
                let bq = upf16(&be, &q);
                let bk = upf16(&be, &k);
                let bv = upf16(&be, &v);
                let o = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
                let pm = be
                    .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                    .unwrap();
                let pl = be
                    .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                    .unwrap();
                let pacc = be
                    .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
                    .unwrap();
                let rec = be.recorder().unwrap();
                rec.attn_kv_split(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    0.0,
                    window,
                    None,
                    false,
                    false,
                    0,
                    true,
                );
                rec.finish().unwrap();
                let mut bytes = vec![0u8; rows * nh * hd * 4];
                be.download(o.as_ref(), &mut bytes).unwrap();
                let got: &[f32] = bytemuck::cast_slice(&bytes);
                let label = format!(
                    "attn_partial_mrows_c256 sg={subgroup} gqa_heads={gqa_heads} nh={nh} window={window} \
                     planted={p}"
                );
                let (compared, poisoned) =
                    finite_rows_match(&label, got, &want, hd, nh, 5e-3, |_| false);
                println!("{label}: {compared} slices match, {poisoned} poisoned");
                assert!(compared > 0 && poisoned > 0, "{label}: nothing planted");
            }
        }
        let name = format!(
            "attn_partial_mrows_c256{}{}",
            if gqa_heads == 1 {
                String::new()
            } else {
                format!("_g{gqa_heads}")
            },
            if subgroup == 16 { "_sg16" } else { "" }
        );
        let built = be
            .shared
            .kernels
            .lock()
            .unwrap()
            .contains_key(name.as_str());
        assert!(built, "{name} never ran");
    }

    /// Plan 27 S6 (`attn_split.rows_x`): the `-DROWS_X` row-major pass-1 grid
    /// `(rows * group, n_chunks, nkv)` must be bit-identical (`to_bits()`) to the default grid on
    /// both bound and BDA paths across shallow, deep, GQA (`group = 2, 4, 8`), causal, windowed,
    /// and masked-nonfinite-V shapes, while leaving `rows == 1` decode untouched.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_partial_rows_x_matches_bitwise() {
        let be_off = be_with(|cfg| {
            cfg.tune.pin("attn_split.rows_x", "false");
        });
        let be_on = be_with(|cfg| {
            cfg.tune.pin("attn_split.rows_x", "true");
        });
        assert!(!be_off.tuning().attn_split_rows_x);
        assert!(be_on.tuning().attn_split_rows_x);

        let run_one = |be: &VulkanBackend,
                       q: &[f32],
                       k: &[f32],
                       v: &[f32],
                       rows: usize,
                       pos: usize,
                       kv_len: usize,
                       nh: usize,
                       nkv: usize,
                       hd: usize,
                       chunk: usize,
                       n_chunks: usize,
                       window: usize,
                       bda: bool|
         -> Vec<f32> {
            let bq = upf16(be, q);
            let bk = if bda { upf16_kv(be, k) } else { upf16(be, k) };
            let bv = if bda { upf16_kv(be, v) } else { upf16(be, v) };
            let o = be.alloc(rows * nh * hd * 4, BufferUsage::Readback).unwrap();
            let pm = be
                .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                .unwrap();
            let pl = be
                .alloc(rows * nh * n_chunks * 4, BufferUsage::Activations)
                .unwrap();
            let pacc = be
                .alloc(rows * nh * n_chunks * hd * 4, BufferUsage::Activations)
                .unwrap();
            let rec = be.recorder().unwrap();
            if bda {
                let ka = bk.device_addr().expect("KvCache has BDA");
                let va = bv.device_addr().expect("KvCache has BDA");
                rec.attn_kv_split_at(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    ka,
                    va,
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    0.0,
                    window,
                    None,
                    false,
                    false,
                    0,
                    false,
                    None,
                );
            } else {
                rec.attn_kv_split(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    rows,
                    pos,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    chunk,
                    n_chunks,
                    0.0,
                    window,
                    None,
                    false,
                    false,
                    0,
                    false,
                );
            }
            rec.finish().unwrap();
            let mut bytes = vec![0u8; rows * nh * hd * 4];
            be.download(o.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice(&bytes).to_vec()
        };

        // (rows, kv_len, nh, nkv, hd, window, masked_v_plant)
        type Case = (
            usize,
            usize,
            usize,
            usize,
            usize,
            usize,
            Option<(usize, f32)>,
        );
        let cases: &[Case] = &[
            // Shallow causal across GQA group = 2, 4, 8
            (2, 128, 8, 4, 128, 0, None),
            (4, 256, 16, 4, 128, 0, None),
            (3, 192, 16, 2, 128, 0, None),
            // Deep causal (multi-chunk)
            (4, 4096, 16, 4, 128, 0, None),
            (2, 4096, 16, 2, 128, 0, None),
            // Windowed (SWA)
            (4, 600, 16, 4, 128, 64, None),
            // Masked non-finite V (causal and windowed)
            (4, 512, 8, 4, 128, 0, Some((510, f32::NAN))),
            (4, 512, 16, 2, 128, 64, Some((512 - 4 - 64, f32::INFINITY))),
            // Decode (rows == 1): must stay untouched and bit-identical
            (1, 512, 16, 4, 128, 0, None),
        ];

        for &(rows, kv_len, nh, nkv, hd, window, plant) in cases {
            let pos = kv_len - rows;
            let swa_base = if window > 0 && pos + 1 > window {
                pos + 1 - window
            } else {
                0
            };
            let span = kv_len - swa_base;
            let chunk = crate::attn_chunk::static_chunk(span, crate::adapter::ATTN_SPLIT.min_chunk);
            let n_chunks = span.div_ceil(chunk);
            let (q, k, mut v) = nc_fa_inputs((rows, kv_len, nh, nkv, hd, 0, 0.0, None));
            if let Some((p, x)) = plant {
                plant_row(&mut v, nkv * hd, p, x);
            }
            for bda in [false, true] {
                let off = run_one(
                    &be_off, &q, &k, &v, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, window,
                    bda,
                );
                let on = run_one(
                    &be_on, &q, &k, &v, rows, pos, kv_len, nh, nkv, hd, chunk, n_chunks, window,
                    bda,
                );
                assert_eq!(off.len(), on.len());
                for (i, (&a, &b)) in off.iter().zip(on.iter()).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "rows_x mismatch at rows={rows} kv_len={kv_len} nh={nh} nkv={nkv} \
                         window={window} bda={bda} plant={plant:?} elem={i}: off={a} ({:#x}) vs \
                         on={b} ({:#x})",
                        a.to_bits(),
                        b.to_bits(),
                    );
                }
            }
        }

        // Verify the `_rx` kernels actually dispatched on `be_on` and never on `be_off`.
        let on_kernels = be_on.shared.kernels.lock().unwrap();
        assert!(
            on_kernels.contains_key("attn_partial_rx"),
            "attn_partial_rx never ran on rows_x=true"
        );
        assert!(
            on_kernels.contains_key("attn_partial_bda_rx"),
            "attn_partial_bda_rx never ran on rows_x=true"
        );
        let off_kernels = be_off.shared.kernels.lock().unwrap();
        assert!(
            !off_kernels.contains_key("attn_partial_rx")
                && !off_kernels.contains_key("attn_partial_bda_rx"),
            "rows_x kernel ran with attn_split.rows_x=false"
        );
    }

    /// The logical (position-ordered) Q, K and V of one [`NcFaShape`], rounded to f16.
    fn nc_fa_inputs((q_len, kv_len, nh, nkv, hd, ..): NcFaShape) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        (
            r16(&gen(q_len * nh * hd, 1)),
            r16(&gen(kv_len * nkv * hd, 2)),
            r16(&gen(kv_len * nkv * hd, 3)),
        )
    }

    /// Uploads `q`, `k`, `v` (from [`nc_fa_inputs`]) for one [`NcFaShape`], records `runs`
    /// `attention_prefill_nc_fa` dispatches on `be` into separate outputs, and returns each output.
    fn nc_fa_dispatch(
        be: &VulkanBackend,
        shape: NcFaShape,
        q: &[f32],
        k: &[f32],
        v: &[f32],
        runs: usize,
    ) -> Vec<Vec<f32>> {
        let (_, kv_len, _, nkv, hd, _, _, ring_rows) = shape;
        // Build the cache buffers in RING layout: position j lives at row j % rcap, ascending j
        // so later positions overwrite recycled rows (exactly what the runner's ring writes do).
        // rcap = kv_len for the full-context configs (the modulo is an identity there).
        let rcap = ring_rows.unwrap_or(kv_len);
        let rw = nkv * hd;
        let mut kr = vec![0f32; rcap * rw];
        let mut vr = vec![0f32; rcap * rw];
        for j in 0..kv_len {
            let r = j % rcap;
            kr[r * rw..(r + 1) * rw].copy_from_slice(&k[j * rw..(j + 1) * rw]);
            vr[r * rw..(r + 1) * rw].copy_from_slice(&v[j * rw..(j + 1) * rw]);
        }
        nc_fa_dispatch_cache(be, shape, q, &kr, &vr, rcap * rw, runs)
    }

    /// [`nc_fa_dispatch`] over caches already in their cache layout: `kr`/`vr` hold whole cache
    /// rows (position `j` at row `j % (cap / (nkv·hd))`), and may run past `kv_len`.
    fn nc_fa_dispatch_cache(
        be: &VulkanBackend,
        (q_len, kv_len, nh, nkv, hd, window, scale, _): NcFaShape,
        q: &[f32],
        kr: &[f32],
        vr: &[f32],
        cap: usize,
        runs: usize,
    ) -> Vec<Vec<f32>> {
        let pos_offset = kv_len - q_len;
        let bq = upf16(be, q);
        let bk = upf16(be, kr);
        let bv = upf16(be, vr);
        // dst is NOT tile-padded — the kernel guards pad-row writes (no Internal requirement)
        let outs: Vec<_> = (0..runs)
            .map(|_| {
                be.alloc(q_len * nh * hd * 4, BufferUsage::Readback)
                    .unwrap()
            })
            .collect();
        let rec = be.recorder().unwrap();
        for o in &outs {
            rec.attention_prefill_nc_fa(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                o.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                pos_offset,
                window,
                scale,
                cap,
            );
        }
        rec.finish().unwrap();
        outs.iter()
            .map(|o| {
                let mut bytes = vec![0u8; q_len * nh * hd * 4];
                be.download(o.as_ref(), &mut bytes).unwrap();
                bytemuck::cast_slice(&bytes).to_vec()
            })
            .collect()
    }

    /// Runs one [`NcFaShape`] on `be` three times over `inputs` (its [`nc_fa_inputs`]) and checks
    /// the three outputs agree bit for bit and the first is within the bound of `want`, the host
    /// reference over the logical (position-ordered) K/V: the ring layout must be invisible.
    fn run_attn_nc_fa(
        be: &VulkanBackend,
        shape: NcFaShape,
        (q, k, v): (&[f32], &[f32], &[f32]),
        want: &[f32],
    ) {
        let (q_len, kv_len, nh, nkv, hd, window, _, ring_rows) = shape;
        let pv_unroll8 = be.tuning().attn_nc_fa_pv_unroll8;
        let gqa_heads = be.tuning().attn_nc_fa_gqa_heads;
        let tag = format!(
            "attn_nc_fa pv_unroll8={pv_unroll8} gqa_heads={gqa_heads} q={q_len} kv={kv_len} \
             nh={nh}/{nkv} hd={hd} win={window} ring={ring_rows:?}"
        );
        let outs = nc_fa_dispatch(be, shape, q, k, v, 3);
        let got = &outs[0];
        assert!(
            got.iter().all(|x| x.is_finite()),
            "{tag}: non-finite output"
        );
        for (run, other) in outs.iter().enumerate().skip(1) {
            let ndiff = got.iter().zip(other).filter(|(a, b)| a != b).count();
            assert_eq!(
                ndiff, 0,
                "{tag}: nondeterministic — dispatch 0 vs {run}: {ndiff} differ"
            );
        }
        let err = got
            .iter()
            .zip(want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        println!("{tag} max_err={err:e}");
        assert!(err < 5e-3, "{tag}: mismatch: {err}");
    }

    /// The work bound cuts the non-coopmat flash prefill (`attn_nc_fa`, one workgroup per query
    /// tile and head group) into ranges of its grid, each in a submit of its own, bit-identical to
    /// the whole dispatch: one backend with the bound off, one with a budget and prior so small
    /// that the dispatch is cut, with one head per workgroup and with GQA-shared tiles. Runs on
    /// any GPU, natively and under `INFR_FORCE_WAVE64`.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_nc_fa_cut_is_bit_identical() {
        let (q_len, kv_len, nh, nkv, hd) = (448, 2000, 16, 8, 128);
        let tuned = |tune: &str| {
            let mut cfg = crate::test_config();
            cfg.kernels.vulkan.force_wave64 |= infr_testkit::gpu_env::force_wave64();
            cfg.kernels.vulkan.tune = infr_core::config::tune::TuneMap {
                entries: infr_core::config::tune::parse_list(tune).expect("tune list"),
            };
            VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap()
        };
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let (q, k, v) = (
            r16(&gen(q_len * nh * hd, 1)),
            r16(&gen(kv_len * nkv * hd, 2)),
            r16(&gen(kv_len * nkv * hd, 3)),
        );
        let run = |be: &VulkanBackend| -> Vec<f32> {
            let (bq, bk, bv) = (upf16(be, &q), upf16(be, &k), upf16(be, &v));
            let out = be
                .alloc(q_len * nh * hd * 4, BufferUsage::Readback)
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.attention_prefill_nc_fa(
                bq.as_ref(),
                bk.as_ref(),
                bv.as_ref(),
                out.as_ref(),
                q_len,
                kv_len,
                nh,
                nkv,
                hd,
                kv_len - q_len,
                0,
                0.0,
                kv_len * nkv * hd,
            );
            rec.finish().unwrap();
            let mut bytes = vec![0u8; q_len * nh * hd * 4];
            be.download(out.as_ref(), &mut bytes).unwrap();
            bytemuck::cast_slice(&bytes).to_vec()
        };
        // Both tilings: one head per workgroup, and GQA-shared tiles (4 narrows to the `_g2`
        // build here, two heads per kv head).
        for gqa in ["1", "4"] {
            let whole = tuned(&format!("submit.budget_ms=0,attn_nc_fa.gqa_heads={gqa}"));
            let want = run(&whole);
            assert_eq!(whole.work_splits(), 0);
            let cut = tuned(&format!(
                "submit.budget_ms=1,submit.prior_gflops=1,attn_nc_fa.gqa_heads={gqa}"
            ));
            let got = run(&cut);
            println!(
                "attn_nc_fa gqa_heads={gqa} cut: {} dispatch(es) cut, {} submit(s) opened",
                cut.work_splits(),
                cut.segment_cuts().work
            );
            assert_eq!(cut.split_kernels().len(), 1, "{:?}", cut.split_kernels());
            assert!(cut.segment_cuts().work > 0, "the ranges shared one submit");
            let mismatch = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert_eq!(
                mismatch, None,
                "cut attn_nc_fa gqa_heads={gqa} differs at element {mismatch:?}"
            );
        }
    }

    /// One `attn_nc_fa` microbenchmark cell: `(label, rows, kv_len, nh, nkv, hd, window, ring
    /// rows)`; the query rows sit at the end of the context (`pos = kv_len - rows`).
    type NcFaBenchCell = (
        &'static str,
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
        Option<usize>,
    );

    /// The `attn_nc_fa` microbenchmark's cells: each model shape at a shallow, an 8K-deep and a
    /// 32K-deep context, 512 query rows (one prefill ubatch). The windowed shape reads a ring
    /// cache sized as the runner sizes it (window plus ubatch, rounded up to 64 rows).
    const NC_FA_BENCH_CELLS: &[NcFaBenchCell] = &[
        ("qwen3-1.7b nh16/8 hd128", 512, 512, 16, 8, 128, 0, None),
        ("qwen3-1.7b nh16/8 hd128", 512, 8192, 16, 8, 128, 0, None),
        ("qwen3-1.7b nh16/8 hd128", 512, 32768, 16, 8, 128, 0, None),
        ("qwen3-8b nh32/8 hd128", 512, 512, 32, 8, 128, 0, None),
        ("qwen3-8b nh32/8 hd128", 512, 8192, 32, 8, 128, 0, None),
        ("qwen3-8b nh32/8 hd128", 512, 32768, 32, 8, 128, 0, None),
        ("gemma-swa nh16/8 hd256", 512, 512, 16, 8, 256, 1024, None),
        (
            "gemma-swa nh16/8 hd256",
            512,
            8192,
            16,
            8,
            256,
            1024,
            Some(1536),
        ),
        (
            "gemma-swa nh16/8 hd256",
            512,
            32768,
            16,
            8,
            256,
            1024,
            Some(1536),
        ),
    ];

    /// An ESTIMATED fp32 FMA peak of `be`'s device in GFLOP/s, or `None` when it cannot be
    /// derived: compute units × 64 lanes × 2 FLOPs × the highest shader clock the kernel driver
    /// lists. Single-issue: it does not count RDNA3/RDNA4 dual issue. Vulkan reports no clock, so
    /// this reads Linux amdgpu's `pp_dpm_sclk` of the one DRM card whose PCI vendor and device
    /// ids match the Vulkan device's (two matching cards, another OS or another driver: `None`).
    fn nc_fa_bench_peak_estimate(be: &VulkanBackend) -> Option<f64> {
        let cu = be.caps().compute_units;
        if cu == 0 {
            return None;
        }
        // SAFETY: the backend owns a live instance and physical device for its whole lifetime.
        let props = unsafe {
            be.shared
                .instance
                .get_physical_device_properties(be.shared.physical_device)
        };
        let hex = |p: &std::path::Path| -> Option<u32> {
            let s = std::fs::read_to_string(p).ok()?;
            u32::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
        };
        let mut clocks = Vec::new();
        for card in std::fs::read_dir("/sys/class/drm").ok()?.flatten() {
            let name = card.file_name().to_string_lossy().into_owned();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let dev = card.path().join("device");
            if hex(&dev.join("vendor")) != Some(props.vendor_id)
                || hex(&dev.join("device")) != Some(props.device_id)
            {
                continue;
            }
            let sclk = std::fs::read_to_string(dev.join("pp_dpm_sclk")).ok()?;
            let mhz = sclk
                .lines()
                .filter_map(|l| {
                    let v = l.split(':').nth(1)?.trim();
                    v.split("Mhz").next()?.trim().parse::<f64>().ok()
                })
                .fold(0f64, f64::max);
            clocks.push(mhz);
        }
        match clocks[..] {
            [mhz] if mhz > 0.0 => Some(f64::from(cu) * 64.0 * 2.0 * mhz / 1e3),
            _ => None,
        }
    }

    /// Times `attention_prefill_nc_fa` on [`NC_FA_BENCH_CELLS`] and prints, per cell, the median
    /// wall time of one dispatch in its own submit (after a warm-up dispatch) and two rates: one
    /// over the recorder's `work_next` count, `4 · rows · kv_len · hd · nh`, which counts the keys
    /// the causal and window masks leave dead as well, and one over the live keys alone, given as
    /// a fraction of an ESTIMATED device peak ([`nc_fa_bench_peak_estimate`]). The wall time
    /// covers creating the recorder, recording, submitting and waiting on the fence as well as
    /// the kernel, a fixed cost that weighs most on the shallow cells. The work bound is off
    /// (`submit.budget_ms = 0`) so each dispatch runs whole; other tuning comes from the
    /// environment (`INFR_TUNE`), which is how two builds are compared. A measurement, not a
    /// check: it asserts nothing.
    #[test]
    #[ignore = "requires a Vulkan GPU; a microbenchmark"]
    fn attention_prefill_nc_fa_bench() {
        let cfg = infr_testkit::gpu_env::env_config_with_tune(&[("submit.budget_ms", "0")]);
        let be = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
        let peak = nc_fa_bench_peak_estimate(&be);
        println!(
            "attn_nc_fa bench on {} ({} CU), pv_unroll8={} gqa_heads={}; peak ESTIMATE {}",
            be.caps().name,
            be.caps().compute_units,
            be.tuning().attn_nc_fa_pv_unroll8,
            be.tuning().attn_nc_fa_gqa_heads,
            match peak {
                Some(p) => format!("{p:.0} GFLOP/s (CU x 64 lanes x 2 x max sclk, single-issue)"),
                None => "unknown".to_string(),
            }
        );
        println!(
            "ms: wall time of record + submit + fence wait for one dispatch (host overhead \
             included); first rate: 4*rows*kv_len*hd*nh FLOPs (counts masked-dead keys); live \
             keys: 4*hd*nh per attended key; median of the timed runs"
        );
        for &(label, rows, kv_len, nh, nkv, hd, window, ring_rows) in NC_FA_BENCH_CELLS {
            let rcap = ring_rows.unwrap_or(kv_len);
            let gen = |n: usize, salt: usize| -> Vec<f32> {
                (0..n)
                    .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                    .collect()
            };
            let up = |v: &[f32], usage| {
                let bits: Vec<u16> = v
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect();
                let b = be.alloc(bits.len() * 2, usage).unwrap();
                be.upload(b.as_ref(), bytemuck::cast_slice(&bits)).unwrap();
                b
            };
            let bq = up(&gen(rows * nh * hd, 1), BufferUsage::Activations);
            let bk = up(&gen(rcap * nkv * hd, 2), BufferUsage::KvCache);
            let bv = up(&gen(rcap * nkv * hd, 3), BufferUsage::KvCache);
            let out = be
                .alloc(rows * nh * hd * 4, BufferUsage::Activations)
                .unwrap();
            let once = || {
                let rec = be.recorder().unwrap();
                let t0 = std::time::Instant::now();
                rec.attention_prefill_nc_fa(
                    bq.as_ref(),
                    bk.as_ref(),
                    bv.as_ref(),
                    out.as_ref(),
                    rows,
                    kv_len,
                    nh,
                    nkv,
                    hd,
                    kv_len - rows,
                    window,
                    0.0,
                    rcap * nkv * hd,
                );
                rec.finish().unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            };
            once();
            let runs = if kv_len >= 32768 { 3 } else { 5 };
            let mut ms: Vec<f64> = (0..runs).map(|_| once()).collect();
            ms.sort_by(f64::total_cmp);
            let med = ms[runs / 2];
            let gflop = 4.0 * (rows * kv_len * hd * nh) as f64 / 1e9;
            let rate = gflop / (med / 1e3);
            // The keys each row attends to (causal end, window base), for a rate a windowed cell
            // can be compared by.
            let live: usize = (kv_len - rows..kv_len)
                .map(|p| {
                    if window > 0 {
                        (p + 1).min(window)
                    } else {
                        p + 1
                    }
                })
                .sum();
            let live_rate = 4.0 * (live * hd * nh) as f64 / 1e9 / (med / 1e3);
            println!(
                "{label:<24} rows {rows:>4} kv {kv_len:>5} pos {:>5}: {med:>9.2} ms  \
                 {rate:>7.1} GFLOP/s  live keys {live_rate:>6.1} GFLOP/s {}  (runs {ms:.2?})",
                kv_len - rows,
                match peak {
                    Some(p) => format!("{:>5.1}% of est. peak", 100.0 * live_rate / p),
                    None => "peak unknown".to_string(),
                },
            );
        }
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attention_prefill_flash_reg_matches_cpu() {
        let be = be_with(|_| {});
        if !crate::test_has_f16_coopmat(&be, "attention_prefill_flash_reg_matches_cpu") {
            return;
        }
        for &(q, kv, nh, nkv) in &[
            (128usize, 128usize, 4usize, 2usize),
            (128, 300, 2, 1),
            (200, 600, 8, 4),
            (448, 2000, 16, 8), // qwen3-shaped
            (100, 100, 2, 2),   // q<128 → padded tile
        ] {
            run_attn_flash_reg(&be, q, kv, nh, nkv, 128);
        }
        let split = be_with(|v| v.tune.pin("attn_flash.splits", "4"));
        run_attn_flash_reg(&split, 128, 2000, 16, 8, 128);
        run_attn_flash_reg(&split, 200, 600, 2, 1, 128);
    }

    fn run_attn_flash_reg(
        be: &VulkanBackend,
        q_len: usize,
        kv_len: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
    ) {
        let pos_offset = kv_len - q_len;
        let mpad = q_len.div_ceil(128) * 128;
        let gen = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| (((i * 13 + salt) % 29) as f32 - 14.0) * 0.05)
                .collect()
        };
        let q = r16(&gen(q_len * nh * hd, 1));
        let k = r16(&gen(kv_len * nkv * hd, 2));
        let v = r16(&gen(kv_len * nkv * hd, 3));
        let mut qp = q.clone();
        qp.resize(mpad * nh * hd, 0.0);
        let mut kp = k.clone();
        kp.resize((kv_len + 128) * nkv * hd, 0.0);
        let mut vp = v.clone();
        vp.resize((kv_len + 128) * nkv * hd, 0.0);
        let bq = upf16(be, &qp);
        let bk = upf16(be, &kp);
        let bv = upf16(be, &vp);
        let bo = be.alloc(mpad * nh * hd * 4, BufferUsage::Readback).unwrap();
        let po = be
            .alloc(8 * mpad * nh * hd * 4, BufferUsage::Activations)
            .unwrap();
        let pmb = be
            .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let plb = be
            .alloc(8 * mpad * nh * 4, BufferUsage::Activations)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.attention_prefill_flash_reg(
            bq.as_ref(),
            bk.as_ref(),
            bv.as_ref(),
            bo.as_ref(),
            po.as_ref(),
            pmb.as_ref(),
            plb.as_ref(),
            q_len,
            kv_len,
            nh,
            nkv,
            hd,
            pos_offset,
            None,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * nh * hd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let want = attn_kv_cpu(&q, &k, &v, q_len, nh, nkv, hd, pos_offset, 0, 0.0);
        let err = got[..q_len * nh * hd]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        println!("attn_flash_reg q_len={q_len} kv_len={kv_len} nh={nh} max_err={err:e}");
        assert!(err < 5e-3, "attn_flash_reg mismatch: {err}");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn native_gemm_mmq_q6k_matches_cpu() {
        // Q6_K dp4a GEMM vs a CPU reference: build a synthetic Q6_K weight (q6 ∈ 0..63, i8 sub-scale
        // per 16, f16 super-scale per 256), pack it into the 210-byte block layout, and check the
        // int8-dot GEMM matches the dequantized matmul. k must be a multiple of 256 (a Q6_K superblock)
        // so each column's k packs into whole blocks — exactly the real (down-proj) layout.
        let be = VulkanBackend::new().unwrap();
        let (m, k, n) = (70usize, 256usize, 128usize); // m not %64 → padding; k = 1 superblock; n%64
        let nblk = k / 32;
        let mpad = m.div_ceil(64) * 64;
        let nsb = k / 256; // superblocks per column
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.04)
            .collect();
        // q6 quants, per-16 i8 scales, per-256 f16 super-scale (weight g = col*k + kk).
        // NOT 64-periodic: the original `i*13 % 64` satisfied q6[p+64]==q6[p], which made the
        // shader's og=1/og=2 ql-source transposition (fixed 2026-07, see the .comp) invisible —
        // the `(i/64)*31` term breaks the period so a nibble-map regression fails loudly here.
        let q6: Vec<u32> = (0..n * k)
            .map(|i| ((i * 13 + (i / 64) * 31) % 64) as u32)
            .collect();
        let sc: Vec<i8> = (0..n * k / 16)
            .map(|b| ((b % 11) as i32 - 5) as i8)
            .collect();
        let d: Vec<half::f16> = (0..n * nsb)
            .map(|b| half::f16::from_f32(0.008 + (b % 5) as f32 * 0.001))
            .collect();
        // pack into 210-byte Q6_K blocks: [ql[128]][qh[64]][i8 scales[16]][f16 d]
        let mut blk = vec![0u8; n * nsb * 210];
        let sc_index = |g: usize| -> usize {
            // global i8-scale index for weight g, mirroring the shader's sc_idx within the superblock
            let p = g % 256;
            let (hf, ph) = (p / 128, p % 128);
            let (og, l) = (ph / 32, ph % 32);
            (g / 256) * 16 + hf * 8 + l / 16 + 2 * og
        };
        for (col, _) in (0..n).map(|c| (c, ())) {
            for sbk in 0..nsb {
                let base = (col * nsb + sbk) * 210;
                for p in 0..256usize {
                    let g = col * k + sbk * 256 + p;
                    let q = q6[g];
                    let (hf, ph) = (p / 128, p % 128);
                    let (og, l) = (ph / 32, ph % 32);
                    let lo = hf * 64;
                    let qh_byte = base + 128 + hf * 32 + l;
                    match og {
                        0 => blk[base + lo + l] |= (q & 0xF) as u8,
                        1 => blk[base + lo + l + 32] |= (q & 0xF) as u8,
                        2 => blk[base + lo + l] |= ((q & 0xF) << 4) as u8,
                        _ => blk[base + lo + l + 32] |= ((q & 0xF) << 4) as u8,
                    }
                    blk[qh_byte] |= (((q >> 4) & 3) << (2 * og)) as u8;
                }
                // i8 scales at +192, f16 d at +208
                for s in 0..16 {
                    blk[base + 192 + s] = sc[(col * nsb + sbk) * 16 + s] as u8;
                }
                let db = d[col * nsb + sbk].to_bits().to_le_bytes();
                blk[base + 208] = db[0];
                blk[base + 209] = db[1];
            }
        }
        let dq = |g: usize| -> f32 {
            d[g / 256].to_f32() * sc[sc_index(g)] as f32 * (q6[g] as f32 - 32.0)
        };

        let upf = |v: &[f32]| {
            let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            b
        };
        let ba = upf(&a);
        let bw = be.upload_weight_bytes(&blk).unwrap();
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        let qa = be.alloc(mpad * k, BufferUsage::Activations).unwrap();
        let dact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();
        let sact = be.alloc(mpad * nblk * 2, BufferUsage::Activations).unwrap();

        let rec = be.recorder().unwrap();
        rec.quant_q8(ba.as_ref(), qa.as_ref(), dact.as_ref(), sact.as_ref(), m, k);
        rec.matmul_mmq_q6k(
            qa.as_ref(),
            dact.as_ref(),
            bw.as_ref(),
            0,
            bc.as_ref(),
            m,
            k,
            n,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * n * 4];
        be.download(bc.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let mut e = 0f32;
        for r in 0..m {
            for col in 0..n {
                let want: f32 = (0..k).map(|x| a[r * k + x] * dq(col * k + x)).sum();
                e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
            }
        }
        println!("native_gemm_mmq_q6k max_err={e:e}");
        assert!(e < 2e-2, "native_gemm_mmq_q6k mismatch: {e}"); // int8 activation quant tolerance
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn matmul_proj_matches_cpu() {
        let be = VulkanBackend::new().unwrap();
        if !crate::test_has_f16_coopmat(&be, "matmul_proj_matches_cpu") {
            return;
        }
        let (m, k, n) = (800usize, 64usize, 256usize); // m≥768 & not %64 → warp path + padding; n%256
        let mpad = m.div_ceil(64) * 64;
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        // weight W[N,K] (row-major [out,in]), f16-rounded
        let w: Vec<f32> = (0..n * k)
            .map(|i| half::f16::from_f32(((i * 13 % 23) as f32 - 11.0) * 0.02).to_f32())
            .collect();
        let upf = |v: &[f32]| {
            let b = be.alloc(v.len() * 4, BufferUsage::Staging).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            b
        };
        let ba = upf(&a);
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        let cpu = |label: &str, c: &[f32]| {
            let mut e = 0f32;
            for r in 0..m {
                for col in 0..n {
                    let want: f32 = (0..k).map(|x| a[r * k + x] * w[col * k + x]).sum();
                    e = infr_testkit::nan_max(e, (c[r * n + col] - want).abs());
                }
            }
            println!("matmul_proj {label} max_err={e:e}");
            assert!(e < 5e-3, "matmul_proj {label} mismatch: {e}");
        };

        // --- f16 weights ---
        let wf16: Vec<u16> = w
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let bw = be.upload_weight_bytes(bytemuck::cast_slice(&wf16)).unwrap();
        let rec = be.recorder().unwrap();
        rec.matmul_proj(ba.as_ref(), bw.as_ref(), bc.as_ref(), m, k, n);
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * n * 4];
        be.download(bc.as_ref(), &mut bytes).unwrap();
        cpu("f16", bytemuck::cast_slice(&bytes));
    }

    /// The F16-weight SPLIT-K warptile (DG slice-7: the SC soft-embedding GEMM's route — deep k,
    /// narrow n, m below the wide-warp gate) vs a host reference on the SAME f16-rounded weights.
    /// m=70 (not %64) exercises the padded-row store; splits=4 exercises the partial planes +
    /// fixed-order reduce; k=2048 gives each split multiple BK=64 stages.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn matmul_native_splitk_f16_matches_cpu() {
        let be = VulkanBackend::new().unwrap();
        if !crate::test_has_f16_coopmat(&be, "matmul_native_splitk_f16_matches_cpu") {
            return;
        }
        let (m, k, n, splits) = (70usize, 2048usize, 256usize, 4usize);
        let mpad = m.div_ceil(64) * 64;
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 17) as f32 - 8.0) * 0.05).collect();
        let w: Vec<f32> = (0..n * k)
            .map(|i| half::f16::from_f32(((i * 13 % 23) as f32 - 11.0) * 0.02).to_f32())
            .collect();
        let wf16: Vec<u16> = w
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let ba = be.alloc(a.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(ba.as_ref(), bytemuck::cast_slice(&a)).unwrap();
        let bw = be.upload_weight_bytes(bytemuck::cast_slice(&wf16)).unwrap();
        let pk = be
            .alloc(splits * mpad * n * 4, BufferUsage::Activations)
            .unwrap();
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        let rec = be.recorder().unwrap();
        rec.matmul_native_splitk(
            infr_core::DType::F16,
            ba.as_ref(),
            bw.device_addr().unwrap(),
            0,
            pk.as_ref(),
            bc.as_ref(),
            m,
            k,
            n,
            splits,
            false,
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; mpad * n * 4];
        be.download(bc.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        let mut e = 0f32;
        for r in 0..m {
            for col in 0..n {
                let want: f32 = (0..k).map(|x| a[r * k + x] * w[col * k + x]).sum();
                e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
            }
        }
        println!("matmul_native_splitk f16 max_err={e:e}");
        assert!(e < 5e-2, "matmul_native_splitk f16 mismatch: {e}"); // f16 A rounding at k=2048
    }

    /// The IQ4_NL warp-GEMM family vs a CPU dequant reference — wide (BN=256), n128, n128_ag,
    /// sk, and sk_ag tiles. Synthetic IQ4_NL blocks ([f16 d][u8 qs[16]] = 18 bytes / 32 elems,
    /// value = d·kvalues[nibble]); m=70 (not %64) exercises padded rows, k=1024 gives split-K
    /// multiple BK stages, n=16384 fills the wide-tile grid gate (ceil(70/64)·(16384/256) = 128).
    /// The host reference rounds A to f16 first — every warp tile does (stage or A_GLOBAL cast).
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn native_gemm_warp_iq4nl_matches_cpu() {
        const KV: [i32; 16] = [
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
        ];
        let be = VulkanBackend::new().unwrap();
        let (m, k, n_max) = (70usize, 1024usize, 16384usize);
        if !crate::test_has_f16_coopmat(&be, "native_gemm_warp_iq4nl_matches_cpu") {
            return;
        }
        let mpad = m.div_ceil(64) * 64;
        let a: Vec<f32> = (0..m * k)
            .map(|i| half::f16::from_f32(((i % 23) as f32 - 11.0) * 0.04).to_f32())
            .collect();
        // weight element g = col*k + kk; blocks packed col-major contiguous
        let q: Vec<u32> = (0..n_max * k).map(|i| (i * 7 % 16) as u32).collect();
        let nblk = n_max * k / 32;
        let d: Vec<half::f16> = (0..nblk)
            .map(|b| half::f16::from_f32(0.01 + (b % 7) as f32 * 0.002))
            .collect();
        let mut blk = vec![0u8; nblk * 18];
        for b in 0..nblk {
            let db = d[b].to_bits().to_le_bytes();
            blk[b * 18] = db[0];
            blk[b * 18 + 1] = db[1];
            for j in 0..16 {
                blk[b * 18 + 2 + j] = (q[b * 32 + j] | (q[b * 32 + 16 + j] << 4)) as u8;
            }
        }
        let dq = |g: usize| -> f32 { d[g / 32].to_f32() * KV[q[g] as usize] as f32 };

        let ba = be.alloc(a.len() * 4, BufferUsage::Staging).unwrap();
        be.upload(ba.as_ref(), bytemuck::cast_slice(&a)).unwrap();
        let bw = be.upload_weight_bytes(&blk).unwrap();
        let a16 = be.alloc(mpad * k * 2, BufferUsage::Activations).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.store_f16(ba.as_ref(), a16.as_ref(), m * k, 0);
            rec.finish().unwrap();
        }
        let check = |bc: &dyn Buffer, n: usize, label: &str| {
            let mut bytes = vec![0u8; mpad * n * 4];
            be.download(bc, &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            let mut e = 0f32;
            for r in 0..m {
                for col in 0..n {
                    let want: f32 = (0..k).map(|x| a[r * k + x] * dq(col * k + x)).sum();
                    e = infr_testkit::nan_max(e, (got[r * n + col] - want).abs());
                }
            }
            println!("native_gemm_warp_iq4nl {label} max_err={e:e}");
            assert!(e < 5e-2, "native_gemm_warp_iq4nl {label} mismatch: {e}");
        };

        // wide BN=256 tile (grid gate: ceil(70/64)·(16384/256) = 128 ≥ 128)
        let bc = be.alloc(mpad * n_max * 4, BufferUsage::Readback).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.matmul_native(
                infr_core::DType::Iq4Nl,
                ba.as_ref(),
                bw.as_ref(),
                bc.as_ref(),
                m,
                k,
                n_max,
            );
            rec.finish().unwrap();
        }
        check(bc.as_ref(), n_max, "wide");
        // n128 tile (n=128: below the wide gate, n%128==0)
        let n = 128usize;
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.matmul_native(
                infr_core::DType::Iq4Nl,
                ba.as_ref(),
                bw.as_ref(),
                bc.as_ref(),
                m,
                k,
                n,
            );
            rec.finish().unwrap();
        }
        check(bc.as_ref(), n, "n128");
        // n128_ag (A pre-cast to f16)
        let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
        {
            let rec = be.recorder().unwrap();
            rec.matmul_native_f16a(
                infr_core::DType::Iq4Nl,
                a16.as_ref(),
                bw.device_addr().unwrap(),
                0,
                bc.as_ref(),
                m,
                k,
                n,
            );
            rec.finish().unwrap();
        }
        check(bc.as_ref(), n, "n128_ag");
        // sk (split-K, f32 A) and sk_ag (split-K, f16 A)
        let splits = 4usize;
        let pk = be
            .alloc(splits * mpad * n * 4, BufferUsage::Activations)
            .unwrap();
        for (a_is_f16, label) in [(false, "sk"), (true, "sk_ag")] {
            let bc = be.alloc(mpad * n * 4, BufferUsage::Readback).unwrap();
            let ab: &dyn Buffer = if a_is_f16 { a16.as_ref() } else { ba.as_ref() };
            let rec = be.recorder().unwrap();
            rec.matmul_native_splitk(
                infr_core::DType::Iq4Nl,
                ab,
                bw.device_addr().unwrap(),
                0,
                pk.as_ref(),
                bc.as_ref(),
                m,
                k,
                n,
                splits,
                a_is_f16,
            );
            rec.finish().unwrap();
            check(bc.as_ref(), n, label);
        }
    }

    // ── chunked dense GEMV parity (issue #77) ────────────────────────────────────────────────────
    // Proves the DISPATCH-level output-row chunking (`dispatch_gemv_chunked`) is BITWISE-identical
    // to the single unchunked dispatch of the SAME kernel — the whole guarantee that lets a
    // `>= 2^32`-element lm_head/embed run without widening any in-kernel index. Forces chunking on a
    // small synthetic weight via the thread-local cap override (`with_bda_chunk_caps`), so it needs
    // no `>4 GiB` tensor. Runs under the validation layer with zero VUIDs (same as the sibling
    // weight_addr_parity suite). Covers m=1 (decode, the always-run path) and m>1 (the per-input-row
    // decompose), a remainder tail (non-divisible row count), and the non-zero arena offset.
    fn synth_w_bytes(n: usize, seed: usize) -> Vec<u8> {
        (0..n)
            .map(|i| {
                let h = (i.wrapping_mul(2654435761) ^ seed.wrapping_mul(40503)) >> 7;
                (h % 0x40) as u8
            })
            .collect()
    }

    /// One chunked-vs-unchunked leg: dispatch `linear_native_at` unchunked (production caps) and
    /// chunked (a forced elem cap of ~`chunk_rows` rows) against the SAME arena weight, return both
    /// output-bit vectors. `arena_prefix` parks the weight behind a garbage prefix at a non-zero
    /// arena offset (exercises the folded chunk base + the address split together).
    fn chunked_gemv_bits(
        be: &VulkanBackend,
        dtype: infr_core::DType,
        rows: usize,
        in_f: usize,
        out_f: usize,
        chunk_rows: usize,
        arena_prefix: usize,
    ) -> (Vec<u32>, Vec<u32>) {
        use infr_core::backend::BufferUsage;
        let (be_blk, bb) = infr_gguf::block_layout(dtype);
        let w_bytes = (in_f * out_f) / be_blk * bb;
        let w = synth_w_bytes(w_bytes, in_f * 31 + out_f * 7 + rows);
        let x: Vec<f32> = (0..rows * in_f)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.05)
            .collect();
        let x_buf = be.alloc(rows * in_f * 4, BufferUsage::Activations).unwrap();
        be.upload(x_buf.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        // Weight parked at a block-aligned, 256-aligned non-zero offset in a shared arena.
        let prefix = arena_prefix.div_ceil(bb.max(256)) * bb.max(256);
        let prefix = prefix.div_ceil(256) * 256;
        let mut backing = synth_w_bytes(prefix, 0xBAD);
        backing.extend_from_slice(&w);
        let (arena, addr0) = be.alloc_arena_bda(backing.len()).unwrap();
        be.upload(arena.as_ref(), &backing).unwrap();
        let addr = addr0 + prefix as u64;

        let run = |chunked: bool| -> Vec<u32> {
            let y = be
                .alloc(rows * out_f * 4, BufferUsage::Activations)
                .unwrap();
            let rec = be.recorder().unwrap();
            let go = || {
                rec.linear_native_at(
                    dtype,
                    addr,
                    0,
                    x_buf.as_ref(),
                    y.as_ref(),
                    rows,
                    in_f,
                    out_f,
                )
            };
            if chunked {
                // Force ~chunk_rows rows/chunk (byte cap left wide so the element cap drives it).
                with_bda_chunk_caps((chunk_rows * in_f + 1) as u64, u64::MAX, go);
            } else {
                go();
            }
            rec.finish().unwrap();
            let mut out = vec![0u8; rows * out_f * 4];
            be.download(y.as_ref(), &mut out).unwrap();
            bytemuck::cast_slice::<u8, u32>(&out).to_vec()
        };
        (run(false), run(true))
    }

    fn assert_chunk_parity(
        be: &VulkanBackend,
        dtype: infr_core::DType,
        rows: usize,
        in_f: usize,
        out_f: usize,
        chunk_rows: usize,
        off: usize,
    ) {
        // Sanity: this shape MUST actually split under the forced cap (else the test proves nothing).
        let chunks = bda_out_f_chunks(
            dtype,
            in_f,
            out_f,
            0,
            (chunk_rows * in_f + 1) as u64,
            u64::MAX,
        )
        .unwrap();
        assert!(
            chunks.len() >= 2,
            "{dtype:?} r{rows} {in_f}x{out_f}: forced cap did not split (got {} chunk)",
            chunks.len()
        );
        let (unchunked, chunked) = chunked_gemv_bits(be, dtype, rows, in_f, out_f, chunk_rows, off);
        assert!(
            unchunked.iter().any(|&b| b != 0),
            "{dtype:?} r{rows} {in_f}x{out_f}: unchunked output is all zeros — kernel not exercised"
        );
        assert_eq!(
            unchunked,
            chunked,
            "{dtype:?} r{rows} {in_f}x{out_f} chunk_rows={chunk_rows} off={off}: chunked dispatch \
             ({} chunks) is NOT bitwise-identical to the unchunked dispatch",
            chunks.len()
        );
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn chunked_dense_gemv_matches_unchunked() {
        let be = VulkanBackend::new().unwrap();
        for dtype in [
            infr_core::DType::Q4K,
            infr_core::DType::Q6K,
            infr_core::DType::Q8_0,
        ] {
            // m=1 decode, even split (256 rows → 4×64) at arena offset 0.
            assert_chunk_parity(&be, dtype, 1, 512, 256, 64, 0);
            // m=1 decode, REMAINDER tail (200 rows → 64,64,64,8), non-zero arena offset.
            assert_chunk_parity(&be, dtype, 1, 512, 200, 64, 4096);
            // m>1 (per-input-row decompose), out_f 64-aligned, non-zero offset.
            assert_chunk_parity(&be, dtype, 3, 512, 256, 64, 8192);
        }
    }

    /// B44: `moe_topk`'s softmax weight branch must shift by the max unbiased logit over the WHOLE
    /// selection, not over the first pick.
    ///
    /// A router bias breaks the "first pick carries the largest logit" assumption — selection is by
    /// `prob + bias`, weights come from the unbiased logits — so the first pick can be an expert
    /// whose logit is far BELOW another selected one. Shifting by the first pick's logit then makes
    /// `exp(logit - shift)` overflow to `+inf`, and under `norm_w` the renormalization divides
    /// `inf/inf` = NaN. The gap here (0 vs 100) is synthetic: this is the hazard the shift protects
    /// against, made large enough to actually cross f32's `exp` range (~88.7), so the test fails
    /// with a NaN weight on a kernel that shifts by the wrong max.
    ///
    /// Under renormalization the shift otherwise cancels algebraically, so a moderate gap could not
    /// tell the two maxima apart at all.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn moe_topk_softmax_bias_shifts_by_selection_max() {
        let be = be_with(|_| {});
        let (n_tokens, n_expert, n_used) = (1usize, 8usize, 2usize);
        // Expert 0 wins selection on bias alone; expert 1 carries the far larger logit.
        let mut logits = vec![-50.0f32; n_expert];
        logits[0] = 0.0;
        logits[1] = 100.0;
        let mut bias = vec![0.0f32; n_expert];
        bias[0] = 200.0;
        let blog = upf32(&be, &logits);
        let bbias = upf32(&be, &bias);
        let bids = be
            .alloc(n_tokens * n_used * 4, BufferUsage::Readback)
            .unwrap();
        let bwts = be
            .alloc(n_tokens * n_used * 4, BufferUsage::Readback)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.moe_topk(
            blog.as_ref(),
            bids.as_ref(),
            bwts.as_ref(),
            bbias.as_ref(),
            n_tokens,
            n_expert,
            n_used,
            1.0,            // scale
            0,              // gating: softmax
            true,           // norm_w — the branch that used to read the first-pick max
            true,           // has_bias
            0,              // n_expert_groups
            0,              // n_expert_groups_used
            bbias.as_ref(), // hash_ids: unused dummy (hash == false)
            false,          // hash
        )
        .unwrap();
        rec.finish().unwrap();
        let mut idb = vec![0u8; n_tokens * n_used * 4];
        be.download(bids.as_ref(), &mut idb).unwrap();
        let ids: &[u32] = bytemuck::cast_slice(&idb);
        let mut wb = vec![0u8; n_tokens * n_used * 4];
        be.download(bwts.as_ref(), &mut wb).unwrap();
        let wts: &[f32] = bytemuck::cast_slice(&wb);
        // Selection is by `prob + bias`: expert 0's ~0 + 200 beats expert 1's ~1, then the rest.
        assert_eq!(ids, &[0u32, 1], "selection order changed: {ids:?}");
        // Weights come from the UNBIASED logits, renormalized over the selection: expert 1's 100
        // dominates expert 0's 0, so the pair is ~[0, 1].
        assert!(
            wts.iter().all(|w| w.is_finite()),
            "softmax overflowed — weights {wts:?} (shift taken from the first pick, not the \
             selection max)"
        );
        assert!(
            wts[0] < 1e-30,
            "expected ~0 for the low-logit pick: {wts:?}"
        );
        assert!(
            (wts[1] - 1.0).abs() < 1e-6,
            "expected ~1 for the high-logit pick: {wts:?}"
        );
    }

    /// `moe_topk`'s workgroup arg-max must pick (highest score, then LOWEST expert id) in slot
    /// order — the order the host router and the CPU interpreter use — whichever lane, chunk and
    /// subgroup the candidates live in. 160 experts put each lane on two chunks (`t`, `t+128`),
    /// and the tied maxima sit in different subgroups at every subgroup size the device may pick
    /// (ids 3, 70, 130 tie; 40 and 100 tie one step lower), so a reduction that drops the id
    /// tie-break, or keeps only one subgroup's candidate, picks a different id or order. A second
    /// row runs the biased-softmax selection (ERNIE 4.5's `sel_by_prob` path) on well-separated
    /// scores, with the weights checked against the renormalized softmax.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn moe_topk_selects_by_score_then_lowest_id() {
        let be = be_with(|_| {});
        let (n_expert, n_used) = (160usize, 6usize);
        let run = |logits: &[f32], bias: &[f32], has_bias: bool| -> (Vec<u32>, Vec<f32>) {
            let blog = upf32(&be, logits);
            let bbias = upf32(&be, bias);
            let bids = be.alloc(n_used * 4, BufferUsage::Readback).unwrap();
            let bwts = be.alloc(n_used * 4, BufferUsage::Readback).unwrap();
            let rec = be.recorder().unwrap();
            rec.moe_topk(
                blog.as_ref(),
                bids.as_ref(),
                bwts.as_ref(),
                bbias.as_ref(),
                1,
                n_expert,
                n_used,
                1.0,
                0, // softmax
                true,
                has_bias,
                0,
                0,
                bbias.as_ref(),
                false,
            )
            .unwrap();
            rec.finish().unwrap();
            let mut idb = vec![0u8; n_used * 4];
            be.download(bids.as_ref(), &mut idb).unwrap();
            let mut wb = vec![0u8; n_used * 4];
            be.download(bwts.as_ref(), &mut wb).unwrap();
            (
                bytemuck::cast_slice::<u8, u32>(&idb).to_vec(),
                bytemuck::cast_slice::<u8, f32>(&wb).to_vec(),
            )
        };

        // Ties on raw logits (no bias: softmax selection ranks the logits themselves).
        let mut logits: Vec<f32> = (0..n_expert).map(|e| (e as f32 * 0.37).sin()).collect();
        for e in [3usize, 70, 130] {
            logits[e] = 5.0;
        }
        for e in [100usize, 40] {
            logits[e] = 4.0;
        }
        logits[159] = 3.0;
        let (ids, wts) = run(&logits, &vec![0.0; n_expert], false);
        assert_eq!(ids, [3, 70, 130, 40, 100, 159], "tie order: {ids:?}");
        let ex: Vec<f32> = ids
            .iter()
            .map(|&e| (logits[e as usize] - 5.0).exp())
            .collect();
        let sum: f32 = ex.iter().sum();
        for (w, e) in wts.iter().zip(&ex) {
            assert!((w - e / sum).abs() < 1e-6, "weights {wts:?}");
        }

        // Biased softmax (ERNIE 4.5): the bias reorders the selection, the weights stay unbiased.
        let logits: Vec<f32> = (0..n_expert).map(|e| (e as f32 * 0.21).cos()).collect();
        let mut bias = vec![0.0f32; n_expert];
        for (rank, e) in [150usize, 7, 128, 64, 1, 99].into_iter().enumerate() {
            bias[e] = 10.0 - rank as f32;
        }
        let (ids, wts) = run(&logits, &bias, true);
        assert_eq!(ids, [150, 7, 128, 64, 1, 99], "biased order: {ids:?}");
        let mx = ids
            .iter()
            .map(|&e| logits[e as usize])
            .fold(f32::MIN, f32::max);
        let ex: Vec<f32> = ids
            .iter()
            .map(|&e| (logits[e as usize] - mx).exp())
            .collect();
        let sum: f32 = ex.iter().sum();
        for (w, e) in wts.iter().zip(&ex) {
            assert!((w - e / sum).abs() < 1e-6, "biased weights {wts:?}");
        }
    }

    /// First run of digits after `marker` — `128` from `layout(local_size_x = 128,`, `8` from
    /// `#define MAX_CHUNKS 8u`. (`adapter.rs`'s `glsl_define_u32` cannot read the latter: GLSL's
    /// `u` suffix is not part of a `u32`.)
    fn glsl_u32_after(src: &str, marker: &str) -> usize {
        let rest = src
            .split_once(marker)
            .unwrap_or_else(|| panic!("`{marker}` not found in the shader source"))
            .1;
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits
            .parse()
            .unwrap_or_else(|e| panic!("no u32 after `{marker}`: {e}"))
    }

    /// The embed gather folds a table into its 64-bit base once either u32 addressing unit runs
    /// out. A 16-bit table's BYTE offsets wrap at half its element cap (two bytes per element), so
    /// the element count alone would keep a wrapping table on the u32 path.
    #[test]
    fn embed_gather_folds_on_either_addressing_cap() {
        let caps = (BDA_CHUNK_UNIT_MAX, BDA_CHUNK_UNIT_MAX);
        let ne = 4096usize;
        let f16_rows = (BDA_CHUNK_UNIT_MAX / (ne as u64 * 2)) as usize;
        assert!(
            embed_gather_folds(f16_rows, ne, ne * 2, caps),
            "f16 at the byte cap"
        );
        assert!(
            !embed_gather_folds(f16_rows - 1, ne, ne * 2, caps),
            "f16 under both caps"
        );
        // Q8_0 (34 bytes per 32 elements) reaches the byte cap first too.
        let q8_stride = ne / 32 * 34;
        let q8_rows = BDA_CHUNK_UNIT_MAX.div_ceil(q8_stride as u64) as usize;
        assert!((q8_rows as u64) * (ne as u64) < BDA_CHUNK_UNIT_MAX);
        assert!(embed_gather_folds(q8_rows, ne, q8_stride, caps), "Q8_0");
        // A 4-bit table reaches the element cap long before the byte cap.
        let q4_stride = ne / 32 * 18;
        assert!(embed_gather_folds(
            (BDA_CHUNK_UNIT_MAX / ne as u64) as usize,
            ne,
            q4_stride,
            caps
        ));
        assert!(!embed_gather_folds(1000, ne, q4_stride, caps));
    }

    /// The 64-bit row fold an f16 table takes at the BYTE cap gathers the same rows as the u32
    /// element path. The byte cap is lowered under the table's size (elements left at the real
    /// cap), so the small table takes the fold `embed_gather_folds` now routes byte-capped tables
    /// to.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn embed_gather_f16_byte_cap_fold_matches_the_element_path() {
        use infr_core::backend::BufferUsage;
        let be = be_with(|_| {});
        let (n_rows, ne) = (16usize, 256usize);
        let table: Vec<half::f16> = (0..n_rows * ne)
            .map(|i| half::f16::from_f32((i as f32 * 0.37).sin()))
            .collect();
        let w = be.alloc(n_rows * ne * 2, BufferUsage::Weights).unwrap();
        let bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
        be.upload(w.as_ref(), &bytes).unwrap();
        let ids: [i32; 4] = [3, 0, 7, 12];
        let id_buf = be.alloc(ids.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(id_buf.as_ref(), bytemuck::cast_slice(&ids))
            .unwrap();
        let byte_cap = (n_rows * ne * 2 / 2) as u64;
        assert!(embed_gather_folds(
            n_rows,
            ne,
            ne * 2,
            (BDA_CHUNK_UNIT_MAX, byte_cap)
        ));
        let run = |fold: bool| -> Vec<f32> {
            let y = be
                .alloc(ids.len() * ne * 4, BufferUsage::Activations)
                .unwrap();
            let rec = be.recorder().unwrap();
            let go = || {
                rec.embed_gather(
                    infr_core::DType::F16,
                    w.as_ref(),
                    id_buf.as_ref(),
                    y.as_ref(),
                    ids.len(),
                    ne,
                    1.0,
                )
                .unwrap()
            };
            if fold {
                with_bda_chunk_caps(BDA_CHUNK_UNIT_MAX, byte_cap, go);
            } else {
                go();
            }
            rec.finish().unwrap();
            let mut out = vec![0f32; ids.len() * ne];
            be.download(y.as_ref(), bytemuck::cast_slice_mut(&mut out))
                .unwrap();
            out
        };
        let want: Vec<f32> = ids
            .iter()
            .flat_map(|&r| table[r as usize * ne..(r as usize + 1) * ne].iter())
            .map(|v| v.to_f32())
            .collect();
        assert_eq!(run(false), want, "element-offset path");
        assert_eq!(run(true), want, "64-bit row fold");
    }

    /// Lowered addressing caps (`INFR_BDA_CHUNK_BYTES`) can push any table onto the 64-bit row
    /// fold; one whose row stride is not word-aligned (Q4_0 at ne=32: 18 bytes) is refused with an
    /// error the caller can return, never a panic.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn embed_gather_refuses_a_forced_fold_on_an_unaligned_row() {
        use infr_core::backend::BufferUsage;
        let be = be_with(|_| {});
        let (n_rows, ne) = (16usize, 32usize);
        let (be_blk, bb) = infr_gguf::block_layout(infr_core::DType::Q4_0);
        let stride = ne / be_blk * bb;
        assert!(!stride.is_multiple_of(4));
        let w = be.alloc(n_rows * stride, BufferUsage::Weights).unwrap();
        be.upload(w.as_ref(), &vec![0u8; n_rows * stride]).unwrap();
        let ids = be.alloc(4, BufferUsage::Activations).unwrap();
        be.upload(ids.as_ref(), &0i32.to_le_bytes()).unwrap();
        let y = be.alloc(ne * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        let err = with_bda_chunk_caps(BDA_CHUNK_UNIT_MAX, 64, || {
            rec.embed_gather(
                infr_core::DType::Q4_0,
                w.as_ref(),
                ids.as_ref(),
                y.as_ref(),
                1,
                ne,
                1.0,
            )
        })
        .expect_err("a forced fold on an unaligned row must be refused");
        assert!(
            err.to_string().contains("non-word-aligned row stride"),
            "{err}"
        );
    }

    /// `MOE_TOPK_MAX_EXPERTS` is the host's copy of `moe_topk.comp`'s `ssel_adj` capacity, and
    /// nothing in the toolchain ties the two together. Drift in the dangerous direction is exactly
    /// B67: the shared array was sized 256 while the selection scan indexed every expert up to the
    /// chunked headroom, so a 512-expert model wrote and read past it — undefined behaviour, not a
    /// refusal. Read both numbers back out of the shader text, and check the array is still
    /// declared THROUGH them rather than with a bare literal this test could not see.
    #[test]
    fn moe_topk_shader_ceiling_matches_host() {
        let src = include_str!("../shaders/moe_topk.comp");
        let lanes = glsl_u32_after(src, "layout(local_size_x = ");
        let chunks = glsl_u32_after(src, "#define MAX_CHUNKS ");
        assert_eq!(
            lanes * chunks,
            MOE_TOPK_MAX_EXPERTS,
            "moe_topk.comp's ssel_adj capacity drifted from the host guard"
        );
        assert!(
            src.contains("shared float ssel_adj[gl_WorkGroupSize.x * MAX_CHUNKS];"),
            "moe_topk.comp's ssel_adj is no longer sized by the scan's own headroom"
        );
    }

    /// The host picks `hadamard.comp`'s build by `HADAMARD_NARROW_BLOCK` and
    /// `HADAMARD_MAX_BLOCK`, and a shared array narrower than the block it is handed would leave
    /// output unwritten: `build.rs` must compile the two builds with exactly those arrays, the
    /// wide one taking a block per workgroup (the host dispatches a workgroup per block for it).
    /// It checks only `build.rs`'s defines against the host constants, not the shader's thread
    /// count or `gemm.rs`'s `include_bytes!` names.
    #[test]
    fn hadamard_builds_hold_the_host_chunks() {
        let build = include_str!("../build.rs");
        for (name, chunk, one_block) in [
            ("hadamard_s128", HADAMARD_NARROW_BLOCK, ""),
            (
                "hadamard",
                infr_core::graph::HADAMARD_MAX_BLOCK as usize,
                ", \"-DHAD_ONE_BLOCK\"",
            ),
        ] {
            let entry = format!("(\"hadamard\", \"{name}\", &[\"-DHAD_S={chunk}\"{one_block}])");
            assert!(
                build.contains(&entry),
                "build.rs no longer builds {name} with a {chunk}-element shared array{one_block}"
            );
        }
    }

    /// `MOE_TOPK_MAX_GROUPS` is the host's copy of the shader's per-group array size; read it back
    /// out of the shader text, and check both arrays are still declared through it.
    #[test]
    fn moe_topk_group_bound_matches_host() {
        let src = include_str!("../shaders/moe_topk.comp");
        assert_eq!(
            glsl_u32_after(src, "#define MOE_TOPK_MAX_GROUPS "),
            MOE_TOPK_MAX_GROUPS as usize,
            "moe_topk.comp's MOE_TOPK_MAX_GROUPS drifted from the host guard"
        );
        for decl in [
            "float gscore[MOE_TOPK_MAX_GROUPS];",
            "bool chosen[MOE_TOPK_MAX_GROUPS];",
        ] {
            assert!(
                src.contains(decl),
                "moe_topk.comp no longer declares `{decl}`"
            );
        }
    }

    /// Group-limited routing past the shader's group arrays, or with a group count that leaves
    /// experts outside every group, is refused at record time; a count that fits and divides is
    /// not.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn moe_topk_refuses_groups_it_cannot_route() {
        let be = be_with(|_| {});
        let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        let call = |n_expert: usize, groups: u32| {
            rec.moe_topk(
                dummy.as_ref(),
                dummy.as_ref(),
                dummy.as_ref(),
                dummy.as_ref(),
                1,
                n_expert,
                1,
                1.0,
                0,
                false,
                false,
                groups,
                1,
                dummy.as_ref(),
                false,
            )
        };
        let over = MOE_TOPK_MAX_GROUPS + 1;
        let err = call(over as usize * 2, over).unwrap_err().to_string();
        assert!(err.contains("MOE_TOPK_MAX_GROUPS"), "{err}");
        let err = call(12, 5).unwrap_err().to_string();
        assert!(err.contains("not divisible by n_expert_groups"), "{err}");
        if let Err(e) = call(MOE_TOPK_MAX_GROUPS as usize * 4, MOE_TOPK_MAX_GROUPS) {
            assert!(
                !e.to_string().contains("n_expert_groups"),
                "the ceiling itself must not be refused: {e}"
            );
        }
    }

    /// The host guard refuses above the ceiling rather than dispatching a shader that would run
    /// off `ssel_adj`, and does NOT refuse AT it — an off-by-one there would reject a model the
    /// kernel fits.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn moe_topk_refuses_above_the_expert_ceiling() {
        let be = be_with(|_| {});
        let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        let call = |n_expert: usize| {
            rec.moe_topk(
                dummy.as_ref(),
                dummy.as_ref(),
                dummy.as_ref(),
                dummy.as_ref(),
                1,
                n_expert,
                1,
                1.0,
                0,
                false,
                false,
                0,
                0,
                dummy.as_ref(),
                false,
            )
        };
        let err = call(MOE_TOPK_MAX_EXPERTS + 1).unwrap_err().to_string();
        assert!(
            err.contains("MOE_TOPK_MAX_EXPERTS"),
            "expected the ceiling refusal, got {err}"
        );
        // At the ceiling the dispatch may still fail on these dummy buffers, but never with the
        // refusal above.
        if let Err(e) = call(MOE_TOPK_MAX_EXPERTS) {
            assert!(
                !e.to_string().contains("MOE_TOPK_MAX_EXPERTS"),
                "the ceiling itself must not be refused: {e}"
            );
        }
    }

    /// `attn_temp` refuses an element count past its shader's `uint` index by name, before it
    /// records anything, rather than truncating the count.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn attn_temp_refuses_an_element_count_past_u32() {
        let be = be_with(|_| {});
        let dummy = be.alloc(4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        let rows = (u32::MAX as usize).div_ceil(64) + 1;
        let err = rec
            .attn_temp(dummy.as_ref(), dummy.as_ref(), rows, 64, 0, 8, 0.1, 0)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("exceed attn_temp.comp's u32 element index"),
            "expected the element-count refusal, got {err}"
        );
        rec.finish().unwrap();
    }

    /// MLA (DeepSeek V2/V3 absorbed form) on the REAL Vulkan path, vs a CPU reference — the
    /// smallest possible dispatch of `recorder.mla` (no model, no seam), on the DeepSeek-sized
    /// shape `mla_parity` in infr-llama/tests/seam_op_parity.rs uses. This is the regression test
    /// for the "logical device has been lost" hang the kernel caused on RDNA3 (see the .comp's
    /// header).
    ///
    /// Run against BOTH tiers. They are separate SPIR-V with separate reductions and separate
    /// softmax structure (`mla.comp`'s `-DMLA_SG`), and the shipped default only ever dispatches
    /// one of them — so a scalar-only regression would otherwise sit unexecuted behind a knob
    /// nothing exercises, which is the same thing as not having a fallback.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn mla_matches_cpu_reference() {
        for sg in [true, false] {
            mla_matches_cpu_reference_at(sg);
        }
    }

    fn mla_matches_cpu_reference_at(sg: bool) {
        let be = be_with(|c| {
            c.tune
                .pin("mla.sg_enabled", if sg { "true" } else { "false" })
        });
        // Seam-family shape (rows=1 decode, ring cap=12) but with TWO attended keys (pos=1, causal)
        // so the absorbed-query scores actually shape the softmax — at kv_len=1 softmax is trivial
        // and the output is independent of q, which hid the wk_b transposition bug for months.
        // Exercises the ring-buffer path with cap > kv_len and the full shared-memory arrays.
        let (rows, nh, kv_lora, qk_nope, qk_rope, vhd) =
            (1usize, 16usize, 512usize, 128usize, 64usize, 128usize);
        let cap_rows = 12usize; // ring capacity — bigger than kv_len
        let kv_len = 2usize; // attended keys dispatched (pos=1 causal → keys 0..=1)
        let key_len = kv_lora + qk_rope; // 576
        let q_head_dim = qk_nope + qk_rope; // 192
        let scale = 1.0 / ((qk_nope + qk_rope) as f32).sqrt();
        let theta = 10000.0_f32;
        // Synthetic identity-ish wk_b/wv_b: wk_b[h] maps nope dims onto distinct latent slots,
        // wv_b[h] is a shifted identity — the CPU reference reproduces the same math.
        let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
        let s = kv_lora * qk_nope;
        for h in 0..nh {
            for a in 0..qk_nope {
                let slot = (h + 3 * a) % kv_lora;
                wk[h * s + slot * qk_nope + a] = 1.0;
            }
        }
        let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
        for h in 0..nh {
            let off = h * kv_lora * vhd;
            for a in 0..kv_lora.min(vhd) {
                wv[off + a * vhd + a] = 1.0;
            }
        }
        // Small, signed inputs, so the two keys' scores land within a few units of each other and
        // the softmax actually weighs them. With inputs in the thousands the scores sit orders of
        // magnitude apart, the softmax is a hard argmax, and the output is the winner's V whatever
        // the scores are — a kernel that mis-scaled every score then passed at an error of 0.
        let qi: Vec<f32> = (0..rows * nh * q_head_dim)
            .map(|i| ((i % 17) as f32 - 8.0) / 2.0)
            .collect();
        // Random-but-deterministic K rows (xorshift, multiples of 1/1024 below 1 in magnitude, so
        // the f16 cache cast is exact): a fixed column pattern makes every key row a constant
        // shift of the others, which once made the output invariant to a transposed wk_b. Random
        // rows make the scores, and hence the output, genuinely depend on the absorbed query.
        let mut rng = rngr::XorShift32::new(0x1234_5678);
        let mut ki = Vec::with_capacity(cap_rows * key_len);
        for _ in 0..cap_rows * key_len {
            ki.push(((rng.next_u32() % 1999) as f32 - 999.0) / 1024.0);
        }
        let bq = upf32(&be, &qi);
        let bwk = upf32(&be, &wk);
        let bwv = upf32(&be, &wv);
        // k_cache: allocate a REAL cache buffer and write it via rec.copy (the same f16 WriteKv
        // path the seam uses) INSIDE the same recorder as the mla — reproducing the real graph's
        // store→read hazard sequence.
        let s = kv_lora * qk_nope;
        let bk = be
            .alloc(cap_rows * key_len * 2, BufferUsage::KvCache)
            .unwrap();
        let ksrc = upf16(&be, &ki);
        let bo = be
            .alloc(rows * nh * vhd * 4, BufferUsage::Readback)
            .unwrap();
        let rec = be.recorder().unwrap();
        rec.copy(ksrc.as_ref(), 0, bk.as_ref(), 0, cap_rows * key_len * 2);
        rec.mla(
            bq.as_ref(),
            bk.as_ref(),
            bwk.as_ref(),
            bwv.as_ref(),
            bo.as_ref(),
            rows as u32,
            kv_len as u32, // two DIFFERENT keys so the absorbed-query scores matter (kv_len=1 makes
            // softmax trivial and would hide a transposed wk_b)
            nh as u32,
            q_head_dim as u32,
            kv_lora as u32,
            qk_nope as u32,
            qk_rope as u32,
            vhd as u32,
            scale,
            1, // pos — causal: attends keys 0..=1
            0, // mask_type: causal
            0, // window
            theta,
            &*be.rope_freq_table(theta, qk_rope).unwrap(),
            cap_rows as u32, // cache_cap_rows — ring capacity > kv_len
            0,               // canvas_lo — unused by the causal mask
            None,            // freq_factors — no YaRN divisors in the reference test
            None,            // key_bias — deepseek2 attends every causally-eligible key
        );
        rec.finish().unwrap();
        let mut bytes = vec![0u8; rows * nh * vhd * 4];
        be.download(bo.as_ref(), &mut bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&bytes);
        // CPU reference: absorb → rope → SDPA → wv_b (see seam_op_parity.rs mla_parity).
        let mut want = vec![0f32; rows * nh * vhd];
        for t in 0..rows {
            let abs_pos = 1u32; // pos = 1
            for h in 0..nh {
                let q_off = (t * nh + h) * q_head_dim;
                let mut q_full = vec![0f32; key_len];
                for j in 0..kv_lora {
                    let mut acc = 0.0f32;
                    for i in 0..qk_nope {
                        acc += wk[h * s + i + j * qk_nope] * qi[q_off + i];
                    }
                    q_full[j] = acc;
                }
                for p in 0..qk_rope / 2 {
                    let ang = abs_pos as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                    let (i0, i1) = (2 * p, 2 * p + 1);
                    let (a, b) = (qi[q_off + qk_nope + i0], qi[q_off + qk_nope + i1]);
                    q_full[kv_lora + i0] = a * ang.cos() - b * ang.sin();
                    q_full[kv_lora + i1] = a * ang.sin() + b * ang.cos();
                }
                let mut vacc = vec![0f32; kv_lora];
                let mut sumw = 0.0f32;
                // Two-pass with the true lmax (max over attended keys) for exact parity.
                let lo = 0usize;
                let hi = (abs_pos as usize + 1).min(kv_len);
                let mut lmax = f32::NEG_INFINITY;
                let mut scores = Vec::new();
                for j in lo..hi {
                    let mut d = 0.0f32;
                    for di in 0..key_len {
                        d += q_full[di] * ki[j * key_len + di];
                    }
                    d *= scale;
                    lmax = lmax.max(d);
                    scores.push(d);
                }
                for (jj, &d) in scores.iter().enumerate() {
                    let p = (d - lmax).exp();
                    sumw += p;
                    for di in 0..kv_lora {
                        vacc[di] += p * ki[(lo + jj) * key_len + di];
                    }
                }
                let inv = 1.0 / sumw.max(1e-20);
                for d in 0..vhd {
                    let mut acc = 0.0f32;
                    for i in 0..kv_lora {
                        acc += vacc[i] * inv * wv[h * kv_lora * vhd + i + d * kv_lora];
                    }
                    want[t * nh * vhd + h * vhd + d] = acc;
                }
            }
        }
        let err = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, infr_testkit::nan_max);
        let tier = if sg { "mla_sg" } else { "mla" };
        println!("mla vulkan {tier} max_err={err:e}");
        assert!(err < 1e-4, "MLA vulkan {tier} diverges: max_err={err:e}");
    }

    /// One `mla_ring_and_mask_matches_cpu_reference` case.
    struct MlaCase {
        name: &'static str,
        rows: usize,
        pos: u32,
        kv_len: usize,
        /// Ring row capacity. `cap < kv_len` is a genuinely WRAPPED cache, so `mla.comp`'s
        /// `(lo + jj) % cap` has to fold rather than being the identity it is at `cap >= kv_len`.
        cap: usize,
        /// 0 = causal, 1 = sliding window, 2 = canvas (see `mla.comp`'s `pc.mask_type`).
        mask_type: u32,
        window: u32,
        /// `AttnMask::Canvas { lo }`'s lower bound — read on `mask_type == 2` only.
        canvas_lo: u32,
    }

    /// `mla.comp` over the axes `mla_matches_cpu_reference` never moves: a WRAPPED ring cache
    /// (`cache_cap_rows < kv_len`), `mask_type` 1 (sliding window) and 2 (canvas), and a `pos`
    /// past the first — the gap recorded as `docs/backlog.md` B46's second bullet.
    ///
    /// The cache is filled by an explicit ring WRITER (absolute position `j` → row `j % cap`,
    /// ascending), and the reference below reads keys by ABSOLUTE POSITION, never computing a row
    /// index. Kernel and reference therefore agree only if the kernel's `(lo + jj) % cap` resolves
    /// to the row the writer used — which is what makes the wrapped cases informative rather than
    /// a restatement of the shader's own expression.
    ///
    /// Dims are tiny (and mirror `infr-llama`'s `mla_mask_ring_parity` case for case) so a failure
    /// is hand-checkable; `mla_matches_cpu_reference` above keeps the DeepSeek-sized dispatch that
    /// guards the shared-memory/lane layout.
    ///
    /// Run against BOTH tiers, for the reason `mla_matches_cpu_reference` gives.
    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn mla_ring_and_mask_matches_cpu_reference() {
        for sg in [true, false] {
            mla_ring_and_mask_matches_cpu_reference_at(sg);
        }
    }

    fn mla_ring_and_mask_matches_cpu_reference_at(sg: bool) {
        let be = be_with(|c| {
            c.tune
                .pin("mla.sg_enabled", if sg { "true" } else { "false" })
        });
        // key_len = kv_lora + qk_rope must be EVEN: `kread` addresses the f16 cache as u32-packed
        // PAIRS, so an odd row width would put a row's last element in a half-word past the end of
        // the allocation.
        let (nh, kv_lora, qk_nope, qk_rope, vhd) = (2usize, 4usize, 2usize, 2usize, 2usize);
        let key_len = kv_lora + qk_rope; // 6
        let q_head_dim = qk_nope + qk_rope; // 4
        let scale = 1.0 / (q_head_dim as f32).sqrt();
        let theta = 10000.0f32;
        // One-hot wk_b/wv_b in the READ convention the shader uses (`i` / `a` the FAST dim).
        let mut wk: Vec<f32> = vec![0f32; nh * kv_lora * qk_nope];
        let mut wv: Vec<f32> = vec![0f32; nh * kv_lora * vhd];
        for h in 0..nh {
            for i in 0..qk_nope {
                wk[h * kv_lora * qk_nope + i + ((h + i) % kv_lora) * qk_nope] = 1.0;
            }
            for o in 0..vhd {
                wv[h * kv_lora * vhd + (h + o) % kv_lora + o * kv_lora] = 1.0;
            }
        }
        // One distinct key per absolute position. Values are 1/16ths, so the f16 cache round-trip
        // is EXACT and the tolerance is measuring the kernel, not the cast. They are also all
        // O(1), which keeps the softmax SOFT — under the near-one-hot softmax that large values
        // give, the output is just the winning key's V and adding or dropping a LOSING key (what
        // an off-by-one in `lo`/`hi` does) would leave the output unchanged.
        let key_at = |j: usize| -> Vec<f32> {
            (0..key_len)
                .map(|d| ((j * 7 + d * 3) % 13) as f32 / 16.0 + 0.125)
                .collect()
        };
        let q_at = |i: usize| ((i * 5 + 3) % 11) as f32 / 8.0 - 0.5;
        // Which ABSOLUTE positions a query at `abs` may attend to — stated from what each mask
        // MEANS, not from the shader's expression for it.
        let attends = |c: &MlaCase, abs: usize| {
            match c.mask_type {
                // Every earlier position plus its own.
                0 => 0..(abs + 1).min(c.kv_len),
                // The `window` most recent positions, its own included.
                1 => (abs + 1).saturating_sub(c.window as usize)..(abs + 1).min(c.kv_len),
                // One fixed span for EVERY row — `abs` is not consulted at all.
                _ => c.canvas_lo as usize..c.kv_len,
            }
        };

        let cases = [
            MlaCase {
                name: "causal pos=0, no wrap",
                rows: 2,
                pos: 0,
                kv_len: 2,
                cap: 2,
                mask_type: 0,
                window: 0,
                canvas_lo: 0,
            },
            MlaCase {
                name: "causal pos=3, no wrap",
                rows: 2,
                pos: 3,
                kv_len: 5,
                cap: 8,
                mask_type: 0,
                window: 0,
                canvas_lo: 0,
            },
            MlaCase {
                name: "sliding window w=3, pos=3, no wrap",
                rows: 2,
                pos: 3,
                kv_len: 5,
                cap: 8,
                mask_type: 1,
                window: 3,
                canvas_lo: 0,
            },
            // cap=5 over 14 positions is two full laps plus four rows, and the abs=12 row attends
            // 9..13 → rows 4,0,1,2: `lo` and `hi-1` land on OPPOSITE sides of the wrap boundary,
            // which a single lap starting at row 0 would not have caught.
            MlaCase {
                name: "sliding window w=4, wrapped ring (lo/hi straddle)",
                rows: 2,
                pos: 12,
                kv_len: 14,
                cap: 5,
                mask_type: 1,
                window: 4,
                canvas_lo: 0,
            },
            MlaCase {
                name: "sliding window w=cap=5, wrapped ring",
                rows: 1,
                pos: 13,
                kv_len: 14,
                cap: 5,
                mask_type: 1,
                window: 5,
                canvas_lo: 0,
            },
            MlaCase {
                name: "canvas lo=0, pos=3",
                rows: 2,
                pos: 3,
                kv_len: 5,
                cap: 8,
                mask_type: 2,
                window: 0,
                canvas_lo: 0,
            },
            // Canvas ignores `abs` entirely: both rows attend 2..5 even though their causal bounds
            // differ, and `pos` still moves the internal q_pe rope. `lo = 0` cannot see the
            // `pc.canvas_lo` field at all — the hardcoded `lo = 0u` this replaces passed that case.
            MlaCase {
                name: "canvas lo=2, pos=3",
                rows: 2,
                pos: 3,
                kv_len: 5,
                cap: 8,
                mask_type: 2,
                window: 0,
                canvas_lo: 2,
            },
            // A bounded canvas span over a WRAPPED ring: 9..14 is five positions in a cap=5 ring,
            // rows 4,0,1,2,3 — `lo` and `hi-1` on opposite sides of the wrap boundary. This is the
            // only span shape well defined over a wrap (B46: a causal query would attend rows the
            // ring has already overwritten).
            MlaCase {
                name: "canvas lo=9, wrapped ring (straddles)",
                rows: 1,
                pos: 13,
                kv_len: 14,
                cap: 5,
                mask_type: 2,
                window: 0,
                canvas_lo: 9,
            },
        ];

        for c in cases {
            // Ring writer: absolute position j lands in row j % cap, ascending.
            let keys: Vec<Vec<f32>> = (0..c.kv_len).map(key_at).collect();
            let mut cache = vec![0f32; c.cap * key_len];
            for (j, k) in keys.iter().enumerate() {
                cache[(j % c.cap) * key_len..][..key_len].copy_from_slice(k);
            }
            // A ring holds only the last `cap` positions. If an attended position's row was reused
            // by a LATER one, the cache no longer holds the key the reference expects and the case
            // is asking a question with no answer — catch that here, not as a mystery max_err.
            for ti in 0..c.rows {
                let abs = c.pos as usize + ti;
                for j in attends(&c, abs) {
                    let last = (0..c.kv_len)
                        .rfind(|p| p % c.cap == j % c.cap)
                        .expect("attended position is inside 0..kv_len");
                    assert_eq!(
                        last, j,
                        "{}: attended position {j} was overwritten by {last} in the ring — the \
                         case attends a wider span than cap={} holds",
                        c.name, c.cap
                    );
                }
            }
            let qi: Vec<f32> = (0..c.rows * nh * q_head_dim).map(q_at).collect();

            let bq = upf32(&be, &qi);
            let bwk = upf32(&be, &wk);
            let bwv = upf32(&be, &wv);
            let ksrc = upf16(&be, &cache);
            let bk = be.alloc(c.cap * key_len * 2, BufferUsage::KvCache).unwrap();
            let bo = be
                .alloc(c.rows * nh * vhd * 4, BufferUsage::Readback)
                .unwrap();
            let rec = be.recorder().unwrap();
            // Write the cache through `rec.copy` inside the SAME recorder as the mla, reproducing
            // the real graph's store→read hazard sequence (as `mla_matches_cpu_reference` does).
            rec.copy(ksrc.as_ref(), 0, bk.as_ref(), 0, c.cap * key_len * 2);
            rec.mla(
                bq.as_ref(),
                bk.as_ref(),
                bwk.as_ref(),
                bwv.as_ref(),
                bo.as_ref(),
                c.rows as u32,
                c.kv_len as u32,
                nh as u32,
                q_head_dim as u32,
                kv_lora as u32,
                qk_nope as u32,
                qk_rope as u32,
                vhd as u32,
                scale,
                c.pos,
                c.mask_type,
                c.window,
                theta,
                &*be.rope_freq_table(theta, qk_rope).unwrap(),
                c.cap as u32,
                c.canvas_lo,
                None,
                None,
            );
            rec.finish().unwrap();
            let mut bytes = vec![0u8; c.rows * nh * vhd * 4];
            be.download(bo.as_ref(), &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);

            // CPU reference: absorb → rope → SDPA over the attended ABSOLUTE positions → wv_b.
            let mut want = vec![0f32; c.rows * nh * vhd];
            for ti in 0..c.rows {
                let abs = c.pos as usize + ti;
                for h in 0..nh {
                    let q_off = (ti * nh + h) * q_head_dim;
                    let mut q_full = vec![0f32; key_len];
                    for (j, qf) in q_full.iter_mut().enumerate().take(kv_lora) {
                        let mut acc = 0.0f32;
                        for i in 0..qk_nope {
                            acc += wk[h * kv_lora * qk_nope + i + j * qk_nope] * qi[q_off + i];
                        }
                        *qf = acc;
                    }
                    for p in 0..qk_rope / 2 {
                        let ang = abs as f32 * theta.powf(-2.0 * p as f32 / qk_rope as f32);
                        let (i0, i1) = (2 * p, 2 * p + 1);
                        let (a, b) = (qi[q_off + qk_nope + i0], qi[q_off + qk_nope + i1]);
                        q_full[kv_lora + i0] = a * ang.cos() - b * ang.sin();
                        q_full[kv_lora + i1] = a * ang.sin() + b * ang.cos();
                    }
                    let span = attends(&c, abs);
                    let sc: Vec<f32> = span
                        .clone()
                        .map(|j| {
                            keys[j].iter().zip(&q_full).map(|(k, q)| k * q).sum::<f32>() * scale
                        })
                        .collect();
                    let lmax = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut vacc = vec![0f32; kv_lora];
                    let mut sumw = 0.0f32;
                    for (j, &d) in span.zip(&sc) {
                        let p = (d - lmax).exp();
                        sumw += p;
                        for (di, v) in vacc.iter_mut().enumerate() {
                            *v += p * keys[j][di];
                        }
                    }
                    let inv = 1.0 / sumw.max(1e-20);
                    for d in 0..vhd {
                        let mut acc = 0.0f32;
                        for i in 0..kv_lora {
                            acc += vacc[i] * inv * wv[h * kv_lora * vhd + i + d * kv_lora];
                        }
                        want[(ti * nh + h) * vhd + d] = acc;
                    }
                }
            }
            let err = got
                .iter()
                .zip(&want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, infr_testkit::nan_max);
            let tier = if sg { "mla_sg" } else { "mla" };
            println!(
                "mla vulkan {tier} {}: max_err={err:e}\n  got ={got:?}\n  want={want:?}",
                c.name
            );
            assert!(
                err < 1e-4,
                "MLA vulkan {tier} {} diverges: max_err={err:e}",
                c.name
            );
        }
    }

    #[test]
    fn gemm_warp_tile_choice_respects_tuning() {
        use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
        let def = fixture_tuning("unknown");

        // Defaults reproduce prior hardcoded thresholds (bm32 <= 24, bm16 <= 16, wide_tile = false).
        assert_eq!(gemm_warp_tile_choice(&def, 16, 4096), (false, true, true));
        assert_eq!(gemm_warp_tile_choice(&def, 24, 4096), (false, true, false));
        assert_eq!(gemm_warp_tile_choice(&def, 25, 4096), (false, false, false));
        assert_eq!(
            gemm_warp_tile_choice(&def, 512, 4096),
            (false, false, false)
        );
        assert!(gemm_warp_use_wide_off(&def, 512, 4096)); // wide_grid = 8 * 16 = 128
        assert!(!gemm_warp_use_wide_off(&def, 512, 2048)); // wide_grid = 8 * 8 = 64

        // Tuning overrides for bm32_max_m / bm16_max_m (0 disables each tier).
        let no_bm16 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.bm16_max_m=0")]);
        assert_eq!(
            gemm_warp_tile_choice(&no_bm16, 8, 4096),
            (false, true, false)
        );
        let no_bm32 = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.bm32_max_m=0")]);
        assert_eq!(
            gemm_warp_tile_choice(&no_bm32, 8, 4096),
            (false, false, false)
        );

        // Tuning overrides for wide_tile and wide_min_grid.
        let wide_on = fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                "gemm_warp.wide_tile=true,gemm_warp.wide_min_grid=64",
            )],
        );
        assert_eq!(
            gemm_warp_tile_choice(&wide_on, 512, 2048),
            (true, false, false)
        );
        assert!(gemm_warp_use_wide_off(&wide_on, 512, 2048));
        assert!(!gemm_warp_use_wide_off(&wide_on, 256, 2048)); // wide_grid = 4 * 8 = 32
        let wide = fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm_warp.wide_tile=true")]);
        assert_eq!(
            gemm_warp_tile_choice(&wide, 512, 4096),
            (true, false, false)
        );
    }

    #[test]
    fn moe_mmq_tile_choice_respects_tuning_overrides() {
        use crate::tuning::tests::{fixture_tuning, fixture_tuning_env};
        use infr_core::DType::{Q4K, Q8_0};
        let def = fixture_tuning("unknown");

        // Defaults: avg_rows <= 24 selects BM=32; small_tile takes wide_bn unconditionally on
        // Q4_K/Q6_K; BM=64 takes wide_bn iff k <= 1024.
        assert_eq!(
            moe_mmq_tile_choice(&def, Q4K, 24, 2048, 256, 8, 8),
            (true, true)
        );
        assert_eq!(
            moe_mmq_tile_choice(&def, Q4K, 25, 2048, 256, 8, 8),
            (false, false)
        );
        assert_eq!(
            moe_mmq_tile_choice(&def, Q4K, 25, 1024, 256, 8, 8),
            (false, true)
        );
        assert_eq!(
            moe_mmq_tile_choice(&def, Q8_0, 24, 1024, 256, 8, 8),
            (true, false)
        );

        // Disabling wide_bn_small_tile keeps BM=32 on BN=64 even at shallow k.
        let no_small_wide = fixture_tuning_env(
            "unknown",
            &[("INFR_TUNE", "moe_mmq.wide_bn_small_tile=false")],
        );
        assert_eq!(
            moe_mmq_tile_choice(&no_small_wide, Q4K, 24, 512, 256, 8, 8),
            (true, false)
        );
        assert_eq!(
            moe_mmq_tile_choice(&no_small_wide, Q4K, 25, 512, 256, 8, 8),
            (false, true)
        );

        // Raising wide_bn_max_k and disabling bm32 (0 disables even when avg_rows == 0).
        let tuned = fixture_tuning_env(
            "unknown",
            &[(
                "INFR_TUNE",
                "moe_mmq.bm32_max_avg_rows=0,moe_mmq.wide_bn_max_k=2048",
            )],
        );
        assert_eq!(
            moe_mmq_tile_choice(&tuned, Q4K, 1, 2048, 256, 64, 2),
            (false, true)
        );
        assert_eq!(
            moe_mmq_tile_choice(&tuned, Q4K, 1, 2049, 256, 64, 2),
            (false, false)
        );
    }
}
