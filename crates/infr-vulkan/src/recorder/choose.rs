//! The recorder's kernel choosers: the free functions that turn a tuning set, a dtype and a shape
//! into the kernel build, tile or row count a dispatch takes. They read the tuning and record
//! nothing.

use super::*;
use crate::precision::Int8Reading;
use infr_core::emulate::order::{Int8Order, Lanes, ReduceOrder, Term};

/// `matmul_mmq_experts`' BM=64 → BM=32 row-tile and BN=64 → BN=128 column-tile selection,
/// governed by `moe_mmq.{bm32_max_avg_rows, wide_bn_max_k, wide_bn_small_tile}` (defaults 24,
/// 1024, true). Returns `(small_tile, wide_bn)`.
pub(super) fn moe_mmq_tile_choice(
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

/// Whether `matmul_native_off` takes the wide BN=256 warp tile instead of narrow BN=128,
/// governed by `gemm_warp.wide_min_grid` (default 128).
pub(super) fn gemm_warp_use_wide_off(t: &crate::tuning::Tuning, m: usize, n: usize) -> bool {
    let wide_grid = m.div_ceil(64) * (n / 256).max(1);
    n.is_multiple_of(256) && wide_grid >= t.gemm_warp_wide_min_grid
}

/// Dense warp-GEMM (`matmul_native_f16a` / `matmul_native_f32a`) tile selection, governed by
/// `gemm_warp.{wide_tile, wide_min_grid, bm32_max_m, bm16_max_m}` (a `max_m` of 0 turns its tier
/// off). Returns `(use_wide, small_bm, bm16)`.
pub(super) fn gemm_warp_tile_choice(
    t: &crate::tuning::Tuning,
    m: usize,
    n: usize,
) -> (bool, bool, bool) {
    let wide_grid = m.div_ceil(64) * (n / 256).max(1);
    let use_wide =
        n.is_multiple_of(256) && wide_grid >= t.gemm_warp_wide_min_grid && t.gemm_warp_wide_tile;
    let small_bm = !use_wide && t.gemm_warp_bm32_max_m > 0 && m <= t.gemm_warp_bm32_max_m;
    let bm16 = small_bm && t.gemm_warp_bm16_max_m > 0 && m <= t.gemm_warp_bm16_max_m;
    (use_wide, small_bm, bm16)
}

/// Rows-per-workgroup for the multi-output-row decode GEMV, or `None` to keep the RM=1 path.
/// The RM variant packs RM output rows into one workgroup (RM× the in-flight weight streams per
/// wave) to feed enough MLP at low `out_f`, where the RM=1 grid (out_f workgroups) is too shallow
/// to hide DRAM latency — the big GEMVs (lm_head/gate+up, out_f ≥ ~16k) already saturate on RM=1
/// so they stay there. Only Q4_K/Q6_K have RM builds
/// ([`crate::kernels::native_rm_streamed_build_spv`]). Tunable for A/B through the `gemv_rm.*`
/// tuning parameters (`gemv_rm.enabled = false` forces the RM=1 path, `gemv_rm.rows` = 2|4 the
/// factor, `gemv_rm.min_out`/`max_out` the out_f gate).
///
/// `t` is the backend's resolved tuning set, borrowed — a field read per GEMV, never a lookup.
pub(super) fn native_rm_choice(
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

/// NUM_ROWS for the reassociation-tolerant subgroup decode GEMV (`native_gemv_sg.comp`), or
/// `None` to keep the bit-identical tree/RM path. The subgroup form (one subgroup of
/// `gemv_sg.width` lanes per workgroup, subgroupAdd, NR output rows) keeps `gemv_sg.width`×NR
/// weight-load requests in flight per workgroup — the extra MLP that the shallow low-out_f
/// projection grid (q/k/v/o/down) needs to saturate DRAM. It REORDERS the accumulation (not
/// bit-identical), so it is gated to the latency-starved projection BAND ONLY: the big lm_head
/// / gate+up GEMVs (out_f ≥ ~16k) already saturate on the tree kernel and subgroupAdd measured
/// a ~20% occupancy regression there. Q6_K ONLY (see below) — no Q4_K SG build exists. Tuning:
/// `gemv_sg.enabled = false` forces the tree/RM path; `gemv_sg.rows`=2|4|8 sets NR;
/// `gemv_sg.min_out`/`max_out` set the band.
pub(super) fn native_sg_choice(
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    t: &crate::tuning::Tuning,
) -> Option<u32> {
    use infr_core::DType::*;
    // Q6_K ONLY: the heavier Q6_K decode (210-byte super-blocks, more unpack ALU) is where the
    // subgroup form with subgroupAdd's lower register/barrier overhead nets out. SG regressed
    // against the tree/RM kernel on Q4_K; it has not been measured against the `gemv.variant`
    // builds (no Q4_K SG build ships, though the shader takes any `FMT_*`). Q6_K also loses
    // below out_f≈2048 (attn_v, out_f=1024: grid too shallow) and above the band (lm_head,
    // out_f=151936: already peak on the tree kernel + subgroupAdd occupancy regression) — so the
    // band is the out_f≈4096 Q6_K projections (ffn_down / o). Default NR=2 (best at every winning
    // shape).
    if !matches!(dtype, Q6K) || !t.gemv_sg_enabled {
        return None;
    }
    // The lanes stride 32-elem sub-blocks; in_f must be a multiple of 32 (all projections are).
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
pub(super) fn native_id_sg_choice(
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
///
/// The kernels read the expert's words from that address as `uint`s, so the byte stride must be a
/// multiple of 4: an odd count of a 34- or 210-byte block is not, and misaligns every odd expert's
/// reads (a GPU fault). The kernels also count elements inside an expert, and take the byte stride
/// itself, as `u32`, so both must fit one. All are hard `assert!`s: the failure is a release
/// build's.
#[track_caller]
pub(super) fn expert_stride_bytes(dtype: infr_core::DType, stride: usize) -> u32 {
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    assert!(
        stride.is_multiple_of(block_elems),
        "expert stride {stride} is not a whole number of {dtype:?} blocks ({block_elems} elems/block)"
    );
    assert!(
        u32::try_from(stride).is_ok(),
        "expert stride {stride} of {dtype:?} is past the u32 element offsets inside an expert"
    );
    let bytes = (stride / block_elems) * block_bytes;
    assert!(
        bytes.is_multiple_of(4),
        "expert stride {stride} of {dtype:?} is {bytes} bytes, not a multiple of 4: the kernels \
         read an expert's weights as 4-byte words"
    );
    // `arena + uint64_t(ids[slot]) * uint64_t(stride)` is 64-bit, but the stride itself is a u32
    // push constant: a wider one would truncate into a wrong but plausible pointer.
    assert!(
        u32::try_from(bytes).is_ok(),
        "per-expert byte stride {bytes} ({dtype:?}) exceeds the u32 addressing unit (4 GiB)"
    );
    bytes as u32
}

/// The precision a 1-warp K-quant GEMV declares for its activation format: the f32 activations
/// as they are, or quant_q8's plain int8 codes.
pub(super) fn kq_warp_math(act: crate::kernels::KqWarpAct) -> Precision {
    match act {
        crate::kernels::KqWarpAct::F32 => om::F32_LINEAR,
        crate::kernels::KqWarpAct::ExpInt8 => om::int8(Q8_PLAIN),
    }
}

/// A batched-MoE expert-GEMM kernel variant: `(kernel name, SPIR-V)`.
pub(super) type MmqKern = (&'static str, &'static [u32]);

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
pub(super) struct MoeMmqDesc {
    /// Resident (`_xp`) STORAGE_BUFFER binding count; the paged (`_xpg`) build adds one for the LUT.
    pub(super) resident_nb: usize,
    /// Resident non-wide: `_xp` (big BM=64 tile) / `_xp32` (small BM=32 tile).
    pub(super) xp: MmqKern,
    pub(super) xp32: MmqKern,
    /// Resident wide-BN (`_xp128` big-tile / `_xp32w` small-tile) — Q4_K/Q6_K only, else `None`.
    /// The caller only reads this when `wide_bn`, which it only sets for Q4_K/Q6_K.
    pub(super) xp_wide: Option<(MmqKern, MmqKern)>,
    /// Paged: `_xpg` (big-tile) / `_xpg32` (small-tile).
    pub(super) xpg: MmqKern,
    pub(super) xpg32: MmqKern,
    /// Resident builds reading the outlier quantizer's remainders (`-DACT_HI`, the tuning
    /// parameter `quant_q8.experts_hi`) — Q4_K/Q6_K only, else `None`.
    pub(super) xp_hi: Option<MoeMmqHi>,
}

/// The `-DACT_HI` twins of a resident row's four tiles ([`MoeMmqDesc::xp_hi`]).
pub(super) struct MoeMmqHi {
    pub(super) xp: MmqKern,
    pub(super) xp32: MmqKern,
    pub(super) xp128: MmqKern,
    pub(super) xp32w: MmqKern,
}

/// Whether the batched expert GEMM of `dtype` has a build reading the outlier quantizer's
/// remainders ([`Recorder::matmul_mmq_experts_with`]).
pub(crate) fn moe_mmq_hi_ok(dtype: infr_core::DType) -> bool {
    moe_mmq_desc(dtype).is_some_and(|d| d.xp_hi.is_some())
}

/// The single dtype→kernel table (see [`MoeMmqDesc`]). `None` for any dtype outside the mmq set.
pub(super) fn moe_mmq_desc(dtype: infr_core::DType) -> Option<MoeMmqDesc> {
    use crate::kernels as g;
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

/// Does the int8 dp4a multi-row GEMV take its four-outputs-per-workgroup build (`-DOUTS4`) for
/// activation rows of width `in_f`? A discrete GPU takes it below 2048 wide, where the
/// two-output layout leaves lanes of the workgroup idle; an integrated GPU at every width, where
/// it measured faster at every LFM3-1.7B decode shape on the RDNA2 iGPU (the per-op timings are
/// in the CHANGELOG and `docs/perf/devices/raphael-amdwin-ddr5-6000-64gb.md`, "Int8 decode GEMV
/// for the small k/v projections").
pub(super) fn mmv_o4(vk: &infr_core::config::VulkanCfg, in_f: usize, o4: MmvO4) -> bool {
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
    if rows > MMV_MROW_ROWS {
        if res {
            return None;
        }
        return crate::kernels::native_mmv_mrow_m16_spv(dtype).map(|(n, s)| (n, s, 2));
    }
    let packed_meta = o4.q4k_packed_meta;
    let o4 = mmv_o4(vk, in_f, o4);
    let m4 = rows <= MMV_MROW_M4_ROWS && vk.mmv_m4;
    // Q4_K's OUTS4 builds have a packed-metadata twin: same dots, same lanes, one 16-byte header
    // load instead of the six or eight byte reads of `d`, `dmin` and the sub-block's scale bytes.
    // `mmv_mrow.q4k_packed_meta` A/Bs the pair.
    if o4 && dtype == infr_core::DType::Q4K && packed_meta {
        if let Some((n, s)) = crate::kernels::native_mmv_mrow_q4k_meta_spv(m4, res) {
            return Some((n, s, 4));
        }
    }
    crate::kernels::native_mmv_mrow_variant_spv(dtype, o4, m4, res)
        .map(|(n, s)| (n, s, if o4 { 4 } else { 2 }))
}

/// The kernel's part of the order the build [`mmv_mrow_variant`] picks for `dtype` sums in, `outs`
/// being its outputs per workgroup, and whether its block term takes a weight minimum off. The
/// four-output build sums each output over 16 lanes and the two-output one, the 16-row builds
/// among them, over 64; Q6_K scales its two halves before the accumulate. `None` for the formats
/// not modelled. The precision table states the same orders per stem, read from the shader.
pub(crate) fn mmv_mrow_order(dtype: infr_core::DType, outs: u32) -> Option<(Int8Order, bool)> {
    use infr_core::DType::{Pq2_0, Q2_0, Q4K, Q4_0, Q5_0, Q6K, Q8_0};
    let (term, min) = match dtype {
        Q4_0 | Q5_0 | Q8_0 | Q2_0 | Pq2_0 => (Term::ScaledThenMinusMin, false),
        Q4K => (Term::ScaledThenMinusMin, true),
        Q6K => (Term::HalvesThenScale, false),
        _ => return None,
    };
    let lanes = Lanes::Strided(if outs == 4 { 16 } else { 64 });
    Some((Int8Order { lanes, term }, min))
}

/// What the recorder declares beside the precision of a [`mmv_mrow_variant`] build on a device
/// with `reading`: [`mmv_mrow_order`] with the form the device computes its term in.
pub(crate) fn mmv_mrow_declared(
    reading: &Int8Reading,
    dtype: infr_core::DType,
    outs: u32,
) -> Option<ReduceOrder> {
    let (order, min) = mmv_mrow_order(dtype, outs)?;
    reading.declare(order, min)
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
    crate::kernels::native_mmv_mrow_variant_fuseq_spv(dtype, o4, true, res)
        .map(|(n, s)| (n, s, if o4 { 4 } else { 2 }))
}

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

/// Whether the f16 projection GEMM (`matmul_proj_at`) takes the 8-warp BN=256
/// `native_gemm_warp_f16` over the 64x64 `native_gemm_f16`: an output width of whole 256-column
/// tiles and at least `gemm_proj.warp_min_m` rows.
pub(super) fn gemm_proj_warp(t: &crate::tuning::Tuning, m: usize, n: usize) -> bool {
    m >= t.gemm_proj_warp_min_m && n.is_multiple_of(256)
}

/// The f16 projection GEMM kernel `matmul_proj_at` dispatches for `m` rows over `n` columns: the
/// tile [`gemm_proj_warp`] picks, in its `gemm.coopmat_fresh_acc` twin where that switch is
/// on.
pub(super) fn gemm_proj_kernel(t: &crate::tuning::Tuning, m: usize, n: usize) -> &'static str {
    match (gemm_proj_warp(t, m, n), t.gemm_coopmat_fresh_acc) {
        (true, false) => "native_gemm_warp_f16",
        (true, true) => "native_gemm_warp_f16_fa",
        (false, false) => "native_gemm_f16",
        (false, true) => "native_gemm_f16_fa",
    }
}

/// The flash prefill partial `attention_prefill_flash` dispatches for the plain build `plain`: its
/// `attn_flash.fresh_acc` twin where that switch is on and the build has one, else `plain`.
pub(super) fn flash_kernel(
    t: &crate::tuning::Tuning,
    plain: (&'static str, &'static [u32]),
) -> (&'static str, &'static [u32]) {
    if t.flash_fresh_acc {
        crate::kernels::attn_flash_fresh_acc_spv(plain.0).unwrap_or(plain)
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

/// log2 of the threads per output of the one-row `native_gemv_f32_mo` GEMV: `gemv_f32.mo_tpo_log2`
/// when set, else 64 threads, or 32 when a row is too short to give each thread two vec4s.
pub(super) fn f32_mo_tpo_log2(t: &crate::tuning::Tuning, in_f: usize) -> u32 {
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
pub(super) fn nonfa_qk_warp(t: &crate::tuning::Tuning) -> bool {
    t.nonfa_qk_warp
}

/// The non-flash coopmat attention prefill's P·V build: the 8-warp BN=128 `attn_pv_warp` at a
/// head dim that is a multiple of 128 under `attn_nonfa.pv_warp`, else the 4-warp `attn_pv`,
/// which also takes every other head dim.
pub(super) fn nonfa_pv_warp(t: &crate::tuning::Tuning, hd: u32) -> bool {
    hd.is_multiple_of(128) && t.nonfa_pv_warp
}

/// The build `attention_prefill_flash{,_reg}` routes `intended` to for `n` rows on a device
/// with `shared` bytes of shared memory and `attn_flash.force_bm32` at `force_bm32`, by the
/// recorder's own tile picks ([`flash_bm`], [`flash_reg_br`]). `intended` names the build on
/// a 64 KB device; a `_br64` register-O name is a forced tile and kept.
#[cfg(test)]
pub(crate) fn flash_routed_build(
    intended: &str,
    shared: u32,
    n: usize,
    force_bm32: bool,
) -> String {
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

/// The query-row tile `attention_prefill_flash_reg` takes on a device with `shared` bytes of
/// shared memory: 128 where it fits, else 64 (with no check that 64 fits).
pub(crate) fn flash_reg_br(shared: u32) -> u32 {
    if shared >= flash_reg_tile_shared_bytes(128) {
        128
    } else {
        64
    }
}

#[cfg(test)]
mod expert_stride_tests {
    use super::expert_stride_bytes;
    use infr_core::DType;

    #[test]
    fn a_whole_word_expert_stride_converts_to_bytes() {
        // Two Q8_0 blocks, the fewest whose bytes are a multiple of 4.
        assert_eq!(expert_stride_bytes(DType::Q8_0, 64), 68);
    }

    #[test]
    #[should_panic(expected = "expert stride 32 of Q8_0 is 34 bytes, not a multiple of 4")]
    fn an_expert_stride_off_the_word_grid_is_refused() {
        expert_stride_bytes(DType::Q8_0, 32);
    }

    #[test]
    #[should_panic(expected = "is not a whole number of Q8_0 blocks")]
    fn an_expert_stride_that_splits_a_block_is_refused() {
        expert_stride_bytes(DType::Q8_0, 33);
    }

    #[test]
    #[should_panic(expected = "exceeds the u32 addressing unit")]
    fn an_expert_stride_of_4_gib_is_refused() {
        expert_stride_bytes(DType::F32, 1 << 30);
    }

    #[test]
    #[should_panic(expected = "past the u32 element offsets")]
    fn an_expert_stride_past_u32_elements_is_refused() {
        expert_stride_bytes(DType::Q8_0, 1 << 32);
    }
}
