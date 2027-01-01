//! The recorder's batched expert GEMM choosers: the tile, the per-expert stride and the
//! dtype to kernel table. They record nothing.

use super::*;

/// The mean rows per active expert the batched expert GEMM tile thresholds compare against:
/// `rows * n_used / n_expert` (integer division; sum(counts) == rows·n_used == n_pairs spread
/// evenly is the EXACT mean, not a bound).
pub(super) fn moe_mmq_avg_rows(rows: usize, n_expert: usize, n_used: usize) -> usize {
    rows.saturating_mul(n_used) / n_expert.max(1)
}

/// Whether the mean rows per active expert is at or below `moe_mmq.bm16_max_avg_rows` (`0`
/// disables the 16-row tile). Callers apply it only for a kernel family that has a 16-row build
/// (`native_gemm_i8cm_kq_xp16_ok` here), since the tile is a row-tile switch only.
pub(super) fn moe_mmq_bm16_ok(
    t: &crate::tuning::Tuning,
    rows: usize,
    n_expert: usize,
    n_used: usize,
) -> bool {
    t.moe_mmq_bm16_max_avg_rows > 0
        && moe_mmq_avg_rows(rows, n_expert, n_used) <= t.moe_mmq_bm16_max_avg_rows
}

/// Whether the mean rows per active expert `avg_rows` selects the `BM=32` batched MoE expert tile
/// over `BM=64`, governed by `moe_mmq.bm32_max_avg_rows` (`0` disables `BM=32`). One rule for
/// both the mmq and the int8 coopmat expert GEMM choosers.
pub(super) fn moe_mmq_small_tile(t: &crate::tuning::Tuning, avg_rows: usize) -> bool {
    t.moe_mmq_bm32_max_avg_rows > 0 && avg_rows <= t.moe_mmq_bm32_max_avg_rows
}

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
    let avg_rows = moe_mmq_avg_rows(rows, n_expert, n_used);
    let small_tile = moe_mmq_small_tile(t, avg_rows);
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

/// Converts an element-space per-expert stride to the per-expert BYTE stride the STREAMED
/// (resident-BDA arena) id-indexed/expert-grid kernels apply on the 64-bit pointer (`w_addr +=
/// uint64_t(ex) * uint64_t(pc.m)` / `arena + uint64_t(ids[slot]) * uint64_t(stride)`) — see
/// `native_gemv_id.comp`'s and the `native_gemm_mmq_*.comp` family's `#elif defined(STREAMED)`
/// docs. `stride_bytes = stride / block_elems * block_bytes`, which is exact for a whole number of
/// the dtype's GGUF blocks.
///
/// The kernels read the expert's words from that address as `uint`s, so the byte stride must be a
/// multiple of 4: an odd count of a 34- or 210-byte block is not, and misaligns every odd expert's
/// reads (a GPU fault). The kernels also count elements inside an expert, and take the byte stride
/// itself, as `u32`, so both must fit one. The stride comes from a graph's dimensions, so one
/// that breaks any of this is an error.
pub(super) fn expert_stride_bytes(dtype: infr_core::DType, stride: usize) -> Result<u32> {
    let (block_elems, block_bytes) = infr_gguf::block_layout(dtype);
    if !stride.is_multiple_of(block_elems) {
        return Err(be(format!(
            "expert stride {stride} is not a whole number of {dtype:?} blocks ({block_elems} elems/block)"
        )));
    }
    if u32::try_from(stride).is_err() {
        return Err(be(format!(
            "expert stride {stride} of {dtype:?} is past the u32 element offsets inside an expert"
        )));
    }
    let bytes = (stride / block_elems) * block_bytes;
    if !bytes.is_multiple_of(4) {
        return Err(be(format!(
            "expert stride {stride} of {dtype:?} is {bytes} bytes, not a multiple of 4: the kernels \
             read an expert's weights as 4-byte words"
        )));
    }
    // `arena + uint64_t(ids[slot]) * uint64_t(stride)` is 64-bit, but the stride itself is a u32
    // push constant: a wider one would truncate into a wrong but plausible pointer.
    u32::try_from(bytes).map_err(|_| {
        be(format!(
            "per-expert byte stride {bytes} ({dtype:?}) exceeds the u32 addressing unit (4 GiB)"
        ))
    })
}

impl Recorder<'_> {
    /// [`expert_stride_bytes`] while recording: `None` fails the recording, and the caller records
    /// no dispatch.
    pub(super) fn expert_stride(&self, dtype: infr_core::DType, stride: usize) -> Option<u32> {
        expert_stride_bytes(dtype, stride)
            .map_err(|e| self.fail(e))
            .ok()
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
/// remainders. `moe_mmq_table_matches_frozen_names` (in `#[cfg(test)]`) freezes, for each dtype,
/// the resident binding count, which slots are filled and each slot's kernel name, and holds each
/// slot's SPIR-V to the built `<name>.spv`.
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
pub fn moe_mmq_hi_ok(dtype: infr_core::DType) -> bool {
    moe_mmq_desc(dtype).is_some_and(|d| d.xp_hi.is_some())
}

/// The single dtype→kernel table (see [`MoeMmqDesc`]). `None` for any dtype outside the mmq set.
///
/// Past 250 lines and left whole: one declarative row a dtype, with no step to cut at.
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
        D::Q1_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: ("native_gemm_mmq_q1_0_xp", g::native_gemm_mmq_q1_0_xp_spv()),
            xp32: (
                "native_gemm_mmq_q1_0_xp32",
                g::native_gemm_mmq_q1_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_q1_0_xpg",
                g::native_gemm_mmq_q1_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_q1_0_xpg32",
                g::native_gemm_mmq_q1_0_xpg32_spv(),
            ),
        },
        D::Pq1_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_pq1_0_xp",
                g::native_gemm_mmq_pq1_0_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_pq1_0_xp32",
                g::native_gemm_mmq_pq1_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_pq1_0_xpg",
                g::native_gemm_mmq_pq1_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_pq1_0_xpg32",
                g::native_gemm_mmq_pq1_0_xpg32_spv(),
            ),
        },
        D::Tq1_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_tq1_0_xp",
                g::native_gemm_mmq_tq1_0_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_tq1_0_xp32",
                g::native_gemm_mmq_tq1_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_tq1_0_xpg",
                g::native_gemm_mmq_tq1_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_tq1_0_xpg32",
                g::native_gemm_mmq_tq1_0_xpg32_spv(),
            ),
        },
        D::Ptq1_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_ptq1_0_xp",
                g::native_gemm_mmq_ptq1_0_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_ptq1_0_xp32",
                g::native_gemm_mmq_ptq1_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_ptq1_0_xpg",
                g::native_gemm_mmq_ptq1_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_ptq1_0_xpg32",
                g::native_gemm_mmq_ptq1_0_xpg32_spv(),
            ),
        },
        D::Tq2_0 => MoeMmqDesc {
            resident_nb: 6,
            xp: (
                "native_gemm_mmq_tq2_0_xp",
                g::native_gemm_mmq_tq2_0_xp_spv(),
            ),
            xp32: (
                "native_gemm_mmq_tq2_0_xp32",
                g::native_gemm_mmq_tq2_0_xp32_spv(),
            ),
            xp_wide: None,
            xp_hi: None,
            xpg: (
                "native_gemm_mmq_tq2_0_xpg",
                g::native_gemm_mmq_tq2_0_xpg_spv(),
            ),
            xpg32: (
                "native_gemm_mmq_tq2_0_xpg32",
                g::native_gemm_mmq_tq2_0_xpg32_spv(),
            ),
        },
        _ => return None,
    };
    Some(d)
}

#[cfg(test)]
mod expert_stride_tests {
    use super::expert_stride_bytes;
    use infr_core::DType;

    fn refusal(dtype: DType, stride: usize) -> String {
        expert_stride_bytes(dtype, stride)
            .expect_err("a stride past a limit")
            .to_string()
    }

    #[test]
    fn a_whole_word_expert_stride_converts_to_bytes() {
        // Two Q8_0 blocks, the fewest whose bytes are a multiple of 4.
        assert_eq!(expert_stride_bytes(DType::Q8_0, 64).ok(), Some(68));
    }

    #[test]
    fn an_expert_stride_off_the_word_grid_is_refused() {
        let e = refusal(DType::Q8_0, 32);
        assert!(
            e.contains("expert stride 32 of Q8_0 is 34 bytes, not a multiple of 4"),
            "{e}"
        );
    }

    #[test]
    fn an_expert_stride_that_splits_a_block_is_refused() {
        let e = refusal(DType::Q8_0, 33);
        assert!(e.contains("is not a whole number of Q8_0 blocks"), "{e}");
    }

    #[test]
    fn an_expert_stride_of_4_gib_is_refused() {
        let e = refusal(DType::F32, 1 << 30);
        assert!(e.contains("exceeds the u32 addressing unit"), "{e}");
    }

    #[test]
    fn an_expert_stride_past_u32_elements_is_refused() {
        let e = refusal(DType::Q8_0, 1 << 32);
        assert!(e.contains("past the u32 element offsets"), "{e}");
    }
}
