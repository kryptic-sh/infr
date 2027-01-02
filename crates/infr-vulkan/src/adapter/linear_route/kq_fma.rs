//! The fp32 K-quant prefill tile (`native_gemm_kq_fma.comp`): what it covers, its tile and
//! split-K plan.

use super::nc_tier::NcTier;

/// Whether the fp32 K-quant prefill tile can serve a `Linear` of `dt` at
/// `[m, in_f] x [out_f, in_f]ᵀ` on `t`'s device: a dtype it dequantizes, whole k blocks of that
/// format ([`native_gemm_kq_fma_block`](crate::kernels::native_gemm_kq_fma_block)) from a weight
/// base aligned to one, a weight the tiled kernels can address, and a plan whose tile and grid
/// the device can build and dispatch.
pub(super) fn kq_fma_covers(
    t: NcTier<'_>,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    let Some(block) = crate::kernels::native_gemm_kq_fma_block(dt) else {
        return false;
    };
    in_f.is_multiple_of(block)
        && w_off.is_multiple_of(block)
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk)
        && kq_fma_plan_for(t, dt, m, in_f, out_f).is_some()
}

/// [`kq_fma_plan`] against `t`'s device for a `dt` weight, which [`kq_fma_covers`] accepted.
pub(super) fn kq_fma_plan_for(
    t: NcTier<'_>,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<(usize, usize)> {
    kq_fma_plan(
        m,
        in_f,
        out_f,
        t.caps.compute_units.max(1) as usize,
        t.caps.max_shared_memory_bytes,
        t.max_x,
        KqFmaFill::of(t.tuning, dt),
    )
}

/// How full the fp32 K-quant prefill GEMM's grid must be, in workgroups per compute unit:
/// `gemm_kq_fma.wide_fill_per_cu` before the wide tile is taken, `gemm_kq_fma.split_k_per_cu` as
/// the split-K aim ([`kq_fma_plan`]), and the weight format's k block, which every split slice
/// must be a multiple of.
#[derive(Clone, Copy, Debug)]
pub(in crate::adapter) struct KqFmaFill {
    wide_per_cu: usize,
    split_per_cu: usize,
    block: usize,
}

impl KqFmaFill {
    /// `dt`'s fill: a format without a build takes the largest block, which no caller reaches
    /// ([`kq_fma_covers`] has refused it).
    pub(in crate::adapter) fn of(t: &crate::tuning::Tuning, dt: infr_core::DType) -> Self {
        Self {
            wide_per_cu: t.gemm_kq_fma_wide_fill_per_cu,
            split_per_cu: t.gemm_kq_fma_split_k_per_cu,
            block: crate::kernels::native_gemm_kq_fma_block(dt).unwrap_or(256),
        }
    }

    /// The fill for the wide float FMA tile, whose slices are aligned to its own `BK = 32`.
    pub(in crate::adapter) fn fma_wide(t: &crate::tuning::Tuning) -> Self {
        Self {
            wide_per_cu: t.gemm_kq_fma_wide_fill_per_cu,
            split_per_cu: t.gemm_kq_fma_split_k_per_cu,
            block: crate::kernels::KQ_FMA_BK,
        }
    }
}

/// Tile width and k-slice count of the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`) for
/// an `[m, in_f] x [out_f, in_f]ᵀ` product on a device with `cu` compute units, `shared` bytes of
/// `maxComputeSharedMemorySize` and `max_x` of `maxComputeWorkGroupCount[0]`, or `None` when no
/// build fits that device: no tile's shared memory fits, or the grid is wider than `max_x` even at
/// one k slice (the kernel recovers its tile from `gl_WorkGroupID.x` alone, so its grid cannot be
/// split; k slices past the limit are dropped first). The wide tile is taken only when its shared
/// memory fits and it still gives every compute unit `fill.wide_per_cu` workgroups.
pub(in crate::adapter) fn kq_fma_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    cu: usize,
    shared: u32,
    max_x: u32,
    fill: KqFmaFill,
) -> Option<(usize, usize)> {
    use crate::kernels::{KQ_FMA_BM, KQ_FMA_BN, native_gemm_kq_fma_shared_bytes as shared_bytes};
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
    let mut splits = kq_fma_split_plan(m, in_f, out_f, bn, cu, fill.split_per_cu, fill.block);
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
/// at the chosen tile, subject to `in_f % (block * splits) == 0` so every slice stays aligned to
/// the weight format's `block`. A `per_cu` of 0 always gives one slice.
pub(in crate::adapter) fn kq_fma_split_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    bn: usize,
    cu: usize,
    per_cu: usize,
    block: usize,
) -> usize {
    let grid = (m.div_ceil(crate::kernels::KQ_FMA_BM) * (out_f / bn).max(1)).max(1);
    let mut splits = (cu * per_cu)
        .div_ceil(grid)
        .next_power_of_two()
        .clamp(1, KQ_FMA_MAX_SPLITS);
    while splits > 1 && !in_f.is_multiple_of(block * splits) {
        splits /= 2;
    }
    splits
}

/// [`fma_wide_plan`] against `t`'s device.
pub(super) fn fma_wide_plan_for(
    t: NcTier<'_>,
    m: usize,
    in_f: usize,
    out_f: usize,
) -> Option<(usize, usize)> {
    fma_wide_plan(
        m,
        in_f,
        out_f,
        t.caps.compute_units.max(1) as usize,
        t.caps.max_shared_memory_bytes,
        t.max_x,
        KqFmaFill::fma_wide(t.tuning),
    )
}

/// Tile width and k-slice count of the wide float FMA prefill GEMM (`native_gemm_fma.comp`
/// `-DWIDE`) for an `[m, in_f] x [out_f, in_f]ᵀ` product on a device with `cu` compute units,
/// `shared` bytes of `maxComputeSharedMemorySize` and `max_x` of `maxComputeWorkGroupCount[0]`,
/// or `None` when no build fits that device. Mirrors [`kq_fma_plan`], with k slices kept to
/// `fill.block` (the wide tile's [`KQ_FMA_BK`]) instead of the width's own format block.
pub(in crate::adapter) fn fma_wide_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    cu: usize,
    shared: u32,
    max_x: u32,
    fill: KqFmaFill,
) -> Option<(usize, usize)> {
    use crate::kernels::{
        FMA_WIDE_BM, FMA_WIDE_BN, native_gemm_fma_wide_shared_bytes as shared_bytes,
    };
    let [narrow, wide] = FMA_WIDE_BN;
    let bn = if shared_bytes(wide) <= shared
        && out_f.is_multiple_of(wide)
        && m.div_ceil(FMA_WIDE_BM) * (out_f / wide) >= cu * fill.wide_per_cu
    {
        wide
    } else if shared_bytes(narrow) <= shared && out_f.is_multiple_of(narrow) {
        narrow
    } else {
        return None;
    };
    let mut splits = fma_wide_split_plan(m, in_f, out_f, bn, cu, fill.split_per_cu, fill.block);
    while splits > 1 && crate::recorder::fma_wide_grid_x(m, out_f, bn, splits, max_x).is_err() {
        splits /= 2;
    }
    crate::recorder::fma_wide_grid_x(m, out_f, bn, splits, max_x).ok()?;
    Some((bn, splits))
}

/// Split-K count for the wide float FMA prefill GEMM (`native_gemm_fma.comp` `-DWIDE`): enough
/// k slices (at most [`KQ_FMA_MAX_SPLITS`]) to give each of the device's compute units `per_cu`
/// workgroups at the chosen tile, subject to `in_f % (block * splits) == 0` so every slice stays
/// aligned to `block` (the fill's format block). A `per_cu` of 0 always gives one slice.
pub(in crate::adapter) fn fma_wide_split_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    bn: usize,
    cu: usize,
    per_cu: usize,
    block: usize,
) -> usize {
    let grid = (m.div_ceil(crate::kernels::FMA_WIDE_BM) * (out_f / bn).max(1)).max(1);
    let mut splits = (cu * per_cu)
        .div_ceil(grid)
        .next_power_of_two()
        .clamp(1, KQ_FMA_MAX_SPLITS);
    while splits > 1 && !in_f.is_multiple_of(block * splits) {
        splits /= 2;
    }
    splits
}

#[cfg(test)]
mod kq_fma_gate_tests {
    use super::*;
    use infr_core::DType;

    /// The formats the fp32 quantized-weight tile has a build for, with the k block each one's
    /// inner width and weight offset must be multiples of.
    const BLOCKS: [(DType, usize); 14] = [
        (DType::Q4K, 256),
        (DType::Q5K, 256),
        (DType::Q6K, 256),
        (DType::Q3K, 256),
        (DType::Q2K, 256),
        (DType::Iq4Xs, 256),
        (DType::Q4_0, 32),
        (DType::Q5_0, 32),
        (DType::Q8_0, 32),
        (DType::Q4_1, 32),
        (DType::Q5_1, 32),
        (DType::Iq4Nl, 32),
        (DType::Q2_0, 64),
        (DType::Pq2_0, 128),
    ];

    fn covers(dt: DType, in_f: usize, w_off: usize) -> bool {
        let caps = infr_core::backend::Capabilities {
            compute_units: 16,
            max_shared_memory_bytes: 64 * 1024,
            ..Default::default()
        };
        let vk = infr_core::config::VulkanCfg::default();
        let tuning = crate::tuning::tests::fixture_tuning("unknown");
        let t = NcTier {
            caps: &caps,
            vk: &vk,
            tuning: &tuning,
            max_x: crate::recorder::Recorder::MAX_GROUP_COUNT_X,
            demote_int8_mrow: false,
        };
        kq_fma_covers(t, dt, 12, in_f, 128, w_off)
    }

    /// Every width and offset in steps of 16 elements across several 256-element blocks, the
    /// widths of the models that need the 32-element rule (gemma-3's 1152, Qwen2.5's 896) among
    /// them: the gate takes exactly the multiples of the format's block.
    #[test]
    fn the_gate_takes_exactly_multiples_of_the_format_block() {
        for (dt, block) in BLOCKS {
            for step in 1..=80usize {
                let v = step * 16;
                assert_eq!(covers(dt, v, 0), v % block == 0, "{dt:?} in_f={v}");
                assert_eq!(covers(dt, 4 * 256, v), v % block == 0, "{dt:?} w_off={v}");
            }
        }
        for dt in [
            DType::Mxfp4,
            DType::Q1_0,
            DType::Iq2S,
            DType::Iq3S,
            DType::F32,
        ] {
            assert!(!covers(dt, 4 * 256, 0), "{dt:?} has no build");
        }
    }

    /// Split slices are whole blocks of the format: a 32-element format splits a width no
    /// multiple of 256 covers, and backs off where a slice would cut a block.
    #[test]
    fn split_slices_are_whole_format_blocks() {
        // 896 = 28 blocks of 32: four slices of 224, but not eight of 112.
        assert_eq!(kq_fma_split_plan(2, 896, 128, 64, 36, 8, 32), 4);
        // 1152 = 36 blocks of 32: four slices of 288.
        assert_eq!(kq_fma_split_plan(2, 1152, 128, 64, 36, 8, 32), 4);
        assert_eq!(kq_fma_split_plan(2, 96, 128, 64, 36, 8, 32), 1);
        assert_eq!(kq_fma_split_plan(2, 896, 128, 64, 36, 8, 256), 1);
    }
}
