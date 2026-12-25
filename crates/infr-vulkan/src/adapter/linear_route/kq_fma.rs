//! The fp32 K-quant prefill tile (`native_gemm_kq_fma.comp`): what it covers, its tile and
//! split-K plan.

use super::nc_tier::NcTier;

/// Whether the fp32 K-quant prefill tile can serve a `Linear` of `dt` at
/// `[m, in_f] x [out_f, in_f]ᵀ` on `t`'s device: a dtype it dequantizes, whole 256-element k blocks
/// from an aligned weight base, a weight the tiled kernels can address, and a plan whose tile and
/// grid the device can build and dispatch.
pub(super) fn kq_fma_covers(
    t: NcTier<'_>,
    dt: infr_core::DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> bool {
    crate::kernels::native_gemm_kq_fma_supported(dt)
        && in_f.is_multiple_of(256)
        && w_off.is_multiple_of(256)
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk)
        && kq_fma_plan_for(t, m, in_f, out_f).is_some()
}

/// [`kq_fma_plan`] against `t`'s device.
pub(super) fn kq_fma_plan_for(
    t: NcTier<'_>,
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
        KqFmaFill::of(t.tuning),
    )
}

/// How full the fp32 K-quant prefill GEMM's grid must be, in workgroups per compute unit:
/// `gemm_kq_fma.wide_fill_per_cu` before the wide tile is taken, `gemm_kq_fma.split_k_per_cu` as
/// the split-K aim ([`kq_fma_plan`]).
#[derive(Clone, Copy, Debug)]
pub(in crate::adapter) struct KqFmaFill {
    wide_per_cu: usize,
    split_per_cu: usize,
}

impl KqFmaFill {
    pub(in crate::adapter) fn of(t: &crate::tuning::Tuning) -> Self {
        Self {
            wide_per_cu: t.gemm_kq_fma_wide_fill_per_cu,
            split_per_cu: t.gemm_kq_fma_split_k_per_cu,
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
pub(in crate::adapter) fn kq_fma_split_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    bn: usize,
    cu: usize,
    per_cu: usize,
) -> usize {
    let grid = (m.div_ceil(crate::kernels::KQ_FMA_BM) * (out_f / bn).max(1)).max(1);
    let mut splits = (cu * per_cu)
        .div_ceil(grid)
        .next_power_of_two()
        .clamp(1, KQ_FMA_MAX_SPLITS);
    while splits > 1 && !in_f.is_multiple_of(256 * splits) {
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
        KqFmaFill::of(t.tuning),
    )
}

/// Tile width and k-slice count of the wide float FMA prefill GEMM (`native_gemm_fma.comp`
/// `-DWIDE`) for an `[m, in_f] x [out_f, in_f]ᵀ` product on a device with `cu` compute units,
/// `shared` bytes of `maxComputeSharedMemorySize` and `max_x` of `maxComputeWorkGroupCount[0]`,
/// or `None` when no build fits that device. Mirrors [`kq_fma_plan`] with 32-element K-slice
/// alignment instead of 256-element K-quant superblock alignment.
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
    let mut splits = fma_wide_split_plan(m, in_f, out_f, bn, cu, fill.split_per_cu);
    while splits > 1 && crate::recorder::fma_wide_grid_x(m, out_f, bn, splits, max_x).is_err() {
        splits /= 2;
    }
    crate::recorder::fma_wide_grid_x(m, out_f, bn, splits, max_x).ok()?;
    Some((bn, splits))
}

/// Split-K count for the wide float FMA prefill GEMM (`native_gemm_fma.comp` `-DWIDE`): enough
/// k slices (at most [`KQ_FMA_MAX_SPLITS`]) to give each of the device's compute units `per_cu`
/// workgroups at the chosen tile, subject to `in_f % (32 * splits) == 0` so every slice stays
/// `BK=32` aligned. A `per_cu` of 0 always gives one slice.
pub(in crate::adapter) fn fma_wide_split_plan(
    m: usize,
    in_f: usize,
    out_f: usize,
    bn: usize,
    cu: usize,
    per_cu: usize,
) -> usize {
    let grid = (m.div_ceil(crate::kernels::FMA_WIDE_BM) * (out_f / bn).max(1)).max(1);
    let mut splits = (cu * per_cu)
        .div_ceil(grid)
        .next_power_of_two()
        .clamp(1, KQ_FMA_MAX_SPLITS);
    while splits > 1 && !in_f.is_multiple_of(32 * splits) {
        splits /= 2;
    }
    splits
}
