//! Which tiled kernels take a float `Linear`'s shape. Free of Metal types: `tests/policy.rs`
//! includes this file by path. It is not in `policy.rs` because the kernel-name test scans only
//! `exec.rs` and `exec/*.rs`.

use infr_core::config::MetalCfg;
use infr_core::tensor::DType;

/// The weight's native-read dtype, and the row-tiled (`_rt`) and cooperative (`_cmm`) kernels its
/// shape allows. A weight none of them takes goes to a plain kernel, which takes any width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloatShapes {
    pub(super) f16_native: bool,
    pub(super) f32_native: bool,
    pub(super) bf16_native: bool,
    pub(super) f16_cmm: bool,
    pub(super) bf16_cmm: bool,
    pub(super) f32_cmm: bool,
    /// The row-tiled kernel, taken where no cooperative one is.
    pub(super) rt: Option<&'static str>,
}

/// Token-parallel multi-row GEMV (`*_mrv`) kernel for a native float weight dtype.
pub fn float_mrv_kern(wdt: DType) -> Option<&'static str> {
    Some(match wdt {
        DType::F16 => "linear_f16_mrv",
        DType::Bf16 => "linear_bf16_mrv",
        DType::F32 => "linear_f32_mrv",
        _ => return None,
    })
}

/// The multi-row GEMV (`*_mrv`) band of the dense `Linear` m-ladder — the SHAPE half of the
/// decision, in the shared [`infr_core::tier`] policy. `m = 2..=8` (one simdgroup per row pair and
/// token, whose weight reads coalesce in the caches, where the cooperative tile is latency-bound on
/// its serial k-loop) at any per-layer width, up to the lm_head ceiling: at
/// `out_f >= 65536` mrv spawns `out_f/2 * m` simdgroups and loses to the cmm GEMM tile. `m == 1`
/// keeps the exact-f32 GEMV (decode's precision contract). Which dtypes have an mrv kernel, and
/// the `INFR_METAL_LMHEAD_MRV` hatch, stay at the `Op::Linear` arm.
pub const MRV_BAND: infr_core::tier::MultiRowBand = infr_core::tier::MultiRowBand {
    min_m: 2,
    max_m: 8,
    narrow_max_m: 8,
    wide_out_f_max: usize::MAX,
    out_f_max: 65535,
};

/// Which kernel route `linear_float` takes for a float `Linear` weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatLinearPath {
    /// Cooperative 32x64 MMA tile (`linear_{f16,bf16,f32}_cmm`) reading the native weight buffer.
    Cmm,
    /// Token-parallel multi-row GEMV (`linear_{f16,bf16,f32}_mrv`) reading the native weight buffer.
    Mrv(&'static str),
    /// Row-tiled kernel (`linear_{f16,bf16,f32}_rt`) reading the native weight buffer.
    Rt(&'static str),
    /// Plain native GEMV (`linear_{f16,bf16,f32}`) reading the native weight buffer.
    Native,
    /// Dequantize to F32 device cache (`weight_buf`) and run `linear_f32` (only when native read is off).
    FallbackF32,
}

/// Choose the dispatch route for a float `Linear` op once `shapes` and the candidate `cmm`
/// pipeline's 128-thread cap check (`cmm_cap_ok`) are known.
pub fn select_float_linear(
    wdt: DType,
    m: usize,
    out_f: usize,
    w_off: u32,
    shapes: &FloatShapes,
    mcfg: &MetalCfg,
    cmm_cap_ok: bool,
) -> FloatLinearPath {
    if (shapes.f16_cmm || shapes.bf16_cmm || shapes.f32_cmm) && cmm_cap_ok {
        return FloatLinearPath::Cmm;
    }
    let any_native = shapes.f16_native || shapes.f32_native || shapes.bf16_native;
    let band = infr_core::tier::MultiRowBand {
        out_f_max: if mcfg.lmhead_mrv {
            usize::MAX
        } else {
            MRV_BAND.out_f_max
        },
        ..MRV_BAND
    };
    let float_mrv = (w_off == 0
        && any_native
        && matches!(
            infr_core::tier::linear_tier(m, out_f, &[band]),
            infr_core::tier::LinearTier::MultiRow { .. }
        ))
    .then(|| float_mrv_kern(wdt))
    .flatten();
    if let Some(mrv_kern) = float_mrv {
        FloatLinearPath::Mrv(mrv_kern)
    } else if let Some(rt_kern) = shapes.rt {
        FloatLinearPath::Rt(rt_kern)
    } else if any_native {
        FloatLinearPath::Native
    } else {
        FloatLinearPath::FallbackF32
    }
}

pub fn float_shapes(
    wdt: DType,
    m: usize,
    in_f: usize,
    out_f: usize,
    mcfg: &MetalCfg,
) -> FloatShapes {
    let f16_native = wdt == DType::F16 && mcfg.f16_native;
    let f32_native = wdt == DType::F32 && mcfg.f32_native;
    let bf16_native = wdt == DType::Bf16 && mcfg.bf16_native;
    // Another width breaks either tile. The row tile steps weight rows by `in_f / 16` whole
    // blocks, so it drops a row's tail and starts every later row at the wrong offset. The
    // cooperative tile takes k two blocks at a time, so it reads past a row into the next one.
    let rt_width = in_f.is_multiple_of(16);
    let cmm_shape = in_f.is_multiple_of(32) && out_f.is_multiple_of(64);
    let f16_rt = f16_native && (2..16).contains(&m) && mcfg.f16_rt && rt_width;
    let bf16_rt = bf16_native && m >= 2 && mcfg.bf16_rt && rt_width;
    let f32_rt = f32_native && (2..16).contains(&m) && mcfg.f32_rt && rt_width;
    let rt = if f16_rt {
        Some("linear_f16_rt")
    } else if bf16_rt {
        Some("linear_bf16_rt")
    } else if f32_rt {
        Some("linear_f32_rt")
    } else {
        None
    };
    FloatShapes {
        f16_native,
        f32_native,
        bf16_native,
        f16_cmm: f16_native && m >= 8 && cmm_shape && mcfg.f16_cmm,
        bf16_cmm: bf16_native && m >= 6 && cmm_shape && mcfg.bf16_cmm,
        f32_cmm: f32_native && m >= 8 && cmm_shape && mcfg.f32_cmm,
        rt,
    }
}

/// Choose `(ksplit, kchunk)` for split-K cooperative F16 GEMM (`linear_f16_cmm_ks` +
/// `cmm_ks_reduce_unscaled`) on deep-K shapes such as DiffusionGemma's `sc_embT`
/// (`[128, 262144] x [262144, 2816]`).
///
/// Returns `Some((ksplit, kchunk))` with `ksplit >= 2`, `kchunk % 32 == 0`,
/// `ksplit * kchunk >= in_f`, and partial scratch `ksplit * m * out_f * 4 <= 32 MiB`, or `None`
/// when the shape should stay on single-pass `linear_f16_cmm`.
pub fn f16_cmm_ksplit(m: usize, in_f: usize, out_f: usize) -> Option<(usize, usize)> {
    const MIN_K: usize = 32_768;
    const MAX_SPLITS: usize = 8;
    const MIN_KCHUNK: usize = 4_096;
    const PARTIAL_MAX_BYTES: usize = 32 * 1024 * 1024;

    if m == 0 || out_f == 0 || in_f < MIN_K || !in_f.is_multiple_of(32) || !out_f.is_multiple_of(64)
    {
        return None;
    }
    let bytes_per_plane = m.checked_mul(out_f)?.checked_mul(4)?;
    let max_by_mem = PARTIAL_MAX_BYTES / bytes_per_plane;
    let max_by_k = in_f / MIN_KCHUNK;
    let ksplit = MAX_SPLITS.min(max_by_k).min(max_by_mem);
    if ksplit < 2 {
        return None;
    }
    let kchunk = (in_f / 32).div_ceil(ksplit) * 32;
    Some((ksplit, kchunk))
}
