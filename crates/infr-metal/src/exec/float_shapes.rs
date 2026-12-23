//! Which tiled kernels take a float `Linear`'s shape. Free of Metal types: `tests/policy.rs`
//! includes this file by path. It is not in `policy.rs` because the kernel-name test scans only
//! `exec.rs` and `exec/*.rs`.

use infr_core::config::MetalCfg;
use infr_core::tensor::DType;

/// The weight's native-read dtype, and the row-tiled (`_rt`) and cooperative (`_cmm`) kernels its
/// shape allows. A weight none of them takes goes to a plain kernel, which takes any width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct FloatShapes {
    pub(super) f16_native: bool,
    pub(super) f32_native: bool,
    pub(super) bf16_native: bool,
    pub(super) f16_cmm: bool,
    pub(super) bf16_cmm: bool,
    pub(super) f32_cmm: bool,
    /// The row-tiled kernel, taken where no cooperative one is.
    pub(super) rt: Option<&'static str>,
}

pub(super) fn float_shapes(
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
