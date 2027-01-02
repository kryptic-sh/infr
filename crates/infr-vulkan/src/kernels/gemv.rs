//! The dense dequantising matrix-vector kernels: the one-row and multi-row builds, the
//! subgroup and cooperative-vector ones among them.

use super::*;

/// Kernel-cache NAME of the multi-row native GEMV (m = 2..8 — the spec-decode verify /
/// short-suffix-prefill shape) for `dtype`, or `None` for formats without an mrow build (they keep
/// the tiled GEMM route). Availability + name oracle; the SPIR-V (the sole, arena-addressed weight
/// build) is loaded via [`native_mrow_spv`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mrow_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V table the recorder loads, so the gate cannot name a missing build.
    native_mrow_spv(dtype, false).map(|(name, _)| name)
}

/// Kernel-cache NAME of the wide (`m = 9..=16`, `-DMRV=GEMV_MROW_M16_ROWS`) multi-row native GEMV
/// for `dtype`, or `None` for formats without an `m16` build. Availability + name oracle; the
/// SPIR-V is loaded via [`native_mrow_m16_spv`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mrow_m16_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    native_mrow_m16_spv(dtype, false).map(|(name, _)| name)
}

/// Which `native_gemv_bf16.comp` build variant to dispatch for `DType::Bf16`.
///
/// Precedence when multiple opt-in tuning parameters are enabled:
/// `gemv.bf16_dot` (requires `caps.f16 && caps.bf16 && caps.bf16_dot`) takes precedence over
/// `gemv.subgroup_rotate` (requires `caps.subgroup_rotate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bf16GemvVariant {
    Default,
    Bf16Dot,
    SubgroupRotate,
}

/// Select the `native_gemv_bf16.comp` build variant for the device's capabilities and tuning.
pub fn bf16_gemv_variant(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> Bf16GemvVariant {
    if tuning.gemv_bf16_dot && caps.f16 && caps.bf16 && caps.bf16_dot {
        Bf16GemvVariant::Bf16Dot
    } else if tuning.gemv_subgroup_rotate && caps.subgroup_rotate {
        Bf16GemvVariant::SubgroupRotate
    } else {
        Bf16GemvVariant::Default
    }
}

/// Whether the opt-in `VK_NV_cooperative_vector` F16 decode (`m = 1`) GEMV (`native_f16_coopvec`
/// / `native_f16_coopvec_res`) may dispatch for this device, tuning, shape, and BDA alignment. The
/// device needs `caps.coopvec_f16_f32` (the F16-in / F32-result combination and the memory
/// model), not just the `coopvec` feature bit.
pub fn f16_coopvec_gemv_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    rows: usize,
    in_f: usize,
    out_f: usize,
    arena_addr: u64,
) -> bool {
    caps.f16
        && caps.coopvec_f16_f32
        && tuning.gemv_coopvec
        && rows == 1
        && in_f > 0
        && out_f > 0
        && in_f.is_multiple_of(32)
        && out_f.is_multiple_of(16)
        && arena_addr.is_multiple_of(64)
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_f16_coopvec.comp` (`res = false`) and its
/// `-DUSE_RES` fused-residual twin (`res = true`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_f16_coopvec_spv(res: bool) -> (&'static str, &'static [u32]) {
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            ($name, s)
        }};
    }
    if res {
        v!("native_f16_coopvec_res")
    } else {
        v!("native_f16_coopvec")
    }
}

/// Whether the opt-in `VK_NV_cooperative_vector` quantized (`Q8_0` / `Q4_K`) decode (`m = 1`)
/// GEMV (`native_coopvec_{q8_0,q4k}{,_res}`) may dispatch for this device, tuning, dtype, shape,
/// and BDA alignment.
#[expect(
    clippy::too_many_arguments,
    reason = "pure gate function over caps, tuning, probed combo flag, dtype, and shape"
)]
pub fn quant_coopvec_gemv_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    coopvec_i8_i32: bool,
    dtype: infr_core::DType,
    rows: usize,
    in_f: usize,
    out_f: usize,
    arena_addr: u64,
) -> bool {
    let k_align = match dtype {
        infr_core::DType::Q8_0 => 32,
        infr_core::DType::Q4K => 256,
        _ => return false,
    };
    caps.i8
        && caps.coopvec
        && coopvec_i8_i32
        && tuning.gemv_coopvec
        && rows == 1
        && in_f > 0
        && out_f > 0
        && in_f.is_multiple_of(k_align)
        && out_f.is_multiple_of(16)
        && arena_addr.is_multiple_of(4)
}

/// Whether the opt-in `VK_NV_cooperative_vector` raw INT8 or E4M3 FP8 decode (`m = 1`) GEMV
/// (`native_coopvec_{i8,f8}{,_res}`) may dispatch for this device, tuning, shape, and 64-byte
/// BDA alignment.
#[allow(
    dead_code,
    reason = "opt-in raw INT8/FP8 coopvec GEMV ready for hardware validation; called in unit tests"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "pure gate function over caps, tuning, probed combo flag, format, and shape"
)]
pub fn raw_quant_coopvec_gemv_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    combo_supported: bool,
    is_fp8: bool,
    rows: usize,
    in_f: usize,
    out_f: usize,
    arena_addr: u64,
) -> bool {
    caps.i8
        && (!is_fp8 || caps.f16)
        && caps.coopvec
        && combo_supported
        && tuning.gemv_coopvec
        && rows == 1
        && in_f > 0
        && out_f > 0
        && in_f.is_multiple_of(64)
        && out_f.is_multiple_of(16)
        && arena_addr.is_multiple_of(64)
}

/// Workgroups for the quantized (`Q8_0` / `Q4_K`) coopvec decode GEMV (`local_size_x = 32`,
/// 16 output rows per invocation).
pub fn quant_coopvec_groups(out_f: usize) -> u32 {
    (out_f / 16).div_ceil(32) as u32
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_f16_coopvec.comp` quantized builds
/// (`Q8_0` / `Q4_K`, optional `-DUSE_RES`).
pub fn native_quant_coopvec_spv(
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            ($name, s)
        }};
    }
    use infr_core::DType::{Q4K, Q8_0};
    Some(match (dtype, res) {
        (Q8_0, false) => v!("native_coopvec_q8_0"),
        (Q8_0, true) => v!("native_coopvec_q8_0_res"),
        (Q4K, false) => v!("native_coopvec_q4k"),
        (Q4K, true) => v!("native_coopvec_q4k_res"),
        _ => return None,
    })
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_f16_coopvec.comp -DFMT_INT8`
/// (`res = false`) and its `-DUSE_RES` twin (`res = true`).
#[allow(
    dead_code,
    reason = "opt-in raw INT8 coopvec GEMV ready for hardware validation; called in unit tests"
)]
pub fn native_i8_coopvec_spv(res: bool) -> (&'static str, &'static [u32]) {
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            ($name, s)
        }};
    }
    if res {
        v!("native_coopvec_i8_res")
    } else {
        v!("native_coopvec_i8")
    }
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_f16_coopvec.comp -DFMT_FP8`
/// (`res = false`) and its `-DUSE_RES` twin (`res = true`).
#[allow(
    dead_code,
    reason = "opt-in E4M3 FP8 coopvec GEMV ready for hardware validation; called in unit tests"
)]
pub fn native_f8_coopvec_spv(res: bool) -> (&'static str, &'static [u32]) {
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            ($name, s)
        }};
    }
    if res {
        v!("native_coopvec_f8_res")
    } else {
        v!("native_coopvec_f8")
    }
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_bf16.comp`'s opt-in variants
/// (`Bf16Dot` / `SubgroupRotate`) and default build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_bf16_build_spv(
    variant: Bf16GemvVariant,
    res: bool,
) -> (&'static str, &'static [u32]) {
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            ($name, s)
        }};
    }
    match (variant, res) {
        (Bf16GemvVariant::Default, false) => v!("native_bf16"),
        (Bf16GemvVariant::Default, true) => v!("native_bf16_res"),
        (Bf16GemvVariant::Bf16Dot, false) => v!("native_bf16_dot"),
        (Bf16GemvVariant::Bf16Dot, true) => v!("native_bf16_dot_res"),
        (Bf16GemvVariant::SubgroupRotate, false) => v!("native_bf16_sgrot"),
        (Bf16GemvVariant::SubgroupRotate, true) => v!("native_bf16_sgrot_res"),
    }
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_bf16.comp -DMROW`'s opt-in variants
/// (`Bf16Dot` / `SubgroupRotate`) and default build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mrow_bf16_spv(variant: Bf16GemvVariant) -> (&'static str, &'static [u32]) {
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            ($name, s)
        }};
    }
    match variant {
        Bf16GemvVariant::Default => v!("native_mrow_bf16"),
        Bf16GemvVariant::Bf16Dot => v!("native_mrow_bf16_dot"),
        Bf16GemvVariant::SubgroupRotate => v!("native_mrow_bf16_sgrot"),
    }
}

/// `(name, words)` of the build output `$name`, parsed once.
macro_rules! named_spv {
    ($name:literal) => {{
        static S: OnceLock<Vec<u32>> = OnceLock::new();
        let s = S
            .get_or_init(|| spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"))))
            .as_slice();
        ($name, s)
    }};
}

/// SPIR-V (kernel-cache name + words) for the F16 builds of `native_gemv_bf16.comp`, one-row and
/// fused residual, with `per_wg` output rows per workgroup (`gemv.f16_rows`).
///
/// Kept out of [`native_streamed_build_spv`], which answers "is there a native GEMV for this
/// dtype": the adapter sends float weights to `float_linear` (and fused F16 `Linear+Add` to
/// `fused_add_gemv`), which route `m == 1` with `in_f % 32 == 0` here via `linear_native_at` and
/// `linear_add_native_at`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_f16_build_spv(per_wg: u32, res: bool) -> (&'static str, &'static [u32]) {
    match (per_wg, res) {
        (1, false) => named_spv!("native_f16"),
        (1, true) => named_spv!("native_f16_res"),
        (2, false) => named_spv!("native_f16_rm2"),
        (2, true) => named_spv!("native_f16_rm2_res"),
        (4, false) => named_spv!("native_f16_rm4"),
        (4, true) => named_spv!("native_f16_rm4_res"),
        _ => unreachable!("`gemv.f16_rows` admits only the built widths, not {per_wg}"),
    }
}

/// The multi-row (`-DMROW`, `2 <= m <= 8`) twin of [`native_f16_build_spv`], routed from
/// `float_linear` via `linear_native_mrow_at` and kept out of [`native_mrow_spv`] for the same
/// reason.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mrow_f16_spv(per_wg: u32) -> (&'static str, &'static [u32]) {
    match per_wg {
        1 => named_spv!("native_mrow_f16"),
        2 => named_spv!("native_mrow_f16_rm2"),
        4 => named_spv!("native_mrow_f16_rm4"),
        _ => unreachable!("`gemv.f16_rows` admits only the built widths, not {per_wg}"),
    }
}

/// The wide (`-DMRV=GEMV_MROW_M16_ROWS`, `9 <= m <= 16`) multi-row F16 build of
/// `native_gemv_bf16.comp`, routed from `float_linear` via `linear_native_mrow_at`. Always one
/// output row per workgroup (`NR` undefined): at `MR = 16`, `float acc[16]` and 512 B of LDS
/// already amortize each weight load across 9..=16 activation rows without the register pressure
/// of `NR > 1`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mrow_f16_m16_spv() -> (&'static str, &'static [u32]) {
    named_spv!("native_mrow_f16_m16")
}

/// The dense layer-streaming decode GEMV (kernel-cache name + SPIR-V): reads the weight from a
/// `bufferDeviceAddress` arena pool by 64-bit address (native_weight_addr.glsl) instead of a bound
/// SSBO — the ONLY weight build for this family (the bound-SSBO resident build died with the eager
/// `VulkanBackend::linear_native` / `Recorder::linear_native_{sg,rm,rm_v2}` callers that were its
/// sole consumers). The plain dequant GEMV of `Recorder::linear_native_routed_at`, resident and
/// streamed, and the per-row fallback a breaching weight takes — see
/// [`crate::recorder::Recorder::linear_native_at`] and [`crate::pager::DensePagerSession`].
/// `res`: production dispatches fused-residual GEMVs too (the decode Linear+Add fusion,
/// [`crate::recorder::Recorder::linear_add_native`]), so both arms are load-bearing. `None` for a
/// dtype without a native GEMV build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_streamed_build_spv(
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match (dtype, res) {
        (Q8_0, false) => v!("native_q8_0"),
        (Q8_0, true) => v!("native_q8_0_res"),
        (Bf16, false) => v!("native_bf16"),
        (Bf16, true) => v!("native_bf16_res"),
        (Q4_0, false) => v!("native_q4_0"),
        (Q4_0, true) => v!("native_q4_0_res"),
        (Q4_1, false) => v!("native_q4_1"),
        (Q4_1, true) => v!("native_q4_1_res"),
        (Q5_0, false) => v!("native_q5_0"),
        (Q5_0, true) => v!("native_q5_0_res"),
        (Q5_1, false) => v!("native_q5_1"),
        (Q5_1, true) => v!("native_q5_1_res"),
        (Q2K, false) => v!("native_q2k"),
        (Q2K, true) => v!("native_q2k_res"),
        (Q3K, false) => v!("native_q3k"),
        (Q3K, true) => v!("native_q3k_res"),
        (Q4K, false) => v!("native_q4k"),
        (Q4K, true) => v!("native_q4k_res"),
        (Q5K, false) => v!("native_q5k"),
        (Q5K, true) => v!("native_q5k_res"),
        (Q6K, false) => v!("native_q6k"),
        (Q6K, true) => v!("native_q6k_res"),
        (Iq4Nl, false) => v!("native_iq4nl"),
        (Iq4Nl, true) => v!("native_iq4nl_res"),
        (Iq4Xs, false) => v!("native_iq4xs"),
        (Iq4Xs, true) => v!("native_iq4xs_res"),
        (Mxfp4, false) => v!("native_mxfp4"),
        (Mxfp4, true) => v!("native_mxfp4_res"),
        (Nvfp4, false) => v!("native_nvfp4"),
        (Nvfp4, true) => v!("native_nvfp4_res"),
        (Tq1_0, false) => v!("native_tq1_0"),
        (Tq1_0, true) => v!("native_tq1_0_res"),
        (Ptq1_0, false) => v!("native_ptq1_0"),
        (Ptq1_0, true) => v!("native_ptq1_0_res"),
        (Q1_0, false) => v!("native_q1_0"),
        (Q1_0, true) => v!("native_q1_0_res"),
        (Pq1_0, false) => v!("native_pq1_0"),
        (Pq1_0, true) => v!("native_pq1_0_res"),
        (Tq2_0, false) => v!("native_tq2_0"),
        (Tq2_0, true) => v!("native_tq2_0_res"),
        (Q2_0, false) => v!("native_q2_0"),
        (Q2_0, true) => v!("native_q2_0_res"),
        (Pq2_0, false) => v!("native_pq2_0"),
        (Pq2_0, true) => v!("native_pq2_0_res"),
        (Iq2Xxs, false) => v!("native_iq2xxs"),
        (Iq2Xxs, true) => v!("native_iq2xxs_res"),
        (Iq2Xs, false) => v!("native_iq2xs"),
        (Iq2Xs, true) => v!("native_iq2xs_res"),
        (Iq2S, false) => v!("native_iq2s"),
        (Iq2S, true) => v!("native_iq2s_res"),
        (Iq3Xxs, false) => v!("native_iq3xxs"),
        (Iq3Xxs, true) => v!("native_iq3xxs_res"),
        (Iq3S, false) => v!("native_iq3s"),
        (Iq3S, true) => v!("native_iq3s_res"),
        (Iq1S, false) => v!("native_iq1s"),
        (Iq1S, true) => v!("native_iq1s_res"),
        (Iq1M, false) => v!("native_iq1m"),
        (Iq1M, true) => v!("native_iq1m_res"),
        _ => None,
    }
}

/// SPIR-V (kernel-cache name + words) for [`native_mrow_kernel_name`]'s pick — the multi-row GEMV's
/// weight read from a `bufferDeviceAddress` arena; the sole weight build. `res` selects its
/// `-DUSE_RES` fused-residual twin (`<name>_res`), which adds one residual row per output row.
/// Production dispatches it via [`crate::recorder::Recorder::linear_native_mrow`] (plain or via
/// [`crate::recorder::Recorder::linear_add_native_mrow_at`]); parity tests call the streamed entry
/// directly with an explicit arena address (`tests/weight_addr_parity.rs`). `None` for a dtype
/// without an mrow build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mrow_spv(
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match (dtype, res) {
        (Q8_0, false) => v!("native_mrow_q8_0"),
        (Q8_0, true) => v!("native_mrow_q8_0_res"),
        (Bf16, false) => v!("native_mrow_bf16"),
        (Q4_0, false) => v!("native_mrow_q4_0"),
        (Q4_0, true) => v!("native_mrow_q4_0_res"),
        (Q4_1, false) => v!("native_mrow_q4_1"),
        (Q4_1, true) => v!("native_mrow_q4_1_res"),
        (Mxfp4, false) => v!("native_mrow_mxfp4"),
        (Mxfp4, true) => v!("native_mrow_mxfp4_res"),
        (Nvfp4, false) => v!("native_mrow_nvfp4"),
        (Nvfp4, true) => v!("native_mrow_nvfp4_res"),
        (Q5_0, false) => v!("native_mrow_q5_0"),
        (Q5_0, true) => v!("native_mrow_q5_0_res"),
        (Q5_1, false) => v!("native_mrow_q5_1"),
        (Q5_1, true) => v!("native_mrow_q5_1_res"),
        (Q2K, false) => v!("native_mrow_q2k"),
        (Q2K, true) => v!("native_mrow_q2k_res"),
        (Q3K, false) => v!("native_mrow_q3k"),
        (Q3K, true) => v!("native_mrow_q3k_res"),
        (Q4K, false) => v!("native_mrow_q4k"),
        (Q4K, true) => v!("native_mrow_q4k_res"),
        (Q5K, false) => v!("native_mrow_q5k"),
        (Q5K, true) => v!("native_mrow_q5k_res"),
        (Q6K, false) => v!("native_mrow_q6k"),
        (Q6K, true) => v!("native_mrow_q6k_res"),
        (Iq4Nl, false) => v!("native_mrow_iq4nl"),
        (Iq4Nl, true) => v!("native_mrow_iq4nl_res"),
        (Iq4Xs, false) => v!("native_mrow_iq4xs"),
        (Iq4Xs, true) => v!("native_mrow_iq4xs_res"),
        (Q2_0, false) => v!("native_mrow_q2_0"),
        (Q2_0, true) => v!("native_mrow_q2_0_res"),
        (Pq2_0, false) => v!("native_mrow_pq2_0"),
        (Pq2_0, true) => v!("native_mrow_pq2_0_res"),
        (Q1_0, false) => v!("native_mrow_q1_0"),
        (Q1_0, true) => v!("native_mrow_q1_0_res"),
        (Pq1_0, false) => v!("native_mrow_pq1_0"),
        (Pq1_0, true) => v!("native_mrow_pq1_0_res"),
        (Tq1_0, false) => v!("native_mrow_tq1_0"),
        (Tq1_0, true) => v!("native_mrow_tq1_0_res"),
        (Ptq1_0, false) => v!("native_mrow_ptq1_0"),
        (Ptq1_0, true) => v!("native_mrow_ptq1_0_res"),
        (Tq2_0, false) => v!("native_mrow_tq2_0"),
        (Tq2_0, true) => v!("native_mrow_tq2_0_res"),
        (Iq2Xxs, false) => v!("native_mrow_iq2xxs"),
        (Iq2Xxs, true) => v!("native_mrow_iq2xxs_res"),
        (Iq2Xs, false) => v!("native_mrow_iq2xs"),
        (Iq2Xs, true) => v!("native_mrow_iq2xs_res"),
        (Iq2S, false) => v!("native_mrow_iq2s"),
        (Iq2S, true) => v!("native_mrow_iq2s_res"),
        (Iq3Xxs, false) => v!("native_mrow_iq3xxs"),
        (Iq3Xxs, true) => v!("native_mrow_iq3xxs_res"),
        (Iq3S, false) => v!("native_mrow_iq3s"),
        (Iq3S, true) => v!("native_mrow_iq3s_res"),
        (Iq1S, false) => v!("native_mrow_iq1s"),
        (Iq1S, true) => v!("native_mrow_iq1s_res"),
        (Iq1M, false) => v!("native_mrow_iq1m"),
        (Iq1M, true) => v!("native_mrow_iq1m_res"),
        _ => None,
    }
}

/// SPIR-V (kernel-cache name + words) for [`native_mrow_m16_kernel_name`]'s pick — the wide
/// (`m = 9..=16`, `-DMRV=GEMV_MROW_M16_ROWS`) multi-row f32 GEMV reading from a
/// `bufferDeviceAddress` arena, plus its `-DUSE_RES` fused-residual twin when `res` is set.
/// Production dispatches it via [`crate::recorder::Recorder::linear_native_mrow_at`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mrow_m16_spv(
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match (dtype, res) {
        (Q8_0, false) => v!("native_mrow_q8_0_m16"),
        (Q8_0, true) => v!("native_mrow_q8_0_m16_res"),
        (Q4_0, false) => v!("native_mrow_q4_0_m16"),
        (Q4_0, true) => v!("native_mrow_q4_0_m16_res"),
        (Q4_1, false) => v!("native_mrow_q4_1_m16"),
        (Q4_1, true) => v!("native_mrow_q4_1_m16_res"),
        (Mxfp4, false) => v!("native_mrow_mxfp4_m16"),
        (Mxfp4, true) => v!("native_mrow_mxfp4_m16_res"),
        (Nvfp4, false) => v!("native_mrow_nvfp4_m16"),
        (Nvfp4, true) => v!("native_mrow_nvfp4_m16_res"),
        (Q5_0, false) => v!("native_mrow_q5_0_m16"),
        (Q5_0, true) => v!("native_mrow_q5_0_m16_res"),
        (Q5_1, false) => v!("native_mrow_q5_1_m16"),
        (Q5_1, true) => v!("native_mrow_q5_1_m16_res"),
        (Q2K, false) => v!("native_mrow_q2k_m16"),
        (Q2K, true) => v!("native_mrow_q2k_m16_res"),
        (Q3K, false) => v!("native_mrow_q3k_m16"),
        (Q3K, true) => v!("native_mrow_q3k_m16_res"),
        (Q4K, false) => v!("native_mrow_q4k_m16"),
        (Q4K, true) => v!("native_mrow_q4k_m16_res"),
        (Q5K, false) => v!("native_mrow_q5k_m16"),
        (Q5K, true) => v!("native_mrow_q5k_m16_res"),
        (Q6K, false) => v!("native_mrow_q6k_m16"),
        (Q6K, true) => v!("native_mrow_q6k_m16_res"),
        (Iq4Nl, false) => v!("native_mrow_iq4nl_m16"),
        (Iq4Nl, true) => v!("native_mrow_iq4nl_m16_res"),
        (Iq4Xs, false) => v!("native_mrow_iq4xs_m16"),
        (Iq4Xs, true) => v!("native_mrow_iq4xs_m16_res"),
        (Q2_0, false) => v!("native_mrow_q2_0_m16"),
        (Q2_0, true) => v!("native_mrow_q2_0_m16_res"),
        (Pq2_0, false) => v!("native_mrow_pq2_0_m16"),
        (Pq2_0, true) => v!("native_mrow_pq2_0_m16_res"),
        (Q1_0, false) => v!("native_mrow_q1_0_m16"),
        (Q1_0, true) => v!("native_mrow_q1_0_m16_res"),
        (Pq1_0, false) => v!("native_mrow_pq1_0_m16"),
        (Pq1_0, true) => v!("native_mrow_pq1_0_m16_res"),
        (Tq1_0, false) => v!("native_mrow_tq1_0_m16"),
        (Tq1_0, true) => v!("native_mrow_tq1_0_m16_res"),
        (Ptq1_0, false) => v!("native_mrow_ptq1_0_m16"),
        (Ptq1_0, true) => v!("native_mrow_ptq1_0_m16_res"),
        (Tq2_0, false) => v!("native_mrow_tq2_0_m16"),
        (Tq2_0, true) => v!("native_mrow_tq2_0_m16_res"),
        (Iq2Xxs, false) => v!("native_mrow_iq2xxs_m16"),
        (Iq2Xxs, true) => v!("native_mrow_iq2xxs_m16_res"),
        (Iq2Xs, false) => v!("native_mrow_iq2xs_m16"),
        (Iq2Xs, true) => v!("native_mrow_iq2xs_m16_res"),
        (Iq2S, false) => v!("native_mrow_iq2s_m16"),
        (Iq2S, true) => v!("native_mrow_iq2s_m16_res"),
        (Iq3Xxs, false) => v!("native_mrow_iq3xxs_m16"),
        (Iq3Xxs, true) => v!("native_mrow_iq3xxs_m16_res"),
        (Iq3S, false) => v!("native_mrow_iq3s_m16"),
        (Iq3S, true) => v!("native_mrow_iq3s_m16_res"),
        (Iq1S, false) => v!("native_mrow_iq1s_m16"),
        (Iq1S, true) => v!("native_mrow_iq1s_m16_res"),
        (Iq1M, false) => v!("native_mrow_iq1m_m16"),
        (Iq1M, true) => v!("native_mrow_iq1m_m16_res"),
        _ => None,
    }
}

/// The multi-output-row decode GEMV (`RM` rows/workgroup, bit-identical per row to the RM=1 native
/// GEMV) — kernel-cache name + SPIR-V, the ONLY weight build for this family (the bound-SSBO
/// resident build died with the eager `Recorder::linear_native_rm` caller, its sole consumer). `rm`
/// is 2 or 4; `res`: `linear_add_native`'s fallback route (RM=1..8 out_f band, reached when the SG
/// route and the default "reg" variant route both miss — e.g. `gemv.variant = none`) dispatches
/// this table with `res = true`, so the residual arm is load-bearing for
/// [`crate::recorder::Recorder::linear_add_native_at`], not just a parity convenience. Only the
/// K-quant formats that dominate decode (Q4_K/Q6_K) have RM builds; everything else stays on the
/// RM=1 path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_rm_streamed_build_spv(
    dtype: infr_core::DType,
    res: bool,
    rm: u32,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match (dtype, res, rm) {
        (Q4K, false, 2) => v!("native_q4k_rm2"),
        (Q4K, true, 2) => v!("native_q4k_rm2_res"),
        (Q4K, false, 4) => v!("native_q4k_rm4"),
        (Q4K, true, 4) => v!("native_q4k_rm4_res"),
        (Q6K, false, 2) => v!("native_q6k_rm2"),
        (Q6K, true, 2) => v!("native_q6k_rm2_res"),
        (Q6K, false, 4) => v!("native_q6k_rm4"),
        (Q6K, true, 4) => v!("native_q6k_rm4_res"),
        _ => None,
    }
}

/// The weights of one sub-block, what a lane of `native_gemv_rm_v2.comp` takes in a pass: the
/// shader's `dqsub` fixes it.
pub const GEMV_RM_V2_SUBBLOCK_WEIGHTS: u32 = 32;

/// Every variant name [`native_rm_v2_streamed_build_spv`] has a build for (for some dtype) —
/// the values the `gemv.variant` tuning parameter accepts besides `none`.
/// `gemv_variants_all_have_a_build` holds the two together.
pub const GEMV_RM_V2_VARIANTS: &[&str] = &["reg", "sg", "dbuf", "wg128"];

/// SPIR-V + kernel name for a `gemv.variant` RM kernel build (`reg` is the default) — the ONLY
/// weight build for this family (the bound-SSBO resident build died with the eager
/// `Recorder::linear_native_rm_v2` caller, its sole consumer). Returns (kernel_name, spv) for the
/// given variant + dtype + res combination. `res`: `linear_add_native`'s default route (the "reg"
/// variant, the `gemv.variant` escapes aside) dispatches THIS table with
/// `res = true`, so the residual arm is load-bearing for
/// [`crate::recorder::Recorder::linear_add_native_at`], not just a parity convenience.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_rm_v2_streamed_build_spv(
    variant: &str,
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match (variant, dtype, res) {
        ("sg", Q4K, false) => v!("native_q4k_rm2_sg"),
        ("sg", Q4K, true) => v!("native_q4k_rm2_sg_res"),
        ("sg", Q6K, false) => v!("native_q6k_rm2_sg"),
        ("sg", Q6K, true) => v!("native_q6k_rm2_sg_res"),
        ("dbuf", Q4K, false) => v!("native_q4k_rm2_dbuf"),
        ("dbuf", Q4K, true) => v!("native_q4k_rm2_dbuf_res"),
        ("wg128", Q4K, false) => v!("native_q4k_rm2_wg128"),
        ("wg128", Q4K, true) => v!("native_q4k_rm2_wg128_res"),
        ("reg", Q4K, false) => v!("native_q4k_rm2_reg"),
        ("reg", Q4K, true) => v!("native_q4k_rm2_reg_res"),
        _ => None,
    }
}

/// The reassociation-tolerant subgroup+NUM_ROWS decode GEMV (`native_gemv_sg.comp`, one pinned
/// subgroup per workgroup + subgroupAdd) — kernel-cache name + SPIR-V, the ONLY weight build for
/// this family (the bound-SSBO resident build died with the eager `Recorder::linear_native_sg`
/// caller, its sole consumer). NOT bit-identical to the tree GEMV — reordered accumulation; the
/// caller must gate to the projection band and re-bless any changed golden. Only Q6_K has an SG
/// build (see `native_sg_choice` on Q4_K). The subgroup width and the rows of a workgroup are
/// specialization constants ([`crate::spec::KernelParams`]). `res`: `linear_add_native`'s SG route
/// ([`crate::recorder::Recorder::linear_add_native`]) dispatches this with `res = true` before ever
/// falling to RM, so the residual arm is load-bearing for
/// [`crate::recorder::Recorder::linear_add_native_at`], not just a parity convenience.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_sg_streamed_build_spv(
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            let s = S
                .get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice();
            Some(($name, s))
        }};
    }
    match (dtype, res) {
        (Q6K, false) => v!("native_q6k_sg"),
        (Q6K, true) => v!("native_q6k_sg_res"),
        _ => None,
    }
}
