//! The int8 dp4a matrix-vector kernels: the single-row, multi-warp and multi-row builds, and the
//! 1-warp `Q2_0` / `PQ2_0` / `Q1_0` / `PQ1_0` / `TQ1_0` / `PTQ1_0` layouts.

use super::*;

/// Kernel-cache NAME + availability for the int8 dp4a decode GEMV (m=1, NUM_ROWS=2,
/// `native_mmv.comp`); the SPIR-V lives in [`native_mmv_spv`]. `None` = format
/// has no int-dot build (falls back to the dequant `native_gemv`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_kernel_name(dtype: infr_core::DType, res: bool) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so the name gate and the loaded shader can never
    // drift apart (a name-table-only dtype was a mid-inference `expect()` panic).
    native_mmv_spv(dtype, res).map(|(name, _)| name)
}

/// The cache name alone of [`native_mmv_mw_spv`]'s pick, for the test of the name gates.
#[cfg(test)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mw_kernel_name(
    dtype: infr_core::DType,
    res: bool,
    warps: u32,
    sg16: bool,
) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so gate and shader can never drift.
    native_mmv_mw_spv(dtype, res, warps, sg16).map(|(name, _)| name)
}

/// Kernel-cache NAME + availability for the multi-row int8 dp4a GEMV (m = 2..8,
/// `native_mmv_mrow.comp`); the SPIR-V lives in [`native_mmv_mrow_variant_spv`]. `None` = format
/// has no int-dot build (falls back to the dequant `native_gemv_mrow`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // The plain (o4=false, m4=false, res=false) build IS this table's entry; delegate to the
    // SPIR-V source of truth so the availability gate can never drift from the shader.
    native_mmv_mrow_variant_spv(dtype, false, false, false).map(|(name, _)| name)
}

/// Kernel-cache NAME for the multi-row int8 dp4a GEMV tier past `MMV_MROW_ROWS` rows
/// (`-DMRV=MMV_MROW_M16_ROWS`, 2-output layout
/// — no OUTS4 twin: the tier is gated to >= 8M-element weights, whose in_f is comfortably >= 2048);
/// the SPIR-V lives in [`native_mmv_mrow_m16_spv`]. `None` = format not covered (same coverage as
/// [`native_mmv_mrow_kernel_name`]; those shapes stay on the split-K GEMM tile).
pub fn native_mmv_mrow_m16_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so gate and shader can never drift.
    native_mmv_mrow_m16_spv(dtype, false).map(|(name, _)| name)
}

/// `-DSTREAMED` twin of [`native_mmv_kernel_name`] (kernel-cache name + SPIR-V) — the int8 dp4a
/// decode GEMV's weight read from a `bufferDeviceAddress` arena instead of a bound SSBO. `res`
/// mirrors [`native_mmv_kernel_name`]'s residual arm: `linear_add_mmv`
/// ([`crate::recorder::Recorder::linear_add_mmv`]) dispatches this table with `res = true` for its
/// fused-residual int8 decode GEMV, so the residual twin
/// ([`crate::recorder::Recorder::linear_add_mmv_at`]) is load-bearing, not just a parity-test
/// convenience like the plain arm ([`crate::recorder::Recorder::linear_mmv_at`]).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_spv(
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
        (Q4K, false) => v!("native_mmv_q4k"),
        (Q4K, true) => v!("native_mmv_q4k_res"),
        (Q6K, false) => v!("native_mmv_q6k"),
        (Q6K, true) => v!("native_mmv_q6k_res"),
        (Iq4Xs, false) => v!("native_mmv_iq4xs"),
        (Iq4Xs, true) => v!("native_mmv_iq4xs_res"),
        _ => None,
    }
}

/// SPIR-V (kernel-cache name + words) for a multi-row int8 dp4a GEMV layout variant, covering the
/// `MMV_MROW_ROWS` layout matrix: `o4` = the small-in_f 4-outputs × 16-K-lanes workgroup split
/// (-DOUTS4), `m4` = the narrow specialization (-DMRV=MMV_MROW_M4_ROWS), `res` = the
/// fused-residual build (-DUSE_RES), with one residual value per row and output (see
/// [`crate::recorder::Recorder::linear_mmv_mrow`]'s doc). Callers
/// select through [`crate::recorder::mmv_mrow_variant`], which applies the layout knobs. `res =
/// true` is load-bearing for [`crate::recorder::Recorder::linear_mmv_mrow_at`]'s residual
/// path, not just a parity-test convenience.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_variant_spv(
    dtype: infr_core::DType,
    o4: bool,
    m4: bool,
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
    match (dtype, o4, m4, res) {
        (Q4K, false, false, false) => v!("native_mmv_mrow_q4k"),
        (Q4K, false, true, false) => v!("native_mmv_mrow_q4k_m4"),
        (Q4K, true, false, false) => v!("native_mmv_mrow_q4k_o4"),
        (Q4K, true, true, false) => v!("native_mmv_mrow_q4k_o4_m4"),
        (Q4K, false, false, true) => v!("native_mmv_mrow_q4k_res"),
        (Q4K, true, false, true) => v!("native_mmv_mrow_q4k_o4_res"),
        (Q4K, false, true, true) => v!("native_mmv_mrow_q4k_m4_res"),
        (Q4K, true, true, true) => v!("native_mmv_mrow_q4k_o4_m4_res"),
        (Q6K, false, false, false) => v!("native_mmv_mrow_q6k"),
        (Q6K, false, true, false) => v!("native_mmv_mrow_q6k_m4"),
        (Q6K, true, false, false) => v!("native_mmv_mrow_q6k_o4"),
        (Q6K, true, true, false) => v!("native_mmv_mrow_q6k_o4_m4"),
        (Q6K, false, false, true) => v!("native_mmv_mrow_q6k_res"),
        (Q6K, true, false, true) => v!("native_mmv_mrow_q6k_o4_res"),
        (Q6K, false, true, true) => v!("native_mmv_mrow_q6k_m4_res"),
        (Q6K, true, true, true) => v!("native_mmv_mrow_q6k_o4_m4_res"),
        (Iq4Xs, false, false, false) => v!("native_mmv_mrow_iq4xs"),
        (Iq4Xs, false, true, false) => v!("native_mmv_mrow_iq4xs_m4"),
        (Iq4Xs, true, false, false) => v!("native_mmv_mrow_iq4xs_o4"),
        (Iq4Xs, true, true, false) => v!("native_mmv_mrow_iq4xs_o4_m4"),
        (Iq4Xs, false, false, true) => v!("native_mmv_mrow_iq4xs_res"),
        (Iq4Xs, true, false, true) => v!("native_mmv_mrow_iq4xs_o4_res"),
        (Iq4Xs, false, true, true) => v!("native_mmv_mrow_iq4xs_m4_res"),
        (Iq4Xs, true, true, true) => v!("native_mmv_mrow_iq4xs_o4_m4_res"),
        (Q2K, false, false, false) => v!("native_mmv_mrow_q2k"),
        (Q2K, false, true, false) => v!("native_mmv_mrow_q2k_m4"),
        (Q2K, true, false, false) => v!("native_mmv_mrow_q2k_o4"),
        (Q2K, true, true, false) => v!("native_mmv_mrow_q2k_o4_m4"),
        (Q2K, false, false, true) => v!("native_mmv_mrow_q2k_res"),
        (Q2K, true, false, true) => v!("native_mmv_mrow_q2k_o4_res"),
        (Q2K, false, true, true) => v!("native_mmv_mrow_q2k_m4_res"),
        (Q2K, true, true, true) => v!("native_mmv_mrow_q2k_o4_m4_res"),
        (Q3K, false, false, false) => v!("native_mmv_mrow_q3k"),
        (Q3K, false, true, false) => v!("native_mmv_mrow_q3k_m4"),
        (Q3K, true, false, false) => v!("native_mmv_mrow_q3k_o4"),
        (Q3K, true, true, false) => v!("native_mmv_mrow_q3k_o4_m4"),
        (Q3K, false, false, true) => v!("native_mmv_mrow_q3k_res"),
        (Q3K, true, false, true) => v!("native_mmv_mrow_q3k_o4_res"),
        (Q3K, false, true, true) => v!("native_mmv_mrow_q3k_m4_res"),
        (Q3K, true, true, true) => v!("native_mmv_mrow_q3k_o4_m4_res"),
        (Q5K, false, false, false) => v!("native_mmv_mrow_q5k"),
        (Q5K, false, true, false) => v!("native_mmv_mrow_q5k_m4"),
        (Q5K, true, false, false) => v!("native_mmv_mrow_q5k_o4"),
        (Q5K, true, true, false) => v!("native_mmv_mrow_q5k_o4_m4"),
        (Q5K, false, false, true) => v!("native_mmv_mrow_q5k_res"),
        (Q5K, true, false, true) => v!("native_mmv_mrow_q5k_o4_res"),
        (Q5K, false, true, true) => v!("native_mmv_mrow_q5k_m4_res"),
        (Q5K, true, true, true) => v!("native_mmv_mrow_q5k_o4_m4_res"),
        (Q8_0, false, false, false) => v!("native_mmv_mrow_q8_0"),
        (Q8_0, false, true, false) => v!("native_mmv_mrow_q8_0_m4"),
        (Q8_0, true, false, false) => v!("native_mmv_mrow_q8_0_o4"),
        (Q8_0, true, true, false) => v!("native_mmv_mrow_q8_0_o4_m4"),
        (Q8_0, false, false, true) => v!("native_mmv_mrow_q8_0_res"),
        (Q8_0, true, false, true) => v!("native_mmv_mrow_q8_0_o4_res"),
        (Q8_0, false, true, true) => v!("native_mmv_mrow_q8_0_m4_res"),
        (Q8_0, true, true, true) => v!("native_mmv_mrow_q8_0_o4_m4_res"),
        (Q4_0, false, false, false) => v!("native_mmv_mrow_q4_0"),
        (Q4_0, false, true, false) => v!("native_mmv_mrow_q4_0_m4"),
        (Q4_0, true, false, false) => v!("native_mmv_mrow_q4_0_o4"),
        (Q4_0, true, true, false) => v!("native_mmv_mrow_q4_0_o4_m4"),
        (Q4_0, false, false, true) => v!("native_mmv_mrow_q4_0_res"),
        (Q4_0, true, false, true) => v!("native_mmv_mrow_q4_0_o4_res"),
        (Q4_0, false, true, true) => v!("native_mmv_mrow_q4_0_m4_res"),
        (Q4_0, true, true, true) => v!("native_mmv_mrow_q4_0_o4_m4_res"),
        (Q5_0, false, false, false) => v!("native_mmv_mrow_q5_0"),
        (Q5_0, false, true, false) => v!("native_mmv_mrow_q5_0_m4"),
        (Q5_0, true, false, false) => v!("native_mmv_mrow_q5_0_o4"),
        (Q5_0, true, true, false) => v!("native_mmv_mrow_q5_0_o4_m4"),
        (Q5_0, false, false, true) => v!("native_mmv_mrow_q5_0_res"),
        (Q5_0, true, false, true) => v!("native_mmv_mrow_q5_0_o4_res"),
        (Q5_0, false, true, true) => v!("native_mmv_mrow_q5_0_m4_res"),
        (Q5_0, true, true, true) => v!("native_mmv_mrow_q5_0_o4_m4_res"),
        (Q4_1, false, false, false) => v!("native_mmv_mrow_q4_1"),
        (Q4_1, false, true, false) => v!("native_mmv_mrow_q4_1_m4"),
        (Q4_1, true, false, false) => v!("native_mmv_mrow_q4_1_o4"),
        (Q4_1, true, true, false) => v!("native_mmv_mrow_q4_1_o4_m4"),
        (Q4_1, false, false, true) => v!("native_mmv_mrow_q4_1_res"),
        (Q4_1, true, false, true) => v!("native_mmv_mrow_q4_1_o4_res"),
        (Q4_1, false, true, true) => v!("native_mmv_mrow_q4_1_m4_res"),
        (Q4_1, true, true, true) => v!("native_mmv_mrow_q4_1_o4_m4_res"),
        (Mxfp4, false, false, false) => v!("native_mmv_mrow_mxfp4"),
        (Mxfp4, false, true, false) => v!("native_mmv_mrow_mxfp4_m4"),
        (Mxfp4, true, false, false) => v!("native_mmv_mrow_mxfp4_o4"),
        (Mxfp4, true, true, false) => v!("native_mmv_mrow_mxfp4_o4_m4"),
        (Mxfp4, false, false, true) => v!("native_mmv_mrow_mxfp4_res"),
        (Mxfp4, true, false, true) => v!("native_mmv_mrow_mxfp4_o4_res"),
        (Mxfp4, false, true, true) => v!("native_mmv_mrow_mxfp4_m4_res"),
        (Mxfp4, true, true, true) => v!("native_mmv_mrow_mxfp4_o4_m4_res"),
        (Nvfp4, false, false, false) => v!("native_mmv_mrow_nvfp4"),
        (Nvfp4, false, true, false) => v!("native_mmv_mrow_nvfp4_m4"),
        (Nvfp4, true, false, false) => v!("native_mmv_mrow_nvfp4_o4"),
        (Nvfp4, true, true, false) => v!("native_mmv_mrow_nvfp4_o4_m4"),
        (Nvfp4, false, false, true) => v!("native_mmv_mrow_nvfp4_res"),
        (Nvfp4, true, false, true) => v!("native_mmv_mrow_nvfp4_o4_res"),
        (Nvfp4, false, true, true) => v!("native_mmv_mrow_nvfp4_m4_res"),
        (Nvfp4, true, true, true) => v!("native_mmv_mrow_nvfp4_o4_m4_res"),
        (Q5_1, false, false, false) => v!("native_mmv_mrow_q5_1"),
        (Q5_1, false, true, false) => v!("native_mmv_mrow_q5_1_m4"),
        (Q5_1, true, false, false) => v!("native_mmv_mrow_q5_1_o4"),
        (Q5_1, true, true, false) => v!("native_mmv_mrow_q5_1_o4_m4"),
        (Q5_1, false, false, true) => v!("native_mmv_mrow_q5_1_res"),
        (Q5_1, true, false, true) => v!("native_mmv_mrow_q5_1_o4_res"),
        (Q5_1, false, true, true) => v!("native_mmv_mrow_q5_1_m4_res"),
        (Q5_1, true, true, true) => v!("native_mmv_mrow_q5_1_o4_m4_res"),
        (Iq4Nl, false, false, false) => v!("native_mmv_mrow_iq4nl"),
        (Iq4Nl, false, true, false) => v!("native_mmv_mrow_iq4nl_m4"),
        (Iq4Nl, true, false, false) => v!("native_mmv_mrow_iq4nl_o4"),
        (Iq4Nl, true, true, false) => v!("native_mmv_mrow_iq4nl_o4_m4"),
        (Iq4Nl, false, false, true) => v!("native_mmv_mrow_iq4nl_res"),
        (Iq4Nl, true, false, true) => v!("native_mmv_mrow_iq4nl_o4_res"),
        (Iq4Nl, false, true, true) => v!("native_mmv_mrow_iq4nl_m4_res"),
        (Iq4Nl, true, true, true) => v!("native_mmv_mrow_iq4nl_o4_m4_res"),
        (Q2_0, false, false, false) => v!("native_mmv_mrow_q2_0"),
        (Q2_0, false, true, false) => v!("native_mmv_mrow_q2_0_m4"),
        (Q2_0, true, false, false) => v!("native_mmv_mrow_q2_0_o4"),
        (Q2_0, true, true, false) => v!("native_mmv_mrow_q2_0_o4_m4"),
        (Q2_0, false, false, true) => v!("native_mmv_mrow_q2_0_res"),
        (Q2_0, true, false, true) => v!("native_mmv_mrow_q2_0_o4_res"),
        (Q2_0, false, true, true) => v!("native_mmv_mrow_q2_0_m4_res"),
        (Q2_0, true, true, true) => v!("native_mmv_mrow_q2_0_o4_m4_res"),
        (Pq2_0, false, false, false) => v!("native_mmv_mrow_pq2_0"),
        (Pq2_0, false, true, false) => v!("native_mmv_mrow_pq2_0_m4"),
        (Pq2_0, true, false, false) => v!("native_mmv_mrow_pq2_0_o4"),
        (Pq2_0, true, true, false) => v!("native_mmv_mrow_pq2_0_o4_m4"),
        (Pq2_0, false, false, true) => v!("native_mmv_mrow_pq2_0_res"),
        (Pq2_0, true, false, true) => v!("native_mmv_mrow_pq2_0_o4_res"),
        (Pq2_0, false, true, true) => v!("native_mmv_mrow_pq2_0_m4_res"),
        (Pq2_0, true, true, true) => v!("native_mmv_mrow_pq2_0_o4_m4_res"),
        (Q1_0, false, false, false) => v!("native_mmv_mrow_q1_0"),
        (Q1_0, false, true, false) => v!("native_mmv_mrow_q1_0_m4"),
        (Q1_0, true, false, false) => v!("native_mmv_mrow_q1_0_o4"),
        (Q1_0, true, true, false) => v!("native_mmv_mrow_q1_0_o4_m4"),
        (Q1_0, false, false, true) => v!("native_mmv_mrow_q1_0_res"),
        (Q1_0, true, false, true) => v!("native_mmv_mrow_q1_0_o4_res"),
        (Q1_0, false, true, true) => v!("native_mmv_mrow_q1_0_m4_res"),
        (Q1_0, true, true, true) => v!("native_mmv_mrow_q1_0_o4_m4_res"),
        (Pq1_0, false, false, false) => v!("native_mmv_mrow_pq1_0"),
        (Pq1_0, false, true, false) => v!("native_mmv_mrow_pq1_0_m4"),
        (Pq1_0, true, false, false) => v!("native_mmv_mrow_pq1_0_o4"),
        (Pq1_0, true, true, false) => v!("native_mmv_mrow_pq1_0_o4_m4"),
        (Pq1_0, false, false, true) => v!("native_mmv_mrow_pq1_0_res"),
        (Pq1_0, true, false, true) => v!("native_mmv_mrow_pq1_0_o4_res"),
        (Pq1_0, false, true, true) => v!("native_mmv_mrow_pq1_0_m4_res"),
        (Pq1_0, true, true, true) => v!("native_mmv_mrow_pq1_0_o4_m4_res"),
        (Tq1_0, false, false, false) => v!("native_mmv_mrow_tq1_0"),
        (Tq1_0, false, true, false) => v!("native_mmv_mrow_tq1_0_m4"),
        (Tq1_0, true, false, false) => v!("native_mmv_mrow_tq1_0_o4"),
        (Tq1_0, true, true, false) => v!("native_mmv_mrow_tq1_0_o4_m4"),
        (Tq1_0, false, false, true) => v!("native_mmv_mrow_tq1_0_res"),
        (Tq1_0, true, false, true) => v!("native_mmv_mrow_tq1_0_o4_res"),
        (Tq1_0, false, true, true) => v!("native_mmv_mrow_tq1_0_m4_res"),
        (Tq1_0, true, true, true) => v!("native_mmv_mrow_tq1_0_o4_m4_res"),
        (Ptq1_0, false, false, false) => v!("native_mmv_mrow_ptq1_0"),
        (Ptq1_0, false, true, false) => v!("native_mmv_mrow_ptq1_0_m4"),
        (Ptq1_0, true, false, false) => v!("native_mmv_mrow_ptq1_0_o4"),
        (Ptq1_0, true, true, false) => v!("native_mmv_mrow_ptq1_0_o4_m4"),
        (Ptq1_0, false, false, true) => v!("native_mmv_mrow_ptq1_0_res"),
        (Ptq1_0, true, false, true) => v!("native_mmv_mrow_ptq1_0_o4_res"),
        (Ptq1_0, false, true, true) => v!("native_mmv_mrow_ptq1_0_m4_res"),
        (Ptq1_0, true, true, true) => v!("native_mmv_mrow_ptq1_0_o4_m4_res"),
        (Tq2_0, false, false, false) => v!("native_mmv_mrow_tq2_0"),
        (Tq2_0, false, true, false) => v!("native_mmv_mrow_tq2_0_m4"),
        (Tq2_0, true, false, false) => v!("native_mmv_mrow_tq2_0_o4"),
        (Tq2_0, true, true, false) => v!("native_mmv_mrow_tq2_0_o4_m4"),
        (Tq2_0, false, false, true) => v!("native_mmv_mrow_tq2_0_res"),
        (Tq2_0, true, false, true) => v!("native_mmv_mrow_tq2_0_o4_res"),
        (Tq2_0, false, true, true) => v!("native_mmv_mrow_tq2_0_m4_res"),
        (Tq2_0, true, true, true) => v!("native_mmv_mrow_tq2_0_o4_m4_res"),
        (Iq2Xxs, false, false, false) => v!("native_mmv_mrow_iq2xxs"),
        (Iq2Xxs, false, true, false) => v!("native_mmv_mrow_iq2xxs_m4"),
        (Iq2Xxs, true, false, false) => v!("native_mmv_mrow_iq2xxs_o4"),
        (Iq2Xxs, true, true, false) => v!("native_mmv_mrow_iq2xxs_o4_m4"),
        (Iq2Xxs, false, false, true) => v!("native_mmv_mrow_iq2xxs_res"),
        (Iq2Xxs, true, false, true) => v!("native_mmv_mrow_iq2xxs_o4_res"),
        (Iq2Xxs, false, true, true) => v!("native_mmv_mrow_iq2xxs_m4_res"),
        (Iq2Xxs, true, true, true) => v!("native_mmv_mrow_iq2xxs_o4_m4_res"),
        (Iq2Xs, false, false, false) => v!("native_mmv_mrow_iq2xs"),
        (Iq2Xs, false, true, false) => v!("native_mmv_mrow_iq2xs_m4"),
        (Iq2Xs, true, false, false) => v!("native_mmv_mrow_iq2xs_o4"),
        (Iq2Xs, true, true, false) => v!("native_mmv_mrow_iq2xs_o4_m4"),
        (Iq2Xs, false, false, true) => v!("native_mmv_mrow_iq2xs_res"),
        (Iq2Xs, true, false, true) => v!("native_mmv_mrow_iq2xs_o4_res"),
        (Iq2Xs, false, true, true) => v!("native_mmv_mrow_iq2xs_m4_res"),
        (Iq2Xs, true, true, true) => v!("native_mmv_mrow_iq2xs_o4_m4_res"),
        (Iq2S, false, false, false) => v!("native_mmv_mrow_iq2s"),
        (Iq2S, false, true, false) => v!("native_mmv_mrow_iq2s_m4"),
        (Iq2S, true, false, false) => v!("native_mmv_mrow_iq2s_o4"),
        (Iq2S, true, true, false) => v!("native_mmv_mrow_iq2s_o4_m4"),
        (Iq2S, false, false, true) => v!("native_mmv_mrow_iq2s_res"),
        (Iq2S, true, false, true) => v!("native_mmv_mrow_iq2s_o4_res"),
        (Iq2S, false, true, true) => v!("native_mmv_mrow_iq2s_m4_res"),
        (Iq2S, true, true, true) => v!("native_mmv_mrow_iq2s_o4_m4_res"),
        (Iq3Xxs, false, false, false) => v!("native_mmv_mrow_iq3xxs"),
        (Iq3Xxs, false, true, false) => v!("native_mmv_mrow_iq3xxs_m4"),
        (Iq3Xxs, true, false, false) => v!("native_mmv_mrow_iq3xxs_o4"),
        (Iq3Xxs, true, true, false) => v!("native_mmv_mrow_iq3xxs_o4_m4"),
        (Iq3Xxs, false, false, true) => v!("native_mmv_mrow_iq3xxs_res"),
        (Iq3Xxs, true, false, true) => v!("native_mmv_mrow_iq3xxs_o4_res"),
        (Iq3Xxs, false, true, true) => v!("native_mmv_mrow_iq3xxs_m4_res"),
        (Iq3Xxs, true, true, true) => v!("native_mmv_mrow_iq3xxs_o4_m4_res"),
        (Iq3S, false, false, false) => v!("native_mmv_mrow_iq3s"),
        (Iq3S, false, true, false) => v!("native_mmv_mrow_iq3s_m4"),
        (Iq3S, true, false, false) => v!("native_mmv_mrow_iq3s_o4"),
        (Iq3S, true, true, false) => v!("native_mmv_mrow_iq3s_o4_m4"),
        (Iq3S, false, false, true) => v!("native_mmv_mrow_iq3s_res"),
        (Iq3S, true, false, true) => v!("native_mmv_mrow_iq3s_o4_res"),
        (Iq3S, false, true, true) => v!("native_mmv_mrow_iq3s_m4_res"),
        (Iq3S, true, true, true) => v!("native_mmv_mrow_iq3s_o4_m4_res"),
        (Iq1S, false, false, false) => v!("native_mmv_mrow_iq1s"),
        (Iq1S, false, true, false) => v!("native_mmv_mrow_iq1s_m4"),
        (Iq1S, true, false, false) => v!("native_mmv_mrow_iq1s_o4"),
        (Iq1S, true, true, false) => v!("native_mmv_mrow_iq1s_o4_m4"),
        (Iq1S, false, false, true) => v!("native_mmv_mrow_iq1s_res"),
        (Iq1S, true, false, true) => v!("native_mmv_mrow_iq1s_o4_res"),
        (Iq1S, false, true, true) => v!("native_mmv_mrow_iq1s_m4_res"),
        (Iq1S, true, true, true) => v!("native_mmv_mrow_iq1s_o4_m4_res"),
        (Iq1M, false, false, false) => v!("native_mmv_mrow_iq1m"),
        (Iq1M, false, true, false) => v!("native_mmv_mrow_iq1m_m4"),
        (Iq1M, true, false, false) => v!("native_mmv_mrow_iq1m_o4"),
        (Iq1M, true, true, false) => v!("native_mmv_mrow_iq1m_o4_m4"),
        (Iq1M, false, false, true) => v!("native_mmv_mrow_iq1m_res"),
        (Iq1M, true, false, true) => v!("native_mmv_mrow_iq1m_o4_res"),
        (Iq1M, false, true, true) => v!("native_mmv_mrow_iq1m_m4_res"),
        (Iq1M, true, true, true) => v!("native_mmv_mrow_iq1m_o4_m4_res"),
        _ => None,
    }
}

/// Packed-metadata twin of the Q4_K / Q5_K `native_mmv_mrow` builds: one aligned 16-byte header
/// load per sub-block instead of the byte/half loads of `d`, `dmin` and the twelve packed
/// scale/min bytes. `(dtype, o4, m4, res)` selects the same layout matrix as
/// [`native_mmv_mrow_variant_spv`]; `None` for other formats or where that matrix has no such
/// build (a residual without the narrow `m4` specialization). Dots, lane layout and reduction
/// tree are unchanged, so the output is bit-identical.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_packed_meta_spv(
    dtype: infr_core::DType,
    o4: bool,
    m4: bool,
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
    match (dtype, o4, m4, res) {
        (Q4K, false, false, false) => v!("native_mmv_mrow_q4k_packed_meta"),
        (Q4K, false, true, false) => v!("native_mmv_mrow_q4k_m4_packed_meta"),
        (Q4K, true, false, false) => v!("native_mmv_mrow_q4k_o4_packed_meta"),
        (Q4K, true, true, false) => v!("native_mmv_mrow_q4k_o4_m4_packed_meta"),
        (Q4K, false, false, true) => v!("native_mmv_mrow_q4k_res_packed_meta"),
        (Q4K, true, false, true) => v!("native_mmv_mrow_q4k_o4_res_packed_meta"),
        (Q4K, false, true, true) => v!("native_mmv_mrow_q4k_m4_res_packed_meta"),
        (Q4K, true, true, true) => v!("native_mmv_mrow_q4k_o4_m4_res_packed_meta"),
        (Q5K, false, false, false) => v!("native_mmv_mrow_q5k_packed_meta"),
        (Q5K, false, true, false) => v!("native_mmv_mrow_q5k_m4_packed_meta"),
        (Q5K, true, false, false) => v!("native_mmv_mrow_q5k_o4_packed_meta"),
        (Q5K, true, true, false) => v!("native_mmv_mrow_q5k_o4_m4_packed_meta"),
        (Q5K, false, false, true) => v!("native_mmv_mrow_q5k_res_packed_meta"),
        (Q5K, true, false, true) => v!("native_mmv_mrow_q5k_o4_res_packed_meta"),
        (Q5K, false, true, true) => v!("native_mmv_mrow_q5k_m4_res_packed_meta"),
        (Q5K, true, true, true) => v!("native_mmv_mrow_q5k_o4_m4_res_packed_meta"),
        _ => None,
    }
}

/// The one-row (`-DMRV=1`) builds of `native_mmv_mrow.comp`, which `mmv_mrow.m1_decode` selects for
/// a one-row dispatch: kernel-cache name and SPIR-V, or `None` for a format without them (all but
/// Q4_K and Q6_K). `packed_meta` picks Q4_K's packed-metadata twin and means nothing to Q6_K.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_m1_spv(
    dtype: infr_core::DType,
    o4: bool,
    packed_meta: bool,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::{Q4K, Q6K};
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
    match (dtype, o4, packed_meta, res) {
        (Q4K, false, false, false) => v!("native_mmv_mrow_q4k_m1"),
        (Q4K, false, false, true) => v!("native_mmv_mrow_q4k_m1_res"),
        (Q4K, true, false, false) => v!("native_mmv_mrow_q4k_o4_m1"),
        (Q4K, true, false, true) => v!("native_mmv_mrow_q4k_o4_m1_res"),
        (Q4K, false, true, false) => v!("native_mmv_mrow_q4k_m1_packed_meta"),
        (Q4K, false, true, true) => v!("native_mmv_mrow_q4k_m1_res_packed_meta"),
        (Q4K, true, true, false) => v!("native_mmv_mrow_q4k_o4_m1_packed_meta"),
        (Q4K, true, true, true) => v!("native_mmv_mrow_q4k_o4_m1_res_packed_meta"),
        (Q6K, false, _, false) => v!("native_mmv_mrow_q6k_m1"),
        (Q6K, false, _, true) => v!("native_mmv_mrow_q6k_m1_res"),
        (Q6K, true, _, false) => v!("native_mmv_mrow_q6k_o4_m1"),
        (Q6K, true, _, true) => v!("native_mmv_mrow_q6k_o4_m1_res"),
        _ => None,
    }
}

/// FUSE_QUANT twin of [`native_mmv_mrow_variant_spv`] — kernel-cache name + SPIR-V for the
/// inline-activation-quantization variants. Q4_K/Q6_K only, m4+res combos only (decode).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_variant_fuseq_spv(
    dtype: infr_core::DType,
    o4: bool,
    _m4: bool,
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
    match (dtype, o4, res) {
        (Q4K, false, false) => v!("native_mmv_mrow_q4k_m4_fuseq"),
        (Q4K, true, false) => v!("native_mmv_mrow_q4k_o4_m4_fuseq"),
        (Q4K, false, true) => v!("native_mmv_mrow_q4k_m4_res_fuseq"),
        (Q4K, true, true) => v!("native_mmv_mrow_q4k_o4_m4_res_fuseq"),
        (Q6K, false, false) => v!("native_mmv_mrow_q6k_m4_fuseq"),
        (Q6K, true, false) => v!("native_mmv_mrow_q6k_o4_m4_fuseq"),
        (Q6K, false, true) => v!("native_mmv_mrow_q6k_m4_res_fuseq"),
        (Q6K, true, true) => v!("native_mmv_mrow_q6k_o4_m4_res_fuseq"),
        _ => None,
    }
}

/// Packed-metadata twin of [`native_mmv_mrow_variant_fuseq_spv`] for Q4_K.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_variant_fuseq_packed_meta_spv(
    dtype: infr_core::DType,
    o4: bool,
    _m4: bool,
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
    match (dtype, o4, res) {
        (Q4K, false, false) => v!("native_mmv_mrow_q4k_m4_fuseq_packed_meta"),
        (Q4K, true, false) => v!("native_mmv_mrow_q4k_o4_m4_fuseq_packed_meta"),
        (Q4K, false, true) => v!("native_mmv_mrow_q4k_m4_res_fuseq_packed_meta"),
        (Q4K, true, true) => v!("native_mmv_mrow_q4k_o4_m4_res_fuseq_packed_meta"),
        _ => None,
    }
}

/// Packed-metadata twin of [`native_mmv_mrow_m16_spv`] for Q4_K and Q5_K.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_m16_packed_meta_spv(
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
        (Q4K, false) => v!("native_mmv_mrow_q4k_m16_packed_meta"),
        (Q4K, true) => v!("native_mmv_mrow_q4k_m16_res_packed_meta"),
        (Q5K, false) => v!("native_mmv_mrow_q5k_m16_packed_meta"),
        (Q5K, true) => v!("native_mmv_mrow_q5k_m16_res_packed_meta"),
        _ => None,
    }
}

/// The `-DROW_TILES` twin of [`native_mmv_mrow_m16_spv`]: the same rows summed the same way at one
/// subgroup width, any number of them in one dispatch, for a batch past the bands that no GEMM
/// tile fits. `None` = no such build, and the rows go out in chunks
/// (`Recorder::linear_mmv_mrow_chunked_at`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_row_tiles_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    let bytes = include_bytes!(concat!(env!("OUT_DIR"), "/native_mmv_mrow_q8_0_m16_rt.spv"));
    (dtype == infr_core::DType::Q8_0).then(|| {
        (
            "native_mmv_mrow_q8_0_m16_rt",
            S.get_or_init(|| spv_words(bytes)).as_slice(),
        )
    })
}

/// The `-DACT_LO` twin of [`native_mmv_mrow_row_tiles_spv`]: both codes of the two-code
/// activations (`gemm.mmq_lo`) in one dispatch. `None` = no such build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_row_tiles_lo_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    let bytes = include_bytes!(concat!(
        env!("OUT_DIR"),
        "/native_mmv_mrow_q8_0_m16_rt_lo.spv"
    ));
    (dtype == infr_core::DType::Q8_0).then(|| {
        (
            "native_mmv_mrow_q8_0_m16_rt_lo",
            S.get_or_init(|| spv_words(bytes)).as_slice(),
        )
    })
}

/// SPIR-V (kernel-cache name + words) for [`native_mmv_mrow_m16_kernel_name`]'s pick — the widest
/// tier; the sole weight build, or its `-DUSE_RES` residual-epilogue twin when `res` is set.
/// Production dispatches it via [`crate::recorder::Recorder::linear_mmv_mrow`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mrow_m16_spv(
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
        (Q4K, false) => v!("native_mmv_mrow_q4k_m16"),
        (Q4K, true) => v!("native_mmv_mrow_q4k_m16_res"),
        (Q6K, false) => v!("native_mmv_mrow_q6k_m16"),
        (Q6K, true) => v!("native_mmv_mrow_q6k_m16_res"),
        (Iq4Xs, false) => v!("native_mmv_mrow_iq4xs_m16"),
        (Iq4Xs, true) => v!("native_mmv_mrow_iq4xs_m16_res"),
        (Q2K, false) => v!("native_mmv_mrow_q2k_m16"),
        (Q2K, true) => v!("native_mmv_mrow_q2k_m16_res"),
        (Q3K, false) => v!("native_mmv_mrow_q3k_m16"),
        (Q3K, true) => v!("native_mmv_mrow_q3k_m16_res"),
        (Q5K, false) => v!("native_mmv_mrow_q5k_m16"),
        (Q5K, true) => v!("native_mmv_mrow_q5k_m16_res"),
        (Q8_0, false) => v!("native_mmv_mrow_q8_0_m16"),
        (Q8_0, true) => v!("native_mmv_mrow_q8_0_m16_res"),
        (Q4_0, false) => v!("native_mmv_mrow_q4_0_m16"),
        (Q4_0, true) => v!("native_mmv_mrow_q4_0_m16_res"),
        (Q5_0, false) => v!("native_mmv_mrow_q5_0_m16"),
        (Q5_0, true) => v!("native_mmv_mrow_q5_0_m16_res"),
        (Q4_1, false) => v!("native_mmv_mrow_q4_1_m16"),
        (Q4_1, true) => v!("native_mmv_mrow_q4_1_m16_res"),
        (Q5_1, false) => v!("native_mmv_mrow_q5_1_m16"),
        (Q5_1, true) => v!("native_mmv_mrow_q5_1_m16_res"),
        (Iq4Nl, false) => v!("native_mmv_mrow_iq4nl_m16"),
        (Iq4Nl, true) => v!("native_mmv_mrow_iq4nl_m16_res"),
        (Q2_0, false) => v!("native_mmv_mrow_q2_0_m16"),
        (Q2_0, true) => v!("native_mmv_mrow_q2_0_m16_res"),
        (Pq2_0, false) => v!("native_mmv_mrow_pq2_0_m16"),
        (Pq2_0, true) => v!("native_mmv_mrow_pq2_0_m16_res"),
        (Q1_0, false) => v!("native_mmv_mrow_q1_0_m16"),
        (Q1_0, true) => v!("native_mmv_mrow_q1_0_m16_res"),
        (Pq1_0, false) => v!("native_mmv_mrow_pq1_0_m16"),
        (Pq1_0, true) => v!("native_mmv_mrow_pq1_0_m16_res"),
        (Tq1_0, false) => v!("native_mmv_mrow_tq1_0_m16"),
        (Tq1_0, true) => v!("native_mmv_mrow_tq1_0_m16_res"),
        (Ptq1_0, false) => v!("native_mmv_mrow_ptq1_0_m16"),
        (Ptq1_0, true) => v!("native_mmv_mrow_ptq1_0_m16_res"),
        (Mxfp4, false) => v!("native_mmv_mrow_mxfp4_m16"),
        (Mxfp4, true) => v!("native_mmv_mrow_mxfp4_m16_res"),
        (Nvfp4, false) => v!("native_mmv_mrow_nvfp4_m16"),
        (Nvfp4, true) => v!("native_mmv_mrow_nvfp4_m16_res"),
        (Tq2_0, false) => v!("native_mmv_mrow_tq2_0_m16"),
        (Tq2_0, true) => v!("native_mmv_mrow_tq2_0_m16_res"),
        (Iq2Xxs, false) => v!("native_mmv_mrow_iq2xxs_m16"),
        (Iq2Xxs, true) => v!("native_mmv_mrow_iq2xxs_m16_res"),
        (Iq2Xs, false) => v!("native_mmv_mrow_iq2xs_m16"),
        (Iq2Xs, true) => v!("native_mmv_mrow_iq2xs_m16_res"),
        (Iq2S, false) => v!("native_mmv_mrow_iq2s_m16"),
        (Iq2S, true) => v!("native_mmv_mrow_iq2s_m16_res"),
        (Iq3Xxs, false) => v!("native_mmv_mrow_iq3xxs_m16"),
        (Iq3Xxs, true) => v!("native_mmv_mrow_iq3xxs_m16_res"),
        (Iq3S, false) => v!("native_mmv_mrow_iq3s_m16"),
        (Iq3S, true) => v!("native_mmv_mrow_iq3s_m16_res"),
        (Iq1S, false) => v!("native_mmv_mrow_iq1s_m16"),
        (Iq1S, true) => v!("native_mmv_mrow_iq1s_m16_res"),
        (Iq1M, false) => v!("native_mmv_mrow_iq1m_m16"),
        (Iq1M, true) => v!("native_mmv_mrow_iq1m_m16_res"),
        _ => None,
    }
}

/// SPIR-V + cache name for the multi-warp int8 dp4a decode GEMV (`native_mmv_mw.comp`, warp-per-row
/// subgroupAdd, `warps` rows/block), its weight read by 64-bit address. No decode tier dispatches it
/// (the adapter's `mmv_mw_choice` takes `native_mmv_mrow` at rows=1); its parity tests do, through
/// [`crate::recorder::Recorder::linear_mmv_mw`]. `warps` is 4 or 8, and for Q4_K without `sg16`
/// also 1, 2 or 16. `res` selects the residual arm and `sg16` the `-DSG=16` twin
/// (`caps.sg_pref == 16`). `None` for formats/warp counts without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_mw_spv(
    dtype: infr_core::DType,
    res: bool,
    warps: u32,
    sg16: bool,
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
    match (dtype, res, warps, sg16) {
        (Q4K, false, 1, false) => v!("native_mmv_mw_q4k_w1"),
        (Q4K, true, 1, false) => v!("native_mmv_mw_q4k_w1_res"),
        (Q4K, false, 2, false) => v!("native_mmv_mw_q4k_w2"),
        (Q4K, true, 2, false) => v!("native_mmv_mw_q4k_w2_res"),
        (Q4K, false, 16, false) => v!("native_mmv_mw_q4k_w16"),
        (Q4K, true, 16, false) => v!("native_mmv_mw_q4k_w16_res"),
        (Q4K, false, 4, false) => v!("native_mmv_mw_q4k_w4"),
        (Q4K, true, 4, false) => v!("native_mmv_mw_q4k_w4_res"),
        (Q4K, false, 8, false) => v!("native_mmv_mw_q4k_w8"),
        (Q4K, true, 8, false) => v!("native_mmv_mw_q4k_w8_res"),
        (Q6K, false, 4, false) => v!("native_mmv_mw_q6k_w4"),
        (Q6K, true, 4, false) => v!("native_mmv_mw_q6k_w4_res"),
        (Q6K, false, 8, false) => v!("native_mmv_mw_q6k_w8"),
        (Q6K, true, 8, false) => v!("native_mmv_mw_q6k_w8_res"),
        (Q2K, false, 4, false) => v!("native_mmv_mw_q2k_w4"),
        (Q2K, true, 4, false) => v!("native_mmv_mw_q2k_w4_res"),
        (Q2K, false, 8, false) => v!("native_mmv_mw_q2k_w8"),
        (Q2K, true, 8, false) => v!("native_mmv_mw_q2k_w8_res"),
        (Q3K, false, 4, false) => v!("native_mmv_mw_q3k_w4"),
        (Q3K, true, 4, false) => v!("native_mmv_mw_q3k_w4_res"),
        (Q3K, false, 8, false) => v!("native_mmv_mw_q3k_w8"),
        (Q3K, true, 8, false) => v!("native_mmv_mw_q3k_w8_res"),
        (Q4K, false, 4, true) => v!("native_mmv_mw_q4k_w4_sg16"),
        (Q4K, true, 4, true) => v!("native_mmv_mw_q4k_w4_res_sg16"),
        (Q4K, false, 8, true) => v!("native_mmv_mw_q4k_w8_sg16"),
        (Q4K, true, 8, true) => v!("native_mmv_mw_q4k_w8_res_sg16"),
        (Q6K, false, 4, true) => v!("native_mmv_mw_q6k_w4_sg16"),
        (Q6K, true, 4, true) => v!("native_mmv_mw_q6k_w4_res_sg16"),
        (Q6K, false, 8, true) => v!("native_mmv_mw_q6k_w8_sg16"),
        (Q6K, true, 8, true) => v!("native_mmv_mw_q6k_w8_res_sg16"),
        (Q2K, false, 4, true) => v!("native_mmv_mw_q2k_w4_sg16"),
        (Q2K, true, 4, true) => v!("native_mmv_mw_q2k_w4_res_sg16"),
        (Q2K, false, 8, true) => v!("native_mmv_mw_q2k_w8_sg16"),
        (Q2K, true, 8, true) => v!("native_mmv_mw_q2k_w8_res_sg16"),
        (Q3K, false, 4, true) => v!("native_mmv_mw_q3k_w4_sg16"),
        (Q3K, true, 4, true) => v!("native_mmv_mw_q3k_w4_res_sg16"),
        (Q3K, false, 8, true) => v!("native_mmv_mw_q3k_w8_sg16"),
        (Q3K, true, 8, true) => v!("native_mmv_mw_q3k_w8_res_sg16"),
        (Q5K, false, 4, false) => v!("native_mmv_mw_q5k_w4"),
        (Q5K, true, 4, false) => v!("native_mmv_mw_q5k_w4_res"),
        (Q5K, false, 8, false) => v!("native_mmv_mw_q5k_w8"),
        (Q5K, true, 8, false) => v!("native_mmv_mw_q5k_w8_res"),
        (Q5K, false, 4, true) => v!("native_mmv_mw_q5k_w4_sg16"),
        (Q5K, true, 4, true) => v!("native_mmv_mw_q5k_w4_res_sg16"),
        (Q5K, false, 8, true) => v!("native_mmv_mw_q5k_w8_sg16"),
        (Q5K, true, 8, true) => v!("native_mmv_mw_q5k_w8_res_sg16"),
        _ => None,
    }
}

/// Layout selection for the 1-warp int8 dp4a `Q2_0` decode GEMV and its bit-identical multi-row
/// MTP-verify twin (`mmv_mw.q2_warp`, `native_mmv_q2_warp.comp` / `native_mmv_q2_warp_mrow.comp`):
/// - `Off`: keep `native_mmv_mrow`
/// - `Nr2`: 32 K-lanes/output, `NR=2` (2 outputs/workgroup)
/// - `K16Nr1`: 2×16 K-lanes/output (`-DK16`), `NR=1` (2 outputs/workgroup)
/// - `K16Nr2`: 2×16 K-lanes/output (`-DK16`), `NR=2` (4 outputs/workgroup)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Q2WarpMode {
    #[default]
    Off,
    Nr2,
    K16Nr1,
    K16Nr2,
}

impl Q2WarpMode {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 4] = [
        ("off", Self::Off),
        ("nr2", Self::Nr2),
        ("k16_nr1", Self::K16Nr1),
        ("k16_nr2", Self::K16Nr2),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["off", "nr2", "k16_nr1", "k16_nr2"];

    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every Q2WarpMode variant is listed")
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }

    /// Output rows covered by one 32-lane workgroup, or `None` when `Off`.
    pub const fn outputs_per_wg(self) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::Nr2 | Self::K16Nr1 => Some(2),
            Self::K16Nr2 => Some(4),
        }
    }
}

/// SPIR-V (kernel-cache name + words) for the 1-warp int8 dp4a `Q2_0` / `PQ2_0` / `Q1_0` / `PQ1_0`
/// / `TQ1_0` / `PTQ1_0` decode GEMV (`native_mmv_q2_warp.comp`), with or without the fused
/// residual add, for `(dtype, mode)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_q2_warp_spv(
    dtype: infr_core::DType,
    mode: Q2WarpMode,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::{Pq1_0, Pq2_0, Ptq1_0, Q1_0, Q2_0, Tq1_0};
    Some(match (dtype, mode, res) {
        (Q2_0, Q2WarpMode::Nr2, false) => spv!("native_mmv_q2_warp_nr2"),
        (Q2_0, Q2WarpMode::Nr2, true) => spv!("native_mmv_q2_warp_nr2_res"),
        (Q2_0, Q2WarpMode::K16Nr1, false) => spv!("native_mmv_q2_warp_k16_nr1"),
        (Q2_0, Q2WarpMode::K16Nr1, true) => spv!("native_mmv_q2_warp_k16_nr1_res"),
        (Q2_0, Q2WarpMode::K16Nr2, false) => spv!("native_mmv_q2_warp_k16_nr2"),
        (Q2_0, Q2WarpMode::K16Nr2, true) => spv!("native_mmv_q2_warp_k16_nr2_res"),
        (Pq2_0, Q2WarpMode::Nr2, false) => spv!("native_mmv_pq2_warp_nr2"),
        (Pq2_0, Q2WarpMode::Nr2, true) => spv!("native_mmv_pq2_warp_nr2_res"),
        (Pq2_0, Q2WarpMode::K16Nr1, false) => spv!("native_mmv_pq2_warp_k16_nr1"),
        (Pq2_0, Q2WarpMode::K16Nr1, true) => spv!("native_mmv_pq2_warp_k16_nr1_res"),
        (Pq2_0, Q2WarpMode::K16Nr2, false) => spv!("native_mmv_pq2_warp_k16_nr2"),
        (Pq2_0, Q2WarpMode::K16Nr2, true) => spv!("native_mmv_pq2_warp_k16_nr2_res"),
        (Q1_0, Q2WarpMode::Nr2, false) => spv!("native_mmv_q1_warp_nr2"),
        (Q1_0, Q2WarpMode::Nr2, true) => spv!("native_mmv_q1_warp_nr2_res"),
        (Q1_0, Q2WarpMode::K16Nr1, false) => spv!("native_mmv_q1_warp_k16_nr1"),
        (Q1_0, Q2WarpMode::K16Nr1, true) => spv!("native_mmv_q1_warp_k16_nr1_res"),
        (Q1_0, Q2WarpMode::K16Nr2, false) => spv!("native_mmv_q1_warp_k16_nr2"),
        (Q1_0, Q2WarpMode::K16Nr2, true) => spv!("native_mmv_q1_warp_k16_nr2_res"),
        (Pq1_0, Q2WarpMode::Nr2, false) => spv!("native_mmv_pq1_warp_nr2"),
        (Pq1_0, Q2WarpMode::Nr2, true) => spv!("native_mmv_pq1_warp_nr2_res"),
        (Pq1_0, Q2WarpMode::K16Nr1, false) => spv!("native_mmv_pq1_warp_k16_nr1"),
        (Pq1_0, Q2WarpMode::K16Nr1, true) => spv!("native_mmv_pq1_warp_k16_nr1_res"),
        (Pq1_0, Q2WarpMode::K16Nr2, false) => spv!("native_mmv_pq1_warp_k16_nr2"),
        (Pq1_0, Q2WarpMode::K16Nr2, true) => spv!("native_mmv_pq1_warp_k16_nr2_res"),
        (Tq1_0, Q2WarpMode::Nr2, false) => spv!("native_mmv_tq1_warp_nr2"),
        (Tq1_0, Q2WarpMode::Nr2, true) => spv!("native_mmv_tq1_warp_nr2_res"),
        (Tq1_0, Q2WarpMode::K16Nr1, false) => spv!("native_mmv_tq1_warp_k16_nr1"),
        (Tq1_0, Q2WarpMode::K16Nr1, true) => spv!("native_mmv_tq1_warp_k16_nr1_res"),
        (Tq1_0, Q2WarpMode::K16Nr2, false) => spv!("native_mmv_tq1_warp_k16_nr2"),
        (Tq1_0, Q2WarpMode::K16Nr2, true) => spv!("native_mmv_tq1_warp_k16_nr2_res"),
        (Ptq1_0, Q2WarpMode::Nr2, false) => spv!("native_mmv_ptq1_warp_nr2"),
        (Ptq1_0, Q2WarpMode::Nr2, true) => spv!("native_mmv_ptq1_warp_nr2_res"),
        (Ptq1_0, Q2WarpMode::K16Nr1, false) => spv!("native_mmv_ptq1_warp_k16_nr1"),
        (Ptq1_0, Q2WarpMode::K16Nr1, true) => spv!("native_mmv_ptq1_warp_k16_nr1_res"),
        (Ptq1_0, Q2WarpMode::K16Nr2, false) => spv!("native_mmv_ptq1_warp_k16_nr2"),
        (Ptq1_0, Q2WarpMode::K16Nr2, true) => spv!("native_mmv_ptq1_warp_k16_nr2_res"),
        _ => return None,
    })
}

/// SPIR-V (kernel-cache name + words) for the multi-row MTP-verify twin of
/// [`native_mmv_q2_warp_spv`] (`native_mmv_q2_warp_mrow.comp`), MR=4 input rows per workgroup
/// sharing each 32-element sub-block's load and unpack, for `(dtype, mode)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_q2_warp_mrow_spv(
    dtype: infr_core::DType,
    mode: Q2WarpMode,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::{Pq1_0, Pq2_0, Ptq1_0, Q1_0, Q2_0, Tq1_0};
    Some(match (dtype, mode) {
        (Q2_0, Q2WarpMode::Nr2) => spv!("native_mmv_q2_warp_mrow_nr2"),
        (Q2_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_q2_warp_mrow_k16_nr1"),
        (Q2_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_q2_warp_mrow_k16_nr2"),
        (Pq2_0, Q2WarpMode::Nr2) => spv!("native_mmv_pq2_warp_mrow_nr2"),
        (Pq2_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_pq2_warp_mrow_k16_nr1"),
        (Pq2_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_pq2_warp_mrow_k16_nr2"),
        (Q1_0, Q2WarpMode::Nr2) => spv!("native_mmv_q1_warp_mrow_nr2"),
        (Q1_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_q1_warp_mrow_k16_nr1"),
        (Q1_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_q1_warp_mrow_k16_nr2"),
        (Pq1_0, Q2WarpMode::Nr2) => spv!("native_mmv_pq1_warp_mrow_nr2"),
        (Pq1_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_pq1_warp_mrow_k16_nr1"),
        (Pq1_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_pq1_warp_mrow_k16_nr2"),
        (Tq1_0, Q2WarpMode::Nr2) => spv!("native_mmv_tq1_warp_mrow_nr2"),
        (Tq1_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_tq1_warp_mrow_k16_nr1"),
        (Tq1_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_tq1_warp_mrow_k16_nr2"),
        (Ptq1_0, Q2WarpMode::Nr2) => spv!("native_mmv_ptq1_warp_mrow_nr2"),
        (Ptq1_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_ptq1_warp_mrow_k16_nr1"),
        (Ptq1_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_ptq1_warp_mrow_k16_nr2"),
        _ => return None,
    })
}
