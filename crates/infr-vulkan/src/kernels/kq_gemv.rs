//! The K-quant matrix-vector kernels: the fp32 fma and 1-warp builds, the experimental
//! int8-activation warp builds, and their multi-row twins.

use super::*;

/// SPIR-V (kernel-cache name + words) for the fp32 K-quant decode GEMV (`native_gemv_kq_fma.comp`),
/// with or without the fused residual add, at `nr` (4 or 8) rows per workgroup; `None` for dtypes
/// without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemv_kq_fma_spv(
    dtype: infr_core::DType,
    res: bool,
    nr: usize,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, res, nr) {
        (Q4K, false, 8) => spv!("native_gemv_kq_fma_q4k"),
        (Q4K, true, 8) => spv!("native_gemv_kq_fma_q4k_res"),
        (Q6K, false, 8) => spv!("native_gemv_kq_fma_q6k"),
        (Q6K, true, 8) => spv!("native_gemv_kq_fma_q6k_res"),
        (Q4K, false, 4) => spv!("native_gemv_kq_fma_q4k_nr4"),
        (Q4K, true, 4) => spv!("native_gemv_kq_fma_q4k_res_nr4"),
        (Q6K, false, 4) => spv!("native_gemv_kq_fma_q6k_nr4"),
        (Q6K, true, 4) => spv!("native_gemv_kq_fma_q6k_res_nr4"),
        _ => return None,
    })
}

/// SPIR-V (kernel-cache name + words) for the multi-row K-quant verify GEMV
/// (`native_gemv_kq_fma_mrow.comp`), MR=4 input rows per workgroup sharing each superblock's
/// weight-word load, at `nr` (4 or 8) output columns per workgroup; `None` for dtypes without
/// a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemv_kq_fma_mrow_spv(
    dtype: infr_core::DType,
    nr: usize,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, nr) {
        (Q4K, 8) => spv!("native_gemv_kq_fma_mrow_q4k"),
        (Q6K, 8) => spv!("native_gemv_kq_fma_mrow_q6k"),
        (Q4K, 4) => spv!("native_gemv_kq_fma_mrow_q4k_nr4"),
        (Q6K, 4) => spv!("native_gemv_kq_fma_mrow_q6k_nr4"),
        _ => return None,
    })
}

/// The activation format of the 1-warp K-quant GEMVs (`gemv.kq_warp_act`):
/// - `F32`: the f32 activations as they are (`native_gemv_kq_warp`)
/// - `ExpInt8` (`exp_int8`, experimental): quant_q8's int8 codes and block scales, dotted with dp4a
///   on the same lane geometry (the `exp_native_gemv_kq_warp_i8_*` and
///   `exp_native_gemv_kq_warp_mrow_i8_*` builds)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KqWarpAct {
    #[default]
    F32,
    ExpInt8,
}

impl KqWarpAct {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, KqWarpAct); 2] =
        [("f32", KqWarpAct::F32), ("exp_int8", KqWarpAct::ExpInt8)];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["f32", "exp_int8"];

    pub fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every KqWarpAct variant is listed")
    }

    pub fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }
}

/// SPIR-V (kernel-cache name + words) for the 1-warp K-quant decode GEMV
/// (`native_gemv_kq_warp.comp`) on `act` activations, with or without the fused residual add, at
/// `nr` (2 or 4) rows per workgroup; `None` for dtypes or row counts without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemv_kq_warp_spv(
    dtype: infr_core::DType,
    act: KqWarpAct,
    res: bool,
    nr: usize,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    use KqWarpAct::{ExpInt8, F32};
    Some(match (dtype, act, res, nr) {
        (Q4K, F32, false, 2) => spv!("native_gemv_kq_warp_q4k"),
        (Q4K, F32, true, 2) => spv!("native_gemv_kq_warp_q4k_res"),
        (Q6K, F32, false, 2) => spv!("native_gemv_kq_warp_q6k"),
        (Q6K, F32, true, 2) => spv!("native_gemv_kq_warp_q6k_res"),
        (Q4K, F32, false, 4) => spv!("native_gemv_kq_warp_q4k_nr4"),
        (Q4K, F32, true, 4) => spv!("native_gemv_kq_warp_q4k_res_nr4"),
        (Q6K, F32, false, 4) => spv!("native_gemv_kq_warp_q6k_nr4"),
        (Q6K, F32, true, 4) => spv!("native_gemv_kq_warp_q6k_res_nr4"),
        (Q4K, ExpInt8, false, 2) => spv!("exp_native_gemv_kq_warp_i8_q4k"),
        (Q4K, ExpInt8, true, 2) => spv!("exp_native_gemv_kq_warp_i8_q4k_res"),
        (Q6K, ExpInt8, false, 2) => spv!("exp_native_gemv_kq_warp_i8_q6k"),
        (Q6K, ExpInt8, true, 2) => spv!("exp_native_gemv_kq_warp_i8_q6k_res"),
        (Q4K, ExpInt8, false, 4) => spv!("exp_native_gemv_kq_warp_i8_q4k_nr4"),
        (Q4K, ExpInt8, true, 4) => spv!("exp_native_gemv_kq_warp_i8_q4k_res_nr4"),
        (Q6K, ExpInt8, false, 4) => spv!("exp_native_gemv_kq_warp_i8_q6k_nr4"),
        (Q6K, ExpInt8, true, 4) => spv!("exp_native_gemv_kq_warp_i8_q6k_res_nr4"),
        _ => return None,
    })
}

/// SPIR-V (kernel-cache name + words) for the multi-row K-quant verify twin of
/// [`native_gemv_kq_warp_spv`] (`native_gemv_kq_warp_mrow.comp`), MR=4 input rows per workgroup
/// sharing each superblock's weight-word load, at `nr` (2 or 4) output columns per workgroup;
/// `None` for dtypes or row counts without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemv_kq_warp_mrow_spv(
    dtype: infr_core::DType,
    act: KqWarpAct,
    nr: usize,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    use KqWarpAct::{ExpInt8, F32};
    Some(match (dtype, act, nr) {
        (Q4K, F32, 2) => spv!("native_gemv_kq_warp_mrow_q4k"),
        (Q6K, F32, 2) => spv!("native_gemv_kq_warp_mrow_q6k"),
        (Q4K, F32, 4) => spv!("native_gemv_kq_warp_mrow_q4k_nr4"),
        (Q6K, F32, 4) => spv!("native_gemv_kq_warp_mrow_q6k_nr4"),
        (Q4K, ExpInt8, 2) => spv!("exp_native_gemv_kq_warp_mrow_i8_q4k"),
        (Q6K, ExpInt8, 2) => spv!("exp_native_gemv_kq_warp_mrow_i8_q6k"),
        (Q4K, ExpInt8, 4) => spv!("exp_native_gemv_kq_warp_mrow_i8_q4k_nr4"),
        (Q6K, ExpInt8, 4) => spv!("exp_native_gemv_kq_warp_mrow_i8_q6k_nr4"),
        _ => return None,
    })
}
