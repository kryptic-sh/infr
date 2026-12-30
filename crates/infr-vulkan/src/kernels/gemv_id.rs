//! The id-indexed expert matrix-vector kernels: resident, paged, subgroup and cooperative-vector
//! builds.

use super::*;

/// Whether the opt-in `VK_NV_cooperative_vector` MoE expert GEMV over an F16 expert bank
/// (`native_idm_f16_coopvec`) may dispatch in place of `linear_native_id_multi_at`'s float
/// build: `moe.coopvec` on a device with `caps.f16 && caps.coopvec_f16_f32`, a K the `K = 32` step covers,
/// whole 16-row output tiles, and every expert matrix 64-byte aligned (the arena base and the
/// per-expert byte stride, since each tile's base is `arena + id * stride + o * in_f * 2`).
pub fn moe_f16_coopvec_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    arena_addr: u64,
    stride_bytes: u32,
) -> bool {
    caps.f16
        && caps.coopvec_f16_f32
        && tuning.moe_coopvec
        && dtype == infr_core::DType::F16
        && in_f > 0
        && out_f > 0
        && in_f.is_multiple_of(32)
        && out_f.is_multiple_of(16)
        && arena_addr.is_multiple_of(64)
        && stride_bytes.is_multiple_of(64)
}

/// `native_gemv_id_f16_coopvec.comp`'s `local_size_x`.
const IDM_F16_COOPVEC_WG: usize = 64;

/// The workgroups `native_idm_f16_coopvec` takes for `rows` tokens of `n_used` experts: one
/// invocation per 16 output rows of each `(token, slot)` pair, [`IDM_F16_COOPVEC_WG`] a group.
pub fn idm_f16_coopvec_groups(rows: usize, n_used: usize, out_f: usize) -> u32 {
    (rows * n_used * (out_f / 16)).div_ceil(IDM_F16_COOPVEC_WG) as u32
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_id_f16_coopvec.comp`.
pub fn native_idm_f16_coopvec_spv() -> (&'static str, &'static [u32]) {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    let s = S.get_or_init(|| {
        spv_words(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/native_idm_f16_coopvec.spv"
        )))
    });
    ("native_idm_f16_coopvec", s.as_slice())
}

/// `native_gemv_id_f16_coopvec.comp`'s `local_size_x` under `-DFMT_Q8_0` / `-DFMT_Q4K`.
const IDM_QUANT_COOPVEC_WG: usize = 32;

/// Whether the opt-in `VK_NV_cooperative_vector` MoE expert GEMV over a `Q8_0` or `Q4_K` expert
/// bank (`native_idm_coopvec_{q8_0,q4k}`) may dispatch.
#[expect(
    clippy::too_many_arguments,
    reason = "pure gate function over caps, tuning, probed combo flag, dtype, and shape"
)]
pub fn moe_quant_coopvec_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    coopvec_i8_i32: bool,
    dtype: infr_core::DType,
    in_f: usize,
    out_f: usize,
    arena_addr: u64,
    stride_bytes: u32,
) -> bool {
    let k_align = match dtype {
        infr_core::DType::Q8_0 => 32,
        infr_core::DType::Q4K => 256,
        _ => return false,
    };
    caps.i8
        && caps.coopvec
        && coopvec_i8_i32
        && tuning.moe_coopvec
        && in_f > 0
        && out_f > 0
        && in_f.is_multiple_of(k_align)
        && out_f.is_multiple_of(16)
        && arena_addr.is_multiple_of(4)
        && stride_bytes.is_multiple_of(4)
}

/// Workgroups for `native_idm_coopvec_{q8_0,q4k}` (`local_size_x = 32`, 16 output rows per
/// invocation).
pub fn idm_quant_coopvec_groups(rows: usize, n_used: usize, out_f: usize) -> u32 {
    (rows * n_used * (out_f / 16)).div_ceil(IDM_QUANT_COOPVEC_WG) as u32
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_id_f16_coopvec.comp` quantized builds
/// (`Q8_0` / `Q4_K`).
pub fn native_idm_quant_coopvec_spv(
    dtype: infr_core::DType,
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
    Some(match dtype {
        Q8_0 => v!("native_idm_coopvec_q8_0"),
        Q4K => v!("native_idm_coopvec_q4k"),
        _ => return None,
    })
}

/// Paged variant of the id-indexed native GEMV (`infr_vulkan::pager`) — one extra LUT-buffer
/// binding. (The old bound-SSBO resident id GEMV is gone; STREAMED / this paged build are the
/// only weight builds.)
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_id_paged_build_spv(dtype: infr_core::DType) -> Option<&'static [u32]> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            S.get_or_init(|| {
                spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
            })
            .as_slice()
        }};
    }
    Some(match dtype {
        Q8_0 => v!("native_id_q8_0_paged"),
        Q4_0 => v!("native_id_q4_0_paged"),
        Q4_1 => v!("native_id_q4_1_paged"),
        Q5_0 => v!("native_id_q5_0_paged"),
        Q5_1 => v!("native_id_q5_1_paged"),
        Q2K => v!("native_id_q2k_paged"),
        Q3K => v!("native_id_q3k_paged"),
        Q4K => v!("native_id_q4k_paged"),
        Q5K => v!("native_id_q5k_paged"),
        Q6K => v!("native_id_q6k_paged"),
        Iq4Nl => v!("native_id_iq4nl_paged"),
        Iq4Xs => v!("native_id_iq4xs_paged"),
        Mxfp4 => v!("native_id_mxfp4_paged"),
        Nvfp4 => v!("native_id_nvfp4_paged"),
        Tq1_0 => v!("native_id_tq1_0_paged"),
        Ptq1_0 => v!("native_id_ptq1_0_paged"),
        Q1_0 => v!("native_id_q1_0_paged"),
        Pq1_0 => v!("native_id_pq1_0_paged"),
        Tq2_0 => v!("native_id_tq2_0_paged"),
        Q2_0 => v!("native_id_q2_0_paged"),
        Pq2_0 => v!("native_id_pq2_0_paged"),
        Iq2Xxs => v!("native_id_iq2xxs_paged"),
        Iq2Xs => v!("native_id_iq2xs_paged"),
        Iq2S => v!("native_id_iq2s_paged"),
        Iq3Xxs => v!("native_id_iq3xxs_paged"),
        Iq3S => v!("native_id_iq3s_paged"),
        Iq1S => v!("native_id_iq1s_paged"),
        Iq1M => v!("native_id_iq1m_paged"),
        Bf16 => v!("native_id_bf16_paged"),
        F16 => v!("native_id_f16_paged"),
        F32 => v!("native_id_f32_paged"),
        _ => return None,
    })
}

/// Paged variant of the multi-slot id-indexed native GEMV (`infr_vulkan::pager`) — one extra
/// LUT-buffer binding. (The old bound-SSBO resident build is gone; STREAMED / this paged build are
/// the only weight builds.)
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_idm_paged_build_spv(dtype: infr_core::DType) -> Option<&'static [u32]> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            S.get_or_init(|| {
                spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
            })
            .as_slice()
        }};
    }
    Some(match dtype {
        Q8_0 => v!("native_idm_q8_0_paged"),
        Q4_0 => v!("native_idm_q4_0_paged"),
        Q4_1 => v!("native_idm_q4_1_paged"),
        Q5_0 => v!("native_idm_q5_0_paged"),
        Q5_1 => v!("native_idm_q5_1_paged"),
        Q2K => v!("native_idm_q2k_paged"),
        Q3K => v!("native_idm_q3k_paged"),
        Q4K => v!("native_idm_q4k_paged"),
        Q5K => v!("native_idm_q5k_paged"),
        Q6K => v!("native_idm_q6k_paged"),
        Iq4Nl => v!("native_idm_iq4nl_paged"),
        Iq4Xs => v!("native_idm_iq4xs_paged"),
        Mxfp4 => v!("native_idm_mxfp4_paged"),
        Nvfp4 => v!("native_idm_nvfp4_paged"),
        Tq1_0 => v!("native_idm_tq1_0_paged"),
        Ptq1_0 => v!("native_idm_ptq1_0_paged"),
        Q1_0 => v!("native_idm_q1_0_paged"),
        Pq1_0 => v!("native_idm_pq1_0_paged"),
        Tq2_0 => v!("native_idm_tq2_0_paged"),
        Q2_0 => v!("native_idm_q2_0_paged"),
        Pq2_0 => v!("native_idm_pq2_0_paged"),
        Iq2Xxs => v!("native_idm_iq2xxs_paged"),
        Iq2Xs => v!("native_idm_iq2xs_paged"),
        Iq2S => v!("native_idm_iq2s_paged"),
        Iq3Xxs => v!("native_idm_iq3xxs_paged"),
        Iq3S => v!("native_idm_iq3s_paged"),
        Iq1S => v!("native_idm_iq1s_paged"),
        Iq1M => v!("native_idm_iq1m_paged"),
        Bf16 => v!("native_idm_bf16_paged"),
        F16 => v!("native_idm_f16_paged"),
        F32 => v!("native_idm_f32_paged"),
        _ => return None,
    })
}

/// The single-slot id-indexed native GEMV (kernel-cache name + SPIR-V) — the stacked expert
/// tensor read from a `bufferDeviceAddress` arena; `stride` becomes the per-expert BYTE stride
/// applied on the 64-bit pointer (no LUT); the sole weight build. Dispatched via
/// [`crate::recorder::Recorder::linear_native_id`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_id_build_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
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
    match dtype {
        Q8_0 => v!("native_id_q8_0"),
        Q4_0 => v!("native_id_q4_0"),
        Q4_1 => v!("native_id_q4_1"),
        Q5_0 => v!("native_id_q5_0"),
        Q5_1 => v!("native_id_q5_1"),
        Q2K => v!("native_id_q2k"),
        Q3K => v!("native_id_q3k"),
        Q4K => v!("native_id_q4k"),
        Q5K => v!("native_id_q5k"),
        Q6K => v!("native_id_q6k"),
        Iq4Nl => v!("native_id_iq4nl"),
        Iq4Xs => v!("native_id_iq4xs"),
        Mxfp4 => v!("native_id_mxfp4"),
        Nvfp4 => v!("native_id_nvfp4"),
        Tq1_0 => v!("native_id_tq1_0"),
        Ptq1_0 => v!("native_id_ptq1_0"),
        Q1_0 => v!("native_id_q1_0"),
        Pq1_0 => v!("native_id_pq1_0"),
        Tq2_0 => v!("native_id_tq2_0"),
        Q2_0 => v!("native_id_q2_0"),
        Pq2_0 => v!("native_id_pq2_0"),
        Iq2Xxs => v!("native_id_iq2xxs"),
        Iq2Xs => v!("native_id_iq2xs"),
        Iq2S => v!("native_id_iq2s"),
        Iq3Xxs => v!("native_id_iq3xxs"),
        Iq3S => v!("native_id_iq3s"),
        Iq1S => v!("native_id_iq1s"),
        Iq1M => v!("native_id_iq1m"),
        Bf16 => v!("native_id_bf16"),
        F16 => v!("native_id_f16"),
        F32 => v!("native_id_f32"),
        _ => None,
    }
}

/// The multi-slot id-indexed native GEMV (kernel-cache name + SPIR-V) — the stacked expert
/// tensor read from a `bufferDeviceAddress` arena; `stride` becomes the per-expert BYTE stride
/// applied on the 64-bit pointer (no LUT); the sole weight build. Production dispatches it via
/// [`crate::recorder::Recorder::linear_native_id_multi`] (resident MoE decode).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_idm_build_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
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
    match dtype {
        Q8_0 => v!("native_idm_q8_0"),
        Q4_0 => v!("native_idm_q4_0"),
        Q4_1 => v!("native_idm_q4_1"),
        Q5_0 => v!("native_idm_q5_0"),
        Q5_1 => v!("native_idm_q5_1"),
        Q2K => v!("native_idm_q2k"),
        Q3K => v!("native_idm_q3k"),
        Q4K => v!("native_idm_q4k"),
        Q5K => v!("native_idm_q5k"),
        Q6K => v!("native_idm_q6k"),
        Iq4Nl => v!("native_idm_iq4nl"),
        Iq4Xs => v!("native_idm_iq4xs"),
        Mxfp4 => v!("native_idm_mxfp4"),
        Nvfp4 => v!("native_idm_nvfp4"),
        Tq1_0 => v!("native_idm_tq1_0"),
        Ptq1_0 => v!("native_idm_ptq1_0"),
        Q1_0 => v!("native_idm_q1_0"),
        Pq1_0 => v!("native_idm_pq1_0"),
        Tq2_0 => v!("native_idm_tq2_0"),
        Q2_0 => v!("native_idm_q2_0"),
        Pq2_0 => v!("native_idm_pq2_0"),
        Iq2Xxs => v!("native_idm_iq2xxs"),
        Iq2Xs => v!("native_idm_iq2xs"),
        Iq2S => v!("native_idm_iq2s"),
        Iq3Xxs => v!("native_idm_iq3xxs"),
        Iq3S => v!("native_idm_iq3s"),
        Iq1S => v!("native_idm_iq1s"),
        Iq1M => v!("native_idm_iq1m"),
        Bf16 => v!("native_idm_bf16"),
        F16 => v!("native_idm_f16"),
        F32 => v!("native_idm_f32"),
        _ => None,
    }
}

/// The subgroup multi-slot id GEMV (kernel-cache name + SPIR-V); the sole weight build for this
/// family. Production dispatches it via [`crate::recorder::Recorder::linear_native_id_multi`]'s
/// SG routing (`rows >= 1`, Q5K/Q6K/IQ3S projection band).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_idm_sg_build_spv(
    dtype: infr_core::DType,
    nr: u32,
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
    match (dtype, nr, sg16) {
        (Q6K, 2, false) => v!("native_idm_q6k_sg2"),
        (Q6K, 4, false) => v!("native_idm_q6k_sg4"),
        (Q6K, 8, false) => v!("native_idm_q6k_sg8"),
        (Q6K, 2, true) => v!("native_idm_q6k_sg2_sg16"),
        (Q6K, 4, true) => v!("native_idm_q6k_sg4_sg16"),
        (Q6K, 8, true) => v!("native_idm_q6k_sg8_sg16"),
        (Q5K, 2, false) => v!("native_idm_q5k_sg2"),
        (Q5K, 4, false) => v!("native_idm_q5k_sg4"),
        (Q5K, 8, false) => v!("native_idm_q5k_sg8"),
        (Q5K, 2, true) => v!("native_idm_q5k_sg2_sg16"),
        (Q5K, 4, true) => v!("native_idm_q5k_sg4_sg16"),
        (Q5K, 8, true) => v!("native_idm_q5k_sg8_sg16"),
        (Iq3S, 2, false) => v!("native_idm_iq3s_sg2"),
        (Iq3S, 4, false) => v!("native_idm_iq3s_sg4"),
        (Iq3S, 8, false) => v!("native_idm_iq3s_sg8"),
        (Iq3S, 2, true) => v!("native_idm_iq3s_sg2_sg16"),
        (Iq3S, 4, true) => v!("native_idm_iq3s_sg4_sg16"),
        (Iq3S, 8, true) => v!("native_idm_iq3s_sg8_sg16"),
        (Mxfp4, 2, false) => v!("native_idm_mxfp4_sg2"),
        (Mxfp4, 4, false) => v!("native_idm_mxfp4_sg4"),
        (Mxfp4, 8, false) => v!("native_idm_mxfp4_sg8"),
        (Mxfp4, 2, true) => v!("native_idm_mxfp4_sg2_sg16"),
        (Mxfp4, 4, true) => v!("native_idm_mxfp4_sg4_sg16"),
        (Mxfp4, 8, true) => v!("native_idm_mxfp4_sg8_sg16"),
        (Nvfp4, 2, false) => v!("native_idm_nvfp4_sg2"),
        (Nvfp4, 4, false) => v!("native_idm_nvfp4_sg4"),
        (Nvfp4, 8, false) => v!("native_idm_nvfp4_sg8"),
        (Nvfp4, 2, true) => v!("native_idm_nvfp4_sg2_sg16"),
        (Nvfp4, 4, true) => v!("native_idm_nvfp4_sg4_sg16"),
        (Nvfp4, 8, true) => v!("native_idm_nvfp4_sg8_sg16"),
        _ => None,
    }
}

/// Consecutive output rows computed by one workgroup of `native_mmv_id_multi.comp`.
pub const NATIVE_MMV_IDM_NR: usize = 2;

/// Multi-row int8 `dp4a` id-indexed expert GEMV (`native_mmv_id_multi.comp`): kernel-cache name
/// and SPIR-V for `(dtype, sg16)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_idm_build_spv(
    dtype: infr_core::DType,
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
    match (dtype, sg16) {
        (Q4K, false) => v!("native_mmv_idm_q4k"),
        (Q4K, true) => v!("native_mmv_idm_q4k_sg16"),
        (Q5K, false) => v!("native_mmv_idm_q5k"),
        (Q5K, true) => v!("native_mmv_idm_q5k_sg16"),
        (Q6K, false) => v!("native_mmv_idm_q6k"),
        (Q6K, true) => v!("native_mmv_idm_q6k_sg16"),
        (Q8_0, false) => v!("native_mmv_idm_q8_0"),
        (Q8_0, true) => v!("native_mmv_idm_q8_0_sg16"),
        (Q4_0, false) => v!("native_mmv_idm_q4_0"),
        (Q4_0, true) => v!("native_mmv_idm_q4_0_sg16"),
        (Iq4Nl, false) => v!("native_mmv_idm_iq4nl"),
        (Iq4Nl, true) => v!("native_mmv_idm_iq4nl_sg16"),
        (Mxfp4, false) => v!("native_mmv_idm_mxfp4"),
        (Mxfp4, true) => v!("native_mmv_idm_mxfp4_sg16"),
        (Nvfp4, false) => v!("native_mmv_idm_nvfp4"),
        (Nvfp4, true) => v!("native_mmv_idm_nvfp4_sg16"),
        (Q2_0, false) => v!("native_mmv_idm_q2_0"),
        (Q2_0, true) => v!("native_mmv_idm_q2_0_sg16"),
        (Pq2_0, false) => v!("native_mmv_idm_pq2_0"),
        (Pq2_0, true) => v!("native_mmv_idm_pq2_0_sg16"),
        (Q1_0, false) => v!("native_mmv_idm_q1_0"),
        (Q1_0, true) => v!("native_mmv_idm_q1_0_sg16"),
        (Pq1_0, false) => v!("native_mmv_idm_pq1_0"),
        (Pq1_0, true) => v!("native_mmv_idm_pq1_0_sg16"),
        (Tq1_0, false) => v!("native_mmv_idm_tq1_0"),
        (Tq1_0, true) => v!("native_mmv_idm_tq1_0_sg16"),
        (Ptq1_0, false) => v!("native_mmv_idm_ptq1_0"),
        (Ptq1_0, true) => v!("native_mmv_idm_ptq1_0_sg16"),
        (Tq2_0, false) => v!("native_mmv_idm_tq2_0"),
        (Tq2_0, true) => v!("native_mmv_idm_tq2_0_sg16"),
        _ => None,
    }
}

/// Paged multi-row int8 `dp4a` id-indexed expert GEMV (`native_mmv_id_multi.comp -DPAGED`):
/// kernel-cache name and SPIR-V for `(dtype, sg16)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_mmv_idm_paged_build_spv(
    dtype: infr_core::DType,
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
    match (dtype, sg16) {
        (Q4K, false) => v!("native_mmv_idm_q4k_paged"),
        (Q4K, true) => v!("native_mmv_idm_q4k_paged_sg16"),
        (Q5K, false) => v!("native_mmv_idm_q5k_paged"),
        (Q5K, true) => v!("native_mmv_idm_q5k_paged_sg16"),
        (Q6K, false) => v!("native_mmv_idm_q6k_paged"),
        (Q6K, true) => v!("native_mmv_idm_q6k_paged_sg16"),
        (Q8_0, false) => v!("native_mmv_idm_q8_0_paged"),
        (Q8_0, true) => v!("native_mmv_idm_q8_0_paged_sg16"),
        (Q4_0, false) => v!("native_mmv_idm_q4_0_paged"),
        (Q4_0, true) => v!("native_mmv_idm_q4_0_paged_sg16"),
        (Iq4Nl, false) => v!("native_mmv_idm_iq4nl_paged"),
        (Iq4Nl, true) => v!("native_mmv_idm_iq4nl_paged_sg16"),
        (Mxfp4, false) => v!("native_mmv_idm_mxfp4_paged"),
        (Mxfp4, true) => v!("native_mmv_idm_mxfp4_paged_sg16"),
        (Nvfp4, false) => v!("native_mmv_idm_nvfp4_paged"),
        (Nvfp4, true) => v!("native_mmv_idm_nvfp4_paged_sg16"),
        (Q2_0, false) => v!("native_mmv_idm_q2_0_paged"),
        (Q2_0, true) => v!("native_mmv_idm_q2_0_paged_sg16"),
        (Pq2_0, false) => v!("native_mmv_idm_pq2_0_paged"),
        (Pq2_0, true) => v!("native_mmv_idm_pq2_0_paged_sg16"),
        (Q1_0, false) => v!("native_mmv_idm_q1_0_paged"),
        (Q1_0, true) => v!("native_mmv_idm_q1_0_paged_sg16"),
        (Pq1_0, false) => v!("native_mmv_idm_pq1_0_paged"),
        (Pq1_0, true) => v!("native_mmv_idm_pq1_0_paged_sg16"),
        (Tq1_0, false) => v!("native_mmv_idm_tq1_0_paged"),
        (Tq1_0, true) => v!("native_mmv_idm_tq1_0_paged_sg16"),
        (Ptq1_0, false) => v!("native_mmv_idm_ptq1_0_paged"),
        (Ptq1_0, true) => v!("native_mmv_idm_ptq1_0_paged_sg16"),
        (Tq2_0, false) => v!("native_mmv_idm_tq2_0_paged"),
        (Tq2_0, true) => v!("native_mmv_idm_tq2_0_paged_sg16"),
        _ => None,
    }
}
