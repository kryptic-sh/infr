//! Cooperative-matrix GEMM (the production matmul primitive). Uses the GLSL coopmat shader
//! compiled by the build script. f16 inputs, f32 accumulate/output. v1 requires m,n,k multiples of
//! 16.
//!
//! The GEMM kernels: coopmat, warp-tile, int8, fp8 and packed-dot prefill builds, their tile
//! shapes and name tables.

use super::*;
use crate::caps::I8cmLayout;

// Generated `native_gemm_spv(name) -> &'static [u32]`: resident dense-GEMM kernel name to
// its `-DSTREAMED` arena-addressed twin (see build/codegen.rs and the Recorder's `matmul_native_*`
// streamed remap). Uses `spv_words`/`OnceLock` from this module scope.
include!(concat!(env!("OUT_DIR"), "/native_gemm_map.rs"));

/// Whether the opt-in `VK_NV_cooperative_matrix2` epilogue variant of the FP8 cooperative-matrix
/// Q8_0 prefill GEMM (`native_gemm_f8cm_cm2_q8_0{,_n128}`) may dispatch.
pub fn f8cm_coopmat2_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> bool {
    caps.f8_coopmat() && caps.coopmat2 && tuning.gemm_f8cm_enabled && tuning.gemm_f8cm_coopmat2
}

/// Whether the opt-in `VK_NV_cooperative_matrix2` workgroup-scope F16 projection GEMM
/// (`native_gemm_cm2_f16{,_srow}`) may dispatch.
pub fn f16_coopmat2_gemm_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> bool {
    caps.coopmat2 && caps.f16_coopmat() && tuning.gemm_float_coopmat && tuning.gemm_f8cm_coopmat2
}

/// Whether the opt-in `VK_NV_cooperative_matrix2` workgroup-scope BF16 projection GEMM
/// (`native_gemm_cm2_bf16{,_srow}`) may dispatch.
#[allow(
    dead_code,
    reason = "opt-in BF16 coopmat2 GEMM ready for hardware validation; called in unit tests"
)]
pub fn bf16_coopmat2_gemm_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> bool {
    caps.coopmat2 && caps.bf16_coopmat() && tuning.gemm_float_coopmat && tuning.gemm_f8cm_coopmat2
}

/// SPIR-V (kernel-cache name + words) for `native_gemm_f16.comp -DUSE_CM2` (`srow = false`) and
/// its `-DACT_SCALE` row-scaled twin (`srow = true`).
pub fn native_gemm_f16_cm2_spv(srow: bool) -> (&'static str, &'static [u32]) {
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
    if srow {
        v!("native_gemm_cm2_f16_srow")
    } else {
        v!("native_gemm_cm2_f16")
    }
}

/// SPIR-V (kernel-cache name + words) for `native_gemm_f16.comp -DUSE_CM2 -DFMT_BF16`
/// (`srow = false`) and its `-DACT_SCALE` row-scaled twin (`srow = true`).
#[allow(
    dead_code,
    reason = "opt-in BF16 coopmat2 GEMM ready for hardware validation; called in unit tests"
)]
pub fn native_gemm_bf16_cm2_spv(srow: bool) -> (&'static str, &'static [u32]) {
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
    if srow {
        v!("native_gemm_cm2_bf16_srow")
    } else {
        v!("native_gemm_cm2_bf16")
    }
}

/// Whether the opt-in `VK_NV_cooperative_matrix2` per-element-rescale K-quant (`Q4_K` / `Q6_K`)
/// int8 coopmat GEMM (`native_gemm_i8cm_cm2_{q4k,q6k}{,_res}`) may dispatch.
pub fn i8cm_kq_coopmat2_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    dtype: infr_core::DType,
) -> bool {
    caps.coopmat2
        && caps.i8_coopmat()
        && tuning.i8cm_kq_enabled
        && tuning.gemm_f8cm_coopmat2
        && matches!(dtype, infr_core::DType::Q4K | infr_core::DType::Q6K)
}

/// SPIR-V (kernel-cache name + words) for `native_gemm_i8cm_kq.comp -DUSE_CM2` (`Q4_K` / `Q6_K`,
/// optional `-DUSE_RES`). Layout-independent via `coopMatPerElementNV`.
pub fn native_gemm_i8cm_cm2_kq_spv(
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
    use infr_core::DType::{Q4K, Q6K};
    Some(match (dtype, res) {
        (Q4K, false) => v!("native_gemm_i8cm_cm2_q4k"),
        (Q4K, true) => v!("native_gemm_i8cm_cm2_q4k_res"),
        (Q6K, false) => v!("native_gemm_i8cm_cm2_q6k"),
        (Q6K, true) => v!("native_gemm_i8cm_cm2_q6k_res"),
        _ => return None,
    })
}

/// Whether the opt-in `VK_NV_cooperative_matrix2` per-element-rescale K-quant (`Q4_K` / `Q6_K`)
/// MoE expert GEMM (`native_gemm_i8cm_cm2_{q4k,q6k}_xp{,32}`) may dispatch.
pub fn moe_i8cm_kq_coopmat2_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    dtype: infr_core::DType,
) -> bool {
    caps.coopmat2
        && caps.i8_coopmat()
        && tuning.moe_coopmat_experts
        && tuning.gemm_f8cm_coopmat2
        && matches!(dtype, infr_core::DType::Q4K | infr_core::DType::Q6K)
}

/// SPIR-V (kernel-cache name + words) for `native_gemm_i8cm_kq.comp -DEXPERT_GRID -DUSE_CM2`
/// (`Q4_K` / `Q6_K`, `BM=64` or `BM=32`).
pub fn native_gemm_i8cm_cm2_kq_xp_spv(
    dtype: infr_core::DType,
    bm32: bool,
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
    use infr_core::DType::{Q4K, Q6K};
    Some(match (dtype, bm32) {
        (Q4K, false) => v!("native_gemm_i8cm_cm2_q4k_xp"),
        (Q4K, true) => v!("native_gemm_i8cm_cm2_q4k_xp32"),
        (Q6K, false) => v!("native_gemm_i8cm_cm2_q6k_xp"),
        (Q6K, true) => v!("native_gemm_i8cm_cm2_q6k_xp32"),
        _ => return None,
    })
}
/// The `-DSTREAMED` dense tiled dp4a (mmq) GEMM (kernel-cache name + SPIR-V) — the weight read from
/// a `bufferDeviceAddress` arena; the sole weight build for the dense mmq set. Production
/// dispatches it via [`crate::recorder::Recorder::matmul_mmq_at`] (the adapter's
/// `nc_prefill_gemm`, with a resident weight's BDA or a streamed slot's arena base);
/// [`crate::recorder::Recorder::matmul_mmq`] is the bound-buffer wrapper the parity tests use. The
/// `_xp*` EXPERT_GRID twins are also emitted (same gate in build/main.rs) but get their lookup when
/// the expert router grows an `arena: Option<u64>` arm at integration time.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_mmq_dense_spv(
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, res) {
        (Q4K, false) => spv!("native_gemm_mmq_q4k_streamed"),
        (Q4K, true) => spv!("native_gemm_mmq_q4k_res"),
        (Q6K, false) => spv!("native_gemm_mmq_q6k_streamed"),
        (Q6K, true) => spv!("native_gemm_mmq_q6k_res"),
        (Q8_0, false) => spv!("native_gemm_mmq_q8_0"),
        (Q8_0, true) => spv!("native_gemm_mmq_q8_0_res"),
        (Q5_0, false) => spv!("native_gemm_mmq_q5_0"),
        (Q5_0, true) => spv!("native_gemm_mmq_q5_0_res"),
        (Q5K, false) => spv!("native_gemm_mmq_q5k"),
        (Q5K, true) => spv!("native_gemm_mmq_q5k_res"),
        (Q5_1, false) => spv!("native_gemm_mmq_q5_1"),
        (Q5_1, true) => spv!("native_gemm_mmq_q5_1_res"),
        (Q2K, false) => spv!("native_gemm_mmq_q2_k"),
        (Q2K, true) => spv!("native_gemm_mmq_q2_k_res"),
        (Q3K, false) => spv!("native_gemm_mmq_q3_k"),
        (Q3K, true) => spv!("native_gemm_mmq_q3_k_res"),
        (Q4_0, false) => spv!("native_gemm_mmq_q4_0"),
        (Q4_0, true) => spv!("native_gemm_mmq_q4_0_res"),
        (Q4_1, false) => spv!("native_gemm_mmq_q4_1"),
        (Q4_1, true) => spv!("native_gemm_mmq_q4_1_res"),
        (Iq4Nl, false) => spv!("native_gemm_mmq_iq4_nl"),
        (Iq4Nl, true) => spv!("native_gemm_mmq_iq4_nl_res"),
        (Iq4Xs, false) => spv!("native_gemm_mmq_iq4_xs"),
        (Iq4Xs, true) => spv!("native_gemm_mmq_iq4_xs_res"),
        (Iq2S, false) => spv!("native_gemm_mmq_iq2_s"),
        (Iq2S, true) => spv!("native_gemm_mmq_iq2_s_res"),
        (Iq3S, false) => spv!("native_gemm_mmq_iq3_s"),
        (Iq3S, true) => spv!("native_gemm_mmq_iq3_s_res"),
        (Iq2Xxs, false) => spv!("native_gemm_mmq_iq2_xxs"),
        (Iq2Xxs, true) => spv!("native_gemm_mmq_iq2_xxs_res"),
        (Iq2Xs, false) => spv!("native_gemm_mmq_iq2_xs"),
        (Iq2Xs, true) => spv!("native_gemm_mmq_iq2_xs_res"),
        (Iq3Xxs, false) => spv!("native_gemm_mmq_iq3_xxs"),
        (Iq3Xxs, true) => spv!("native_gemm_mmq_iq3_xxs_res"),
        (Iq1S, false) => spv!("native_gemm_mmq_iq1_s"),
        (Iq1S, true) => spv!("native_gemm_mmq_iq1_s_res"),
        (Iq1M, false) => spv!("native_gemm_mmq_iq1_m"),
        (Iq1M, true) => spv!("native_gemm_mmq_iq1_m_res"),
        (Mxfp4, false) => spv!("native_gemm_mmq_mxfp4"),
        (Mxfp4, true) => spv!("native_gemm_mmq_mxfp4_res"),
        (Nvfp4, false) => spv!("native_gemm_mmq_nvfp4"),
        (Nvfp4, true) => spv!("native_gemm_mmq_nvfp4_res"),
        (Q2_0, false) => spv!("native_gemm_mmq_q2_0"),
        (Q2_0, true) => spv!("native_gemm_mmq_q2_0_res"),
        (Pq2_0, false) => spv!("native_gemm_mmq_pq2_0"),
        (Pq2_0, true) => spv!("native_gemm_mmq_pq2_0_res"),
        (Q1_0, false) => spv!("native_gemm_mmq_q1_0"),
        (Q1_0, true) => spv!("native_gemm_mmq_q1_0_res"),
        (Pq1_0, false) => spv!("native_gemm_mmq_pq1_0"),
        (Pq1_0, true) => spv!("native_gemm_mmq_pq1_0_res"),
        (Tq1_0, false) => spv!("native_gemm_mmq_tq1_0"),
        (Tq1_0, true) => spv!("native_gemm_mmq_tq1_0_res"),
        (Ptq1_0, false) => spv!("native_gemm_mmq_ptq1_0"),
        (Ptq1_0, true) => spv!("native_gemm_mmq_ptq1_0_res"),
        (Tq2_0, false) => spv!("native_gemm_mmq_tq2_0"),
        (Tq2_0, true) => spv!("native_gemm_mmq_tq2_0_res"),
        _ => return None,
    })
}
/// SPIR-V (kernel-cache name + words) for [`native_gemm_fma_kernel_name`]'s pick; the sole weight
/// build — production dispatches it via [`crate::recorder::Recorder::matmul_fma_at`] (the
/// adapter's `nc_prefill_gemm`, resident or streamed); [`crate::recorder::Recorder::matmul_fma`]
/// is the bound-buffer wrapper the parity tests use.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_fma_spv(
    dtype: infr_core::DType,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, res) {
        (F16, false) => spv!("native_gemm_fma_f16"),
        (F16, true) => spv!("native_gemm_fma_f16_res"),
        (Bf16, false) => spv!("native_gemm_fma_bf16"),
        (Bf16, true) => spv!("native_gemm_fma_bf16_res"),
        (F32, false) => spv!("native_gemm_fma_f32"),
        (F32, true) => spv!("native_gemm_fma_f32_res"),
        _ => return None,
    })
}
/// Output rows per workgroup of the wide float FMA prefill GEMM (`native_gemm_fma.comp`
/// `-DWIDE`'s `BM`): the grid's row tiles are counted in it.
pub const FMA_WIDE_BM: usize = 128;
/// k elements that GEMM stages per pass (its `BK`).
pub(super) const FMA_WIDE_BK: usize = 32;
/// That GEMM's tile widths (its `-DBN` builds), narrowest first.
pub const FMA_WIDE_BN: [usize; 2] = [64, 128];

/// Shared memory, in bytes, a wide `native_gemm_fma` (`-DWIDE`) build of tile width `bn`
/// declares: a `BK`-deep f32 tile of activations (`BM` wide) and one of unpacked weights (`bn`
/// wide). A device whose `maxComputeSharedMemorySize` is below it cannot build that pipeline.
/// `fma_wide_shared_matches_shader` reads the declarations back out of the shader.
pub const fn native_gemm_fma_wide_shared_bytes(bn: usize) -> u32 {
    (FMA_WIDE_BK * (FMA_WIDE_BM + bn) * std::mem::size_of::<f32>()) as u32
}

/// SPIR-V (kernel-cache name + words) for the wide float FMA prefill GEMM
/// (`native_gemm_fma.comp` `-DWIDE`), tiled [`FMA_WIDE_BM`]` x bn`; `None` for dtypes or tile
/// widths without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_fma_wide_spv(
    dtype: infr_core::DType,
    bn: usize,
    res: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, bn, res) {
        (F16, 64, false) => spv!("native_gemm_fma_wide_f16_t64"),
        (F16, 64, true) => spv!("native_gemm_fma_wide_f16_t64_res"),
        (F16, 128, false) => spv!("native_gemm_fma_wide_f16_t128"),
        (F16, 128, true) => spv!("native_gemm_fma_wide_f16_t128_res"),
        (Bf16, 64, false) => spv!("native_gemm_fma_wide_bf16_t64"),
        (Bf16, 64, true) => spv!("native_gemm_fma_wide_bf16_t64_res"),
        (Bf16, 128, false) => spv!("native_gemm_fma_wide_bf16_t128"),
        (Bf16, 128, true) => spv!("native_gemm_fma_wide_bf16_t128_res"),
        (F32, 64, false) => spv!("native_gemm_fma_wide_f32_t64"),
        (F32, 64, true) => spv!("native_gemm_fma_wide_f32_t64_res"),
        (F32, 128, false) => spv!("native_gemm_fma_wide_f32_t128"),
        (F32, 128, true) => spv!("native_gemm_fma_wide_f32_t128_res"),
        _ => return None,
    })
}
/// SPIR-V (kernel-cache name + words) of the fused self-conditioning softmax GEMM
/// ([`Op::SoftmaxLinear`](infr_core::graph::Op::SoftmaxLinear)): the wide float FMA tile on an
/// f16 weight (`native_gemm_fma.comp` `-DWIDE -DFMT_F16 -DSC_SOFT`) at tile width `bn`; `None`
/// for a width without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_fma_wide_sc_spv(bn: usize) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    Some(match bn {
        64 => spv!("native_gemm_fma_wide_f16_t64_sc"),
        128 => spv!("native_gemm_fma_wide_f16_t128_sc"),
        _ => return None,
    })
}
/// Output rows per workgroup of the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`'s `BM`):
/// the grid's row tiles are counted in it.
pub const KQ_FMA_BM: usize = 128;
/// Output rows per workgroup of the batched-MoE expert builds of `native_gemm_kq_fma.comp`:
/// standard (`_xp`/`_xpg`, `BM_TILE=64`) and short (`_xp32`/`_xpg32`, `BM_TILE=32`).
pub const KQ_FMA_EXPERT_BM: usize = 64;
pub const KQ_FMA_EXPERT_BM_SMALL: usize = 32;
/// k elements that GEMM stages per pass (its `BK`).
pub const KQ_FMA_BK: usize = 32;
/// That GEMM's tile widths (its `-DBN` builds), narrowest first.
pub const KQ_FMA_BN: [usize; 2] = [64, 128];

/// Shared memory, in bytes, a `native_gemm_kq_fma` build of tile width `bn` declares: a `BK`-deep
/// f32 tile of activations (`BM` wide) and one of dequantized weights (`bn` wide). A device whose
/// `maxComputeSharedMemorySize` is below it cannot build that pipeline.
/// `kq_fma_shared_matches_shader` reads the declarations back out of the shader.
pub const fn native_gemm_kq_fma_shared_bytes(bn: usize) -> u32 {
    native_gemm_kq_fma_expert_shared_bytes(KQ_FMA_BM, bn)
}

/// Shared memory, in bytes, a `native_gemm_kq_fma` build of row tile `bm` and column tile `bn`
/// declares (`As[BK][bm/4]` + `Ws[BK][bn/4]` of `vec4`).
pub const fn native_gemm_kq_fma_expert_shared_bytes(bm: usize, bn: usize) -> u32 {
    (KQ_FMA_BK * (bm + bn) * std::mem::size_of::<f32>()) as u32
}

/// SPIR-V (kernel-cache name + words) for the batched-MoE expert-grid builds of
/// `native_gemm_kq_fma.comp` (`-DEXPERT_GRID`, resident and `-DPAGED`): `bm` in `{64, 32}`, `bn`
/// in `{64, 128}` (`bn = 128` is resident Q4_K / Q6_K only); `None` for any other combination.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_kq_fma_expert_spv(
    dtype: infr_core::DType,
    bm: usize,
    bn: usize,
    paged: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, bm, bn, paged) {
        (Q4K, 64, 64, false) => spv!("native_gemm_kq_fma_q4k_xp"),
        (Q4K, 32, 64, false) => spv!("native_gemm_kq_fma_q4k_xp32"),
        (Q4K, 64, 128, false) => spv!("native_gemm_kq_fma_q4k_xp128"),
        (Q4K, 32, 128, false) => spv!("native_gemm_kq_fma_q4k_xp32w"),
        (Q4K, 64, 64, true) => spv!("native_gemm_kq_fma_q4k_xpg"),
        (Q4K, 32, 64, true) => spv!("native_gemm_kq_fma_q4k_xpg32"),
        (Q6K, 64, 64, false) => spv!("native_gemm_kq_fma_q6k_xp"),
        (Q6K, 32, 64, false) => spv!("native_gemm_kq_fma_q6k_xp32"),
        (Q6K, 64, 128, false) => spv!("native_gemm_kq_fma_q6k_xp128"),
        (Q6K, 32, 128, false) => spv!("native_gemm_kq_fma_q6k_xp32w"),
        (Q6K, 64, 64, true) => spv!("native_gemm_kq_fma_q6k_xpg"),
        (Q6K, 32, 64, true) => spv!("native_gemm_kq_fma_q6k_xpg32"),
        (Q4_0, 64, 64, false) => spv!("native_gemm_kq_fma_q4_0_xp"),
        (Q4_0, 32, 64, false) => spv!("native_gemm_kq_fma_q4_0_xp32"),
        (Q4_0, 64, 64, true) => spv!("native_gemm_kq_fma_q4_0_xpg"),
        (Q4_0, 32, 64, true) => spv!("native_gemm_kq_fma_q4_0_xpg32"),
        (Q5_0, 64, 64, false) => spv!("native_gemm_kq_fma_q5_0_xp"),
        (Q5_0, 32, 64, false) => spv!("native_gemm_kq_fma_q5_0_xp32"),
        (Q5_0, 64, 64, true) => spv!("native_gemm_kq_fma_q5_0_xpg"),
        (Q5_0, 32, 64, true) => spv!("native_gemm_kq_fma_q5_0_xpg32"),
        (Q8_0, 64, 64, false) => spv!("native_gemm_kq_fma_q8_0_xp"),
        (Q8_0, 32, 64, false) => spv!("native_gemm_kq_fma_q8_0_xp32"),
        (Q8_0, 64, 64, true) => spv!("native_gemm_kq_fma_q8_0_xpg"),
        (Q8_0, 32, 64, true) => spv!("native_gemm_kq_fma_q8_0_xpg32"),
        (Q4_1, 64, 64, false) => spv!("native_gemm_kq_fma_q4_1_xp"),
        (Q4_1, 32, 64, false) => spv!("native_gemm_kq_fma_q4_1_xp32"),
        (Q4_1, 64, 64, true) => spv!("native_gemm_kq_fma_q4_1_xpg"),
        (Q4_1, 32, 64, true) => spv!("native_gemm_kq_fma_q4_1_xpg32"),
        (Q5_1, 64, 64, false) => spv!("native_gemm_kq_fma_q5_1_xp"),
        (Q5_1, 32, 64, false) => spv!("native_gemm_kq_fma_q5_1_xp32"),
        (Q5_1, 64, 64, true) => spv!("native_gemm_kq_fma_q5_1_xpg"),
        (Q5_1, 32, 64, true) => spv!("native_gemm_kq_fma_q5_1_xpg32"),
        (Iq4Nl, 64, 64, false) => spv!("native_gemm_kq_fma_iq4_nl_xp"),
        (Iq4Nl, 32, 64, false) => spv!("native_gemm_kq_fma_iq4_nl_xp32"),
        (Iq4Nl, 64, 64, true) => spv!("native_gemm_kq_fma_iq4_nl_xpg"),
        (Iq4Nl, 32, 64, true) => spv!("native_gemm_kq_fma_iq4_nl_xpg32"),
        (Q5K, 64, 64, false) => spv!("native_gemm_kq_fma_q5k_xp"),
        (Q5K, 32, 64, false) => spv!("native_gemm_kq_fma_q5k_xp32"),
        (Q5K, 64, 64, true) => spv!("native_gemm_kq_fma_q5k_xpg"),
        (Q5K, 32, 64, true) => spv!("native_gemm_kq_fma_q5k_xpg32"),
        (Q3K, 64, 64, false) => spv!("native_gemm_kq_fma_q3k_xp"),
        (Q3K, 32, 64, false) => spv!("native_gemm_kq_fma_q3k_xp32"),
        (Q3K, 64, 64, true) => spv!("native_gemm_kq_fma_q3k_xpg"),
        (Q3K, 32, 64, true) => spv!("native_gemm_kq_fma_q3k_xpg32"),
        (Q2K, 64, 64, false) => spv!("native_gemm_kq_fma_q2k_xp"),
        (Q2K, 32, 64, false) => spv!("native_gemm_kq_fma_q2k_xp32"),
        (Q2K, 64, 64, true) => spv!("native_gemm_kq_fma_q2k_xpg"),
        (Q2K, 32, 64, true) => spv!("native_gemm_kq_fma_q2k_xpg32"),
        (Iq4Xs, 64, 64, false) => spv!("native_gemm_kq_fma_iq4_xs_xp"),
        (Iq4Xs, 32, 64, false) => spv!("native_gemm_kq_fma_iq4_xs_xp32"),
        (Iq4Xs, 64, 64, true) => spv!("native_gemm_kq_fma_iq4_xs_xpg"),
        (Iq4Xs, 32, 64, true) => spv!("native_gemm_kq_fma_iq4_xs_xpg32"),
        (Q2_0, 64, 64, false) => spv!("native_gemm_kq_fma_q2_0_xp"),
        (Q2_0, 32, 64, false) => spv!("native_gemm_kq_fma_q2_0_xp32"),
        (Q2_0, 64, 64, true) => spv!("native_gemm_kq_fma_q2_0_xpg"),
        (Q2_0, 32, 64, true) => spv!("native_gemm_kq_fma_q2_0_xpg32"),
        (Pq2_0, 64, 64, false) => spv!("native_gemm_kq_fma_pq2_0_xp"),
        (Pq2_0, 32, 64, false) => spv!("native_gemm_kq_fma_pq2_0_xp32"),
        (Pq2_0, 64, 64, true) => spv!("native_gemm_kq_fma_pq2_0_xpg"),
        (Pq2_0, 32, 64, true) => spv!("native_gemm_kq_fma_pq2_0_xpg32"),
        _ => return None,
    })
}

/// SPIR-V (kernel-cache name + words) for the fp32 K-quant prefill GEMM
/// (`native_gemm_kq_fma.comp`), tiled [`KQ_FMA_BM`]` x bn`, weights dequantized in-shader; `None`
/// for dtypes or tile widths without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_kq_fma_spv(
    dtype: infr_core::DType,
    bn: usize,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, bn) {
        (Q4_0, 64) => spv!("native_gemm_kq_fma_q4_0_t64"),
        (Q4_0, 128) => spv!("native_gemm_kq_fma_q4_0_t128"),
        (Q4K, 64) => spv!("native_gemm_kq_fma_q4k_t64"),
        (Q4K, 128) => spv!("native_gemm_kq_fma_q4k_t128"),
        (Q6K, 64) => spv!("native_gemm_kq_fma_q6k_t64"),
        (Q6K, 128) => spv!("native_gemm_kq_fma_q6k_t128"),
        (Q5K, 64) => spv!("native_gemm_kq_fma_q5k_t64"),
        (Q5K, 128) => spv!("native_gemm_kq_fma_q5k_t128"),
        (Q3K, 64) => spv!("native_gemm_kq_fma_q3k_t64"),
        (Q3K, 128) => spv!("native_gemm_kq_fma_q3k_t128"),
        (Q2K, 64) => spv!("native_gemm_kq_fma_q2k_t64"),
        (Q2K, 128) => spv!("native_gemm_kq_fma_q2k_t128"),
        (Iq4Xs, 64) => spv!("native_gemm_kq_fma_iq4_xs_t64"),
        (Iq4Xs, 128) => spv!("native_gemm_kq_fma_iq4_xs_t128"),
        (Q5_0, 64) => spv!("native_gemm_kq_fma_q5_0_t64"),
        (Q5_0, 128) => spv!("native_gemm_kq_fma_q5_0_t128"),
        (Q8_0, 64) => spv!("native_gemm_kq_fma_q8_0_t64"),
        (Q8_0, 128) => spv!("native_gemm_kq_fma_q8_0_t128"),
        (Q4_1, 64) => spv!("native_gemm_kq_fma_q4_1_t64"),
        (Q4_1, 128) => spv!("native_gemm_kq_fma_q4_1_t128"),
        (Q5_1, 64) => spv!("native_gemm_kq_fma_q5_1_t64"),
        (Q5_1, 128) => spv!("native_gemm_kq_fma_q5_1_t128"),
        (Iq4Nl, 64) => spv!("native_gemm_kq_fma_iq4_nl_t64"),
        (Iq4Nl, 128) => spv!("native_gemm_kq_fma_iq4_nl_t128"),
        (Q2_0, 64) => spv!("native_gemm_kq_fma_q2_0_t64"),
        (Q2_0, 128) => spv!("native_gemm_kq_fma_q2_0_t128"),
        (Pq2_0, 64) => spv!("native_gemm_kq_fma_pq2_0_t64"),
        (Pq2_0, 128) => spv!("native_gemm_kq_fma_pq2_0_t128"),
        _ => return None,
    })
}
/// Whether `native_gemm_kq_fma` has a build for `dtype` at every tile width; linear.rs's
/// `kernel_name_gate_matches_spv_source` holds it to [`native_gemm_kq_fma_spv`].
#[cfg(test)]
pub fn native_gemm_kq_fma_supported(dtype: infr_core::DType) -> bool {
    native_gemm_kq_fma_block(dtype).is_some()
}

/// The k elements a `native_gemm_kq_fma` weight block spans along a row, for a `dtype` it has a
/// build for: what the tile's `in_f`, weight offset and each split-K slice must be multiples of.
/// The 32-element formats' block is the kernel's staging depth ([`KQ_FMA_BK`]), so their slices
/// need no larger alignment.
pub fn native_gemm_kq_fma_block(dtype: infr_core::DType) -> Option<usize> {
    use infr_core::DType::*;
    match dtype {
        Q4K | Q5K | Q6K | Q3K | Q2K | Iq4Xs => Some(256),
        Pq2_0 => Some(128),
        Q2_0 => Some(64),
        Q4_0 | Q5_0 | Q8_0 | Q4_1 | Q5_1 | Iq4Nl => Some(KQ_FMA_BK),
        _ => None,
    }
}
/// SPIR-V for the non-coopmat float-weight prefill GEMM (the "fma-warp" tier, see
/// `native_gemm_fma.comp`): shared-memory fma warptile for f16/bf16/f32 weights on devices
/// without a usable f16 coopmat (the adapter's `nc_fma`). Returns the kernel-cache NAME (SPIR-V via
/// [`native_gemm_fma_spv`]);
/// `None` for any other dtype.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_fma_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V table the recorder loads, so the gate cannot name a missing build.
    native_gemm_fma_spv(dtype, false).map(|(name, _)| name)
}
/// `(kernel cache name, spv)` of one of the int8 coopmat GEMM builds named `$name`: the default
/// build for [`I8cmLayout::Rdna3Interleaved`], its `_gfx12` twin (`-DI8CM_GFX12`, build/main.rs)
/// for [`I8cmLayout::Gfx12Blocked`]. The two names differ, so the kernel cache never hands one
/// layout's pipeline to the other.
macro_rules! i8cm_spv {
    ($layout:expr, $name:literal) => {{
        match $layout {
            I8cmLayout::Rdna3Interleaved => {
                const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
                static S: OnceLock<Vec<u32>> = OnceLock::new();
                ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
            }
            I8cmLayout::Gfx12Blocked => {
                const NAME: &str = concat!($name, "_gfx12");
                const BYTES: &[u8] =
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_gfx12.spv"));
                static S: OnceLock<Vec<u32>> = OnceLock::new();
                (NAME, S.get_or_init(|| spv_words(BYTES)).as_slice())
            }
        }
    }};
}
/// SPIR-V for the int8 cooperative-matrix (WMMA) prefill GEMM, Q8_0 only — measurement kernel
/// gated behind `gemm.i8_coopmat_q8` (see `native_gemm_i8cm_q8_0.comp` for the design doc), in
/// the build that reads `layout`: `(kernel cache name, spv)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_i8cm_q8_0_spv(layout: I8cmLayout) -> (&'static str, &'static [u32]) {
    i8cm_spv!(layout, "native_gemm_i8cm_q8_0")
}
/// `-DSTREAMED` twin of [`native_gemm_i8cm_q8_0_spv`]: the raw Q8_0 weight bytes read through an
/// inline 64-bit buffer_reference into the resident arena instead of the bound binding-2 SSBO —
/// see the shader's STREAMED doc. Parity-test entry (the `-DROW_SCALE` twin
/// `native_gemm_i8cm_q8_0_rowscale_streamed.spv` also compiles — same `rb()`/`NW()` seam, only the
/// activation-scale binding differs — but isn't wired into Rust yet; covered by composition).
#[cfg(any(test, feature = "parity"))]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_i8cm_q8_0_streamed_spv(layout: I8cmLayout) -> (&'static str, &'static [u32]) {
    match layout {
        I8cmLayout::Rdna3Interleaved => {
            const BYTES: &[u8] = include_bytes!(concat!(
                env!("OUT_DIR"),
                "/native_gemm_i8cm_q8_0_streamed.spv"
            ));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                "native_gemm_i8cm_q8_0_streamed",
                S.get_or_init(|| spv_words(BYTES)),
            )
        }
        I8cmLayout::Gfx12Blocked => {
            const BYTES: &[u8] = include_bytes!(concat!(
                env!("OUT_DIR"),
                "/native_gemm_i8cm_q8_0_gfx12_streamed.spv"
            ));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                "native_gemm_i8cm_q8_0_gfx12_streamed",
                S.get_or_init(|| spv_words(BYTES)),
            )
        }
    }
}
/// SPIR-V for the row-wise (whole-K) activation quant pass — int8-coopmat GEMM
/// "Idea 2" measurement variant (see `quant_q8_row.comp`), gated behind `INFR_I8_ROW_SCALE=1`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn quant_q8_row_spv() -> &'static [u32] {
    const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_q8_row.spv"));
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    S.get_or_init(|| spv_words(BYTES))
}
/// Workgroup tile of the int8 cooperative-matrix K-quant prefill GEMM
/// (`native_gemm_i8cm_kq.comp`). The extents MIRROR the `-DTILE_*` defines of the matching
/// builds in `build/shaders/gemm.rs`; `i8cm_kq_tiles_match_build` fails if they drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum I8cmTile {
    /// 128 tokens x 128 weight rows, two k blocks per stage, 512 threads.
    L,
    /// 64 tokens x 64 weight rows, four k blocks per stage, 128 threads.
    M,
}

impl I8cmTile {
    /// Tokens (output rows) per workgroup.
    pub(crate) fn tokens(self) -> usize {
        match self {
            Self::L => 128,
            Self::M => 64,
        }
    }
    /// Weight rows (output columns) per workgroup.
    pub(crate) fn rows(self) -> usize {
        match self {
            Self::L => 128,
            Self::M => 64,
        }
    }
    /// 32-element k blocks staged per step; `k / 32` must be a multiple of it.
    pub(crate) fn k_blocks(self) -> usize {
        match self {
            Self::L => 2,
            Self::M => 4,
        }
    }
}

/// SPIR-V for the int8 cooperative-matrix K-quant (`Q2_K`–`Q6_K`) / `Q2_0` / `IQ4_NL` / `IQ4_XS` /
/// legacy (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`) prefill GEMM (`native_gemm_i8cm_kq.comp`):
/// `(kernel cache name, spv)` for `dtype` at `tile` in the build that reads `layout`, `None` for a
/// dtype it has no build for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_i8cm_kq_spv(
    dtype: infr_core::DType,
    tile: I8cmTile,
    layout: I8cmLayout,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {
            i8cm_spv!(layout, $name)
        };
    }
    use infr_core::DType::*;
    Some(match (dtype, tile) {
        (Q4K, I8cmTile::L) => spv!("native_gemm_i8cm_q4k_l"),
        (Q4K, I8cmTile::M) => spv!("native_gemm_i8cm_q4k_m"),
        (Q5K, I8cmTile::L) => spv!("native_gemm_i8cm_q5k_l"),
        (Q5K, I8cmTile::M) => spv!("native_gemm_i8cm_q5k_m"),
        (Q6K, I8cmTile::L) => spv!("native_gemm_i8cm_q6k_l"),
        (Q6K, I8cmTile::M) => spv!("native_gemm_i8cm_q6k_m"),
        (Q3K, I8cmTile::L) => spv!("native_gemm_i8cm_q3k_l"),
        (Q3K, I8cmTile::M) => spv!("native_gemm_i8cm_q3k_m"),
        (Q2K, I8cmTile::L) => spv!("native_gemm_i8cm_q2k_l"),
        (Q2K, I8cmTile::M) => spv!("native_gemm_i8cm_q2k_m"),
        (Q2_0, I8cmTile::L) => spv!("native_gemm_i8cm_q2_0_l"),
        (Q2_0, I8cmTile::M) => spv!("native_gemm_i8cm_q2_0_m"),
        (Pq2_0, I8cmTile::L) => spv!("native_gemm_i8cm_pq2_0_l"),
        (Pq2_0, I8cmTile::M) => spv!("native_gemm_i8cm_pq2_0_m"),
        (Q8_0, I8cmTile::L) => spv!("native_gemm_i8cm_q8_0_l"),
        (Q8_0, I8cmTile::M) => spv!("native_gemm_i8cm_q8_0_m"),
        (Q4_0, I8cmTile::L) => spv!("native_gemm_i8cm_q4_0_l"),
        (Q4_0, I8cmTile::M) => spv!("native_gemm_i8cm_q4_0_m"),
        (Q4_1, I8cmTile::L) => spv!("native_gemm_i8cm_q4_1_l"),
        (Q4_1, I8cmTile::M) => spv!("native_gemm_i8cm_q4_1_m"),
        (Q5_0, I8cmTile::L) => spv!("native_gemm_i8cm_q5_0_l"),
        (Q5_0, I8cmTile::M) => spv!("native_gemm_i8cm_q5_0_m"),
        (Q5_1, I8cmTile::L) => spv!("native_gemm_i8cm_q5_1_l"),
        (Q5_1, I8cmTile::M) => spv!("native_gemm_i8cm_q5_1_m"),
        (Iq4Nl, I8cmTile::L) => spv!("native_gemm_i8cm_iq4_nl_l"),
        (Iq4Nl, I8cmTile::M) => spv!("native_gemm_i8cm_iq4_nl_m"),
        (Iq4Xs, I8cmTile::L) => spv!("native_gemm_i8cm_iq4_xs_l"),
        (Iq4Xs, I8cmTile::M) => spv!("native_gemm_i8cm_iq4_xs_m"),
        (Mxfp4, I8cmTile::L) => spv!("native_gemm_i8cm_mxfp4_l"),
        (Mxfp4, I8cmTile::M) => spv!("native_gemm_i8cm_mxfp4_m"),
        (Nvfp4, I8cmTile::L) => spv!("native_gemm_i8cm_nvfp4_l"),
        (Nvfp4, I8cmTile::M) => spv!("native_gemm_i8cm_nvfp4_m"),
        (Q1_0, I8cmTile::L) => spv!("native_gemm_i8cm_q1_0_l"),
        (Q1_0, I8cmTile::M) => spv!("native_gemm_i8cm_q1_0_m"),
        (Pq1_0, I8cmTile::L) => spv!("native_gemm_i8cm_pq1_0_l"),
        (Pq1_0, I8cmTile::M) => spv!("native_gemm_i8cm_pq1_0_m"),
        (Tq1_0, I8cmTile::L) => spv!("native_gemm_i8cm_tq1_0_l"),
        (Tq1_0, I8cmTile::M) => spv!("native_gemm_i8cm_tq1_0_m"),
        (Ptq1_0, I8cmTile::L) => spv!("native_gemm_i8cm_ptq1_0_l"),
        (Ptq1_0, I8cmTile::M) => spv!("native_gemm_i8cm_ptq1_0_m"),
        _ => return None,
    })
}

/// Residual-epilogue (`-DUSE_RES`) twin of [`native_gemm_i8cm_kq_spv`]: the same int8 coopmat
/// K-quant GEMM reading the fused `Linear+Add` residual and adding it in the epilogue.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_i8cm_kq_res_spv(
    dtype: infr_core::DType,
    tile: I8cmTile,
    layout: I8cmLayout,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv_res {
        ($name:literal) => {{
            match layout {
                I8cmLayout::Rdna3Interleaved => {
                    const NAME: &str = concat!($name, "_res");
                    const BYTES: &[u8] =
                        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_res.spv"));
                    static S: OnceLock<Vec<u32>> = OnceLock::new();
                    (NAME, S.get_or_init(|| spv_words(BYTES)).as_slice())
                }
                I8cmLayout::Gfx12Blocked => {
                    const NAME: &str = concat!($name, "_res_gfx12");
                    const BYTES: &[u8] =
                        include_bytes!(concat!(env!("OUT_DIR"), "/", $name, "_res_gfx12.spv"));
                    static S: OnceLock<Vec<u32>> = OnceLock::new();
                    (NAME, S.get_or_init(|| spv_words(BYTES)).as_slice())
                }
            }
        }};
    }
    use infr_core::DType::*;
    Some(match (dtype, tile) {
        (Q4K, I8cmTile::L) => spv_res!("native_gemm_i8cm_q4k_l"),
        (Q4K, I8cmTile::M) => spv_res!("native_gemm_i8cm_q4k_m"),
        (Q5K, I8cmTile::L) => spv_res!("native_gemm_i8cm_q5k_l"),
        (Q5K, I8cmTile::M) => spv_res!("native_gemm_i8cm_q5k_m"),
        (Q6K, I8cmTile::L) => spv_res!("native_gemm_i8cm_q6k_l"),
        (Q6K, I8cmTile::M) => spv_res!("native_gemm_i8cm_q6k_m"),
        (Q3K, I8cmTile::L) => spv_res!("native_gemm_i8cm_q3k_l"),
        (Q3K, I8cmTile::M) => spv_res!("native_gemm_i8cm_q3k_m"),
        (Q2K, I8cmTile::L) => spv_res!("native_gemm_i8cm_q2k_l"),
        (Q2K, I8cmTile::M) => spv_res!("native_gemm_i8cm_q2k_m"),
        (Q2_0, I8cmTile::L) => spv_res!("native_gemm_i8cm_q2_0_l"),
        (Q2_0, I8cmTile::M) => spv_res!("native_gemm_i8cm_q2_0_m"),
        (Pq2_0, I8cmTile::L) => spv_res!("native_gemm_i8cm_pq2_0_l"),
        (Pq2_0, I8cmTile::M) => spv_res!("native_gemm_i8cm_pq2_0_m"),
        (Q8_0, I8cmTile::L) => spv_res!("native_gemm_i8cm_q8_0_l"),
        (Q8_0, I8cmTile::M) => spv_res!("native_gemm_i8cm_q8_0_m"),
        (Q4_0, I8cmTile::L) => spv_res!("native_gemm_i8cm_q4_0_l"),
        (Q4_0, I8cmTile::M) => spv_res!("native_gemm_i8cm_q4_0_m"),
        (Q4_1, I8cmTile::L) => spv_res!("native_gemm_i8cm_q4_1_l"),
        (Q4_1, I8cmTile::M) => spv_res!("native_gemm_i8cm_q4_1_m"),
        (Q5_0, I8cmTile::L) => spv_res!("native_gemm_i8cm_q5_0_l"),
        (Q5_0, I8cmTile::M) => spv_res!("native_gemm_i8cm_q5_0_m"),
        (Q5_1, I8cmTile::L) => spv_res!("native_gemm_i8cm_q5_1_l"),
        (Q5_1, I8cmTile::M) => spv_res!("native_gemm_i8cm_q5_1_m"),
        (Iq4Nl, I8cmTile::L) => spv_res!("native_gemm_i8cm_iq4_nl_l"),
        (Iq4Nl, I8cmTile::M) => spv_res!("native_gemm_i8cm_iq4_nl_m"),
        (Iq4Xs, I8cmTile::L) => spv_res!("native_gemm_i8cm_iq4_xs_l"),
        (Iq4Xs, I8cmTile::M) => spv_res!("native_gemm_i8cm_iq4_xs_m"),
        (Mxfp4, I8cmTile::L) => spv_res!("native_gemm_i8cm_mxfp4_l"),
        (Mxfp4, I8cmTile::M) => spv_res!("native_gemm_i8cm_mxfp4_m"),
        (Nvfp4, I8cmTile::L) => spv_res!("native_gemm_i8cm_nvfp4_l"),
        (Nvfp4, I8cmTile::M) => spv_res!("native_gemm_i8cm_nvfp4_m"),
        _ => return None,
    })
}

/// Workgroup and thread tile of the packed-int8-dot K-quant prefill GEMM
/// (`native_gemm_dp4a_kq.comp`). The extents MIRROR the `-DTILE_*` defines of its builds in
/// `build/shaders/gemm.rs`; `dp4a_kq_tile_matches_build` fails if they drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dp4aKqTile {
    /// Tokens (output rows) per workgroup.
    pub(crate) tokens: usize,
    /// Weight rows (output columns) per workgroup.
    pub(crate) rows: usize,
    /// 32-element k blocks staged per step; `k / 32` must be a multiple of it.
    pub(crate) k_blocks: usize,
    /// Tokens per thread.
    pub(crate) thread_tokens: usize,
    /// Weight rows per thread.
    pub(crate) thread_rows: usize,
}

/// The one tile every `native_gemm_dp4a_*` build uses.
pub const DP4A_KQ_TILE: Dp4aKqTile = Dp4aKqTile {
    tokens: 128,
    rows: 64,
    k_blocks: 2,
    thread_tokens: 8,
    thread_rows: 8,
};

/// SPIR-V for the packed-int8-dot K-quant prefill GEMM (`native_gemm_dp4a_kq.comp`):
/// `(kernel cache name, spv)` for `dtype`, `None` for a dtype it has no build for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_dp4a_kq_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => spv!("native_gemm_dp4a_q4k"),
        Q5K => spv!("native_gemm_dp4a_q5k"),
        Q6K => spv!("native_gemm_dp4a_q6k"),
        _ => return None,
    })
}

/// Shared memory, in bytes, of the dp4a K-quant GEMM's `-DACT_LO` build for `dtype` at
/// [`DP4A_KQ_TILE`] (`kq_stage.glsl`'s arrays with the second code's): the adapter keeps a device
/// whose limit is below it on the plain build, run once per code.
pub fn dp4a_kq_lo_shared_bytes(dtype: infr_core::DType) -> usize {
    let t = DP4A_KQ_TILE;
    let qp = t.k_blocks * 8 + 4;
    let q6k = dtype == infr_core::DType::Q6K;
    let kscales = if q6k { 2 } else { 1 };
    let words = 2 * t.tokens * qp // As, As2
        + t.rows * qp // Bs
        + t.k_blocks * t.tokens // Ad
        + t.k_blocks * kscales * t.rows // Bd
        + if q6k { 0 } else { 2 * t.k_blocks * t.tokens + t.k_blocks * t.rows }; // Asum, Asum2, Bmin
    words * 4
}

/// [`native_gemm_dp4a_kq_spv`]'s `-DACT_LO` builds: the same GEMM reading both codes of the
/// two-code activations (`quant_q8.comp`'s `-DLO`) in one dispatch.
pub fn native_gemm_dp4a_kq_lo_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => spv!("native_gemm_dp4a_q4k_lo"),
        Q5K => spv!("native_gemm_dp4a_q5k_lo"),
        Q6K => spv!("native_gemm_dp4a_q6k_lo"),
        _ => return None,
    })
}

/// Per-row power-of-two activation scaling before f16 casts in the cooperative-matrix GEMMs
/// (`gemm.act_scale`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActScale {
    #[default]
    Off,
    Row,
}

impl ActScale {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 2] = [("off", Self::Off), ("row", Self::Row)];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["off", "row"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every ActScale variant is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }

    /// Whether per-row power-of-two activation scaling is active.
    pub(crate) const fn is_row(self) -> bool {
        matches!(self, Self::Row)
    }
}

/// Tile width selection for the wide, low-register non-coopmat dp4a prefill MMQ GEMM
/// (`gemm.mmq_wide`, `native_gemm_mmq_wide.comp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MmqWideTile {
    #[default]
    Off,
    Tile128x64,
    Tile128x128,
}

impl MmqWideTile {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, Self); 3] = [
        ("off", Self::Off),
        ("128x64", Self::Tile128x64),
        ("128x128", Self::Tile128x128),
    ];
    /// The spellings alone, for the parameter's declared range.
    pub(crate) const NAMES: &'static [&'static str] = &["off", "128x64", "128x128"];

    pub(crate) fn name(self) -> &'static str {
        Self::ALL
            .iter()
            .find(|(_, v)| *v == self)
            .map(|(n, _)| *n)
            .expect("every MmqWideTile variant is listed")
    }

    pub(crate) fn from_name(s: &str) -> Option<Self> {
        Self::ALL.iter().find(|(n, _)| *n == s).map(|(_, v)| *v)
    }

    pub(crate) const fn bm(self) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::Tile128x64 | Self::Tile128x128 => Some(128),
        }
    }

    pub(crate) const fn bn(self) -> Option<usize> {
        match self {
            Self::Off => None,
            Self::Tile128x64 => Some(64),
            Self::Tile128x128 => Some(128),
        }
    }
}

/// How a `-DACT_LO` mmq tile takes the two codes of an activation (`gemm.mmq_lo_joint`). The two
/// forms round differently, so each is bit-identical only to the other tile of its own form.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoForm {
    /// One integer dot, conversion and scaled term per code.
    Split,
    /// `code1 * QUANT_Q8_LO_DIV + code2` summed as one integer (`-DACT_LO_JOINT`): one conversion
    /// and one scaled term for both codes.
    Joint,
}

/// SPIR-V for the wide non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide.comp`):
/// `(kernel cache name, spv)` for `(dtype, tile, lo)`, or `None` when `tile == Off` or there is no
/// such build. `lo` is `None` for one code per activation; [`LoForm::Joint`] is built for
/// `Tile128x64` in Q4_K, Q5_K, Q6_K, Q5_0, Q5_1 and Q8_0.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_mmq_wide_spv(
    dtype: infr_core::DType,
    tile: MmqWideTile,
    lo: Option<LoForm>,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use LoForm::*;
    use MmqWideTile::*;
    use infr_core::DType::*;
    Some(match (dtype, tile, lo) {
        (Q4K, Tile128x64, None) => spv!("native_gemm_mmq_wide_q4k_128x64"),
        (Q4K, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q4k_128x64_lo"),
        (Q4K, Tile128x128, None) => spv!("native_gemm_mmq_wide_q4k_128x128"),
        (Q4K, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q4k_128x128_lo"),
        (Q6K, Tile128x64, None) => spv!("native_gemm_mmq_wide_q6k_128x64"),
        (Q6K, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q6k_128x64_lo"),
        (Q6K, Tile128x128, None) => spv!("native_gemm_mmq_wide_q6k_128x128"),
        (Q6K, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q6k_128x128_lo"),
        (Q5K, Tile128x64, None) => spv!("native_gemm_mmq_wide_q5k_128x64"),
        (Q5K, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q5k_128x64_lo"),
        (Q5K, Tile128x128, None) => spv!("native_gemm_mmq_wide_q5k_128x128"),
        (Q5K, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q5k_128x128_lo"),
        (Q5_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_q5_0_128x64"),
        (Q5_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q5_0_128x64_lo"),
        (Q5_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_q5_0_128x128"),
        (Q5_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q5_0_128x128_lo"),
        (Q5_1, Tile128x64, None) => spv!("native_gemm_mmq_wide_q5_1_128x64"),
        (Q5_1, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q5_1_128x64_lo"),
        (Q5_1, Tile128x128, None) => spv!("native_gemm_mmq_wide_q5_1_128x128"),
        (Q5_1, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q5_1_128x128_lo"),
        (Q4_1, Tile128x64, None) => spv!("native_gemm_mmq_wide_q4_1_128x64"),
        (Q4_1, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q4_1_128x64_lo"),
        (Q4_1, Tile128x128, None) => spv!("native_gemm_mmq_wide_q4_1_128x128"),
        (Q4_1, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q4_1_128x128_lo"),
        (Q8_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_q8_0_128x64"),
        (Q8_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q8_0_128x64_lo"),
        (Q8_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_q8_0_128x128"),
        (Q8_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q8_0_128x128_lo"),
        (Q2_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_q2_0_128x64"),
        (Q2_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q2_0_128x64_lo"),
        (Q2_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_q2_0_128x128"),
        (Q2_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q2_0_128x128_lo"),
        (Pq2_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_pq2_0_128x64"),
        (Pq2_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_pq2_0_128x64_lo"),
        (Pq2_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_pq2_0_128x128"),
        (Pq2_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_pq2_0_128x128_lo"),
        (Q1_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_q1_0_128x64"),
        (Q1_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q1_0_128x64_lo"),
        (Q1_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_q1_0_128x128"),
        (Q1_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q1_0_128x128_lo"),
        (Pq1_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_pq1_0_128x64"),
        (Pq1_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_pq1_0_128x64_lo"),
        (Pq1_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_pq1_0_128x128"),
        (Pq1_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_pq1_0_128x128_lo"),
        (Tq1_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_tq1_0_128x64"),
        (Tq1_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_tq1_0_128x64_lo"),
        (Tq1_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_tq1_0_128x128"),
        (Tq1_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_tq1_0_128x128_lo"),
        (Ptq1_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_ptq1_0_128x64"),
        (Ptq1_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_ptq1_0_128x64_lo"),
        (Ptq1_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_ptq1_0_128x128"),
        (Ptq1_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_ptq1_0_128x128_lo"),
        (Q4_0, Tile128x64, None) => spv!("native_gemm_mmq_wide_q4_0_128x64"),
        (Q4_0, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_q4_0_128x64_lo"),
        (Q4_0, Tile128x128, None) => spv!("native_gemm_mmq_wide_q4_0_128x128"),
        (Q4_0, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_q4_0_128x128_lo"),
        (Iq4Nl, Tile128x64, None) => spv!("native_gemm_mmq_wide_iq4_nl_128x64"),
        (Iq4Nl, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_iq4_nl_128x64_lo"),
        (Iq4Nl, Tile128x128, None) => spv!("native_gemm_mmq_wide_iq4_nl_128x128"),
        (Iq4Nl, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_iq4_nl_128x128_lo"),
        (Iq4Xs, Tile128x64, None) => spv!("native_gemm_mmq_wide_iq4_xs_128x64"),
        (Iq4Xs, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_iq4_xs_128x64_lo"),
        (Iq4Xs, Tile128x128, None) => spv!("native_gemm_mmq_wide_iq4_xs_128x128"),
        (Iq4Xs, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_iq4_xs_128x128_lo"),
        (Mxfp4, Tile128x64, None) => spv!("native_gemm_mmq_wide_mxfp4_128x64"),
        (Mxfp4, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_mxfp4_128x64_lo"),
        (Mxfp4, Tile128x128, None) => spv!("native_gemm_mmq_wide_mxfp4_128x128"),
        (Mxfp4, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_mxfp4_128x128_lo"),
        (Iq2S, Tile128x64, None) => spv!("native_gemm_mmq_wide_iq2_s_128x64"),
        (Iq2S, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_iq2_s_128x64_lo"),
        (Iq2S, Tile128x128, None) => spv!("native_gemm_mmq_wide_iq2_s_128x128"),
        (Iq2S, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_iq2_s_128x128_lo"),
        (Iq3S, Tile128x64, None) => spv!("native_gemm_mmq_wide_iq3_s_128x64"),
        (Iq3S, Tile128x64, Some(Split)) => spv!("native_gemm_mmq_wide_iq3_s_128x64_lo"),
        (Iq3S, Tile128x128, None) => spv!("native_gemm_mmq_wide_iq3_s_128x128"),
        (Iq3S, Tile128x128, Some(Split)) => spv!("native_gemm_mmq_wide_iq3_s_128x128_lo"),
        (Q4K, Tile128x64, Some(Joint)) => spv!("native_gemm_mmq_wide_q4k_128x64_lo_joint"),
        (Q5K, Tile128x64, Some(Joint)) => spv!("native_gemm_mmq_wide_q5k_128x64_lo_joint"),
        (Q6K, Tile128x64, Some(Joint)) => spv!("native_gemm_mmq_wide_q6k_128x64_lo_joint"),
        (Q5_0, Tile128x64, Some(Joint)) => spv!("native_gemm_mmq_wide_q5_0_128x64_lo_joint"),
        (Q5_1, Tile128x64, Some(Joint)) => spv!("native_gemm_mmq_wide_q5_1_128x64_lo_joint"),
        (Q8_0, Tile128x64, Some(Joint)) => spv!("native_gemm_mmq_wide_q8_0_128x64_lo_joint"),
        _ => return None,
    })
}

/// Shared memory, in bytes, of `native_gemm_mmq_wide.comp` for `(dtype, tile, lo)`. The adapter
/// checks this against `caps.max_shared_memory_bytes` before routing to the wide tile.
pub fn mmq_wide_shared_bytes(
    dtype: infr_core::DType,
    tile: MmqWideTile,
    lo: Option<LoForm>,
) -> usize {
    let (Some(bm), Some(bn)) = (tile.bm(), tile.bn()) else {
        return 0;
    };
    // 32-element blocks staged per barrier pair.
    let bk_blks = if lo == Some(LoForm::Joint) { 1 } else { 2 };
    let act_words_per_row = bk_blks * 8; // 2 uvec4s a block, zero padding
    let mut words = bm * act_words_per_row + 8 * bk_blks * bn + bm * bk_blks; // As4, Bs, Ad
    if lo.is_some() {
        words += bm * act_words_per_row; // As2_4
    }
    match dtype {
        infr_core::DType::Q4K
        | infr_core::DType::Q5K
        | infr_core::DType::Q5_1
        | infr_core::DType::Q4_1 => {
            words += bm * bk_blks + 2 * bn * bk_blks; // Asum, Bdl, Bmm
            if lo == Some(LoForm::Split) {
                words += bm * bk_blks; // Alo
            }
        }
        infr_core::DType::Q6K => {
            words += 2 * bn * bk_blks; // Bdl[BK_BLKS * 2 * BN]
        }
        infr_core::DType::Iq4Nl | infr_core::DType::Iq4Xs | infr_core::DType::Mxfp4 => {
            words += bn * bk_blks + 256; // Bdl[BK_BLKS * BN] + pair_lut[256]
        }
        infr_core::DType::Iq2S => {
            words += 2 * bn * bk_blks + 2048; // Bdl[BK_BLKS * 2 * BN] + G_IQ2S[2048]
        }
        infr_core::DType::Iq3S => {
            words += bn * bk_blks + 512; // Bdl[BK_BLKS * BN] + G_IQ3S[512]
        }
        _ => {
            words += bn * bk_blks; // Bdl[BK_BLKS * BN]
        }
    }
    words * 4
}

/// SPIR-V for the int8-coopmat GEMM's "Idea 2" whole-row-activation-scale measurement variant
/// (see `native_gemm_i8cm_q8_0.comp` #ifdef ROW_SCALE), gated behind `INFR_I8_ROW_SCALE=1`, in the
/// build that reads `layout`: `(kernel cache name, spv)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_i8cm_q8_0_rowscale_spv(layout: I8cmLayout) -> (&'static str, &'static [u32]) {
    i8cm_spv!(layout, "native_gemm_i8cm_q8_0_rowscale")
}

/// Kernel-cache NAME of the LARGE-WARPTILE native-block prefill GEMM (8-warp BM=64×BN=256,
/// native_gemm_warp_f16 structure with in-shader native dequant) for `dtype`, or `None` if only
/// the hot formats are compiled (the caller falls back to the 64×64 `native_gemm` kernel).
/// Availability and kernel-cache NAME only — the SPIR-V is loaded via [`native_gemm_spv`]; the
/// weight is read by 64-bit device address from the arena, so no resident SSBO tile is bound.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Bf16 => "native_gemm_warp_bf16",
        Iq4Nl => "native_gemm_warp_iq4nl",
        Iq4Xs => "native_gemm_warp_iq4xs",
        Q2K => "native_gemm_warp_q2k",
        Q3K => "native_gemm_warp_q3k",
        Q5_0 => "native_gemm_warp_q5_0",
        Q5_1 => "native_gemm_warp_q5_1",
        Q4_0 => "native_gemm_warp_q4_0",
        Q4_1 => "native_gemm_warp_q4_1",
        Mxfp4 => "native_gemm_warp_mxfp4",
        Nvfp4 => "native_gemm_warp_nvfp4",
        Iq2S => "native_gemm_warp_iq2s",
        Iq3S => "native_gemm_warp_iq3s",
        Q4K => "native_gemm_warp_q4k",
        Q5K => "native_gemm_warp_q5k",
        Q6K => "native_gemm_warp_q6k",
        Q8_0 => "native_gemm_warp_q8_0",
        _ => return None,
    })
}

/// Kernel-cache NAME for the NARROW-N warptile (BN=128/BK=64) — same math per thread, 2× the workgroups; the
/// occupancy fix for n=1024/2048 GEMMs. `None` for formats without a warp build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n128_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Bf16 => "native_gemm_warp_bf16_n128",
        Iq4Nl => "native_gemm_warp_iq4nl_n128",
        Iq4Xs => "native_gemm_warp_iq4xs_n128",
        Q2K => "native_gemm_warp_q2k_n128",
        Q3K => "native_gemm_warp_q3k_n128",
        Q5_0 => "native_gemm_warp_q5_0_n128",
        Q5_1 => "native_gemm_warp_q5_1_n128",
        Q4_0 => "native_gemm_warp_q4_0_n128",
        Q4_1 => "native_gemm_warp_q4_1_n128",
        Mxfp4 => "native_gemm_warp_mxfp4_n128",
        Nvfp4 => "native_gemm_warp_nvfp4_n128",
        Iq2S => "native_gemm_warp_iq2s_n128",
        Iq3S => "native_gemm_warp_iq3s_n128",
        Q4K => "native_gemm_warp_q4k_n128",
        Q5K => "native_gemm_warp_q5k_n128",
        Q6K => "native_gemm_warp_q6k_n128",
        Q8_0 => "native_gemm_warp_q8_0_n128",
        _ => return None,
    })
}

/// 8x8x16-fragment `_cm8` warptile variants (Intel Arc/ANV XMX; `-DCM_M=8 -DCM_N=8` on the
/// NARROW_N+BM32 tile, 128 threads / pinned subgroup 16) — dispatched ONLY under the `gemm.cm8`
/// tuning parameter and when the device's selected f16 coopmat shape is 8x8x16
/// (`caps.f16_coopmat_8x8()`; see `caps::select_f16_coopmat_shape`). Name+SPIR-V so
/// `kernel_sg` caches distinct pipelines. `None` routes the shape to the
/// nc_mmq/nc_fma non-coopmat tier (the Arc default).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_cm8_build_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    Some(match dtype {
        F16 => v!("native_gemm_warp_f16_cm8"),
        Bf16 => v!("native_gemm_warp_bf16_cm8"),
        Q4_0 => v!("native_gemm_warp_q4_0_cm8"),
        Q5_0 => v!("native_gemm_warp_q5_0_cm8"),
        Q5_1 => v!("native_gemm_warp_q5_1_cm8"),
        Q2K => v!("native_gemm_warp_q2k_cm8"),
        Q3K => v!("native_gemm_warp_q3k_cm8"),
        Q4K => v!("native_gemm_warp_q4k_cm8"),
        Q5K => v!("native_gemm_warp_q5k_cm8"),
        Q6K => v!("native_gemm_warp_q6k_cm8"),
        Q8_0 => v!("native_gemm_warp_q8_0_cm8"),
        Iq4Nl => v!("native_gemm_warp_iq4nl_cm8"),
        Iq4Xs => v!("native_gemm_warp_iq4xs_cm8"),
        Mxfp4 => v!("native_gemm_warp_mxfp4_cm8"),
        Nvfp4 => v!("native_gemm_warp_nvfp4_cm8"),
        Q2_0 => v!("native_gemm_warp_q2_0_cm8"),
        Pq2_0 => v!("native_gemm_warp_pq2_0_cm8"),
        Q1_0 => v!("native_gemm_warp_q1_0_cm8"),
        Pq1_0 => v!("native_gemm_warp_pq1_0_cm8"),
        Tq1_0 => v!("native_gemm_warp_tq1_0_cm8"),
        Ptq1_0 => v!("native_gemm_warp_ptq1_0_cm8"),
        _ => return None,
    })
}

/// Residual-epilogue (`-DUSE_RES`) twin of [`native_gemm_warp_cm8_build_spv`]: the same
/// resident-only `_cm8` warptile reading the fused `Linear+Add` residual and adding it to `c`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_cm8_res_build_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::*;
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    Some(match dtype {
        F16 => v!("native_gemm_warp_f16_cm8_res"),
        Bf16 => v!("native_gemm_warp_bf16_cm8_res"),
        Q4_0 => v!("native_gemm_warp_q4_0_cm8_res"),
        Q5_0 => v!("native_gemm_warp_q5_0_cm8_res"),
        Q5_1 => v!("native_gemm_warp_q5_1_cm8_res"),
        Q2K => v!("native_gemm_warp_q2k_cm8_res"),
        Q3K => v!("native_gemm_warp_q3k_cm8_res"),
        Q4K => v!("native_gemm_warp_q4k_cm8_res"),
        Q5K => v!("native_gemm_warp_q5k_cm8_res"),
        Q6K => v!("native_gemm_warp_q6k_cm8_res"),
        Q8_0 => v!("native_gemm_warp_q8_0_cm8_res"),
        Iq4Nl => v!("native_gemm_warp_iq4nl_cm8_res"),
        Iq4Xs => v!("native_gemm_warp_iq4xs_cm8_res"),
        Mxfp4 => v!("native_gemm_warp_mxfp4_cm8_res"),
        Nvfp4 => v!("native_gemm_warp_nvfp4_cm8_res"),
        Q2_0 => v!("native_gemm_warp_q2_0_cm8_res"),
        Pq2_0 => v!("native_gemm_warp_pq2_0_cm8_res"),
        Q1_0 => v!("native_gemm_warp_q1_0_cm8_res"),
        Pq1_0 => v!("native_gemm_warp_pq1_0_cm8_res"),
        Tq1_0 => v!("native_gemm_warp_tq1_0_cm8_res"),
        Ptq1_0 => v!("native_gemm_warp_ptq1_0_cm8_res"),
        _ => return None,
    })
}

/// The 8x8x16 float prefill GEMMs (Intel DG2/Alchemist XMX): the `-DCM8` builds of
/// `native_gemm_warp_f16.comp`, one fixed 64x64 tile at a pinned subgroup of 8 that takes any `m`,
/// `n` and `k` and reads the weight by address. Dispatched under the `gemm.float_cm8` tuning
/// parameter only, on a device whose f16 (`caps.f16_coopmat_8x8()`) or bf16
/// (`caps.bf16_coopmat_8x8()`) tile is 8x8x16. `None` for every other weight format. `wide_reads`
/// takes the `-DWIDE_READS` build, which needs `k % 8 == 0` and an even weight offset.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_float_cm8_spv(
    dtype: infr_core::DType,
    wide_reads: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! v {
        ($name:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    match (dtype, wide_reads) {
        (infr_core::DType::F16, false) => Some(v!("native_gemm_warp_f16_cm8_sg8")),
        (infr_core::DType::F16, true) => Some(v!("native_gemm_warp_f16_cm8_sg8_wr")),
        (infr_core::DType::Bf16, false) => Some(v!("native_gemm_warp_bf16_cm8_sg8")),
        (infr_core::DType::Bf16, true) => Some(v!("native_gemm_warp_bf16_cm8_sg8_wr")),
        _ => None,
    }
}

/// A_GLOBAL warptile variants: A pre-converted to f16 by the caller and coopMatLoad'd straight
/// from global memory — no As staging, no As LDS. Shrinking LDS to Bs-only lifts occupancy from
/// 2 to 3 workgroups/WGP, which is worth ~1.5x on the 8B prefill shapes (29→44 TF on the o
/// projection). Name+SPIR-V per tile so `kernel_sg` caches distinct pipelines.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_ag",
        Q2K => "native_gemm_warp_q2k_ag",
        Q3K => "native_gemm_warp_q3k_ag",
        Q4_0 => "native_gemm_warp_q4_0_ag",
        Q4_1 => "native_gemm_warp_q4_1_ag",
        Q5_0 => "native_gemm_warp_q5_0_ag",
        Mxfp4 => "native_gemm_warp_mxfp4_ag",
        Nvfp4 => "native_gemm_warp_nvfp4_ag",
        Iq2S => "native_gemm_warp_iq2s_ag",
        Iq3S => "native_gemm_warp_iq3s_ag",
        Q4K => "native_gemm_warp_q4k_ag",
        Q5K => "native_gemm_warp_q5k_ag",
        Q6K => "native_gemm_warp_q6k_ag",
        Q8_0 => "native_gemm_warp_q8_0_ag",
        Q2_0 => "native_gemm_warp_q2_0_ag",
        Pq2_0 => "native_gemm_warp_pq2_0_ag",
        Q1_0 => "native_gemm_warp_q1_0_ag",
        Pq1_0 => "native_gemm_warp_pq1_0_ag",
        Tq1_0 => "native_gemm_warp_tq1_0_ag",
        Ptq1_0 => "native_gemm_warp_ptq1_0_ag",
        _ => return None,
    })
}

/// Whether the A_GLOBAL warp tiles are enabled for `dtype` under `t`: every format with an
/// A_GLOBAL build except Q5_0, whose A_GLOBAL family (`native_gemm_warp_q5_0_ag`, `_n128_ag`,
/// `_sk_ag`) is opt-in behind `gemm_warp.q5_0_ag` — measured a 2.5x win on discrete RDNA3 under
/// RADV at DiffusionGemma's m=256 dense FFN-down shape, while its default elsewhere stays the
/// staged narrow tile.
pub fn native_gemm_warp_ag_on(t: &crate::tuning::Tuning, dtype: infr_core::DType) -> bool {
    !matches!(dtype, infr_core::DType::Q5_0) || t.gemm_warp_q5_0_ag
}

/// Whether the A_GLOBAL warp tiles may take a `dtype` weight: Q2_0 and PQ2_0 only under
/// `gemm.q2_warp` for their format, every other format always. Those two have no other warp
/// build (the plain, narrow and f32-A split-K name functions do not list them), so this is the
/// one place that switches them.
pub fn native_gemm_warp_on(t: &crate::tuning::Tuning, dtype: infr_core::DType) -> bool {
    !matches!(dtype, infr_core::DType::Q2_0 | infr_core::DType::Pq2_0) || t.gemm_q2_warp(dtype)
}

/// SPIR-V (kernel-cache name + words) for the int8 cooperative-matrix batched-MoE `EXPERT_GRID`
/// GEMM (`native_gemm_i8cm_kq.comp -DEXPERT_GRID`) for `Q4_K`, `Q6_K`, `MXFP4`, `Q5_0` and
/// `Q8_0`, in the build matching `layout` and the token tile `tile`: `64` (`BT=64, BW=64, BKS=2`),
/// `32` (`BT=32`) or `16` (`BT=16`, `_xp16` on `Q4_K`/`Q6_K` only).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_i8cm_kq_xp_spv(
    dtype: infr_core::DType,
    tile: usize,
    layout: I8cmLayout,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::{Mxfp4, Q4K, Q5_0, Q6K, Q8_0};
    Some(match (dtype, tile) {
        (Q4K, 64) => i8cm_spv!(layout, "native_gemm_i8cm_q4k_xp"),
        (Q4K, 32) => i8cm_spv!(layout, "native_gemm_i8cm_q4k_xp32"),
        (Q4K, 16) => i8cm_spv!(layout, "native_gemm_i8cm_q4k_xp16"),
        (Q6K, 64) => i8cm_spv!(layout, "native_gemm_i8cm_q6k_xp"),
        (Q6K, 32) => i8cm_spv!(layout, "native_gemm_i8cm_q6k_xp32"),
        (Q6K, 16) => i8cm_spv!(layout, "native_gemm_i8cm_q6k_xp16"),
        (Mxfp4, 64) => i8cm_spv!(layout, "native_gemm_i8cm_mxfp4_xp"),
        (Mxfp4, 32) => i8cm_spv!(layout, "native_gemm_i8cm_mxfp4_xp32"),
        (Q5_0, 64) => i8cm_spv!(layout, "native_gemm_i8cm_q5_0_xp"),
        (Q5_0, 32) => i8cm_spv!(layout, "native_gemm_i8cm_q5_0_xp32"),
        (Q8_0, 64) => i8cm_spv!(layout, "native_gemm_i8cm_q8_0_xp"),
        (Q8_0, 32) => i8cm_spv!(layout, "native_gemm_i8cm_q8_0_xp32"),
        _ => return None,
    })
}

/// Whether the int8 cooperative-matrix batched-MoE GEMM has a 16-token tile (`_xp16`) for `dtype`.
pub fn native_gemm_i8cm_kq_xp16_ok(dtype: infr_core::DType) -> bool {
    matches!(dtype, infr_core::DType::Q4K | infr_core::DType::Q6K)
}

/// Whether `native_gemm_i8cm_kq` has an `EXPERT_GRID` build for `dtype`, and the block alignment
/// required on `k` (in addition to the `BKS=2` -> 64-element tile alignment).
pub fn native_gemm_i8cm_kq_xp_block_align(dtype: infr_core::DType) -> Option<usize> {
    use infr_core::DType::{Mxfp4, Q4K, Q5_0, Q6K, Q8_0};
    match dtype {
        Q4K | Q6K => Some(256),
        Mxfp4 | Q5_0 | Q8_0 => Some(32),
        _ => None,
    }
}

/// NARROW_N (BN=128) + A_GLOBAL.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n128_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_n128_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_n128_ag",
        Q2K => "native_gemm_warp_q2k_n128_ag",
        Q3K => "native_gemm_warp_q3k_n128_ag",
        Q4_0 => "native_gemm_warp_q4_0_n128_ag",
        Q4_1 => "native_gemm_warp_q4_1_n128_ag",
        Q5_0 => "native_gemm_warp_q5_0_n128_ag",
        Mxfp4 => "native_gemm_warp_mxfp4_n128_ag",
        Nvfp4 => "native_gemm_warp_nvfp4_n128_ag",
        Iq2S => "native_gemm_warp_iq2s_n128_ag",
        Iq3S => "native_gemm_warp_iq3s_n128_ag",
        Q4K => "native_gemm_warp_q4k_n128_ag",
        Q5K => "native_gemm_warp_q5k_n128_ag",
        Q6K => "native_gemm_warp_q6k_n128_ag",
        Q8_0 => "native_gemm_warp_q8_0_n128_ag",
        Q2_0 => "native_gemm_warp_q2_0_n128_ag",
        Pq2_0 => "native_gemm_warp_pq2_0_n128_ag",
        Q1_0 => "native_gemm_warp_q1_0_n128_ag",
        Pq1_0 => "native_gemm_warp_pq1_0_n128_ag",
        Tq1_0 => "native_gemm_warp_tq1_0_n128_ag",
        Ptq1_0 => "native_gemm_warp_ptq1_0_n128_ag",
        _ => return None,
    })
}

/// NARROW_N64 (BN=64, BK=64) warp GEMM for `out_f % 128 != 0 && out_f % 64 == 0` shapes.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n64_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    match dtype {
        infr_core::DType::Q8_0 => Some("native_gemm_warp_q8_0_n64"),
        _ => None,
    }
}

/// NARROW_N64 (BN=64, BK=64) + A_GLOBAL warp GEMM for `out_f % 128 != 0 && out_f % 64 == 0` shapes.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n64_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    match dtype {
        infr_core::DType::Q8_0 => Some("native_gemm_warp_q8_0_n64_ag"),
        _ => None,
    }
}

/// BM=32 row-tile variant of [`native_gemm_warp_n64_ag_kernel_name`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n64_ag_bm32_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    match dtype {
        infr_core::DType::Q8_0 => Some("native_gemm_warp_q8_0_n64_ag_bm32"),
        _ => None,
    }
}

/// SPLIT_K (NARROW_N tile) + A_GLOBAL.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_sk_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_sk_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_sk_ag",
        Q2K => "native_gemm_warp_q2k_sk_ag",
        Q3K => "native_gemm_warp_q3k_sk_ag",
        Q4_0 => "native_gemm_warp_q4_0_sk_ag",
        Q4_1 => "native_gemm_warp_q4_1_sk_ag",
        Q5_0 => "native_gemm_warp_q5_0_sk_ag",
        Mxfp4 => "native_gemm_warp_mxfp4_sk_ag",
        Nvfp4 => "native_gemm_warp_nvfp4_sk_ag",
        Iq2S => "native_gemm_warp_iq2s_sk_ag",
        Iq3S => "native_gemm_warp_iq3s_sk_ag",
        Q4K => "native_gemm_warp_q4k_sk_ag",
        Q5K => "native_gemm_warp_q5k_sk_ag",
        Q6K => "native_gemm_warp_q6k_sk_ag",
        Q8_0 => "native_gemm_warp_q8_0_sk_ag",
        Q2_0 => "native_gemm_warp_q2_0_sk_ag",
        Pq2_0 => "native_gemm_warp_pq2_0_sk_ag",
        Q1_0 => "native_gemm_warp_q1_0_sk_ag",
        Pq1_0 => "native_gemm_warp_pq1_0_sk_ag",
        Tq1_0 => "native_gemm_warp_tq1_0_sk_ag",
        Ptq1_0 => "native_gemm_warp_ptq1_0_sk_ag",
        _ => return None,
    })
}

/// BM=32 row-tile variant of [`native_gemm_warp_n128_ag_kernel_name`] — see the recorder's
/// `DENSE_SMALL_TILE_MAX_M` doc. Only the formats MTP verify's qwen35-4B-UD-Q4_K_XL run actually
/// hits (Q4_K/Q5_K/Q6_K/Q8_0) are built. NOT built for the sk_ag (split-K) family —
/// `dense_small_m_row_tile_bench` measured a net LOSS there (split-K's own `splits` dimension
/// already fills the device; see `matmul_native_splitk`'s doc).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n128_ag_bm32_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_ag_bm32",
        Q5K => "native_gemm_warp_q5k_n128_ag_bm32",
        Q6K => "native_gemm_warp_q6k_n128_ag_bm32",
        Q8_0 => "native_gemm_warp_q8_0_n128_ag_bm32",
        _ => return None,
    })
}

/// BM=16 row-tile variant of [`native_gemm_warp_n128_ag_kernel_name`] — one coopmat M-frag floor,
/// see the recorder's `DENSE_SMALL_TILE_MAX_M16` doc. Same format coverage as the BM=32 variant
/// (Q4_K/Q5_K/Q6_K/Q8_0), no sk_ag family.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n128_ag_bm16_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_ag_bm16",
        Q5K => "native_gemm_warp_q5k_n128_ag_bm16",
        Q6K => "native_gemm_warp_q6k_n128_ag_bm16",
        Q8_0 => "native_gemm_warp_q8_0_n128_ag_bm16",
        _ => return None,
    })
}

/// Kernel-cache NAME for the A_DIRECT n128 warptile (NARROW_N + A_DIRECT, BM=64/32/16) — f32
/// activations read directly, staged to As with f32→f16 cast. Same tile shapes as the n128_ag
/// family; replaces the store_f16 + n128_ag dispatch pair. Opt-in behind `gemm_warp.direct_a`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n128_direct_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_direct",
        Q5K => "native_gemm_warp_q5k_n128_direct",
        Q6K => "native_gemm_warp_q6k_n128_direct",
        Q8_0 => "native_gemm_warp_q8_0_n128_direct",
        _ => return None,
    })
}

/// A_DIRECT BM=32 variant — see [`native_gemm_warp_n128_direct_kernel_name`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n128_direct_bm32_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_direct_bm32",
        Q5K => "native_gemm_warp_q5k_n128_direct_bm32",
        Q6K => "native_gemm_warp_q6k_n128_direct_bm32",
        Q8_0 => "native_gemm_warp_q8_0_n128_direct_bm32",
        _ => return None,
    })
}

/// A_DIRECT BM=16 variant — see [`native_gemm_warp_n128_direct_kernel_name`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_n128_direct_bm16_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Q4K => "native_gemm_warp_q4k_n128_direct_bm16",
        Q5K => "native_gemm_warp_q5k_n128_direct_bm16",
        Q6K => "native_gemm_warp_q6k_n128_direct_bm16",
        Q8_0 => "native_gemm_warp_q8_0_n128_direct_bm16",
        _ => return None,
    })
}

/// Name, SPIR-V, and row-tile height (`BM`) for the batched multi-head `Q8_0` coopmat GEMM
/// (`native_gemm_warp.comp` built with `-DFMT_Q8_0 -DNARROW_N -DBK32 -DBATCHED_HEADS`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_q8_batched_heads_spv(rows: u32) -> (&'static str, &'static [u32], u32) {
    macro_rules! bh_build {
        ($name:literal, $bm:expr) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv")))
                })
                .as_slice(),
                $bm,
            )
        }};
    }
    if rows <= 16 {
        bh_build!("native_gemm_warp_q8_0_n128_bh_bm16", 16)
    } else if rows <= 32 {
        bh_build!("native_gemm_warp_q8_0_n128_bh_bm32", 32)
    } else {
        bh_build!("native_gemm_warp_q8_0_n128_bh", 64)
    }
}

/// Name, SPIR-V, and row-tile height (`BM = 64`) for the non-coopmat batched multi-head `Q8_0`
/// FMA GEMM (`native_gemm_fma.comp` built with `-DFMT_Q8_0 -DBATCHED_HEADS`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_fma_q8_batched_heads_spv() -> (&'static str, &'static [u32], u32) {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    (
        "native_gemm_fma_q8_0_bh",
        S.get_or_init(|| {
            spv_words(include_bytes!(concat!(
                env!("OUT_DIR"),
                "/native_gemm_fma_q8_0_bh.spv"
            )))
        })
        .as_slice(),
        64,
    )
}

/// Kernel-cache NAME for the SPLIT-K narrow warptile (NARROW_N + a k-split grid dimension writing partials).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn native_gemm_warp_sk_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        // F16 weights are floats, not quants (native_dense_supported is false) — this sk build
        // exists ONLY for the adapter's targeted deep-k narrow-n F16 route (the DiffusionGemma
        // SC soft-embedding GEMM); see the matching arm in `matmul_native_splitk`.
        F16 => "native_gemm_warp_f16_sk",
        Iq4Nl => "native_gemm_warp_iq4nl_sk",
        Iq4Xs => "native_gemm_warp_iq4xs_sk",
        Q2K => "native_gemm_warp_q2k_sk",
        Q3K => "native_gemm_warp_q3k_sk",
        Q4_0 => "native_gemm_warp_q4_0_sk",
        Q4_1 => "native_gemm_warp_q4_1_sk",
        Mxfp4 => "native_gemm_warp_mxfp4_sk",
        Nvfp4 => "native_gemm_warp_nvfp4_sk",
        Iq2S => "native_gemm_warp_iq2s_sk",
        Iq3S => "native_gemm_warp_iq3s_sk",
        Q4K => "native_gemm_warp_q4k_sk",
        Q5K => "native_gemm_warp_q5k_sk",
        Q6K => "native_gemm_warp_q6k_sk",
        Q8_0 => "native_gemm_warp_q8_0_sk",
        _ => return None,
    })
}

/// The dense-GEMM tile `name` as `gemm.coopmat_fresh_acc` (`fresh_acc`) routes it: its `_fa` twin
/// where the switch is on and the tile has one (the F16, BF16, K-quant, Q2_0 and PQ2_0 coopmat
/// warp tiles), otherwise `name` itself. A tile of any other format keeps its plain accumulate
/// with the switch on.
pub fn native_gemm_routed_name(name: &str, fresh_acc: bool) -> &str {
    if fresh_acc {
        native_gemm_fresh_acc_name(name).unwrap_or(name)
    } else {
        name
    }
}

/// The dense mmq tile that reads both codes of the two-code activations in one pass (`-DACT_LO`,
/// weight by 64-bit address), for the dtypes that have one: every format whose GEMM reads the
/// block sum (`infr_core::tensor::MOE_MMQ_SACT_DTYPES`), Q5_0, Q8_0, Q4_0 and IQ4_XS. The
/// other symmetric formats run their plain tile once per code. Q4_0 and IQ4_XS have only the
/// Split form; the other built formats have both.
pub fn native_gemm_mmq_lo_spv(
    dtype: infr_core::DType,
    form: LoForm,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use LoForm::*;
    Some(match (dtype, form) {
        (infr_core::DType::Q4K, Split) => spv!("native_gemm_mmq_q4k_lo"),
        (infr_core::DType::Q4K, Joint) => spv!("native_gemm_mmq_q4k_lo_joint"),
        (infr_core::DType::Q6K, Split) => spv!("native_gemm_mmq_q6k_lo"),
        (infr_core::DType::Q6K, Joint) => spv!("native_gemm_mmq_q6k_lo_joint"),
        (infr_core::DType::Q5_0, Split) => spv!("native_gemm_mmq_q5_0_lo"),
        (infr_core::DType::Q5_0, Joint) => spv!("native_gemm_mmq_q5_0_lo_joint"),
        (infr_core::DType::Q8_0, Split) => spv!("native_gemm_mmq_q8_0_lo"),
        (infr_core::DType::Q8_0, Joint) => spv!("native_gemm_mmq_q8_0_lo_joint"),
        (infr_core::DType::Q4_1, Split) => spv!("native_gemm_mmq_q4_1_lo"),
        (infr_core::DType::Q4_1, Joint) => spv!("native_gemm_mmq_q4_1_lo_joint"),
        (infr_core::DType::Q5_1, Split) => spv!("native_gemm_mmq_q5_1_lo"),
        (infr_core::DType::Q5_1, Joint) => spv!("native_gemm_mmq_q5_1_lo_joint"),
        (infr_core::DType::Q5K, Split) => spv!("native_gemm_mmq_q5k_lo"),
        (infr_core::DType::Q5K, Joint) => spv!("native_gemm_mmq_q5k_lo_joint"),
        (infr_core::DType::Q4_0, Split) => spv!("native_gemm_mmq_q4_0_lo"),
        (infr_core::DType::Iq4Xs, Split) => spv!("native_gemm_mmq_iq4_xs_lo"),
        _ => return None,
    })
}
