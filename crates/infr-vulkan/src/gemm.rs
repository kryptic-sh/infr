//! Cooperative-matrix GEMM (the production matmul primitive). Uses the GLSL coopmat shader
//! compiled by the build script. f16 inputs, f32 accumulate/output. v1 requires m,n,k multiples of
//! 16.

use std::sync::OnceLock;

use ash::vk;
use half::f16;

use infr_core::{backend::BufferUsage, error::Result, Backend};

use super::{as_vk_buf, VulkanBackend};
use crate::caps::I8cmLayout;
use crate::tuning::ladder::{Ladder, Schedule};

#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn spv_words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

// Generated `native_gemm_spv(name) -> &'static [u32]`: resident dense-GEMM kernel name to
// its `-DSTREAMED` arena-addressed twin (see build/codegen.rs and the Recorder's `matmul_native_*`
// streamed remap). Uses `spv_words`/`OnceLock` from this module scope.
include!(concat!(env!("OUT_DIR"), "/native_gemm_map.rs"));

// Generated `<stem>_spv()` accessors, one per entry of build/accessors.rs.
include!(concat!(env!("OUT_DIR"), "/spv_accessors.rs"));

/// Kernel-cache NAME of the multi-row native GEMV (m = 2..8 — the spec-decode verify /
/// short-suffix-prefill shape) for `dtype`, or `None` for formats without an mrow build (they keep
/// the tiled GEMM route). Availability + name oracle; the SPIR-V (the sole, arena-addressed weight
/// build) is loaded via [`native_mrow_spv`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mrow_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V table the recorder loads, so the gate cannot name a missing build.
    native_mrow_spv(dtype).map(|(name, _)| name)
}

/// Which `native_gemv_bf16.comp` build variant to dispatch for `DType::Bf16`.
///
/// Precedence when multiple opt-in tuning parameters are enabled:
/// `gemv.bf16_dot` (requires `caps.f16 && caps.bf16 && caps.bf16_dot`) takes precedence over
/// `gemv.subgroup_rotate` (requires `caps.subgroup_rotate`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bf16GemvVariant {
    Default,
    Bf16Dot,
    SubgroupRotate,
}

/// Select the `native_gemv_bf16.comp` build variant for the device's capabilities and tuning.
pub(crate) fn bf16_gemv_variant(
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
pub(crate) fn f16_coopvec_gemv_ok(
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

/// Whether the opt-in `VK_NV_cooperative_vector` MoE expert GEMV over an F16 expert bank
/// (`native_idm_f16_coopvec`) may dispatch in place of `linear_native_id_multi_at`'s float
/// build: `moe.coopvec` on a device with `caps.f16 && caps.coopvec_f16_f32`, a K the `K = 32` step covers,
/// whole 16-row output tiles, and every expert matrix 64-byte aligned (the arena base and the
/// per-expert byte stride, since each tile's base is `arena + id * stride + o * in_f * 2`).
pub(crate) fn moe_f16_coopvec_ok(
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
pub(crate) fn idm_f16_coopvec_groups(rows: usize, n_used: usize, out_f: usize) -> u32 {
    (rows * n_used * (out_f / 16)).div_ceil(IDM_F16_COOPVEC_WG) as u32
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_id_f16_coopvec.comp`.
pub(crate) fn native_idm_f16_coopvec_spv() -> (&'static str, &'static [u32]) {
    static S: OnceLock<Vec<u32>> = OnceLock::new();
    let s = S.get_or_init(|| {
        spv_words(include_bytes!(concat!(
            env!("OUT_DIR"),
            "/native_idm_f16_coopvec.spv"
        )))
    });
    ("native_idm_f16_coopvec", s.as_slice())
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_f16_coopvec.comp` (`res = false`) and its
/// `-DUSE_RES` fused-residual twin (`res = true`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_f16_coopvec_spv(res: bool) -> (&'static str, &'static [u32]) {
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

/// Whether the opt-in `VK_NV_cooperative_matrix2` epilogue variant of the FP8 cooperative-matrix
/// Q8_0 prefill GEMM (`native_gemm_f8cm_cm2_q8_0{,_n128}`) may dispatch.
pub(crate) fn f8cm_coopmat2_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> bool {
    caps.f8_coopmat() && caps.coopmat2 && tuning.gemm_f8cm_enabled && tuning.gemm_f8cm_coopmat2
}

/// SPIR-V (kernel-cache name + words) for `native_gemv_bf16.comp`'s opt-in variants
/// (`Bf16Dot` / `SubgroupRotate`) and default build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_bf16_build_spv(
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
pub(crate) fn native_mrow_bf16_spv(variant: Bf16GemvVariant) -> (&'static str, &'static [u32]) {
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
/// dtype": the adapter sends float weights to `float_linear`, and nothing there selects these yet.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_f16_build_spv(per_wg: u32, res: bool) -> (&'static str, &'static [u32]) {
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

/// The multi-row (`-DMROW`, `2 <= m <= 8`) twin of [`native_f16_build_spv`], and kept out of
/// [`native_mrow_spv`] for the same reason.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mrow_f16_spv(per_wg: u32) -> (&'static str, &'static [u32]) {
    match per_wg {
        1 => named_spv!("native_mrow_f16"),
        2 => named_spv!("native_mrow_f16_rm2"),
        4 => named_spv!("native_mrow_f16_rm4"),
        _ => unreachable!("`gemv.f16_rows` admits only the built widths, not {per_wg}"),
    }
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
pub(crate) fn native_streamed_build_spv(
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
/// weight read from a `bufferDeviceAddress` arena; the sole weight build. Production dispatches it
/// via [`crate::recorder::Recorder::linear_native_mrow`]; parity tests call the streamed entry
/// directly with an explicit arena address (`tests/weight_addr_parity.rs`). `None` for a dtype
/// without an mrow build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mrow_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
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
        Q8_0 => v!("native_mrow_q8_0"),
        Bf16 => v!("native_mrow_bf16"),
        Q4_0 => v!("native_mrow_q4_0"),
        Q4_1 => v!("native_mrow_q4_1"),
        Q5_0 => v!("native_mrow_q5_0"),
        Q5_1 => v!("native_mrow_q5_1"),
        Q2K => v!("native_mrow_q2k"),
        Q3K => v!("native_mrow_q3k"),
        Q4K => v!("native_mrow_q4k"),
        Q5K => v!("native_mrow_q5k"),
        Q6K => v!("native_mrow_q6k"),
        Iq4Nl => v!("native_mrow_iq4nl"),
        Iq4Xs => v!("native_mrow_iq4xs"),
        Q2_0 => v!("native_mrow_q2_0"),
        Pq2_0 => v!("native_mrow_pq2_0"),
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
pub(crate) fn native_rm_streamed_build_spv(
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

/// Every variant name [`native_rm_v2_streamed_build_spv`] has a build for (for some dtype) —
/// the values the `gemv.variant` tuning parameter accepts besides `none`.
/// `gemv_variants_all_have_a_build` holds the two together.
pub(crate) const GEMV_RM_V2_VARIANTS: &[&str] = &["reg", "sg", "dbuf", "wg128"];

/// SPIR-V + kernel name for an experimental RM kernel variant (env-gated, default OFF) — the ONLY
/// weight build for this family (the bound-SSBO resident build died with the eager
/// `Recorder::linear_native_rm_v2` caller, its sole consumer). Returns (kernel_name, spv) for the
/// given variant + dtype + res combination. `res`: `linear_add_native`'s default route (the "reg"
/// variant, the `gemv.variant` escapes aside) dispatches THIS table with
/// `res = true`, so the residual arm is load-bearing for
/// [`crate::recorder::Recorder::linear_add_native_at`], not just a parity convenience.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_rm_v2_streamed_build_spv(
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
pub(crate) fn native_sg_streamed_build_spv(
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

/// Paged variant of the id-indexed native GEMV (`infr_vulkan::pager`) — one extra LUT-buffer
/// binding. (The old bound-SSBO resident id GEMV is gone; STREAMED / this paged build are the
/// only weight builds.)
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_id_paged_build_spv(dtype: infr_core::DType) -> Option<&'static [u32]> {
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
pub(crate) fn native_idm_paged_build_spv(dtype: infr_core::DType) -> Option<&'static [u32]> {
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
pub(crate) fn native_id_build_spv(
    dtype: infr_core::DType,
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
pub(crate) fn native_idm_build_spv(
    dtype: infr_core::DType,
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
/// SG routing (m=1 Q5K/Q6K/IQ3S projection band).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_idm_sg_build_spv(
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
        _ => None,
    }
}
/// Kernel-cache NAME + availability for the int8 dp4a decode GEMV (m=1, NUM_ROWS=2,
/// `native_mmv.comp`); the SPIR-V lives in [`native_mmv_spv`]. `None` = format
/// has no int-dot build (falls back to the dequant `native_gemv`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_kernel_name(dtype: infr_core::DType, res: bool) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so the name gate and the loaded shader can never
    // drift apart (a name-table-only dtype was a mid-inference `expect()` panic; see AUDIT #1).
    native_mmv_spv(dtype, res).map(|(name, _)| name)
}
/// SPIR-V + cache name for the multi-warp int8 dp4a decode GEMV (`native_mmv_mw.comp`, warp-per-row
/// subgroupAdd, `warps` rows/block). No decode tier dispatches it (the adapter's `mmv_mw_choice`
/// takes `native_mmv_mrow` at rows=1); its parity tests do. `warps` ∈ {4, 8}. `sg16` selects the
/// `-DSG=16` twin (`caps.sg_pref == 16`).
/// `None` for formats/warp counts without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_mw_kernel_name(
    dtype: infr_core::DType,
    res: bool,
    warps: u32,
    sg16: bool,
) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so gate and shader can never drift (AUDIT #1).
    native_mmv_mw_spv(dtype, res, warps, sg16).map(|(name, _)| name)
}
/// Kernel-cache NAME + availability for the multi-row int8 dp4a GEMV (m = 2..8,
/// `native_mmv_mrow.comp`); the SPIR-V lives in [`native_mmv_mrow_variant_spv`]. `None` = format
/// has no int-dot build (falls back to the dequant `native_gemv_mrow`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_mrow_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // The plain (o4=false, m4=false, res=false) build IS this table's entry; delegate to the
    // SPIR-V source of truth so the availability gate can never drift from the shader (AUDIT #1).
    native_mmv_mrow_variant_spv(dtype, false, false, false).map(|(name, _)| name)
}
/// Kernel-cache NAME for the rows 9..=16 multi-row int8 dp4a GEMV tier (`-DMRV=16`, 2-output layout
/// — no OUTS4 twin: the tier is gated to >= 8M-element weights, whose in_f is comfortably >= 2048);
/// the SPIR-V lives in [`native_mmv_mrow_m16_spv`]. `None` = format not covered (same coverage as
/// [`native_mmv_mrow_kernel_name`]; those shapes stay on the split-K GEMM tile).
pub(crate) fn native_mmv_mrow_m16_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so gate and shader can never drift (AUDIT #1).
    native_mmv_mrow_m16_spv(dtype).map(|(name, _)| name)
}
/// `-DSTREAMED` twin of [`native_mmv_kernel_name`] (kernel-cache name + SPIR-V) — the int8 dp4a
/// decode GEMV's weight read from a `bufferDeviceAddress` arena instead of a bound SSBO. `res`
/// mirrors [`native_mmv_kernel_name`]'s residual arm: `linear_add_mmv`
/// ([`crate::recorder::Recorder::linear_add_mmv`]) dispatches this table with `res = true` for its
/// fused-residual int8 decode GEMV, so the residual twin
/// ([`crate::recorder::Recorder::linear_add_mmv_at`]) is load-bearing, not just a parity-test
/// convenience like the plain arm ([`crate::recorder::Recorder::linear_mmv_at`]).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_spv(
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
/// rows<=8 layout matrix: `o4` = the small-in_f 4-outputs × 16-K-lanes workgroup split
/// (-DOUTS4), `m4` = the rows<=4 MR specialization (-DMRV=4), `res` = the fused-residual decode
/// build (-DUSE_RES) — build-declared ONLY at `m4 = true` (the decode Linear+Add fusion always
/// dispatches this shader at `rows = 1`; see [`crate::recorder::Recorder::linear_mmv_mrow`]'s
/// doc). Callers
/// select through [`crate::recorder::mmv_mrow_variant`], which applies the layout knobs. `res =
/// true` is load-bearing for [`crate::recorder::Recorder::linear_mmv_mrow_at`]'s residual
/// path, not just a parity-test convenience.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_mrow_variant_spv(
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
        (Q4K, false, true, true) => v!("native_mmv_mrow_q4k_m4_res"),
        (Q4K, true, true, true) => v!("native_mmv_mrow_q4k_o4_m4_res"),
        (Q6K, false, false, false) => v!("native_mmv_mrow_q6k"),
        (Q6K, false, true, false) => v!("native_mmv_mrow_q6k_m4"),
        (Q6K, true, false, false) => v!("native_mmv_mrow_q6k_o4"),
        (Q6K, true, true, false) => v!("native_mmv_mrow_q6k_o4_m4"),
        (Q6K, false, true, true) => v!("native_mmv_mrow_q6k_m4_res"),
        (Q6K, true, true, true) => v!("native_mmv_mrow_q6k_o4_m4_res"),
        (Iq4Xs, false, false, false) => v!("native_mmv_mrow_iq4xs"),
        (Iq4Xs, false, true, false) => v!("native_mmv_mrow_iq4xs_m4"),
        (Iq4Xs, true, false, false) => v!("native_mmv_mrow_iq4xs_o4"),
        (Iq4Xs, true, true, false) => v!("native_mmv_mrow_iq4xs_o4_m4"),
        (Iq4Xs, false, true, true) => v!("native_mmv_mrow_iq4xs_m4_res"),
        (Iq4Xs, true, true, true) => v!("native_mmv_mrow_iq4xs_o4_m4_res"),
        (Q2K, false, false, false) => v!("native_mmv_mrow_q2k"),
        (Q2K, false, true, false) => v!("native_mmv_mrow_q2k_m4"),
        (Q2K, true, false, false) => v!("native_mmv_mrow_q2k_o4"),
        (Q2K, true, true, false) => v!("native_mmv_mrow_q2k_o4_m4"),
        (Q2K, false, true, true) => v!("native_mmv_mrow_q2k_m4_res"),
        (Q2K, true, true, true) => v!("native_mmv_mrow_q2k_o4_m4_res"),
        (Q3K, false, false, false) => v!("native_mmv_mrow_q3k"),
        (Q3K, false, true, false) => v!("native_mmv_mrow_q3k_m4"),
        (Q3K, true, false, false) => v!("native_mmv_mrow_q3k_o4"),
        (Q3K, true, true, false) => v!("native_mmv_mrow_q3k_o4_m4"),
        (Q3K, false, true, true) => v!("native_mmv_mrow_q3k_m4_res"),
        (Q3K, true, true, true) => v!("native_mmv_mrow_q3k_o4_m4_res"),
        (Q5K, false, false, false) => v!("native_mmv_mrow_q5k"),
        (Q5K, false, true, false) => v!("native_mmv_mrow_q5k_m4"),
        (Q5K, true, false, false) => v!("native_mmv_mrow_q5k_o4"),
        (Q5K, true, true, false) => v!("native_mmv_mrow_q5k_o4_m4"),
        (Q5K, false, true, true) => v!("native_mmv_mrow_q5k_m4_res"),
        (Q5K, true, true, true) => v!("native_mmv_mrow_q5k_o4_m4_res"),
        (Q8_0, false, false, false) => v!("native_mmv_mrow_q8_0"),
        (Q8_0, false, true, false) => v!("native_mmv_mrow_q8_0_m4"),
        (Q8_0, true, false, false) => v!("native_mmv_mrow_q8_0_o4"),
        (Q8_0, true, true, false) => v!("native_mmv_mrow_q8_0_o4_m4"),
        (Q8_0, false, true, true) => v!("native_mmv_mrow_q8_0_m4_res"),
        (Q8_0, true, true, true) => v!("native_mmv_mrow_q8_0_o4_m4_res"),
        (Q4_0, false, false, false) => v!("native_mmv_mrow_q4_0"),
        (Q4_0, false, true, false) => v!("native_mmv_mrow_q4_0_m4"),
        (Q4_0, true, false, false) => v!("native_mmv_mrow_q4_0_o4"),
        (Q4_0, true, true, false) => v!("native_mmv_mrow_q4_0_o4_m4"),
        (Q4_0, false, true, true) => v!("native_mmv_mrow_q4_0_m4_res"),
        (Q4_0, true, true, true) => v!("native_mmv_mrow_q4_0_o4_m4_res"),
        (Q5_0, false, false, false) => v!("native_mmv_mrow_q5_0"),
        (Q5_0, false, true, false) => v!("native_mmv_mrow_q5_0_m4"),
        (Q5_0, true, false, false) => v!("native_mmv_mrow_q5_0_o4"),
        (Q5_0, true, true, false) => v!("native_mmv_mrow_q5_0_o4_m4"),
        (Q5_0, false, true, true) => v!("native_mmv_mrow_q5_0_m4_res"),
        (Q5_0, true, true, true) => v!("native_mmv_mrow_q5_0_o4_m4_res"),
        (Q4_1, false, false, false) => v!("native_mmv_mrow_q4_1"),
        (Q4_1, false, true, false) => v!("native_mmv_mrow_q4_1_m4"),
        (Q4_1, true, false, false) => v!("native_mmv_mrow_q4_1_o4"),
        (Q4_1, true, true, false) => v!("native_mmv_mrow_q4_1_o4_m4"),
        (Q4_1, false, true, true) => v!("native_mmv_mrow_q4_1_m4_res"),
        (Q4_1, true, true, true) => v!("native_mmv_mrow_q4_1_o4_m4_res"),
        (Q5_1, false, false, false) => v!("native_mmv_mrow_q5_1"),
        (Q5_1, false, true, false) => v!("native_mmv_mrow_q5_1_m4"),
        (Q5_1, true, false, false) => v!("native_mmv_mrow_q5_1_o4"),
        (Q5_1, true, true, false) => v!("native_mmv_mrow_q5_1_o4_m4"),
        (Q5_1, false, true, true) => v!("native_mmv_mrow_q5_1_m4_res"),
        (Q5_1, true, true, true) => v!("native_mmv_mrow_q5_1_o4_m4_res"),
        (Iq4Nl, false, false, false) => v!("native_mmv_mrow_iq4nl"),
        (Iq4Nl, false, true, false) => v!("native_mmv_mrow_iq4nl_m4"),
        (Iq4Nl, true, false, false) => v!("native_mmv_mrow_iq4nl_o4"),
        (Iq4Nl, true, true, false) => v!("native_mmv_mrow_iq4nl_o4_m4"),
        (Iq4Nl, false, true, true) => v!("native_mmv_mrow_iq4nl_m4_res"),
        (Iq4Nl, true, true, true) => v!("native_mmv_mrow_iq4nl_o4_m4_res"),
        (Q2_0, false, false, false) => v!("native_mmv_mrow_q2_0"),
        (Q2_0, false, true, false) => v!("native_mmv_mrow_q2_0_m4"),
        (Q2_0, true, false, false) => v!("native_mmv_mrow_q2_0_o4"),
        (Q2_0, true, true, false) => v!("native_mmv_mrow_q2_0_o4_m4"),
        (Q2_0, false, true, true) => v!("native_mmv_mrow_q2_0_m4_res"),
        (Q2_0, true, true, true) => v!("native_mmv_mrow_q2_0_o4_m4_res"),
        (Pq2_0, false, false, false) => v!("native_mmv_mrow_pq2_0"),
        (Pq2_0, false, true, false) => v!("native_mmv_mrow_pq2_0_m4"),
        (Pq2_0, true, false, false) => v!("native_mmv_mrow_pq2_0_o4"),
        (Pq2_0, true, true, false) => v!("native_mmv_mrow_pq2_0_o4_m4"),
        (Pq2_0, false, true, true) => v!("native_mmv_mrow_pq2_0_m4_res"),
        (Pq2_0, true, true, true) => v!("native_mmv_mrow_pq2_0_o4_m4_res"),
        _ => None,
    }
}

/// Packed-metadata twin of the Q4_K four-outputs builds: one aligned 16-byte header load per
/// sub-block instead of the byte/half loads of `d`, `dmin` and the twelve packed scale/min bytes.
/// `(m4, res)` selects the same row caps as [`native_mmv_mrow_variant_spv`]; `None` where that
/// matrix has no such build (an OUTS4 residual without the rows<=4 specialization). Dots, lane
/// layout and reduction tree are unchanged, so the output is bit-identical.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_mrow_q4k_meta_spv(
    m4: bool,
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
            Some(($name, s))
        }};
    }
    match (m4, res) {
        (false, false) => v!("native_mmv_mrow_q4k_o4_packed_meta"),
        (true, false) => v!("native_mmv_mrow_q4k_o4_m4_packed_meta"),
        (true, true) => v!("native_mmv_mrow_q4k_o4_m4_res_packed_meta"),
        (false, true) => None,
    }
}

/// FUSE_QUANT twin of [`native_mmv_mrow_variant_spv`] — kernel-cache name + SPIR-V for the
/// inline-activation-quantization variants. Q4_K/Q6_K only, m4+res combos only (decode).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_mrow_variant_fuseq_spv(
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
/// SPIR-V (kernel-cache name + words) for [`native_mmv_mrow_m16_kernel_name`]'s pick — the rows 9..=16
/// tier; the sole weight build. Production dispatches it via
/// [`crate::recorder::Recorder::linear_mmv_mrow`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_mrow_m16_spv(
    dtype: infr_core::DType,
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
    match dtype {
        Q4K => v!("native_mmv_mrow_q4k_m16"),
        Q6K => v!("native_mmv_mrow_q6k_m16"),
        Iq4Xs => v!("native_mmv_mrow_iq4xs_m16"),
        Q2K => v!("native_mmv_mrow_q2k_m16"),
        Q3K => v!("native_mmv_mrow_q3k_m16"),
        Q5K => v!("native_mmv_mrow_q5k_m16"),
        Q8_0 => v!("native_mmv_mrow_q8_0_m16"),
        Q4_0 => v!("native_mmv_mrow_q4_0_m16"),
        Q5_0 => v!("native_mmv_mrow_q5_0_m16"),
        Q4_1 => v!("native_mmv_mrow_q4_1_m16"),
        Q5_1 => v!("native_mmv_mrow_q5_1_m16"),
        Iq4Nl => v!("native_mmv_mrow_iq4nl_m16"),
        Q2_0 => v!("native_mmv_mrow_q2_0_m16"),
        Pq2_0 => v!("native_mmv_mrow_pq2_0_m16"),
        _ => None,
    }
}
/// `-DSTREAMED` twin of [`native_mmv_mw_kernel_name`] (kernel-cache name + SPIR-V) — the multi-warp
/// int8 dp4a decode GEMV. `res` mirrors [`native_mmv_mw_kernel_name`]'s residual arm, present at every
/// `(dtype, warps, sg16)` combination the resident table has (see
/// [`crate::recorder::Recorder::linear_mmv_mw`]).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_mw_spv(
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
/// The `-DSTREAMED` dense tiled dp4a (mmq) GEMM (kernel-cache name + SPIR-V) — the weight read from
/// a `bufferDeviceAddress` arena; the sole weight build for the dense mmq set. Production
/// dispatches it via [`crate::recorder::Recorder::matmul_mmq_at`] (the adapter's
/// `nc_prefill_gemm`, with a resident weight's BDA or a streamed slot's arena base);
/// [`crate::recorder::Recorder::matmul_mmq`] is the bound-buffer wrapper the parity tests use. The
/// `_xp*` EXPERT_GRID twins are also emitted (same gate in build/main.rs) but get their lookup when
/// the expert router grows an `arena: Option<u64>` arm at integration time.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_mmq_dense_spv(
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
        Q4K => spv!("native_gemm_mmq_q4k_streamed"),
        Q6K => spv!("native_gemm_mmq_q6k_streamed"),
        Q8_0 => spv!("native_gemm_mmq_q8_0"),
        Q5_0 => spv!("native_gemm_mmq_q5_0"),
        Q5K => spv!("native_gemm_mmq_q5k"),
        Q5_1 => spv!("native_gemm_mmq_q5_1"),
        Q2K => spv!("native_gemm_mmq_q2_k"),
        Q3K => spv!("native_gemm_mmq_q3_k"),
        Q4_0 => spv!("native_gemm_mmq_q4_0"),
        Q4_1 => spv!("native_gemm_mmq_q4_1"),
        Iq4Nl => spv!("native_gemm_mmq_iq4_nl"),
        Iq4Xs => spv!("native_gemm_mmq_iq4_xs"),
        Iq2S => spv!("native_gemm_mmq_iq2_s"),
        Iq3S => spv!("native_gemm_mmq_iq3_s"),
        Mxfp4 => spv!("native_gemm_mmq_mxfp4"),
        Nvfp4 => spv!("native_gemm_mmq_nvfp4"),
        Q2_0 => spv!("native_gemm_mmq_q2_0"),
        Pq2_0 => spv!("native_gemm_mmq_pq2_0"),
        _ => return None,
    })
}
/// SPIR-V (kernel-cache name + words) for [`native_gemm_fma_kernel_name`]'s pick; the sole weight
/// build — production dispatches it via [`crate::recorder::Recorder::matmul_fma_at`] (the
/// adapter's `nc_prefill_gemm`, resident or streamed); [`crate::recorder::Recorder::matmul_fma`]
/// is the bound-buffer wrapper the parity tests use.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_fma_spv(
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
        F16 => spv!("native_gemm_fma_f16"),
        Bf16 => spv!("native_gemm_fma_bf16"),
        F32 => spv!("native_gemm_fma_f32"),
        _ => return None,
    })
}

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
    pub(crate) const ALL: [(&'static str, Q2WarpMode); 4] = [
        ("off", Q2WarpMode::Off),
        ("nr2", Q2WarpMode::Nr2),
        ("k16_nr1", Q2WarpMode::K16Nr1),
        ("k16_nr2", Q2WarpMode::K16Nr2),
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
            Q2WarpMode::Off => None,
            Q2WarpMode::Nr2 | Q2WarpMode::K16Nr1 => Some(2),
            Q2WarpMode::K16Nr2 => Some(4),
        }
    }
}

/// SPIR-V (kernel-cache name + words) for the 1-warp int8 dp4a `Q2_0` / `PQ2_0` decode GEMV
/// (`native_mmv_q2_warp.comp`), with or without the fused residual add, for `(dtype, mode)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_q2_warp_spv(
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
    use infr_core::DType::{Pq2_0, Q2_0};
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
        _ => return None,
    })
}

/// SPIR-V (kernel-cache name + words) for the multi-row MTP-verify twin of
/// [`native_mmv_q2_warp_spv`] (`native_mmv_q2_warp_mrow.comp`), MR=4 input rows per workgroup
/// sharing each 32-element sub-block's load and unpack, for `(dtype, mode)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_mmv_q2_warp_mrow_spv(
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
    use infr_core::DType::{Pq2_0, Q2_0};
    Some(match (dtype, mode) {
        (Q2_0, Q2WarpMode::Nr2) => spv!("native_mmv_q2_warp_mrow_nr2"),
        (Q2_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_q2_warp_mrow_k16_nr1"),
        (Q2_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_q2_warp_mrow_k16_nr2"),
        (Pq2_0, Q2WarpMode::Nr2) => spv!("native_mmv_pq2_warp_mrow_nr2"),
        (Pq2_0, Q2WarpMode::K16Nr1) => spv!("native_mmv_pq2_warp_mrow_k16_nr1"),
        (Pq2_0, Q2WarpMode::K16Nr2) => spv!("native_mmv_pq2_warp_mrow_k16_nr2"),
        _ => return None,
    })
}
/// Output rows per workgroup of the fp32 K-quant prefill GEMM (`native_gemm_kq_fma.comp`'s `BM`):
/// the grid's row tiles are counted in it.
pub(crate) const KQ_FMA_BM: usize = 128;
/// k elements that GEMM stages per pass (its `BK`).
const KQ_FMA_BK: usize = 32;
/// That GEMM's tile widths (its `-DBN` builds), narrowest first.
pub(crate) const KQ_FMA_BN: [usize; 2] = [64, 128];

/// Shared memory, in bytes, a `native_gemm_kq_fma` build of tile width `bn` declares: a `BK`-deep
/// f32 tile of activations (`BM` wide) and one of dequantized weights (`bn` wide). A device whose
/// `maxComputeSharedMemorySize` is below it cannot build that pipeline.
/// `kq_fma_shared_matches_shader` reads the declarations back out of the shader.
pub(crate) const fn native_gemm_kq_fma_shared_bytes(bn: usize) -> u32 {
    (KQ_FMA_BK * (KQ_FMA_BM + bn) * std::mem::size_of::<f32>()) as u32
}

/// SPIR-V (kernel-cache name + words) for the fp32 K-quant prefill GEMM
/// (`native_gemm_kq_fma.comp`), tiled [`KQ_FMA_BM`]` x bn`, weights dequantized in-shader; `None`
/// for dtypes or tile widths without a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_kq_fma_spv(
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
        _ => return None,
    })
}
/// Whether `native_gemm_kq_fma` has a build for `dtype` at every tile width; linear.rs's
/// `kernel_name_gate_matches_spv_source` holds it to [`native_gemm_kq_fma_spv`].
pub(crate) fn native_gemm_kq_fma_supported(dtype: infr_core::DType) -> bool {
    matches!(
        dtype,
        infr_core::DType::Q4_0 | infr_core::DType::Q4K | infr_core::DType::Q6K
    )
}
/// SPIR-V for the non-coopmat float-weight prefill GEMM (the "fma-warp" tier, see
/// `native_gemm_fma.comp`): shared-memory fma warptile for f16/bf16/f32 weights on devices
/// without a usable f16 coopmat (the adapter's `nc_fma`). Returns the kernel-cache NAME (SPIR-V via
/// [`native_gemm_fma_spv`]);
/// `None` for any other dtype.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_fma_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V table the recorder loads, so the gate cannot name a missing build.
    native_gemm_fma_spv(dtype).map(|(name, _)| name)
}
/// SPIR-V for the non-coopmat shared-memory fma flash-attention prefill (the "nc_fa" tier, see
/// `attn_nc_fa.comp`): fused QK^T → online softmax → PV for devices without a usable f16 coopmat
/// (adapter/lower/attention.rs `nc_fa_ok`). One build per head-dim ceiling, each in two P·V loop
/// shapes: `pv_unroll8` (`attn_nc_fa.pv_unroll8`) takes the loop unrolled `PV_UNROLL` keys at a
/// time, else the `-DPV_FULL_UNROLL` twin whose plain loop the driver may unroll whole. `gqa_heads`
/// is the heads of one kv group a workgroup takes (`attn_nc_fa.gqa_heads`, already narrowed by
/// [`attn_gqa_heads`]): 1 is the one-head build, 2 and 4 the `-DGQA_G` `_g2`/`_g4` twins. `rows` is
/// the row tile (`attn_nc_fa.rows`, already narrowed by [`attn_nc_fa_rows`]): 64 takes the
/// `-DROWS64` `_r64` twin of a GQA build of hd <= 256, which only exists there. Returns the
/// smallest head build that fits `hd` as `(kernel_cache_name, spv, BM row tile)`, where a workgroup
/// covers BM / `gqa_heads` query rows of each of its heads; `None` for hd > 512, a `gqa_heads`
/// other than 1, 2 or 4, or a `rows` of 64 without such a build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_nc_fa_spv(
    hd: usize,
    pv_unroll8: bool,
    gqa_heads: usize,
    rows: usize,
) -> Option<(&'static str, &'static [u32], usize)> {
    macro_rules! spv {
        ($name:literal, $bm:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice(), $bm)
        }};
    }
    Some(match (hd, pv_unroll8, gqa_heads, rows) {
        (..=128, true, 2, 64) => spv!("attn_nc_fa_hd128_g2_r64", 64),
        (..=128, false, 2, 64) => spv!("attn_nc_fa_hd128_pvfull_g2_r64", 64),
        (..=256, true, 2, 64) => spv!("attn_nc_fa_hd256_g2_r64", 64),
        (..=256, false, 2, 64) => spv!("attn_nc_fa_hd256_pvfull_g2_r64", 64),
        (..=128, true, 4, 64) => spv!("attn_nc_fa_hd128_g4_r64", 64),
        (..=128, false, 4, 64) => spv!("attn_nc_fa_hd128_pvfull_g4_r64", 64),
        (..=256, true, 4, 64) => spv!("attn_nc_fa_hd256_g4_r64", 64),
        (..=256, false, 4, 64) => spv!("attn_nc_fa_hd256_pvfull_g4_r64", 64),
        (_, _, _, 64) => return None,
        (..=128, true, 1, _) => spv!("attn_nc_fa_hd128", 32),
        (..=128, false, 1, _) => spv!("attn_nc_fa_hd128_pvfull", 32),
        (..=256, true, 1, _) => spv!("attn_nc_fa_hd256", 32),
        (..=256, false, 1, _) => spv!("attn_nc_fa_hd256_pvfull", 32),
        (..=512, true, 1, _) => spv!("attn_nc_fa_hd512", 16),
        (..=512, false, 1, _) => spv!("attn_nc_fa_hd512_pvfull", 16),
        (..=128, true, 2, _) => spv!("attn_nc_fa_hd128_g2", 32),
        (..=128, false, 2, _) => spv!("attn_nc_fa_hd128_pvfull_g2", 32),
        (..=256, true, 2, _) => spv!("attn_nc_fa_hd256_g2", 32),
        (..=256, false, 2, _) => spv!("attn_nc_fa_hd256_pvfull_g2", 32),
        (..=512, true, 2, _) => spv!("attn_nc_fa_hd512_g2", 16),
        (..=512, false, 2, _) => spv!("attn_nc_fa_hd512_pvfull_g2", 16),
        (..=128, true, 4, _) => spv!("attn_nc_fa_hd128_g4", 32),
        (..=128, false, 4, _) => spv!("attn_nc_fa_hd128_pvfull_g4", 32),
        (..=256, true, 4, _) => spv!("attn_nc_fa_hd256_g4", 32),
        (..=256, false, 4, _) => spv!("attn_nc_fa_hd256_pvfull_g4", 32),
        (..=512, true, 4, _) => spv!("attn_nc_fa_hd512_g4", 16),
        (..=512, false, 4, _) => spv!("attn_nc_fa_hd512_pvfull_g4", 16),
        _ => return None,
    })
}
/// Shared memory, in bytes, of the `attn_nc_fa` build with a `bm`-row tile and head-dim ceiling
/// `hd_max`: the query tile (`Qs`: the whole tile where the shader defines `Q_ONCE`, else a chunk
/// of it), the f16 K/V block (`KVs`), the score tile (`Ss`), the softmax partials (`redm`, `reds`)
/// and the per-row state (`mrow`, `lrow`, `corr`).
/// `nc_fa_rows64_shared_matches_shader` reads the declarations back out of the shader.
const fn nc_fa_shared_bytes(bm: usize, hd_max: usize) -> usize {
    const BN: usize = 64;
    const UVEC2: usize = 2 * std::mem::size_of::<u32>(); // 4 f16 values
    const QP4: usize = 32 / 4 + 1; // `QP4` of attn_nc_fa.comp: KC / 4 + 1
    const VP4: usize = 64 / 4; // `VP4`: VC / 4
    const SP: usize = BN + 4; // `SP`

    // `Q_ONCE`, and so `QS_PITCH`, of attn_nc_fa.comp.
    let qs = if hd_max == 128 || hd_max == 512 {
        hd_max / 4
    } else {
        QP4
    };
    // `BM_ONE`, and `SM_T`: THREADS / BM_ONE.
    let sm_t = 256 / if hd_max > 256 { 16 } else { 32 };
    (bm * qs + BN * VP4) * UVEC2 + (bm * SP + 2 * bm * sm_t + 3 * bm) * std::mem::size_of::<f32>()
}

/// Shared memory, in bytes, of the largest `-DROWS64` `attn_nc_fa` build (hd<=128 and hd<=256, the
/// only head dims it is built for). A device whose `maxComputeSharedMemorySize` is below it cannot
/// build them.
pub(crate) const NC_FA_ROWS64_SHARED_BYTES: u32 = {
    let (a, b) = (nc_fa_shared_bytes(64, 128), nc_fa_shared_bytes(64, 256));
    (if a > b { a } else { b }) as u32
};

/// The row tile (`attn_nc_fa.rows`) a layer takes when the parameter asks for `want`: 64 only for
/// a GQA tile (`gqa_heads` after [`attn_gqa_heads`] is 2 or 4) of head dim at most 256 on a device
/// whose `max_shared` covers [`NC_FA_ROWS64_SHARED_BYTES`], else 32. A one-head 64-row tile would
/// span two one-head tiles' window bases, and the hd=512 build keeps its 16-row tile.
pub(crate) fn attn_nc_fa_rows(want: usize, gqa_heads: usize, hd: usize, max_shared: u32) -> usize {
    if want >= 64 && gqa_heads >= 2 && hd <= 256 && max_shared >= NC_FA_ROWS64_SHARED_BYTES {
        64
    } else {
        32
    }
}
/// The query heads an attention workgroup shares (`attn_nc_fa.gqa_heads` for [`attn_nc_fa_spv`],
/// `attn_split.decode_gqa_heads` for [`attn_decode_kernel`]) for a layer of `nh` query heads over
/// `nkv` kv heads when the parameter asks for `want`: the largest of 4, 2 and 1 that is at most
/// `want` and divides the heads per kv head, so a workgroup's heads always read one kv head. MHA
/// (`nh == nkv`) and an odd heads-per-kv count take 1.
pub(crate) fn attn_gqa_heads(want: usize, nh: usize, nkv: usize) -> usize {
    let hpk = nh.checked_div(nkv).unwrap_or(1).max(1);
    [4, 2]
        .into_iter()
        .find(|&g| g <= want && hpk.is_multiple_of(g))
        .unwrap_or(1)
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
pub(crate) fn native_gemm_i8cm_q8_0_spv(layout: I8cmLayout) -> (&'static str, &'static [u32]) {
    i8cm_spv!(layout, "native_gemm_i8cm_q8_0")
}
/// `-DSTREAMED` twin of [`native_gemm_i8cm_q8_0_spv`]: the raw Q8_0 weight bytes read through an
/// inline 64-bit buffer_reference into the resident arena instead of the bound binding-2 SSBO —
/// see the shader's STREAMED doc. Parity-test entry (the `-DROW_SCALE` twin
/// `native_gemm_i8cm_q8_0_rowscale_streamed.spv` also compiles — same `rb()`/`NW()` seam, only the
/// activation-scale binding differs — but isn't wired into Rust yet; covered by composition).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_i8cm_q8_0_streamed_spv(
    layout: I8cmLayout,
) -> (&'static str, &'static [u32]) {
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
/// SPIR-V + cache name for the row-wise (whole-K) activation quant pass — int8-coopmat GEMM
/// "Idea 2" measurement variant (see `quant_q8_row.comp`), gated behind `INFR_I8_ROW_SCALE=1`.
/// `sg16` selects the `-DSG=16` twin (`caps.sg_pref == 16`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn quant_q8_row_build_spv(sg16: bool) -> (&'static str, &'static [u32]) {
    if sg16 {
        const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_q8_row_sg16.spv"));
        static S: OnceLock<Vec<u32>> = OnceLock::new();
        ("quant_q8_row_sg16", S.get_or_init(|| spv_words(BYTES)))
    } else {
        const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/quant_q8_row.spv"));
        static S: OnceLock<Vec<u32>> = OnceLock::new();
        ("quant_q8_row", S.get_or_init(|| spv_words(BYTES)))
    }
}
/// Workgroup tile of the int8 cooperative-matrix K-quant prefill GEMM
/// (`native_gemm_i8cm_kq.comp`). The extents MIRROR the `-DTILE_*` defines of the matching
/// builds in `build/shaders/gemm.rs`; `i8cm_kq_tiles_match_build` fails if they drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum I8cmTile {
    /// 128 tokens x 128 weight rows, two k blocks per stage, 512 threads.
    L,
    /// 64 tokens x 64 weight rows, four k blocks per stage, 128 threads.
    M,
}

impl I8cmTile {
    /// Tokens (output rows) per workgroup.
    pub(crate) fn tokens(self) -> usize {
        match self {
            I8cmTile::L => 128,
            I8cmTile::M => 64,
        }
    }
    /// Weight rows (output columns) per workgroup.
    pub(crate) fn rows(self) -> usize {
        match self {
            I8cmTile::L => 128,
            I8cmTile::M => 64,
        }
    }
    /// 32-element k blocks staged per step; `k / 32` must be a multiple of it.
    pub(crate) fn k_blocks(self) -> usize {
        match self {
            I8cmTile::L => 2,
            I8cmTile::M => 4,
        }
    }
}

/// SPIR-V for the int8 cooperative-matrix K-quant (`Q2_K`–`Q6_K`) / `Q2_0` / `IQ4_NL` / `IQ4_XS` /
/// legacy (`Q8_0`, `Q4_0`, `Q4_1`) prefill GEMM (`native_gemm_i8cm_kq.comp`): `(kernel cache name,
/// spv)` for `dtype` at `tile` in the build that reads `layout`, `None` for a dtype it has no
/// build for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_i8cm_kq_spv(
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
        (Iq4Nl, I8cmTile::L) => spv!("native_gemm_i8cm_iq4_nl_l"),
        (Iq4Nl, I8cmTile::M) => spv!("native_gemm_i8cm_iq4_nl_m"),
        (Iq4Xs, I8cmTile::L) => spv!("native_gemm_i8cm_iq4_xs_l"),
        (Iq4Xs, I8cmTile::M) => spv!("native_gemm_i8cm_iq4_xs_m"),
        _ => return None,
    })
}

/// Workgroup and thread tile of the packed-int8-dot K-quant prefill GEMM
/// (`native_gemm_dp4a_kq.comp`). The extents MIRROR the `-DTILE_*` defines of its builds in
/// `build/shaders/gemm.rs`; `dp4a_kq_tile_matches_build` fails if they drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Dp4aKqTile {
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
pub(crate) const DP4A_KQ_TILE: Dp4aKqTile = Dp4aKqTile {
    tokens: 128,
    rows: 64,
    k_blocks: 2,
    thread_tokens: 8,
    thread_rows: 8,
};

/// SPIR-V for the packed-int8-dot K-quant prefill GEMM (`native_gemm_dp4a_kq.comp`):
/// `(kernel cache name, spv)` for `dtype`, `None` for a dtype it has no build for.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_dp4a_kq_spv(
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
        Q4K => spv!("native_gemm_dp4a_q4k"),
        Q5K => spv!("native_gemm_dp4a_q5k"),
        Q6K => spv!("native_gemm_dp4a_q6k"),
        _ => return None,
    })
}

/// Shared memory, in bytes, of the dp4a K-quant GEMM's `-DACT_LO` build for `dtype` at
/// [`DP4A_KQ_TILE`] (`kq_stage.glsl`'s arrays with the second code's): the adapter keeps a device
/// whose limit is below it on the plain build, run once per code.
pub(crate) fn dp4a_kq_lo_shared_bytes(dtype: infr_core::DType) -> usize {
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
pub(crate) fn native_gemm_dp4a_kq_lo_spv(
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

/// Tile width selection for the wide, low-register non-coopmat dp4a prefill MMQ GEMM
/// (`gemm.mmq_wide`, `native_gemm_mmq_wide.comp`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum MmqWideTile {
    #[default]
    Off,
    Tile128x64,
    Tile128x128,
}

impl MmqWideTile {
    /// Every value with its spelling, in the order `infr tune list` prints them.
    pub(crate) const ALL: [(&'static str, MmqWideTile); 3] = [
        ("off", MmqWideTile::Off),
        ("128x64", MmqWideTile::Tile128x64),
        ("128x128", MmqWideTile::Tile128x128),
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
            MmqWideTile::Off => None,
            MmqWideTile::Tile128x64 | MmqWideTile::Tile128x128 => Some(128),
        }
    }

    pub(crate) const fn bn(self) -> Option<usize> {
        match self {
            MmqWideTile::Off => None,
            MmqWideTile::Tile128x64 => Some(64),
            MmqWideTile::Tile128x128 => Some(128),
        }
    }
}

/// SPIR-V for the wide non-coopmat dp4a prefill MMQ GEMM (`native_gemm_mmq_wide.comp`):
/// `(kernel cache name, spv)` for `(dtype, tile, lo)`, or `None` when `tile == Off` or `dtype`
/// has no wide build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_mmq_wide_spv(
    dtype: infr_core::DType,
    tile: MmqWideTile,
    lo: bool,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    use infr_core::DType::*;
    use MmqWideTile::*;
    Some(match (dtype, tile, lo) {
        (Q4K, Tile128x64, false) => spv!("native_gemm_mmq_wide_q4k_128x64"),
        (Q4K, Tile128x64, true) => spv!("native_gemm_mmq_wide_q4k_128x64_lo"),
        (Q4K, Tile128x128, false) => spv!("native_gemm_mmq_wide_q4k_128x128"),
        (Q4K, Tile128x128, true) => spv!("native_gemm_mmq_wide_q4k_128x128_lo"),
        (Q6K, Tile128x64, false) => spv!("native_gemm_mmq_wide_q6k_128x64"),
        (Q6K, Tile128x64, true) => spv!("native_gemm_mmq_wide_q6k_128x64_lo"),
        (Q6K, Tile128x128, false) => spv!("native_gemm_mmq_wide_q6k_128x128"),
        (Q6K, Tile128x128, true) => spv!("native_gemm_mmq_wide_q6k_128x128_lo"),
        (Q5_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_q5_0_128x64"),
        (Q5_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_q5_0_128x64_lo"),
        (Q5_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_q5_0_128x128"),
        (Q5_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_q5_0_128x128_lo"),
        (Q8_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_q8_0_128x64"),
        (Q8_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_q8_0_128x64_lo"),
        (Q8_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_q8_0_128x128"),
        (Q8_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_q8_0_128x128_lo"),
        (Q2_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_q2_0_128x64"),
        (Q2_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_q2_0_128x64_lo"),
        (Q2_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_q2_0_128x128"),
        (Q2_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_q2_0_128x128_lo"),
        (Pq2_0, Tile128x64, false) => spv!("native_gemm_mmq_wide_pq2_0_128x64"),
        (Pq2_0, Tile128x64, true) => spv!("native_gemm_mmq_wide_pq2_0_128x64_lo"),
        (Pq2_0, Tile128x128, false) => spv!("native_gemm_mmq_wide_pq2_0_128x128"),
        (Pq2_0, Tile128x128, true) => spv!("native_gemm_mmq_wide_pq2_0_128x128_lo"),
        _ => return None,
    })
}

/// Shared memory, in bytes, of `native_gemm_mmq_wide.comp` for `(dtype, tile, lo)`. The adapter
/// checks this against `caps.max_shared_memory_bytes` before routing to the wide tile.
pub(crate) fn mmq_wide_shared_bytes(dtype: infr_core::DType, tile: MmqWideTile, lo: bool) -> usize {
    let (Some(bm), Some(bn)) = (tile.bm(), tile.bn()) else {
        return 0;
    };
    const BK_BLKS: usize = 2;
    const ACT_WORDS_PER_ROW: usize = BK_BLKS * 8; // 4 uvec4s = 16 u32s, zero padding
    let mut words = bm * ACT_WORDS_PER_ROW + 16 * bn + bm * BK_BLKS; // As4, Bs[16 * BN], Ad
    if lo {
        words += bm * ACT_WORDS_PER_ROW; // As2_4
    }
    match dtype {
        infr_core::DType::Q4K => {
            words += bm * BK_BLKS + 2 * bn * BK_BLKS; // Asum, Bdl, Bmm
            if lo {
                words += bm * BK_BLKS; // Alo
            }
        }
        infr_core::DType::Q6K => {
            words += 2 * bn * BK_BLKS; // Bdl[BK_BLKS * 2 * BN]
        }
        _ => {
            words += bn * BK_BLKS; // Bdl[BK_BLKS * BN]
        }
    }
    words * 4
}

/// SPIR-V for the int8-coopmat GEMM's "Idea 2" whole-row-activation-scale measurement variant
/// (see `native_gemm_i8cm_q8_0.comp` #ifdef ROW_SCALE), gated behind `INFR_I8_ROW_SCALE=1`, in the
/// build that reads `layout`: `(kernel cache name, spv)`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_i8cm_q8_0_rowscale_spv(
    layout: I8cmLayout,
) -> (&'static str, &'static [u32]) {
    i8cm_spv!(layout, "native_gemm_i8cm_q8_0_rowscale")
}
/// Kernel-cache NAME + availability for the embedding-row gather+dequant (`Op::EmbedGather`); the
/// SPIR-V lives in [`embed_gather_spv`]. `None` = format has no
/// build (grid-table IQ formats) — the runner then keeps the host embed path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn embed_gather_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    // Delegate to the SPIR-V source of truth so the gate and the loaded shader can never drift
    // (a name-table-only dtype was a mid-inference `expect()` panic; see AUDIT #1).
    embed_gather_spv(dtype).map(|(name, _)| name)
}
/// SPIR-V (kernel-cache name + words) for [`embed_gather_kernel_name`]'s pick — the token-embedding
/// table read from a `bufferDeviceAddress` arena, same convention as [`native_streamed_build_spv`];
/// the sole weight build. Production dispatches it via
/// [`crate::recorder::Recorder::embed_gather`].
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn embed_gather_spv(dtype: infr_core::DType) -> Option<(&'static str, &'static [u32])> {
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
        Q8_0 => v!("embed_gather_q8_0"),
        Bf16 => v!("embed_gather_bf16"),
        F16 => v!("embed_gather_f16"),
        Q4_0 => v!("embed_gather_q4_0"),
        Q4_1 => v!("embed_gather_q4_1"),
        Q5_0 => v!("embed_gather_q5_0"),
        Q5_1 => v!("embed_gather_q5_1"),
        Q2K => v!("embed_gather_q2k"),
        Q3K => v!("embed_gather_q3k"),
        Q4K => v!("embed_gather_q4k"),
        Q5K => v!("embed_gather_q5k"),
        Q6K => v!("embed_gather_q6k"),
        Iq4Nl => v!("embed_gather_iq4nl"),
        Iq4Xs => v!("embed_gather_iq4xs"),
        Q2_0 => v!("embed_gather_q2_0"),
        Pq2_0 => v!("embed_gather_pq2_0"),
        Ptq1_0 => v!("embed_gather_ptq1_0"),
        Q1_0 => v!("embed_gather_q1_0"),
        Pq1_0 => v!("embed_gather_pq1_0"),
        _ => None,
    }
}
/// Max `top_k` the GPU sampler supports (matches the shader's KMAX); larger falls back to host.
pub const SAMPLE_KMAX: usize = 64;

/// Kernel-cache NAME of the LARGE-WARPTILE native-block prefill GEMM (8-warp BM=64×BN=256,
/// gemm_proj_warp structure with in-shader native dequant) for `dtype`, or `None` if only the hot
/// formats are compiled (the caller falls back to the 64×64 `native_gemm` kernel). Availability +
/// kernel-cache NAME only — the SPIR-V is loaded via [`native_gemm_spv`]; the weight is read by
/// 64-bit device address from the arena, so no resident SSBO tile is bound.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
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
pub(crate) fn native_gemm_warp_n128_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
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
        Q4K => "native_gemm_warp_q4k_n128",
        Q5K => "native_gemm_warp_q5k_n128",
        Q6K => "native_gemm_warp_q6k_n128",
        Q8_0 => "native_gemm_warp_q8_0_n128",
        _ => return None,
    })
}

/// 8x8x16-fragment `_cm8` warptile variants (Intel Arc/ANV XMX; `-DCM_M=8 -DCM_N=8` on the
/// NARROW_N+BM32 tile, 128 threads / pinned subgroup 16) — dispatched ONLY when the device's
/// selected f16 coopmat shape is 8x8x16 (`caps.f16_coopmat_8x8()`, which itself requires the
/// `gemm.cm8` tuning parameter; see `caps::select_f16_coopmat_shape`). Name+SPIR-V so
/// `kernel_sg` caches distinct pipelines. Hot k-quants + Q8_0 only; `None` routes the shape to the
/// nc_mmq/nc_fma non-coopmat tier (the Arc default).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_cm8_build_spv(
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
        Q4K => v!("native_gemm_warp_q4k_cm8"),
        Q6K => v!("native_gemm_warp_q6k_cm8"),
        Q8_0 => v!("native_gemm_warp_q8_0_cm8"),
        _ => return None,
    })
}

/// A_GLOBAL warptile variants: A pre-converted to f16 by the caller and coopMatLoad'd straight
/// from global memory — no As staging, no As LDS. Shrinking LDS to Bs-only lifts occupancy from
/// 2 to 3 workgroups/WGP, which is worth ~1.5x on the 8B prefill shapes (29→44 TF on the o
/// projection). Name+SPIR-V per tile so `kernel_sg` caches distinct pipelines.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_ag",
        Q2K => "native_gemm_warp_q2k_ag",
        Q3K => "native_gemm_warp_q3k_ag",
        Q4_0 => "native_gemm_warp_q4_0_ag",
        Q4K => "native_gemm_warp_q4k_ag",
        Q5K => "native_gemm_warp_q5k_ag",
        Q6K => "native_gemm_warp_q6k_ag",
        Q8_0 => "native_gemm_warp_q8_0_ag",
        _ => return None,
    })
}

/// NARROW_N (BN=128) + A_GLOBAL.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_ag_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_n128_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_n128_ag",
        Q2K => "native_gemm_warp_q2k_n128_ag",
        Q3K => "native_gemm_warp_q3k_n128_ag",
        Q4_0 => "native_gemm_warp_q4_0_n128_ag",
        Q4K => "native_gemm_warp_q4k_n128_ag",
        Q5K => "native_gemm_warp_q5k_n128_ag",
        Q6K => "native_gemm_warp_q6k_n128_ag",
        Q8_0 => "native_gemm_warp_q8_0_n128_ag",
        _ => return None,
    })
}

/// SPLIT_K (NARROW_N tile) + A_GLOBAL.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_sk_ag_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
    use infr_core::DType::*;
    Some(match dtype {
        Iq4Nl => "native_gemm_warp_iq4nl_sk_ag",
        Iq4Xs => "native_gemm_warp_iq4xs_sk_ag",
        Q2K => "native_gemm_warp_q2k_sk_ag",
        Q3K => "native_gemm_warp_q3k_sk_ag",
        Q4_0 => "native_gemm_warp_q4_0_sk_ag",
        Q4K => "native_gemm_warp_q4k_sk_ag",
        Q5K => "native_gemm_warp_q5k_sk_ag",
        Q6K => "native_gemm_warp_q6k_sk_ag",
        Q8_0 => "native_gemm_warp_q8_0_sk_ag",
        _ => return None,
    })
}

/// BM=32 row-tile variant of [`native_gemm_warp_n128_ag_kernel_name`] — see the recorder's
/// `DENSE_SMALL_TILE_MAX_M` doc. Only the formats MTP verify's qwen35-4B-UD-Q4_K_XL run actually
/// hits (Q4_K/Q5_K/Q6_K/Q8_0) are built. NOT built for the sk_ag (split-K) family —
/// `dense_small_m_row_tile_bench` measured a net LOSS there (split-K's own `splits` dimension
/// already fills the device; see `matmul_native_splitk`'s doc).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_n128_ag_bm32_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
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
pub(crate) fn native_gemm_warp_n128_ag_bm16_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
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
pub(crate) fn native_gemm_warp_n128_direct_kernel_name(
    dtype: infr_core::DType,
) -> Option<&'static str> {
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
pub(crate) fn native_gemm_warp_n128_direct_bm32_kernel_name(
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
pub(crate) fn native_gemm_warp_n128_direct_bm16_kernel_name(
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

/// Kernel-cache NAME for the SPLIT-K narrow warptile (NARROW_N + a k-split grid dimension writing partials).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn native_gemm_warp_sk_kernel_name(dtype: infr_core::DType) -> Option<&'static str> {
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
        Q4K => "native_gemm_warp_q4k_sk",
        Q5K => "native_gemm_warp_q5k_sk",
        Q6K => "native_gemm_warp_q6k_sk",
        Q8_0 => "native_gemm_warp_q8_0_sk",
        _ => return None,
    })
}

// Levers 2 & 5 (kv-decode-perf-levers): shmem-staged coopMatLoad prefill variants (opt-in).
const ATTN_FLASH_PARTIAL_STAGE_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_stage.spv"));
const ATTN_FLASH_PARTIAL_STAGE_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_stage_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q4_0.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q4_0_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q4_1.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q4_1_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q5_0.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q5_0_bm32.spv"
));
const ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_partial_deq_q5_1.spv"));
const ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_partial_deq_q5_1_bm32.spv"
));
// Plan 27 S1: loop-carried O, rescale through a per-subgroup scratch (no Os slab).
const ATTN_FLASH_OWN_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own.spv"));
const ATTN_FLASH_OWN_BM32_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_bm32.spv"));
const ATTN_FLASH_OWN_BM16_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_bm16.spv"));
// Plan 27 S5: the GQA fold (a tile row is a (token, query head) pair) over the accumulator-O
// build; off by default behind `attn_flash.gqa_fold`.
const ATTN_FLASH_OWN_FOLD_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold.spv"));
const ATTN_FLASH_OWN_FOLD_BM32_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold_bm32.spv"));
const ATTN_FLASH_OWN_FOLD_BM16_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_own_fold_bm16.spv"));
// Lever 2 on the warp kernel: dequant-in-flash builds that keep the register-tiled warp path.
const ATTN_FLASH_WARP_DEQ_Q4_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q4_0.spv"));
const ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q4_0_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_Q4_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q4_1.spv"));
const ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q4_1_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_Q5_0_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q5_0.spv"));
const ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q5_0_bm32.spv"
));
const ATTN_FLASH_WARP_DEQ_Q5_1_SPV_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/attn_flash_warp_deq_q5_1.spv"));
const ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV_BYTES: &[u8] = include_bytes!(concat!(
    env!("OUT_DIR"),
    "/attn_flash_warp_deq_q5_1_bm32.spv"
));
static ATTN_FLASH_PARTIAL_STAGE_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_STAGE_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_BM16_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_OWN_FOLD_BM16_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_0_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_1_SPV: OnceLock<Vec<u32>> = OnceLock::new();
static ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV: OnceLock<Vec<u32>> = OnceLock::new();

/// The dense-GEMM tile `name` as `gemm.coopmat_fresh_acc` (`fresh_acc`) routes it: its `_fa` twin
/// where the switch is on and the tile has one (the F16, BF16 and K-quant coopmat warp tiles),
/// otherwise `name` itself. A tile of any other format keeps its plain accumulate with the switch
/// on.
pub(crate) fn native_gemm_routed_name(name: &str, fresh_acc: bool) -> &str {
    if fresh_acc {
        native_gemm_fresh_acc_name(name).unwrap_or(name)
    } else {
        name
    }
}
/// Lever 5 (`attn_flash.stage`): f16-staged coopMatLoad build of the flash partial. Stages the K/V
/// tile into a 32-wide `KVstg` shmem slab (reused K→V) and `coopMatLoad`s from shmem. `bm32` picks
/// the small-tile twin.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_flash_partial_stage_spv(bm32: bool) -> (&'static str, &'static [u32]) {
    if bm32 {
        (
            "attn_flash_partial_stage_bm32",
            ATTN_FLASH_PARTIAL_STAGE_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_STAGE_BM32_SPV_BYTES)),
        )
    } else {
        (
            "attn_flash_partial_stage",
            ATTN_FLASH_PARTIAL_STAGE_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_STAGE_SPV_BYTES)),
        )
    }
}
/// Lever 2 (`attn_flash.dequant`): dequant-in-flash build for a quantized KV cache — decodes the
/// GGUF block cache to f16 in the stage (native_decode `dqblk`), skipping the dequant_kv_f16
/// prepass. `None` for a format without a build. `bm32` picks the small-tile twin.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_flash_partial_deq_spv(
    dt: infr_core::DType,
    bm32: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::{Q4_0, Q4_1, Q5_0, Q5_1};
    let (name, spv): (&'static str, &'static [u32]) = match (dt, bm32) {
        (Q4_0, false) => (
            "attn_flash_partial_deq_q4_0",
            ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_0_SPV_BYTES)),
        ),
        (Q4_0, true) => (
            "attn_flash_partial_deq_q4_0_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_0_BM32_SPV_BYTES)),
        ),
        (Q4_1, false) => (
            "attn_flash_partial_deq_q4_1",
            ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_1_SPV_BYTES)),
        ),
        (Q4_1, true) => (
            "attn_flash_partial_deq_q4_1_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q4_1_BM32_SPV_BYTES)),
        ),
        (Q5_0, false) => (
            "attn_flash_partial_deq_q5_0",
            ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_0_SPV_BYTES)),
        ),
        (Q5_0, true) => (
            "attn_flash_partial_deq_q5_0_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_0_BM32_SPV_BYTES)),
        ),
        (Q5_1, false) => (
            "attn_flash_partial_deq_q5_1",
            ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_1_SPV_BYTES)),
        ),
        (Q5_1, true) => (
            "attn_flash_partial_deq_q5_1_bm32",
            ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_PARTIAL_DEQ_Q5_1_BM32_SPV_BYTES)),
        ),
        _ => return None,
    };
    Some((name, spv))
}
/// Plan 27 S1: the warp flash partial with O in loop-carried accumulators (`attn_flash.row_own`).
/// Same arithmetic and split boundaries as [`attn_flash_warp_spv`], so the output is
/// bit-identical; it holds no `Os` slab. `bm` picks the 16-, 32- or 64-row build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_flash_own_spv(bm: u32) -> (&'static str, &'static [u32]) {
    let (name, spv): (&'static str, &'static [u32]) = match bm {
        16 => (
            "attn_flash_own_bm16",
            ATTN_FLASH_OWN_BM16_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_BM16_SPV_BYTES)),
        ),
        32 => (
            "attn_flash_own_bm32",
            ATTN_FLASH_OWN_BM32_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_BM32_SPV_BYTES)),
        ),
        _ => (
            "attn_flash_own",
            ATTN_FLASH_OWN_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_SPV_BYTES)),
        ),
    };
    (name, spv)
}
/// Plan 27 S5: the GQA-folded flash prefill (a tile row is a (token, query head) pair), selected
/// by `attn_flash.gqa_fold`. Same kernel and split layout as [`attn_flash_own_spv`]; `bm` picks
/// the 16-, 32- or 64-row build.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_flash_own_fold_spv(bm: u32) -> (&'static str, &'static [u32]) {
    let (name, spv): (&'static str, &'static [u32]) = match bm {
        16 => (
            "attn_flash_own_fold_bm16",
            ATTN_FLASH_OWN_FOLD_BM16_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM16_SPV_BYTES)),
        ),
        32 => (
            "attn_flash_own_fold_bm32",
            ATTN_FLASH_OWN_FOLD_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_BM32_SPV_BYTES)),
        ),
        _ => (
            "attn_flash_own_fold",
            ATTN_FLASH_OWN_FOLD_SPV.get_or_init(|| spv_words(ATTN_FLASH_OWN_FOLD_SPV_BYTES)),
        ),
    };
    (name, spv)
}
/// The `attn_flash.fresh_acc` twin of the flash prefill build `plain`: its name and SPIR-V
/// (`-DFRESH_ACC`: each KV block's P.V sums in a zeroed accumulator tile added into the running O
/// in f32), or `None` for a build without one (the staged and dequant-in-flash builds, the
/// non-warp partials and the hd-general `attn_flash`).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_flash_fresh_acc_spv(plain: &str) -> Option<(&'static str, &'static [u32])> {
    macro_rules! twin {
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
    Some(match plain {
        "attn_flash_sg" => twin!("attn_flash_sg_fa"),
        "attn_flash_own" => twin!("attn_flash_own_fa"),
        "attn_flash_own_bm32" => twin!("attn_flash_own_bm32_fa"),
        "attn_flash_own_bm16" => twin!("attn_flash_own_bm16_fa"),
        "attn_flash_own_fold" => twin!("attn_flash_own_fold_fa"),
        "attn_flash_own_fold_bm32" => twin!("attn_flash_own_fold_bm32_fa"),
        "attn_flash_own_fold_bm16" => twin!("attn_flash_own_fold_bm16_fa"),
        "attn_flash_warp" => twin!("attn_flash_warp_fa"),
        "attn_flash_warp_bm32" => twin!("attn_flash_warp_bm32_fa"),
        "attn_flash_warp_bda" => twin!("attn_flash_warp_bda_fa"),
        "attn_flash_warp_bm32_bda" => twin!("attn_flash_warp_bm32_bda_fa"),
        _ => return None,
    })
}
/// Whether the opt-in `VK_NV_cooperative_matrix2` flash partial (`attn_flash_cm2`) may dispatch:
/// `attn_flash.coopmat2` on a device that passed the coopmat2 gate and has the 16x16x16 f16
/// cooperative-matrix tier the flash prefill runs on.
pub(crate) fn flash_coopmat2_ok(
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
) -> bool {
    caps.coopmat2 && caps.f16_coopmat() && tuning.flash_coopmat2
}
/// Lever 2 on the WARP kernel (`attn_flash.dequant`): dequant-in-flash build that KEEPS the fast
/// register-tiled warp path — decodes the quantized GGUF block cache (Q4_0/Q4_1/Q5_0/Q5_1) to f16
/// in the QK/PV stage (native_decode `dqblk`), skipping the dequant_kv_f16 prepass without dropping
/// to the ~2x-slower `attn_flash_partial`. `None` for a format without a build. `bm32` picks the
/// small-tile twin (small-m deep-kv split tiles / `attn_flash.force_bm32` coverage).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_flash_warp_deq_spv(
    dt: infr_core::DType,
    bm32: bool,
) -> Option<(&'static str, &'static [u32])> {
    use infr_core::DType::{Q4_0, Q4_1, Q5_0, Q5_1};
    let (name, spv): (&'static str, &'static [u32]) = match (dt, bm32) {
        (Q4_0, false) => (
            "attn_flash_warp_deq_q4_0",
            ATTN_FLASH_WARP_DEQ_Q4_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_0_SPV_BYTES)),
        ),
        (Q4_0, true) => (
            "attn_flash_warp_deq_q4_0_bm32",
            ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_0_BM32_SPV_BYTES)),
        ),
        (Q4_1, false) => (
            "attn_flash_warp_deq_q4_1",
            ATTN_FLASH_WARP_DEQ_Q4_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_1_SPV_BYTES)),
        ),
        (Q4_1, true) => (
            "attn_flash_warp_deq_q4_1_bm32",
            ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q4_1_BM32_SPV_BYTES)),
        ),
        (Q5_0, false) => (
            "attn_flash_warp_deq_q5_0",
            ATTN_FLASH_WARP_DEQ_Q5_0_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_0_SPV_BYTES)),
        ),
        (Q5_0, true) => (
            "attn_flash_warp_deq_q5_0_bm32",
            ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_0_BM32_SPV_BYTES)),
        ),
        (Q5_1, false) => (
            "attn_flash_warp_deq_q5_1",
            ATTN_FLASH_WARP_DEQ_Q5_1_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_1_SPV_BYTES)),
        ),
        (Q5_1, true) => (
            "attn_flash_warp_deq_q5_1_bm32",
            ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV
                .get_or_init(|| spv_words(ATTN_FLASH_WARP_DEQ_Q5_1_BM32_SPV_BYTES)),
        ),
        _ => return None,
    };
    Some((name, spv))
}
/// The subgroup width `mla.comp`'s `-DMLA_SG` builds are compiled against and the pipeline pins.
/// The shader's own `MLA_SG_WIDTH` define must agree — `mla_sg_width_matches_host` reads it back
/// out of the shader text and compares, because nothing in the toolchain ties the two together and
/// a silent disagreement would leave `sgred[]` half-summed (a wrong score, not a crash).
pub(crate) const MLA_SG_WIDTH: u32 = 32;

/// Whether `Recorder::mla` takes the subgroup single-pass tier. Two conditions, both explicit:
///
/// * `caps` must be able to pin `MLA_SG_WIDTH` — the tier's cross-subgroup fixup sums exactly
///   `128 / MLA_SG_WIDTH` slots, so a workgroup split into any other number of subgroups would
///   read uninitialized shared memory. (The backend already refuses a device that cannot pin 32,
///   in `lib.rs`; this is the check at the point of use, so the kernel does not depend on that
///   one staying where it is.)
/// * The tuning parameter `mla.sg_enabled` = false forces the scalar two-pass builds.
///
/// False on any count degrades to the plain `mla*` builds, which need no subgroup capability
/// at all. NOT a bit-identical A/B: the tier's online softmax sums the same terms in a different
/// order.
pub(crate) fn mla_sg_tier(
    t: &crate::tuning::Tuning,
    caps: &infr_core::backend::Capabilities,
) -> bool {
    t.mla_sg_enabled && caps.subgroup_min <= MLA_SG_WIDTH && MLA_SG_WIDTH <= caps.subgroup_max
}

/// Name + SPIR-V for MLA attention (`mla.comp`) — DeepSeek V2/V3 absorbed-form latent attention.
///
/// Three independent axes, hence the eight builds. `ff` is YaRN's per-pair frequency divisor
/// binding (`-DFREQ_FACTORS`: the internal q_pe rope DIVIDES its angle by `ff[p]`); `bias` is
/// deepseek32's additive `[rows, kv_len]` top-k score mask (`-DKEY_BIAS`, `Op::Mla::key_bias`) —
/// those two decide the BINDING layout. `sg` is the tier: `-DMLA_SG` is the subgroup single-pass
/// build, which needs the pinned wave32 the scalar builds do not, so its name must differ (kernels
/// are cached by name, and `kernel_sg` and `kernel` would otherwise collide on one entry).
///
/// Returned as a pair, not as eight getters, so a caller cannot pair a name with another build's
/// SPIR-V.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn mla_kernel(sg: bool, ff: bool, bias: bool) -> (&'static str, &'static [u32]) {
    macro_rules! mla_build {
        ($name:literal, $spv:literal) => {{
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            (
                $name,
                S.get_or_init(|| {
                    spv_words(include_bytes!(concat!(env!("OUT_DIR"), "/", $spv, ".spv")))
                })
                .as_slice(),
            )
        }};
    }
    match (sg, ff, bias) {
        (false, false, false) => mla_build!("mla", "mla"),
        (false, true, false) => mla_build!("mla_ff", "mla_ff"),
        (false, false, true) => mla_build!("mla_bias", "mla_bias"),
        (false, true, true) => mla_build!("mla_ff_bias", "mla_ff_bias"),
        (true, false, false) => mla_build!("mla_sg", "mla_sg"),
        (true, true, false) => mla_build!("mla_sg_ff", "mla_sg_ff"),
        (true, false, true) => mla_build!("mla_sg_bias", "mla_sg_bias"),
        (true, true, true) => mla_build!("mla_sg_ff_bias", "mla_sg_ff_bias"),
    }
}

/// The dense mmq tile that reads both codes of the two-code activations in one pass (`-DACT_LO`,
/// weight by 64-bit address), for the dtypes that have one: every format whose GEMM reads the
/// block sum (`infr_core::tensor::MOE_MMQ_SACT_DTYPES`) and the common symmetric ones. The other
/// symmetric formats run their plain tile once per code.
pub(crate) fn native_gemm_mmq_lo_spv(
    dtype: infr_core::DType,
) -> Option<(&'static str, &'static [u32])> {
    macro_rules! spv {
        ($name:literal) => {{
            const BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".spv"));
            static S: OnceLock<Vec<u32>> = OnceLock::new();
            ($name, S.get_or_init(|| spv_words(BYTES)).as_slice())
        }};
    }
    Some(match dtype {
        infr_core::DType::Q4K => spv!("native_gemm_mmq_q4k_lo"),
        infr_core::DType::Q6K => spv!("native_gemm_mmq_q6k_lo"),
        infr_core::DType::Q5_0 => spv!("native_gemm_mmq_q5_0_lo"),
        infr_core::DType::Q8_0 => spv!("native_gemm_mmq_q8_0_lo"),
        infr_core::DType::Q4_1 => spv!("native_gemm_mmq_q4_1_lo"),
        infr_core::DType::Q5_1 => spv!("native_gemm_mmq_q5_1_lo"),
        infr_core::DType::Q5K => spv!("native_gemm_mmq_q5k_lo"),
        _ => return None,
    })
}

/// `INFR_NO_ATTN_HD=1` (`kernels.vulkan.no_attn_hd_spec`) — select the `-DNO_HD_SPEC` attn_partial
/// variants (general loops only).
///
/// Takes the knob as a BORROWED config: it used to be a `std::env::var` here, deliberately
/// un-memoized because a `OnceLock` latched whatever the first attention record saw and made the
/// knob unsettable from a test. Reading it off the recorder's backing `Config` removes both
/// the memo question and the `getenv`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_hd_spec_disabled(vk: &infr_core::config::VulkanCfg) -> bool {
    vk.no_attn_hd_spec
}

/// (kernel name, SPIR-V) for the TurboQuant KV quantize of `dt` (`src_f16` = f16 K, else f32 V).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn quant_turbo_kernel(
    dt: infr_core::DType,
    src_f16: bool,
) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, src_f16) {
        (Turbo2, false) => ("quant_turbo_t2", quant_turbo_t2_spv()),
        (Turbo2, true) => ("quant_turbo_t2_f16", quant_turbo_t2_f16_spv()),
        (Turbo3, false) => ("quant_turbo_t3", quant_turbo_t3_spv()),
        (Turbo3, true) => ("quant_turbo_t3_f16", quant_turbo_t3_f16_spv()),
        (Turbo4, false) => ("quant_turbo_t4", quant_turbo_t4_spv()),
        (Turbo4, true) => ("quant_turbo_t4_f16", quant_turbo_t4_f16_spv()),
        _ => unreachable!("quant_turbo_kernel for non-turbo dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the TurboQuant KV dequant→f16 of `dt`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn dequant_turbo_kernel(dt: infr_core::DType) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match dt {
        Turbo2 => ("dequant_turbo_t2", dequant_turbo_t2_spv()),
        Turbo3 => ("dequant_turbo_t3", dequant_turbo_t3_spv()),
        Turbo4 => ("dequant_turbo_t4", dequant_turbo_t4_spv()),
        _ => unreachable!("dequant_turbo_kernel for non-turbo dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the dense KV cast-store into `dst_dt` (F32/Bf16), `src_f16` = f16 K.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn store_kv_dense_kernel(
    dst_dt: infr_core::DType,
    src_f16: bool,
) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dst_dt, src_f16) {
        (F32, false) => ("store_kv_f32", store_kv_f32_spv()),
        (F32, true) => ("store_kv_f32_from_f16", store_kv_f32_from_f16_spv()),
        (Bf16, false) => ("store_kv_bf16", store_kv_bf16_spv()),
        (Bf16, true) => ("store_kv_bf16_from_f16", store_kv_bf16_from_f16_spv()),
        _ => unreachable!("store_kv_dense_kernel for non-dense KV dtype {dst_dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the KV quantize kernel of `dt` (`src_f16` = f16 K source, else f32 V).
/// Distinct names per variant so the recorder's name-keyed pipeline cache never collides.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn quant_kv_kernel(
    dt: infr_core::DType,
    src_f16: bool,
) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, src_f16) {
        (Q4_0, false) => ("quant_kv_q4_0", quant_kv_q4_0_spv()),
        (Q4_0, true) => ("quant_kv_q4_0_f16", quant_kv_q4_0_f16_spv()),
        (Q4_1, false) => ("quant_kv_q4_1", quant_kv_q4_1_spv()),
        (Q4_1, true) => ("quant_kv_q4_1_f16", quant_kv_q4_1_f16_spv()),
        (Q5_0, false) => ("quant_kv_q5_0", quant_kv_q5_0_spv()),
        (Q5_0, true) => ("quant_kv_q5_0_f16", quant_kv_q5_0_f16_spv()),
        (Q5_1, false) => ("quant_kv_q5_1", quant_kv_q5_1_spv()),
        (Q5_1, true) => ("quant_kv_q5_1_f16", quant_kv_q5_1_f16_spv()),
        (Iq4Nl, false) => ("quant_kv_iq4_nl", quant_kv_iq4_nl_spv()),
        (Iq4Nl, true) => ("quant_kv_iq4_nl_f16", quant_kv_iq4_nl_f16_spv()),
        _ => unreachable!("quant_kv_kernel for non-KV-quant dtype {dt:?}"),
    }
}

/// (kernel name, SPIR-V) for the KV dequant→f16 prefix expander of `dt`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn dequant_kv_kernel(dt: infr_core::DType) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match dt {
        Q4_0 => ("dequant_kv_q4_0", dequant_kv_q4_0_spv()),
        Q4_1 => ("dequant_kv_q4_1", dequant_kv_q4_1_spv()),
        Q5_0 => ("dequant_kv_q5_0", dequant_kv_q5_0_spv()),
        Q5_1 => ("dequant_kv_q5_1", dequant_kv_q5_1_spv()),
        Iq4Nl => ("dequant_kv_iq4_nl", dequant_kv_iq4_nl_spv()),
        Bf16 => ("dequant_kv_bf16", dequant_kv_bf16_spv()),
        _ => unreachable!("dequant_kv_kernel for non-prepass KV dtype {dt:?}"),
    }
}

/// The rows-batched split-K pass-1 build taking `gqa_heads` query heads of one kv head per
/// workgroup (1, 2 or 4, already narrowed by [`attn_mrows_gqa_heads`]) in the bound or the
/// device-address (`bda`) form, for a `subgroup` of 16 or 32 lanes (`attn_mrows.subgroup`). `None`
/// for any other `gqa_heads` or `subgroup`.
pub(crate) fn attn_mrows_kernel(
    gqa_heads: usize,
    bda: bool,
    subgroup: u32,
) -> Option<(&'static str, &'static [u32])> {
    Some(match (subgroup, gqa_heads, bda) {
        (32, 1, false) => ("attn_partial_mrows_c256", attn_partial_mrows_c256_spv()),
        (32, 1, true) => (
            "attn_partial_mrows_c256_bda",
            attn_partial_mrows_c256_bda_spv(),
        ),
        (32, 2, false) => (
            "attn_partial_mrows_c256_g2",
            attn_partial_mrows_c256_g2_spv(),
        ),
        (32, 2, true) => (
            "attn_partial_mrows_c256_g2_bda",
            attn_partial_mrows_c256_g2_bda_spv(),
        ),
        (32, 4, false) => (
            "attn_partial_mrows_c256_g4",
            attn_partial_mrows_c256_g4_spv(),
        ),
        (32, 4, true) => (
            "attn_partial_mrows_c256_g4_bda",
            attn_partial_mrows_c256_g4_bda_spv(),
        ),
        (16, 1, false) => (
            "attn_partial_mrows_c256_sg16",
            attn_partial_mrows_c256_sg16_spv(),
        ),
        (16, 1, true) => (
            "attn_partial_mrows_c256_bda_sg16",
            attn_partial_mrows_c256_bda_sg16_spv(),
        ),
        (16, 2, false) => (
            "attn_partial_mrows_c256_g2_sg16",
            attn_partial_mrows_c256_g2_sg16_spv(),
        ),
        (16, 2, true) => (
            "attn_partial_mrows_c256_g2_bda_sg16",
            attn_partial_mrows_c256_g2_bda_sg16_spv(),
        ),
        (16, 4, false) => (
            "attn_partial_mrows_c256_g4_sg16",
            attn_partial_mrows_c256_g4_sg16_spv(),
        ),
        (16, 4, true) => (
            "attn_partial_mrows_c256_g4_bda_sg16",
            attn_partial_mrows_c256_g4_bda_sg16_spv(),
        ),
        _ => return None,
    })
}

/// Shared memory, in bytes, of the `-DSC_MAX=256u` rows-batched builds taking `gqa_heads` heads at
/// `subgroup` lanes: per (head, row) slot the score staging (`sc`), the reduction lanes (`red`) and
/// the V partials of every subgroup but the first (`vsh`), of which a 64-invocation workgroup has
/// `64 / subgroup - 1`. `attn_mrows_shared_matches_shader` reads the declarations back out of the
/// shader.
pub(crate) const fn attn_mrows_shared_bytes(gqa_heads: usize, subgroup: u32) -> u32 {
    const RB: usize = 4;
    const SC: usize = crate::adapter::ATTN_MROWS_CHUNK;
    const WG: usize = 64;
    const F32: usize = std::mem::size_of::<f32>();
    const VEC4: usize = 4 * F32;
    let extra_subgroups = WG / subgroup as usize - 1;
    (gqa_heads * RB * (SC * F32 + WG * F32 + extra_subgroups * 32 * VEC4)) as u32
}

/// The heads of one kv group a rows-batched attention workgroup takes (`attn_mrows.gqa_heads`)
/// for a layer of `nh` heads over `nkv` kv heads: [`attn_gqa_heads`]'s narrowing, further
/// narrowed to the largest count whose `subgroup`-lane build fits `max_shared` bytes of shared
/// memory.
pub(crate) fn attn_mrows_gqa_heads(
    want: usize,
    nh: usize,
    nkv: usize,
    max_shared: u32,
    subgroup: u32,
) -> usize {
    let mut g = attn_gqa_heads(want, nh, nkv);
    while g > 1 && attn_mrows_shared_bytes(g, subgroup) > max_shared {
        g /= 2;
    }
    g
}

/// Threads per workgroup of every `attn_decode.comp` build (its `local_size_x`).
pub(crate) const ATTN_DECODE_WG: u32 = 64;

/// Lanes that share one key's dot product in every `attn_decode.comp` build: the whole subgroup
/// the pass is pinned to (`requiredSubgroupSize`, which the split-K pass 1 also pins its
/// `attn_partial` fallback to), reduced by a plain (never clustered) `subgroupAdd`.
pub(crate) const ATTN_DECODE_DSW: u32 = 32;

/// The decode-only split-K pass-1 build for `(hd, swa, dynac)` with `gqa_heads` query heads per
/// workgroup, or `None` when no member of the family covers the shape (the caller then keeps its
/// general `attn_partial` selection).
///
/// `swa` is `window > 0`: those builds carry BOTH the window mask floor and the ring-row modulo,
/// so they are correct on a ring cache and on a full-context one. `hd` must be exactly 128, 256 or
/// 512 — every other head dim keeps `attn_partial`'s runtime `hd4` loops. `gqa_heads` 2 and 4
/// (the `-DGQA_G` builds, see [`attn_decode_gqa_heads`]) exist for hd 128 without a window only.
pub(crate) fn attn_decode_kernel(
    hd: usize,
    swa: bool,
    dynac: bool,
    gqa_heads: usize,
) -> Option<(&'static str, &'static [u32])> {
    Some(match (hd, swa, dynac, gqa_heads) {
        (128, false, false, 1) => ("attn_decode", attn_decode_spv()),
        (128, false, true, 1) => ("attn_decode_dynac", attn_decode_dynac_spv()),
        (128, false, false, 2) => ("attn_decode_g2", attn_decode_g2_spv()),
        (128, false, true, 2) => ("attn_decode_g2_dynac", attn_decode_g2_dynac_spv()),
        (128, false, false, 4) => ("attn_decode_g4", attn_decode_g4_spv()),
        (128, false, true, 4) => ("attn_decode_g4_dynac", attn_decode_g4_dynac_spv()),
        (128, true, false, 1) => ("attn_decode_swa", attn_decode_swa_spv()),
        (128, true, true, 1) => ("attn_decode_swa_dynac", attn_decode_swa_dynac_spv()),
        (256, false, false, 1) => ("attn_decode_hd256", attn_decode_hd256_spv()),
        (256, false, true, 1) => ("attn_decode_hd256_dynac", attn_decode_hd256_dynac_spv()),
        (256, true, false, 1) => ("attn_decode_hd256_swa", attn_decode_hd256_swa_spv()),
        (256, true, true, 1) => (
            "attn_decode_hd256_swa_dynac",
            attn_decode_hd256_swa_dynac_spv(),
        ),
        (512, false, false, 1) => ("attn_decode_hd512", attn_decode_hd512_spv()),
        (512, false, true, 1) => ("attn_decode_hd512_dynac", attn_decode_hd512_dynac_spv()),
        (512, true, false, 1) => ("attn_decode_hd512_swa", attn_decode_hd512_swa_spv()),
        (512, true, true, 1) => (
            "attn_decode_hd512_swa_dynac",
            attn_decode_hd512_swa_dynac_spv(),
        ),
        _ => return None,
    })
}
/// The query heads one `attn_decode` workgroup takes for a layer of `nh` heads over `nkv` kv heads
/// when `attn_split.decode_gqa_heads` is `want`: its step for the layer's K/V size, [`attn_gqa_heads`]
/// narrowing it to a count that divides the heads per kv head. Only hd 128 without a window has
/// the `-DGQA_G` builds, so every other shape takes 1. `kv_bytes` is the layer's K and V together
/// ([`decode_kv_bytes`]); `llc_bytes` is `device.llc_bytes`, 0 when it is not known — a fixed
/// value still forces, but a ladder does not group against a figure that is not there.
pub(crate) fn attn_decode_gqa_heads(
    want: &Schedule,
    nh: usize,
    nkv: usize,
    hd: usize,
    window: usize,
    kv_bytes: u64,
    llc_bytes: u64,
) -> usize {
    if hd != 128 || window != 0 {
        return 1;
    }
    let heads = match want {
        Schedule::Fixed(v) => *v,
        _ if llc_bytes == 0 => 1,
        _ => want.eval(&DECODE_GQA_LADDER, kv_bytes, llc_bytes),
    };
    attn_gqa_heads(usize::try_from(heads).unwrap_or(usize::MAX), nh, nkv)
}

/// The G=4 threshold of the built-in decode ladder, in multiples of `device.llc_bytes`. The
/// 9060 XT's Qwen3-8B measurement is the deepest cell there at four caches' worth of K/V a
/// layer, and four heads a workgroup wins it (plan 26 S2; `docs/perf/vulkan-long-context.md`).
pub(crate) const DECODE_GQA_G4_AT_LLC: u64 = 4;

/// The built-in ladder `attn_split.decode_gqa_heads = auto` runs: one query head a workgroup
/// while a layer's K and V fit `device.llc_bytes`, two from one cache's worth, four from
/// [`DECODE_GQA_G4_AT_LLC`]. A device's row can replace it with its own ladder.
pub(crate) const DECODE_GQA_LADDER: Ladder =
    Ladder::from_steps(&[(0, 1), (1000, 2), (DECODE_GQA_G4_AT_LLC * 1000, 4)]);

/// The bytes a decode layer's K and V caches hold at `kv_len`: both tensors, `nkv * hd` elements
/// a row at `element` bytes each (2 for f16, 1 for a Q8_0 cache; Q8's scales are ignored). The
/// Q8 figure is unused until a grouped Q8 build exists: the grouped replay pass returns before
/// it reaches this, so a Q8 cache never groups.
pub(crate) fn decode_kv_bytes(kv_len: usize, nkv: usize, hd: usize, element: u8) -> u64 {
    2 * (kv_len as u64) * (nkv as u64) * (hd as u64) * u64::from(element)
}

/// One decode attention's group decision as a replay tape recorded it, so the adapter can tell
/// when the live depth has moved a layer into another ladder band and the tape must be recorded
/// again ([`attn_decode_gqa_heads`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeGqa {
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub window: usize,
    /// Bytes an element of this layer's K/V cache takes (2 f16, 1 Q8).
    pub element: u8,
    /// The query heads a workgroup takes, as recorded.
    pub heads: usize,
}

/// (kernel name, SPIR-V) for the mainline-INLINE split-K decode partial pass (`attn_partial`,
/// `-DKMAINLINE -DVMAINLINE -DFMT_* -DKV_BDA`) of the low-bit block quant `dt`. `nohd` selects the
/// `-DNO_HD_SPEC` A/B twin (INFR_NO_ATTN_HD). Covers the formats with a coalesced inline vec4 decoder
/// (q4_0/q4_1/q5_0/q5_1); iq4_nl (codebook gather) + other prepass dtypes keep the dequant→f16 path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn attn_partial_ml_kernel(
    dt: infr_core::DType,
    nohd: bool,
) -> (&'static str, &'static [u32]) {
    use infr_core::DType::*;
    match (dt, nohd) {
        (Q4_0, false) => ("attn_partial_ml_q4_0_bda", attn_partial_ml_q4_0_bda_spv()),
        (Q4_0, true) => (
            "attn_partial_ml_q4_0_nohd_bda",
            attn_partial_ml_q4_0_nohd_bda_spv(),
        ),
        (Q4_1, false) => ("attn_partial_ml_q4_1_bda", attn_partial_ml_q4_1_bda_spv()),
        (Q4_1, true) => (
            "attn_partial_ml_q4_1_nohd_bda",
            attn_partial_ml_q4_1_nohd_bda_spv(),
        ),
        (Q5_0, false) => ("attn_partial_ml_q5_0_bda", attn_partial_ml_q5_0_bda_spv()),
        (Q5_0, true) => (
            "attn_partial_ml_q5_0_nohd_bda",
            attn_partial_ml_q5_0_nohd_bda_spv(),
        ),
        (Q5_1, false) => ("attn_partial_ml_q5_1_bda", attn_partial_ml_q5_1_bda_spv()),
        (Q5_1, true) => (
            "attn_partial_ml_q5_1_nohd_bda",
            attn_partial_ml_q5_1_nohd_bda_spv(),
        ),
        _ => unreachable!("attn_partial_ml_kernel for non-inline-decode KV dtype {dt:?}"),
    }
}
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// mul_mm-style warp-tiled coopmat GEMM `C[m,n]=A[m,k]·B[k,n]`. m,n %128, k %16.
    pub fn matmul_warp(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        assert!(m.is_multiple_of(128) && n.is_multiple_of(128) && k.is_multiple_of(16));
        let kern = self.kernel_sg("gemm_warp", gemm_warp_spv(), 3, 12, 32);
        self.run_gemm(kern, a, b, m, k, n, (n / 128) as u32, (m / 128) as u32)
    }

    /// Tiled cooperative-matrix GEMM (shared-memory, 64x64 tiles): `C[m,n]=A[m,k]*B[k,n]`.
    /// f16 inputs, f32 output. v1 requires m,n multiples of 64 and k multiple of 32.
    pub fn matmul_f16(
        &self,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<Vec<f32>> {
        assert!(
            m.is_multiple_of(64) && n.is_multiple_of(64) && k.is_multiple_of(32),
            "tiled coopmat GEMM needs m,n %64 and k %32 (got {m},{k},{n})"
        );
        let kern = self.kernel_sg("gemm_coopmat_tiled", gemm_tiled_spv(), 3, 12, 32);
        self.run_gemm(kern, a, b, m, k, n, (n / 64) as u32, (m / 64) as u32)
    }

    /// Benchmark ONLY the tiled GEMM dispatch (weights pre-uploaded as f16; no host
    /// conversion / transfer in the loop). Returns avg seconds per dispatch.
    #[doc(hidden)]
    pub fn bench_tiled_gemm(&self, m: usize, k: usize, n: usize, iters: usize) -> f64 {
        let kern = self.kernel_sg("gemm_coopmat_tiled", gemm_tiled_spv(), 3, 12, 32);
        let a16 = vec![0u16; m * k];
        let b16 = vec![0u16; k * n];
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_c = self.alloc(m * n * 4, BufferUsage::Activations).unwrap();
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))
            .unwrap();
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))
            .unwrap();

        // `expect` matches the surrounding `unwrap`s: this is a `#[doc(hidden)]` bench helper
        // returning `f64`, and it downcasts buffers IT just allocated three lines up, so a failure
        // here is impossible short of a refactor bug — and the bench harness has no error channel.
        let bufs = [
            as_vk_buf(buf_a.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_b.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_c.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
        ];
        let binding = self.eager_bind(&kern, &bufs).unwrap();

        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());
        let (gx, gy) = ((n / 64) as u32, (m / 64) as u32);

        let dispatch = || {
            let shared = &self.shared;
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
                binding.bind(shared, cmd, kern.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    kern.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                shared.device.cmd_dispatch(cmd, gx, gy, 1);
            })
            .unwrap();
        };
        dispatch(); // warm
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dispatch();
        }
        t.elapsed().as_secs_f64() / iters as f64
    }

    /// Benchmark the mul_mm-style warp-tiled GEMM (m,n %128, k %16). Returns avg sec/dispatch.
    #[doc(hidden)]
    pub fn bench_warp_gemm(&self, m: usize, k: usize, n: usize, iters: usize) -> f64 {
        let kern = self.kernel_sg("gemm_warp", gemm_warp_spv(), 3, 12, 32);
        let a16 = vec![0u16; m * k];
        let b16 = vec![0u16; k * n];
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging).unwrap();
        let buf_c = self.alloc(m * n * 4, BufferUsage::Activations).unwrap();
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))
            .unwrap();
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))
            .unwrap();
        // `expect` matches the surrounding `unwrap`s: this is a `#[doc(hidden)]` bench helper
        // returning `f64`, and it downcasts buffers IT just allocated three lines up, so a failure
        // here is impossible short of a refactor bug — and the bench harness has no error channel.
        let bufs = [
            as_vk_buf(buf_a.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_b.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
            as_vk_buf(buf_c.as_ref())
                .expect("bench buffer is a VkBuffer")
                .buffer,
        ];
        let binding = self.eager_bind(&kern, &bufs).unwrap();
        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());
        let (gx, gy) = ((n / 128) as u32, (m / 128) as u32);
        let dispatch = || {
            let shared = &self.shared;
            self.one_shot(|cmd| unsafe {
                shared
                    .device
                    .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
                binding.bind(shared, cmd, kern.pipeline_layout);
                shared.device.cmd_push_constants(
                    cmd,
                    kern.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &push,
                );
                shared.device.cmd_dispatch(cmd, gx, gy, 1);
            })
            .unwrap();
        };
        dispatch(); // warm
        let t = std::time::Instant::now();
        for _ in 0..iters {
            dispatch();
        }
        t.elapsed().as_secs_f64() / iters as f64
    }

    fn run_gemm(
        &self,
        kern: super::ops::ComputeKernel,
        a: &[f32],
        b: &[f32],
        m: usize,
        k: usize,
        n: usize,
        gx: u32,
        gy: u32,
    ) -> Result<Vec<f32>> {
        assert_eq!(a.len(), m * k);
        assert_eq!(b.len(), k * n);

        let a16: Vec<u16> = a.iter().map(|x| f16::from_f32(*x).to_bits()).collect();
        let b16: Vec<u16> = b.iter().map(|x| f16::from_f32(*x).to_bits()).collect();
        let buf_a = self.alloc(a16.len() * 2, BufferUsage::Staging)?;
        let buf_b = self.alloc(b16.len() * 2, BufferUsage::Staging)?;
        let buf_c = self.alloc(m * n * 4, BufferUsage::Readback)?;
        self.upload(buf_a.as_ref(), bytemuck::cast_slice(&a16))?;
        self.upload(buf_b.as_ref(), bytemuck::cast_slice(&b16))?;

        let bufs = [
            as_vk_buf(buf_a.as_ref())?.buffer,
            as_vk_buf(buf_b.as_ref())?.buffer,
            as_vk_buf(buf_c.as_ref())?.buffer,
        ];
        let binding = self.eager_bind(&kern, &bufs)?;

        let mut push = [0u8; 12];
        push[0..4].copy_from_slice(&(m as u32).to_le_bytes());
        push[4..8].copy_from_slice(&(n as u32).to_le_bytes());
        push[8..12].copy_from_slice(&(k as u32).to_le_bytes());

        let shared = &self.shared;
        self.one_shot(|cmd| unsafe {
            shared
                .device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kern.pipeline);
            binding.bind(shared, cmd, kern.pipeline_layout);
            shared.device.cmd_push_constants(
                cmd,
                kern.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push,
            );
            shared.device.cmd_dispatch(cmd, gx, gy, 1);
        })?;

        let mut c_bytes = vec![0u8; m * n * 4];
        self.download(buf_c.as_ref(), &mut c_bytes)?;
        Ok(bytemuck::cast_slice(&c_bytes).to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every tile name the dense warp GEMM family can pick for `dtype`: the plain, narrow,
    /// A_GLOBAL, split-K and A_DIRECT tiles of each row-tile height.
    fn warp_tile_names(dtype: infr_core::DType) -> Vec<&'static str> {
        [
            native_gemm_warp_kernel_name(dtype),
            native_gemm_warp_n128_kernel_name(dtype),
            native_gemm_warp_ag_kernel_name(dtype),
            native_gemm_warp_n128_ag_kernel_name(dtype),
            native_gemm_warp_sk_ag_kernel_name(dtype),
            native_gemm_warp_sk_kernel_name(dtype),
            native_gemm_warp_n128_ag_bm32_kernel_name(dtype),
            native_gemm_warp_n128_ag_bm16_kernel_name(dtype),
            native_gemm_warp_n128_direct_kernel_name(dtype),
            native_gemm_warp_n128_direct_bm32_kernel_name(dtype),
            native_gemm_warp_n128_direct_bm16_kernel_name(dtype),
        ]
        .into_iter()
        .flatten()
        .collect()
    }

    /// The generated list of fresh-accumulator builds is every `_fa` stem the build emits (so
    /// `every_fresh_acc_twin_builds` cannot skip one), and each is the twin of a built plain
    /// stem, the dense-GEMM ones by the name map `native_gemm_routed_name` reads.
    #[test]
    fn the_fresh_acc_stem_list_is_every_built_twin() {
        let built: Vec<&str> = crate::precision_table::BUILT_STEMS
            .iter()
            .copied()
            .filter(|s| s.ends_with("_fa"))
            .collect();
        assert!(!built.is_empty());
        assert_eq!(FRESH_ACC_STEMS, built.as_slice());
        for stem in FRESH_ACC_STEMS {
            let plain = stem.strip_suffix("_fa").expect("an `_fa` stem");
            assert!(
                crate::precision_table::BUILT_STEMS.contains(&plain),
                "{stem}"
            );
            if stem.starts_with("native_gemm") {
                assert_eq!(native_gemm_fresh_acc_name(plain), Some(*stem));
            }
        }
    }

    /// `gemm.coopmat_fresh_acc` routes each dense warp tile of an F16, BF16 or K-quant weight to
    /// its built `_fa` twin and every other format's tile to itself, and off routes every tile to
    /// itself.
    #[test]
    fn fresh_acc_routes_the_float_and_k_quant_warp_tiles_to_their_twins() {
        use infr_core::DType::*;
        let mut twinned = 0;
        for dtype in [F16, Bf16, Q2K, Q3K, Q4K, Q5K, Q6K] {
            for name in warp_tile_names(dtype) {
                assert_eq!(native_gemm_routed_name(name, false), name);
                let twin = native_gemm_routed_name(name, true);
                assert_eq!(twin, format!("{name}_fa"), "{dtype:?}");
                assert!(
                    crate::precision_table::BUILT_STEMS.contains(&twin),
                    "`{twin}` is not built"
                );
                twinned += 1;
            }
        }
        assert!(twinned > 0, "no tile was routed");
        for dtype in [Q4_0, Q5_0, Q5_1, Q8_0, Iq4Nl, Iq4Xs] {
            let names = warp_tile_names(dtype);
            assert!(!names.is_empty(), "{dtype:?} has no warp tile");
            for name in names {
                assert_eq!(native_gemm_routed_name(name, true), name, "{dtype:?}");
            }
        }
        // The 64x64 tile of a format has no twin either.
        assert_eq!(
            native_gemm_routed_name(crate::linear::native_gemm_kernel_name(Q4K), true),
            crate::linear::native_gemm_kernel_name(Q4K)
        );
    }

    /// `attn_nc_fa.gqa_heads` narrows to a head count dividing the heads per kv head, so a GQA
    /// tile never spans two kv heads, and every count it can return has a build at every head
    /// dim, with the same row tile as the one-head build.
    #[test]
    fn attn_gqa_heads_divides_the_kv_group() {
        // (want, nh, nkv, taken)
        for (want, nh, nkv, g) in [
            (1, 32, 8, 1),
            (2, 32, 8, 2),
            (4, 32, 8, 4),
            (4, 16, 8, 2),
            (2, 16, 8, 2),
            (4, 16, 16, 1),
            (2, 40, 8, 1),
            (4, 48, 8, 2),
            (4, 16, 1, 4),
            (4, 4, 8, 1),
            (4, 4, 0, 1),
        ] {
            assert_eq!(
                attn_gqa_heads(want, nh, nkv),
                g,
                "want {want}, nh {nh}, nkv {nkv}"
            );
        }
        for hd in [64, 128, 256, 512] {
            for pv in [true, false] {
                let one = attn_nc_fa_spv(hd, pv, 1, 32).expect("one-head build").2;
                for g in [2, 4] {
                    let (name, _, bm) = attn_nc_fa_spv(hd, pv, g, 32).expect("GQA build");
                    assert!(name.ends_with(&format!("_g{g}")), "{name}");
                    assert_eq!(bm, one, "{name}: row tile");
                }
            }
            assert!(attn_nc_fa_spv(hd, true, 3, 32).is_none());
        }
    }

    /// `attn_nc_fa.rows = 64` takes the `_r64` build only for a GQA tile of hd <= 256 on a device
    /// whose shared memory holds it, and that build's tile is 64 rows; every other layer keeps
    /// the 32-row (or hd=512 16-row) build, and no 64-row build exists for a shape `attn_nc_fa_rows`
    /// would not take.
    #[test]
    fn attn_nc_fa_rows_takes_64_only_where_built_and_fitting() {
        let fits = NC_FA_ROWS64_SHARED_BYTES;
        for (want, gqa, hd, shared, rows) in [
            (32, 2, 128, fits, 32),
            (64, 2, 128, fits, 64),
            (64, 4, 256, fits, 64),
            (64, 2, 128, 65536, 64),
            (64, 2, 128, fits - 1, 32),
            (64, 2, 128, 32768, 32),
            (64, 1, 128, fits, 32),
            (64, 2, 257, fits, 32),
            (64, 4, 512, fits, 32),
        ] {
            assert_eq!(
                attn_nc_fa_rows(want, gqa, hd, shared),
                rows,
                "want {want}, gqa {gqa}, hd {hd}, shared {shared}"
            );
        }
        for hd in [64, 128, 192, 256] {
            for pv in [true, false] {
                for g in [2, 4] {
                    let pvs = if pv { "" } else { "_pvfull" };
                    let ceil = if hd <= 128 { 128 } else { 256 };
                    let (name, _, bm) = attn_nc_fa_spv(hd, pv, g, 64).expect("64-row build");
                    assert_eq!(name, format!("attn_nc_fa_hd{ceil}{pvs}_g{g}_r64"));
                    assert_eq!(bm, 64, "{name}: row tile");
                }
                assert!(attn_nc_fa_spv(hd, pv, 1, 64).is_none());
            }
        }
        for pv in [true, false] {
            for g in [1, 2, 4] {
                assert!(attn_nc_fa_spv(512, pv, g, 64).is_none());
            }
        }
    }

    /// The shared memory each `attn_nc_fa` module declares, read back from its SPIR-V, is what
    /// [`nc_fa_shared_bytes`] computes, so the formula behind [`NC_FA_ROWS64_SHARED_BYTES`] cannot
    /// drift from the shader. Every build but the gated `_r64` ones stays within the 32 KB every
    /// Vulkan device guarantees.
    #[test]
    fn nc_fa_builds_fit_their_shared_memory_budget() {
        const GUARANTEED: usize = 32768; // `maxComputeSharedMemorySize` floor in the Vulkan spec
        let mut seen = 0;
        for hd in [128, 256, 512] {
            for pv in [true, false] {
                for g in [1, 2, 4] {
                    for rows in [32, 64] {
                        let Some((name, words, bm)) = attn_nc_fa_spv(hd, pv, g, rows) else {
                            continue;
                        };
                        let bytes = spirv_workgroup_bytes(words);
                        assert_eq!(
                            bytes,
                            nc_fa_shared_bytes(bm, hd.next_power_of_two().max(128)),
                            "{name}: the module's shared memory is not the formula's"
                        );
                        // The `_r64` builds are gated by `NC_FA_ROWS64_SHARED_BYTES`, the formula's
                        // largest value for them, which the equality above ties to the module.
                        if !name.ends_with("_r64") {
                            assert!(bytes <= GUARANTEED, "{name} needs {bytes} bytes");
                        }
                        seen += 1;
                    }
                }
            }
        }
        // The loop ran over the builds there are: 6 one-head and GQA shapes per ceiling, and the
        // `_r64` ones.
        assert_eq!(seen, 6 * 3 + 8, "the build matrix changed");
    }

    /// The `attn_nc_fa` modules read f16 K/V/Q as raw `uvec2` words, so they need neither the
    /// `Float16` capability (`shaderFloat16`) nor `StorageBuffer16BitAccess`, which the gate
    /// `nc_fa_admits` never checks.
    #[test]
    fn nc_fa_builds_declare_no_f16_capability() {
        // SPIR-V `Capability` enumerants (spirv.h).
        const SHADER: u32 = 1;
        const FLOAT16: u32 = 9;
        const STORAGE_BUFFER_16BIT_ACCESS: u32 = 4433;
        let mut seen = 0;
        for hd in [128, 256, 512] {
            for pv in [true, false] {
                for g in [1, 2, 4] {
                    for rows in [32, 64] {
                        let Some((name, words, _)) = attn_nc_fa_spv(hd, pv, g, rows) else {
                            continue;
                        };
                        let caps = spirv_capabilities(words);
                        // The scan sees the module's capabilities at all.
                        assert!(caps.contains(&SHADER), "{name}: {caps:?}");
                        assert!(!caps.contains(&FLOAT16), "{name} declares Float16");
                        assert!(
                            !caps.contains(&STORAGE_BUFFER_16BIT_ACCESS),
                            "{name} declares StorageBuffer16BitAccess"
                        );
                        seen += 1;
                    }
                }
            }
        }
        assert_eq!(seen, 6 * 3 + 8, "the build matrix changed");
    }

    /// [`NC_FA_ROWS64_SHARED_BYTES`] is what decides whether a device can take the 64-row
    /// `attn_nc_fa` builds; the shader declares the arrays. Its declarations (and no others) must
    /// be the ones the Rust side counts, and each `_r64` build must pass `-DROWS64`.
    #[test]
    fn nc_fa_rows64_shared_matches_shader() {
        let src = include_str!("../shaders/attn_nc_fa.comp");
        for want in [
            "const uint THREADS = 256u;",
            "const uint BN = 64u;",
            "const uint KC = 32u;",
            "const uint VC = 64u;",
            "const uint QP4 = KC / 4u + 1u;",
            "const uint QS_PITCH = HD_MAX / 4u;",
            "const uint QS_PITCH = QP4;",
            "#if HD_MAX == 128 || HD_MAX == 512",
            "#define Q_ONCE",
            "const uint VP4 = VC / 4u;",
            "const uint SP = BN + 4u;",
            "const uint SP4 = SP / 4u;",
            "const uint SM_T = THREADS / BM_ONE;",
            "#define BM_ONE 32u",
            "#define BM 64u",
            "shared uvec2 Qs[BM * QS_PITCH];",
            "shared uvec2 KVs[BN * VP4];",
            "shared vec4 Ss[BM * SP4];",
            "shared float redm[BM * SM_T];",
            "shared float reds[BM * SM_T];",
            "shared float mrow[BM];",
            "shared float lrow[BM];",
            "shared float corr[BM];",
        ] {
            assert!(src.contains(want), "attn_nc_fa.comp lacks `{want}`");
        }
        let shared = src
            .lines()
            .filter(|l| l.trim_start().starts_with("shared "))
            .count();
        assert_eq!(shared, 8, "attn_nc_fa.comp declares other shared memory");
        let build = include_str!("../build/shaders/attn.rs");
        for hd in [128, 256] {
            for pv in [true, false] {
                for g in [2, 4] {
                    let (name, _, _) = attn_nc_fa_spv(hd, pv, g, 64).expect("64-row build");
                    let at = build
                        .find(&format!("\"{name}\""))
                        .unwrap_or_else(|| panic!("{name} not in build/shaders/attn.rs"));
                    let entry = &build[at..at + build[at..].find(')').expect("entry end")];
                    for want in ["\"-DROWS64\"".to_string(), format!("\"-DGQA_G={g}u\"")] {
                        assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
                    }
                }
            }
        }
    }

    /// The shared-memory bytes the host counts for the rows-batched builds are the ones the shader
    /// declares, at both subgroup widths: its declarations (and no others) are the ones counted
    /// (the 32-lane `vsh` and the 16-lane one sit in an `#if SG == 16` pair), and each build passes
    /// the `-DSC_MAX`, `-DGQA_G`, `-DKV_BDA` and `-DSG` it is named for. Every 32-lane build fits
    /// the 32 KB shared memory most devices report; the 16-lane four-head one does not, and
    /// `attn_mrows_gqa_heads` narrows it on a device that has less (see its test).
    #[test]
    fn attn_mrows_shared_matches_shader() {
        let src = include_str!("../shaders/attn_partial_mrows.comp");
        for want in [
            "const uint RB = 4u;",
            "const uint NS = GQA_G * RB;",
            "const uint SC = SC_MAX;",
            "shared float sc[NS * SC];",
            "shared float red[NS * 64u];",
            "shared vec4 vsh[NS * 32u];",
            "shared vec4 vsh[(NSG - 1u) * NS * 32u];",
            "const uint NSG = 4u;",
        ] {
            assert!(src.contains(want), "attn_partial_mrows.comp lacks `{want}`");
        }
        let shared = src
            .lines()
            .filter(|l| l.trim_start().starts_with("shared "))
            .count();
        assert_eq!(
            shared, 4,
            "attn_partial_mrows.comp declares other shared memory"
        );
        let build = include_str!("../build/shaders/attn.rs");
        // (subgroup, gqa_heads, bytes): 4 rows of (256 scores + 64 lanes) floats and the V
        // partials of every subgroup but the first, one vec4 per dimension vec4 (32).
        for (sg, g, want) in [
            (32, 1, 7168),
            (32, 2, 14336),
            (32, 4, 28672),
            (16, 1, 11264),
            (16, 2, 22528),
            (16, 4, 45056),
        ] {
            assert_eq!(
                attn_mrows_shared_bytes(g, sg),
                want,
                "gqa_heads {g} subgroup {sg}"
            );
            if sg == 32 {
                assert!(want <= 32 * 1024, "gqa_heads {g} outgrew 32 KB");
            }
            for bda in [false, true] {
                let (name, _) = attn_mrows_kernel(g, bda, sg).expect("a build");
                assert_eq!(name.ends_with("_sg16"), sg == 16, "{name}");
                let at = build
                    .find(&format!("\"{name}\""))
                    .unwrap_or_else(|| panic!("{name} not in build/shaders/attn.rs"));
                let entry = &build[at..at + build[at..].find(')').expect("entry end")];
                let mut flags = vec!["\"-DSC_MAX=256u\"".to_string()];
                if g > 1 {
                    flags.push(format!("\"-DGQA_G={g}\""));
                }
                if bda {
                    flags.push("\"-DKV_BDA\"".to_string());
                }
                if sg == 16 {
                    flags.push("\"-DSG=16\"".to_string());
                }
                for flag in flags {
                    assert!(entry.contains(&flag), "{name}: {entry} lacks {flag}");
                }
                assert_eq!(entry.contains("GQA_G"), g > 1, "{name}: {entry}");
                assert_eq!(entry.contains("KV_BDA"), bda, "{name}: {entry}");
                assert_eq!(entry.contains("-DSG=16"), sg == 16, "{name}: {entry}");
            }
        }
        assert!(attn_mrows_kernel(3, false, 32).is_none());
        assert!(attn_mrows_kernel(1, false, 8).is_none());
    }

    /// `attn_mrows.gqa_heads` narrows like `attn_nc_fa.gqa_heads`, then to a build whose shared
    /// memory the device has at the subgroup width in use, and every count it returns has a build
    /// in both form factors at both widths.
    #[test]
    fn attn_mrows_gqa_heads_narrows_to_a_built_shape() {
        // (want, nh, nkv, max_shared, subgroup, taken)
        for (want, nh, nkv, max_shared, sg, g) in [
            (1, 32, 8, 65536, 32, 1),
            (2, 32, 8, 65536, 32, 2),
            (4, 32, 8, 65536, 32, 4),
            (4, 32, 8, 32768, 32, 4),
            (4, 32, 8, 28671, 32, 2),
            (4, 32, 8, 16384, 32, 2),
            (4, 32, 8, 14335, 32, 1),
            (4, 16, 8, 65536, 32, 2),
            (2, 16, 8, 65536, 32, 2),
            (4, 8, 8, 65536, 32, 1),
            (4, 24, 8, 65536, 32, 1),
            (0, 32, 8, 65536, 32, 1),
            (4, 32, 8, 65536, 16, 4),
            (4, 32, 8, 45055, 16, 2),
            (4, 32, 8, 32768, 16, 2),
            (4, 32, 8, 22527, 16, 1),
            (2, 32, 8, 22528, 16, 2),
        ] {
            let taken = attn_mrows_gqa_heads(want, nh, nkv, max_shared, sg);
            assert_eq!(
                taken, g,
                "want {want}, nh {nh}, nkv {nkv}, shared {max_shared}, subgroup {sg}"
            );
            for bda in [false, true] {
                let (name, _) = attn_mrows_kernel(taken, bda, sg).expect("a build for every count");
                assert_eq!(name.contains(&format!("_g{taken}")), taken > 1, "{name}");
                assert_eq!(name.ends_with("_sg16"), sg == 16, "{name}");
                let stem = name.strip_suffix("_sg16").unwrap_or(name);
                assert_eq!(stem.ends_with("_bda"), bda, "{name}");
            }
        }
    }

    /// `attn_split.decode_gqa_heads` narrows like `attn_nc_fa.gqa_heads`, but only where the
    /// `-DGQA_G` decode builds exist (hd 128 without a window), and every count it returns there
    /// has a build in both form factors.
    #[test]
    fn attn_decode_gqa_heads_takes_only_built_shapes() {
        // (want, nh, nkv, hd, window, taken)
        for (want, nh, nkv, hd, window, g) in [
            (4, 32, 8, 128, 0, 4),
            (2, 32, 8, 128, 0, 2),
            (1, 32, 8, 128, 0, 1),
            (4, 16, 8, 128, 0, 2),
            (4, 8, 8, 128, 0, 1),
            (4, 32, 8, 128, 512, 1),
            (4, 32, 8, 256, 0, 1),
            (4, 32, 8, 64, 0, 1),
        ] {
            let taken = attn_decode_gqa_heads(&Schedule::Fixed(want), nh, nkv, hd, window, 10, 0);
            assert_eq!(
                taken, g,
                "want {want}, nh {nh}, nkv {nkv}, hd {hd}, window {window}"
            );
            for dynac in [false, true] {
                if [128, 256, 512].contains(&hd) {
                    let (name, _) = attn_decode_kernel(hd, window > 0, dynac, taken)
                        .expect("a build for every narrowed count");
                    assert_eq!(name.contains(&format!("_g{taken}")), taken > 1, "{name}");
                }
            }
        }
        assert!(attn_decode_kernel(128, true, false, 2).is_none());
        assert!(attn_decode_kernel(256, false, true, 4).is_none());
    }

    /// The built-in ladder groups a layer by how far its K and V together have outgrown the
    /// device's last-level cache, and never past one step of the heads per kv head.
    #[test]
    fn the_auto_ladder_groups_by_how_far_the_kv_outgrows_the_cache() {
        let llc = 1_000_000u64;
        assert_eq!(
            DECODE_GQA_G4_AT_LLC, 4,
            "the documented G=4 threshold (4x the cache)"
        );
        let gqa = |schedule: &Schedule, nh, nkv, hd, window, bytes| {
            attn_decode_gqa_heads(schedule, nh, nkv, hd, window, bytes, llc)
        };
        // Four query heads a kv head (Qwen3-8B's 32 over 8): one head while the K/V fits, then
        // two from one cache's worth and four from four.
        for (bytes, want) in [
            (0, 1),
            (llc - 1, 1),
            (llc, 2),
            (4 * llc - 1, 2),
            (4 * llc, 4),
            (100 * llc, 4),
        ] {
            assert_eq!(
                gqa(&Schedule::Auto, 32, 8, 128, 0, bytes),
                want,
                "K/V {bytes} against {llc}: heads"
            );
        }
        // Two query heads a kv head (Qwen3-1.7B's 16 over 8): the G=4 step is clamped to 2.
        assert_eq!(gqa(&Schedule::Auto, 16, 8, 128, 0, llc - 1), 1);
        assert_eq!(gqa(&Schedule::Auto, 16, 8, 128, 0, llc), 2);
        assert_eq!(gqa(&Schedule::Auto, 16, 8, 128, 0, 100 * llc), 2);
        // One head a kv head, and a ratio no step divides: one.
        assert_eq!(gqa(&Schedule::Auto, 8, 8, 128, 0, 100 * llc), 1);
        assert_eq!(gqa(&Schedule::Auto, 9, 3, 128, 0, 100 * llc), 1);
        // The gate: only hd 128 without a window has the grouped builds.
        assert_eq!(gqa(&Schedule::Auto, 32, 8, 256, 0, 100 * llc), 1);
        assert_eq!(gqa(&Schedule::Auto, 32, 8, 128, 512, 100 * llc), 1);
    }

    /// A fixed value forces at every depth, with no cache figure at all; a ladder needs the figure,
    /// so an unknown cache keeps one head. A row's own ladder replaces the built-in one.
    #[test]
    fn a_schedule_overrides_the_auto_ladder() {
        let llc = 1_000_000u64;
        for want in [1usize, 2, 4] {
            let fixed = Schedule::Fixed(want as u64);
            assert_eq!(
                attn_decode_gqa_heads(&fixed, 32, 8, 128, 0, 0, 0),
                want,
                "a fixed {want} at an unknown cache"
            );
            assert_eq!(
                attn_decode_gqa_heads(&fixed, 32, 8, 128, 0, 0, 1),
                want,
                "a fixed {want} at a shallow depth"
            );
            assert_eq!(
                attn_decode_gqa_heads(&fixed, 32, 8, 128, 0, 100 * llc, llc),
                want,
                "a fixed {want} at depth"
            );
        }
        assert_eq!(
            attn_decode_gqa_heads(&Schedule::Auto, 32, 8, 128, 0, 1 << 30, 0),
            1,
            "auto grouped against an unknown cache"
        );
        assert_eq!(
            attn_decode_gqa_heads(
                &Schedule::parse("1@0;4@2").unwrap(),
                32,
                8,
                128,
                0,
                100 * llc,
                0,
            ),
            1,
            "a user ladder at an unknown cache"
        );
        let row = Schedule::parse("1@0;2@2").unwrap();
        assert_eq!(
            attn_decode_gqa_heads(&row, 32, 8, 128, 0, 1, 1_000_000),
            1,
            "the row's ladder, not the built-in one"
        );
        assert_eq!(
            attn_decode_gqa_heads(&row, 32, 8, 128, 0, 2_000_000, 1_000_000),
            2,
        );
    }

    /// Every name the `gemv.variant` tuning parameter accepts has a build, and no build is
    /// missing from the list (a name probed over every dtype the family covers).
    #[test]
    fn gemv_variants_all_have_a_build() {
        use infr_core::DType::{Q4K, Q6K};
        for v in GEMV_RM_V2_VARIANTS {
            assert!(
                [Q4K, Q6K]
                    .iter()
                    .any(|&dt| native_rm_v2_streamed_build_spv(v, dt, false).is_some()),
                "gemv variant `{v}` has no build"
            );
        }
        for bogus in ["", " ", "none", "o4", "REG"] {
            assert!(native_rm_v2_streamed_build_spv(bogus, Q4K, false).is_none());
        }
    }

    /// [`I8cmTile`]'s extents are what the recorder sizes the grid and the adapter gates shapes
    /// by; the shader only knows the `-DTILE_*` defines `build/shaders/gemm.rs` hands each build. A
    /// drift would dispatch the wrong grid (rows never written) or admit shapes the tile cannot
    /// stage.
    #[test]
    fn i8cm_kq_tiles_match_build() {
        let build = include_str!("../build/shaders/gemm.rs");
        for (dtype, fmt) in [
            (infr_core::DType::Q4K, "Q4K"),
            (infr_core::DType::Q5K, "Q5K"),
            (infr_core::DType::Q6K, "Q6K"),
            (infr_core::DType::Q3K, "Q3K"),
            (infr_core::DType::Q2K, "Q2K"),
            (infr_core::DType::Q2_0, "Q2_0"),
            (infr_core::DType::Pq2_0, "Q2_0"),
            (infr_core::DType::Q8_0, "Q8_0"),
            (infr_core::DType::Q4_0, "Q4_0"),
            (infr_core::DType::Q4_1, "Q4_1"),
            (infr_core::DType::Iq4Nl, "IQ4_NL"),
            (infr_core::DType::Iq4Xs, "IQ4_XS"),
        ] {
            for tile in [I8cmTile::L, I8cmTile::M] {
                let (name, _) = native_gemm_i8cm_kq_spv(dtype, tile, I8cmLayout::Rdna3Interleaved)
                    .expect("i8cm build");
                // The gfx12 build is the same entry with `-DI8CM_GFX12` added (build/main.rs's twin
                // expansion), so it shares these defines.
                let (gfx12, _) = native_gemm_i8cm_kq_spv(dtype, tile, I8cmLayout::Gfx12Blocked)
                    .expect("i8cm gfx12 build");
                assert_eq!(gfx12, format!("{name}_gfx12"));
                let at = build
                    .find(&format!("\"{name}\""))
                    .unwrap_or_else(|| panic!("{name} not in build/shaders/gemm.rs"));
                let entry = &build[at..at + build[at..].find(')').expect("entry end")];
                for want in [
                    format!("\"-DFMT_{fmt}\""),
                    format!("\"-DTILE_BT={}u\"", tile.tokens()),
                    format!("\"-DTILE_BW={}u\"", tile.rows()),
                    format!("\"-DTILE_BKS={}u\"", tile.k_blocks()),
                ] {
                    assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
                }
            }
        }
    }

    /// Each int8 coopmat GEMM has a distinct build per accumulator layout, under its own kernel
    /// name: a gfx12 lookup that fell back to the RDNA3 SPIR-V (a define that never reached the
    /// shader, a twin wired to the wrong file) would read the wrong rows on RDNA4.
    #[test]
    fn i8cm_layout_builds_are_distinct() {
        use infr_core::DType::{
            Iq4Nl, Iq4Xs, Pq2_0, Q2K, Q2_0, Q3K, Q4K, Q4_0, Q4_1, Q5K, Q6K, Q8_0,
        };
        let (r, g) = (I8cmLayout::Rdna3Interleaved, I8cmLayout::Gfx12Blocked);
        let mut pairs = vec![
            (native_gemm_i8cm_q8_0_spv(r), native_gemm_i8cm_q8_0_spv(g)),
            (
                native_gemm_i8cm_q8_0_streamed_spv(r),
                native_gemm_i8cm_q8_0_streamed_spv(g),
            ),
            (
                native_gemm_i8cm_q8_0_rowscale_spv(r),
                native_gemm_i8cm_q8_0_rowscale_spv(g),
            ),
        ];
        for dt in [
            Q4K, Q5K, Q6K, Q3K, Q2K, Q2_0, Pq2_0, Q8_0, Q4_0, Q4_1, Iq4Nl, Iq4Xs,
        ] {
            for tile in [I8cmTile::L, I8cmTile::M] {
                pairs.push((
                    native_gemm_i8cm_kq_spv(dt, tile, r).expect("build"),
                    native_gemm_i8cm_kq_spv(dt, tile, g).expect("build"),
                ));
            }
        }
        for ((rn, rs), (gn, gs)) in pairs {
            assert_ne!(rn, gn, "one kernel cache name for both layouts");
            assert!(gn.contains("_gfx12"), "{gn}");
            assert_ne!(rs, gs, "{rn} and {gn} are the same SPIR-V");
        }
    }

    /// [`dp4a_kq_lo_shared_bytes`] is what decides whether a device can take a two-code dp4a
    /// K-quant GEMM; kq_stage.glsl declares the arrays. Its row pitch, its shared declarations
    /// (and the GEMM's own: none), and the `-DACT_LO` builds' tile must be the ones the Rust side
    /// counts.
    #[test]
    fn dp4a_kq_lo_shared_matches_shader() {
        let stage = include_str!("../shaders/kq_stage.glsl");
        let decls = [
            "const uint QP = BK_STEP * 8u + 4u;",
            "shared uint As[BT * QP];",
            "shared uint Bs[BW * QP];",
            "shared float Ad[BK_STEP * BT];",
            "shared float Bd[BK_STEP * KSCALES * BW];",
            "shared float Asum[BK_STEP * KSCALES * BT];",
            "shared float Bmin[BK_STEP * KSCALES * BW];",
            "shared uint As2[BT * QP];",
            "shared float Asum2[BK_STEP * BT];",
        ];
        for want in decls {
            assert!(stage.contains(want), "kq_stage.glsl lacks `{want}`");
        }
        let shared = |src: &str| {
            src.lines()
                .filter(|l| l.trim_start().starts_with("shared "))
                .count()
        };
        assert_eq!(
            shared(stage),
            decls.len() - 1,
            "kq_stage.glsl declares other shared memory"
        );
        assert_eq!(
            shared(include_str!("../shaders/native_gemm_dp4a_kq.comp")),
            0,
            "native_gemm_dp4a_kq.comp declares shared memory of its own"
        );
        // The Rust count, word by word, at the tile every build uses: Q6_K has two weight scales
        // per block and no sums or mins.
        let t = DP4A_KQ_TILE;
        let qp = t.k_blocks * 8 + 4;
        let common = 2 * t.tokens * qp + t.rows * qp + t.k_blocks * t.tokens;
        assert_eq!(
            dp4a_kq_lo_shared_bytes(infr_core::DType::Q6K),
            4 * (common + 2 * t.k_blocks * t.rows)
        );
        for dt in [infr_core::DType::Q4K, infr_core::DType::Q5K] {
            assert_eq!(
                dp4a_kq_lo_shared_bytes(dt),
                4 * (common
                    + t.k_blocks * t.rows
                    + 2 * t.k_blocks * t.tokens
                    + t.k_blocks * t.rows)
            );
        }
    }

    /// [`mmq_wide_shared_bytes`] is what decides whether a device can take `native_gemm_mmq_wide`;
    /// verify its array list, sizes, and that every build stays strictly under 32 KB (the common
    /// desktop/mobile floor; `mmq_wide_ok` gates smaller devices against
    /// `maxComputeSharedMemorySize` at runtime).
    #[test]
    fn mmq_wide_shared_matches_shader() {
        let src = include_str!("../shaders/native_gemm_mmq_wide.comp");
        let decls = [
            "shared uvec4 As4[BM * (BK_BLKS * 2u)];",
            "shared uvec4 As2_4[BM * (BK_BLKS * 2u)];",
            "shared uint Bs[16u * BN];",
            "shared float Ad[BK_BLKS * BM];",
            "shared float Asum[BK_BLKS * BM];",
            "shared float Alo[BK_BLKS * BM];",
            "shared float Bdl[BK_BLKS * BN];",
            "shared float Bmm[BK_BLKS * BN];",
            "shared float Bdl[BK_BLKS * 2u * BN];",
        ];
        for want in decls {
            assert!(
                src.contains(want),
                "native_gemm_mmq_wide.comp lacks `{want}`"
            );
        }
        // `Bdl[BK_BLKS * BN]` appears in both FMT_Q4K and the Q5_0/Q8_0/Q2_0 `#else` arm.
        let shared_lines = src
            .lines()
            .filter(|l| l.trim_start().starts_with("shared "))
            .count();
        assert_eq!(
            shared_lines,
            decls.len() + 1,
            "native_gemm_mmq_wide.comp declares unexpected shared memory"
        );
        use infr_core::DType::{Pq2_0, Q2_0, Q4K, Q5_0, Q6K, Q8_0};
        for dt in [Q4K, Q6K, Q5_0, Q8_0, Q2_0, Pq2_0] {
            assert_eq!(mmq_wide_shared_bytes(dt, MmqWideTile::Off, false), 0);
            for tile in [MmqWideTile::Tile128x64, MmqWideTile::Tile128x128] {
                for lo in [false, true] {
                    assert!(native_gemm_mmq_wide_spv(dt, tile, lo).is_some());
                    let bytes = mmq_wide_shared_bytes(dt, tile, lo);
                    assert!(
                        bytes > 0 && bytes < 32 * 1024,
                        "{dt:?} {tile:?} lo={lo}: {bytes} B exceeds 32 KB"
                    );
                }
            }
        }
        assert_eq!(
            mmq_wide_shared_bytes(Q4K, MmqWideTile::Tile128x64, false),
            15_360
        );
        assert_eq!(
            mmq_wide_shared_bytes(Q4K, MmqWideTile::Tile128x64, true),
            24_576
        );
        assert_eq!(
            mmq_wide_shared_bytes(Q4K, MmqWideTile::Tile128x128, false),
            20_480
        );
        assert_eq!(
            mmq_wide_shared_bytes(Q4K, MmqWideTile::Tile128x128, true),
            29_696
        );
        assert_eq!(
            mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x64, false),
            14_336
        );
        assert_eq!(
            mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x64, true),
            22_528
        );
        assert_eq!(
            mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x128, false),
            19_456
        );
        assert_eq!(
            mmq_wide_shared_bytes(Q6K, MmqWideTile::Tile128x128, true),
            27_648
        );
        for dt in [Q5_0, Q8_0, Q2_0, Pq2_0] {
            assert_eq!(
                mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, false),
                13_824
            );
            assert_eq!(
                mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x64, true),
                22_016
            );
            assert_eq!(
                mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, false),
                18_432
            );
            assert_eq!(
                mmq_wide_shared_bytes(dt, MmqWideTile::Tile128x128, true),
                26_624
            );
        }
    }

    /// [`DP4A_KQ_TILE`] is what the recorder sizes the grid and the adapter gates shapes by; the
    /// shader only knows the `-DTILE_*` defines `build/shaders/gemm.rs` hands each build. Also
    /// holds the staging's exact-division requirement (kq_stage.glsl: every thread moves the same
    /// number of activation halves and weight quarters per step).
    #[test]
    fn dp4a_kq_tile_matches_build() {
        let build = include_str!("../build/shaders/gemm.rs");
        let t = DP4A_KQ_TILE;
        let threads = (t.tokens / t.thread_tokens) * (t.rows / t.thread_rows);
        assert_eq!(threads * t.thread_tokens * t.thread_rows, t.tokens * t.rows);
        assert_eq!((t.tokens * t.k_blocks * 2) % threads, 0);
        assert_eq!((t.rows * t.k_blocks * 4) % threads, 0);
        for (dtype, fmt) in [
            (infr_core::DType::Q4K, "Q4K"),
            (infr_core::DType::Q5K, "Q5K"),
            (infr_core::DType::Q6K, "Q6K"),
        ] {
            let (plain, _) = native_gemm_dp4a_kq_spv(dtype).expect("dp4a build");
            let (lo, _) = native_gemm_dp4a_kq_lo_spv(dtype).expect("dp4a two-code build");
            for name in [plain, lo] {
                let at = build
                    .find(&format!("\"{name}\""))
                    .unwrap_or_else(|| panic!("{name} not in build/shaders/gemm.rs"));
                let entry = &build[at..at + build[at..].find(')').expect("entry end")];
                if name == lo {
                    assert!(
                        entry.contains("\"-DACT_LO\""),
                        "{name}: {entry} lacks -DACT_LO"
                    );
                }
                for want in [
                    format!("\"-DFMT_{fmt}\""),
                    format!("\"-DTILE_BT={}u\"", t.tokens),
                    format!("\"-DTILE_BW={}u\"", t.rows),
                    format!("\"-DTILE_BKS={}u\"", t.k_blocks),
                    format!("\"-DTILE_TT={}u\"", t.thread_tokens),
                    format!("\"-DTILE_TW={}u\"", t.thread_rows),
                ] {
                    assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
                }
            }
        }
    }

    /// [`native_gemm_kq_fma_shared_bytes`] is what decides whether a device can take the fp32
    /// K-quant prefill GEMM at a tile width; the shader declares the arrays. Its tile constants,
    /// its shared declarations (and no others), and the `-DBN` of each build must be the ones the
    /// Rust side counts.
    #[test]
    fn kq_fma_shared_matches_shader() {
        let src = include_str!("../shaders/native_gemm_kq_fma.comp");
        for want in [
            format!("const uint BM = {KQ_FMA_BM}u;"),
            format!("const uint BK = {KQ_FMA_BK}u;"),
            "shared vec4 As[BK][BM / 4u];".to_string(),
            "shared vec4 Ws[BK][uint(BN) / 4u];".to_string(),
        ] {
            assert!(
                src.contains(&want),
                "native_gemm_kq_fma.comp lacks `{want}`"
            );
        }
        let shared = src
            .lines()
            .filter(|l| l.trim_start().starts_with("shared "))
            .count();
        assert_eq!(
            shared, 2,
            "native_gemm_kq_fma.comp declares other shared memory"
        );
        let build = include_str!("../build/shaders/gemm.rs");
        for dtype in [
            infr_core::DType::Q4_0,
            infr_core::DType::Q4K,
            infr_core::DType::Q6K,
        ] {
            for bn in KQ_FMA_BN {
                let (name, _) = native_gemm_kq_fma_spv(dtype, bn).expect("kq_fma build");
                let at = build
                    .find(&format!("\"{name}\""))
                    .unwrap_or_else(|| panic!("{name} not in build/shaders/gemm.rs"));
                let entry = &build[at..at + build[at..].find(')').expect("entry end")];
                let want = format!("\"-DBN={bn}\"");
                assert!(entry.contains(&want), "{name}: {entry} lacks {want}");
            }
        }
    }

    /// B7 slice 3a — the decode specialization's reduction must be a PLAIN subgroup reduce, never
    /// a clustered one. `attn_partial_dsplit.comp` (the width probe) spells the same width-32
    /// reduction as `subgroupClusteredAdd(., 32)`, and glslang emits `ClusteredReduce` for it;
    /// ACO then builds a different reduction tree and the output drifts ~1e-6 from
    /// `attn_partial`'s — enough to need every `gpu_seam_matches_cpu*` golden re-blessed.
    /// `attn_decode.comp` must stay on `subgroupAdd` so the bits match exactly.
    ///
    /// Checked in the SPIR-V rather than trusted from the source, because the two spellings are a
    /// one-word edit apart and nothing else would notice: `OpGroupNonUniformFAdd` (opcode 350)
    /// carries its Operation right after the scope <id> — 0 = Reduce, 3 = ClusteredReduce.
    #[test]
    fn attn_decode_reduction_is_not_clustered() {
        const OP_GROUP_NON_UNIFORM_FADD: u16 = 350;
        const REDUCE: u32 = 0;
        const CLUSTERED_REDUCE: u32 = 3;
        // A SPIR-V module is a 5-word header then a stream of instructions; word 0 of each is
        // (wordcount << 16) | opcode.
        fn reduce_ops(spv: &[u32]) -> Vec<u32> {
            let mut ops = Vec::new();
            let mut i = 5usize;
            while i < spv.len() {
                let wc = (spv[i] >> 16) as usize;
                assert!(
                    wc > 0 && i + wc <= spv.len(),
                    "malformed SPIR-V at word {i}"
                );
                if (spv[i] & 0xffff) as u16 == OP_GROUP_NON_UNIFORM_FADD {
                    // [0] opcode, [1] result type, [2] result id, [3] scope, [4] Operation
                    ops.push(spv[i + 4]);
                }
                i += wc;
            }
            ops
        }
        let mut family: Vec<(&'static str, &'static [u32])> = Vec::new();
        for hd in [128usize, 256, 512] {
            for swa in [false, true] {
                for dynac in [false, true] {
                    family.push(attn_decode_kernel(hd, swa, dynac, 1).expect("family member"));
                }
            }
        }
        for gqa in [2, 4] {
            for dynac in [false, true] {
                family.push(attn_decode_kernel(128, false, dynac, gqa).expect("GQA member"));
            }
        }
        assert_eq!(family.len(), 16, "the attn_decode family lost a member");
        // The kernels being matched, so the invariant is pinned to a real reference rather
        // than to a remembered fact about them.
        family.push(("attn_partial_bda", attn_partial_bda_spv()));
        family.push(("attn_partial_dynac_bda", attn_partial_dynac_bda_spv()));
        for (name, spv) in family {
            let ops = reduce_ops(spv);
            assert!(
                !ops.is_empty(),
                "{name}: found no OpGroupNonUniformFAdd at all — this check matched nothing"
            );
            // Each ClusteredReduce must be the wave64.glsl twin of a plain Reduce (dead unless W64).
            let reduces = ops.iter().filter(|&&o| o == REDUCE).count();
            let clustered = ops.iter().filter(|&&o| o == CLUSTERED_REDUCE).count();
            assert!(
                reduces + clustered == ops.len() && clustered <= reduces,
                "{name}: subgroup float add is not a plain Reduce (operations {ops:?}); \
                 3 = ClusteredReduce, which changes the reduction tree and breaks bit-identity"
            );
        }
    }

    #[test]
    fn bf16_gemv_variant_respects_caps_and_precedence() {
        let mut caps = infr_core::backend::Capabilities::default();
        let mut tuning = crate::tuning::Tuning::default();

        // Off by default even when all caps are present.
        caps.f16 = true;
        caps.bf16 = true;
        caps.bf16_dot = true;
        caps.subgroup_rotate = true;
        assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

        // gemv.subgroup_rotate alone.
        tuning.gemv_subgroup_rotate = true;
        assert_eq!(
            bf16_gemv_variant(&caps, &tuning),
            Bf16GemvVariant::SubgroupRotate
        );

        // gemv.bf16_dot takes precedence over gemv.subgroup_rotate when both are enabled.
        tuning.gemv_bf16_dot = true;
        assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Bf16Dot);

        // Missing caps.bf16 falls back to SubgroupRotate (since sgrot is also enabled).
        caps.bf16 = false;
        assert_eq!(
            bf16_gemv_variant(&caps, &tuning),
            Bf16GemvVariant::SubgroupRotate
        );

        // Missing caps.subgroup_rotate as well falls back to Default.
        caps.subgroup_rotate = false;
        assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

        // Missing caps.f16 also gates bf16_dot off.
        caps.bf16 = true;
        caps.f16 = false;
        assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

        // Missing caps.bf16_dot itself gates bf16_dot off even when f16 and bf16 are present.
        caps.f16 = true;
        caps.bf16_dot = false;
        assert_eq!(bf16_gemv_variant(&caps, &tuning), Bf16GemvVariant::Default);

        // Verify SPIR-V getters resolve each variant's compiled module name.
        assert_eq!(
            native_bf16_build_spv(Bf16GemvVariant::Default, false).0,
            "native_bf16"
        );
        assert_eq!(
            native_bf16_build_spv(Bf16GemvVariant::Default, true).0,
            "native_bf16_res"
        );
        assert_eq!(
            native_bf16_build_spv(Bf16GemvVariant::Bf16Dot, false).0,
            "native_bf16_dot"
        );
        assert_eq!(
            native_bf16_build_spv(Bf16GemvVariant::Bf16Dot, true).0,
            "native_bf16_dot_res"
        );
        assert_eq!(
            native_bf16_build_spv(Bf16GemvVariant::SubgroupRotate, false).0,
            "native_bf16_sgrot"
        );
        assert_eq!(
            native_bf16_build_spv(Bf16GemvVariant::SubgroupRotate, true).0,
            "native_bf16_sgrot_res"
        );
        assert_eq!(
            native_mrow_bf16_spv(Bf16GemvVariant::Default).0,
            "native_mrow_bf16"
        );
        assert_eq!(
            native_mrow_bf16_spv(Bf16GemvVariant::Bf16Dot).0,
            "native_mrow_bf16_dot"
        );
        assert_eq!(
            native_mrow_bf16_spv(Bf16GemvVariant::SubgroupRotate).0,
            "native_mrow_bf16_sgrot"
        );
    }

    #[test]
    fn f8cm_coopmat2_gate_requires_caps_and_both_tuning_flags() {
        let mut caps = infr_core::backend::Capabilities::default();
        let mut tuning = crate::tuning::Tuning::default();

        // Off by default even when hardware reports both f8_coopmat and coopmat2.
        caps.coopmat_f8 = Some(infr_core::backend::COOPMAT_TILE_16);
        caps.coopmat2 = true;
        assert!(!f8cm_coopmat2_ok(&caps, &tuning));

        // gemm_f8cm.enabled alone does not turn on coopmat2.
        tuning.gemm_f8cm_enabled = true;
        assert!(!f8cm_coopmat2_ok(&caps, &tuning));

        // Both tuning flags and both capabilities enable coopmat2.
        tuning.gemm_f8cm_coopmat2 = true;
        assert!(f8cm_coopmat2_ok(&caps, &tuning));

        // Disabling gemm_f8cm.enabled disables coopmat2 even if gemm_f8cm.coopmat2 is true.
        tuning.gemm_f8cm_enabled = false;
        assert!(!f8cm_coopmat2_ok(&caps, &tuning));
        tuning.gemm_f8cm_enabled = true;

        // Missing caps.coopmat2 gates off.
        caps.coopmat2 = false;
        assert!(!f8cm_coopmat2_ok(&caps, &tuning));
        caps.coopmat2 = true;

        // Missing caps.f8_coopmat() gates off.
        caps.coopmat_f8 = None;
        assert!(!f8cm_coopmat2_ok(&caps, &tuning));

        // Verify both SPIR-V modules are embedded and non-empty.
        assert!(!native_gemm_f8cm_cm2_q8_0_spv().is_empty());
        assert!(!native_gemm_f8cm_cm2_q8_0_n128_spv().is_empty());
    }

    #[test]
    fn moe_f16_coopvec_gate_checks_caps_tuning_dtype_shape_and_alignment() {
        use infr_core::DType;
        let mut caps = infr_core::backend::Capabilities::default();
        let mut tuning = crate::tuning::Tuning::default();
        let ok =
            |c: &infr_core::backend::Capabilities,
             t: &crate::tuning::Tuning,
             dt: DType,
             in_f: usize,
             out_f: usize,
             addr: u64,
             stride: u32| moe_f16_coopvec_ok(c, t, dt, in_f, out_f, addr, stride);

        // Off by default even when the device has both capabilities.
        caps.f16 = true;
        caps.coopvec = true;
        caps.coopvec_f16_f32 = true;
        assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));

        tuning.moe_coopvec = true;
        assert!(ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));
        assert!(ok(&caps, &tuning, DType::F16, 32, 16, 64, 1024));

        // A device with the coopvec feature but without the F16-in / F32-result combination (or
        // without f16) never selects it.
        caps.coopvec_f16_f32 = false;
        assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));
        caps.coopvec = true;
        caps.coopvec_f16_f32 = true;
        caps.f16 = false;
        assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8192));
        caps.f16 = true;

        // F16 banks only.
        assert!(!ok(&caps, &tuning, DType::Bf16, 64, 64, 0x1000, 8192));
        assert!(!ok(&caps, &tuning, DType::Q8_0, 64, 64, 0x1000, 8192));

        // Shape and alignment.
        assert!(!ok(&caps, &tuning, DType::F16, 0, 64, 0x1000, 8192));
        assert!(!ok(&caps, &tuning, DType::F16, 64, 0, 0x1000, 8192));
        assert!(!ok(&caps, &tuning, DType::F16, 48, 64, 0x1000, 8192));
        assert!(!ok(&caps, &tuning, DType::F16, 64, 24, 0x1000, 8192));
        assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1020, 8192));
        assert!(!ok(&caps, &tuning, DType::F16, 64, 64, 0x1000, 8160));

        let (name, spv) = native_idm_f16_coopvec_spv();
        assert_eq!(name, "native_idm_f16_coopvec");
        assert!(!spv.is_empty());
    }

    #[test]
    fn flash_coopmat2_gate_requires_coopmat2_f16_coopmat_and_the_parameter() {
        let mut caps = infr_core::backend::Capabilities::default();
        let mut tuning = crate::tuning::Tuning::default();

        // Off by default even on a device with both capabilities.
        caps.coopmat2 = true;
        caps.coopmat_f16 = Some(infr_core::backend::COOPMAT_TILE_16);
        assert!(!flash_coopmat2_ok(&caps, &tuning));

        tuning.flash_coopmat2 = true;
        assert!(flash_coopmat2_ok(&caps, &tuning));

        // A device without coopmat2 never selects it, whatever the parameter says.
        caps.coopmat2 = false;
        assert!(!flash_coopmat2_ok(&caps, &tuning));
        caps.coopmat2 = true;

        // Nor one without the 16x16x16 f16 tier.
        caps.coopmat_f16 = None;
        assert!(!flash_coopmat2_ok(&caps, &tuning));

        assert!(!attn_flash_cm2_spv().is_empty());
    }

    /// The capabilities an `OpCapability` instruction declares in a SPIR-V module: its opcode is 17
    /// and it is two words long (SPIR-V specification, "OpCapability").
    fn spirv_capabilities(words: &[u32]) -> Vec<u32> {
        const OP_CAPABILITY: u32 = (2 << 16) | 17;
        // Skip the five-word header; walk instruction by instruction by each word count.
        let mut caps = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let len = (words[i] >> 16) as usize;
            if words[i] == OP_CAPABILITY {
                caps.push(words[i + 1]);
            }
            i += len.max(1);
        }
        caps
    }

    /// Bytes of Workgroup (shared) storage a SPIR-V module declares: every `OpVariable` of storage
    /// class Workgroup, sized as its array length (an `OpConstant`) times its element's size, the
    /// element being a scalar int/float or a vector of them. Any other type is a panic, so a shader
    /// that starts declaring one fails loudly here instead of being undercounted.
    fn spirv_workgroup_bytes(words: &[u32]) -> usize {
        use std::collections::HashMap;
        // SPIR-V opcodes and the Workgroup storage class (spirv.h).
        const OP_TYPE_INT: u32 = 21;
        const OP_TYPE_FLOAT: u32 = 22;
        const OP_TYPE_VECTOR: u32 = 23;
        const OP_TYPE_ARRAY: u32 = 28;
        const OP_TYPE_POINTER: u32 = 32;
        const OP_CONSTANT: u32 = 43;
        const OP_VARIABLE: u32 = 59;
        const WORKGROUP: u32 = 4;
        // Type id -> size in bytes (scalars and vectors), and the pointer / array / constant
        // tables.
        let mut size: HashMap<u32, usize> = HashMap::new();
        let mut pointee: HashMap<u32, u32> = HashMap::new();
        let mut array: HashMap<u32, (u32, u32)> = HashMap::new();
        let mut constant: HashMap<u32, u32> = HashMap::new();
        let mut vars = Vec::new();
        let mut i = 5;
        while i < words.len() {
            let (op, len) = (words[i] & 0xffff, (words[i] >> 16) as usize);
            let w = &words[i..i + len.max(1)];
            match op {
                OP_TYPE_INT | OP_TYPE_FLOAT => {
                    size.insert(w[1], w[2] as usize / 8);
                }
                OP_TYPE_VECTOR => {
                    size.insert(w[1], size[&w[2]] * w[3] as usize);
                }
                OP_TYPE_ARRAY => {
                    array.insert(w[1], (w[2], w[3]));
                }
                OP_TYPE_POINTER if w[2] == WORKGROUP => {
                    pointee.insert(w[1], w[3]);
                }
                OP_CONSTANT => {
                    constant.insert(w[2], w[3]);
                }
                // A variable's result type is its pointer type, which `pointee` resolves.
                OP_VARIABLE if w[3] == WORKGROUP => vars.push(w[1]),
                _ => {}
            }
            i += len.max(1);
        }
        vars.iter()
            .map(|ptr| {
                let ty = pointee[ptr];
                let (elem, len) = array[&ty];
                size[&elem] * constant[&len] as usize
            })
            .sum()
    }

    /// No coopvec build declares a capability infr never enables on the device:
    /// `ReplicatedCompositesEXT` (a `coopvecNV<..>(0.0)` constructor compiles to
    /// `OpConstantCompositeReplicateEXT`; VK_EXT_shader_replicated_composites is not enabled).
    #[test]
    fn coopvec_builds_declare_no_replicated_composites() {
        // SPIR-V `Capability` enumerants (spirv.h).
        const REPLICATED_COMPOSITES_EXT: u32 = 6024;
        const COOPERATIVE_VECTOR_NV: u32 = 5394;
        for (name, words) in [
            native_f16_coopvec_spv(false),
            native_f16_coopvec_spv(true),
            native_idm_f16_coopvec_spv(),
        ] {
            let caps = spirv_capabilities(words);
            // The scan sees the module's capabilities at all.
            assert!(caps.contains(&COOPERATIVE_VECTOR_NV), "{name}: {caps:?}");
            assert!(
                !caps.contains(&REPLICATED_COMPOSITES_EXT),
                "{name} declares ReplicatedCompositesEXT"
            );
        }
    }

    #[test]
    fn f16_coopvec_gemv_gate_checks_caps_tuning_shape_and_alignment() {
        let mut caps = infr_core::backend::Capabilities::default();
        let mut tuning = crate::tuning::Tuning::default();

        // Off by default even when caps and shape qualify.
        caps.f16 = true;
        caps.coopvec = true;
        caps.coopvec_f16_f32 = true;
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));

        // Enabled with valid decode shape and 64-byte aligned address.
        tuning.gemv_coopvec = true;
        assert!(f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));
        assert!(f16_coopvec_gemv_ok(&caps, &tuning, 1, 32, 16, 64));

        // Capability guards.
        caps.coopvec_f16_f32 = false;
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));
        caps.coopvec = true;
        caps.coopvec_f16_f32 = true;
        caps.f16 = false;
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1000));
        caps.f16 = true;

        // Shape and alignment guards fall through cleanly (in_f % 32 == 0, out_f % 16 == 0,
        // arena_addr % 64 == 0 per VUID-RuntimeSpirv-OpCooperativeVectorMatrixMulNV-10097).
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 2, 64, 64, 0x1000));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 0, 64, 64, 0x1000));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 0, 64, 0x1000));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 0, 0x1000));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 16, 64, 0x1000));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 24, 64, 0x1000));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 24, 0x1000));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 32));
        assert!(!f16_coopvec_gemv_ok(&caps, &tuning, 1, 64, 64, 0x1001));

        // Verify both SPIR-V modules resolve with expected names and non-empty words.
        let (name, spv) = native_f16_coopvec_spv(false);
        assert_eq!(name, "native_f16_coopvec");
        assert!(!spv.is_empty());
        let (name_res, spv_res) = native_f16_coopvec_spv(true);
        assert_eq!(name_res, "native_f16_coopvec_res");
        assert!(!spv_res.is_empty());
    }

    fn cpu(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
        let mut c = vec![0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0f32;
                for kk in 0..k {
                    s += a[i * k + kk] * b[kk * n + j];
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    fn check(got: &[f32], want: &[f32], label: &str) {
        let mut max_rel = 0f32;
        for (g, w) in got.iter().zip(want.iter()) {
            max_rel = infr_testkit::nan_max(max_rel, (g - w).abs() / w.abs().max(1.0));
        }
        println!("{label} max_rel_err = {max_rel:.4e}");
        assert!(max_rel < 2e-2, "{label} rel err {max_rel} too high");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU with cooperative matrix"]
    fn coopmat_gemm_tiled_matches_cpu() {
        let be = VulkanBackend::new().unwrap();
        if !crate::test_has_f16_coopmat(&be, "coopmat_gemm_tiled_matches_cpu") {
            return;
        }
        let (m, k, n) = (128usize, 96usize, 64usize); // m,n %64, k %32
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
        let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
        let got = be.matmul_f16(&a, &b, m, k, n).unwrap();
        check(&got, &cpu(&a, &b, m, k, n), "tiled");
    }

    #[test]
    #[ignore = "requires a Vulkan GPU"]
    fn warp_gemm_matches_cpu() {
        let be = VulkanBackend::new().unwrap();
        if !crate::test_has_f16_coopmat(&be, "warp_gemm_matches_cpu") {
            return;
        }
        for &(m, k, n) in &[
            (128usize, 16usize, 128usize),
            (256, 128, 256),
            (128, 512, 128),
        ] {
            let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.05).collect();
            let b: Vec<f32> = (0..k * n).map(|i| ((i % 7) as f32 - 3.0) * 0.05).collect();
            let got = be.matmul_warp(&a, &b, m, k, n).unwrap();
            check(&got, &cpu(&a, &b, m, k, n), "warp");
        }
    }

    #[test]
    #[ignore = "benchmark, requires GPU"]
    fn coopmat_gemm_bench() {
        let be = VulkanBackend::new().unwrap();
        if !crate::test_has_f16_coopmat(&be, "coopmat_gemm_bench") {
            return;
        }
        for s in [1024usize, 2048, 4096] {
            let dt = be.bench_tiled_gemm(s, s, s, 20);
            let flops = 2.0 * (s as f64).powi(3);
            println!(
                "tiled coopmat GEMM {s}^3: {:.3} ms, {:.0} GFLOP/s",
                dt * 1e3,
                flops / dt / 1e9
            );
        }
        // Attention shapes (per head, 32k ctx): QK=[512,128]·[128,32768], PV=[512,32768]·[32768,128]
        for &(m, k, n, label) in &[
            (512usize, 128usize, 32768usize, "QK m512 k128 n32k"),
            (512, 32768, 128, "PV m512 k32k n128"),
        ] {
            let dt = be.bench_tiled_gemm(m, k, n, 20);
            let flops = 2.0 * m as f64 * k as f64 * n as f64;
            println!(
                "tiled coopmat GEMM {label}: {:.3} ms, {:.0} GFLOP/s",
                dt * 1e3,
                flops / dt / 1e9
            );
        }
        // mul_mm-style warp-tiled GEMM at the same shapes (m,n %128, k %16)
        for &(m, k, n, label) in &[
            (2048usize, 2048usize, 2048usize, "warp 2048^3"),
            (512, 128, 32768, "warp QK m512 k128 n32k"),
            (512, 32768, 128, "warp PV m512 k32k n128"),
        ] {
            let dt = be.bench_warp_gemm(m, k, n, 20);
            let flops = 2.0 * m as f64 * k as f64 * n as f64;
            println!(
                "{label}: {:.3} ms, {:.0} GFLOP/s",
                dt * 1e3,
                flops / dt / 1e9
            );
        }
    }
}
