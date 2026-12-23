//! The matrix-vector kernels: the dequant and int8 GEMVs, their multi-row and expert forms, the
//! cooperative-vector builds and the embedding gather.

use super::*;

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
/// Kernel-cache NAME for the multi-row int8 dp4a GEMV tier past `MMV_MROW_ROWS` rows
/// (`-DMRV=MMV_MROW_M16_ROWS`, 2-output layout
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
/// `MMV_MROW_ROWS` layout matrix: `o4` = the small-in_f 4-outputs × 16-K-lanes workgroup split
/// (-DOUTS4), `m4` = the narrow specialization (-DMRV=MMV_MROW_M4_ROWS), `res` = the
/// fused-residual decode build (-DUSE_RES) — build-declared ONLY at `m4 = true` (the decode Linear+Add fusion always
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
/// matrix has no such build (an OUTS4 residual without the narrow specialization). Dots, lane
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
/// SPIR-V (kernel-cache name + words) for [`native_mmv_mrow_m16_kernel_name`]'s pick — the widest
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
