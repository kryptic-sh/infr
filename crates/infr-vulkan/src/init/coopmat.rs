//! The cooperative-matrix part of the capability phase: the device's configs, how far the driver
//! is believed about them, and the sub-tiers picked from them.

use super::*;

/// One enumerated config: `(M, N, K, a, b, c, result, scope)`.
pub(super) type CoopmatConfig = (
    u32,
    u32,
    u32,
    vk::ComponentTypeKHR,
    vk::ComponentTypeKHR,
    vk::ComponentTypeKHR,
    vk::ComponentTypeKHR,
    vk::ScopeKHR,
);

/// The device's subgroup-scoped configs, none without the extension feature.
pub(super) fn enumerate_coopmat_configs(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    has_coop_ext_feat: bool,
    cfg: &Config,
) -> Vec<CoopmatConfig> {
    // Enumerate the device's cooperative-matrix configs ONCE — the AUTHORITATIVE source for
    // which component types AND tile dimensions the matrix unit accepts. Each config lists
    // m/n/k size + a/b/c/result types; the ext's presence alone tells us nothing about them.
    // Empty when the ext/feature is absent. Extract a Copy tuple — the returned structs borrow
    // the loader `cm`, so we can't let them outlive this block.
    let coopmat_configs: Vec<CoopmatConfig> = if has_coop_ext_feat {
        let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        // SAFETY: `has_coop_ext_feat` says the device lists VK_KHR_cooperative_matrix, whose
        // instance-level query this is, and `physical_device` was enumerated from `instance`, the
        // process's, which is never destroyed.
        unsafe { cm.get_physical_device_cooperative_matrix_properties(physical_device) }
            .map_or_default(|v| {
                v.iter()
                    .filter(|p| p.scope == vk::ScopeKHR::SUBGROUP)
                    .map(|p| {
                        (
                            p.m_size,
                            p.n_size,
                            p.k_size,
                            p.a_type,
                            p.b_type,
                            p.c_type,
                            p.result_type,
                            p.scope,
                        )
                    })
                    .collect()
            })
    } else {
        Vec::new()
    };
    // Diagnostic: dump every enumerated (M,N,K,aType,bType,cType,resultType) — the definitive
    // list of what the matrix unit accepts, for bringing up new HW (RDNA4 fp8, bf16, Intel's
    // 8/8/16 tiles) and sanity-checking the per-type/per-dim detection below.
    // `debug.coopmat` (`INFR_DEBUG_COOPMAT=1`).
    if cfg.debug.coopmat {
        let raws: Vec<(u32, u32, u32, i32, i32, i32, i32)> = coopmat_configs
            .iter()
            .map(|&(m, n, k, a, b, c, r, _)| {
                (m, n, k, a.as_raw(), b.as_raw(), c.as_raw(), r.as_raw())
            })
            .collect();
        tracing::info!(
            "[infr] coopmat configs (M,N,K,aType_raw,bType_raw,cType_raw,resultType_raw): \
             {raws:?}"
        );
    }
    coopmat_configs
}

/// The device's probe facts, its architecture, its driver's name and the trust its enumeration
/// is given, with a warning where that refuses a tier it advertises.
pub(super) fn judge_driver(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    dev_props: &vk::PhysicalDeviceProperties,
    has_ext: &dyn Fn(&CStr) -> bool,
    has_coop_matrix_ext: bool,
) -> (
    crate::caps::DeviceProbe,
    crate::caps::DeviceArch,
    String,
    crate::caps::CoopmatTrust,
) {
    // ── driver trust: the ONE place a vendor/driver id reaches a decision ────────────────────
    // Every other gate here is capability-first (probe, don't ask who made it), and that is why
    // new hardware needs no code. This exception exists because capability-first assumes the
    // device tells the truth, and llama.cpp has documented two drivers that do not — see
    // `caps::coopmat_trust` for both rules and their upstream citation. The verdict is applied
    // as a FILTER over the enumerated shape list, so a shape this driver may not be
    // believed about never reaches the tile preference order.
    let device_probe = probe_device_facts(instance, physical_device, dev_props, has_ext);
    let device_arch = crate::caps::device_architecture(&device_probe);
    // A driver that never reported an id must not be PRINTED as one either (ash's `DriverId`
    // default is `AMD_PROPRIETARY`).
    let driver_label = if device_probe.driver_id_reported {
        format!("{:?}", device_probe.driver_id)
    } else {
        "driver-unreported".to_string()
    };
    let coopmat_trust = crate::caps::coopmat_trust(&device_probe, device_arch);
    match coopmat_trust {
        crate::caps::CoopmatTrust::Enumerated => {}
        crate::caps::CoopmatTrust::Tile8Only(why) if has_coop_matrix_ext => {
            tracing::warn!(
                "[infr] cooperative matrix: 16x16x16 REFUSED on this device ({device_arch:?}, \
                 {driver_label}) — {why}"
            );
        }
        crate::caps::CoopmatTrust::Refused(why) if has_coop_matrix_ext => {
            tracing::warn!(
                "[infr] cooperative matrix REFUSED on this device ({device_arch:?}, \
                 {driver_label}) — {why}"
            );
        }
        // The device enumerates no coopmat at all: nothing to refuse, so stay silent.
        _ => {}
    }
    (device_probe, device_arch, driver_label, coopmat_trust)
}

/// The coopmat tiers beside the f16 one, each `None` without a trusted config and the features
/// its kernels need.
pub(super) struct CoopmatSubTiers {
    pub(super) has_coop_matrix: bool,
    pub(super) coopmat_f8: Option<(u32, u32, u32)>,
    pub(super) coopmat_f4: Option<(u32, u32, u32)>,
    pub(super) has_f4_coopmat: bool,
    pub(super) coopmat_bf16: Option<(u32, u32, u32)>,
    pub(super) coopmat_i8: Option<(u32, u32, u32)>,
}

/// Pick the f8, f4, bf16 and i8 tiles, and drop them all without the f16 tile. `allow_bf16_8x8`
/// ([`crate::caps::bf16_coopmat_8x8_allowed`]) admits the 8x8x16 bf16 tile beside the 16x16x16 one.
pub(super) fn select_coopmat_sub_tiers(
    coopmat_configs: &[CoopmatConfig],
    trusted: impl Fn(&&CoopmatConfig) -> bool + Copy,
    present: &ExtPresence,
    post_ash: &crate::vkext::PostAshFeatures,
    coopmat_f16: Option<(u32, u32, u32)>,
    allow_bf16_8x8: bool,
) -> CoopmatSubTiers {
    let ExtPresence {
        has_f8_ext,
        has_ocp_ext,
        has_bf16_ext,
        ..
    } = *present;
    // f8 coopmat: configs with fp8 E4M3 A AND B operands, 16x16x16 ONLY (`native_gemm_f8cm_q8_0`
    // declares `floate4m3_t` operands, so E5M2-only configs are rejected by
    // `select_coopmat_f8_shape`). Also requires the float8 extension + feature bit. NEVER Some
    // on RDNA3 (enumerates no fp8 config).
    let coopmat_f8 = crate::caps::select_coopmat_f8_shape(
        coopmat_configs
            .iter()
            .filter(trusted)
            .map(|&(m, n, k, a, b, _, _, _)| (m, n, k, a.as_raw(), b.as_raw())),
    )
    // The shader declares `floate4m3_t` coopmat operands, so the tier needs the extension AND
    // `shaderFloat8CooperativeMatrix` — not merely an enumerated fp8 config.
    .filter(|_| has_f8_ext && post_ash.f8_coopmat);
    // f4 coopmat: subgroup-scoped configs with FP4 E2M1 A AND B operands, FLOAT32 C/result +
    // `VK_EXT_shader_ocp_microscaling_types` (`shaderFloat4`). False on all pre-Blackwell /
    // pre-CDNA4 hardware.
    let coopmat_f4 = crate::caps::select_coopmat_f4_shape(
        coopmat_configs
            .iter()
            .filter(trusted)
            .map(|&(m, n, k, a, b, c, r, scope)| (m, n, k, a.as_raw(), b.as_raw(), c, r, scope)),
    )
    .filter(|_| has_ocp_ext && post_ash.f4);
    // bf16 coopmat: BFLOAT16 A AND B operands, 16x16x16, or 8x8x16 where `gemm.float_cm8` engaged
    // (its bf16 GEMM is the only kernel at that shape). 16x16x16 confirmed on RDNA4/Navi44
    // (bf16×bf16→bf16 and →f32); RDNA3 enumerates none. Same discipline as f8 above and f16.
    let coopmat_bf16 = crate::caps::select_coopmat_shape(
        coopmat_configs
            .iter()
            .filter(trusted)
            .filter(|&&(_, _, _, a, b, _, _, _)| {
                a.as_raw() == crate::caps::CT_BF16 && b.as_raw() == crate::caps::CT_BF16
            })
            .map(|&(m, n, k, ..)| (m, n, k)),
        allow_bf16_8x8,
    )
    // `native_gemm_warp.comp`'s -DBF16CM build and `native_gemm_warp_f16.comp`'s -DFMT_BF16 one
    // declare `bfloat16_t` coopmat operands (GL_EXT_bfloat16), so the tier needs the extension AND
    // `shaderBFloat16CooperativeMatrix` enabled on the device, not just a bf16 config in the
    // enumeration.
    .filter(|_| has_bf16_ext && post_ash.bf16_coopmat);
    // i8 coopmat: configs with SINT8 A AND B operands and a SINT32 result, 16x16x16 only (the shape
    // every int8 coopmat shader here uses) — same discipline as `coopmat_f16`'s shape selection in
    // `probe_support`. DETECTION ONLY (see the `coopmat_i8` doc comment on `Capabilities`): the
    // standalone `coopmat_int8_test` harness confirmed this exact config (SINT8xSINT8->SINT32,
    // subgroup-pinned 32, A RowMajor/B ColumnMajor) dispatches correctly on this driver, but int8
    // coopmat hung an OLDER Mesa (commit ad82a77) despite enumerating fine there too — so detection
    // alone does NOT make this capability a safe default; the adapter requires `gemm.i8_coopmat_q8`
    // in addition to `caps.i8_coopmat()`, AND that the accumulator-layout known-answer probe
    // recognised this driver's layout (`verify_i8_coopmat_layout`), before ever dispatching the
    // kernel.
    // Known issue: docs/known-issues.md, "RADV's int8 cooperative matrix hung the GPU".
    let i8c = vk::ComponentTypeKHR::SINT8;
    let i32c = vk::ComponentTypeKHR::SINT32;
    let coopmat_i8 = crate::caps::select_coopmat_shape(
        coopmat_configs
            .iter()
            .filter(trusted)
            .filter(|&&(_, _, _, a, b, _, r, _)| a == i8c && b == i8c && r == i32c)
            .map(|&(m, n, k, ..)| (m, n, k)),
        false,
    );

    // ── force-disable capabilities for fallback-path testing on capable HW ──
    // These knobs drop a DETECTED capability so the next kernel tier down is exercised on a
    // device that actually has the feature — otherwise the portability fallbacks are only
    // reachable on hardware we may not own. `Capabilities` stays a PROBE result (no config
    // fields on it, nothing downstream re-reads a knob), and the config MASKS the probe at
    // construction: the f16 and coopmat masks in `probe_support`'s f16 tile pick, the rest where
    // each flag is settled.
    // Applied before the ext list / feature chain so a forced-off feature is genuinely NOT
    // enabled on the device (a faithful simulation, not just a caps flag flip). Dropping the
    // f16 tile drops every coopmat sub-tier below with it.
    // `has_coop_matrix` = ANY usable f16 coopmat shape — drives the ext enable + the device's
    // feature chain. On a 16x16x16 device this is exactly the old boolean; on an 8x8x16-only device
    // it is false unless a parameter with `_cm8` builds selected that shape in `probe_support`
    // (default OFF: the ext is then NOT enabled, byte-identical to the pre-shape-table behavior
    // there).
    let has_coop_matrix = coopmat_f16.is_some();
    // f8 coopmat is a coopmat sub-tier, so dropping coopmat drops it too.
    let coopmat_f8 = coopmat_f8.filter(|_| has_coop_matrix);
    // f4 coopmat: same coopmat sub-tier dependency.
    let coopmat_f4 = coopmat_f4.filter(|_| has_coop_matrix);
    let has_f4_coopmat = coopmat_f4.is_some();
    // bf16 coopmat: same coopmat sub-tier dependency (rides the coopmat device-feature enable).
    let coopmat_bf16 = coopmat_bf16.filter(|_| has_coop_matrix);
    // i8 coopmat rides the SAME device feature enable (coopmat_ci is only chained into
    // device_ci when `has_coop_matrix`) — without it the extension isn't enabled on the
    // logical device even if int8 configs were enumerated, so this is a real dependency, not
    // just symmetry with coopmat_f8 above. `!coopmat`/`!f16` drop it too.
    let coopmat_i8 = coopmat_i8.filter(|_| has_coop_matrix);
    CoopmatSubTiers {
        has_coop_matrix,
        coopmat_f8,
        coopmat_f4,
        has_f4_coopmat,
        coopmat_bf16,
        coopmat_i8,
    }
}
