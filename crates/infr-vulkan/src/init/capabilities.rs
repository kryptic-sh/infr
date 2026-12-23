//! The capability phase of device init.

use super::*;

/// The kernel tiers the backend will use, after driver trust and the config masks.
#[derive(Clone, Copy)]
pub(super) struct Tiers {
    pub(super) has_f16: bool,
    pub(super) coopmat_f8: Option<(u32, u32, u32)>,
    pub(super) coopmat_bf16: Option<(u32, u32, u32)>,
    pub(super) has_coop_matrix: bool,
    pub(super) has_f4_coopmat: bool,
    pub(super) has_bf16: bool,
    pub(super) has_bf16_dot: bool,
    pub(super) has_f8: bool,
    pub(super) has_coopmat2: bool,
    pub(super) has_coopvec: bool,
    pub(super) has_subgroup_rotate: bool,
    pub(super) enable_bf16_ext: bool,
    pub(super) enable_f8_ext: bool,
    pub(super) has_i8_dot: bool,
}

/// What the capability phase settles besides the tiers: the device's properties and the tuning
/// resolved for it.
pub(super) struct DeviceSupport {
    pub(super) device_probe: crate::caps::DeviceProbe,
    pub(super) device_arch: crate::caps::DeviceArch,
    pub(super) driver_label: String,
    pub(super) props: vk::PhysicalDeviceProperties,
    pub(super) rte_f16_supported: bool,
    pub(super) max_mem_alloc_size: u64,
    pub(super) max_compute_workgroup_subgroups: u32,
    pub(super) device_name: String,
    pub(super) subgroup_min: u32,
    pub(super) subgroup_max: u32,
    pub(super) integrated: bool,
    pub(super) compute_units: u32,
    pub(super) facts: tuning::DeviceFacts,
    pub(super) tuned: tuning::Tuning,
    pub(super) tuning_report: tuning::TuningReport,
    pub(super) coopmat_f16: Option<(u32, u32, u32)>,
    pub(super) coopmat_i8: Option<(u32, u32, u32)>,
    pub(super) has_coopvec_f16_f32: bool,
    pub(super) i8_dot_detected: bool,
}

/// Cooperative-matrix shapes, driver trust, device properties, tuning and the capability masks.
pub(super) fn probe_support(
    entry: &ash::Entry,
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    dev_props: &vk::PhysicalDeviceProperties,
    has_ext: &dyn Fn(&CStr) -> bool,
    present: &ExtPresence,
    features: &Features,
    cfg: &Config,
) -> Result<(Tiers, DeviceSupport)> {
    let vkcfg = &cfg.kernels.vulkan;
    let ExtPresence {
        has_i8_dot_ext,
        has_f8_ext,
        has_ocp_ext,
        has_bf16_ext,
        has_coopvec_ext,
        has_subgroup_rotate_ext,
        has_coop_matrix_ext,
        ..
    } = *present;
    let Features {
        has_memmodel,
        has_sgsize,
        has_full_sg,
        has_int8,
        chain,
        post_ash,
        has_f16,
        has_intdot_feature,
        has_coop_ext_feat,
        sg_mode,
        wave64,
        ..
    } = *features;
    // Enumerate the device's cooperative-matrix configs ONCE — the AUTHORITATIVE source for
    // which component types AND tile dimensions the matrix unit accepts. Each config lists
    // m/n/k size + a/b/c/result types; the ext's presence alone tells us nothing about them.
    // Empty when the ext/feature is absent. Extract a Copy tuple — the returned structs borrow
    // the loader `cm`, so we can't let them outlive this block.
    type CoopmatConfig = (
        u32,
        u32,
        u32,
        vk::ComponentTypeKHR,
        vk::ComponentTypeKHR,
        vk::ComponentTypeKHR,
        vk::ComponentTypeKHR,
        vk::ScopeKHR,
    );
    let coopmat_configs: Vec<CoopmatConfig> = if has_coop_ext_feat {
        let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
        unsafe { cm.get_physical_device_cooperative_matrix_properties(physical_device) }
            .map(|v| {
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
            .unwrap_or_default()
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
    // f16 coopmat: configs with f16 A AND B operands (accumulator/result f16 or f32), reduced
    // to ONE chosen (M,N,K) tile by `select_coopmat_shape`'s preference order: 16x16x16 first
    // (the shape every production coopmat shader is built for — every `coopmat<...,16,16,...>`
    // declaration across gemm_coopmat*/gemm_warp/native_gemm*/attn_*/deltanet_prep), then
    // 8x8x16 (Intel Arc/ANV XMX — ONLY under the `gemm.cm8` tuning parameter, and only the
    // `native_gemm_warp` `_cm8` builds exist at that shape; the pick itself waits for the
    // tuning set, below). Component types alone are NOT sufficient — an Intel A770 (Mesa
    // ANV) advertises f16×f16→f32 only at M=8,N=8,K=16; creating our 16x16x16 pipeline on
    // such a device silently fails vkCreateComputePipelines (the segfault bug — the result
    // wasn't checked, see `create_compute_pipeline` below). Requiring the shape match here
    // makes an unsupported device fall back to the non-coopmat ladder instead of crashing.
    // Derived from the enumeration, not assumed from the ext bit. `has_coop_matrix` (any
    // usable f16 shape) keeps its downstream role (ext-enable, feature chain).
    // ── driver trust: the ONE place a vendor/driver id reaches a decision ────────────────────
    // Every other gate here is capability-first (probe, don't ask who made it), and that is why
    // new hardware needs no code. This exception exists because capability-first assumes the
    // device tells the truth, and llama.cpp has documented two drivers that do not — see
    // `caps::coopmat_trust` for both rules and their upstream citation. The verdict is applied
    // as a FILTER over the enumerated shape list below, so a shape this driver may not be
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
    let trusted = |&&(m, n, k, ..): &&CoopmatConfig| {
        crate::caps::coopmat_shape_trusted(coopmat_trust, (m, n, k))
    };

    // ── VK_NV_cooperative_matrix2 ───────────────────────────────────────────────────────────
    // Gates opt-in coopmat2 kernels (such as `gemm_f8cm.coopmat2`'s `coopMatPerElementNV`
    // epilogue). Runs the full `caps::check_coopmat2_support` gate and reports it on the
    // startup banner — the extension string alone says almost nothing. Warn only when the
    // extension IS advertised and the gate still says no; silent on devices that lack it.
    let coopmat2_probe = probe_coopmat2(entry, instance, physical_device, has_ext);
    let coopmat2 = crate::caps::check_coopmat2_support(&coopmat2_probe);
    if let (true, Err(why)) = (coopmat2_probe.has_ext, &coopmat2) {
        tracing::warn!(
            "[infr] VK_NV_cooperative_matrix2 advertised but NOT usable on this device \
             ({device_arch:?}, {driver_label}) — {why}"
        );
    }

    // ── capabilities ───────────────────────────────────────────────────────
    // Query base limits + the subgroup-size range together via properties2 (the coopmat GEMM
    // pins requiredSubgroupSize=32, so the fallback ladder needs to know whether 32 is in range).
    let mut sgsize_props = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    // Maintenance3 (core in Vulkan 1.1) carries `maxMemoryAllocationSize` — the weight arena
    // splits its up-front reservation into blocks no larger than this.
    let mut maint3_props = vk::PhysicalDeviceMaintenance3Properties::default();
    // Float controls (core in Vulkan 1.2) say whether a shader may declare its f16 rounding.
    let mut float_controls = vk::PhysicalDeviceFloatControlsProperties::default();
    let mut props2 = vk::PhysicalDeviceProperties2::default();
    if chain.subgroup_size_control {
        props2 = props2.push_next(&mut sgsize_props);
    }
    if chain.maintenance3 {
        props2 = props2.push_next(&mut maint3_props);
    }
    if chain.float_controls {
        props2 = props2.push_next(&mut float_controls);
    }
    unsafe { instance.get_physical_device_properties2(physical_device, &mut props2) };
    let props = props2.properties;
    let rte_f16_supported = float_controls.shader_rounding_mode_rte_float16 == vk::TRUE;
    // 0 = not reported → fall back to the Vulkan-guaranteed floor (2^30 = 1 GiB).
    let max_mem_alloc_size = if maint3_props.max_memory_allocation_size == 0 {
        1 << 30
    } else {
        maint3_props.max_memory_allocation_size
    };
    let device_name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    // (0,0) when subgroup-size-control is unsupported: can't pin any size — the adapter treats
    // that as "no 32-pin available" and uses the driver's default subgroup for the fallback.
    // Under `kernels.vulkan.force_wave64` the range reads [64, 64], so every tier decision
    // downstream sees what a wave64-only device would report.
    let (subgroup_min, subgroup_max) = match sg_mode {
        crate::caps::SubgroupMode::Wave64 { forced: true } => (64, 64),
        _ if has_sgsize => (
            sgsize_props.min_subgroup_size,
            sgsize_props.max_subgroup_size,
        ),
        _ => (0, 0),
    };
    // The subgroup width itself was settled by the feature queries (`sg_mode`).
    check_required_features(has_int8, has_full_sg)?;
    match sg_mode {
        crate::caps::SubgroupMode::Native => {}
        crate::caps::SubgroupMode::Wave64 { forced: false } => tracing::info!(
            "[infr] wave64-only device: running the wave32 kernels on 32-lane virtual \
             subgroups; cooperative-matrix tiers off"
        ),
        crate::caps::SubgroupMode::Wave64 { forced: true } => tracing::warn!(
            "[infr] kernels.vulkan.force_wave64: running the wave64 emulation on a device that \
             can pin 32 (testing only); cooperative-matrix tiers off"
        ),
    }

    // ── integrated GPU + compute-unit count ───────────────────────────────────────────────
    // An iGPU/APU is NOT just "a slow discrete card": it is forced onto the non-coopmat kernel
    // tier (RDNA2/Raphael enumerates no cooperative matrix at all) AND carries ~1/50th the
    // compute, so a prefill chunk sized for a 96-CU card becomes a single multi-SECOND command
    // buffer — past the ~10 s `gfx`-ring watchdog it is a GPU reset, not merely slow. Detect the
    // device class here and let the seam bound its per-submit work (`Capabilities::integrated`).
    let integrated = props.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
    // Shader-core count (0 = unknown), from whichever of the four per-vendor sources this
    // device actually reports — see `caps::shader_core_count`, which owns that order. The
    // property structs it reads were already chained by `probe_device_facts` above; nothing here
    // queries the device again.
    let compute_units = crate::caps::shader_core_count(&device_probe);

    // f16 coopmat: the trusted configs with f16 A AND B operands (accumulator/result f16 or
    // f32), reduced to ONE tile by `caps::select_f16_coopmat_shape` (see the shape notes
    // above). The capability masks (`kernels.vulkan.f16` / `coopmat`) and wave64 drop the
    // tier here: f16 is a coopmat prerequisite, so `!f16` ⇒ NO coopmat too — preserve that
    // AND, it is not a bug. A cooperative matrix spans the whole subgroup, so `wave64.glsl`'s
    // 32-lane halves cannot hold the fragment layout every coopmat kernel here is written for.
    // The tile is picked twice: without the 8x8x16 opt-in for the tuning facts (only a
    // 16x16x16 tile sets `matrix_units`, so the opt-in cannot move them), then with the
    // resolved `gemm.cm8` below, which is the tile the device is created with.
    let f16c = vk::ComponentTypeKHR::FLOAT16;
    let trusted_f16: Vec<(u32, u32, u32)> = coopmat_configs
        .iter()
        .filter(trusted)
        .filter(|&&(_, _, _, a, b, _, _, _)| a == f16c && b == f16c)
        .map(|&(m, n, k, ..)| (m, n, k))
        .collect();
    let has_f16 = has_f16 && vkcfg.f16;
    let f16_coopmat_usable = has_f16 && vkcfg.coopmat && !wave64;
    let pins_16 =
        has_sgsize && sgsize_props.min_subgroup_size <= 16 && 16 <= sgsize_props.max_subgroup_size;
    let f16_shape = |gemm_cm8: bool| {
        crate::caps::select_f16_coopmat_shape(
            trusted_f16.iter().copied(),
            gemm_cm8,
            f16_coopmat_usable,
            pins_16,
        )
    };

    // ── tuning: every per-device kernel parameter, resolved once ──────────────────────────
    // The table's generic defaults, its matching rows, then the user's tuning file, config,
    // environment and command line (`tuning::resolve`). A value the user wrote that fails
    // validation refuses the device here, naming where it came from.
    let facts = tuning::DeviceFacts {
        name: device_name.clone(),
        vendor_id: device_probe.vendor_id,
        device_id: device_probe.device_id,
        driver: device_probe
            .driver_id_reported
            .then(|| tuning::driver_name(device_probe.driver_id)),
        driver_version: props.driver_version,
        arch: tuning::arch_name(device_arch),
        integrated,
        compute_units,
        subgroup_min,
        subgroup_max,
        wave64: matches!(sg_mode, crate::caps::SubgroupMode::Wave64 { .. }),
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        matrix_units: f16_shape(false) == Some(infr_core::COOPMAT_TILE_16),
        dot_accelerated: device_probe.dot4x8_signed_accelerated,
    };
    let tuning::resolve::Resolved {
        tuning: mut tuned,
        report: mut tuning_report,
    } = tuning::resolve::resolve(&facts, cfg).map_err(be)?;
    let coopmat_f16 = f16_shape(tuned.gemm_cm8);
    // `gemm.cm8` is a tester's A/B switch, so say whether it engaged: on a 16x16x16 device,
    // or one with no usable 8x8x16 f16 tile, it changes nothing and the kernel set is the
    // default one.
    match crate::caps::settle_gemm_cm8(&mut tuned.gemm_cm8, coopmat_f16) {
        Ok(false) => {}
        Ok(true) => tracing::info!(
            "[infr] gemm.cm8: 8x8x16 f16 coopmat selected — native_gemm_warp _cm8 prefill \
             tier live (other coopmat families stay on their non-coopmat fallbacks)"
        ),
        Err(why) => {
            tracing::warn!("[infr] gemm.cm8 has no effect: {why} — kernel set unchanged");
            tuning_report.note("gemm.cm8", why);
        }
    }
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
    // bf16 coopmat: BFLOAT16 A AND B operands, 16x16x16 only. Confirmed on RDNA4/Navi44
    // (bf16×bf16→bf16 and →f32); RDNA3 enumerates none. Same discipline as f8/f16 above.
    let coopmat_bf16 = crate::caps::select_coopmat_shape(
        coopmat_configs
            .iter()
            .filter(trusted)
            .filter(|&&(_, _, _, a, b, _, _, _)| {
                a.as_raw() == crate::caps::CT_BF16 && b.as_raw() == crate::caps::CT_BF16
            })
            .map(|&(m, n, k, ..)| (m, n, k)),
        false,
    )
    // `native_gemm_warp.comp`'s -DBF16CM build declares `bfloat16_t` coopmat operands
    // (GL_EXT_bfloat16), so the tier needs the extension AND `shaderBFloat16CooperativeMatrix`
    // enabled on the device, not just a bf16 config in the enumeration.
    .filter(|_| has_bf16_ext && post_ash.bf16_coopmat);
    // i8 coopmat: configs with SINT8 A AND B operands and a SINT32 result, 16x16x16 only (the
    // shape every int8 coopmat shader here uses) — same discipline as `coopmat_f16`'s shape
    // selection above. DETECTION ONLY (see the `coopmat_i8` doc comment on `Capabilities`): the
    // standalone `coopmat_int8_test` harness confirmed this exact config (SINT8xSINT8->SINT32,
    // subgroup-pinned 32, A RowMajor/B ColumnMajor) dispatches correctly on this driver, but
    // int8 coopmat hung an OLDER Mesa (commit ad82a77) despite enumerating fine there too — so
    // detection alone does NOT make this capability a safe default; the adapter requires
    // `gemm.i8_coopmat_q8` in addition to `caps.i8_coopmat()`, AND that the accumulator-layout
    // known-answer probe recognised this driver's layout (`verify_i8_coopmat_layout`), before
    // ever dispatching the kernel.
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
    // construction: the f16 and coopmat masks in the f16 tile pick above, the rest below.
    // Applied before the ext list / feature chain so a forced-off feature is genuinely NOT
    // enabled on the device (a faithful simulation, not just a caps flag flip). Dropping the
    // f16 tile drops every coopmat sub-tier below with it.
    // `has_coop_matrix` = ANY usable f16 coopmat shape — drives the ext enable + the
    // device's feature chain. On a 16x16x16 device this is exactly the old boolean; on an 8x8x16-only
    // device it is false unless `gemm.cm8` selected the 8x8x16 shape above (default OFF:
    // the ext is then NOT enabled, byte-identical to the pre-shape-table behavior there).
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
    // Scalar/dot post-ash capabilities (independent of coopmat, so masking coopmat off still
    // keeps scalar/dot bf16 and f8 enabled when supported by the device).
    let has_bf16 = has_bf16_ext && post_ash.bf16_type;
    let has_bf16_dot = has_bf16_ext && post_ash.bf16_dot;
    let has_f8 = has_f8_ext && post_ash.f8;
    let has_coopmat2 = coopmat2.is_ok() && has_coop_matrix;
    let has_coopvec = has_coopvec_ext && post_ash.coopvec;
    // What the coopvec GEMVs need beyond the feature bit: the F16-input / F16-matrix /
    // F32-result combination in the device's property list, and the memory model their SPIR-V
    // declares.
    let has_coopvec_f16_f32 = has_coopvec
        && has_memmodel
        && crate::caps::coopvec_f16_f32_supported(probe_coopvec_combos(
            entry,
            instance,
            physical_device,
            has_coopvec_ext,
        ));
    let has_subgroup_rotate = has_subgroup_rotate_ext && post_ash.subgroup_rotate;
    let enable_bf16_ext = has_bf16 || has_bf16_dot || coopmat_bf16.is_some();
    let enable_f8_ext = has_f8 || coopmat_f8.is_some();
    // Packed i8 dot (dp4a): requires exposure (core 1.3 or the extension), feature bit, AND
    // hardware acceleration (`integerDotProduct4x8BitPackedSignedAccelerated`) — software-
    // emulated paths are slower than native float and are treated as unavailable.
    let i8_dot_detected = crate::caps::i8_dot_available(
        dev_props.api_version,
        has_i8_dot_ext,
        has_intdot_feature,
        device_probe.dot4x8_signed_accelerated,
    );
    let has_i8_dot = i8_dot_detected && vkcfg.i8_dot;
    // Extend the `debug.coopmat` dump with the CHOSEN shape per component type (the raw
    // enumeration is printed above, before selection).
    if cfg.debug.coopmat {
        tracing::info!(
            "[infr] coopmat chosen shapes (M,N,K): f16={coopmat_f16:?} bf16={coopmat_bf16:?} \
             f8={coopmat_f8:?} f4={coopmat_f4:?} i8={coopmat_i8:?}"
        );
    }

    let max_compute_workgroup_subgroups = sgsize_props.max_compute_workgroup_subgroups;
    let tiers = Tiers {
        has_f16,
        coopmat_f8,
        coopmat_bf16,
        has_coop_matrix,
        has_f4_coopmat,
        has_bf16,
        has_bf16_dot,
        has_f8,
        has_coopmat2,
        has_coopvec,
        has_subgroup_rotate,
        enable_bf16_ext,
        enable_f8_ext,
        has_i8_dot,
    };
    let support = DeviceSupport {
        device_probe,
        device_arch,
        driver_label,
        props,
        rte_f16_supported,
        max_mem_alloc_size,
        max_compute_workgroup_subgroups,
        device_name,
        subgroup_min,
        subgroup_max,
        integrated,
        compute_units,
        facts,
        tuned,
        tuning_report,
        coopmat_f16,
        coopmat_i8,
        has_coopvec_f16_f32,
        i8_dot_detected,
    };
    Ok((tiers, support))
}
