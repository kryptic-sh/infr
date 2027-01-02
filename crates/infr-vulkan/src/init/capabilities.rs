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
    pub(super) has_coopvec_i8_i32: bool,
    pub(super) has_coopvec_f8_f32: bool,
    pub(super) i8_dot_detected: bool,
}

/// Cooperative-matrix shapes, driver trust, device properties, tuning and the capability masks.
#[expect(
    clippy::too_many_arguments,
    reason = "reads the whole of what the earlier init phases found"
)]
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
    let coopmat_configs =
        enumerate_coopmat_configs(entry, instance, physical_device, has_coop_ext_feat, cfg);
    // f16 coopmat: configs with f16 A AND B operands (accumulator/result f16 or f32), reduced
    // to ONE chosen (M,N,K) tile by `select_coopmat_shape`'s preference order: 16x16x16 first
    // (the shape every production coopmat shader is built for — every `coopmat<...,16,16,...>`
    // declaration across native_gemm*/attn_*/deltanet_prep), then
    // 8x8x16 (Intel Arc/ANV XMX — ONLY under the `gemm.cm8`, `gemm.float_cm8` or `attn_flash.cm8`
    // tuning parameter, and only their `_cm8` builds exist at that shape; the pick itself waits
    // for the tuning set, below). Component types alone are NOT sufficient — an Intel A770 (Mesa
    // ANV) advertises f16×f16→f32 only at M=8,N=8,K=16; creating our 16x16x16 pipeline on such a
    // device silently fails vkCreateComputePipelines (the segfault
    // bug — the result wasn't checked, see `create_compute_pipeline` below). Requiring the shape
    // match here makes an unsupported device fall back to the non-coopmat ladder instead of
    // crashing.
    // Derived from the enumeration, not assumed from the ext bit. `has_coop_matrix` (any
    // usable f16 shape) keeps its downstream role (ext-enable, feature chain).
    let (device_probe, device_arch, driver_label, coopmat_trust) = judge_driver(
        instance,
        physical_device,
        dev_props,
        has_ext,
        has_coop_matrix_ext,
    );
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
    let PropertyFacts {
        props,
        rte_f16_supported,
        max_mem_alloc_size,
        device_name,
        subgroup_min,
        subgroup_max,
        pins_8,
        pins_16,
        max_compute_workgroup_subgroups,
    } = query_properties(
        instance,
        physical_device,
        chain,
        sg_mode,
        vkcfg.subgroup_width,
        has_sgsize,
    );
    // The subgroup width itself was settled by the feature queries (`sg_mode`).
    check_required_features(has_int8, has_full_sg)?;
    match sg_mode {
        crate::caps::SubgroupMode::Native { width: 32, .. } => {}
        crate::caps::SubgroupMode::Narrow {
            width: 4,
            forced: false,
        } => tracing::warn!(
            "[infr] subgroup-4-only device (opt-in via kernels.vulkan.subgroup_width=4): this \
             device class is untested; running converted kernels natively at 4 lanes"
        ),
        crate::caps::SubgroupMode::Narrow {
            width,
            forced: false,
        } => tracing::warn!(
            "[infr] subgroup-{width}-only device: this device class is untested; running \
             converted kernels natively at {width} lanes"
        ),
        crate::caps::SubgroupMode::Narrow {
            width,
            forced: true,
        } => tracing::warn!(
            "[infr] kernels.vulkan.subgroup_width={width}: forcing {width}-lane subgroups on a \
             wider device (testing only)"
        ),
        crate::caps::SubgroupMode::Native {
            width: 64,
            forced: false,
        } => tracing::info!(
            "[infr] wave64-only device: running subgroup kernels natively at 64 lanes; \
             cooperative-matrix tiers off"
        ),
        crate::caps::SubgroupMode::Native {
            width: 64,
            forced: true,
        } => tracing::warn!(
            "[infr] kernels.vulkan.force_wave64 / subgroup_width=64: forcing native 64-lane \
             subgroups on a 32-capable device (testing only); cooperative-matrix tiers off"
        ),
        crate::caps::SubgroupMode::Native { .. } => {}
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
    // AND, it is not a bug. A cooperative matrix spans the whole subgroup, and every coopmat
    // kernel here is written for 32-lane (or 16-lane) subgroups rather than 64-lane waves.
    // The tile is picked twice: without the 8x8x16 parameters set for the tuning facts (only a
    // 16x16x16 tile sets `matrix_units`, so a parameter cannot move them), then with the resolved
    // parameters below, which is the tile the device is created with.
    let f16c = vk::ComponentTypeKHR::FLOAT16;
    let trusted_f16: Vec<(u32, u32, u32)> = coopmat_configs
        .iter()
        .filter(trusted)
        .filter(|&&(_, _, _, a, b, _, _, _)| a == f16c && b == f16c)
        .map(|&(m, n, k, ..)| (m, n, k))
        // 16x16x16 coopmat kernels pin subgroup 32; drop them on narrower-only/forced devices.
        .filter(|&s| s != infr_core::COOPMAT_TILE_16 || subgroup_max >= 32)
        .collect();
    let has_f16 = has_f16 && vkcfg.f16;
    let f16_coopmat_usable = has_f16 && vkcfg.coopmat && !wave64;
    let f16_shape = |gemm_cm8: bool, cm8_sg8: bool| {
        crate::caps::select_f16_coopmat_shape(
            trusted_f16.iter().copied(),
            gemm_cm8,
            cm8_sg8,
            f16_coopmat_usable,
            pins_8,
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
        wave64: sg_mode.is_wave64(),
        max_shared_memory: props.limits.max_compute_shared_memory_size,
        matrix_units: f16_shape(false, false) == Some(infr_core::COOPMAT_TILE_16),
        dot_accelerated: device_probe.dot4x8_signed_accelerated,
    };
    let (tuned, tuning_report, coopmat_f16) =
        resolve_tuning(&facts, cfg, f16_shape, pins_8, pins_16)?;
    let CoopmatSubTiers {
        has_coop_matrix,
        coopmat_f8,
        coopmat_f4,
        has_f4_coopmat,
        coopmat_bf16,
        coopmat_i8,
    } = select_coopmat_sub_tiers(
        &coopmat_configs,
        trusted,
        present,
        &post_ash,
        coopmat_f16,
        crate::caps::bf16_coopmat_8x8_allowed(&tuned),
    );
    // Scalar/dot post-ash capabilities (independent of coopmat, so masking coopmat off still
    // keeps scalar/dot bf16 and f8 enabled when supported by the device).
    let has_bf16 = has_bf16_ext && post_ash.bf16_type;
    let has_bf16_dot = has_bf16_ext && post_ash.bf16_dot;
    let has_f8 = has_f8_ext && post_ash.f8;
    let has_coopmat2 = coopmat2.is_ok() && has_coop_matrix;
    let has_coopvec = has_coopvec_ext && post_ash.coopvec;
    // What the coopvec GEMVs need beyond the feature bit: the F16/INT8/FP8 combinations in the
    // device's property list, and the memory model their SPIR-V declares.
    let coopvec_combos = if has_coopvec && has_memmodel {
        probe_coopvec_combos(entry, instance, physical_device, has_coopvec_ext)
    } else {
        Vec::new()
    };
    let has_coopvec_f16_f32 =
        crate::caps::coopvec_f16_f32_supported(coopvec_combos.iter().copied());
    let has_coopvec_i8_i32 = crate::caps::coopvec_i8_i32_supported(coopvec_combos.iter().copied());
    let has_coopvec_f8_f32 =
        crate::caps::coopvec_f8_e4m3_f32_supported(coopvec_combos.iter().copied());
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
    // enumeration is printed by `enumerate_coopmat_configs`, before selection).
    if cfg.debug.coopmat {
        tracing::info!(
            "[infr] coopmat chosen shapes (M,N,K): f16={coopmat_f16:?} bf16={coopmat_bf16:?} \
             f8={coopmat_f8:?} f4={coopmat_f4:?} i8={coopmat_i8:?}"
        );
    }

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
        has_coopvec_i8_i32,
        has_coopvec_f8_f32,
        i8_dot_detected,
    };
    Ok((tiers, support))
}

/// What the backend reports of the device: the tiers, what the capability phase settled, and the
/// facts every Vulkan backend shares.
pub(super) fn capabilities(tiers: &Tiers, support: &DeviceSupport, has_int8: bool) -> Capabilities {
    let Tiers {
        has_f16,
        coopmat_f8,
        coopmat_bf16,
        has_f4_coopmat,
        has_bf16,
        has_bf16_dot,
        has_f8,
        has_coopmat2,
        has_coopvec,
        has_subgroup_rotate,
        has_i8_dot,
        ..
    } = *tiers;
    let DeviceSupport {
        ref device_name,
        props,
        subgroup_min,
        subgroup_max,
        integrated,
        compute_units,
        ref tuned,
        coopmat_f16,
        coopmat_i8,
        has_coopvec_f16_f32,
        ..
    } = *support;
    // ── sg_pref: pinned subgroup size for the decode GEMV/reduction family ────────────────
    // `device.sg_pref`: its generic default is the capability rule in `tuning::families`; a
    // value other than 16 or 32 was refused by the tuning resolver, which names the setting. A
    // 16 the device cannot pin (e.g. `INFR_TUNE=device.sg_pref=16` on RADV wave32:
    // subgroup_min == 32) already came back as 32, with a warning,
    // so the report and its hash carry the width in use (`tuning::families::in_use`). 32
    // always works here, natively or as the wave64 path's emulated width.
    let sg_pref = tuned.sg_pref;

    Capabilities {
        name: device_name.clone(),
        f16: has_f16,
        coopmat_f16,
        // Extension AND feature bit, like every other capability here (see `vkext`).
        f8: has_f8,
        coopmat_f8,
        f4_coopmat: has_f4_coopmat,
        i8: has_int8,
        i8_dot: has_i8_dot,
        coopmat_i8,
        bf16: has_bf16,
        bf16_dot: has_bf16_dot,
        coopmat_bf16,
        coopmat2: has_coopmat2,
        coopvec: has_coopvec,
        coopvec_f16_f32: has_coopvec_f16_f32,
        subgroup_min,
        subgroup_max,
        sg_pref,
        subgroup_rotate: has_subgroup_rotate,
        integrated,
        compute_units,
        default_ubatch: Some(tuned.submit_ubatch_rows),
        max_shared_memory_bytes: props.limits.max_compute_shared_memory_size,
        // An INTEGRATED_GPU has no VRAM to be separate FROM: its "device-local" heap is system
        // DDR reached through the GART (proven on RADV RAPHAEL_MENDOCINO — see `vram_info`,
        // which is the only consumer that matters today). A DISCRETE_GPU is never UMA, and
        // that is the class this must not perturb, so key off the device type exactly like
        // `integrated` above (llama.cpp's Vulkan backend sets its `uma` flag the same way).
        // Note this is a strictly WEAKER claim than `integrated`, which additionally means
        // "submits must stay under a TDR watchdog" — the two happen to coincide on Vulkan.
        unified_memory: integrated,
        // The seam adapter records the decode graph once and replays it (params-driven `_dyn`
        // kernels); the runner compiles the eligible qwen3 decode graph once.
        decode_replay: true,
        combined_gu: true,
        embed_gather: true,
        gpu_sample: true,
        gpu_sample_full_vocab: true,
        gpu_penalties: true,
        argmax_rows: true,
        argmax_prob: true,
        // Fused per-head RMSNorm + SiLU gate multiply (qwen35 DeltaNet z-gate) — the
        // `rmsnorm_gate` kernel (rmsnorm.comp's -DGATE build). Collapses QkNorm→GatedAct's
        // read-after-write barrier into one dispatch. INFR_GATED_RMSNORM=0 forces the split
        // form for A/B.
        gated_rmsnorm: true,
        // Every KV write/read kernel maps position -> row modulo the cache's row capacity
        // (identity on full-context caches), so SWA layers may get window-sized ring caches.
        kv_swa_ring: true,
        // `execute_static`/the replay tape dispatch straight against the bound buffers (only
        // `Internal` handles get backend scratch — see `alloc_scratch`), so an op writing a
        // bound `Input` writes the caller's memory and the next execute sees it.
        graph_input_inplace: true,
        // An EXL3 weight stays packed and runs on the trellis kernels or,
        // with `exl3.native` off, is dequantized on the host at load and uploaded as dense
        // F16.
        exl3: if tuned.exl3_native {
            infr_core::Exl3Weights::Native
        } else {
            infr_core::Exl3Weights::DenseF16Unpadded
        },
    }
}

/// The resolved tuning, its report and the f16 tile under it.
type ResolvedTuning = (
    tuning::Tuning,
    tuning::TuningReport,
    Option<(u32, u32, u32)>,
);

/// Resolve the tuning for `facts`, then the f16 tile under its `gemm.cm8`, `gemm.float_cm8` and
/// `attn_flash.cm8`, noting where one asks for what the device cannot give.
fn resolve_tuning(
    facts: &tuning::DeviceFacts,
    cfg: &Config,
    f16_shape: impl Fn(bool, bool) -> Option<(u32, u32, u32)>,
    pins_8: bool,
    pins_16: bool,
) -> Result<ResolvedTuning> {
    let tuning::resolve::Resolved {
        tuning: mut tuned,
        report: mut tuning_report,
    } = tuning::resolve::resolve(facts, cfg).map_err(be)?;
    let coopmat_f16 = f16_shape(tuned.gemm_cm8, tuned.flash_cm8 || tuned.gemm_float_cm8);
    // Each is a tester's A/B switch, so say whether it engaged: on a 16x16x16 device,
    // or one with no usable 8x8x16 f16 tile, it changes nothing and the kernel set is the
    // default one.
    match crate::caps::settle_cm8(&mut tuned.gemm_cm8, coopmat_f16, 16, pins_16) {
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
    match crate::caps::settle_cm8(&mut tuned.flash_cm8, coopmat_f16, 8, pins_8) {
        Ok(false) => {}
        Ok(true) => tracing::info!(
            "[infr] attn_flash.cm8: 8x8x16 f16 coopmat selected — attn_flash_cm8 takes the \
             prefill attention of head dims 128 and 256 once its layout probe passes"
        ),
        Err(why) => {
            tracing::warn!("[infr] attn_flash.cm8 has no effect: {why} — kernel set unchanged");
            tuning_report.note("attn_flash.cm8", why);
        }
    }
    match crate::caps::settle_cm8(&mut tuned.gemm_float_cm8, coopmat_f16, 8, pins_8) {
        Ok(false) => {}
        Ok(true) => tracing::info!(
            "[infr] gemm.float_cm8: 8x8x16 f16 coopmat selected — native_gemm_warp_f16_cm8_sg8 \
             prefill tier live, and native_gemm_warp_bf16_cm8_sg8 where the device has a bf16 tile \
             (other coopmat families stay on their non-coopmat fallbacks)"
        ),
        Err(why) => {
            tracing::warn!("[infr] gemm.float_cm8 has no effect: {why} — kernel set unchanged");
            tuning_report.note("gemm.float_cm8", why);
        }
    }
    Ok((tuned, tuning_report, coopmat_f16))
}
