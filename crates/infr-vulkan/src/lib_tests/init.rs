//! What a backend takes from its config and device when it is built.

use super::*;

/// A device missing a feature the kernels need without fallback is refused with the feature
/// named, and a device with both is accepted.
#[test]
fn required_features_are_named_when_missing() {
    assert!(check_required_features(true, true).is_ok());
    for (int8, full_sg, name) in [
        (false, true, "shaderInt8"),
        (true, false, "computeFullSubgroups"),
    ] {
        let msg = check_required_features(int8, full_sg)
            .expect_err("a missing required feature must refuse the device")
            .to_string();
        assert!(msg.contains(name), "error does not name {name}: {msg}");
    }
}

/// `kernels.vulkan.pipeline_cache_disk = false` (`INFR_PIPELINE_CACHE=0`) must suppress DISK
/// persistence — the whole knob — while the default keeps it. Driven through the field, not the
/// environment (R7); no GPU needed since the constructor only reads properties + `$HOME`.
#[test]
fn pipeline_cache_disk_flag_gates_persistence() {
    let props = vk::PhysicalDeviceProperties::default();
    assert!(
        crate::pcache::PcachePersist::new(&props, false).is_none(),
        "cleared `pipeline_cache_disk` must disable on-disk persistence"
    );
    // The default is ON; it can still be `None` when the platform has no cache directory to
    // put a blob in, which is not this knob's doing — assert only the knob's direction. Ask
    // the resolver the code itself uses rather than re-deriving it from the environment: a
    // second copy of that rule is how this test started asserting `$HOME`, which Windows does
    // not set, against a `cache_dir()` that resolves there perfectly well.
    let has_cache_dir = infr_core::kernel_cache::cache_dir().is_some();
    assert_eq!(
        crate::pcache::PcachePersist::new(&props, true).is_some(),
        has_cache_dir,
        "with the flag set, persistence is on iff a cache dir exists"
    );
}

/// On real hardware: the capability MASKERS are configuration, `Capabilities` stays a
/// probe result. Clearing `kernels.vulkan.f16` must drop `caps.f16` AND `caps.f16_coopmat()`
/// (f16 is a coopmat prerequisite — the AND `INFR_F16=0` has always implied); clearing
/// `coopmat` alone must drop the coopmat tiers while LEAVING `caps.f16` up; clearing `i8_dot`
/// must drop `caps.i8_dot` alone. Each backend is built from a VALUE — no env, no `EnvGuard`,
/// no ordering hazard (R7).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_masks_the_capability_probe() {
    let build = |f: &dyn Fn(&mut Config)| {
        let mut cfg = test_config();
        f(&mut cfg);
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let base = build(&|_| {});
    let (f16, cm, i8dot) = {
        let c = base.caps();
        (c.f16, c.f16_coopmat(), c.i8_dot)
    };
    drop(base);
    println!("baseline caps: f16={f16} f16cm={cm} i8dot={i8dot}");

    let no_f16 = build(&|c| c.kernels.vulkan.f16 = false);
    assert!(!no_f16.caps().f16, "`f16 = false` must clear caps.f16");
    assert!(
        !no_f16.caps().f16_coopmat(),
        "f16 is a coopmat prerequisite: clearing it must drop coopmat too"
    );
    drop(no_f16);

    let no_cm = build(&|c| c.kernels.vulkan.coopmat = false);
    assert!(
        !no_cm.caps().f16_coopmat(),
        "`coopmat = false` must drop the f16 coopmat tier"
    );
    assert_eq!(
        no_cm.caps().f16,
        f16,
        "`coopmat = false` must NOT touch plain f16"
    );
    drop(no_cm);

    // The baseline's own report says the device has the dot; without it the mask below cannot
    // be seen to clear anything.
    assert!(
        i8dot,
        "the device reports no packed int8 dot, so the mask below cannot be seen to clear it"
    );
    let no_i8 = build(&|c| c.kernels.vulkan.i8_dot = false);
    assert!(
        !no_i8.caps().i8_dot,
        "`i8_dot = false` must clear caps.i8_dot"
    );
    assert_eq!(no_i8.caps().f16, f16, "i8_dot must not perturb f16");
}

/// The `device.sg_pref` tuning parameter reaches `caps.sg_pref`, and a value the kernel set has
/// no builds for is still refused LOUDLY — the policy moved to the consumer (R5) but did not
/// vanish. `16` is only pinnable where the device's subgroup range admits it; on RADV wave32
/// the documented fallback to 32 applies, so assert the reachable outcome rather than the
/// request.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn tuned_sg_pref_drives_caps_sg_pref() {
    let build = |sg: Option<u32>| {
        let mut cfg = test_config();
        if let Some(sg) = sg {
            cfg.kernels
                .vulkan
                .tune
                .pin("device.sg_pref", &sg.to_string());
        }
        VulkanBackend::new_with(Arc::new(cfg))
    };
    let be32 = build(Some(32)).expect("sg_pref 32 is always pinnable");
    assert_eq!(be32.caps().sg_pref, 32);
    let (min, max) = (be32.caps().subgroup_min, be32.caps().subgroup_max);
    drop(be32);

    let be16 = build(Some(16)).expect("sg_pref 16 request");
    let want16 = min <= 16 && 16 <= max;
    assert_eq!(
        be16.caps().sg_pref,
        if want16 { 16 } else { 32 },
        "a 16 request is honored iff the range [{min}, {max}] can pin it, else it falls back"
    );
    drop(be16);

    let msg = match build(Some(17)) {
        Ok(_) => panic!("sg_pref 17 must be refused: no subgroup-17 kernel builds exist"),
        Err(e) => e.to_string(),
    };
    assert!(
        msg.contains("must be one of 4|8|16|32|64") && msg.contains("device.sg_pref"),
        "the loud rejection kept its wording: {msg}"
    );
}

/// `kernels.vulkan.push_desc = false` (`INFR_PUSH_DESC=0`) forces the pooled-classic
/// descriptor path even where `VK_KHR_push_descriptor` exists — the loader must be absent, so
/// the extension is genuinely not enabled on the logical device (a faithful simulation, not a
/// flag flip). Skips itself on a device that has no push descriptors to drop.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_push_desc_forces_the_pooled_fallback() {
    let build = |on: bool| {
        let mut cfg = test_config();
        cfg.kernels.vulkan.push_desc = on;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let dflt = build(true);
    let available = dflt.shared.push_descriptor.is_some();
    drop(dflt);
    if !available {
        infr_testkit::note_skip(&"this device does not expose VK_KHR_push_descriptor");
        return;
    }
    assert!(
        build(false).shared.push_descriptor.is_none(),
        "`push_desc = false` must drop the push-descriptor loader"
    );
}

/// A device below Vulkan 1.1 is refused for its version, not for a feature it may have; from
/// 1.1 up the message names the feature.
#[test]
fn a_device_below_vulkan_1_1_is_refused_for_the_device_address_path() {
    let old = device_address_refusal("old gpu", vk::API_VERSION_1_0);
    assert!(old.contains("requires Vulkan 1.1 or later"), "{old}");
    assert!(old.contains("1.0.0") && old.contains("old gpu"), "{old}");
    let no_feature = device_address_refusal("new gpu", vk::API_VERSION_1_3);
    assert!(
        no_feature.contains("does not support bufferDeviceAddress"),
        "{no_feature}"
    );
    assert!(!no_feature.contains("requires Vulkan 1.1"), "{no_feature}");
    let boundary = device_address_refusal("gpu", vk::API_VERSION_1_1);
    assert!(
        boundary.contains("does not support bufferDeviceAddress"),
        "{boundary}"
    );
}

/// A listed Vulkan 1.0 device is not asked for `properties2`, a 1.1 call, and reports no fact that
/// would come from it, whatever extensions it lists.
#[test]
fn a_listed_vulkan_1_0_device_is_not_queried_through_a_1_1_call() {
    // SAFETY: every function pointer the loader asks for is null, so `ash` fills each with a
    // function that fails the test on a call, and the null instance handle reaches only those.
    let instance = unsafe { ash::Instance::load_with(|_| std::ptr::null(), vk::Instance::null()) };
    let props = vk::PhysicalDeviceProperties {
        api_version: vk::API_VERSION_1_0,
        ..Default::default()
    };
    let probe = probe_device_facts(&instance, vk::PhysicalDevice::null(), &props, &|_| true);
    assert!(!probe.driver_id_reported);
    assert!(!probe.has_amd_shader_core && !probe.has_amd_shader_core2);
    assert!(!probe.has_integer_dot && !probe.has_nv_sm_builtins);
    assert_eq!((probe.subgroup_min, probe.subgroup_max), (0, 0));
}
