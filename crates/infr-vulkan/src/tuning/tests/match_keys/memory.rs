use super::*;

/// `memory.wddm_budget_pct` is 85 on every device, except RDNA4 under the AMD Windows driver,
/// whose row raises it to 90; `INFR_TUNE` overrides the row.
#[test]
fn wddm_budget_pct_is_85_except_on_rdna4_under_the_amd_windows_driver() {
    for id in [
        "rx7900xtx-amdwin",
        "rx9060xt-radv",
        "mx550-nvidia",
        "unknown",
    ] {
        assert_eq!(fixture_tuning(id).wddm_budget_pct, 85, "{id}");
    }
    let r = resolve_fixture("rx9060xt-amdwin", &Config::default());
    assert_eq!(r.tuning.wddm_budget_pct, 90);
    assert_eq!(
        value_of(&r, "memory.wddm_budget_pct"),
        (
            "90".into(),
            "row amd-proprietary-rdna4-wddm-budget-90".into()
        )
    );
    assert_eq!(
        fixture_tuning_env(
            "rx9060xt-amdwin",
            &[("INFR_TUNE", "memory.wddm_budget_pct=100")]
        )
        .wddm_budget_pct,
        100
    );
}

/// `memory.guard_headroom_mib` and `memory.post_kv_reserve_mib` are the generic 256 MiB
/// (`VramInfo::default`'s reserves) on every device. `INFR_TUNE` overrides them.
#[test]
fn memory_reserves_are_generic_on_every_device() {
    let generic = crate::GENERIC_RESERVE >> 20;
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(u64::from(t.guard_headroom_mib), generic, "{id}");
        assert_eq!(u64::from(t.post_kv_reserve_mib), generic, "{id}");
    }
    let r = resolve_fixture("mx550-nvidia", &Config::default());
    assert_eq!(
        value_of(&r, "memory.guard_headroom_mib"),
        (generic.to_string(), "default".into())
    );
    assert_eq!(
        value_of(&r, "memory.post_kv_reserve_mib"),
        (generic.to_string(), "default".into())
    );
    assert_eq!(
        fixture_tuning_env(
            "mx550-nvidia",
            &[(
                "INFR_TUNE",
                "memory.guard_headroom_mib=16,memory.post_kv_reserve_mib=32"
            )]
        )
        .guard_headroom_mib,
        16
    );
    assert_eq!(
        fixture_tuning_env(
            "mx550-nvidia",
            &[("INFR_TUNE", "memory.post_kv_reserve_mib=32")]
        )
        .post_kv_reserve_mib,
        32
    );
}

/// `memory.weight_overhead_bp` is the generic 2% on every fixture device but the MX550, whose row
/// sets 31, takes a share below one percent exactly, and refuses a share past the whole.
#[test]
fn weight_overhead_bp_is_two_percent_but_the_mx550_row_and_takes_sub_percent_shares() {
    // 200 everywhere but the MX550, whose row (`nvidia-mx550-weight-overhead`) measured 31.
    for (id, _) in fixtures() {
        let want = if id == "mx550-nvidia" { 31 } else { 200 };
        assert_eq!(fixture_tuning(&id).weight_overhead_bp, want, "{id}");
    }
    assert_eq!(crate::GENERIC_WEIGHT_OVERHEAD_BP, 200);
    for (word, want) in [("8", 8), ("0", 0), ("10000", 10_000)] {
        assert_eq!(
            fixture_tuning_env(
                "mx550-nvidia",
                &[("INFR_TUNE", &format!("memory.weight_overhead_bp={word}"))]
            )
            .weight_overhead_bp,
            want
        );
    }
}

/// `memory.staging_ring` takes exactly `auto`, `bar` and `system`: each parses to its value and
/// prints back as itself, defaults to `auto` on every fixture device, and anything else is an
/// error that names the setting and the three words.
#[test]
fn staging_ring_takes_its_three_words_only() {
    let facts = fixture("mx550-nvidia");
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        assert_eq!(r.tuning.staging_ring, super::StagingRing::Auto, "{id}");
    }
    for (word, value) in super::StagingRing::ALL {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.staging_ring={word}"))]);
        let r = resolve_with(&facts, &cfg, &[], None).unwrap();
        assert_eq!(r.tuning.staging_ring, value, "{word}");
        assert_eq!(value_of(&r, "memory.staging_ring").0, word);
        assert_eq!(value.name(), word);
        assert_eq!(super::StagingRing::from_name(word), Some(value));
    }
    assert_eq!(super::StagingRing::from_name("host"), None);
    for bad in ["true", "on", "host", "Auto", "BAR"] {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.staging_ring={bad}"))]);
        let e = resolve_with(&facts, &cfg, &[], None).unwrap_err();
        assert!(
            e.contains("memory.staging_ring") && e.contains("auto|bar|system"),
            "{bad}: {e}"
        );
    }
}

/// `memory.upload` takes exactly `auto`, `direct` and `staged`: each parses to its value and
/// prints back as itself, defaults to `auto` on every fixture device, and anything else is an
/// error that names the setting and the three words.
#[test]
fn memory_upload_takes_its_three_words_only() {
    use crate::tuning::MemoryUpload;

    let facts = fixture("rx7900xtx-radv");
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        assert_eq!(r.tuning.upload, MemoryUpload::Auto, "{id}");
        assert_eq!(
            value_of(&r, "memory.upload"),
            ("auto".into(), "default".into())
        );
    }
    for (word, value) in MemoryUpload::ALL {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.upload={word}"))]);
        let r = resolve_with(&facts, &cfg, &[], None).unwrap();
        assert_eq!(r.tuning.upload, value, "{word}");
        assert_eq!(value_of(&r, "memory.upload").0, word);
        assert_eq!(value.name(), word);
        assert_eq!(MemoryUpload::from_name(word), Some(value));
    }
    assert_eq!(MemoryUpload::from_name("rebar"), None);
    for bad in ["true", "on", "rebar", "Auto", "DIRECT", "STAGED"] {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.upload={bad}"))]);
        let e = resolve_with(&facts, &cfg, &[], None).unwrap_err();
        assert!(
            e.contains("memory.upload") && e.contains("auto|direct|staged"),
            "{bad}: {e}"
        );
    }
}

/// `memory.placement` takes exactly `auto`, `device_local` and `system`: each parses to its
/// value and prints back as itself, defaults to `auto` on every fixture device except the RADV
/// RDNA2 integrated GPU (`raphael-igpu-radv`, whose row selects `system`), and anything else is
/// an error that names the setting and the three words.
#[test]
fn memory_placement_takes_its_three_words_only() {
    use crate::tuning::MemoryPlacement;

    let facts = fixture("raphael-igpu-radv");
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        if id == "raphael-igpu-radv" {
            assert_eq!(r.tuning.placement, MemoryPlacement::System, "{id}");
            assert_eq!(
                value_of(&r, "memory.placement"),
                (
                    "system".into(),
                    "row radv-rdna2-integrated-memory-placement".into()
                )
            );
        } else {
            assert_eq!(r.tuning.placement, MemoryPlacement::Auto, "{id}");
            assert_eq!(
                value_of(&r, "memory.placement"),
                ("auto".into(), "default".into()),
                "{id}"
            );
        }
    }
    for (word, value) in MemoryPlacement::ALL {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.placement={word}"))]);
        let r = resolve_with(&facts, &cfg, &[], None).unwrap();
        assert_eq!(r.tuning.placement, value, "{word}");
        assert_eq!(value_of(&r, "memory.placement").0, word);
        assert_eq!(value.name(), word);
        assert_eq!(MemoryPlacement::from_name(word), Some(value));
    }
    assert_eq!(MemoryPlacement::from_name("host"), None);
    for bad in ["true", "on", "host", "Auto", "SYSTEM", "device-local"] {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.placement={bad}"))]);
        let e = resolve_with(&facts, &cfg, &[], None).unwrap_err();
        assert!(
            e.contains("memory.placement") && e.contains("auto|device_local|system"),
            "{bad}: {e}"
        );
    }
}

/// `memory.act_arena` defaults to `true` on every fixture device and honours `INFR_TUNE`
/// overrides.
#[test]
fn act_arena_defaults_to_true_and_accepts_overrides() {
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        assert!(r.tuning.memory_act_arena, "{id}");
        assert_eq!(
            value_of(&r, "memory.act_arena"),
            ("true".into(), "default".into())
        );
    }
    assert!(
        fixture_tuning_env("rx7900xtx-radv", &[("INFR_TUNE", "memory.act_arena=true")])
            .memory_act_arena
    );
    assert!(
        !fixture_tuning_env("rx7900xtx-radv", &[("INFR_TUNE", "memory.act_arena=false")])
            .memory_act_arena
    );
}
