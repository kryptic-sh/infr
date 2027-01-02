use super::*;

/// `attn_split.decode_gqa_heads` defaults to `2` across every device without a ladder row (RX
/// 7900 XTX under RADV, RX 9060 XT under RADV, Intel Xe1 under ANV, and NVIDIA MX550 carry
/// device/class ladder rows), a setting overrides it (with `auto`, a fixed value, or a ladder), a
/// ladder round-trips canonically, and a step or ladder the parameter cannot use is refused.
#[test]
fn decode_gqa_heads_defaults_to_2_and_takes_a_ladder() {
    let key = "attn_split.decode_gqa_heads";
    let none = Config::default();
    for id in [
        "raphael-igpu-radv",
        "rx7900xtx-amdwin",
        "rx9060xt-amdwin",
        "unknown",
    ] {
        let (v, src) = value_of(&resolve_fixture(id, &none), key);
        assert_eq!((v.as_str(), src.as_str()), ("2", "default"), "{id}");
    }
    // Devices with measured decode GQA ladders take them from their built-in rows, and `auto`
    // stays a setting.
    for (id, want, row_id) in [
        ("rx7900xtx-radv", "auto", "radv-rx7900xtx-decode-gqa-ladder"),
        (
            "rx9060xt-radv",
            "2@0;4@4",
            "radv-rx9060xt-decode-gqa-ladder",
        ),
        (
            "intel-rplu-igpu-anv",
            "1@0;2@1",
            "intel-xe-lp-anv-integrated-decode-gqa-ladder",
        ),
        ("mx550-nvidia", "1@0;2@1", "nvidia-mx550-decode-gqa-ladder"),
    ] {
        let (v, src) = value_of(&resolve_fixture(id, &none), key);
        assert_eq!(v, want, "{id}");
        assert!(src.contains(row_id), "{id}: {src}");
    }
    // A setting wins over the default: fixed, `auto`, or a ladder.
    let set = env_cfg(&[("INFR_TUNE", "attn_split.decode_gqa_heads=1")]);
    assert_eq!(
        value_of(&resolve_fixture("rx7900xtx-amdwin", &set), key).0,
        "1"
    );
    let auto = env_cfg(&[("INFR_TUNE", "attn_split.decode_gqa_heads=auto")]);
    assert_eq!(
        value_of(&resolve_fixture("rx7900xtx-amdwin", &auto), key).0,
        "auto"
    );
    let row = env_cfg(&[("INFR_TUNE", "attn_split.decode_gqa_heads=1@0; 2@1.5;4@4")]);
    let (v, src) = value_of(&resolve_fixture("rx7900xtx-amdwin", &row), key);
    assert_eq!(v, "1@0;2@1.5;4@4");
    assert!(src.contains("INFR_TUNE"), "{src}");
    // A value the parameter cannot run is refused: a step outside {1,2,4}, and a ladder whose
    // thresholds do not ascend from 0.
    let p = families::find(key).expect("the parameter");
    assert!(super::resolve::validate(p, "3").is_err());
    assert!(super::resolve::validate(p, "1@0;3@1").is_err());
    assert!(super::resolve::validate(p, "1@0;2@0").is_err());
    assert!(super::resolve::validate(p, "auto").is_ok());
    assert!(super::resolve::validate(p, "1@0;2@1;4@4").is_ok());
}

/// The schedule type spells its ladder steps with `;`, the separator `Schedule::parse` and
/// `Display` use. The lists that carry a value (`INFR_TUNE`, `--set kernels.vulkan.tune=<list>`)
/// split their entries on `,`, so a range that showed `,` would teach a spelling they cannot
/// round-trip.
#[test]
fn the_schedule_range_spells_ladder_steps_with_a_semicolon() {
    let p = families::find("attn_split.decode_gqa_heads").expect("the parameter");
    let range = p.ty.describe();
    assert!(range.contains(";<value>@<threshold>"), "{range}");
    assert!(!range.contains(','), "{range}");
}

/// `attn_split.decode_min_chunk` keeps PR 105's floor on the class it was measured on, a discrete
/// device in the slow class (`SLOW_CLASS_DECODE_MIN_CHUNK`), and elsewhere the one every device
/// ran before it (`DECODE_MIN_CHUNK`); `infr tune show` reads the same field the attention
/// lowering does. A floor above the policy's ceiling is refused.
#[test]
fn decode_chunk_floor_follows_the_device_facts() {
    let floor = |id: &str| fixture_tuning(id).attn_decode_min_chunk;
    assert_eq!(floor("rx580-gcn-radv"), 16);
    assert_eq!(floor("rx7900xtx-amdwin"), 64);
    assert_eq!(floor("rx7900xtx-radv"), 64);
    assert_eq!(floor("raphael-igpu-amdwin"), 64);
    let r = resolve_fixture(
        "rx7900xtx-amdwin",
        &env_cfg(&[("INFR_TUNE", "attn_split.decode_min_chunk=16")]),
    );
    assert_eq!(r.tuning.attn_decode_min_chunk, 16);
    assert_eq!(value_of(&r, "attn_split.decode_min_chunk").0, "16");
    let cfg = env_cfg(&[("INFR_TUNE", "attn_split.decode_min_chunk=513")]);
    let e = resolve_with(&fixture("rx7900xtx-amdwin"), &cfg, &[], None).unwrap_err();
    assert!(e.contains("out of range"), "{e}");
}

/// `attn_split.rows_x` defaults to `false` except for integrated AMD RDNA2 under Mesa RADV
/// (`radv-rdna2-integrated-attn-split-rows-x`) and the NVIDIA MX550
/// (`nvidia-mx550-attn-split-rows-x`), restores `false` under `rows = false`, can be overridden
/// via `INFR_TUNE`, and refuses non-boolean values.
#[test]
fn attn_split_rows_x_defaults_false_and_parses() {
    for (id, _) in fixtures() {
        let want = matches!(id.as_str(), "raphael-igpu-radv" | "mx550-nvidia");
        let r = resolve_fixture(&id, &Config::default());
        assert_eq!(r.tuning.attn_split_rows_x, want, "{id}");
        let want_src = match id.as_str() {
            "raphael-igpu-radv" => "row radv-rdna2-integrated-attn-split-rows-x",
            "mx550-nvidia" => "device row nvidia-mx550-attn-split-rows-x",
            _ => "default",
        };
        assert_eq!(
            value_of(&r, "attn_split.rows_x"),
            (want.to_string(), want_src.into()),
            "{id}"
        );
    }
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in ["raphael-igpu-radv", "mx550-nvidia"] {
        assert!(
            !resolve_fixture(id, &no_rows).tuning.attn_split_rows_x,
            "{id} rows=false"
        );
    }
    let r = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "attn_split.rows_x=true")]),
    );
    assert!(r.tuning.attn_split_rows_x);
    assert_eq!(value_of(&r, "attn_split.rows_x").0, "true");
    let cfg = env_cfg(&[("INFR_TUNE", "attn_split.rows_x=maybe")]);
    let e = resolve_with(&fixture("rx7900xtx-radv"), &cfg, &[], None).unwrap_err();
    assert!(e.contains("attn_split.rows_x"), "{e}");
}

/// `attn_decode.short_pipeline` is on for the discrete Xe1 parts under ANV, at head dim 128
/// alone, where it was measured faster, and off on every other device, the integrated Xe1
/// included. `INFR_TUNE` moves it either way, and a value it does not know is refused.
#[test]
fn the_decode_short_pipeline_is_on_for_a_discrete_xe1_at_head_dim_128_alone() {
    use super::ShortPipeline as Short;
    const DISCRETE: [&str; 2] = ["intel-arc-a750-anv", "intel-arc-a770-anv"];
    const KEY: &str = "attn_decode.short_pipeline";
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        let want = if DISCRETE.contains(&id.as_str()) {
            Short::Hd128
        } else {
            Short::Off
        };
        assert_eq!(r.tuning.attn_decode_short_pipeline, want, "{id}");
    }
    let set = |id: &str, v: &str| {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("{KEY}={v}"))]);
        resolve_fixture(id, &cfg).tuning.attn_decode_short_pipeline
    };
    for id in DISCRETE {
        assert_eq!(set(id, "off"), Short::Off, "{id}");
    }
    assert_eq!(set("intel-rplu-igpu-anv", "all"), Short::All);
    let cfg = env_cfg(&[("INFR_TUNE", "attn_decode.short_pipeline=true")]);
    for id in DISCRETE {
        let e = resolve_with(&fixture(id), &cfg, &[], None).unwrap_err();
        assert!(e.contains(KEY), "{id}: {e}");
    }
}

/// `attn_decode.g4_rowsplit` is on for the discrete Xe1 parts under ANV (via
/// `intel-xe1-discrete-decode-g4-rowsplit`), off on every other fixture (integrated Xe1 included),
/// restores `false` under `rows = false`, takes `INFR_TUNE` overrides either way where 32 can be
/// pinned, and refuses non-boolean values.
#[test]
fn the_g4_rowsplit_is_on_for_a_discrete_xe1_under_anv_alone_and_takes_an_override() {
    const DISCRETE: [&str; 2] = ["intel-arc-a750-anv", "intel-arc-a770-anv"];
    const KEY: &str = "attn_decode.g4_rowsplit";
    for (id, _) in fixtures() {
        let want = DISCRETE.contains(&id.as_str());
        let r = resolve_fixture(&id, &Config::default());
        assert_eq!(r.tuning.attn_decode_g4_rowsplit, want, "{id}");
        let want_src = if want {
            "row intel-xe1-discrete-decode-g4-rowsplit"
        } else {
            "default"
        };
        assert_eq!(
            value_of(&r, KEY),
            (want.to_string(), want_src.into()),
            "{id}"
        );
    }
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in DISCRETE {
        assert!(
            !resolve_fixture(id, &no_rows).tuning.attn_decode_g4_rowsplit,
            "{id} rows=false"
        );
    }
    let r = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "attn_decode.g4_rowsplit=true")]),
    );
    assert!(r.tuning.attn_decode_g4_rowsplit);
    assert_eq!(value_of(&r, KEY).0, "true");
    let r = resolve_fixture(
        "intel-arc-a750-anv",
        &env_cfg(&[("INFR_TUNE", "attn_decode.g4_rowsplit=false")]),
    );
    assert!(!r.tuning.attn_decode_g4_rowsplit);
    assert_eq!(value_of(&r, KEY).0, "false");
    let cfg = env_cfg(&[("INFR_TUNE", "attn_decode.g4_rowsplit=maybe")]);
    let e = resolve_with(&fixture("intel-arc-a770-anv"), &cfg, &[], None).unwrap_err();
    assert!(e.contains(KEY), "{e}");
}

/// The discrete Xe1 row `intel-xe1-discrete-decode-g4-rowsplit` needs the architecture, Mesa's
/// driver and a discrete part: Intel's own driver, another generation and an integrated Xe1 keep
/// their defaults.
#[test]
fn attn_decode_g4_rowsplit_row_needs_a_discrete_xe1_under_mesa_anv() {
    let base = fixture("intel-arc-a750-anv");
    let resolved = |facts: &DeviceFacts| {
        let r = resolve_with(facts, &Config::default(), table::builtin(), None).unwrap();
        (
            value_of(&r, "attn_decode.g4_rowsplit"),
            value_of(&r, "attn_split.decode_gqa_heads"),
        )
    };
    assert_eq!(
        resolved(&base),
        (
            (
                "true".into(),
                "row intel-xe1-discrete-decode-g4-rowsplit".into()
            ),
            ("2".into(), "default".into()),
        )
    );
    for (what, facts, want_gqa) in [
        (
            "Intel's Windows driver",
            DeviceFacts {
                driver: Some("INTEL_PROPRIETARY_WINDOWS".into()),
                ..base.clone()
            },
            ("2".into(), "default".into()),
        ),
        (
            "another generation",
            DeviceFacts {
                arch: "IntelXe2",
                ..base.clone()
            },
            ("2".into(), "default".into()),
        ),
        (
            "an integrated part",
            DeviceFacts {
                integrated: true,
                ..base.clone()
            },
            (
                "1@0;2@1".into(),
                "row intel-xe-lp-anv-integrated-decode-gqa-ladder".into(),
            ),
        ),
    ] {
        assert_eq!(
            resolved(&facts),
            (("false".into(), "default".into()), want_gqa),
            "{what}"
        );
    }
}

/// `attn_split.combine_fast` is on for a discrete Xe1 under Mesa ANV and off on every other fixture,
/// and `INFR_TUNE` moves it either way.
#[test]
fn the_packed_combine_is_on_for_a_discrete_xe1_and_takes_an_override() {
    for (id, f) in fixtures() {
        let want = f.arch == "IntelXe1"
            && f.driver.as_deref() == Some("INTEL_OPEN_SOURCE_MESA")
            && !f.integrated;
        let r = resolve_fixture(&id, &Config::default());
        assert_eq!(r.tuning.attn_combine_fast, want, "{id}");
        for on in [true, false] {
            let tune = format!("attn_split.combine_fast={on}");
            let r = resolve_fixture(&id, &env_cfg(&[("INFR_TUNE", &tune)]));
            assert_eq!(r.tuning.attn_combine_fast, on, "{id}");
        }
    }
}

/// The row of `attn_split.combine_fast` needs the architecture, Mesa's driver and a discrete part:
/// change one of them and the default holds.
#[test]
fn the_packed_combine_row_needs_a_discrete_xe1_under_mesa_anv() {
    const KEY: &str = "attn_split.combine_fast";
    let base = fixture("intel-arc-a750-anv");
    let resolved = |facts: &DeviceFacts| {
        let r = resolve_with(facts, &Config::default(), table::builtin(), None).unwrap();
        value_of(&r, KEY)
    };
    let row = "row intel-xe1-discrete-decode-combine-fast";
    assert_eq!(resolved(&base), ("true".into(), row.into()));
    let mut windows = base.clone();
    windows.driver = Some("INTEL_PROPRIETARY_WINDOWS".into());
    let mut xe2 = base.clone();
    xe2.arch = "IntelXe2";
    let mut integrated = base;
    integrated.integrated = true;
    for facts in [windows, xe2, integrated] {
        assert_eq!(resolved(&facts), ("false".into(), "default".into()));
    }
}

/// Each value of `short_pipeline` reaches the head dims it names and no other, 512 included.
#[test]
fn short_pipeline_covers_the_head_dims_it_names() {
    use super::ShortPipeline as Short;
    let covered = |v: Short| [64, 128, 256, 512].map(|hd| v.covers(hd));
    assert_eq!(covered(Short::Off), [false; 4]);
    assert_eq!(covered(Short::Hd128), [false, true, false, false]);
    assert_eq!(covered(Short::Hd256), [false, false, true, false]);
    assert_eq!(covered(Short::All), [false, true, true, false]);
    assert_eq!(Short::ALL.map(|(name, _)| name), Short::NAMES);
}

/// [`AttnSplit::fold_count`] raises the split count past [`super::ATTN_PREFILL_MAX_SPLITS`] up to
/// [`super::FLASH_FOLD_MAX_SPLITS`] to refill a shrunken GQA-folded grid across `compute_units`,
/// aligns the split count to full CU waves (capping at max(2, two waves)), honors
/// an explicit `splits` pin, and respects the minimum keys-per-split floor.
#[test]
fn fold_count_raises_splits_for_shrunken_grid() {
    use super::FLASH_FOLD_MAX_SPLITS;
    let t = fixture_tuning("rx7900xtx-amdwin");
    // `attn_flash.fold_max_splits` / `attn_flash.fold_kv_per_split` resolve to 32 / 256.
    let (maxs, kvps) = (t.flash_fold_max_splits, t.flash_fold_kv_per_split);
    assert_eq!((maxs, kvps), (FLASH_FOLD_MAX_SPLITS, 256));
    let mut split = t.flash;
    assert_eq!(split.splits, 0);
    // On 96 CUs:
    // - 4 base WGs (MoE pp8 at BM=64): step = 24 → 24 splits (96 WGs = 1 × 96 CUs, no tail wave).
    // - 8 base WGs (MoE pp8 at BM=32 / 8B pp2,pp4 / 1.7B pp16): 24 splits (192 WGs = 2 × 96 CUs).
    // - 16 base WGs (1.7B pp32 at BM=32): 12 splits (192 WGs = 2 × 96 CUs).
    assert_eq!(split.fold_count(4, 16_384, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(4, 32_768, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(8, 16_384, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(8, 32_768, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(16, 32_768, 96, maxs, kvps), 12);
    // 68-SM device (RTX 2080 Ti): 8 base WGs → 17 splits (136 WGs = 2 × 68 SMs).
    assert_eq!(split.fold_count(8, 32_768, 68, maxs, kvps), 17);
    // 32-CU device (RX 9060 XT): 8 base WGs → 8 splits (64 WGs = 2 × 32 CUs).
    assert_eq!(split.fold_count(8, 32_768, 32, maxs, kvps), 8);
    // Small CU count and `base >= cu` stay monotonic at 2 splits (no jump back to 32).
    assert_eq!(split.fold_count(8, 32_768, 2, maxs, kvps), 2);
    assert_eq!(split.fold_count(32, 32_768, 32, maxs, kvps), 2);
    assert_eq!(split.fold_count(33, 32_768, 32, maxs, kvps), 2);
    // Short kv span clamps to kv / FLASH_FOLD_MIN_KV_PER_SPLIT (256) without snapping to 0.
    assert_eq!(split.fold_count(4, 2_048, 96, maxs, kvps), 8);
    // Unknown CU count (0) still uses target_wg / base_wg.
    assert_eq!(
        split.fold_count(4, 32_768, 0, maxs, kvps),
        FLASH_FOLD_MAX_SPLITS
    );
    // When target_wg is small, compute_units / base_wg still drives the raise.
    split.target_wg = 16;
    assert_eq!(split.fold_count(4, 32_768, 96, maxs, kvps), 24);
    // `attn_flash.fold_max_splits` caps the raise (unknown CU count: the aim alone), and
    // `attn_flash.fold_kv_per_split` raises the keys-per-split floor.
    let split = fixture_tuning("rx7900xtx-amdwin").flash;
    assert_eq!(split.fold_count(4, 32_768, 0, 16, kvps), 16);
    assert_eq!(split.fold_count(4, 32_768, 0, 64, kvps), 64);
    assert_eq!(split.fold_count(4, 2_048, 96, maxs, 1024), 2);
    let mut split = split;
    // Explicit `splits` pin overrides the policy.
    split.splits = 6;
    assert_eq!(split.fold_count(4, 32_768, 96, maxs, kvps), 6);
}

/// `attn_split.hd_spec` defaults to `true` and `kv.inline_decode` defaults to `false` across all
/// fixtures; both honor overrides via `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set`, and
/// refuse non-boolean values.
#[test]
fn attn_split_hd_spec_and_kv_inline_decode_default_and_override() {
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        assert!(r.tuning.attn_split_hd_spec, "{id}");
        assert!(!r.tuning.kv_inline_decode, "{id}");
        assert_eq!(
            value_of(&r, "attn_split.hd_spec"),
            ("true".into(), "default".into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "kv.inline_decode"),
            ("false".into(), "default".into()),
            "{id}"
        );
    }

    let env = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[(
            "INFR_TUNE",
            "attn_split.hd_spec=false,kv.inline_decode=true",
        )]),
    );
    assert!(!env.tuning.attn_split_hd_spec);
    assert!(env.tuning.kv_inline_decode);
    assert_eq!(value_of(&env, "attn_split.hd_spec").0, "false");
    assert_eq!(value_of(&env, "kv.inline_decode").0, "true");

    let file = resolve_fixture(
        "unknown",
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"attn_split.hd_spec\" = false\n\
             \"kv.inline_decode\" = true\n",
        )]),
    );
    assert!(!file.tuning.attn_split_hd_spec);
    assert!(file.tuning.kv_inline_decode);

    let cli = resolve_fixture(
        "unknown",
        &Config::load_from_layers(&[cli_layer(&[
            "kernels.vulkan.tune.attn_split.hd_spec=false",
            "kernels.vulkan.tune.kv.inline_decode=true",
        ])]),
    );
    assert!(!cli.tuning.attn_split_hd_spec);
    assert!(cli.tuning.kv_inline_decode);

    for bad in ["attn_split.hd_spec=2", "kv.inline_decode=maybe"] {
        let e = resolve_with(
            &fixture("unknown"),
            &env_cfg(&[("INFR_TUNE", bad)]),
            &[],
            None,
        )
        .unwrap_err();
        assert!(e.contains("true or false"), "{bad}: {e}");
    }
}
