use super::*;

/// `mmv_mrow.min_elems`, `mmv_mrow.min_m`, `mmv_mrow.max_out_f`, `mmv_mrow.wide_out_f_max`, and
/// `mmv_mrow.m16_wide_out_f_max` default to `0`, `2`, `65536`, `65536`, `65536` except where
/// built-in rows override them (MX550 explicitly opts out of `m16_wide_out_f_max` to `8192`),
/// honor overrides from `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set` (including `max`), and
/// reject `min_m` values outside `2..=16`.
#[test]
fn mmv_mrow_thresholds_default_and_override() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    const RAPHAEL_WIN: &str = "raphael-igpu-amdwin";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_wide, want_wide_src) = (65536, "default");
        let (want_m16_wide, want_m16_wide_src) = match id.as_str() {
            MX550 => (8192, "device row nvidia-mx550-mrow-wide-out-f"),
            _ => (65536, "default"),
        };
        assert_eq!(
            (
                r.tuning.mmv_mrow_min_elems,
                r.tuning.mmv_mrow_min_m,
                r.tuning.mmv_mrow_max_out_f,
                r.tuning.mmv_mrow_wide_out_f_max,
                r.tuning.mmv_mrow_m16_wide_out_f_max,
            ),
            (0, 2, 65536, want_wide, want_m16_wide),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "mmv_mrow.min_elems"),
            ("0".into(), "default".into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "mmv_mrow.min_m"),
            ("2".into(), "default".into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "mmv_mrow.max_out_f"),
            ("65536".into(), "default".into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "mmv_mrow.wide_out_f_max"),
            (want_wide.to_string(), want_wide_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "mmv_mrow.m16_wide_out_f_max"),
            (want_m16_wide.to_string(), want_m16_wide_src.into()),
            "{id}"
        );
    }

    // Discrete Xe1 under ANV, other NVIDIA GPUs, and every AMD/unknown fixture stay at default.
    for id in [
        "intel-arc-a770-anv",
        "nvidia-rtx2080ti",
        "rx7900xtx-radv",
        "rx9060xt-radv",
        "raphael-igpu-radv",
        "unknown",
    ] {
        let t = fixture_tuning(id);
        assert_eq!(
            (
                t.mmv_mrow_min_elems,
                t.mmv_mrow_min_m,
                t.mmv_mrow_max_out_f,
                t.mmv_mrow_wide_out_f_max,
                t.mmv_mrow_m16_wide_out_f_max,
            ),
            (0, 2, 65536, 65536, 65536),
            "{id}"
        );
    }

    // `rows = false` restores the generic defaults on Xe1, MX550, and Raphael Windows.
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in [IGPU, MX550, RAPHAEL_WIN] {
        let t = resolve_fixture(id, &no_rows).tuning;
        assert_eq!(
            (
                t.mmv_mrow_min_elems,
                t.mmv_mrow_min_m,
                t.mmv_mrow_max_out_f,
                t.mmv_mrow_wide_out_f_max,
                t.mmv_mrow_m16_wide_out_f_max,
            ),
            (0, 2, 65536, 65536, 65536),
            "{id} rows=false"
        );
    }

    let env = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[(
            "INFR_TUNE",
            "mmv_mrow.min_elems=8388608,mmv_mrow.min_m=3,mmv_mrow.max_out_f=max,\
             mmv_mrow.wide_out_f_max=max,mmv_mrow.m16_wide_out_f_max=max",
        )]),
    );
    assert_eq!(
        (
            env.tuning.mmv_mrow_min_elems,
            env.tuning.mmv_mrow_min_m,
            env.tuning.mmv_mrow_max_out_f,
            env.tuning.mmv_mrow_wide_out_f_max,
            env.tuning.mmv_mrow_m16_wide_out_f_max,
        ),
        (8 << 20, 3, usize::MAX, usize::MAX, usize::MAX)
    );
    assert_eq!(value_of(&env, "mmv_mrow.max_out_f").0, "max");
    assert_eq!(value_of(&env, "mmv_mrow.wide_out_f_max").0, "max");
    assert_eq!(value_of(&env, "mmv_mrow.m16_wide_out_f_max").0, "max");

    let file = resolve_fixture(
        IGPU,
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"mmv_mrow.min_elems\" = 1048576\n\
             \"mmv_mrow.min_m\" = 4\n\
             \"mmv_mrow.max_out_f\" = 200000\n\
             \"mmv_mrow.wide_out_f_max\" = 32768\n\
             \"mmv_mrow.m16_wide_out_f_max\" = 16384\n",
        )]),
    );
    assert_eq!(
        (
            file.tuning.mmv_mrow_min_elems,
            file.tuning.mmv_mrow_min_m,
            file.tuning.mmv_mrow_max_out_f,
            file.tuning.mmv_mrow_wide_out_f_max,
            file.tuning.mmv_mrow_m16_wide_out_f_max,
        ),
        (1_048_576, 4, 200_000, 32_768, 16_384)
    );

    let cli = resolve_fixture(
        MX550,
        &Config::load_from_layers(&[cli_layer(&[
            "kernels.vulkan.tune.mmv_mrow.min_elems=8388608",
            "kernels.vulkan.tune.mmv_mrow.min_m=16",
            "kernels.vulkan.tune.mmv_mrow.max_out_f=0",
            "kernels.vulkan.tune.mmv_mrow.wide_out_f_max=0",
            "kernels.vulkan.tune.mmv_mrow.m16_wide_out_f_max=12288",
        ])]),
    );
    assert_eq!(
        (
            cli.tuning.mmv_mrow_min_elems,
            cli.tuning.mmv_mrow_min_m,
            cli.tuning.mmv_mrow_max_out_f,
            cli.tuning.mmv_mrow_wide_out_f_max,
            cli.tuning.mmv_mrow_m16_wide_out_f_max,
        ),
        (8 << 20, 16, 0, 0, 12_288)
    );

    for bad in ["mmv_mrow.min_m=1", "mmv_mrow.min_m=17"] {
        let e = resolve_with(
            &fixture("unknown"),
            &env_cfg(&[("INFR_TUNE", bad)]),
            &[],
            None,
        )
        .unwrap_err();
        assert!(e.contains("out of range"), "{bad}: {e}");
    }
}

/// `mmv_mrow.m1_decode` is on for the discrete Xe1 parts under ANV, off on every other fixture, the
/// integrated Xe1 included, and follows an override either way into what the recorder's selection
/// reads.
#[test]
fn mmv_mrow_m1_decode_is_on_for_a_discrete_xe1_and_takes_an_override() {
    use crate::recorder::MmvO4;
    const DISCRETE: [&str; 2] = ["intel-arc-a750-anv", "intel-arc-a770-anv"];
    for (id, _) in fixtures() {
        let want = DISCRETE.contains(&id.as_str());
        assert_eq!(MmvO4::of(&fixture_tuning(&id)).m1_decode, want, "{id}");
        for (value, want) in [("true", true), ("false", false)] {
            let tune = format!("mmv_mrow.m1_decode={value}");
            let set = fixture_tuning_env(&id, &[("INFR_TUNE", &tune)]);
            assert_eq!(MmvO4::of(&set).m1_decode, want, "{id} {value}");
        }
    }
}

/// The discrete Xe1 row of `mmv_mrow.m1_decode` needs the architecture, Mesa's driver and a
/// discrete part: Intel's own driver, another generation and an integrated Xe1 keep the default.
#[test]
fn mmv_mrow_m1_decode_row_needs_a_discrete_xe1_under_mesa_anv() {
    let base = fixture("intel-arc-a750-anv");
    let resolved = |facts: &DeviceFacts| {
        let r = resolve_with(facts, &Config::default(), table::builtin(), None).unwrap();
        value_of(&r, "mmv_mrow.m1_decode")
    };
    assert_eq!(
        resolved(&base),
        (
            "true".into(),
            "row intel-xe1-discrete-one-row-decode".into()
        )
    );
    for (what, facts) in [
        (
            "Intel's Windows driver",
            DeviceFacts {
                driver: Some("INTEL_PROPRIETARY_WINDOWS".into()),
                ..base.clone()
            },
        ),
        (
            "another generation",
            DeviceFacts {
                arch: "IntelXe2",
                ..base.clone()
            },
        ),
        (
            "an integrated part",
            DeviceFacts {
                integrated: true,
                ..base.clone()
            },
        ),
    ] {
        assert_eq!(
            resolved(&facts),
            ("false".into(), "default".into()),
            "{what}"
        );
    }
}

/// `mmv_mrow.m4` and `mmv_mrow.m16` default to `true` across all 13 fixtures (and under
/// `rows = false`), and honor overrides from `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set`.
#[test]
fn mmv_mrow_m4_and_m16_default_and_override() {
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert!(r.tuning.mmv_mrow_m4, "{id}");
        assert!(r.tuning.mmv_mrow_m16, "{id}");
        assert_eq!(
            value_of(&r, "mmv_mrow.m4"),
            ("true".into(), "default".into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "mmv_mrow.m16"),
            ("true".into(), "default".into()),
            "{id}"
        );
    }

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in ["intel-rplu-igpu-anv", "mx550-nvidia", "rx7900xtx-radv"] {
        let t = resolve_fixture(id, &no_rows).tuning;
        assert!(t.mmv_mrow_m4 && t.mmv_mrow_m16, "{id} rows=false");
    }

    let env = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "mmv_mrow.m4=false,mmv_mrow.m16=false")]),
    );
    assert!(!env.tuning.mmv_mrow_m4);
    assert!(!env.tuning.mmv_mrow_m16);
    assert_eq!(value_of(&env, "mmv_mrow.m4").0, "false");
    assert_eq!(value_of(&env, "mmv_mrow.m16").0, "false");

    let file = resolve_fixture(
        "unknown",
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"mmv_mrow.m4\" = false\n\
             \"mmv_mrow.m16\" = false\n",
        )]),
    );
    assert!(!file.tuning.mmv_mrow_m4);
    assert!(!file.tuning.mmv_mrow_m16);

    let cli = resolve_fixture(
        "unknown",
        &Config::load_from_layers(&[
            file_layer(
                "[kernels.vulkan.tune]\n\
                 \"mmv_mrow.m4\" = false\n\
                 \"mmv_mrow.m16\" = false\n",
            ),
            cli_layer(&[
                "kernels.vulkan.tune.mmv_mrow.m4=true",
                "kernels.vulkan.tune.mmv_mrow.m16=true",
            ]),
        ]),
    );
    assert!(cli.tuning.mmv_mrow_m4);
    assert!(cli.tuning.mmv_mrow_m16);
}
