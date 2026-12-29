use super::*;

/// `attn_mrows.{enabled,min_rows,min_kv}` default to `(true, 12, 8192)` on every fixture except
/// integrated and discrete Intel Xe1 under Mesa ANV (`(true, 2, 2048)`), integrated AMD RDNA2
/// under `AMD_PROPRIETARY` (`(true, 4, 2048)`), and the NVIDIA MX550 (`(true, 2, 1024)`), restore
/// generic defaults under `rows = false`, honor overrides from `INFR_TUNE`,
/// `[kernels.vulkan.tune]`, and `--set`, and reject out-of-range `attn_mrows.min_rows` outside
/// `2..=64`.
#[test]
fn attn_mrows_thresholds_default_and_override() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const A750: &str = "intel-arc-a750-anv";
    const A770: &str = "intel-arc-a770-anv";
    const MX550: &str = "mx550-nvidia";
    const RAPHAEL_WIN: &str = "raphael-igpu-amdwin";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_rows, want_kv, want_src) = match id.as_str() {
            IGPU => (2, 2048, "row intel-xe-lp-anv-integrated-attn-depth-short"),
            A750 | A770 => (2, 2048, "row intel-xe1-discrete-attn-mrows"),
            RAPHAEL_WIN => (
                4,
                2048,
                "row amd-proprietary-rdna2-integrated-attn-depth-short",
            ),
            MX550 => (2, 1024, "device row nvidia-mx550-attn-depth-short"),
            _ => (12, 8192, "default"),
        };
        assert_eq!(
            (
                r.tuning.attn_mrows_mode,
                r.tuning.attn_mrows_min_rows,
                r.tuning.attn_mrows_min_kv,
            ),
            (super::AttnMrowsMode::Auto, want_rows, want_kv),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_mrows.mode"),
            ("auto".into(), "default".into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_mrows.min_rows"),
            (want_rows.to_string(), want_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_mrows.min_kv"),
            (want_kv.to_string(), want_src.into()),
            "{id}"
        );
    }

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in [IGPU, A750, A770, MX550, RAPHAEL_WIN] {
        let t = resolve_fixture(id, &no_rows).tuning;
        assert_eq!(
            (
                t.attn_mrows_mode,
                t.attn_mrows_min_rows,
                t.attn_mrows_min_kv,
            ),
            (super::AttnMrowsMode::Auto, 12, 8192),
            "{id} rows=false"
        );
    }

    let env = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[(
            "INFR_TUNE",
            "attn_mrows.mode=off,attn_mrows.min_rows=2,attn_mrows.min_kv=max",
        )]),
    );
    assert_eq!(
        (
            env.tuning.attn_mrows_mode,
            env.tuning.attn_mrows_min_rows,
            env.tuning.attn_mrows_min_kv,
        ),
        (super::AttnMrowsMode::Off, 2, usize::MAX)
    );
    assert_eq!(value_of(&env, "attn_mrows.mode").0, "off");
    assert_eq!(value_of(&env, "attn_mrows.min_rows").0, "2");
    assert_eq!(value_of(&env, "attn_mrows.min_kv").0, "max");

    let file = resolve_fixture(
        IGPU,
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"attn_mrows.mode\" = \"force\"\n\
             \"attn_mrows.min_rows\" = 4\n\
             \"attn_mrows.min_kv\" = 4096\n",
        )]),
    );
    assert_eq!(
        (
            file.tuning.attn_mrows_mode,
            file.tuning.attn_mrows_min_rows,
            file.tuning.attn_mrows_min_kv,
        ),
        (super::AttnMrowsMode::Force, 4, 4096)
    );

    let cli = resolve_fixture(
        MX550,
        &Config::load_from_layers(&[cli_layer(&[
            "kernels.vulkan.tune.attn_mrows.mode=off",
            "kernels.vulkan.tune.attn_mrows.min_rows=64",
            "kernels.vulkan.tune.attn_mrows.min_kv=0",
        ])]),
    );
    assert_eq!(
        (
            cli.tuning.attn_mrows_mode,
            cli.tuning.attn_mrows_min_rows,
            cli.tuning.attn_mrows_min_kv,
        ),
        (super::AttnMrowsMode::Off, 64, 0)
    );

    for bad in ["attn_mrows.min_rows=1", "attn_mrows.min_rows=65"] {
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
