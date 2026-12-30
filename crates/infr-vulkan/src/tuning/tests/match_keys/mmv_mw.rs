use super::*;

/// `mmv_mw.min_elems` defaults to `0` on every fixture, stays `0` under `rows = false`, and honors
/// overrides from `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set` (including `0`, `2097152`, and
/// `max`).
#[test]
fn mmv_mw_min_elems_default_and_override() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert_eq!(r.tuning.mmv_mw_min_elems, 0, "{id}");
        assert_eq!(
            value_of(&r, "mmv_mw.min_elems"),
            ("0".into(), "default".into()),
            "{id}"
        );
    }

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in [IGPU, MX550] {
        assert_eq!(
            resolve_fixture(id, &no_rows).tuning.mmv_mw_min_elems,
            0,
            "{id} rows=false"
        );
    }

    let env_floor = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "mmv_mw.min_elems=2097152")]),
    );
    assert_eq!(env_floor.tuning.mmv_mw_min_elems, 2 << 20);
    assert_eq!(value_of(&env_floor, "mmv_mw.min_elems").0, "2097152");

    let env_max = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "mmv_mw.min_elems=max")]),
    );
    assert_eq!(env_max.tuning.mmv_mw_min_elems, usize::MAX);
    assert_eq!(value_of(&env_max, "mmv_mw.min_elems").0, "max");

    let file = resolve_fixture(
        IGPU,
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"mmv_mw.min_elems\" = 1048576\n",
        )]),
    );
    assert_eq!(file.tuning.mmv_mw_min_elems, 1_048_576);

    let cli = resolve_fixture(
        MX550,
        &Config::load_from_layers(&[cli_layer(&["kernels.vulkan.tune.mmv_mw.min_elems=2097152"])]),
    );
    assert_eq!(cli.tuning.mmv_mw_min_elems, 2 << 20);
}

/// `mmv_mw.q2_warp` defaults to `off` on every fixture except discrete RDNA3 under Mesa RADV
/// (`radv-rdna3-mmv-q2-warp` -> `nr2`), integrated Intel Xe1 under Mesa ANV
/// (`intel-xe-lp-anv-integrated-mmv-q2-warp` -> `nr2`), and the NVIDIA MX550
/// (`nvidia-mx550-mmv-q2-warp` -> `k16_nr1`), restores `off` under `rows = false`, honors
/// overrides across `off`, `nr2`, `k16_nr1`, and `k16_nr2` (from `INFR_TUNE`,
/// `[kernels.vulkan.tune]`, and `--set`), and rejects invalid spellings.
#[test]
fn mmv_mw_q2_warp_defaults_overrides_and_validation() {
    use crate::kernels::Q2WarpMode::{K16Nr1, K16Nr2, Nr2, Off};
    const XTX: &str = "rx7900xtx-radv";
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_mode, want_val, want_src) = match id.as_str() {
            XTX => (Nr2, "nr2", "row radv-rdna3-mmv-q2-warp"),
            IGPU => (Nr2, "nr2", "row intel-xe-lp-anv-integrated-mmv-q2-warp"),
            MX550 => (K16Nr1, "k16_nr1", "device row nvidia-mx550-mmv-q2-warp"),
            _ => (Off, "off", "default"),
        };
        assert_eq!(r.tuning.mmv_q2_warp, want_mode, "{id}");
        assert_eq!(
            value_of(&r, "mmv_mw.q2_warp"),
            (want_val.into(), want_src.into()),
            "{id}"
        );
    }
    // Untested discrete Intel/NVIDIA parts keep `off`.
    assert_eq!(fixture_tuning("intel-arc-a770-anv").mmv_q2_warp, Off);
    assert_eq!(fixture_tuning("nvidia-rtx2080ti").mmv_q2_warp, Off);
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert_eq!(resolve_fixture(XTX, &no_rows).tuning.mmv_q2_warp, Off);
    assert_eq!(resolve_fixture(IGPU, &no_rows).tuning.mmv_q2_warp, Off);
    assert_eq!(resolve_fixture(MX550, &no_rows).tuning.mmv_q2_warp, Off);
    assert_eq!(
        resolve_fixture(XTX, &env_cfg(&[("INFR_TUNE", "mmv_mw.q2_warp=off")]))
            .tuning
            .mmv_q2_warp,
        Off
    );
    assert_eq!(
        resolve_fixture(IGPU, &env_cfg(&[("INFR_TUNE", "mmv_mw.q2_warp=off")]))
            .tuning
            .mmv_q2_warp,
        Off
    );
    assert_eq!(
        resolve_fixture(MX550, &env_cfg(&[("INFR_TUNE", "mmv_mw.q2_warp=off")]))
            .tuning
            .mmv_q2_warp,
        Off
    );
    for (word, want) in [
        ("off", Off),
        ("nr2", Nr2),
        ("k16_nr1", K16Nr1),
        ("k16_nr2", K16Nr2),
    ] {
        let r = resolve_fixture(
            "unknown",
            &env_cfg(&[("INFR_TUNE", &format!("mmv_mw.q2_warp={word}"))]),
        );
        assert_eq!(r.tuning.mmv_q2_warp, want, "{word}");
        assert_eq!(value_of(&r, "mmv_mw.q2_warp").0, word);
    }
    let file = resolve_fixture(
        IGPU,
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"mmv_mw.q2_warp\" = \"k16_nr1\"\n",
        )]),
    );
    assert_eq!(file.tuning.mmv_q2_warp, K16Nr1);
    let cli = resolve_fixture(
        MX550,
        &Config::load_from_layers(&[cli_layer(&["kernels.vulkan.tune.mmv_mw.q2_warp=k16_nr2"])]),
    );
    assert_eq!(cli.tuning.mmv_q2_warp, K16Nr2);
    let f = fixtures()
        .into_iter()
        .find(|(id, _)| id == "unknown")
        .unwrap()
        .1;
    let err = resolve_with(
        &f,
        &env_cfg(&[("INFR_TUNE", "mmv_mw.q2_warp=nr4")]),
        table::builtin(),
        None,
    )
    .unwrap_err()
    .to_string();
    assert!(
        err.contains("mmv_mw.q2_warp"),
        "expected invalid mmv_mw.q2_warp error, got: {err}"
    );
}
