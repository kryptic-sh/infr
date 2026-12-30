use super::*;

/// `gemv.kq_fma` defaults to on only where the driver does not report an accelerated packed int8
/// dot (an RX 580 under RADV), plus built-in rows for integrated Intel Xe1 under Mesa ANV and the
/// NVIDIA MX550. Other devices keep the kernels they were tuned with; `rows = false` restores the
/// dot-fact default, and `INFR_TUNE` sets it either way.
#[test]
fn kq_fma_follows_the_dot_fact() {
    let on = |id: &str| fixture_tuning(id).gemv_kq_fma;
    assert!(on("rx580-gcn-radv"));
    assert!(on("intel-rplu-igpu-anv"));
    assert!(on("mx550-nvidia"));
    assert!(!on("intel-arc-a770-anv"));
    assert!(!on("rx7900xtx-amdwin"));
    assert!(!on("rx7900xtx-radv"));
    assert!(!on("raphael-igpu-amdwin"));
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert!(
        !resolve_fixture("intel-rplu-igpu-anv", &no_rows)
            .tuning
            .gemv_kq_fma
    );
    assert!(!resolve_fixture("mx550-nvidia", &no_rows).tuning.gemv_kq_fma);
    // The dot fact alone decides: matrix units do not turn it on or off.
    let mut f = fixture("rx7900xtx-amdwin");
    f.matrix_units = false;
    assert!(
        !resolve_with(&f, &Config::default(), &[], None)
            .unwrap()
            .tuning
            .gemv_kq_fma
    );
    f.dot_accelerated = false;
    assert!(
        resolve_with(&f, &Config::default(), &[], None)
            .unwrap()
            .tuning
            .gemv_kq_fma
    );
    let r = resolve_fixture(
        "rx7900xtx-amdwin",
        &env_cfg(&[("INFR_TUNE", "gemv.kq_fma=true")]),
    );
    assert!(r.tuning.gemv_kq_fma);
    let r = resolve_fixture(
        "rx580-gcn-radv",
        &env_cfg(&[("INFR_TUNE", "gemv.kq_fma=false")]),
    );
    assert!(!r.tuning.gemv_kq_fma);
}

/// `gemv.kq_warp` is off by default on every device except integrated Intel Xe1 under Mesa ANV and
/// the NVIDIA MX550 (enabled via built-in rows; `rows = false` restores `false` on both), and
/// `gemv.kq_warp_rows` defaults to 2 and admits only 2 or 4.
#[test]
fn kq_warp_defaults_off_and_rows_is_two_or_four() {
    const ON_BY_ROW: &[&str] = &["intel-rplu-igpu-anv", "mx550-nvidia"];
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert_eq!(
            r.tuning.gemv_kq_warp,
            ON_BY_ROW.contains(&id.as_str()),
            "{id}: unexpected gemv.kq_warp default"
        );
        assert_eq!(r.tuning.gemv_kq_warp_rows, 2, "{id}: default rows != 2");
        let nr = resolve_with(&f, &no_rows, table::builtin(), None).unwrap();
        assert!(!nr.tuning.gemv_kq_warp, "{id}: on with rows=false");
        let r = resolve_with(
            &f,
            &env_cfg(&[("INFR_TUNE", "gemv.kq_warp=true,gemv.kq_warp_rows=4")]),
            table::builtin(),
            None,
        )
        .unwrap();
        assert!(r.tuning.gemv_kq_warp, "{id}: INFR_TUNE did not enable it");
        assert_eq!(
            r.tuning.gemv_kq_warp_rows, 4,
            "{id}: INFR_TUNE did not set rows=4"
        );
    }
    let f = fixture("mx550-nvidia");
    for bad in ["1", "3", "8", "0"] {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("gemv.kq_warp_rows={bad}"))]);
        assert!(
            resolve_with(&f, &cfg, table::builtin(), None).is_err(),
            "gemv.kq_warp_rows={bad} should be rejected"
        );
    }
}

/// `gemv.kq_warp_act` is `f32` on every device (no built-in row sets `exp_int8`), takes `f32` or
/// `exp_int8` through `INFR_TUNE`, and refuses any other spelling.
#[test]
fn kq_warp_act_defaults_f32_on_every_device_and_takes_exp_int8_by_override() {
    use crate::kernels::KqWarpAct::{ExpInt8, F32};
    let mut ran = 0;
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert_eq!(r.tuning.gemv_kq_warp_act, F32, "{id}: gemv.kq_warp_act");
        for (spelled, want) in [("f32", F32), ("exp_int8", ExpInt8)] {
            let cfg = env_cfg(&[("INFR_TUNE", &format!("gemv.kq_warp_act={spelled}"))]);
            let r = resolve_with(&f, &cfg, table::builtin(), None).unwrap();
            assert_eq!(r.tuning.gemv_kq_warp_act, want, "{id}: INFR_TUNE {spelled}");
        }
        ran += 1;
    }
    assert!(ran > 0, "no fixture ran");
    let cfg = env_cfg(&[("INFR_TUNE", "gemv.kq_warp_act=f16")]);
    assert!(
        resolve_with(&fixture("mx550-nvidia"), &cfg, table::builtin(), None).is_err(),
        "gemv.kq_warp_act=f16 should be rejected"
    );
}

/// `gemv_f32.mrow` and `gemv_f32.v4` default to `true` on every fixture and take overrides from
/// `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set` (precedence: cli > env > config).
#[test]
fn gemv_f32_mrow_and_v4_default_on_and_take_overrides() {
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert!(r.tuning.gemv_f32_mrow, "{id}");
        assert!(r.tuning.gemv_f32_v4, "{id}");
        let off = resolve_with(
            &f,
            &env_cfg(&[("INFR_TUNE", "gemv_f32.mrow=false,gemv_f32.v4=false")]),
            table::builtin(),
            None,
        )
        .unwrap();
        assert!(!off.tuning.gemv_f32_mrow, "{id}");
        assert!(!off.tuning.gemv_f32_v4, "{id}");
    }
    let facts = fixture("unknown");
    let file = Config::load_from_layers(&[file_layer(
        "[kernels.vulkan.tune]\n\"gemv_f32.mrow\" = false\n\"gemv_f32.v4\" = false\n",
    )]);
    let r = resolve_with(&facts, &file, table::builtin(), None).unwrap();
    assert!(!r.tuning.gemv_f32_mrow);
    assert!(!r.tuning.gemv_f32_v4);
    let cli = Config::load_from_layers(&[
        file_layer("[kernels.vulkan.tune]\n\"gemv_f32.mrow\" = false\n\"gemv_f32.v4\" = false\n"),
        cli_layer(&[
            "kernels.vulkan.tune.gemv_f32.mrow=true",
            "kernels.vulkan.tune.gemv_f32.v4=true",
        ]),
    ]);
    let r = resolve_with(&facts, &cli, table::builtin(), None).unwrap();
    assert!(r.tuning.gemv_f32_mrow);
    assert!(r.tuning.gemv_f32_v4);
}
