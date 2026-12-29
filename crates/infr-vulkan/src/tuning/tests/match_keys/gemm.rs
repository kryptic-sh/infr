use super::*;

/// `linear.lineup` and `gemm.kq_fma` follow `dot_accelerated`:
/// - class (a)/(b) (`!dot_accelerated`, e.g. `rx580-gcn-radv`, `unknown`, with or without matrix
///   units) default to `linear.lineup = float`, `gemm.kq_fma = true`, and `gemv.kq_fma = true`;
/// - class (c) (`dot_accelerated = true`, e.g. RDNA3/4, Xe1, MX550, RTX 2080 Ti) default to
///   `linear.lineup = auto` and `gemm.kq_fma = false`, keeping their shipped defaults unchanged;
/// - explicit overrides (`linear.lineup`, `gemm.kq_fma`, `gemv.kq_fma`) win cleanly, and setting
///   `linear.lineup = float|int8` propagates to `gemm.kq_fma` and `gemv.kq_fma` unless those are
///   set individually.
#[test]
fn kq_fma_gemm_and_lineup_follow_dot_accelerated_and_overrides() {
    use crate::tuning::LinearLineup::{Auto, Float, Int8};

    let all = fixtures();
    assert!(
        all.iter().any(|(_, f)| !f.dot_accelerated),
        "no fixture without an accelerated dot"
    );
    assert!(
        all.iter().any(|(_, f)| f.dot_accelerated),
        "no fixture with an accelerated dot"
    );
    for (id, f) in &all {
        let r = resolve_with(f, &Config::default(), table::builtin(), None).unwrap();
        let want_lineup = if f.dot_accelerated { Auto } else { Float };
        assert_eq!(r.tuning.linear_lineup, want_lineup, "{id}: linear.lineup");
        assert_eq!(
            r.tuning.gemm_kq_fma, !f.dot_accelerated,
            "{id}: gemm.kq_fma"
        );
        if !f.dot_accelerated {
            assert!(r.tuning.gemv_kq_fma, "{id}: gemv.kq_fma");
        }

        // Explicit `gemm.kq_fma` override wins either way.
        let r_on = resolve_with(
            f,
            &env_cfg(&[("INFR_TUNE", "gemm.kq_fma=true")]),
            table::builtin(),
            None,
        )
        .unwrap();
        assert!(r_on.tuning.gemm_kq_fma, "{id}: INFR_TUNE gemm.kq_fma=true");
        let r_off = resolve_with(
            f,
            &env_cfg(&[("INFR_TUNE", "gemm.kq_fma=false")]),
            table::builtin(),
            None,
        )
        .unwrap();
        assert!(
            !r_off.tuning.gemm_kq_fma,
            "{id}: INFR_TUNE gemm.kq_fma=false"
        );
    }

    // Class (b) with matrix units (hypothetical f16 coopmat + unaccelerated int8 dot) still
    // defaults to the float lineup because `dot_accelerated` is false.
    let mut b_coopmat = fixture("rx580-gcn-radv");
    b_coopmat.wave64 = false;
    b_coopmat.subgroup_min = 32;
    b_coopmat.subgroup_max = 32;
    b_coopmat.matrix_units = true;
    let r_b = resolve_with(&b_coopmat, &Config::default(), table::builtin(), None).unwrap();
    assert_eq!(r_b.tuning.linear_lineup, Float);
    assert!(r_b.tuning.gemm_kq_fma);
    assert!(r_b.tuning.gemv_kq_fma);

    // Explicit `linear.lineup=float` on class (c) propagates to `gemm.kq_fma` and `gemv.kq_fma`.
    let r_c_float = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "linear.lineup=float")]),
    );
    assert_eq!(r_c_float.tuning.linear_lineup, Float);
    assert!(r_c_float.tuning.gemm_kq_fma);
    assert!(r_c_float.tuning.gemv_kq_fma);
    assert_eq!(
        value_of(&r_c_float, "gemm.kq_fma"),
        (
            "true".into(),
            "follows linear.lineup: env INFR_TUNE (linear.lineup)".into()
        )
    );

    // Individual `gemm.kq_fma=false` beats the `linear.lineup=float` follow.
    let r_c_mixed = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "linear.lineup=float,gemm.kq_fma=false")]),
    );
    assert_eq!(r_c_mixed.tuning.linear_lineup, Float);
    assert!(!r_c_mixed.tuning.gemm_kq_fma);
    assert!(r_c_mixed.tuning.gemv_kq_fma);

    // Explicit `linear.lineup=int8` on class (a)/(b) turns `gemm.kq_fma` and `gemv.kq_fma` off.
    let r_b_int8 = resolve_fixture(
        "rx580-gcn-radv",
        &env_cfg(&[("INFR_TUNE", "linear.lineup=int8")]),
    );
    assert_eq!(r_b_int8.tuning.linear_lineup, Int8);
    assert!(!r_b_int8.tuning.gemm_kq_fma);
    assert!(!r_b_int8.tuning.gemv_kq_fma);

    // Unknown spelling is rejected.
    let bad = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[("INFR_TUNE", "linear.lineup=hybrid")]),
        table::builtin(),
        None,
    );
    assert!(bad.is_err(), "unknown linear.lineup value must fail");
}

/// `gemm.dp4a_kq` is on on every fixture but the ones its table rows name: integrated Intel Xe1,
/// discrete Intel Xe1 under Mesa ANV, and the MX550. `INFR_TUNE` turns it off. The user's setting
/// wins over a table row either way, from `--set`, a config file's
/// `[kernels.vulkan.tune]` table or `INFR_TUNE`: `true` turns back on what a row turned
/// off, `false` turns off what the default left on.
#[test]
fn dp4a_kq_gemm_is_on_unless_turned_off() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    const DISCRETE: [&str; 2] = ["intel-arc-a750-anv", "intel-arc-a770-anv"];
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert_eq!(
            r.tuning.gemm_dp4a_kq,
            id != IGPU && id != MX550 && !DISCRETE.contains(&id.as_str()),
            "{id}"
        );
        let cfg = env_cfg(&[("INFR_TUNE", "gemm.dp4a_kq=false")]);
        let r = resolve_with(&f, &cfg, table::builtin(), None).unwrap();
        assert!(
            !r.tuning.gemm_dp4a_kq,
            "{id}: INFR_TUNE did not turn it off"
        );
    }
    assert_eq!(
        value_of(&resolve_fixture(IGPU, &Config::default()), "gemm.dp4a_kq"),
        (
            "false".into(),
            "row intel-xe-lp-anv-integrated-no-dp4a-kq".into()
        )
    );
    assert_eq!(
        value_of(&resolve_fixture(MX550, &Config::default()), "gemm.dp4a_kq"),
        ("false".into(), "device row nvidia-mx550-no-dp4a-kq".into())
    );
    // The discrete Xe1 parts under the same driver get the discrete row; other NVIDIA cards keep
    // it.
    for id in DISCRETE {
        assert_eq!(
            value_of(&resolve_fixture(id, &Config::default()), "gemm.dp4a_kq"),
            ("false".into(), "row intel-xe1-discrete-no-dp4a-kq".into()),
            "{id}"
        );
    }
    assert!(fixture_tuning("nvidia-rtx2080ti").gemm_dp4a_kq);
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert!(resolve_fixture(IGPU, &no_rows).tuning.gemm_dp4a_kq);
    assert!(resolve_fixture(MX550, &no_rows).tuning.gemm_dp4a_kq);
    for id in DISCRETE {
        assert!(resolve_fixture(id, &no_rows).tuning.gemm_dp4a_kq, "{id}");
    }
    let facts = fixture(IGPU);
    let off_row = rows(
        r#"
[[row]]
id = "dp4a-kq-off"
match = { vendor = "intel" }
params = { "gemm.dp4a_kq" = false }
"#,
    );
    let resolve = |cfg: &Config| resolve_with(&facts, cfg, &off_row, None).unwrap();
    let (v, src) = value_of(&resolve(&Config::default()), "gemm.dp4a_kq");
    assert_eq!((v.as_str(), src.as_str()), ("false", "row dp4a-kq-off"));
    for (sets, want) in [
        (&["kernels.vulkan.tune.gemm.dp4a_kq=true"][..], true),
        (&["kernels.vulkan.tune.gemm.dp4a_kq=false"], false),
    ] {
        let r = resolve(&Config::load_from_layers(&[cli_layer(sets)]));
        assert_eq!(r.tuning.gemm_dp4a_kq, want, "{sets:?} over the row");
        let r = resolve_with(
            &facts,
            &Config::load_from_layers(&[cli_layer(sets)]),
            &[],
            None,
        )
        .unwrap();
        assert_eq!(r.tuning.gemm_dp4a_kq, want, "{sets:?} over the default");
    }
    // A config file's tuning table, and the environment's, reach it too.
    let file = Config::load_from_layers(&[file_layer(
        "[kernels.vulkan.tune]\n\"gemm.dp4a_kq\" = true\n",
    )]);
    assert!(resolve(&file).tuning.gemm_dp4a_kq);
    let env = env_cfg(&[("INFR_TUNE", "gemm.dp4a_kq=true")]);
    assert!(resolve(&env).tuning.gemm_dp4a_kq);
}

/// The three default-on per-route int8 switches — `gemm.mmq`, `mmv_mrow.enabled`, and
/// `moe.int8_experts` — default to on on every fixture, while `mmv_decode.enabled` defaults to
/// off (folded from `kernels.vulkan.mmv_decode`). Each toggles its own route alone: `INFR_TUNE`,
/// a config file's `[kernels.vulkan.tune]` table, and `--set` all reach it, and a higher layer
/// flips it back.
#[test]
fn int8_route_switches_default_on_and_take_overrides() {
    const ON_KEYS: [&str; 3] = ["gemm.mmq", "mmv_mrow.enabled", "moe.int8_experts"];
    let value = |t: &Tuning, key: &str| (families::find(key).expect("a parameter").get)(t, None);
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        for key in ON_KEYS {
            assert_eq!(value(&r.tuning, key), Value::Bool(true), "{id}: {key}");
        }
        assert_eq!(
            value(&r.tuning, "mmv_decode.enabled"),
            Value::Bool(false),
            "{id}: mmv_decode.enabled"
        );
        for key in ON_KEYS {
            let off = format!("{key}=false");
            let r = resolve_with(
                &f,
                &env_cfg(&[("INFR_TUNE", off.as_str())]),
                table::builtin(),
                None,
            )
            .unwrap();
            assert_eq!(value(&r.tuning, key), Value::Bool(false), "{id}: {key}");
            // The others stay at their defaults: each switch is its own route's.
            for other in ON_KEYS.into_iter().filter(|&o| o != key) {
                assert_eq!(
                    value(&r.tuning, other),
                    Value::Bool(true),
                    "{id}: {other} beside {key}=false"
                );
            }
            assert_eq!(
                value(&r.tuning, "mmv_decode.enabled"),
                Value::Bool(false),
                "{id}: mmv_decode.enabled beside {key}=false"
            );
        }
        let r = resolve_with(
            &f,
            &env_cfg(&[("INFR_TUNE", "mmv_decode.enabled=true")]),
            table::builtin(),
            None,
        )
        .unwrap();
        assert_eq!(value(&r.tuning, "mmv_decode.enabled"), Value::Bool(true));
        for other in ON_KEYS {
            assert_eq!(
                value(&r.tuning, other),
                Value::Bool(true),
                "{id}: {other} beside mmv_decode.enabled=true"
            );
        }
    }
    // The layers report where a value came from, and the command line wins over the file.
    let facts = fixture("unknown");
    let off =
        Config::load_from_layers(&[file_layer("[kernels.vulkan.tune]\n\"gemm.mmq\" = false\n")]);
    let r = resolve_with(&facts, &off, table::builtin(), None).unwrap();
    assert_eq!(value(&r.tuning, "gemm.mmq"), Value::Bool(false));
    assert_eq!(
        value_of(&r, "gemm.mmq"),
        ("false".into(), "config kernels.vulkan.tune.gemm.mmq".into())
    );
    let back = Config::load_from_layers(&[
        file_layer("[kernels.vulkan.tune]\n\"gemm.mmq\" = false\n"),
        cli_layer(&["kernels.vulkan.tune.gemm.mmq=true"]),
    ]);
    let r = resolve_with(&facts, &back, table::builtin(), None).unwrap();
    assert_eq!(value(&r.tuning, "gemm.mmq"), Value::Bool(true));
    let decode_on = Config::load_from_layers(&[file_layer(
        "[kernels.vulkan.tune]\n\"mmv_decode.enabled\" = true\n",
    )]);
    let r = resolve_with(&facts, &decode_on, table::builtin(), None).unwrap();
    assert_eq!(value(&r.tuning, "mmv_decode.enabled"), Value::Bool(true));
    let decode_back = Config::load_from_layers(&[
        file_layer("[kernels.vulkan.tune]\n\"mmv_decode.enabled\" = true\n"),
        cli_layer(&["kernels.vulkan.tune.mmv_decode.enabled=false"]),
    ]);
    let r = resolve_with(&facts, &decode_back, table::builtin(), None).unwrap();
    assert_eq!(value(&r.tuning, "mmv_decode.enabled"), Value::Bool(false));
}

/// `mmv_decode.min_elems` defaults to 48 Mi (`50_331_648`) on every fixture and accepts overrides
/// from `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set` (including `0` and `max`).
#[test]
fn mmv_decode_min_elems_defaults_to_48mi_and_takes_overrides() {
    const DEFAULT_ELEMS: usize = 48 << 20;
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert_eq!(r.tuning.mmv_decode_min_elems, DEFAULT_ELEMS, "{id}");
        assert_eq!(
            value_of(&r, "mmv_decode.min_elems"),
            (DEFAULT_ELEMS.to_string(), "default".into()),
            "{id}"
        );
        let zero = resolve_with(
            &f,
            &env_cfg(&[("INFR_TUNE", "mmv_decode.min_elems=0")]),
            table::builtin(),
            None,
        )
        .unwrap();
        assert_eq!(zero.tuning.mmv_decode_min_elems, 0, "{id}");
    }
    let facts = fixture("unknown");
    let cfg = Config::load_from_layers(&[
        file_layer("[kernels.vulkan.tune]\n\"mmv_decode.min_elems\" = 8388608\n"),
        cli_layer(&["kernels.vulkan.tune.mmv_decode.min_elems=1048576"]),
    ]);
    let r = resolve_with(&facts, &cfg, table::builtin(), None).unwrap();
    assert_eq!(r.tuning.mmv_decode_min_elems, 1_048_576);
    let max = resolve_with(
        &facts,
        &env_cfg(&[("INFR_TUNE", "mmv_decode.min_elems=max")]),
        table::builtin(),
        None,
    )
    .unwrap();
    assert_eq!(max.tuning.mmv_decode_min_elems, usize::MAX);
    assert!(
        resolve_with(
            &facts,
            &env_cfg(&[("INFR_TUNE", "mmv_decode.min_elems=nope")]),
            table::builtin(),
            None,
        )
        .is_err()
    );
}

/// `MMQ_DTYPES` covers the exact set of formats in `infr_core::tensor::MOE_MMQ_DTYPES` with no
/// duplicates or omissions.
#[test]
fn mmq_dtypes_matches_moe_mmq_dtypes_set() {
    use std::collections::HashSet;

    let mmq: Vec<_> = super::MMQ_DTYPES.iter().map(|&(_, d)| d).collect();
    let mmq_set: HashSet<_> = mmq.iter().copied().collect();
    assert_eq!(
        mmq.len(),
        mmq_set.len(),
        "duplicate DType in tuning::MMQ_DTYPES"
    );
    let names: HashSet<_> = super::MMQ_DTYPES.iter().map(|&(n, _)| n).collect();
    assert_eq!(
        super::MMQ_DTYPES.len(),
        names.len(),
        "duplicate qualifier name in tuning::MMQ_DTYPES"
    );
    let moe_set: HashSet<_> = infr_core::tensor::MOE_MMQ_DTYPES.iter().copied().collect();
    assert_eq!(
        mmq_set, moe_set,
        "tuning::MMQ_DTYPES must match infr_core::tensor::MOE_MMQ_DTYPES exactly"
    );
}

/// `gemm.mmq_lo` is qualified by [`super::MMQ_DTYPES`] and is on only on the classes its table
/// rows name, integrated Xe1 (Xe-LP and Xe-LPG) under ANV — where one int8 code per activation
/// failed gemma-3's tolerance rows — except `@q2_0` and `@pq2_0`, which
/// `intel-xe-lp-anv-integrated-mmq-lo-q2-off` turns back off; and the discrete Xe1 parts under
/// the same driver via `intel-xe1-discrete-gemm-mmq-lo`, which turns on the other 16 formats and
/// leaves `@q2_0` and `@pq2_0` off because both pass their gates on one code there and two codes
/// cost speed. Every other fixture keeps one code for all 18 formats, the RX 7900 XTX included:
/// it fails gemma-3 on one code only with its cooperative matrices turned off
/// (docs/backlog/gemma3-dp4a-int8-left.md). `rows = false` and `INFR_TUNE` (qualified or
/// unqualified) override it cleanly.
#[test]
fn mmq_lo_is_on_only_on_the_class_its_row_names() {
    use infr_core::DType;

    const IGPU: &str = "intel-rplu-igpu-anv";
    const DISCRETE: [&str; 2] = ["intel-arc-a750-anv", "intel-arc-a770-anv"];
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        for &(q, dt) in super::MMQ_DTYPES {
            let want = (id == IGPU || DISCRETE.contains(&id.as_str()))
                && !matches!(dt, DType::Q2_0 | DType::Pq2_0);
            assert_eq!(r.tuning.gemm_mmq_lo(dt), want, "{id} {q}");
        }
        // A format outside MMQ_DTYPES always returns false.
        assert!(!r.tuning.gemm_mmq_lo(DType::F16), "{id} F16");
    }

    let igpu = resolve_fixture(IGPU, &Config::default());
    for &(q, dt) in super::MMQ_DTYPES {
        let expected = if matches!(dt, DType::Q2_0 | DType::Pq2_0) {
            (
                "false".into(),
                "row intel-xe-lp-anv-integrated-mmq-lo-q2-off".into(),
            )
        } else {
            (
                "true".into(),
                "row intel-xe-lp-anv-integrated-mmq-lo".into(),
            )
        };
        assert_eq!(
            value_of(&igpu, &format!("gemm.mmq_lo@{q}")),
            expected,
            "igpu {q}"
        );
    }

    // The discrete Xe1 parts get two codes on the 16 formats from the discrete row; its
    // explicit `@q2_0`/`@pq2_0` false keeps those two Bonsai formats off because both pass
    // their gates on one code here and two codes cost speed.
    for id in DISCRETE {
        let arc = resolve_fixture(id, &Config::default());
        for &(q, dt) in super::MMQ_DTYPES {
            let want = !matches!(dt, DType::Q2_0 | DType::Pq2_0);
            let src = "row intel-xe1-discrete-gemm-mmq-lo";
            assert_eq!(
                value_of(&arc, &format!("gemm.mmq_lo@{q}")),
                (want.to_string(), src.into()),
                "{id} {q}"
            );
        }
    }

    // `rows = false` drops the rows on both Xe1 classes.
    let mut cfg = Config::default();
    cfg.kernels.vulkan.tuning.rows = false;
    for id in [IGPU, DISCRETE[0], DISCRETE[1]] {
        let no_rows = resolve_fixture(id, &cfg);
        for &(_, dt) in super::MMQ_DTYPES {
            assert!(!no_rows.tuning.gemm_mmq_lo(dt), "{id} no_rows {dt:?}");
        }
    }

    // Unqualified `gemm.mmq_lo=false` disables all 18 formats on Xe1.
    for id in [IGPU, DISCRETE[0]] {
        let all_off = resolve_fixture(id, &env_cfg(&[("INFR_TUNE", "gemm.mmq_lo=false")]));
        for &(_, dt) in super::MMQ_DTYPES {
            assert!(!all_off.tuning.gemm_mmq_lo(dt), "{id} all_off {dt:?}");
        }
    }

    // Unqualified `gemm.mmq_lo=true` enables all 18 formats (including q2_0/pq2_0 on Xe1 and on a
    // discrete card).
    for id in [IGPU, DISCRETE[0], DISCRETE[1]] {
        let all_on = resolve_fixture(id, &env_cfg(&[("INFR_TUNE", "gemm.mmq_lo=true")]));
        for &(_, dt) in super::MMQ_DTYPES {
            assert!(all_on.tuning.gemm_mmq_lo(dt), "{id} all_on {dt:?}");
        }
    }

    // Qualified `gemm.mmq_lo@q2_0=true` re-enables only `q2_0` on Xe1, leaving `pq2_0` off and the
    // other 16 formats on.
    let q2_on = resolve_fixture(IGPU, &env_cfg(&[("INFR_TUNE", "gemm.mmq_lo@q2_0=true")]));
    for &(_, dt) in super::MMQ_DTYPES {
        let want = dt != DType::Pq2_0;
        assert_eq!(q2_on.tuning.gemm_mmq_lo(dt), want, "q2_on {dt:?}");
    }
    assert_eq!(
        value_of(&q2_on, "gemm.mmq_lo@q2_0"),
        ("true".into(), "env INFR_TUNE (gemm.mmq_lo@q2_0)".into())
    );
    assert_eq!(
        value_of(&q2_on, "gemm.mmq_lo@pq2_0"),
        (
            "false".into(),
            "row intel-xe-lp-anv-integrated-mmq-lo-q2-off".into()
        )
    );

    // An unknown qualifier (outside `MMQ_DTYPES`) is rejected by `families::lookup`.
    let bad = resolve_with(
        &fixture(IGPU),
        &env_cfg(&[("INFR_TUNE", "gemm.mmq_lo@f16=true")]),
        table::builtin(),
        None,
    )
    .expect_err("gemm.mmq_lo@f16 must be rejected");
    assert!(
        bad.contains("gemm.mmq_lo") && bad.contains("has no qualifier `@f16`"),
        "unexpected error for gemm.mmq_lo@f16: {bad}"
    );
}

/// `device.i8_dot` is deleted: `kernels.vulkan.i8_dot` is the one
/// int8-dot switch, a config capability mask like `kernels.vulkan.coopmat` and `.f16`, and the
/// old tuning name is kept as no alias, deprecated path or fallback. The resolver must refuse it
/// exactly as it refuses any unknown key, from the environment, a config file's tuning table and
/// `--set` alike, and no parameter, built-in row or resolved report may carry it.
#[test]
fn the_removed_device_i8_dot_name_is_not_read() {
    let facts = fixture("rx7900xtx-amdwin");
    let refusals = [
        ("INFR_TUNE", env_cfg(&[("INFR_TUNE", "device.i8_dot=true")])),
        (
            "config file",
            Config::load_from_layers(&[file_layer(
                "[kernels.vulkan.tune]\n\"device.i8_dot\" = false\n",
            )]),
        ),
        (
            "--set",
            Config::load_from_layers(&[cli_layer(&["kernels.vulkan.tune.device.i8_dot=true"])]),
        ),
    ];
    for (from, cfg) in refusals {
        let e = resolve_with(&facts, &cfg, table::builtin(), None)
            .expect_err("the removed name must not resolve");
        assert!(
            e.contains("device.i8_dot") && e.contains("not a tuning parameter"),
            "{from}: {e}"
        );
    }
    assert!(
        families::find("device.i8_dot").is_none(),
        "`device.i8_dot` is a tuning parameter again"
    );
    for row in table::builtin() {
        assert!(
            !row.params
                .iter()
                .any(|(k, _)| k.starts_with("device.i8_dot")),
            "row {} names the removed parameter",
            row.id
        );
    }
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert!(
            !r.report.params.iter().any(|p| p.key.contains("i8_dot")),
            "{id}: the report carries an int8-dot parameter"
        );
    }
}

/// `gemm.mmq_wide` defaults to `off` (`gemm.mmq_wide_min_m` = `65`) everywhere except on
/// Intel Xe1 under Mesa ANV (`intel-xe-lp-anv-integrated-gemm-mmq-wide` and
/// `intel-xe1-discrete-gemm-mmq-wide`), integrated AMD RDNA2 under AMD Windows
/// (`amd-proprietary-rdna2-integrated-mmq-wide`), and the NVIDIA MX550
/// (`nvidia-mx550-gemm-mmq-wide`), where verified rows set `128x64`, and discrete Intel Xe1
/// under Mesa ANV (`intel-xe1-discrete-gemm-mmq-wide-min-m`), which raises `gemm.mmq_wide_min_m`
/// to `321`. Both honor `rows = false` and `INFR_TUNE` overrides across all valid values (`off`,
/// `128x64`, `128x128`) and reject invalid spellings or zero `min_m`.
#[test]
fn mmq_wide_defaults_overrides_and_validation() {
    use crate::kernels::MmqWideTile::{Off, Tile128x64, Tile128x128};
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    const RAPHAEL_WIN: &str = "raphael-igpu-amdwin";
    const DISCRETE: [&str; 2] = ["intel-arc-a750-anv", "intel-arc-a770-anv"];
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_tile, want_val, want_src) = if DISCRETE.contains(&id.as_str()) {
            (Tile128x64, "128x64", "row intel-xe1-discrete-gemm-mmq-wide")
        } else {
            match id.as_str() {
                IGPU => (
                    Tile128x64,
                    "128x64",
                    "row intel-xe-lp-anv-integrated-gemm-mmq-wide",
                ),
                MX550 => (
                    Tile128x64,
                    "128x64",
                    "device row nvidia-mx550-gemm-mmq-wide",
                ),
                RAPHAEL_WIN => (
                    Tile128x64,
                    "128x64",
                    "row amd-proprietary-rdna2-integrated-mmq-wide",
                ),
                _ => (Off, "off", "default"),
            }
        };
        let (want_min_m, want_min_val, want_min_src) = if DISCRETE.contains(&id.as_str()) {
            (321, "321", "row intel-xe1-discrete-gemm-mmq-wide-min-m")
        } else {
            (65, "65", "default")
        };
        assert_eq!(r.tuning.gemm_mmq_wide, want_tile, "{id}");
        assert_eq!(r.tuning.gemm_mmq_wide_min_m, want_min_m, "{id}");
        assert_eq!(
            value_of(&r, "gemm.mmq_wide"),
            (want_val.into(), want_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "gemm.mmq_wide_min_m"),
            (want_min_val.into(), want_min_src.into()),
            "{id}"
        );
    }
    // Untested NVIDIA parts keep `off`.
    assert_eq!(fixture_tuning("nvidia-rtx2080ti").gemm_mmq_wide, Off);
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert_eq!(resolve_fixture(IGPU, &no_rows).tuning.gemm_mmq_wide, Off);
    assert_eq!(resolve_fixture(MX550, &no_rows).tuning.gemm_mmq_wide, Off);
    assert_eq!(
        resolve_fixture(RAPHAEL_WIN, &no_rows).tuning.gemm_mmq_wide,
        Off
    );
    for id in DISCRETE {
        let r = resolve_fixture(id, &no_rows);
        assert_eq!(r.tuning.gemm_mmq_wide, Off);
        assert_eq!(r.tuning.gemm_mmq_wide_min_m, 65);
    }
    assert_eq!(
        resolve_fixture(MX550, &env_cfg(&[("INFR_TUNE", "gemm.mmq_wide=off")]))
            .tuning
            .gemm_mmq_wide,
        Off
    );
    for (word, want) in [
        ("off", Off),
        ("128x64", Tile128x64),
        ("128x128", Tile128x128),
    ] {
        let r = resolve_fixture(
            "unknown",
            &env_cfg(&[("INFR_TUNE", &format!("gemm.mmq_wide={word}"))]),
        );
        assert_eq!(r.tuning.gemm_mmq_wide, want, "{word}");
    }
    let r = resolve_fixture(
        "unknown",
        &env_cfg(&[("INFR_TUNE", "gemm.mmq_wide_min_m=128")]),
    );
    assert_eq!(r.tuning.gemm_mmq_wide_min_m, 128);
    let bad_tile = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[("INFR_TUNE", "gemm.mmq_wide=64x64")]),
        table::builtin(),
        None,
    );
    assert!(bad_tile.is_err(), "unknown mmq_wide tile should fail");
    let bad_min = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[("INFR_TUNE", "gemm.mmq_wide_min_m=0")]),
        table::builtin(),
        None,
    );
    assert!(bad_min.is_err(), "gemm.mmq_wide_min_m=0 should fail");
}

/// `gemm.act_scale` defaults to `off` on every fixture, accepts `off` and `row` via `INFR_TUNE`,
/// and rejects unknown values.
#[test]
fn gemm_act_scale_defaults_off_and_honors_env() {
    use crate::kernels::ActScale::{Off, Row};
    for (id, _) in table::builtin_fixtures() {
        assert_eq!(fixture_tuning(id).gemm_act_scale, Off, "{id}");
    }
    for (word, want) in [("off", Off), ("row", Row)] {
        let r = resolve_fixture(
            "unknown",
            &env_cfg(&[("INFR_TUNE", &format!("gemm.act_scale={word}"))]),
        );
        assert_eq!(r.tuning.gemm_act_scale, want, "{word}");
    }
    let bad = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[("INFR_TUNE", "gemm.act_scale=tensor")]),
        table::builtin(),
        None,
    );
    assert!(bad.is_err(), "unknown gemm.act_scale value should fail");
}

/// `gemm.fma_wide_min_m` defaults to 65 everywhere except discrete RDNA3 under Mesa RADV
/// (`radv-rdna3-fma-wide-min-m`, setting 9), honors `INFR_TUNE`, and rejects values below 2.
#[test]
fn gemm_fma_wide_min_m_row_and_overrides() {
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        let (want, want_src) = if id == "rx7900xtx-radv" {
            (9, "row radv-rdna3-fma-wide-min-m")
        } else {
            (65, "default")
        };
        assert_eq!(r.tuning.gemm_fma_wide_min_m, want, "{id}");
        assert_eq!(
            value_of(&r, "gemm.fma_wide_min_m"),
            (want.to_string(), want_src.into()),
            "{id}"
        );
    }
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert_eq!(
        resolve_fixture("rx7900xtx-radv", &no_rows)
            .tuning
            .gemm_fma_wide_min_m,
        65
    );
    let r = resolve_fixture(
        "unknown",
        &env_cfg(&[("INFR_TUNE", "gemm.fma_wide_min_m=17")]),
    );
    assert_eq!(r.tuning.gemm_fma_wide_min_m, 17);
    let bad = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[("INFR_TUNE", "gemm.fma_wide_min_m=1")]),
        table::builtin(),
        None,
    );
    assert!(bad.is_err(), "gemm.fma_wide_min_m=1 should fail");
}

/// `gemm.cm8` is off on every fixture and `INFR_TUNE` sets it either way, and `Capabilities`
/// reads the tile it selects as the `_cm8` tier alone: an 8x8x16 tile is `f16_coopmat_8x8()` and
/// never the 16x16x16 kernel set (`f16_coopmat()`), and a 16x16x16 tile the reverse. Which tile a
/// device gets is `caps::select_f16_coopmat_shape`'s, tested beside it.
#[test]
fn gemm_cm8_defaults_off_takes_overrides_and_its_tile_reads_as_the_cm8_tier_only() {
    use infr_core::{COOPMAT_TILE_8, COOPMAT_TILE_16, Capabilities};
    for (id, _) in fixtures() {
        assert!(!fixture_tuning(&id).gemm_cm8, "{id}");
    }
    let arc = "intel-arc-a770-anv";
    assert!(fixture_tuning_env(arc, &[("INFR_TUNE", "gemm.cm8=true")]).gemm_cm8);
    assert!(!fixture_tuning_env(arc, &[("INFR_TUNE", "gemm.cm8=false")]).gemm_cm8);
    let with_tile = |tile| Capabilities {
        coopmat_f16: Some(tile),
        ..Capabilities::default()
    };
    let cm8 = with_tile(COOPMAT_TILE_8);
    assert!(cm8.f16_coopmat_8x8() && !cm8.f16_coopmat());
    let full = with_tile(COOPMAT_TILE_16);
    assert!(full.f16_coopmat() && !full.f16_coopmat_8x8());
}

/// Rows that match discrete Intel Xe1 under Mesa ANV require both the architecture and the
/// driver: another driver (Intel's Windows driver) or another Intel generation keeps the built-in
/// defaults, and an integrated part takes the integrated Xe1 rows instead.
#[test]
fn discrete_xe1_rows_need_intel_xe1_and_mesa_anv() {
    let base = fixture("intel-arc-a750-anv");
    let variants = [
        (
            "another driver",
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
    ];
    for (what, facts) in variants {
        let r = resolve_with(&facts, &Config::default(), table::builtin(), None).unwrap();
        assert_eq!(
            value_of(&r, "gemm.dp4a_kq"),
            ("true".into(), "default".into()),
            "{what}"
        );
        assert_eq!(
            value_of(&r, "gemm.mmq_wide"),
            ("off".into(), "default".into()),
            "{what}"
        );
        for &(q, dt) in super::MMQ_DTYPES {
            assert!(!r.tuning.gemm_mmq_lo(dt), "{what}: gemm.mmq_lo@{q}");
        }
    }

    let integrated = DeviceFacts {
        integrated: true,
        ..base.clone()
    };
    let r = resolve_with(&integrated, &Config::default(), table::builtin(), None).unwrap();
    assert_eq!(
        value_of(&r, "gemm.dp4a_kq"),
        (
            "false".into(),
            "row intel-xe-lp-anv-integrated-no-dp4a-kq".into()
        ),
        "integrated"
    );
    assert_eq!(
        value_of(&r, "gemm.mmq_wide"),
        (
            "128x64".into(),
            "row intel-xe-lp-anv-integrated-gemm-mmq-wide".into()
        ),
        "integrated"
    );
    for &(q, dt) in super::MMQ_DTYPES {
        let expected = if matches!(dt, infr_core::DType::Q2_0 | infr_core::DType::Pq2_0) {
            (
                "false".into(),
                "row intel-xe-lp-anv-integrated-mmq-lo-q2-off".into(),
            )
        } else {
            (
                "true".into(),
                "row intel-xe-lp-anv-integrated-mmq-lo".into(),
            )
        };
        assert_eq!(
            value_of(&r, &format!("gemm.mmq_lo@{q}")),
            expected,
            "integrated {q}"
        );
    }
}

/// `gemm.q2_warp` is enabled on discrete RDNA3 under Mesa RADV (`radv-rdna3-q2-warp`), off on
/// every other fixture, and `INFR_TUNE` overrides it for one format or both.
#[test]
fn q2_warp_is_off_unless_set() {
    use infr_core::DType::{Pq2_0, Q2_0, Q4K};
    let taken = |r: &Resolved| [Q2_0, Pq2_0, Q4K].map(|d| r.tuning.gemm_q2_warp(d));
    for (id, f) in &fixtures() {
        let r = resolve_with(f, &Config::default(), table::builtin(), None).unwrap();
        let on_by_row = *id == "rx7900xtx-radv";
        assert_eq!(taken(&r), [on_by_row, on_by_row, false], "{id}");
        let expected = if on_by_row {
            ("true".into(), "row radv-rdna3-q2-warp".into())
        } else {
            ("false".into(), "default".into())
        };
        for key in ["gemm.q2_warp@q2_0", "gemm.q2_warp@pq2_0"] {
            assert_eq!(value_of(&r, key), expected, "{id}");
        }
        for (tune, want) in [
            ("gemm.q2_warp=false", [false, false, false]),
            (
                "gemm.q2_warp@q2_0=true,gemm.q2_warp@pq2_0=false",
                [true, false, false],
            ),
            (
                "gemm.q2_warp@q2_0=false,gemm.q2_warp@pq2_0=true",
                [false, true, false],
            ),
            ("gemm.q2_warp=true", [true, true, false]),
        ] {
            let cfg = env_cfg(&[("INFR_TUNE", tune)]);
            let r = resolve_with(f, &cfg, table::builtin(), None).unwrap();
            assert_eq!(taken(&r), want, "{id} {tune}");
        }
    }
}

/// `gemm_warp.q5_0_ag` is enabled on discrete RDNA3 under Mesa RADV
/// (`radv-rdna3-dense-q5-0-ag`), off on every other fixture, and `INFR_TUNE` overrides it; the
/// A_GLOBAL gate it drives passes every other format through.
#[test]
fn q5_0_ag_is_the_radv_rdna3_row_and_gates_only_q5_0() {
    use infr_core::DType::{Q4K, Q5_0, Q6K};
    for (id, f) in &fixtures() {
        let r = resolve_with(f, &Config::default(), table::builtin(), None).unwrap();
        let on_by_row = *id == "rx7900xtx-radv";
        assert_eq!(r.tuning.gemm_warp_q5_0_ag, on_by_row, "{id}");
        let expected = if on_by_row {
            ("true".into(), "row radv-rdna3-dense-q5-0-ag".into())
        } else {
            ("false".into(), "default".into())
        };
        assert_eq!(value_of(&r, "gemm_warp.q5_0_ag"), expected, "{id}");
        assert_eq!(
            crate::kernels::native_gemm_warp_ag_on(&r.tuning, Q5_0),
            on_by_row,
            "{id}"
        );
        assert!(
            crate::kernels::native_gemm_warp_ag_on(&r.tuning, Q4K),
            "{id}"
        );
        assert!(
            crate::kernels::native_gemm_warp_ag_on(&r.tuning, Q6K),
            "{id}"
        );
    }
    let cfg = env_cfg(&[("INFR_TUNE", "gemm_warp.q5_0_ag=true")]);
    let r = resolve_with(&fixture("unknown"), &cfg, table::builtin(), None).unwrap();
    assert!(r.tuning.gemm_warp_q5_0_ag);
    assert!(crate::kernels::native_gemm_warp_ag_on(&r.tuning, Q5_0));
}

/// `gemm_warp.enabled` and `gemm.mmq_fallback` default to `true` on every fixture and take
/// overrides from `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set` (precedence: cli > env >
/// config).
#[test]
fn gemm_warp_enabled_and_mmq_fallback_default_on_and_take_overrides() {
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert!(r.tuning.gemm_warp_enabled, "{id}");
        assert!(r.tuning.gemm_mmq_fallback, "{id}");
        let off = resolve_with(
            &f,
            &env_cfg(&[(
                "INFR_TUNE",
                "gemm_warp.enabled=false,gemm.mmq_fallback=false",
            )]),
            table::builtin(),
            None,
        )
        .unwrap();
        assert!(!off.tuning.gemm_warp_enabled, "{id}");
        assert!(!off.tuning.gemm_mmq_fallback, "{id}");
    }
    let facts = fixture("unknown");
    let file = Config::load_from_layers(&[file_layer(
        "[kernels.vulkan.tune]\n\"gemm_warp.enabled\" = false\n\"gemm.mmq_fallback\" = false\n",
    )]);
    let r = resolve_with(&facts, &file, table::builtin(), None).unwrap();
    assert!(!r.tuning.gemm_warp_enabled);
    assert!(!r.tuning.gemm_mmq_fallback);
    let cli = Config::load_from_layers(&[
        file_layer(
            "[kernels.vulkan.tune]\n\"gemm_warp.enabled\" = false\n\"gemm.mmq_fallback\" = false\n",
        ),
        cli_layer(&[
            "kernels.vulkan.tune.gemm_warp.enabled=true",
            "kernels.vulkan.tune.gemm.mmq_fallback=true",
        ]),
    ]);
    let r = resolve_with(&facts, &cli, table::builtin(), None).unwrap();
    assert!(r.tuning.gemm_warp_enabled);
    assert!(r.tuning.gemm_mmq_fallback);
}

/// `gemm.float_cm8` is off on every fixture, `INFR_TUNE` sets it either way without moving
/// `gemm.cm8`, and `Capabilities` keeps the 8x8x16 bf16 tile it selects apart from the 16x16x16
/// tier `gemm_bf16cm.enabled` reads.
#[test]
fn gemm_float_cm8_defaults_off_takes_overrides_and_its_bf16_tile_is_a_tier_of_its_own() {
    use infr_core::{COOPMAT_TILE_8, COOPMAT_TILE_16, Capabilities};
    for (id, _) in fixtures() {
        assert!(!fixture_tuning(&id).gemm_float_cm8, "{id}");
    }
    let arc = "intel-arc-a770-anv";
    let on = fixture_tuning_env(arc, &[("INFR_TUNE", "gemm.float_cm8=true")]);
    assert!(on.gemm_float_cm8 && !on.gemm_cm8);
    assert_eq!(on.gemm_float_cm8_min_grid, 64);
    let low = fixture_tuning_env(arc, &[("INFR_TUNE", "gemm.float_cm8_min_grid=8")]);
    assert_eq!(low.gemm_float_cm8_min_grid, 8);
    assert!(!fixture_tuning_env(arc, &[("INFR_TUNE", "gemm.float_cm8=false")]).gemm_float_cm8);
    assert!(!fixture_tuning_env(arc, &[("INFR_TUNE", "gemm.cm8=true")]).gemm_float_cm8);
    let with_tile = |tile| Capabilities {
        coopmat_bf16: Some(tile),
        ..Capabilities::default()
    };
    let cm8 = with_tile(COOPMAT_TILE_8);
    assert!(cm8.bf16_coopmat_8x8() && !cm8.bf16_coopmat());
    let full = with_tile(COOPMAT_TILE_16);
    assert!(full.bf16_coopmat() && !full.bf16_coopmat_8x8());
}
