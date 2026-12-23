use super::*;

pub(super) fn rows(text: &str) -> Vec<Row> {
    table::parse(text, "test").unwrap()
}

/// Per parameter, the most specific level wins: class row < device row < tuning file < config <
/// env < cli; a row sets only what it names.
#[test]
fn levels_apply_in_order() {
    let facts = fixture("rx7900xtx-amdwin");
    let builtin = rows(
        r#"
[[row]]
id = "class"
match = { vendor = "amd", arch = "AmdRdna3" }
params = { "gemv_sg.rows" = 4, "gemv_sg.min_out" = 1024, "moe.small_m" = 16 }
[[row]]
id = "class-more-specific"
match = { vendor = "amd", arch = "AmdRdna3", integrated = false }
params = { "gemv_sg.min_out" = 512 }
[[row]]
id = "dev"
match = { vendor = "amd", device_id = 0x744c }
params = { "gemv_sg.rows" = 8 }
"#,
    );
    let r = resolve_with(&facts, &Config::default(), &builtin, None).unwrap();
    assert_eq!(
        value_of(&r, "gemv_sg.rows"),
        ("8".into(), "device row dev".into())
    );
    assert_eq!(
        value_of(&r, "gemv_sg.min_out"),
        ("512".into(), "row class-more-specific".into())
    );
    assert_eq!(
        value_of(&r, "moe.small_m"),
        ("16".into(), "row class".into())
    );
    assert_eq!(
        value_of(&r, "gemv_sg.max_out"),
        ("8192".into(), "default".into())
    );

    // The user's tuning file beats every row.
    let file = rows(
        r#"
[[row]]
id = "mine"
params = { "gemv_sg.rows" = 2, "attn_canvas.chunks" = 5 }
"#,
    );
    let path = Path::new("my-tune.toml");
    let r = resolve_with(
        &facts,
        &Config::default(),
        &builtin,
        Some((path, file.clone())),
    )
    .unwrap();
    assert_eq!(
        value_of(&r, "gemv_sg.rows"),
        ("2".into(), "tuning file my-tune.toml row mine".into())
    );

    // Config < env < cli, through the real layer parsers.
    let cfg = Config::load_from_layers(&[
        file_layer("[kernels.vulkan.tune]\n\"gemv_sg.rows\" = 4\n\"moe.small_m\" = 3\n"),
        env_layer(&[("INFR_TUNE", "moe.small_m=5,attn_canvas.chunks=7")]),
        cli_layer(&["kernels.vulkan.tune.attn_canvas.chunks=9"]),
    ]);
    let r = resolve_with(&facts, &cfg, &builtin, Some((path, file))).unwrap();
    assert_eq!(
        value_of(&r, "gemv_sg.rows"),
        ("4".into(), "config kernels.vulkan.tune.gemv_sg.rows".into())
    );
    assert_eq!(
        value_of(&r, "moe.small_m"),
        ("5".into(), "env INFR_TUNE (moe.small_m)".into())
    );
    assert_eq!(
        value_of(&r, "attn_canvas.chunks"),
        (
            "9".into(),
            "cli --set kernels.vulkan.tune.attn_canvas.chunks".into()
        )
    );

    // `rows = false` resolves from defaults alone; `disable` drops one row by id.
    let mut off = Config::default();
    off.kernels.vulkan.tuning.rows = false;
    let r = resolve_with(&facts, &off, &builtin, None).unwrap();
    assert_eq!(value_of(&r, "gemv_sg.rows").1, "default");
    let mut drop_dev = Config::default();
    drop_dev.kernels.vulkan.tuning.disable = vec!["dev".to_string()];
    let r = resolve_with(&facts, &drop_dev, &builtin, None).unwrap();
    assert_eq!(
        value_of(&r, "gemv_sg.rows"),
        ("4".into(), "row class".into())
    );
}

/// A user row matching `arch = "AmdRdna3"` reaches an RDNA3 card and not an RDNA4 one, whose
/// architecture has its own name.
#[test]
fn an_rdna3_row_does_not_reach_rdna4() {
    let file = rows(
        r#"
[[row]]
id = "rdna3-only"
match = { vendor = "amd", arch = "AmdRdna3" }
params = { "gemv_sg.rows" = 2 }
"#,
    );
    let path = Path::new("my-tune.toml");
    let source = |id: &str| {
        let r = resolve_with(
            &fixture(id),
            &Config::default(),
            &[],
            Some((path, file.clone())),
        )
        .unwrap();
        value_of(&r, "gemv_sg.rows").1
    };
    assert_eq!(
        source("rx7900xtx-radv"),
        "tuning file my-tune.toml row rdna3-only"
    );
    assert_eq!(source("rx9060xt-radv"), "default");
}

/// The int8 coopmat K-quant GEMM stays off on an RDNA4 card under the AMD proprietary driver,
/// whose driver-wide row turns it on for RDNA3: the layout probe now arms it there, and nothing
/// has measured it. RDNA3 under that driver keeps it on; a user still opts in.
#[test]
fn i8cm_kq_stays_off_on_rdna4_under_amd_proprietary() {
    let rdna4 = fixture("rx9060xt-amdwin");
    let builtin = table::builtin();
    let r = resolve_with(&rdna4, &Config::default(), builtin, None).unwrap();
    assert_eq!(
        value_of(&r, "gemm_i8cm_kq.enabled"),
        (
            "false".into(),
            "row amd-proprietary-rdna4-i8cm-kq-off".into()
        )
    );
    assert!(!r.tuning.i8cm_kq_enabled);
    let on = env_cfg(&[("INFR_TUNE", "gemm_i8cm_kq.enabled=true")]);
    let r = resolve_with(&rdna4, &on, builtin, None).unwrap();
    assert!(r.tuning.i8cm_kq_enabled);
    assert!(fixture_tuning("rx7900xtx-amdwin").i8cm_kq_enabled);
    assert!(!fixture_tuning("rx9060xt-radv").i8cm_kq_enabled);
}

/// A qualified setting applies to its qualifier only and beats an unqualified one at its level.
#[test]
fn qualifiers_are_per_slot() {
    let cfg = env_cfg(&[(
        "INFR_TUNE",
        "mmv_mw.decode_int8@q6_k=true,mmv_mw.decode_int8=false",
    )]);
    let r = resolve_with(&fixture("unknown"), &cfg, &[], None).unwrap();
    assert_eq!(
        value_of(&r, "mmv_mw.decode_int8@q6_k"),
        (
            "true".into(),
            "env INFR_TUNE (mmv_mw.decode_int8@q6_k)".into()
        )
    );
    assert_eq!(
        value_of(&r, "mmv_mw.decode_int8@q5_k"),
        ("false".into(), "env INFR_TUNE (mmv_mw.decode_int8)".into())
    );
    assert!(r.tuning.mmv_decode_int8(infr_core::DType::Q6K));
    assert!(!r.tuning.mmv_decode_int8(infr_core::DType::Q5K));
}

/// `gemm.coopmat_fresh_acc@q2_0` and `@pq2_0` follow the plain value until one is named: the
/// RDNA4 RADV row's plain `true` reaches them, the RDNA4 AMD Windows row names `@q2_0` alone,
/// and every other fixture leaves all of them off.
#[test]
fn coopmat_fresh_acc_formats_follow_the_plain_value() {
    use infr_core::DType::{Pq2_0, Q2_0, Q4K};
    for (id, facts) in fixtures() {
        let r = resolve_with(&facts, &Config::default(), table::builtin(), None).unwrap();
        let (radv, amdwin) = (id == "rx9060xt-radv", id == "rx9060xt-amdwin");
        let plain = (
            radv.to_string(),
            if radv {
                "row radv-rdna4-coopmat-fresh-acc"
            } else {
                "default"
            }
            .to_string(),
        );
        let q2_0 = if amdwin {
            (
                "true".to_string(),
                "row amd-proprietary-rdna4-q2-warp".to_string(),
            )
        } else {
            plain.clone()
        };
        assert_eq!(value_of(&r, "gemm.coopmat_fresh_acc"), plain, "{id}");
        assert_eq!(value_of(&r, "gemm.coopmat_fresh_acc@q2_0"), q2_0, "{id}");
        assert_eq!(value_of(&r, "gemm.coopmat_fresh_acc@pq2_0"), plain, "{id}");
        assert_eq!(
            r.tuning.gemm_coopmat_fresh_acc_for(Q2_0),
            radv || amdwin,
            "{id}"
        );
        for dt in [Pq2_0, Q4K] {
            assert_eq!(r.tuning.gemm_coopmat_fresh_acc_for(dt), radv, "{id} {dt:?}");
        }
    }
}

/// The row `amd-proprietary-rdna4-q2-warp` gives Q2_0 the warp tiles and their fresh
/// accumulators on RDNA4 under the AMD proprietary driver, and leaves PQ2_0, which is
/// unmeasured, and every other device on the 64x64 tile. A user's plain `false` turns it off.
#[test]
fn q2_warp_is_on_for_q2_0_on_rdna4_under_amd_proprietary_alone() {
    use infr_core::DType::{Pq2_0, Q2_0, Q4K};
    for (id, facts) in fixtures() {
        let r = resolve_with(&facts, &Config::default(), table::builtin(), None).unwrap();
        let on = id == "rx9060xt-amdwin";
        assert_eq!(r.tuning.gemm_q2_warp(Q2_0), on, "{id}");
        assert!(!r.tuning.gemm_q2_warp(Pq2_0), "{id}");
        assert!(!r.tuning.gemm_q2_warp(Q4K), "{id}");
    }
    let off = env_cfg(&[("INFR_TUNE", "gemm.q2_warp=false")]);
    let r = resolve_with(&fixture("rx9060xt-amdwin"), &off, table::builtin(), None).unwrap();
    assert!(!r.tuning.gemm_q2_warp(Q2_0));
}

/// A named format wins over the plain value at its level and over a lower level's plain value,
/// in both directions, and leaves every other format on the plain one. A higher level's plain
/// value still overrides a lower level's named one, as for every qualified parameter.
#[test]
fn coopmat_fresh_acc_named_formats_win_over_the_plain_value() {
    use infr_core::DType::{Pq2_0, Q2_0, Q4K};
    let resolved = |fixture_id: &str, tune: &str| {
        let cfg = env_cfg(&[("INFR_TUNE", tune)]);
        resolve_with(&fixture(fixture_id), &cfg, table::builtin(), None).unwrap()
    };
    let fresh = |r: &Resolved| [Q2_0, Pq2_0, Q4K].map(|d| r.tuning.gemm_coopmat_fresh_acc_for(d));

    let r = resolved(
        "unknown",
        "gemm.coopmat_fresh_acc@q2_0=true,gemm.coopmat_fresh_acc=false",
    );
    assert_eq!(fresh(&r), [true, false, false]);
    assert_eq!(
        value_of(&r, "gemm.coopmat_fresh_acc@q2_0"),
        (
            "true".into(),
            "env INFR_TUNE (gemm.coopmat_fresh_acc@q2_0)".into()
        )
    );
    assert_eq!(
        value_of(&r, "gemm.coopmat_fresh_acc@pq2_0"),
        (
            "false".into(),
            "env INFR_TUNE (gemm.coopmat_fresh_acc)".into()
        )
    );
    let r = resolved(
        "unknown",
        "gemm.coopmat_fresh_acc@pq2_0=false,gemm.coopmat_fresh_acc=true",
    );
    assert_eq!(fresh(&r), [true, false, true]);
    // Over the row's plain `true`.
    let r = resolved("rx9060xt-radv", "gemm.coopmat_fresh_acc@q2_0=false");
    assert_eq!(fresh(&r), [false, true, true]);

    let cfg = Config::load_from_layers(&[
        file_layer("[kernels.vulkan.tune]\n\"gemm.coopmat_fresh_acc@q2_0\" = false\n"),
        env_layer(&[("INFR_TUNE", "gemm.coopmat_fresh_acc=true")]),
    ]);
    let r = resolve_with(&fixture("unknown"), &cfg, &[], None).unwrap();
    assert_eq!(fresh(&r), [true, true, true]);
}

/// The generic `mmv_mw.decode_int8` default set: all 14 `MMV_MW_DTYPES` formats, in order.
pub(super) const DEFAULT_DECODE_INT8: &[infr_core::DType] = {
    use infr_core::DType::*;
    &[
        Q4K, Q6K, Q2K, Q3K, Q5K, Q8_0, Q4_0, Q5_0, Q4_1, Q5_1, Iq4Nl, Iq4Xs, Q2_0, Pq2_0,
    ]
};

/// [`DEFAULT_DECODE_INT8`] without Q4_K: what the row `radv-rdna4-q4k-decode-float` leaves.
pub(super) const DEFAULT_DECODE_INT8_NO_Q4K: &[infr_core::DType] = {
    use infr_core::DType::*;
    &[
        Q6K, Q2K, Q3K, Q5K, Q8_0, Q4_0, Q5_0, Q4_1, Q5_1, Iq4Nl, Iq4Xs, Q2_0, Pq2_0,
    ]
};

/// The formats `t` puts on the int8 decode tier, in `MMV_MW_DTYPES` order.
pub(super) fn decode_int8_set(t: &Tuning) -> Vec<infr_core::DType> {
    super::MMV_MW_DTYPES
        .iter()
        .map(|&(_, d)| d)
        .filter(|&d| t.mmv_decode_int8(d))
        .collect()
}

/// `mmv_mw.decode_int8` at its generic defaults is the int8 decode set of the old unset
/// `kernels.vulkan.mmv_mw` on every fixture; every format off is the old `mmv_mw = false` (the
/// empty set) and every format on the old `mmv_mw = true` (all eleven), whether set unqualified
/// from the environment or the command line, pinned in code per format, or pinned in code once
/// unqualified as the tolerance gate's float runs do (`vulkan_float`), and over the table rows as
/// well as without them: the unqualified pin beats the qualified RDNA4 RADV row, so the gate's
/// Float class on that card still takes Q4_K off int8 with every other format.
#[test]
fn decode_int8_defaults_and_overrides() {
    let all: Vec<_> = super::MMV_MW_DTYPES.iter().map(|&(_, d)| d).collect();
    assert_eq!(all.len(), 14);
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for (id, f) in fixtures() {
        let generic = resolve_with(&f, &no_rows, table::builtin(), None).unwrap();
        assert_eq!(
            decode_int8_set(&generic.tuning),
            DEFAULT_DECODE_INT8,
            "{id}"
        );
        for (on, want) in [(false, Vec::new()), (true, all.clone())] {
            let mut unqualified = Config::default();
            unqualified
                .kernels
                .vulkan
                .tune
                .pin("mmv_mw.decode_int8", &on.to_string());
            let mut pinned = Config::default();
            for &(q, _) in super::MMV_MW_DTYPES {
                pinned
                    .kernels
                    .vulkan
                    .tune
                    .pin(&format!("mmv_mw.decode_int8@{q}"), &on.to_string());
            }
            let cfgs = [
                env_cfg(&[("INFR_TUNE", &format!("mmv_mw.decode_int8={on}"))]),
                Config::load_from_layers(&[cli_layer(&[&format!(
                    "kernels.vulkan.tune.mmv_mw.decode_int8={on}"
                )])]),
                pinned,
                unqualified,
            ];
            for cfg in &cfgs {
                for rows in [table::builtin(), &[][..]] {
                    let r = resolve_with(&f, cfg, rows, None).unwrap();
                    assert_eq!(decode_int8_set(&r.tuning), want, "{id} {on}");
                }
            }
        }
    }
    // The gate's exact case: its unqualified pin over the qualified row, rows on, on the card the
    // row matches.
    let mut gate = Config::default();
    gate.kernels.vulkan.tune.pin("mmv_mw.decode_int8", "false");
    let r = resolve_fixture("rx9060xt-radv", &gate);
    assert!(decode_int8_set(&r.tuning).is_empty());
    assert_eq!(
        value_of(&r, "mmv_mw.decode_int8@q4_k").1,
        value_of(&r, "mmv_mw.decode_int8@q6_k").1
    );
}

/// Table rows move per-format int8 decode only on the fixtures they name:
/// `radv-rdna4-q4k-decode-float` turns Q4_K off on RDNA4 under RADV; all other fixtures keep all
/// 12 formats on by default, and `rows = false` or a user setting takes Q4_K back on RDNA4.
#[test]
fn rdna4_radv_takes_float_q4k_decode() {
    const RDNA4: &str = "rx9060xt-radv";
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        for &(q, dt) in super::MMV_MW_DTYPES {
            let want = !(id == RDNA4 && q == "q4_k");
            assert_eq!(t.mmv_decode_int8(dt), want, "{id} {q}");
        }
    }
    assert_eq!(
        value_of(
            &resolve_fixture(RDNA4, &Config::default()),
            "mmv_mw.decode_int8@q4_k"
        ),
        ("false".into(), "row radv-rdna4-q4k-decode-float".into())
    );
    // Q8_0, Q5_K, Q4_1, and Q3_K are on by default across all fixtures without table rows.
    for id in [
        "mx550-nvidia",
        "intel-rplu-igpu-anv",
        "intel-arc-a770-anv",
        "nvidia-rtx2080ti",
        "rx7900xtx-amdwin",
    ] {
        let r = resolve_fixture(id, &Config::default());
        for q in ["q8_0", "q5_k", "q4_1", "q3_k"] {
            assert_eq!(
                value_of(&r, &format!("mmv_mw.decode_int8@{q}")),
                ("true".into(), "default".into()),
                "{id} {q}"
            );
        }
    }
    // The RDNA4 card under the AMD Windows driver keeps int8: the row names RADV.
    let mut amdwin = fixture(RDNA4);
    amdwin.driver = Some("AMD_PROPRIETARY".into());
    let r = resolve_with(&amdwin, &Config::default(), table::builtin(), None).unwrap();
    assert!(r.tuning.mmv_decode_int8(infr_core::DType::Q4K));
    let mut cfg = Config::default();
    cfg.kernels.vulkan.tuning.rows = false;
    assert!(resolve_fixture(RDNA4, &cfg)
        .tuning
        .mmv_decode_int8(infr_core::DType::Q4K));
    let back = env_cfg(&[("INFR_TUNE", "mmv_mw.decode_int8@q4_k=true")]);
    assert!(resolve_fixture(RDNA4, &back)
        .tuning
        .mmv_decode_int8(infr_core::DType::Q4K));
    let q8_off = env_cfg(&[("INFR_TUNE", "mmv_mw.decode_int8@q8_0=false")]);
    assert!(!resolve_fixture("mx550-nvidia", &q8_off)
        .tuning
        .mmv_decode_int8(infr_core::DType::Q8_0));
    assert!(!resolve_fixture("intel-rplu-igpu-anv", &q8_off)
        .tuning
        .mmv_decode_int8(infr_core::DType::Q8_0));
}

/// A built-in row value that fails validation is dropped and the parameter falls through; a
/// user value that fails is a hard error naming where it came from.
#[test]
fn bad_row_values_fall_through_and_bad_user_values_fail() {
    let facts = fixture("rx7900xtx-amdwin");
    let bad = rows(
        r#"
[[row]]
id = "bad"
match = { vendor = "amd", arch = "AmdRdna3" }
params = { "moe.small_m" = 65, "gemv_sg.rows" = 4, "no_such.param" = 1, "quant_q8.blocks_per_wg" = 8 }
"#,
    );
    let r = resolve_with(&facts, &Config::default(), &bad, None).unwrap();
    assert_eq!(value_of(&r, "moe.small_m"), ("8".into(), "default".into()));
    assert_eq!(value_of(&r, "gemv_sg.rows"), ("4".into(), "row bad".into()));
    assert_eq!(r.report.rows[0].params, vec!["gemv_sg.rows".to_string()]);

    let err = |r: Result<Resolved, String>| r.expect_err("must refuse");
    let e = err(resolve_with(
        &facts,
        &Config::default(),
        &[],
        Some((Path::new("t.toml"), bad)),
    ));
    assert!(e.contains("tuning file t.toml row bad"), "{e}");
    let e = err(resolve_with(
        &facts,
        &env_cfg(&[("INFR_TUNE", "moe.small_m=65")]),
        &[],
        None,
    ));
    assert!(
        e.contains("INFR_TUNE") && e.contains("moe.small_m") && e.contains("0..=64"),
        "{e}"
    );
    let e = err(resolve_with(
        &facts,
        &env_cfg(&[("INFR_TUNE", "gemv_sg.rowz=4")]),
        &[],
        None,
    ));
    assert!(
        e.contains("gemv_sg.rowz") && e.contains("not a tuning parameter"),
        "{e}"
    );
    let e = err(resolve_with(
        &facts,
        &env_cfg(&[("INFR_TUNE", "mla.sg_width=32")]),
        &[],
        None,
    ));
    assert!(e.contains("is fixed"), "{e}");
    let e = err(resolve_with(
        &facts,
        &env_cfg(&[("INFR_TUNE", "gemv_sg.rows@q4_k=4")]),
        &[],
        None,
    ));
    assert!(e.contains("takes no qualifier"), "{e}");
    let e = err(resolve_with(
        &facts,
        &env_cfg(&[("INFR_TUNE", "device.sg_pref=17")]),
        &[],
        None,
    ));
    assert!(
        e.contains("must be 16 or 32") && e.contains("INFR_TUNE (device.sg_pref)"),
        "{e}"
    );
}
