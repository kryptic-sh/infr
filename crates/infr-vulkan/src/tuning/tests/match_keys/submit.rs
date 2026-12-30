use super::*;

/// The first forward's submit cap follows the device facts (issue 94): the GCN fixture, a
/// discrete card with neither matrix units nor an accelerated int8 dot, starts split at 64
/// dispatches; the integrated GPU keeps its 128 and the RX 7900 XTX stays unsplit. Before the
/// facts existed every discrete device started unsplit, the GCN card included.
#[test]
fn initial_submit_cap_follows_the_device_facts() {
    let cap = |id: &str| fixture_tuning(id).submit_initial_dispatches;
    assert_eq!(cap("rx580-gcn-radv"), 64);
    assert_eq!(cap("raphael-igpu-amdwin"), 128);
    assert_eq!(cap("rx7900xtx-amdwin"), 0);
    assert_eq!(cap("rx7900xtx-radv"), 0);
    assert!(fixture("rx580-gcn-radv").slow_class());
    assert!(!fixture("rx7900xtx-amdwin").slow_class());
    // Either fact alone keeps a discrete device out of the slow class; wave64 alone puts it in.
    let mut f = fixture("rx7900xtx-amdwin");
    f.matrix_units = false;
    assert!(!f.slow_class(), "an accelerated dot is enough");
    f.dot_accelerated = false;
    assert!(f.slow_class());
    let mut w = fixture("rx7900xtx-amdwin");
    w.wave64 = true;
    assert!(w.slow_class());
    // A user value wins over the derived default.
    let r = resolve_fixture(
        "rx580-gcn-radv",
        &env_cfg(&[("INFR_TUNE", "submit.initial_dispatches=16")]),
    );
    assert_eq!(r.tuning.submit_initial_dispatches, 16);

    // `0` is cleanly expressible in the range across `INFR_TUNE`, config file, and `--set` and
    // marks the source as non-default so `submit_split_kill_switch` distinguishes it from the
    // derived discrete `0` default.
    for (label, cfg) in [
        (
            "env",
            env_cfg(&[("INFR_TUNE", "submit.initial_dispatches=0")]),
        ),
        (
            "file",
            Config::load_from_layers(&[file_layer(
                "[kernels.vulkan.tune]\n\"submit.initial_dispatches\" = 0\n",
            )]),
        ),
        (
            "cli",
            Config::load_from_layers(&[cli_layer(&[
                "kernels.vulkan.tune.submit.initial_dispatches=0",
            ])]),
        ),
    ] {
        for id in ["rx580-gcn-radv", "raphael-igpu-amdwin", "rx7900xtx-radv"] {
            let r = resolve_fixture(id, &cfg);
            assert_eq!(r.tuning.submit_initial_dispatches, 0, "{label} {id}");
            let (val, src) = value_of(&r, "submit.initial_dispatches");
            assert_eq!(val, "0", "{label} {id}");
            assert_ne!(src, "default", "{label} {id}");
        }
    }
    let def_xtx = resolve_fixture("rx7900xtx-radv", &Config::default());
    assert_eq!(def_xtx.tuning.submit_initial_dispatches, 0);
    assert_eq!(value_of(&def_xtx, "submit.initial_dispatches").1, "default");
}

/// `submit.ubatch_rows` defaults to `1024` on discrete GPUs and
/// `infr_core::integrated_ubatch_rows(compute_units)` on integrated GPUs (`128` at `<= 2` CU or
/// unknown), resolves to `256` on integrated Intel Xe1 under Mesa ANV via
/// `intel-xe-lp-anv-integrated-submit-ubatch-rows`, restores the generic default under
/// `rows = false`, honors overrides from `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set`, and
/// rejects out-of-range values outside `16..=4096`.
#[test]
fn submit_ubatch_rows_default_and_override() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want, want_src) = if id == IGPU {
            (256, "row intel-xe-lp-anv-integrated-submit-ubatch-rows")
        } else if f.integrated {
            (
                infr_core::integrated_ubatch_rows(f.compute_units),
                "default",
            )
        } else {
            (1024, "default")
        };
        assert_eq!(r.tuning.submit_ubatch_rows, want, "{id}");
        assert_eq!(
            value_of(&r, "submit.ubatch_rows"),
            (want.to_string(), want_src.into()),
            "{id}"
        );
    }

    // `rows = false` restores the generic default (`128` for integrated with `compute_units = 0`).
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    let generic = resolve_fixture(IGPU, &no_rows);
    assert_eq!(generic.tuning.submit_ubatch_rows, 128);
    assert_eq!(
        value_of(&generic, "submit.ubatch_rows"),
        ("128".into(), "default".into())
    );

    // An integrated device with more CUs scales its generic default via `integrated_ubatch_rows`.
    let mut big_igpu = fixture("raphael-igpu-radv");
    big_igpu.compute_units = 8;
    let scaled = resolve_with(&big_igpu, &Config::default(), table::builtin(), None).unwrap();
    assert_eq!(scaled.tuning.submit_ubatch_rows, 512);
    assert_eq!(
        value_of(&scaled, "submit.ubatch_rows"),
        ("512".into(), "default".into())
    );

    // Overrides via `INFR_TUNE`, config file, and CLI `--set` all take effect.
    let env = resolve_fixture(IGPU, &env_cfg(&[("INFR_TUNE", "submit.ubatch_rows=512")]));
    assert_eq!(env.tuning.submit_ubatch_rows, 512);
    assert_eq!(
        value_of(&env, "submit.ubatch_rows"),
        ("512".into(), "env INFR_TUNE (submit.ubatch_rows)".into())
    );

    let file = resolve_fixture(
        "rx7900xtx-radv",
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"submit.ubatch_rows\" = 256\n",
        )]),
    );
    assert_eq!(file.tuning.submit_ubatch_rows, 256);

    let cli = resolve_fixture(
        IGPU,
        &Config::load_from_layers(&[cli_layer(&["kernels.vulkan.tune.submit.ubatch_rows=128"])]),
    );
    assert_eq!(cli.tuning.submit_ubatch_rows, 128);

    // Range endpoints `16` and `4096` are accepted; `0`, `15`, `4097` are rejected.
    for ok in [16usize, 4096] {
        let r = resolve_fixture(
            "unknown",
            &env_cfg(&[("INFR_TUNE", &format!("submit.ubatch_rows={ok}"))]),
        );
        assert_eq!(r.tuning.submit_ubatch_rows, ok);
    }
    for bad in [
        "submit.ubatch_rows=0",
        "submit.ubatch_rows=15",
        "submit.ubatch_rows=4097",
    ] {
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
