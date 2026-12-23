use super::*;

/// Equal sets hash equal and a one-value change moves the hash.
#[test]
fn hash_tracks_the_values() {
    let a = resolve_fixture("rx7900xtx-amdwin", &Config::default()).report;
    let b = resolve_fixture("rx7900xtx-amdwin", &Config::default()).report;
    assert_eq!(a.hash(), b.hash());
    let c = resolve_fixture(
        "rx7900xtx-amdwin",
        &env_cfg(&[("INFR_TUNE", "gemv_sg.rows=4")]),
    )
    .report;
    assert_ne!(a.hash(), c.hash());
    assert_eq!(a.hash().len(), 8);
}

/// Each fixture's resolved set (rendered as unpadded TOML under the default config) matches its
/// checked-in snapshot. A table change that moves a value on hardware it does not name fails
/// here. Regenerate with `INFR_TUNING_SNAPSHOT_UPDATE=1` and review the diff.
#[test]
fn fixture_snapshots() {
    let dir = tuning_dir().join("snapshots");
    let update = infr_testkit::switch(
        "INFR_TUNING_SNAPSHOT_UPDATE",
        std::env::var_os("INFR_TUNING_SNAPSHOT_UPDATE"),
    ) == Some(true);
    let mut failed = Vec::new();
    for (id, _) in fixtures() {
        let got = resolve_fixture(&id, &Config::default())
            .report
            .snapshot_toml();
        toml::from_str::<toml::Value>(&got)
            .unwrap_or_else(|e| panic!("{id}.toml is not valid TOML: {e}\n{got}"));
        let path = dir.join(format!("{id}.toml"));
        if update {
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(&path, &got).unwrap();
            continue;
        }
        let want = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
            .replace("\r\n", "\n");
        if want != got {
            failed.push(format!(
                "--- {id} (snapshot)\n{want}\n+++ {id} (now)\n{got}"
            ));
        }
    }
    assert!(
        failed.is_empty(),
        "tuning snapshots changed:\n{}",
        failed.join("\n")
    );
}

/// `snapshot_toml` emits unpadded `[params]` lines with single spaces around `=` so changing one
/// parameter's key or value width never re-pads any other line, and escapes quotes/backslashes.
#[test]
fn snapshot_toml_has_no_column_padding_churn() {
    let base = resolve_fixture("rx7900xtx-amdwin", &Config::default()).report;
    let base_text = base.snapshot_toml();
    assert!(base_text.ends_with('\n'));
    assert!(!base_text.contains("\r\n"));

    let base_params: Vec<&str> = base_text
        .split_once("\n[params]\n")
        .expect("[params] table")
        .1
        .lines()
        .collect();
    assert_eq!(base_params.len(), base.params.len());
    for line in &base_params {
        assert!(
            line.contains("\" = { value = \"")
                && line.contains("\", source = \"")
                && line.ends_with("\" }"),
            "unexpected padding or layout in [params] line: {line}"
        );
        assert!(
            !line.contains("  "),
            "multi-space alignment padding in [params] line: {line}"
        );
    }

    // Widening one parameter's key and value (with characters needing TOML escapes) must leave
    // every other `[params]` line byte-identical and still parse as valid TOML.
    let mut widened = base.clone();
    widened.params[0].key = "device.a_much_longer_parameter_key_name_than_any_other".to_string();
    widened.params[0].value = r#"very_long_"quoted"\value_0123456789"#.to_string();
    let widened_text = widened.snapshot_toml();
    toml::from_str::<toml::Value>(&widened_text).expect("widened snapshot parses as TOML");
    let widened_params: Vec<&str> = widened_text
        .split_once("\n[params]\n")
        .expect("[params] table")
        .1
        .lines()
        .collect();
    assert_eq!(widened_params.len(), base_params.len());
    assert_ne!(widened_params[0], base_params[0]);
    assert_eq!(&widened_params[1..], &base_params[1..]);
}
