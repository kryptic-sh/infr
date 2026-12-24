use super::*;

/// The built-in table parses; every row has a unique id, names a vendor plus at least one more
/// match field, cites a complete source, and sets only real parameters to valid values.
#[test]
fn builtin_rows_are_well_formed() {
    let rows = table::parse(table::BUILTIN, "table.toml").expect("table.toml parses");
    assert!(!rows.is_empty(), "the table has rows to check");
    let mut ids: Vec<&str> = rows.iter().map(|r| r.id.as_str()).collect();
    ids.sort_unstable();
    let n = ids.len();
    ids.dedup();
    assert_eq!(n, ids.len(), "duplicate row ids");
    for r in &rows {
        assert!(r.matcher.vendor.is_some(), "row `{}` names no vendor", r.id);
        assert!(
            r.matcher.fields() >= 2,
            "row `{}` names only a vendor: it would retune every card of it",
            r.id
        );
        for f in table::SOURCE_FIELDS {
            assert!(
                r.source.iter().any(|(k, v)| k == f && !v.trim().is_empty()),
                "row `{}` cites no `source.{f}`",
                r.id
            );
            // A source still waiting on its measurement says so, and does not pass.
            assert!(
                !r.source
                    .iter()
                    .any(|(k, v)| k == f && v.contains("PENDING")),
                "row `{}`: `source.{f}` is still PENDING",
                r.id
            );
        }
        assert!(!r.params.is_empty(), "row `{}` sets nothing", r.id);
        for (k, v) in &r.params {
            let (p, _) = families::lookup(k).unwrap_or_else(|e| panic!("row `{}`: {e}", r.id));
            super::resolve::validate(p, v).unwrap_or_else(|e| panic!("row `{}`: `{k}` {e}", r.id));
        }
    }
}

/// An experimental kernel is off by default and no built-in row may select it. Its kernel names
/// and the tuning value that selects it start with `exp_` (`gemv.kq_warp_act = exp_int8`), so a row
/// that sets a value starting with `exp_` selects one. A bool parameter whose only effect is an
/// experimental kernel cannot be told apart by its value (`true`), so it must itself be named
/// `exp_…`: a row that sets a parameter whose name (the part after `family.`, before any
/// `@qualifier`) starts with `exp_` is refused the same way.
#[test]
fn no_builtin_row_selects_an_experimental_kernel() {
    let rows = table::parse(table::BUILTIN, "table.toml").expect("table.toml parses");
    let mut checked = 0;
    for r in &rows {
        for (k, v) in &r.params {
            let name = k.split_once('.').map_or(k.as_str(), |(_, n)| n);
            assert!(
                !name.starts_with("exp_"),
                "row `{}` sets the experimental parameter `{k}`",
                r.id
            );
            assert!(
                !v.trim().trim_matches('"').starts_with("exp_"),
                "row `{}` sets `{k}` to the experimental value `{v}`",
                r.id
            );
            checked += 1;
        }
    }
    assert!(checked > 0, "the built-in table has no parameters to check");
}

/// On every fixture device, with no environment and the default config, no parameter resolves to
/// an experimental value (one starting with `exp_`), and a parameter named `exp_…` stays at its
/// generic default and is not switched on. This reads the resolved report, so it also catches a
/// family default flipped to an experimental kernel, which the row scan above cannot see.
#[test]
fn no_parameter_resolves_to_an_experimental_kernel_on_any_device() {
    let mut devices = 0;
    let mut params = 0;
    let mut saw_kq_warp_act = false;
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        devices += 1;
        for p in &r.report.params {
            params += 1;
            saw_kq_warp_act |= p.key == "gemv.kq_warp_act";
            assert!(
                !p.value.starts_with("exp_"),
                "{id}: `{}` resolves to the experimental value `{}` ({})",
                p.key,
                p.value,
                p.source
            );
            let name = p.key.split_once('.').map_or(p.key.as_str(), |(_, n)| n);
            if name.starts_with("exp_") {
                assert!(
                    p.is_default() && !matches!(p.value.as_str(), "true" | "on" | "1"),
                    "{id}: experimental parameter `{}` resolves to `{}` ({})",
                    p.key,
                    p.value,
                    p.source
                );
            }
        }
    }
    assert!(devices > 0, "no fixture ran");
    assert!(params > 0, "no parameter was checked");
    assert!(saw_kq_warp_act, "`gemv.kq_warp_act` was not scanned");
}

/// No built-in row may match the device the table knows nothing about.
#[test]
fn no_row_matches_the_unknown_fixture() {
    let unknown = fixture("unknown");
    for r in table::builtin() {
        assert!(
            !r.matcher.matches(&unknown),
            "row `{}` matches `unknown`",
            r.id
        );
    }
    let resolved = resolve_fixture("unknown", &Config::default());
    assert!(resolved.report.rows.is_empty());
    assert!(
        resolved
            .report
            .params
            .iter()
            .all(|p| p.source == "default" || p.source == "fixed")
    );
}

/// Two built-in rows at the same level and specificity that both match a fixture must not set
/// the same parameter to different values: which one won would be file order, not intent.
#[test]
fn no_ambiguous_ties_on_any_fixture() {
    check_no_ties(table::builtin());
}

fn check_no_ties(rows: &[Row]) {
    for (id, facts) in fixtures() {
        let matched: Vec<&Row> = rows.iter().filter(|r| r.matcher.matches(&facts)).collect();
        for (i, a) in matched.iter().enumerate() {
            for b in &matched[i + 1..] {
                if a.matcher.is_device() != b.matcher.is_device()
                    || a.matcher.fields() != b.matcher.fields()
                {
                    continue;
                }
                for (k, va) in &a.params {
                    if let Some((_, vb)) = b.params.iter().find(|(kb, _)| kb == k) {
                        assert_eq!(
                            va, vb,
                            "rows `{}` and `{}` tie on fixture `{id}` and disagree on `{k}`",
                            a.id, b.id
                        );
                    }
                }
            }
        }
    }
}

/// The tie check is not vacuous: two equally specific rows that disagree fail it.
#[test]
#[should_panic(expected = "tie on fixture")]
fn a_disagreeing_tie_fails_the_tie_check() {
    let rows = table::parse(
        r#"
[[row]]
id = "a"
match = { vendor = "amd", driver = "AMD_PROPRIETARY" }
params = { "gemv_sg.rows" = 4 }
[[row]]
id = "b"
match = { vendor = "amd", integrated = false }
params = { "gemv_sg.rows" = 8 }
"#,
        "test",
    )
    .unwrap();
    check_no_ties(&rows);
}

/// A row that would match the unknown device (vendor `other` alone is not enough, but a row on
/// a field `unknown` shares — here its subgroup range — is) is caught.
#[test]
fn a_row_matching_unknown_is_caught() {
    let rows = table::parse(
        r#"
[[row]]
id = "too-broad"
match = { vendor = "other", subgroup_min = 32 }
params = { "gemv_sg.rows" = 4 }
"#,
        "test",
    )
    .unwrap();
    assert!(rows[0].matcher.matches(&fixture("unknown")));
}
