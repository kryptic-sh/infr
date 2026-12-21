use super::*;

pub(super) fn tuning_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("src/tuning")
}

/// Every fixture device, in file order.
pub(crate) fn fixtures() -> Vec<(String, DeviceFacts)> {
    let text = std::fs::read_to_string(tuning_dir().join("fixtures.toml")).expect("fixtures.toml");
    let doc: toml::Table = toml::from_str(&text).expect("fixtures.toml parses");
    doc["device"]
        .as_array()
        .expect("[[device]]")
        .iter()
        .map(|d| {
            let t = d.as_table().expect("a device is a table");
            let s = |k: &str| t[k].as_str().unwrap_or_else(|| panic!("{k}")).to_string();
            let n = |k: &str| u32::try_from(t[k].as_integer().expect(k)).expect(k);
            let b = |k: &str| t[k].as_bool().expect(k);
            assert!(
                t.contains_key("measured") && t.contains_key("source"),
                "{}",
                s("id")
            );
            let arch = super::arch_from_name(&s("arch")).expect("a known arch name");
            (
                s("id"),
                DeviceFacts {
                    name: s("name"),
                    vendor_id: n("vendor_id"),
                    device_id: n("device_id"),
                    driver: t
                        .get("driver")
                        .map(|v| v.as_str().expect("driver").to_string()),
                    driver_version: n("driver_version"),
                    arch: super::arch_name(arch),
                    integrated: b("integrated"),
                    compute_units: n("compute_units"),
                    subgroup_min: n("subgroup_min"),
                    subgroup_max: n("subgroup_max"),
                    wave64: b("wave64"),
                    max_shared_memory: n("max_shared_memory"),
                    matrix_units: b("matrix_units"),
                    dot_accelerated: b("dot_accelerated"),
                },
            )
        })
        .collect()
}

/// Each fixture's `tested` value, in file order: who has held that device class to the tolerance
/// gate (`docs/plan/20-reference-kernels.md` §3.3). Test-side only; it is not a device fact.
fn fixture_tested() -> Vec<(String, Option<String>)> {
    let text = std::fs::read_to_string(tuning_dir().join("fixtures.toml")).expect("fixtures.toml");
    let doc: toml::Table = toml::from_str(&text).expect("fixtures.toml parses");
    doc["device"]
        .as_array()
        .expect("[[device]]")
        .iter()
        .map(|d| {
            let t = d.as_table().expect("a device is a table");
            let id = t["id"].as_str().expect("id").to_string();
            let tested = t.get("tested").map(|v| {
                v.as_str()
                    .unwrap_or_else(|| panic!("{id}: `tested` is a string"))
                    .to_string()
            });
            (id, tested)
        })
        .collect()
}

/// Every fixture says whether its class is tested, with one of the three values.
#[test]
fn every_fixture_has_a_tested_value() {
    let all = fixture_tested();
    assert_eq!(all.len(), fixtures().len());
    let bad: Vec<String> = all
        .iter()
        .filter(|(_, t)| {
            !matches!(
                t.as_deref(),
                Some("maintainer") | Some("contributor") | Some("no")
            )
        })
        .map(|(id, t)| format!("{id}: {t:?}"))
        .collect();
    assert!(
        bad.is_empty(),
        "fixtures without `tested = \"maintainer\" | \"contributor\" | \"no\"`: {bad:?}"
    );
    // The untested classes plan 20 §3.3 names move to the reference values.
    for id in [
        "unknown",
        "intel-arc-a770-anv",
        "nvidia-rtx2080ti",
        "rx580-gcn-radv",
    ] {
        let t = all.iter().find(|(i, _)| i == id).map(|(_, t)| t.as_deref());
        assert_eq!(t, Some(Some("no")), "{id}");
    }
}

pub(crate) fn fixture(id: &str) -> DeviceFacts {
    fixtures()
        .into_iter()
        .find(|(i, _)| i == id)
        .unwrap_or_else(|| panic!("no fixture `{id}`"))
        .1
}

pub(super) fn resolve_fixture(id: &str, cfg: &Config) -> Resolved {
    resolve_with(&fixture(id), cfg, table::builtin(), None).expect("resolves")
}

/// The resolved set of fixture `id` under the default config — what a backend on that device
/// runs with. For other modules' tests.
pub(crate) fn fixture_tuning(id: &str) -> Tuning {
    resolve_fixture(id, &Config::default()).tuning
}

/// [`fixture_tuning`] under an environment layer of `pairs` (`INFR_*` name, value).
pub(crate) fn fixture_tuning_env(id: &str, pairs: &[(&str, &str)]) -> Tuning {
    resolve_fixture(id, &env_cfg(pairs)).tuning
}

pub(super) fn value_of(r: &Resolved, key: &str) -> (String, String) {
    let p = r
        .report
        .params
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no parameter `{key}` in the report"));
    (p.value.clone(), p.source.clone())
}

pub(super) fn env_cfg(pairs: &[(&str, &str)]) -> Config {
    let get = |k: &str| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    };
    let layer = infr_core::config::env::parse(&get).expect("env layer");
    Config::load_from_layers(&[layer])
}

pub(super) fn file_layer(text: &str) -> PartialConfig {
    infr_core::config::file::parse_str(text, Path::new("infr.toml"))
        .expect("config file")
        .0
}

pub(super) fn cli_layer(sets: &[&str]) -> PartialConfig {
    ConfigLayer::cli(&ConfigOverrides {
        sets: sets.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    })
    .expect("cli layer")
}

pub(super) fn env_layer(pairs: &[(&str, &str)]) -> PartialConfig {
    let get = |k: &str| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    };
    infr_core::config::env::parse(&get).expect("env layer")
}
