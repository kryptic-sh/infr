//! The tuning table's tests (`docs/plan/10-tunable-kernels.md` §3.6): the schema, the rows'
//! hygiene, parameter ranges, the resolution order and failure handling, the shader inventory, and
//! the snapshot of every fixture device's resolved set.

use std::path::{Path, PathBuf};

use infr_core::config::{Config, ConfigLayer, ConfigOverrides, PartialConfig};

use super::classes::{ShaderClass, SHADER_CLASSES};
use super::families::{self, Kind, Value, PARAMS};
use super::resolve::{resolve_with, Resolved};
use super::table::{self, Row};
use super::{DeviceFacts, Tuning};

// ── fixtures ─────────────────────────────────────────────────────────────────

fn tuning_dir() -> PathBuf {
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

fn resolve_fixture(id: &str, cfg: &Config) -> Resolved {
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

fn value_of(r: &Resolved, key: &str) -> (String, String) {
    let p = r
        .report
        .params
        .iter()
        .find(|p| p.key == key)
        .unwrap_or_else(|| panic!("no parameter `{key}` in the report"));
    (p.value.clone(), p.source.clone())
}

fn env_cfg(pairs: &[(&str, &str)]) -> Config {
    let get = |k: &str| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    };
    let layer = infr_core::config::env::parse(&get).expect("env layer");
    Config::load_from_layers(&[layer])
}

fn file_layer(text: &str) -> PartialConfig {
    infr_core::config::file::parse_str(text, Path::new("infr.toml"))
        .expect("config file")
        .0
}

fn cli_layer(sets: &[&str]) -> PartialConfig {
    ConfigLayer::cli(&ConfigOverrides {
        sets: sets.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    })
    .expect("cli layer")
}

fn env_layer(pairs: &[(&str, &str)]) -> PartialConfig {
    let get = |k: &str| {
        pairs
            .iter()
            .find(|(n, _)| *n == k)
            .map(|(_, v)| v.to_string())
    };
    infr_core::config::env::parse(&get).expect("env layer")
}

// ── the table ────────────────────────────────────────────────────────────────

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
    assert!(resolved
        .report
        .params
        .iter()
        .all(|p| p.source == "default" || p.source == "fixed"));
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

// ── parameters ───────────────────────────────────────────────────────────────

/// Every parameter resolves to a value of its type in its declared range on every fixture, and
/// its setter and getter agree (a parameter wired to the wrong field fails here).
#[test]
fn every_parameter_is_in_range_and_round_trips() {
    let mut keys: Vec<String> = PARAMS.iter().map(|p| p.key()).collect();
    let n = keys.len();
    keys.sort_unstable();
    keys.dedup();
    assert_eq!(n, keys.len(), "duplicate parameter keys");
    for (id, facts) in fixtures() {
        let r = resolve_with(&facts, &Config::default(), table::builtin(), None).unwrap();
        let mut i = 0;
        for p in PARAMS {
            for slot in families::slots(p) {
                let got = (p.get)(&r.tuning, slot);
                assert!(
                    p.ty.admits(&got),
                    "{id}: `{}` = {got} out of range",
                    p.key()
                );
                assert_eq!(
                    r.report.params[i].value,
                    got.to_string(),
                    "{id}: {}",
                    p.key()
                );
                // Write a different in-range value and read it back.
                if p.kind != Kind::Fixed {
                    let other = match (&got, p.ty) {
                        (Value::Bool(b), _) => Value::Bool(!b),
                        (Value::Uint(v), families::Ty::Set(s)) => {
                            Value::Uint(*s.iter().find(|&&x| x != *v).unwrap_or(v))
                        }
                        (Value::Uint(v), families::Ty::Uint { min, max }) => {
                            Value::Uint(if *v < max { v + 1 } else { min })
                        }
                        (Value::Text(t), families::Ty::Choice(words)) => Value::Text(
                            words
                                .iter()
                                .find(|w| **w != t.as_str())
                                .expect("a choice has more than one word")
                                .to_string(),
                        ),
                        (Value::Text(t), families::Ty::Schedule(_)) => {
                            // `auto` and the fixed values are always valid alternatives.
                            Value::Text(if t == "auto" {
                                "1".to_string()
                            } else {
                                "auto".to_string()
                            })
                        }
                        (Value::Text(_), _) => Value::Text("other".to_string()),
                        _ => unreachable!(),
                    };
                    let mut t = r.tuning.clone();
                    (p.set)(&mut t, slot, &other);
                    assert_eq!(
                        (p.get)(&t, slot),
                        other,
                        "{id}: `{}` setter/getter",
                        p.key()
                    );
                }
                i += 1;
            }
        }
        assert_eq!(i, r.report.params.len());
    }
}

// ── the defaults are today's rules, verbatim ─────────────────────────────────

/// The generic defaults and rows reproduce, on every fixture, exactly the value each migrated
/// rule computed before the table existed (copied here from the pre-table code), except the int8
/// coopmat K-quant GEMM on RDNA4 under the AMD proprietary driver, which a later row keeps off.
#[test]
fn defaults_are_the_pre_table_rules() {
    for (id, f) in fixtures() {
        let t = fixture_tuning(&id);
        // lib.rs's sg_pref rule.
        let sg = if f.subgroup_min <= 16 {
            16u32.max(f.subgroup_min)
        } else {
            32
        };
        assert_eq!(t.sg_pref, sg, "{id}");
        // adapter.rs's split_k_cu_for_driver + amd_proprietary_driver, and i8cm_kq_wanted's gate.
        let amd_prop = f.driver.as_deref() == Some("AMD_PROPRIETARY");
        assert_eq!(t.split_k_scale_by_cu, amd_prop, "{id}");
        // Except on RDNA4, where `amd-proprietary-rdna4-i8cm-kq-off` (added after the table)
        // keeps the int8 coopmat KQ path off until it is measured there.
        assert_eq!(t.i8cm_kq_enabled, amd_prop && f.arch != "AmdRdna4", "{id}");
        assert_eq!(
            (t.split_k_fixed_grid, t.split_k_fill_per_cu),
            (128, 4),
            "{id}"
        );
        assert_eq!(t.i8cm_kq_l_fill_per_cu, 2, "{id}");
        // recorder.rs's mmv_o4 and adapter.rs's mmv_mw / mrow_arm int8 entry thresholds.
        assert_eq!(t.mmv_mw_min_elems, 0, "{id}");
        assert_eq!(
            (
                t.mmv_mrow_min_elems,
                t.mmv_mrow_min_m,
                t.mmv_mrow_max_out_f,
                t.mmv_mrow_wide_out_f_max,
                t.mmv_mrow_m16_wide_out_f_max,
            ),
            (
                0,
                2,
                65536,
                65536,
                if id == "mx550-nvidia" { 8192 } else { 65536 },
            ),
            "{id}"
        );
        assert_eq!(
            (t.mmv_o4_max_in_f, t.mmv_o4_all_widths),
            (2048, f.integrated),
            "{id}"
        );
        // The per-format int8 decode set defaults to all 12 formats (`DEFAULT_DECODE_INT8`),
        // except where `radv-rdna4-q4k-decode-float` turns Q4_K off on RDNA4 under RADV.
        assert_eq!(
            decode_int8_set(&t),
            if id == "rx9060xt-radv" {
                DEFAULT_DECODE_INT8_NO_Q4K.to_vec()
            } else {
                DEFAULT_DECODE_INT8.to_vec()
            },
            "{id}"
        );
        // The defaults the old read sites used, which their config fields held.
        assert_eq!(t.gemv_variant.as_deref(), Some("reg"), "{id}");
        assert!(t.gemv_rm_enabled, "{id}");
        assert_eq!(
            (t.gemv_rm_rows, t.gemv_rm_min_out, t.gemv_rm_max_out),
            (2, 2048, usize::MAX),
            "{id}"
        );
        assert!(t.gemv_sg_enabled && t.gemv_id_sg_enabled, "{id}");
        assert_eq!(
            (t.gemv_sg_rows, t.gemv_sg_min_out, t.gemv_sg_max_out),
            (2, 2048, 8192),
            "{id}"
        );
        // The family default holds on every device, integrated RADV included: no row moves it.
        let xe1_anv_igpu = f.arch == "IntelXe1"
            && f.driver.as_deref() == Some("INTEL_OPEN_SOURCE_MESA")
            && f.integrated;
        let rdna2_amdwin_igpu =
            f.arch == "AmdRdna2" && f.driver.as_deref() == Some("AMD_PROPRIETARY") && f.integrated;
        let mx550 = f.driver.as_deref() == Some("NVIDIA_PROPRIETARY") && f.device_id == 0x1f9f;
        assert_eq!(t.flash_min_rows, 8, "{id}");
        assert_eq!(t.flash_min_head_rows, 64, "{id}");
        assert_eq!(
            t.flash_min_kv_deep,
            if xe1_anv_igpu || rdna2_amdwin_igpu {
                1024
            } else {
                8192
            },
            "{id}"
        );
        assert!(t.mmv_q4k_packed_meta, "{id}");
        // Off by default; on only where the table's measured rows say so.
        assert_eq!(t.mmv_mrow_untiled_int8, id == "intel-rplu-igpu-anv", "{id}");
        assert_eq!(t.attn_nc_fa_gqa_heads, 2, "{id}");
        assert_eq!(t.attn_nc_fa_rows, 32, "{id}");
        assert_eq!(t.attn_mrows_mode, super::AttnMrowsMode::Auto, "{id}");
        assert_eq!(t.attn_mrows_gqa_heads, 1, "{id}");
        assert_eq!(
            t.attn_mrows_subgroup,
            if xe1_anv_igpu { 16 } else { 32 },
            "{id}"
        );
        assert_eq!(
            (t.attn_mrows_min_rows, t.attn_mrows_min_kv),
            if xe1_anv_igpu {
                (2, 2048)
            } else if rdna2_amdwin_igpu {
                (4, 2048)
            } else if mx550 {
                (2, 1024)
            } else {
                (12, 8192)
            },
            "{id}"
        );
        // recorder.rs's flash tile pick; the row `radv-rdna4-flash-bm32` forces 32 rows there.
        let rdna4_radv = f.arch == "AmdRdna4" && f.driver.as_deref() == Some("MESA_RADV");
        assert_eq!(t.flash_force_bm32, rdna4_radv, "{id}");
        // `radv-rdna4-flash-sg-rows` (RDNA4 RADV), `radv-rdna3-flash-sg-rows` (discrete RDNA3
        // RADV) and `amd-proprietary-rdna3-flash-sg-rows` (discrete RDNA3 AMD Windows) take
        // attn_flash_sg; `radv-rdna3-flash-gqa-fold` and `amd-proprietary-rdna3-flash-gqa-fold`
        // take GQA-folded flash prefill on discrete RDNA3.
        let rdna3_discrete = f.arch == "AmdRdna3"
            && matches!(f.driver.as_deref(), Some("MESA_RADV" | "AMD_PROPRIETARY"))
            && !f.integrated;
        assert_eq!(t.flash_sg_rows, rdna4_radv || rdna3_discrete, "{id}");
        assert_eq!(t.flash_gqa_fold, rdna3_discrete, "{id}");
        // The family default; `radv-rdna3-flash-row-own` (RADV) and
        // `amd-proprietary-rdna3-flash-row-own` (the AMD Windows driver) take the accumulator-O
        // prefill on the discrete RDNA3 parts they were measured on (bit-identical output).
        assert_eq!(t.flash_row_own, rdna3_discrete, "{id}");
        assert_eq!(t.moe_small_m, 8, "{id}");
        // The per-route int8 switches turn a route off alone; their defaults are the routes every
        // measured device runs, so all four are on.
        assert!(t.gemm_mmq, "{id}");
        assert!(t.mmv_mrow_enabled, "{id}");
        assert!(t.moe_int8_experts, "{id}");
        assert!(t.mmv_decode_enabled, "{id}");
        assert_eq!(t.canvas_chunks, 3, "{id}");
        assert_eq!((t.flash.splits, t.pv.splits), (0, 0));
        assert!(t.rmsnorm_wide && t.rmsnorm_wide_min_dim == 2048);
    }
}

/// `AttnSplit::count` at the defaults is the pre-table flash and PV split formulas, at every
/// shape in a sweep that crosses each of their thresholds.
#[test]
fn split_policy_matches_the_pre_table_formulas() {
    let t = fixture_tuning("rx7900xtx-amdwin");
    let old_flash = |base_wg: u32, kv_len: usize| -> u32 {
        if base_wg >= 1024 || kv_len < 4096 {
            1u32
        } else {
            (2048 / base_wg.max(1))
                .clamp(2, 8)
                .min((kv_len / 2048).max(1) as u32)
        }
    };
    let old_pv = |pv_base_wg: u32, kv_pad: u32| -> u32 {
        if pv_base_wg >= 1024 || kv_pad < 4096 {
            1u32
        } else {
            (2048 / pv_base_wg.max(1))
                .clamp(2, 8)
                .min(kv_pad / 2048)
                .max(1)
        }
    };
    for base in [0u32, 1, 2, 7, 64, 255, 256, 257, 511, 1023, 1024, 4096] {
        for kv in [
            0u32,
            1,
            2047,
            2048,
            4095,
            4096,
            4097,
            6144,
            8192,
            16384,
            65536,
            1 << 20,
        ] {
            assert_eq!(
                t.flash.count(base, kv),
                old_flash(base, kv as usize),
                "{base} {kv}"
            );
            assert_eq!(t.pv.count(base, kv), old_pv(base, kv), "{base} {kv}");
        }
    }
    // A fixed count wins over the policy.
    let fixed = super::AttnSplit {
        splits: 3,
        ..t.flash
    };
    assert_eq!(fixed.count(1, 1), 3);
}

// ── resolution order and failure handling ────────────────────────────────────

fn rows(text: &str) -> Vec<Row> {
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

/// The generic `mmv_mw.decode_int8` default set: all 14 `MMV_MW_DTYPES` formats, in order.
const DEFAULT_DECODE_INT8: &[infr_core::DType] = {
    use infr_core::DType::*;
    &[
        Q4K, Q6K, Q2K, Q3K, Q5K, Q8_0, Q4_0, Q5_0, Q4_1, Q5_1, Iq4Nl, Iq4Xs, Q2_0, Pq2_0,
    ]
};

/// [`DEFAULT_DECODE_INT8`] without Q4_K: what the row `radv-rdna4-q4k-decode-float` leaves.
const DEFAULT_DECODE_INT8_NO_Q4K: &[infr_core::DType] = {
    use infr_core::DType::*;
    &[
        Q6K, Q2K, Q3K, Q5K, Q8_0, Q4_0, Q5_0, Q4_1, Q5_1, Iq4Nl, Iq4Xs, Q2_0, Pq2_0,
    ]
};

/// The formats `t` puts on the int8 decode tier, in `MMV_MW_DTYPES` order.
fn decode_int8_set(t: &Tuning) -> Vec<infr_core::DType> {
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

// ── the report ───────────────────────────────────────────────────────────────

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

/// [`AttnSplit::fold_count`] raises the split count past [`super::ATTN_PREFILL_MAX_SPLITS`] up to
/// [`super::FLASH_FOLD_MAX_SPLITS`] to refill a shrunken GQA-folded grid across `compute_units`,
/// aligns the split count to full CU waves (capping at max(2, two waves)), honors
/// an explicit `splits` pin, and respects the minimum keys-per-split floor.
#[test]
fn fold_count_raises_splits_for_shrunken_grid() {
    use super::FLASH_FOLD_MAX_SPLITS;
    let t = fixture_tuning("rx7900xtx-amdwin");
    // `attn_flash.fold_max_splits` / `attn_flash.fold_kv_per_split` resolve to 32 / 256.
    let (maxs, kvps) = (t.flash_fold_max_splits, t.flash_fold_kv_per_split);
    assert_eq!((maxs, kvps), (FLASH_FOLD_MAX_SPLITS, 256));
    let mut split = t.flash;
    assert_eq!(split.splits, 0);
    // On 96 CUs:
    // - 4 base WGs (MoE pp8 at BM=64): step = 24 → 24 splits (96 WGs = 1 × 96 CUs, no tail wave).
    // - 8 base WGs (MoE pp8 at BM=32 / 8B pp2,pp4 / 1.7B pp16): 24 splits (192 WGs = 2 × 96 CUs).
    // - 16 base WGs (1.7B pp32 at BM=32): 12 splits (192 WGs = 2 × 96 CUs).
    assert_eq!(split.fold_count(4, 16_384, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(4, 32_768, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(8, 16_384, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(8, 32_768, 96, maxs, kvps), 24);
    assert_eq!(split.fold_count(16, 32_768, 96, maxs, kvps), 12);
    // 68-SM device (RTX 2080 Ti): 8 base WGs → 17 splits (136 WGs = 2 × 68 SMs).
    assert_eq!(split.fold_count(8, 32_768, 68, maxs, kvps), 17);
    // 32-CU device (RX 9060 XT): 8 base WGs → 8 splits (64 WGs = 2 × 32 CUs).
    assert_eq!(split.fold_count(8, 32_768, 32, maxs, kvps), 8);
    // Small CU count and `base >= cu` stay monotonic at 2 splits (no jump back to 32).
    assert_eq!(split.fold_count(8, 32_768, 2, maxs, kvps), 2);
    assert_eq!(split.fold_count(32, 32_768, 32, maxs, kvps), 2);
    assert_eq!(split.fold_count(33, 32_768, 32, maxs, kvps), 2);
    // Short kv span clamps to kv / FLASH_FOLD_MIN_KV_PER_SPLIT (256) without snapping to 0.
    assert_eq!(split.fold_count(4, 2_048, 96, maxs, kvps), 8);
    // Unknown CU count (0) still uses target_wg / base_wg.
    assert_eq!(
        split.fold_count(4, 32_768, 0, maxs, kvps),
        FLASH_FOLD_MAX_SPLITS
    );
    // When target_wg is small, compute_units / base_wg still drives the raise.
    split.target_wg = 16;
    assert_eq!(split.fold_count(4, 32_768, 96, maxs, kvps), 24);
    // `attn_flash.fold_max_splits` caps the raise (unknown CU count: the aim alone), and
    // `attn_flash.fold_kv_per_split` raises the keys-per-split floor.
    let split = fixture_tuning("rx7900xtx-amdwin").flash;
    assert_eq!(split.fold_count(4, 32_768, 0, 16, kvps), 16);
    assert_eq!(split.fold_count(4, 32_768, 0, 64, kvps), 64);
    assert_eq!(split.fold_count(4, 2_048, 96, maxs, 1024), 2);
    let mut split = split;
    // Explicit `splits` pin overrides the policy.
    split.splits = 6;
    assert_eq!(split.fold_count(4, 32_768, 96, maxs, kvps), 6);
}

/// Each fixture's resolved set (rendered as unpadded TOML under the default config) matches its
/// checked-in snapshot. A table change that moves a value on hardware it does not name fails
/// here. Regenerate with `INFR_TUNING_SNAPSHOT_UPDATE=1` and review the diff.
#[test]
fn fixture_snapshots() {
    let dir = tuning_dir().join("snapshots");
    let update = std::env::var_os("INFR_TUNING_SNAPSHOT_UPDATE").is_some();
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

// ── the shader inventory ─────────────────────────────────────────────────────

/// Every `.comp` source has a class, every class entry names a source, and each assignment
/// agrees with what the source uses: class 4 exactly the cooperative-matrix kernels, class 2
/// only kernels with subgroup operations, class 5 none with any.
#[test]
fn every_shader_is_classified() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders");
    let mut found: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| {
            let p = e.unwrap().path();
            (p.extension()? == "comp").then(|| p.file_stem()?.to_str().map(str::to_string))?
        })
        .collect();
    found.sort_unstable();
    assert!(
        found.len() > 100,
        "the shader scan found {} files",
        found.len()
    );
    let listed: Vec<&str> = SHADER_CLASSES.iter().map(|(n, _)| *n).collect();
    let missing: Vec<&String> = found
        .iter()
        .filter(|f| !listed.contains(&f.as_str()))
        .collect();
    assert!(
        missing.is_empty(),
        "shaders with no class in tuning/classes.rs: {missing:?}"
    );
    let stale: Vec<&&str> = listed
        .iter()
        .filter(|l| !found.iter().any(|f| f == *l))
        .collect();
    assert!(
        stale.is_empty(),
        "classes.rs names shaders that do not exist: {stale:?}"
    );
    for (name, class) in SHADER_CLASSES {
        let src = std::fs::read_to_string(dir.join(format!("{name}.comp"))).unwrap();
        let code = strip_comments(&src);
        let coopmat = code.contains("coopmat") || code.contains("GL_KHR_cooperative_matrix");
        let subgroup = uses_subgroup_ops(&code);
        match class {
            ShaderClass::C4 => assert!(coopmat, "{name}: class 4 but no cooperative matrix"),
            _ => assert!(
                !coopmat,
                "{name}: uses cooperative matrix but is not class 4"
            ),
        }
        match class {
            ShaderClass::C2 => assert!(subgroup, "{name}: class 2 but no subgroup operation"),
            ShaderClass::C5a | ShaderClass::C5b => {
                assert!(!subgroup, "{name}: class 5 but uses subgroup operations")
            }
            _ => {}
        }
    }
}

fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut rest = src;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("//") {
            rest = r.find('\n').map_or("", |i| &r[i..]);
        } else if let Some(r) = rest.strip_prefix("/*") {
            rest = r.find("*/").map_or("", |i| &r[i + 2..]);
        } else {
            let c = rest.chars().next().unwrap();
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// A subgroup builtin, a `subgroup*(` operation, or one of `wave64.glsl`'s `w64_*(` wrappers.
fn uses_subgroup_ops(code: &str) -> bool {
    if code.contains("gl_Subgroup") || code.contains("gl_NumSubgroups") {
        return true;
    }
    let call_after = |prefix: &str| {
        code.match_indices(prefix).any(|(i, _)| {
            let before_ok = i == 0
                || !code[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
            let tail = &code[i + prefix.len()..];
            let ident_end = tail
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(tail.len());
            before_ok && ident_end > 0 && tail[ident_end..].trim_start().starts_with('(')
        })
    };
    call_after("subgroup") || call_after("w64_")
}

/// The inventory check is not vacuous: a class-5 assignment for a kernel that uses subgroup
/// operations, and a class-4 assignment for a kernel with no cooperative matrix, are both caught.
#[test]
fn the_inventory_checks_can_fail() {
    let rms = strip_comments(
        &std::fs::read_to_string(
            Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/rmsnorm.comp"),
        )
        .unwrap(),
    );
    assert!(uses_subgroup_ops(&rms));
    let add = strip_comments(
        &std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("shaders/add.comp"))
            .unwrap(),
    );
    assert!(!uses_subgroup_ops(&add) && !add.contains("coopmat"));
}

// ── declared ranges against what the code downstream can hold ────────────────

/// Every bounded parameter refuses the first value past its bound, naming the key: the bounds
/// are what the code after it can hold (the 8-split partials scratch, the watchdog-safe MoE
/// small-batch ceiling, divisors that must not be 0, the builds that exist).
#[test]
fn values_past_each_bound_are_refused() {
    let facts = fixture("rx7900xtx-amdwin");
    let cases: &[(&str, &str, &str)] = &[
        ("attn_flash.splits", "9", "0..=8"),
        ("attn_pv.splits", "9", "0..=8"),
        ("attn_flash.max_splits", "9", "2..=8"),
        ("attn_pv.max_splits", "9", "2..=8"),
        ("attn_pv.max_splits", "64", "2..=8"),
        ("attn_flash.max_splits", "1", "2..=8"),
        ("attn_pv.max_splits", "1", "2..=8"),
        ("attn_flash.kv_per_split", "0", "1..="),
        ("attn_pv.kv_per_split", "0", "1..="),
        ("attn_canvas.chunks", "0", "1..="),
        ("moe.small_m", "65", "0..=64"),
        ("memory.wddm_budget_pct", "0", "1..=100"),
        ("memory.wddm_budget_pct", "101", "1..=100"),
        ("memory.guard_headroom_mib", "4097", "0..=4096"),
        ("memory.post_kv_reserve_mib", "4097", "0..=4096"),
        ("memory.weight_overhead_bp", "10001", "0..=10000"),
        ("memory.block_min_mib", "0", "1..=4096"),
        ("memory.block_max_mib", "4097", "1..=4096"),
        ("memory.retain_mib", "65537", "0..=65536"),
        ("memory.act_pool_max_mib", "0", "1..=4096"),
        ("memory.act_pool_max_mib", "4097", "1..=4096"),
        ("device.sg_pref", "64", "16 or 32"),
        ("mmv_mw.decode_int8", "2", "true or false"),
        ("mmv_mw.decode_int8@q4_k", "maybe", "true or false"),
        ("gemv.variant", "bogus", "reg|sg|dbuf|wg128|none"),
        ("gemv.variant", "REG", "reg|sg|dbuf|wg128|none"),
    ];
    for (key, bad, range) in cases {
        let e = resolve_with(
            &facts,
            &env_cfg(&[("INFR_TUNE", &format!("{key}={bad}"))]),
            &[],
            None,
        )
        .err()
        .unwrap_or_else(|| panic!("`{key}={bad}` was accepted"));
        assert!(e.contains(key) && e.contains(range), "{key}={bad}: {e}");
    }
    // The values at each bound are accepted.
    for ok in [
        "attn_flash.splits=8",
        "attn_pv.splits=8",
        "attn_pv.max_splits=8",
        "moe.small_m=64",
        "memory.wddm_budget_pct=1",
        "memory.wddm_budget_pct=100",
        "memory.guard_headroom_mib=0",
        "memory.guard_headroom_mib=4096",
        "memory.post_kv_reserve_mib=0",
        "memory.post_kv_reserve_mib=4096",
        "memory.block_min_mib=1",
        "memory.block_max_mib=4096",
        "memory.retain_mib=0",
        "memory.retain_mib=65536",
        "memory.act_pool_max_mib=1",
        "memory.act_pool_max_mib=4096",
        "mmv_mw.decode_int8@iq4_nl=off",
        "gemv.variant=none",
        "gemv.variant=wg128",
    ] {
        resolve_with(&facts, &env_cfg(&[("INFR_TUNE", ok)]), &[], None)
            .unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
    // The split bounds ARE the scratch the adapter sizes.
    for key in ["attn_flash.splits", "attn_pv.splits"] {
        assert_eq!(
            families::find(key).unwrap().ty.describe(),
            format!("0..={}", super::ATTN_PREFILL_MAX_SPLITS)
        );
    }
}

/// With every parameter at its most aggressive in-range value, the split policy still never
/// asks for more partials than the scratch holds (the review's `max_splits=64,target_wg=100000`
/// is now refused, and the largest accepted set stays inside).
#[test]
fn split_policy_stays_inside_the_scratch_at_the_extremes() {
    let cfg = env_cfg(&[(
        "INFR_TUNE",
        "attn_pv.max_splits=8,attn_pv.target_wg=4294967295,attn_pv.min_kv=0,attn_pv.kv_per_split=1,\
         attn_pv.full_wg=4294967295,attn_flash.max_splits=8,attn_flash.target_wg=4294967295",
    )]);
    let t = resolve_with(&fixture("unknown"), &cfg, &[], None)
        .unwrap()
        .tuning;
    for base in [0u32, 1, 2, 100, 1 << 20] {
        for kv in [0u32, 1, 4096, 1 << 30] {
            assert!(t.pv.count(base, kv) <= super::ATTN_PREFILL_MAX_SPLITS);
            assert!(t.flash.count(base, kv) <= super::ATTN_PREFILL_MAX_SPLITS);
        }
    }
    let e = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[(
            "INFR_TUNE",
            "attn_pv.max_splits=64,attn_pv.target_wg=100000",
        )]),
        &[],
        None,
    )
    .unwrap_err();
    assert!(e.contains("attn_pv.max_splits"), "{e}");
}

/// The dispatch-side guard: a split count past the scratch panics instead of writing past it.
#[test]
#[should_panic(expected = "outside 1..=8")]
fn a_split_count_past_the_scratch_panics() {
    let t = fixture_tuning("unknown");
    super::AttnSplit {
        splits: super::ATTN_PREFILL_MAX_SPLITS + 1,
        ..t.flash
    }
    .count(1, 1);
}

/// The subgroup width the report (and its hash) carries is the one IN USE:
/// `INFR_TUNE=device.sg_pref=16` on a device that cannot pin 16 resolves to 32, and says why; where
/// 16 is pinnable it stays 16.
#[test]
fn an_unpinnable_sg_pref_reports_the_width_in_use() {
    let r = resolve_with(
        &fixture("unknown"),
        &env_cfg(&[("INFR_TUNE", "device.sg_pref=16")]),
        &[],
        None,
    )
    .unwrap();
    let (v, src) = value_of(&r, "device.sg_pref");
    assert_eq!(v, "32");
    assert!(
        src.contains("INFR_TUNE") && src.contains("cannot pin 16"),
        "{src}"
    );
    assert_eq!(r.tuning.sg_pref, 32);
    let plain = resolve_with(&fixture("unknown"), &Config::default(), &[], None).unwrap();
    assert_eq!(
        r.report.hash(),
        plain.report.hash(),
        "the hash is of the width in use"
    );
    let r = resolve_with(
        &fixture("intel-arc-a770-anv"),
        &env_cfg(&[("INFR_TUNE", "device.sg_pref=16")]),
        &[],
        None,
    )
    .unwrap();
    assert_eq!(value_of(&r, "device.sg_pref").0, "16");
}

/// `attn_mrows.subgroup` 16 is the width in use only where the device can pin 16: the Intel parts
/// do, the NVIDIA MX550 (fixed 32), the wave64-only RX 580 (range [64, 64]) and a device with no
/// known range do not, and take 32 whatever the setting, with the reason in the source. A device
/// that claims a pinnable range but runs the wave64 path takes 32 too, since that path pins 64 for
/// every pipeline. With no rows every device resolves 32; with the built-in table integrated Intel
/// Xe1 under Mesa ANV takes 16 from `intel-xe-lp-anv-integrated-mrows-sg16` (overridable to 32)
/// and every other fixture stays at 32.
#[test]
fn attn_mrows_subgroup_16_falls_back_where_it_cannot_be_pinned() {
    let ask = |facts: &DeviceFacts| {
        resolve_with(
            facts,
            &env_cfg(&[("INFR_TUNE", "attn_mrows.subgroup=16")]),
            &[],
            None,
        )
        .unwrap()
    };
    for (id, want) in [
        ("intel-rplu-igpu-anv", 16),
        ("intel-arc-a770-anv", 16),
        ("mx550-nvidia", 32),
        ("rx580-gcn-radv", 32),
        ("unknown", 32),
    ] {
        let r = ask(&fixture(id));
        assert_eq!(r.tuning.attn_mrows_subgroup, want, "{id}");
        let (v, src) = value_of(&r, "attn_mrows.subgroup");
        assert_eq!(v, want.to_string(), "{id}");
        assert_eq!(src.contains("cannot pin 16"), want == 32, "{id}: {src}");
        let plain = resolve_with(&fixture(id), &Config::default(), &[], None).unwrap();
        assert_eq!(plain.tuning.attn_mrows_subgroup, 32, "{id}");
        let builtin = resolve_fixture(id, &Config::default());
        let builtin_want = if id == "intel-rplu-igpu-anv" { 16 } else { 32 };
        assert_eq!(builtin.tuning.attn_mrows_subgroup, builtin_want, "{id}");
        let (bv, bsrc) = value_of(&builtin, "attn_mrows.subgroup");
        assert_eq!(bv, builtin_want.to_string(), "{id}");
        if id == "intel-rplu-igpu-anv" {
            assert_eq!(bsrc, "row intel-xe-lp-anv-integrated-mrows-sg16", "{id}");
        }
    }
    let back_to_32 = resolve_fixture(
        "intel-rplu-igpu-anv",
        &env_cfg(&[("INFR_TUNE", "attn_mrows.subgroup=32")]),
    );
    assert_eq!(back_to_32.tuning.attn_mrows_subgroup, 32);
    let mut no_range = fixture("intel-rplu-igpu-anv");
    no_range.subgroup_min = 0;
    no_range.subgroup_max = 0;
    let r = resolve_with(&no_range, &Config::default(), table::builtin(), None).unwrap();
    assert_eq!(r.tuning.attn_mrows_subgroup, 32, "no subgroup range (row)");
    let (v, src) = value_of(&r, "attn_mrows.subgroup");
    assert_eq!(v, "32", "no subgroup range (row)");
    assert!(
        src.contains("[0, 0] cannot pin 16"),
        "no subgroup range (row): {src}"
    );
    let r = ask(&no_range);
    assert_eq!(r.tuning.attn_mrows_subgroup, 32, "no subgroup range");
    let (v, src) = value_of(&r, "attn_mrows.subgroup");
    assert_eq!(v, "32", "no subgroup range");
    assert!(
        src.contains("[0, 0] cannot pin 16"),
        "no subgroup range: {src}"
    );
    let mut wave64 = fixture("intel-rplu-igpu-anv");
    wave64.wave64 = true;
    let r = ask(&wave64);
    assert_eq!(r.tuning.attn_mrows_subgroup, 32, "wave64");
    let (v, src) = value_of(&r, "attn_mrows.subgroup");
    assert_eq!(v, "32", "wave64");
    assert!(
        src.contains("wave64 path") && src.contains("cannot pin 16"),
        "wave64: {src}"
    );
}

// ── precedence edge cases ────────────────────────────────────────────────────

/// The resolver and `TuneMap::value_for` (which `infr tune check` reads the user's tuning with)
/// apply the same entries in the same order: for configs that mix levels, qualified and
/// unqualified keys, and repeated keys within one level, every slot an entry reaches resolves to
/// the value `value_for` reads for it.
#[test]
fn the_resolver_and_value_for_agree() {
    let pin = |cfg: &mut Config, key: &str, value: &str| cfg.kernels.vulkan.tune.pin(key, value);
    let mut mixed = Config::load_from_layers(&[
        file_layer(
            "[kernels.vulkan.tune]
\"mmv_mw.decode_int8@q6_k\" = false
\"mmv_mw.decode_int8\" = false
",
        ),
        env_layer(&[(
            "INFR_TUNE",
            "mmv_mw.decode_int8=true,moe.small_m=4,moe.small_m=16,attn_flash.splits=4",
        )]),
        cli_layer(&["kernels.vulkan.tune.mmv_mw.decode_int8@q4_k=false"]),
    ]);
    pin(&mut mixed, "attn_flash.splits", "2");
    // Within one level a qualified key applies after an unqualified one, wherever it is listed.
    let same_level = env_cfg(&[(
        "INFR_TUNE",
        "mmv_mw.decode_int8@q6_k=false,mmv_mw.decode_int8=true",
    )]);
    // A pin listed before a command-line setting still wins, by its level.
    let mut pin_first = Config::default();
    pin(&mut pin_first, "mmv_mw.decode_int8", "false");
    pin_first.kernels.vulkan.tune.entries.extend(
        cli_layer(&["kernels.vulkan.tune.mmv_mw.decode_int8=true"])
            .kernels
            .vulkan
            .tune
            .unwrap()
            .entries,
    );
    let mut compared = 0;
    for cfg in [&mixed, &same_level, &pin_first] {
        let r = resolve_with(&fixture("unknown"), cfg, &[], None).unwrap();
        for p in &r.report.params {
            if let Some(want) = cfg.kernels.vulkan.tune.value_for(&p.key) {
                assert_eq!(p.value, want, "{}: {:?}", p.key, cfg.kernels.vulkan.tune);
                compared += 1;
            }
        }
    }
    assert!(compared >= 10, "only {compared} slots compared");
    // The cases the configs exist for, read the same way both sides.
    assert_eq!(
        mixed
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q6_k"),
        Some("true")
    );
    assert_eq!(
        mixed
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q4_k"),
        Some("false")
    );
    assert_eq!(
        mixed.kernels.vulkan.tune.value_for("moe.small_m"),
        Some("16")
    );
    assert_eq!(
        mixed.kernels.vulkan.tune.value_for("attn_flash.splits"),
        Some("2")
    );
    assert_eq!(
        same_level
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q6_k"),
        Some("false")
    );
    assert_eq!(
        pin_first
            .kernels
            .vulkan
            .tune
            .value_for("mmv_mw.decode_int8@q4_k"),
        Some("false")
    );
}

/// A code pin (`TuneMap::pin`, as the tolerance gate's float runs write `gemm_i8cm_kq.enabled =
/// false`) wins over the same parameter from `INFR_TUNE` and from `--set`, and over the table row
/// that turns it on, and is labelled as a pin.
#[test]
fn a_code_pin_wins_over_every_user_level() {
    let mut cfg = Config::load_from_layers(&[
        env_layer(&[("INFR_TUNE", "gemm_i8cm_kq.enabled=true")]),
        cli_layer(&["kernels.vulkan.tune.gemm_i8cm_kq.enabled=true"]),
    ]);
    assert!(
        resolve_fixture("rx7900xtx-amdwin", &cfg)
            .tuning
            .i8cm_kq_enabled
    );
    // The pin goes FIRST in the list, so it can only win by its level, not by coming last.
    let mut pinned = infr_core::config::TuneMap::default();
    pinned.pin("gemm_i8cm_kq.enabled", "false");
    pinned.entries.append(&mut cfg.kernels.vulkan.tune.entries);
    cfg.kernels.vulkan.tune = pinned;
    let r = resolve_fixture("rx7900xtx-amdwin", &cfg);
    assert!(!r.tuning.i8cm_kq_enabled);
    assert_eq!(
        value_of(&r, "gemm_i8cm_kq.enabled"),
        ("false".into(), "code pin gemm_i8cm_kq.enabled".into())
    );
}

/// Within one command line the whole-map spelling and per-key spellings of `tune` merge.
#[test]
fn tune_spellings_on_one_command_line_merge() {
    let cfg = Config::load_from_layers(&[cli_layer(&[
        "kernels.vulkan.tune.gemv_sg.rows=8",
        "kernels.vulkan.tune=moe.small_m=4",
    ])]);
    let r = resolve_with(&fixture("unknown"), &cfg, &[], None).unwrap();
    assert_eq!(value_of(&r, "gemv_sg.rows").0, "8");
    assert_eq!(value_of(&r, "moe.small_m").0, "4");
}

// ── row match keys ───────────────────────────────────────────────────────────

/// A row's driver must be a Vulkan driver id name (a typo would silently match nothing); the
/// vendor and arch were already checked.
#[test]
fn row_match_values_are_checked() {
    let bad = |m: &str| {
        table::parse(&format!("[[row]]\nid = \"x\"\nmatch = {{ {m} }}\n"), "t").unwrap_err()
    };
    assert!(bad("vendor = \"amd\", driver = \"AMD_PROPIETARY\"").contains("driver id name"));
    assert!(bad("vendor = \"amd\", arch = \"Rdna3\"").contains("architecture"));
    assert!(bad("vendor = \"ati\"").contains("vendor"));
    for ok in [
        "AMD_PROPRIETARY",
        "MESA_RADV",
        "NVIDIA_PROPRIETARY",
        "unreported",
    ] {
        table::parse(
            &format!("[[row]]\nid = \"x\"\nmatch = {{ vendor = \"amd\", driver = \"{ok}\" }}\n"),
            "t",
        )
        .unwrap_or_else(|e| panic!("{ok}: {e}"));
    }
}

/// The structural tie check over the rows themselves: no two built-in rows that one device could
/// both match, at the same level and specificity, set a parameter differently — whether or not
/// any fixture is that device.
#[test]
fn no_structural_ties_in_the_table() {
    let c = table::conflicts(table::builtin());
    assert!(c.is_empty(), "{c:#?}");
}

/// The structural check catches a tie no fixture exercises, and leaves rows that cannot meet.
#[test]
fn the_structural_tie_check_can_fail() {
    let rows = |a: &str, b: &str| {
        table::parse(
            &format!(
                "[[row]]\nid = \"a\"\nmatch = {{ {a} }}\nparams = {{ \"gemv_sg.rows\" = 4 }}\n\
                 [[row]]\nid = \"b\"\nmatch = {{ {b} }}\nparams = {{ \"gemv_sg.rows\" = 8 }}\n"
            ),
            "t",
        )
        .unwrap()
    };
    // No fixture is an integrated AMD on RADV with 40+ CUs, but one device could be both.
    assert_eq!(
        table::conflicts(&rows(
            "vendor = \"amd\", driver = \"MESA_RADV\"",
            "vendor = \"amd\", cu_min = 40"
        ))
        .len(),
        1
    );
    // Different drivers can never meet; different specificity is ordered, not tied.
    assert!(table::conflicts(&rows(
        "vendor = \"amd\", driver = \"MESA_RADV\"",
        "vendor = \"amd\", driver = \"AMD_PROPRIETARY\""
    ))
    .is_empty());
    assert!(table::conflicts(&rows(
        "vendor = \"amd\", driver = \"MESA_RADV\"",
        "vendor = \"amd\", driver = \"MESA_RADV\", integrated = true"
    ))
    .is_empty());
    assert!(table::conflicts(&rows(
        "vendor = \"amd\", cu_min = 40",
        "vendor = \"amd\", cu_max = 20"
    ))
    .is_empty());
    // Same-stage device rows with equal specificity conflict; device vs class do not.
    assert_eq!(
        table::conflicts(&rows("name = \"7900\"", "device_id = 0x744c")).len(),
        1
    );
    assert!(table::conflicts(&rows("vendor = \"amd\"", "device_id = 0x744c")).is_empty());
}

/// Inside a user's tuning file, a device row beats a class row regardless of row order or how many
/// match fields the class row names (matching built-in `ClassRow < DeviceRow`), while a user class
/// row still beats a built-in device row.
#[test]
fn user_tuning_file_device_row_beats_class_row_in_either_order() {
    let facts = fixture("rx7900xtx-amdwin");
    let builtin = rows(
        r#"
[[row]]
id = "builtin-dev"
match = { vendor = "amd", device_id = 0x744c }
params = { "gemv_sg.rows" = 8, "moe.small_m" = 16 }
"#,
    );
    let dev_row = r#"
[[row]]
id = "file-dev"
match = { device_id = 0x744c }
params = { "gemv_sg.rows" = 2 }
"#;
    // Class row names MORE match fields than `file-dev` — device stage still wins over class.
    let class_row = r#"
[[row]]
id = "file-class"
match = { vendor = "amd", arch = "AmdRdna3", integrated = false }
params = { "gemv_sg.rows" = 4, "moe.small_m" = 32 }
"#;
    let path = Path::new("user.toml");
    for file_toml in [
        format!("{dev_row}\n{class_row}"),
        format!("{class_row}\n{dev_row}"),
    ] {
        let file = rows(&file_toml);
        assert!(
            table::conflicts(&file).is_empty(),
            "device vs class rows in a user file are ordered, not tied"
        );
        let r = resolve_with(&facts, &Config::default(), &builtin, Some((path, file))).unwrap();
        assert_eq!(
            value_of(&r, "gemv_sg.rows"),
            (
                "2".into(),
                "tuning file user.toml device row file-dev".into()
            )
        );
        // The file's class row still overrides the built-in device row for params `file-dev` omits.
        assert_eq!(
            value_of(&r, "moe.small_m"),
            ("32".into(), "tuning file user.toml row file-class".into())
        );
    }
}

/// `device.llc_bytes` resolves a setting over a row over the default, 0, which stands for the
/// measured figure (settled on first read, `crate::llc`): a device row gives the card's published
/// figure and `INFR_TUNE` wins over it.
#[test]
fn llc_bytes_takes_a_setting_then_the_row_then_the_default() {
    let llc = |f: &DeviceFacts, cfg: &Config| {
        let r = resolve_with(f, cfg, table::builtin(), None).expect("resolves");
        let p = r
            .report
            .params
            .iter()
            .find(|p| p.key == "device.llc_bytes")
            .expect("reported");
        assert_eq!(p.value, r.tuning.llc_bytes.to_string());
        (r.tuning.llc_bytes, p.source.clone())
    };
    let none = Config::default();
    let default = (0, "default".to_string());

    // No row: the default, for the measurement to settle.
    assert_eq!(llc(&fixture("raphael-igpu-amdwin"), &none), default);
    // A row: the published figure.
    let row = "device row amd-proprietary-rx7900xtx-llc".to_string();
    assert_eq!(llc(&fixture("rx7900xtx-amdwin"), &none), (96 << 20, row));
    // The row bypassed: the default again.
    let mut off = Config::default();
    off.kernels.vulkan.tuning.disable = vec!["amd-proprietary-rx7900xtx-llc".to_string()];
    assert_eq!(llc(&fixture("rx7900xtx-amdwin"), &off), default);
    // A setting wins over a row and over the default.
    let set = env_cfg(&[("INFR_TUNE", "device.llc_bytes=12345")]);
    for id in ["rx7900xtx-amdwin", "raphael-igpu-amdwin"] {
        assert_eq!(
            llc(&fixture(id), &set),
            (12345, "env INFR_TUNE (device.llc_bytes)".to_string()),
            "{id}"
        );
    }

    // Each published row gives its card its figure on both drivers.
    for (id, want) in [
        ("rx7900xtx-amdwin", 96u64 << 20),
        ("rx7900xtx-radv", 96 << 20),
        ("rx9060xt-amdwin", 32 << 20),
        ("rx9060xt-radv", 32 << 20),
    ] {
        assert_eq!(llc(&fixture(id), &none).0, want, "{id}");
    }
    // The RX 7900 XT shares the XTX's PCI id with 84 CUs and a smaller cache, and the RX 9060 the
    // 9060 XT's with 28: neither takes the other card's figure.
    for (id, cus) in [("rx7900xtx-amdwin", 84), ("rx9060xt-radv", 28)] {
        let f = DeviceFacts {
            compute_units: cus,
            ..fixture(id)
        };
        assert_eq!(llc(&f, &none), default, "{id} at {cus} CUs");
    }
}

/// `attn_split.decode_gqa_heads` defaults to `2` across every device without a ladder row (RX
/// 9060 XT under RADV, Intel Xe1 under ANV, and NVIDIA MX550 carry device/class ladder rows), a
/// setting overrides it (with `auto`, a fixed value, or a ladder), a ladder round-trips
/// canonically, and a step or ladder the parameter cannot use is refused.
#[test]
fn decode_gqa_heads_defaults_to_2_and_takes_a_ladder() {
    let key = "attn_split.decode_gqa_heads";
    let none = Config::default();
    for id in [
        "raphael-igpu-radv",
        "rx7900xtx-amdwin",
        "rx9060xt-amdwin",
        "unknown",
    ] {
        let (v, src) = value_of(&resolve_fixture(id, &none), key);
        assert_eq!((v.as_str(), src.as_str()), ("2", "default"), "{id}");
    }
    // Devices with measured decode GQA ladders take them from their built-in rows, and `auto`
    // stays a setting.
    for (id, want, row_id) in [
        (
            "rx9060xt-radv",
            "2@0;4@4",
            "radv-rx9060xt-decode-gqa-ladder",
        ),
        (
            "intel-rplu-igpu-anv",
            "1@0;2@1",
            "intel-xe-lp-anv-integrated-decode-gqa-ladder",
        ),
        ("mx550-nvidia", "1@0;2@1", "nvidia-mx550-decode-gqa-ladder"),
    ] {
        let (v, src) = value_of(&resolve_fixture(id, &none), key);
        assert_eq!(v, want, "{id}");
        assert!(src.contains(row_id), "{id}: {src}");
    }
    // A setting wins over the default: fixed, `auto`, or a ladder.
    let set = env_cfg(&[("INFR_TUNE", "attn_split.decode_gqa_heads=1")]);
    assert_eq!(
        value_of(&resolve_fixture("rx7900xtx-amdwin", &set), key).0,
        "1"
    );
    let auto = env_cfg(&[("INFR_TUNE", "attn_split.decode_gqa_heads=auto")]);
    assert_eq!(
        value_of(&resolve_fixture("rx7900xtx-amdwin", &auto), key).0,
        "auto"
    );
    let row = env_cfg(&[("INFR_TUNE", "attn_split.decode_gqa_heads=1@0; 2@1.5;4@4")]);
    let (v, src) = value_of(&resolve_fixture("rx7900xtx-amdwin", &row), key);
    assert_eq!(v, "1@0;2@1.5;4@4");
    assert!(src.contains("INFR_TUNE"), "{src}");
    // A value the parameter cannot run is refused: a step outside {1,2,4}, and a ladder whose
    // thresholds do not ascend from 0.
    let p = families::find(key).expect("the parameter");
    assert!(super::resolve::validate(p, "3").is_err());
    assert!(super::resolve::validate(p, "1@0;3@1").is_err());
    assert!(super::resolve::validate(p, "1@0;2@0").is_err());
    assert!(super::resolve::validate(p, "auto").is_ok());
    assert!(super::resolve::validate(p, "1@0;2@1;4@4").is_ok());
}

/// The schedule type spells its ladder steps with `;`, the separator `Schedule::parse` and
/// `Display` use. The lists that carry a value (`INFR_TUNE`, `--set kernels.vulkan.tune=<list>`)
/// split their entries on `,`, so a range that showed `,` would teach a spelling they cannot
/// round-trip.
#[test]
fn the_schedule_range_spells_ladder_steps_with_a_semicolon() {
    let p = families::find("attn_split.decode_gqa_heads").expect("the parameter");
    let range = p.ty.describe();
    assert!(range.contains(";<value>@<threshold>"), "{range}");
    assert!(!range.contains(','), "{range}");
}

/// The tuning hash leaves out a measured figure at its default, so the same card, driver and
/// settings hash alike however the measurement came out, and covers it once a row or setting
/// gives it.
#[test]
fn the_hash_leaves_out_a_measured_figure() {
    let mut r = resolve_fixture("raphael-igpu-amdwin", &Config::default()).report;
    let before = r.hash();
    r.settle(
        "device.llc_bytes",
        "423332",
        "measured by the bandwidth sweep",
    );
    assert_eq!(r.hash(), before, "a measurement moved the hash");
    let set = resolve_fixture(
        "raphael-igpu-amdwin",
        &env_cfg(&[("INFR_TUNE", "device.llc_bytes=423332")]),
    )
    .report;
    assert_ne!(set.hash(), before, "a setting of the figure is not hashed");
    assert_eq!(families::MEASURED, &["device.llc_bytes"]);
}

/// `rows = false` is "generic defaults only": on AMD's proprietary driver it also turns off the
/// two rows that driver's GEMM choices come from, and the report says so.
#[test]
fn rows_off_drops_the_driver_rows_and_says_so() {
    let mut cfg = Config::default();
    cfg.kernels.vulkan.tuning.rows = false;
    let r = resolve_fixture("rx7900xtx-amdwin", &cfg);
    assert!(!r.tuning.i8cm_kq_enabled && !r.tuning.split_k_scale_by_cu);
    assert!(r.report.rows_off);
    let text = r.report.show();
    assert!(
        text.contains("rows: off") && text.contains("int8 cooperative-matrix"),
        "{text}"
    );
    assert!(r.report.list(None).contains("INFR_TUNE_NO_ROWS"));
}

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
}

/// `memory.wddm_budget_pct` is 85 on every device, except RDNA4 under the AMD Windows driver,
/// whose row raises it to 90; `INFR_TUNE` overrides the row.
#[test]
fn wddm_budget_pct_is_85_except_on_rdna4_under_the_amd_windows_driver() {
    for id in [
        "rx7900xtx-amdwin",
        "rx9060xt-radv",
        "mx550-nvidia",
        "unknown",
    ] {
        assert_eq!(fixture_tuning(id).wddm_budget_pct, 85, "{id}");
    }
    let r = resolve_fixture("rx9060xt-amdwin", &Config::default());
    assert_eq!(r.tuning.wddm_budget_pct, 90);
    assert_eq!(
        value_of(&r, "memory.wddm_budget_pct"),
        (
            "90".into(),
            "row amd-proprietary-rdna4-wddm-budget-90".into()
        )
    );
    assert_eq!(
        fixture_tuning_env(
            "rx9060xt-amdwin",
            &[("INFR_TUNE", "memory.wddm_budget_pct=100")]
        )
        .wddm_budget_pct,
        100
    );
}

/// `memory.guard_headroom_mib` and `memory.post_kv_reserve_mib` are the generic 256 MiB
/// (`VramInfo::default`'s reserves) on every device. `INFR_TUNE` overrides them.
#[test]
fn memory_reserves_are_generic_on_every_device() {
    let generic = crate::GENERIC_RESERVE >> 20;
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(u64::from(t.guard_headroom_mib), generic, "{id}");
        assert_eq!(u64::from(t.post_kv_reserve_mib), generic, "{id}");
    }
    let r = resolve_fixture("mx550-nvidia", &Config::default());
    assert_eq!(
        value_of(&r, "memory.guard_headroom_mib"),
        (generic.to_string(), "default".into())
    );
    assert_eq!(
        value_of(&r, "memory.post_kv_reserve_mib"),
        (generic.to_string(), "default".into())
    );
    assert_eq!(
        fixture_tuning_env(
            "mx550-nvidia",
            &[(
                "INFR_TUNE",
                "memory.guard_headroom_mib=16,memory.post_kv_reserve_mib=32"
            )]
        )
        .guard_headroom_mib,
        16
    );
    assert_eq!(
        fixture_tuning_env(
            "mx550-nvidia",
            &[("INFR_TUNE", "memory.post_kv_reserve_mib=32")]
        )
        .post_kv_reserve_mib,
        32
    );
}

/// `memory.weight_overhead_bp` is the generic 2% on every fixture device but the MX550, whose row
/// sets 31, takes a share below one percent exactly, and refuses a share past the whole.
#[test]
fn weight_overhead_bp_is_two_percent_but_the_mx550_row_and_takes_sub_percent_shares() {
    // 200 everywhere but the MX550, whose row (`nvidia-mx550-weight-overhead`) measured 31.
    for (id, _) in fixtures() {
        let want = if id == "mx550-nvidia" { 31 } else { 200 };
        assert_eq!(fixture_tuning(&id).weight_overhead_bp, want, "{id}");
    }
    assert_eq!(crate::GENERIC_WEIGHT_OVERHEAD_BP, 200);
    for (word, want) in [("8", 8), ("0", 0), ("10000", 10_000)] {
        assert_eq!(
            fixture_tuning_env(
                "mx550-nvidia",
                &[("INFR_TUNE", &format!("memory.weight_overhead_bp={word}"))]
            )
            .weight_overhead_bp,
            want
        );
    }
}

/// `queue.family` is `auto` by default on every discrete device, so inference leaves the ring
/// the compositor renders on wherever a usable compute-only family exists. An integrated GPU is
/// `graphics` by rule (the compute ring's hang budget measured tighter there under RADV,
/// `docs/backends/igpu.md`) and `auto` only through the row of a driver it was measured on.
#[test]
fn queue_family_follows_the_device_facts() {
    use super::QueueFamily::{Auto, Compute, Graphics};
    let of = |id: &str| fixture_tuning(id).queue_family;
    for discrete in [
        "rx580-gcn-radv",
        "rx7900xtx-amdwin",
        "rx7900xtx-radv",
        "nvidia-rtx2080ti",
        "intel-arc-a770-anv",
        "unknown",
    ] {
        assert_eq!(of(discrete), Auto, "{discrete}");
    }
    // The integrated GPU: `auto` by the AMD Windows driver's row, `graphics` without the rows
    // and under any other driver.
    let r = resolve_fixture("raphael-igpu-amdwin", &Config::default());
    assert_eq!(r.tuning.queue_family, Auto);
    assert_eq!(
        value_of(&r, "queue.family"),
        (
            "auto".into(),
            "row amd-proprietary-integrated-compute-queue".into()
        )
    );
    let igpu = fixture("raphael-igpu-amdwin");
    let r = resolve_with(&igpu, &Config::default(), &[], None).unwrap();
    assert_eq!(r.tuning.queue_family, Graphics);
    let mut radv = igpu.clone();
    radv.driver = Some("MESA_RADV".to_string());
    let r = resolve_with(&radv, &Config::default(), table::builtin(), None).unwrap();
    assert_eq!(r.tuning.queue_family, Graphics);
    // A user's value, on a discrete device and on an integrated one.
    let r = resolve_fixture(
        "rx580-gcn-radv",
        &env_cfg(&[("INFR_TUNE", "queue.family=graphics")]),
    );
    assert_eq!(r.tuning.queue_family, Graphics);
    let r = resolve_with(
        &radv,
        &env_cfg(&[("INFR_TUNE", "queue.family=compute")]),
        table::builtin(),
        None,
    )
    .unwrap();
    assert_eq!(r.tuning.queue_family, Compute);
}

/// The three surfaces a user sets `queue.family` from all reach the resolver, each labelled
/// with where it came from and the later one winning: the config file's `[kernels.vulkan.tune]`
/// table, `INFR_TUNE`, and `--set kernels.vulkan.tune.queue.family=...` on the command line.
#[test]
fn queue_family_is_set_from_config_env_and_command_line() {
    use super::QueueFamily::{Compute, Graphics};
    let facts = fixture("rx7900xtx-amdwin");
    let file = file_layer("[kernels.vulkan.tune]\n\"queue.family\" = \"graphics\"\n");
    let env = env_layer(&[("INFR_TUNE", "queue.family=compute")]);
    let cli = cli_layer(&["kernels.vulkan.tune.queue.family=graphics"]);
    let resolve = |layers: &[PartialConfig]| {
        resolve_with(
            &facts,
            &Config::load_from_layers(layers),
            table::builtin(),
            None,
        )
        .unwrap()
    };
    let r = resolve(std::slice::from_ref(&file));
    assert_eq!(r.tuning.queue_family, Graphics);
    assert!(
        value_of(&r, "queue.family").1.starts_with("config"),
        "{:?}",
        value_of(&r, "queue.family")
    );
    let r = resolve(&[file.clone(), env.clone()]);
    assert_eq!(r.tuning.queue_family, Compute);
    assert!(
        value_of(&r, "queue.family").1.starts_with("env INFR_TUNE"),
        "{:?}",
        value_of(&r, "queue.family")
    );
    let r = resolve(&[file, env, cli]);
    assert_eq!(r.tuning.queue_family, Graphics);
    assert!(
        value_of(&r, "queue.family").1.starts_with("cli --set"),
        "{:?}",
        value_of(&r, "queue.family")
    );
}

/// `memory.staging_ring` takes exactly `auto`, `bar` and `system`: each parses to its value and
/// prints back as itself, defaults to `auto` on every fixture device, and anything else is an
/// error that names the setting and the three words.
#[test]
fn staging_ring_takes_its_three_words_only() {
    let facts = fixture("mx550-nvidia");
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        assert_eq!(r.tuning.staging_ring, super::StagingRing::Auto, "{id}");
    }
    for (word, value) in super::StagingRing::ALL {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.staging_ring={word}"))]);
        let r = resolve_with(&facts, &cfg, &[], None).unwrap();
        assert_eq!(r.tuning.staging_ring, value, "{word}");
        assert_eq!(value_of(&r, "memory.staging_ring").0, word);
        assert_eq!(value.name(), word);
        assert_eq!(super::StagingRing::from_name(word), Some(value));
    }
    assert_eq!(super::StagingRing::from_name("host"), None);
    for bad in ["true", "on", "host", "Auto", "BAR"] {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("memory.staging_ring={bad}"))]);
        let e = resolve_with(&facts, &cfg, &[], None).unwrap_err();
        assert!(
            e.contains("memory.staging_ring") && e.contains("auto|bar|system"),
            "{bad}: {e}"
        );
    }
}

/// `queue.family` takes exactly its three words: every one parses to its value and prints back
/// as itself, and anything else (the old on/off spellings, `none`, another case) is an error
/// that names the three.
#[test]
fn queue_family_takes_its_three_words_only() {
    let facts = fixture("rx7900xtx-amdwin");
    for (word, value) in super::QueueFamily::ALL {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("queue.family={word}"))]);
        let r = resolve_with(&facts, &cfg, &[], None).unwrap();
        assert_eq!(r.tuning.queue_family, value, "{word}");
        assert_eq!(value_of(&r, "queue.family").0, word);
        assert_eq!(value.name(), word);
        assert_eq!(super::QueueFamily::from_name(word), Some(value));
    }
    assert_eq!(super::QueueFamily::from_name("gfx"), None);
    for bad in ["true", "on", "none", "Auto", "gfx"] {
        let cfg = env_cfg(&[("INFR_TUNE", &format!("queue.family={bad}"))]);
        let e = resolve_with(&facts, &cfg, &[], None).unwrap_err();
        assert!(
            e.contains("queue.family") && e.contains("auto|compute|graphics"),
            "{bad:?}: {e}"
        );
    }
}

/// `attn_split.decode_min_chunk` keeps PR 105's floor on the class it was measured on, a discrete
/// device in the slow class (`SLOW_CLASS_DECODE_MIN_CHUNK`), and elsewhere the one every device
/// ran before it (`DECODE_MIN_CHUNK`); `infr tune show` reads the same field the attention
/// lowering does. A floor above the policy's ceiling is refused.
#[test]
fn decode_chunk_floor_follows_the_device_facts() {
    let floor = |id: &str| fixture_tuning(id).attn_decode_min_chunk;
    assert_eq!(floor("rx580-gcn-radv"), 16);
    assert_eq!(floor("rx7900xtx-amdwin"), 64);
    assert_eq!(floor("rx7900xtx-radv"), 64);
    assert_eq!(floor("raphael-igpu-amdwin"), 64);
    let r = resolve_fixture(
        "rx7900xtx-amdwin",
        &env_cfg(&[("INFR_TUNE", "attn_split.decode_min_chunk=16")]),
    );
    assert_eq!(r.tuning.attn_decode_min_chunk, 16);
    assert_eq!(value_of(&r, "attn_split.decode_min_chunk").0, "16");
    let cfg = env_cfg(&[("INFR_TUNE", "attn_split.decode_min_chunk=513")]);
    let e = resolve_with(&fixture("rx7900xtx-amdwin"), &cfg, &[], None).unwrap_err();
    assert!(e.contains("out of range"), "{e}");
}

/// `attn_split.rows_x` defaults to `false` except for integrated AMD RDNA2 under Mesa RADV
/// (`radv-rdna2-integrated-attn-split-rows-x`) and the NVIDIA MX550
/// (`nvidia-mx550-attn-split-rows-x`), restores `false` under `rows = false`, can be overridden
/// via `INFR_TUNE`, and refuses non-boolean values.
#[test]
fn attn_split_rows_x_defaults_false_and_parses() {
    for (id, _) in fixtures() {
        let want = matches!(id.as_str(), "raphael-igpu-radv" | "mx550-nvidia");
        let r = resolve_fixture(&id, &Config::default());
        assert_eq!(r.tuning.attn_split_rows_x, want, "{id}");
        let want_src = match id.as_str() {
            "raphael-igpu-radv" => "row radv-rdna2-integrated-attn-split-rows-x",
            "mx550-nvidia" => "device row nvidia-mx550-attn-split-rows-x",
            _ => "default",
        };
        assert_eq!(
            value_of(&r, "attn_split.rows_x"),
            (want.to_string(), want_src.into()),
            "{id}"
        );
    }
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in ["raphael-igpu-radv", "mx550-nvidia"] {
        assert!(
            !resolve_fixture(id, &no_rows).tuning.attn_split_rows_x,
            "{id} rows=false"
        );
    }
    let r = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[("INFR_TUNE", "attn_split.rows_x=true")]),
    );
    assert!(r.tuning.attn_split_rows_x);
    assert_eq!(value_of(&r, "attn_split.rows_x").0, "true");
    let cfg = env_cfg(&[("INFR_TUNE", "attn_split.rows_x=maybe")]);
    let e = resolve_with(&fixture("rx7900xtx-radv"), &cfg, &[], None).unwrap_err();
    assert!(e.contains("attn_split.rows_x"), "{e}");
}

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

/// `gemm.kq_fma` is off by default on every device. Where int8 arms run, a prefill with only its
/// Q4_0/Q4_K/Q6_K Linears on f32 measured further from the CPU reference than all-int8 (gemma-3,
/// outside its Int8 row); where none run, the plain tile passes the S7 whole-model shadow gate
/// but still reopens gemma-3's pre-plan-23 FloatNoCoopmat TABLE row until S9 retires TABLE, so
/// the default waits for that tier's prefill to be f32 throughout.
/// `INFR_TUNE` turns it on, on any device; whether the device can then take the kernel (shared
/// memory, grid width) is `kq_fma_plan`'s check.
#[test]
fn the_kq_fma_gemm_is_off_unless_set() {
    let all = fixtures();
    assert!(
        all.iter().any(|(_, f)| !f.dot_accelerated),
        "no fixture without an accelerated dot"
    );
    for (id, f) in &all {
        let r = resolve_with(f, &Config::default(), &[], None).unwrap();
        assert!(!r.tuning.gemm_kq_fma, "{id}: on by default");
        let r = resolve_with(f, &env_cfg(&[("INFR_TUNE", "gemm.kq_fma=true")]), &[], None).unwrap();
        assert!(r.tuning.gemm_kq_fma, "{id}: INFR_TUNE did not set it");
    }
}

/// `gemm.dp4a_kq` is on on every fixture but the ones its table rows name, and `INFR_TUNE`
/// turns it off. The user's setting wins over a table row either way, from `--set`, a config
/// file's `[kernels.vulkan.tune]` table or `INFR_TUNE`: `true` turns back on what a row turned
/// off, `false` turns off what the default left on.
#[test]
fn dp4a_kq_gemm_is_on_unless_turned_off() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        assert_eq!(r.tuning.gemm_dp4a_kq, id != IGPU && id != MX550, "{id}");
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
    // The discrete Xe1 part under the same driver and other NVIDIA cards keep it.
    assert!(fixture_tuning("intel-arc-a770-anv").gemm_dp4a_kq);
    assert!(fixture_tuning("nvidia-rtx2080ti").gemm_dp4a_kq);
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert!(resolve_fixture(IGPU, &no_rows).tuning.gemm_dp4a_kq);
    assert!(resolve_fixture(MX550, &no_rows).tuning.gemm_dp4a_kq);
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

/// The four per-route int8 switches — `gemm.mmq`, `mmv_mrow.enabled`, `moe.int8_experts` and
/// `mmv_decode.enabled` — default to on on every fixture (each one's route is what every measured
/// device runs), and each turns its own route off alone: `INFR_TUNE`, a config file's
/// `[kernels.vulkan.tune]` table and `--set` all reach it, and a later `true` turns it back on.
#[test]
fn int8_route_switches_default_on_and_take_overrides() {
    const KEYS: [&str; 4] = [
        "gemm.mmq",
        "mmv_mrow.enabled",
        "moe.int8_experts",
        "mmv_decode.enabled",
    ];
    let value = |t: &Tuning, key: &str| (families::find(key).expect("a parameter").get)(t, None);
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        for key in KEYS {
            assert_eq!(value(&r.tuning, key), Value::Bool(true), "{id}: {key}");
        }
        for key in KEYS {
            let off = format!("{key}=false");
            let r = resolve_with(
                &f,
                &env_cfg(&[("INFR_TUNE", off.as_str())]),
                table::builtin(),
                None,
            )
            .unwrap();
            assert_eq!(value(&r.tuning, key), Value::Bool(false), "{id}: {key}");
            // The other three stay on: each switch is its own route's.
            for other in KEYS.into_iter().filter(|&o| o != key) {
                assert_eq!(
                    value(&r.tuning, other),
                    Value::Bool(true),
                    "{id}: {other} beside {key}=false"
                );
            }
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

/// `gemm.mmq_lo` is qualified by [`super::MMQ_DTYPES`] and is on only on the class its table row
/// names, integrated Xe1 (Xe-LP and Xe-LPG) under ANV — where one int8 code per activation failed
/// gemma-3's tolerance rows — except `@q2_0` and `@pq2_0`, which
/// `intel-xe-lp-anv-integrated-mmq-lo-q2-off` turns back off. Every other fixture keeps one code
/// for all 18 formats, the RX 7900 XTX included: it fails gemma-3 on one code only with its
/// cooperative matrices turned off (docs/backlog.md, B-DP4A-GEMMA3-INT8). `rows = false` and
/// `INFR_TUNE` (qualified or unqualified) override it cleanly.
#[test]
fn mmq_lo_is_on_only_on_the_class_its_row_names() {
    use infr_core::DType;

    const IGPU: &str = "intel-rplu-igpu-anv";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        for &(q, dt) in super::MMQ_DTYPES {
            let want = id == IGPU && !matches!(dt, DType::Q2_0 | DType::Pq2_0);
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

    // The discrete Xe1 part under the same driver keeps one code for every format: the rows name
    // `integrated`.
    let a770 = fixture_tuning("intel-arc-a770-anv");
    for &(_, dt) in super::MMQ_DTYPES {
        assert!(!a770.gemm_mmq_lo(dt), "a770 {dt:?}");
    }

    // `rows = false` drops both rows.
    let mut cfg = Config::default();
    cfg.kernels.vulkan.tuning.rows = false;
    let no_rows = resolve_fixture(IGPU, &cfg);
    for &(_, dt) in super::MMQ_DTYPES {
        assert!(!no_rows.tuning.gemm_mmq_lo(dt), "no_rows {dt:?}");
    }

    // Unqualified `gemm.mmq_lo=false` disables all 18 formats on Xe1.
    let all_off = resolve_fixture(IGPU, &env_cfg(&[("INFR_TUNE", "gemm.mmq_lo=false")]));
    for &(_, dt) in super::MMQ_DTYPES {
        assert!(!all_off.tuning.gemm_mmq_lo(dt), "all_off {dt:?}");
    }

    // Unqualified `gemm.mmq_lo=true` enables all 18 formats (including q2_0/pq2_0 on Xe1 and all
    // formats on a discrete card).
    for id in [IGPU, "intel-arc-a770-anv"] {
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

/// `device.i8_dot` is deleted (plan 10's S13k step (d)): `kernels.vulkan.i8_dot` is the one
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
/// integrated Intel Xe1 under Mesa ANV (`intel-xe-lp-anv-integrated-gemm-mmq-wide`) and the
/// NVIDIA MX550 (`nvidia-mx550-gemm-mmq-wide`), where verified rows set `128x64`. Both honor
/// `rows = false` and `INFR_TUNE` overrides across all valid values (`off`, `128x64`, `128x128`)
/// and reject invalid spellings or zero `min_m`.
#[test]
fn mmq_wide_defaults_overrides_and_validation() {
    use crate::gemm::MmqWideTile::{Off, Tile128x128, Tile128x64};
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    const RAPHAEL_WIN: &str = "raphael-igpu-amdwin";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_tile, want_val, want_src) = match id.as_str() {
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
        };
        assert_eq!(r.tuning.gemm_mmq_wide, want_tile, "{id}");
        assert_eq!(r.tuning.gemm_mmq_wide_min_m, 65, "{id}");
        assert_eq!(
            value_of(&r, "gemm.mmq_wide"),
            (want_val.into(), want_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "gemm.mmq_wide_min_m"),
            ("65".into(), "default".into()),
            "{id}"
        );
    }
    // Untested discrete Intel/NVIDIA parts keep `off`.
    assert_eq!(fixture_tuning("intel-arc-a770-anv").gemm_mmq_wide, Off);
    assert_eq!(fixture_tuning("nvidia-rtx2080ti").gemm_mmq_wide, Off);
    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert_eq!(resolve_fixture(IGPU, &no_rows).tuning.gemm_mmq_wide, Off);
    assert_eq!(resolve_fixture(MX550, &no_rows).tuning.gemm_mmq_wide, Off);
    assert_eq!(
        resolve_fixture(RAPHAEL_WIN, &no_rows).tuning.gemm_mmq_wide,
        Off
    );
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

/// `mmv_mw.q2_warp` defaults to `off` on every fixture except integrated Intel Xe1 under Mesa ANV
/// (`intel-xe-lp-anv-integrated-mmv-q2-warp` -> `nr2`) and the NVIDIA MX550
/// (`nvidia-mx550-mmv-q2-warp` -> `k16_nr1`), restores `off` under `rows = false`, honors
/// overrides across `off`, `nr2`, `k16_nr1`, and `k16_nr2` (from `INFR_TUNE`,
/// `[kernels.vulkan.tune]`, and `--set`), and rejects invalid spellings.
#[test]
fn mmv_mw_q2_warp_defaults_overrides_and_validation() {
    use crate::gemm::Q2WarpMode::{K16Nr1, K16Nr2, Nr2, Off};
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_mode, want_val, want_src) = match id.as_str() {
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
    assert_eq!(resolve_fixture(IGPU, &no_rows).tuning.mmv_q2_warp, Off);
    assert_eq!(resolve_fixture(MX550, &no_rows).tuning.mmv_q2_warp, Off);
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

/// `attn_flash.min_head_rows` (default 64) and `attn_flash.min_kv_deep` (default 8192, lowered to
/// 1024 on integrated Intel Xe1 under Mesa ANV and integrated AMD RDNA2 under `AMD_PROPRIETARY`)
/// resolve per fixture, restore generic defaults under `rows = false`, and honor overrides from
/// `INFR_TUNE`, `[kernels.vulkan.tune]`, and `--set` (including `0` and `max`). So does
/// `attn_nc_fa.min_head_rows` (default 24, lowered to 16 on integrated Intel Xe1 under Mesa ANV and
/// raised to 28 on the NVIDIA MX550).
#[test]
fn attn_flash_depth_and_head_thresholds_default_and_override() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    const RAPHAEL_WIN: &str = "raphael-igpu-amdwin";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_kv_deep, want_kv_src) = match id.as_str() {
            IGPU => (1024, "row intel-xe-lp-anv-integrated-attn-depth-short"),
            RAPHAEL_WIN => (
                1024,
                "row amd-proprietary-rdna2-integrated-attn-depth-short",
            ),
            _ => (8192, "default"),
        };
        assert_eq!(
            (
                r.tuning.flash_min_head_rows,
                r.tuning.flash_min_kv_deep,
                r.tuning.attn_nc_fa_gqa_heads,
            ),
            (64, want_kv_deep, 2),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_flash.min_head_rows"),
            ("64".into(), "default".into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_flash.min_kv_deep"),
            (want_kv_deep.to_string(), want_kv_src.into()),
            "{id}"
        );
        assert_eq!(
            value_of(&r, "attn_nc_fa.gqa_heads"),
            ("2".into(), "default".into()),
            "{id}"
        );
        let want_nc_fa_head_rows = match id.as_str() {
            IGPU => ("16", "row intel-xe-lp-anv-integrated-nc-fa-head-rows"),
            MX550 => ("28", "device row nvidia-mx550-nc-fa-head-rows"),
            _ => ("24", "default"),
        };
        assert_eq!(
            value_of(&r, "attn_nc_fa.min_head_rows"),
            (want_nc_fa_head_rows.0.into(), want_nc_fa_head_rows.1.into()),
            "{id}"
        );
    }

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    for id in [IGPU, MX550, RAPHAEL_WIN] {
        let t = resolve_fixture(id, &no_rows).tuning;
        assert_eq!(
            (
                t.flash_min_head_rows,
                t.flash_min_kv_deep,
                t.attn_nc_fa_gqa_heads
            ),
            (64, 8192, 2),
            "{id} rows=false"
        );
        assert_eq!(t.attn_nc_fa_min_head_rows, 24, "{id} rows=false");
    }

    let env = resolve_fixture(
        "rx7900xtx-radv",
        &env_cfg(&[(
            "INFR_TUNE",
            "attn_flash.min_head_rows=0,attn_flash.min_kv_deep=max",
        )]),
    );
    assert_eq!(
        (env.tuning.flash_min_head_rows, env.tuning.flash_min_kv_deep),
        (0, usize::MAX)
    );
    assert_eq!(value_of(&env, "attn_flash.min_head_rows").0, "0");
    assert_eq!(value_of(&env, "attn_flash.min_kv_deep").0, "max");

    let file = resolve_fixture(
        IGPU,
        &Config::load_from_layers(&[file_layer(
            "[kernels.vulkan.tune]\n\
             \"attn_flash.min_head_rows\" = 32\n\
             \"attn_flash.min_kv_deep\" = 4096\n\
             \"attn_nc_fa.min_head_rows\" = 8\n",
        )]),
    );
    assert_eq!(
        (
            file.tuning.flash_min_head_rows,
            file.tuning.flash_min_kv_deep,
            file.tuning.attn_nc_fa_min_head_rows
        ),
        (32, 4096, 8)
    );

    let cli = resolve_fixture(
        MX550,
        &Config::load_from_layers(&[cli_layer(&[
            "kernels.vulkan.tune.attn_flash.min_head_rows=16",
            "kernels.vulkan.tune.attn_flash.min_kv_deep=2048",
            "kernels.vulkan.tune.attn_nc_fa.min_head_rows=64",
        ])]),
    );
    assert_eq!(
        (
            cli.tuning.flash_min_head_rows,
            cli.tuning.flash_min_kv_deep,
            cli.tuning.attn_nc_fa_min_head_rows
        ),
        (16, 2048, 64)
    );
}

/// `attn_mrows.{enabled,min_rows,min_kv}` default to `(true, 12, 8192)` on every fixture except
/// integrated Intel Xe1 under Mesa ANV (`(true, 2, 2048)`), integrated AMD RDNA2 under
/// `AMD_PROPRIETARY` (`(true, 4, 2048)`), and the NVIDIA MX550 (`(true, 2, 1024)`), restore
/// generic defaults under `rows = false`, honor overrides from `INFR_TUNE`,
/// `[kernels.vulkan.tune]`, and `--set`, and reject out-of-range `attn_mrows.min_rows` outside
/// `2..=64`.
#[test]
fn attn_mrows_thresholds_default_and_override() {
    const IGPU: &str = "intel-rplu-igpu-anv";
    const MX550: &str = "mx550-nvidia";
    const RAPHAEL_WIN: &str = "raphael-igpu-amdwin";
    for (id, f) in fixtures() {
        let r = resolve_with(&f, &Config::default(), table::builtin(), None).unwrap();
        let (want_rows, want_kv, want_src) = match id.as_str() {
            IGPU => (2, 2048, "row intel-xe-lp-anv-integrated-attn-depth-short"),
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
    for id in [IGPU, MX550, RAPHAEL_WIN] {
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

// ── tuning table audit ───────────────────────────────────────────────────────

/// `audit_table` flags a row entry that already matches the resolved default, while keeping an
/// entry that overrides a broader row back to the generic default (such as
/// `amd-proprietary-rdna4-i8cm-kq-off`) and respecting device-dependent defaults (`queue.family`).
#[test]
fn table_audit_flags_redundant_defaults_and_preserves_broader_overrides() {
    let fx = fixtures();
    let synthetic = rows(
        r#"
[[row]]
id = "noop-flash-row-own"
match = { vendor = "amd", arch = "AmdRdna3", driver = "AMD_PROPRIETARY", integrated = false }
params = { "attn_flash.row_own" = false }

[[row]]
id = "broad-i8cm-on"
match = { vendor = "amd", driver = "AMD_PROPRIETARY" }
params = { "gemm_i8cm_kq.enabled" = true }

[[row]]
id = "rdna4-i8cm-off"
match = { vendor = "amd", arch = "AmdRdna4", driver = "AMD_PROPRIETARY" }
params = { "gemm_i8cm_kq.enabled" = false }

[[row]]
id = "noop-discrete-queue-auto"
match = { vendor = "amd", driver = "AMD_PROPRIETARY", integrated = false }
params = { "queue.family" = "auto" }

[[row]]
id = "real-integrated-queue-auto"
match = { vendor = "amd", driver = "AMD_PROPRIETARY", integrated = true }
params = { "queue.family" = "auto" }
"#,
    );

    let audit = table::audit_table(&synthetic, &fx);
    assert_eq!(
        audit.redundant_defaults,
        vec![
            table::RedundantDefault {
                row_id: "noop-flash-row-own".into(),
                param: "attn_flash.row_own".into(),
                value: "false".into(),
            },
            table::RedundantDefault {
                row_id: "noop-discrete-queue-auto".into(),
                param: "queue.family".into(),
                value: "auto".into(),
            },
        ]
    );
    // `rdna4-i8cm-off` reverts to the generic default (`false`), so it is neither redundant nor a
    // default-promotion candidate; `real-integrated-queue-auto` has only one non-redundant row.
    assert!(audit.default_candidates.is_empty());
}

/// `audit_table` emits a `DefaultAuditCandidate` when two or more non-redundant rows set the same
/// non-default `(param, value)`, marks cross-tier (integrated + discrete) spans accurately, and
/// skips per-card measured facts (`device.llc_bytes`).
#[test]
fn table_audit_flags_multi_device_default_candidates_and_cross_tier() {
    let fx = fixtures();
    let synthetic = rows(
        r#"
[[row]]
id = "discrete-row-own"
match = { vendor = "amd", arch = "AmdRdna3", driver = "AMD_PROPRIETARY", integrated = false }
params = { "attn_flash.row_own" = true }

[[row]]
id = "igpu-row-own"
match = { vendor = "amd", arch = "AmdRdna2", driver = "AMD_PROPRIETARY", integrated = true }
params = { "attn_flash.row_own" = true }

[[row]]
id = "rdna3-sg-rows"
match = { vendor = "amd", arch = "AmdRdna3", driver = "AMD_PROPRIETARY", integrated = false }
params = { "attn_flash.sg_rows" = true }

[[row]]
id = "rdna4-sg-rows"
match = { vendor = "amd", arch = "AmdRdna4", driver = "MESA_RADV" }
params = { "attn_flash.sg_rows" = true }

[[row]]
id = "single-force-bm32"
match = { vendor = "amd", arch = "AmdRdna4", driver = "MESA_RADV" }
params = { "attn_flash.force_bm32" = true }

[[row]]
id = "amdwin-llc"
match = { vendor = "amd", driver = "AMD_PROPRIETARY", device_id = "0x744c", cu_min = 96 }
params = { "device.llc_bytes" = 100663296 }

[[row]]
id = "radv-llc"
match = { vendor = "amd", driver = "MESA_RADV", device_id = "0x744c", cu_min = 96 }
params = { "device.llc_bytes" = 100663296 }
"#,
    );

    let audit = table::audit_table(&synthetic, &fx);
    assert!(audit.redundant_defaults.is_empty());
    assert_eq!(
        audit.default_candidates,
        vec![
            table::DefaultAuditCandidate {
                param: "attn_flash.row_own".into(),
                value: "true".into(),
                default_value: "false".into(),
                row_ids: vec!["discrete-row-own".into(), "igpu-row-own".into()],
                spans_integrated_and_discrete: true,
            },
            table::DefaultAuditCandidate {
                param: "attn_flash.sg_rows".into(),
                value: "true".into(),
                default_value: "false".into(),
                row_ids: vec!["rdna3-sg-rows".into(), "rdna4-sg-rows".into()],
                spans_integrated_and_discrete: false,
            },
        ]
    );
    let formatted = audit.format();
    assert!(formatted.contains("[cross-tier: integrated + discrete]"));
    assert!(formatted.contains("attn_flash.row_own = true"));
    assert!(formatted.contains("attn_flash.sg_rows = true"));

    let clean = table::TableAudit::default();
    assert!(clean.is_clean());
    assert!(clean.format().contains("no warnings"));
}

/// The built-in `table.toml` must carry zero redundant defaults.
#[test]
fn builtin_table_has_no_redundant_defaults() {
    let audit = table::audit_builtin_table();
    assert!(
        audit.redundant_defaults.is_empty(),
        "built-in table.toml has redundant defaults:\n{}",
        audit.format()
    );
}

/// Rows matching no fixture in `fixtures.toml` are still audited cleanly: an unconstrained
/// `integrated` matcher probes both integrated and discrete so `queue.family = "auto"` is not
/// falsely flagged as redundant, and `spans_integrated_and_discrete` only counts tiers where the
/// entry actually differs from the generic default.
#[test]
fn table_audit_handles_rows_matching_no_fixture() {
    let fx = fixtures();
    let synthetic = rows(
        r#"
[[row]]
id = "xe2-anv-queue-auto"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_OPEN_SOURCE_MESA" }
params = { "queue.family" = "auto" }

[[row]]
id = "xe2-prop-queue-auto"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_PROPRIETARY_WINDOWS" }
params = { "queue.family" = "auto" }

[[row]]
id = "xe2-discrete-noop-queue-auto"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_OPEN_SOURCE_MESA", integrated = false }
params = { "queue.family" = "auto" }

[[row]]
id = "xe2-noop-row-own"
match = { vendor = "intel", arch = "IntelXe2", driver = "INTEL_OPEN_SOURCE_MESA" }
params = { "attn_flash.row_own" = false }
"#,
    );

    let audit = table::audit_table(&synthetic, &fx);
    assert_eq!(
        audit.redundant_defaults,
        vec![
            table::RedundantDefault {
                row_id: "xe2-discrete-noop-queue-auto".into(),
                param: "queue.family".into(),
                value: "auto".into(),
            },
            table::RedundantDefault {
                row_id: "xe2-noop-row-own".into(),
                param: "attn_flash.row_own".into(),
                value: "false".into(),
            },
        ]
    );
    // Both `xe2-*-queue-auto` rows differ from the default only on integrated (`graphics`), so
    // `spans_integrated_and_discrete` must be `false`.
    assert_eq!(
        audit.default_candidates,
        vec![table::DefaultAuditCandidate {
            param: "queue.family".into(),
            value: "auto".into(),
            default_value: "graphics".into(),
            row_ids: vec!["xe2-anv-queue-auto".into(), "xe2-prop-queue-auto".into()],
            spans_integrated_and_discrete: false,
        }]
    );
}

/// Slice 1 of `B-TUNABLE-KERNEL-SHAPES`: all 13 newly exposed kernel-shape parameters resolve to
/// their prior hardcoded defaults on every fixture device, and `INFR_TUNE` overrides round-trip
/// into `Tuning`.
#[test]
fn slice1_kernel_shape_defaults_and_overrides() {
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(t.gemm_warp_bm32_max_m, 24, "{id}");
        assert_eq!(t.gemm_warp_bm16_max_m, 16, "{id}");
        assert_eq!(t.gemm_warp_wide_min_grid, 128, "{id}");
        assert!(!t.gemm_warp_wide_tile, "{id}");
        assert!(!t.gemm_warp_direct_a, "{id}");
        assert_eq!(t.gemm_dp4a_kq_min_rows, 64, "{id}");
        assert_eq!(t.mmv_mrow_narrow_max_m, 4, "{id}");
        assert_eq!(t.mmv_mrow_max_m, 16, "{id}");
        assert_eq!(t.moe_mmq_bm32_max_avg_rows, 24, "{id}");
        assert_eq!(t.moe_mmq_wide_bn_max_k, 1024, "{id}");
        assert!(t.moe_mmq_wide_bn_small_tile, "{id}");
        assert_eq!(t.split_k_min_k, 1024, "{id}");
        assert_eq!(t.split_k_max_splits, 8, "{id}");
    }

    let t = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "gemm_warp.bm32_max_m=32,gemm_warp.bm16_max_m=8,gemm_warp.wide_min_grid=64,\
             gemm_warp.wide_tile=true,gemm_warp.direct_a=true,gemm.dp4a_kq_min_rows=32,\
             mmv_mrow.narrow_max_m=6,mmv_mrow.max_m=8,moe_mmq.bm32_max_avg_rows=16,\
             moe_mmq.wide_bn_max_k=2048,moe_mmq.wide_bn_small_tile=false,\
             split_k.min_k=2048,split_k.max_splits=16",
        )],
    );
    assert_eq!(t.gemm_warp_bm32_max_m, 32);
    assert_eq!(t.gemm_warp_bm16_max_m, 8);
    assert_eq!(t.gemm_warp_wide_min_grid, 64);
    assert!(t.gemm_warp_wide_tile);
    assert!(t.gemm_warp_direct_a);
    assert_eq!(t.gemm_dp4a_kq_min_rows, 32);
    assert_eq!(t.mmv_mrow_narrow_max_m, 6);
    assert_eq!(t.mmv_mrow_max_m, 8);
    assert_eq!(t.moe_mmq_bm32_max_avg_rows, 16);
    assert_eq!(t.moe_mmq_wide_bn_max_k, 2048);
    assert!(!t.moe_mmq_wide_bn_small_tile);
    assert_eq!(t.split_k_min_k, 2048);
    assert_eq!(t.split_k_max_splits, 16);
}

/// Slice 2 of `B-TUNABLE-KERNEL-SHAPES`: the attention / flash / MLA parameters resolve to the
/// behaviour each site had before they were exposed on every fixture device, and `INFR_TUNE`
/// overrides round-trip into `Tuning`.
#[test]
fn attention_params_default_to_todays_values_and_take_overrides() {
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(t.flash_fold_max_splits, 32, "{id}");
        assert_eq!(t.flash_fold_kv_per_split, 256, "{id}");
        assert!(t.flash_warp, "{id}");
        assert!(!t.flash_kv_bda, "{id}");
        assert!(!t.flash_stage, "{id}");
        assert!(!t.flash_dequant, "{id}");
        assert!(t.nonfa_qk_warp, "{id}");
        assert!(t.nonfa_pv_warp, "{id}");
        assert!(t.mla_sg_enabled, "{id}");
    }

    let t = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "attn_flash.fold_max_splits=16,attn_flash.fold_kv_per_split=1024,\
             attn_flash.warp=false,attn_flash.kv_bda=true,attn_flash.stage=true,\
             attn_flash.dequant=true,attn_nonfa.qk_warp=false,attn_nonfa.pv_warp=false,\
             mla.sg_enabled=false",
        )],
    );
    assert_eq!(t.flash_fold_max_splits, 16);
    assert_eq!(t.flash_fold_kv_per_split, 1024);
    assert!(!t.flash_warp);
    assert!(t.flash_kv_bda);
    assert!(t.flash_stage);
    assert!(t.flash_dequant);
    assert!(!t.nonfa_qk_warp);
    assert!(!t.nonfa_pv_warp);
    assert!(!t.mla_sg_enabled);
}

/// The GEMM / GEMV shape parameters exposed in Slice 3a of `B-TUNABLE-KERNEL-SHAPES` resolve to
/// the values their sites hardcoded on every fixture device, and `INFR_TUNE` overrides
/// round-trip into `Tuning`.
#[test]
fn gemm_and_gemv_params_default_to_todays_values_and_take_overrides() {
    for (id, _) in fixtures() {
        let t = fixture_tuning(&id);
        assert_eq!(t.gemm_kq_fma_wide_fill_per_cu, 1, "{id}");
        assert_eq!(t.gemm_kq_fma_split_k_per_cu, 8, "{id}");
        assert_eq!(t.gemm_proj_warp_min_m, 768, "{id}");
        assert_eq!(t.gemv_kq_fma_rows, 0, "{id}");
        assert_eq!(t.gemv_kq_fma_min_wg_per_cu, 4, "{id}");
        assert_eq!(t.gemv_id_sg_rows, t.gemv_sg_rows, "{id}");
        assert_eq!(t.gemv_id_sg_min_out, t.gemv_sg_min_out, "{id}");
        assert_eq!(t.gemv_id_sg_max_out, t.gemv_sg_max_out, "{id}");
        assert_eq!(t.gemv_f32_mo_tpo_log2, None, "{id}");
        assert!(!t.mmv_mw_fuse_quant, "{id}");
        assert!(!t.gemm_i8_coopmat_q8, "{id}");
        // RDNA3 under RADV (`radv-rdna3-float-coopmat-off`) and RDNA4 under RADV and the AMD
        // Windows driver (`radv-rdna4-float-coopmat-off`,
        // `amd-proprietary-rdna4-float-coopmat-off`) run the fma GEMM for float weights.
        assert_eq!(
            t.gemm_float_coopmat,
            !matches!(&*id, "rx7900xtx-radv" | "rx9060xt-radv" | "rx9060xt-amdwin"),
            "{id}"
        );
        // No row moves it: the default keeps every device's routing.
        assert!(t.gemm_quant_coopmat, "{id}");
        // Only RDNA4 under RADV runs the fresh-accumulator twins
        // (`radv-rdna4-coopmat-fresh-acc`); the AMD Windows driver on the same card is unmeasured.
        assert_eq!(t.gemm_coopmat_fresh_acc, id == "rx9060xt-radv", "{id}");
        for &(_, dt) in super::MMV_MW_DTYPES {
            assert!(t.mmv_prefill_int8(dt), "{id} {dt:?}");
        }
    }

    let t = fixture_tuning_env(
        "unknown",
        &[(
            "INFR_TUNE",
            "gemm_kq_fma.wide_fill_per_cu=2,gemm_kq_fma.split_k_per_cu=4,\
             gemm_proj.warp_min_m=512,gemv_kq_fma.rows=8,gemv_kq_fma.min_wg_per_cu=2,\
             gemv_id_sg.rows=4,gemv_id_sg.min_out=1024,gemv_id_sg.max_out=4096,\
             gemv_f32.mo_tpo_log2=5,mmv_mw.fuse_quant=true,gemm.i8_coopmat_q8=true,\
             mmv_mrow.prefill_int8@q6_k=false",
        )],
    );
    assert_eq!(t.gemm_kq_fma_wide_fill_per_cu, 2);
    assert_eq!(t.gemm_kq_fma_split_k_per_cu, 4);
    assert_eq!(t.gemm_proj_warp_min_m, 512);
    assert_eq!(t.gemv_kq_fma_rows, 8);
    assert_eq!(t.gemv_kq_fma_min_wg_per_cu, 2);
    assert_eq!(t.gemv_id_sg_rows, 4);
    assert_eq!(t.gemv_id_sg_min_out, 1024);
    assert_eq!(t.gemv_id_sg_max_out, 4096);
    assert_eq!(t.gemv_f32_mo_tpo_log2, Some(5));
    assert!(t.mmv_mw_fuse_quant);
    assert!(t.gemm_i8_coopmat_q8);
    assert!(
        !fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.float_coopmat=false")])
            .gemm_float_coopmat
    );
    assert!(
        fixture_tuning_env("rx9060xt-radv", &[("INFR_TUNE", "gemm.float_coopmat=true")])
            .gemm_float_coopmat
    );
    assert!(
        fixture_tuning_env(
            "rx7900xtx-radv",
            &[("INFR_TUNE", "gemm.float_coopmat=true")]
        )
        .gemm_float_coopmat
    );
    assert!(
        !fixture_tuning_env(
            "rx9060xt-radv",
            &[("INFR_TUNE", "gemm.quant_coopmat=false")]
        )
        .gemm_quant_coopmat
    );
    assert!(
        !fixture_tuning_env(
            "rx9060xt-radv",
            &[("INFR_TUNE", "gemm.coopmat_fresh_acc=false")]
        )
        .gemm_coopmat_fresh_acc
    );
    assert!(
        fixture_tuning_env("unknown", &[("INFR_TUNE", "gemm.coopmat_fresh_acc=true")])
            .gemm_coopmat_fresh_acc
    );
    assert!(!t.mmv_prefill_int8(infr_core::DType::Q6K));
    assert!(t.mmv_prefill_int8(infr_core::DType::Q4K));
}

/// `gemm.cm8` is off on every fixture and `INFR_TUNE` sets it either way, and `Capabilities`
/// reads the tile it selects as the `_cm8` tier alone: an 8x8x16 tile is `f16_coopmat_8x8()` and
/// never the 16x16x16 kernel set (`f16_coopmat()`), and a 16x16x16 tile the reverse. Which tile a
/// device gets is `caps::select_f16_coopmat_shape`'s, tested beside it.
#[test]
fn gemm_cm8_defaults_off_takes_overrides_and_its_tile_reads_as_the_cm8_tier_only() {
    use infr_core::{Capabilities, COOPMAT_TILE_16, COOPMAT_TILE_8};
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

/// `deltanet.prefill_mode` defaults to `seq` on every fixture and takes each of its spellings.
#[test]
fn deltanet_prefill_mode_defaults_to_seq_and_takes_overrides() {
    use super::DeltaNetPrefill;
    for (id, _) in fixtures() {
        assert_eq!(
            fixture_tuning(&id).deltanet_prefill,
            DeltaNetPrefill::Seq,
            "{id}"
        );
    }
    for (name, want) in DeltaNetPrefill::ALL {
        let tune = format!("deltanet.prefill_mode={name}");
        let t = fixture_tuning_env("unknown", &[("INFR_TUNE", &tune)]);
        assert_eq!(t.deltanet_prefill, want, "{name}");
    }
}

/// `logits.decode_row` is `direct` on the RX 7900 XTX under RADV (`radv-rx7900xtx-logits-direct`)
/// and `auto` on every other fixture, the XTX under the AMD Windows driver and the RX 9060 XT
/// under RADV among them; rows off gives `auto` everywhere, and the three user surfaces set it.
#[test]
fn logits_decode_row_is_direct_only_on_the_radv_xtx() {
    use super::LogitsDecodeRow::{Auto, Direct};
    const XTX_RADV: &str = "rx7900xtx-radv";
    let mut seen_xtx = false;
    for (id, _) in fixtures() {
        let r = resolve_fixture(&id, &Config::default());
        let (want, value, source) = if id == XTX_RADV {
            seen_xtx = true;
            (Direct, "direct", "device row radv-rx7900xtx-logits-direct")
        } else {
            (Auto, "auto", "default")
        };
        assert_eq!(r.tuning.logits_decode_row, want, "{id}");
        assert_eq!(
            value_of(&r, "logits.decode_row"),
            (value.into(), source.into()),
            "{id}"
        );
    }
    assert!(seen_xtx, "the RADV XTX fixture ran");

    let mut no_rows = Config::default();
    no_rows.kernels.vulkan.tuning.rows = false;
    assert_eq!(
        resolve_fixture(XTX_RADV, &no_rows).tuning.logits_decode_row,
        Auto
    );

    let resolve = |id: &str, layer: PartialConfig| {
        resolve_with(
            &fixture(id),
            &Config::load_from_layers(&[layer]),
            table::builtin(),
            None,
        )
    };
    let env = env_layer(&[("INFR_TUNE", "logits.decode_row=direct")]);
    assert_eq!(
        resolve("rx9060xt-radv", env)
            .unwrap()
            .tuning
            .logits_decode_row,
        Direct
    );
    let file = file_layer("[kernels.vulkan.tune]\n\"logits.decode_row\" = \"auto\"\n");
    assert_eq!(
        resolve(XTX_RADV, file).unwrap().tuning.logits_decode_row,
        Auto
    );
    let bad = env_layer(&[("INFR_TUNE", "logits.decode_row=device")]);
    assert!(resolve(XTX_RADV, bad).is_err_and(|e| e.to_string().contains("logits.decode_row")));
}
