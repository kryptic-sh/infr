//! The row schema shared by the built-in table (`table.toml`) and a user's tuning file, and the
//! parser for both.
//!
//! ```toml
//! [[row]]
//! id = "amd-proprietary-split-k"
//! match = { vendor = "amd", driver = "AMD_PROPRIETARY" }
//! verified = "maintainer"            # or "contributor"
//! source = { by = "…", device = "…", driver = "…", date = "…", command = "…", evidence = "…" }
//! params = { "split_k.scale_by_cu" = true }
//! ```
//!
//! `match` keys: `vendor` (`amd`/`intel`/`nvidia`/`other`), `arch` (a `DeviceArch` name such as
//! `AmdRdna3`), `driver` (a Vulkan driver id name such as `AMD_PROPRIETARY` or `MESA_RADV`;
//! `unreported` matches a driver that reports none), `integrated`, `device_id` (one PCI id or a
//! list, decimal or `"0x…"`), `name` (a case-insensitive substring of the device name;
//! discouraged), `driver_version_min`/`driver_version_max` (raw `driverVersion`),
//! `subgroup_min`/`subgroup_max` (the exact reported range), `cu_min`/`cu_max` (compute units).
//! A row matching `device_id` or `name` is a DEVICE row; any other is a CLASS row.

use super::DeviceFacts;

/// Who stands behind a row's values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verified {
    /// Measured by the project's maintainers on the hardware the row names.
    Maintainer,
    /// Contributed from hardware the maintainers do not have; logged when in use.
    Contributor,
}

/// What a row matches. Every field present must hold.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Match {
    pub vendor: Option<String>,
    pub arch: Option<String>,
    pub driver: Option<String>,
    pub integrated: Option<bool>,
    pub device_id: Option<Vec<u32>>,
    pub name: Option<String>,
    pub driver_version_min: Option<u32>,
    pub driver_version_max: Option<u32>,
    pub subgroup_min: Option<u32>,
    pub subgroup_max: Option<u32>,
    pub cu_min: Option<u32>,
    pub cu_max: Option<u32>,
}

impl Match {
    /// How many key fields the row names (its specificity within a level).
    pub(crate) fn fields(&self) -> usize {
        [
            self.vendor.is_some(),
            self.arch.is_some(),
            self.driver.is_some(),
            self.integrated.is_some(),
            self.device_id.is_some(),
            self.name.is_some(),
            self.driver_version_min.is_some(),
            self.driver_version_max.is_some(),
            self.subgroup_min.is_some(),
            self.subgroup_max.is_some(),
            self.cu_min.is_some(),
            self.cu_max.is_some(),
        ]
        .iter()
        .filter(|&&b| b)
        .count()
    }

    /// A device row (PCI ids or a name) rather than a class row.
    pub(crate) fn is_device(&self) -> bool {
        self.device_id.is_some() || self.name.is_some()
    }

    pub(crate) fn matches(&self, f: &DeviceFacts) -> bool {
        let driver = f.driver.as_deref().unwrap_or("unreported");
        self.vendor.as_deref().is_none_or(|v| v == f.vendor())
            && self.arch.as_deref().is_none_or(|a| a == f.arch)
            && self.driver.as_deref().is_none_or(|d| d == driver)
            && self.integrated.is_none_or(|i| i == f.integrated)
            && self
                .device_id
                .as_ref()
                .is_none_or(|ids| ids.contains(&f.device_id))
            && self
                .name
                .as_deref()
                .is_none_or(|n| f.name.to_lowercase().contains(&n.to_lowercase()))
            && self
                .driver_version_min
                .is_none_or(|v| f.driver_version >= v)
            && self
                .driver_version_max
                .is_none_or(|v| f.driver_version <= v)
            && self.subgroup_min.is_none_or(|v| f.subgroup_min == v)
            && self.subgroup_max.is_none_or(|v| f.subgroup_max == v)
            && self.cu_min.is_none_or(|v| f.compute_units >= v)
            && self.cu_max.is_none_or(|v| f.compute_units <= v)
    }
}

/// One table row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Row {
    pub id: String,
    pub matcher: Match,
    pub verified: Verified,
    /// `source`'s fields, in file order (`by`, `device`, `driver`, `date`, `command`, `evidence`).
    pub source: Vec<(String, String)>,
    /// `family.param[@qualifier]` → the value as written, in file order.
    pub params: Vec<(String, String)>,
}

/// The fields a row's `source` must carry.
pub(crate) const SOURCE_FIELDS: &[&str] =
    &["by", "device", "driver", "date", "command", "evidence"];

/// The built-in table, as compiled in.
pub(crate) const BUILTIN: &str = include_str!("table.toml");

/// Parse a table (`label` names it in errors). Structure errors are errors here; whether each
/// parameter exists and its value is in range is the resolver's call, because a bad value in a
/// built-in row is dropped with a warning while one in a user file is fatal.
pub(crate) fn parse(text: &str, label: &str) -> Result<Vec<Row>, String> {
    let doc: toml::Table = toml::from_str(text).map_err(|e| format!("{label}: {}", e.message()))?;
    for key in doc.keys() {
        if key != "row" {
            return Err(format!(
                "{label}: unknown top-level key `{key}` (rows are `[[row]]`)"
            ));
        }
    }
    let Some(rows) = doc.get("row") else {
        return Ok(Vec::new());
    };
    let rows = rows
        .as_array()
        .ok_or_else(|| format!("{label}: `row` must be an array of tables (`[[row]]`)"))?;
    rows.iter()
        .enumerate()
        .map(|(i, r)| parse_row(r, &format!("{label} row {}", i + 1)))
        .collect()
}

fn parse_row(v: &toml::Value, label: &str) -> Result<Row, String> {
    let t = v
        .as_table()
        .ok_or_else(|| format!("{label}: a row must be a table"))?;
    for key in t.keys() {
        if !matches!(
            key.as_str(),
            "id" | "match" | "verified" | "source" | "params"
        ) {
            return Err(format!("{label}: unknown key `{key}`"));
        }
    }
    let id = t
        .get("id")
        .and_then(toml::Value::as_str)
        .ok_or_else(|| format!("{label}: missing string `id`"))?
        .to_string();
    let label = format!("{label} (`{id}`)");
    let matcher = match t.get("match") {
        Some(m) => parse_match(
            m.as_table()
                .ok_or_else(|| format!("{label}: `match` must be a table"))?,
            &label,
        )?,
        None => Match::default(),
    };
    let verified = match t.get("verified").map(|v| v.as_str()) {
        None => Verified::Contributor,
        Some(Some("maintainer")) => Verified::Maintainer,
        Some(Some("contributor")) => Verified::Contributor,
        Some(_) => {
            return Err(format!(
                "{label}: `verified` must be \"maintainer\" or \"contributor\""
            ))
        }
    };
    let source = match t.get("source") {
        None => Vec::new(),
        Some(s) => s
            .as_table()
            .ok_or_else(|| format!("{label}: `source` must be a table"))?
            .iter()
            .map(|(k, v)| {
                v.as_str()
                    .map(|s| (k.clone(), s.to_string()))
                    .ok_or_else(|| format!("{label}: `source.{k}` must be a string"))
            })
            .collect::<Result<_, _>>()?,
    };
    let params = match t.get("params") {
        None => Vec::new(),
        Some(p) => p
            .as_table()
            .ok_or_else(|| format!("{label}: `params` must be a table"))?
            .iter()
            .map(|(k, v)| {
                scalar(v).map(|s| (k.clone(), s)).ok_or_else(|| {
                    format!("{label}: `params.\"{k}\"` must be a number, boolean or string")
                })
            })
            .collect::<Result<_, _>>()?,
    };
    Ok(Row {
        id,
        matcher,
        verified,
        source,
        params,
    })
}

fn scalar(v: &toml::Value) -> Option<String> {
    Some(match v {
        toml::Value::String(s) => s.clone(),
        toml::Value::Integer(i) => i.to_string(),
        toml::Value::Boolean(b) => b.to_string(),
        _ => return None,
    })
}

fn parse_match(t: &toml::Table, label: &str) -> Result<Match, String> {
    let mut m = Match::default();
    let text = |k: &str, v: &toml::Value| {
        v.as_str()
            .map(str::to_string)
            .ok_or_else(|| format!("{label}: `match.{k}` must be a string"))
    };
    let num = |k: &str, v: &toml::Value| -> Result<u32, String> {
        let n = match v {
            toml::Value::Integer(i) => u32::try_from(*i).ok(),
            toml::Value::String(s) => match s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
                Some(hex) => u32::from_str_radix(hex, 16).ok(),
                None => s.parse().ok(),
            },
            _ => None,
        };
        n.ok_or_else(|| format!("{label}: `match.{k}` must be an unsigned 32-bit number"))
    };
    for (k, v) in t {
        match k.as_str() {
            "vendor" => {
                let s = text(k, v)?;
                if !matches!(s.as_str(), "amd" | "intel" | "nvidia" | "other") {
                    return Err(format!(
                        "{label}: `match.vendor` must be amd, intel, nvidia or other (got {s:?})"
                    ));
                }
                m.vendor = Some(s);
            }
            "arch" => {
                let s = text(k, v)?;
                if super::arch_from_name(&s).is_none() {
                    return Err(format!(
                        "{label}: `match.arch` {s:?} is not an architecture name"
                    ));
                }
                m.arch = Some(s);
            }
            "driver" => {
                let d = text(k, v)?;
                if d != "unreported" && !driver_names().contains(&d) {
                    return Err(format!(
                        "{label}: `match.driver` {d:?} is not a Vulkan driver id name (one of: \
                         unreported, {})",
                        driver_names().join(", ")
                    ));
                }
                m.driver = Some(d);
            }
            "integrated" => {
                m.integrated = Some(
                    v.as_bool()
                        .ok_or_else(|| format!("{label}: `match.integrated` must be a boolean"))?,
                );
            }
            "device_id" => {
                m.device_id = Some(match v {
                    toml::Value::Array(a) => {
                        a.iter().map(|x| num(k, x)).collect::<Result<_, _>>()?
                    }
                    one => vec![num(k, one)?],
                });
            }
            "name" => m.name = Some(text(k, v)?),
            "driver_version_min" => m.driver_version_min = Some(num(k, v)?),
            "driver_version_max" => m.driver_version_max = Some(num(k, v)?),
            "subgroup_min" => m.subgroup_min = Some(num(k, v)?),
            "subgroup_max" => m.subgroup_max = Some(num(k, v)?),
            "cu_min" => m.cu_min = Some(num(k, v)?),
            "cu_max" => m.cu_max = Some(num(k, v)?),
            other => return Err(format!("{label}: unknown match key `{other}`")),
        }
    }
    Ok(m)
}

/// Every `VkDriverId` name ash knows (`AMD_PROPRIETARY`, `MESA_RADV`, …), as a row's
/// `match.driver` and the device facts spell it.
pub(crate) fn driver_names() -> &'static [String] {
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        // The registry numbers driver ids from 1 and has fewer than 64; an id ash does not know
        // prints as its number, which the filter drops.
        (1..64)
            .map(|i| super::driver_name(ash::vk::DriverId::from_raw(i)))
            .filter(|n| n.starts_with(|c: char| c.is_ascii_alphabetic()))
            .collect()
    })
}

impl Match {
    /// Whether one device could satisfy both `self` and `other` (each key both name must be
    /// satisfiable at once; a name pattern is assumed to be).
    pub(crate) fn compatible(&self, other: &Match) -> bool {
        fn eq<T: PartialEq>(a: &Option<T>, b: &Option<T>) -> bool {
            match (a, b) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            }
        }
        fn overlap(lo: [Option<u32>; 2], hi: [Option<u32>; 2]) -> bool {
            let lo = lo.iter().flatten().max().copied().unwrap_or(0);
            let hi = hi.iter().flatten().min().copied().unwrap_or(u32::MAX);
            lo <= hi
        }
        let ids = match (&self.device_id, &other.device_id) {
            (Some(a), Some(b)) => a.iter().any(|x| b.contains(x)),
            _ => true,
        };
        eq(&self.vendor, &other.vendor)
            && eq(&self.arch, &other.arch)
            && eq(&self.driver, &other.driver)
            && eq(&self.integrated, &other.integrated)
            && eq(&self.subgroup_min, &other.subgroup_min)
            && eq(&self.subgroup_max, &other.subgroup_max)
            && ids
            && overlap(
                [self.driver_version_min, other.driver_version_min],
                [self.driver_version_max, other.driver_version_max],
            )
            && overlap([self.cu_min, other.cu_min], [self.cu_max, other.cu_max])
    }
}

/// Pairs of rows that tie — same level (class or device) and the same number of match fields —
/// that one device could match both of, and that set the same parameter key to different values:
/// which one wins would be file order, not intent. One line per conflict.
pub(crate) fn conflicts(rows: &[Row]) -> Vec<String> {
    let mut out = Vec::new();
    for (i, a) in rows.iter().enumerate() {
        for b in &rows[i + 1..] {
            if a.matcher.is_device() != b.matcher.is_device()
                || a.matcher.fields() != b.matcher.fields()
                || !a.matcher.compatible(&b.matcher)
            {
                continue;
            }
            for (k, va) in &a.params {
                if let Some((_, vb)) = b.params.iter().find(|(kb, _)| kb == k) {
                    if va != vb {
                        out.push(format!(
                            "rows `{}` and `{}` can match the same device with equal \
                             specificity and set `{k}` to {va} and {vb}",
                            a.id, b.id
                        ));
                    }
                }
            }
        }
    }
    out
}

/// The built-in rows. A parse failure is a build defect the table tests catch, so this panics.
pub(crate) fn builtin() -> &'static [Row] {
    static ROWS: std::sync::OnceLock<Vec<Row>> = std::sync::OnceLock::new();
    ROWS.get_or_init(|| parse(BUILTIN, "built-in tuning table").expect("table.toml parses"))
}

/// The built-in fixture devices, as compiled in (`fixtures.toml`).
pub(crate) const BUILTIN_FIXTURES: &str = include_str!("fixtures.toml");

/// Parse a fixture table (`[[device]]` rows).
pub(crate) fn parse_fixtures(text: &str) -> Result<Vec<(String, DeviceFacts)>, String> {
    let doc: toml::Table =
        toml::from_str(text).map_err(|e| format!("fixtures: {}", e.message()))?;
    let devices = doc
        .get("device")
        .and_then(toml::Value::as_array)
        .ok_or_else(|| "fixtures: missing `[[device]]` array".to_string())?;
    devices
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let label = format!("fixtures device {}", i + 1);
            let t = d
                .as_table()
                .ok_or_else(|| format!("{label}: a device must be a table"))?;
            let s = |k: &str| -> Result<String, String> {
                t.get(k)
                    .and_then(toml::Value::as_str)
                    .map(str::to_string)
                    .ok_or_else(|| format!("{label}: missing string `{k}`"))
            };
            let n = |k: &str| -> Result<u32, String> {
                t.get(k)
                    .and_then(toml::Value::as_integer)
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| format!("{label}: missing u32 `{k}`"))
            };
            let b = |k: &str| -> Result<bool, String> {
                t.get(k)
                    .and_then(toml::Value::as_bool)
                    .ok_or_else(|| format!("{label}: missing bool `{k}`"))
            };
            let arch_str = s("arch")?;
            let arch = super::arch_from_name(&arch_str)
                .ok_or_else(|| format!("{label}: unknown arch `{arch_str}`"))?;
            let driver = match t.get("driver") {
                None => None,
                Some(v) => Some(
                    v.as_str()
                        .ok_or_else(|| format!("{label}: `driver` must be a string"))?
                        .to_string(),
                ),
            };
            Ok((
                s("id")?,
                DeviceFacts {
                    name: s("name")?,
                    vendor_id: n("vendor_id")?,
                    device_id: n("device_id")?,
                    driver,
                    driver_version: n("driver_version")?,
                    arch: super::arch_name(arch),
                    integrated: b("integrated")?,
                    compute_units: n("compute_units")?,
                    subgroup_min: n("subgroup_min")?,
                    subgroup_max: n("subgroup_max")?,
                    wave64: b("wave64")?,
                    max_shared_memory: n("max_shared_memory")?,
                    matrix_units: b("matrix_units")?,
                    dot_accelerated: b("dot_accelerated")?,
                },
            ))
        })
        .collect()
}

/// The built-in fixture devices (`fixtures.toml`). A parse failure is a build defect the table
/// tests catch, so this panics.
pub(crate) fn builtin_fixtures() -> &'static [(String, DeviceFacts)] {
    static FIXTURES: std::sync::OnceLock<Vec<(String, DeviceFacts)>> = std::sync::OnceLock::new();
    FIXTURES.get_or_init(|| parse_fixtures(BUILTIN_FIXTURES).expect("fixtures.toml parses"))
}

/// A `(row, param)` entry in a tuning table whose removal leaves every matching device with the
/// exact same resolved value: it already matches the generic default (or an earlier row) without
/// overriding any broader matching row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RedundantDefault {
    pub row_id: String,
    pub param: String,
    pub value: String,
}

/// A non-redundant `(param, value)` pair set by two or more distinct rows to a value different
/// from the generic default, signalling that the default should be audited for promotion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DefaultAuditCandidate {
    pub param: String,
    pub value: String,
    pub default_value: String,
    pub row_ids: Vec<String>,
    pub spans_integrated_and_discrete: bool,
}

/// Results of auditing a tuning table against a set of device fixtures.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TableAudit {
    pub redundant_defaults: Vec<RedundantDefault>,
    pub default_candidates: Vec<DefaultAuditCandidate>,
}

impl TableAudit {
    /// True when the audit found neither redundant defaults nor default-audit candidates.
    pub fn is_clean(&self) -> bool {
        self.redundant_defaults.is_empty() && self.default_candidates.is_empty()
    }

    /// Human-readable summary for `infr tune audit`.
    pub fn format(&self) -> String {
        if self.is_clean() {
            return "tuning table audit: no warnings (0 redundant defaults, 0 default-audit candidates)\n"
                .to_string();
        }
        let mut out = String::new();
        if !self.redundant_defaults.is_empty() {
            out.push_str(&format!(
                "redundant defaults ({}):\n",
                self.redundant_defaults.len()
            ));
            for r in &self.redundant_defaults {
                out.push_str(&format!(
                    "  warning: row `{}` sets `{} = {}`, which already matches the resolved value without this entry\n",
                    r.row_id, r.param, r.value
                ));
            }
        }
        if !self.default_candidates.is_empty() {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&format!(
                "default-audit candidates ({}):\n",
                self.default_candidates.len()
            ));
            for c in &self.default_candidates {
                let tier = if c.spans_integrated_and_discrete {
                    " [cross-tier: integrated + discrete]"
                } else {
                    ""
                };
                out.push_str(&format!(
                    "  warning: `{} = {}` (default: `{}`) is set by {} rows{tier}:\n    {}\n",
                    c.param,
                    c.value,
                    c.default_value,
                    c.row_ids.len(),
                    c.row_ids.join(", ")
                ));
            }
        }
        out
    }
}

/// Synthesize minimal `DeviceFacts` satisfying `m` when no fixture in the fixture table matches a
/// row. When `m.integrated` is unconstrained, probe both discrete and integrated so parameters
/// whose generic default depends on `integrated` (such as `queue.family`) are evaluated on both
/// tiers.
fn synthetic_facts(m: &Match) -> Vec<DeviceFacts> {
    let vendor_id = match m.vendor.as_deref() {
        Some("amd") => crate::caps::VENDOR_AMD,
        Some("intel") => crate::caps::VENDOR_INTEL,
        Some("nvidia") => crate::caps::VENDOR_NVIDIA,
        _ => 0x1234,
    };
    let arch = m
        .arch
        .as_deref()
        .and_then(super::arch_from_name)
        .map(super::arch_name)
        .unwrap_or("Other");
    let driver = match m.driver.as_deref() {
        Some("unreported") | None => None,
        Some(d) => Some(d.to_string()),
    };
    let subgroup_min = m.subgroup_min.unwrap_or(32);
    let subgroup_max = m.subgroup_max.unwrap_or(subgroup_min.max(32));
    let compute_units = m.cu_min.or(m.cu_max).unwrap_or(32);
    let driver_version = m.driver_version_min.or(m.driver_version_max).unwrap_or(0);
    let device_id = m
        .device_id
        .as_ref()
        .and_then(|ids| ids.first().copied())
        .unwrap_or(0x0001);
    let name = m
        .name
        .clone()
        .unwrap_or_else(|| "Synthetic GPU".to_string());
    let integrated_values: &[bool] = match m.integrated {
        Some(true) => &[true],
        Some(false) => &[false],
        None => &[false, true],
    };
    integrated_values
        .iter()
        .map(|&integrated| DeviceFacts {
            name: name.clone(),
            vendor_id,
            device_id,
            driver: driver.clone(),
            driver_version,
            arch,
            integrated,
            compute_units,
            subgroup_min,
            subgroup_max,
            wave64: false,
            max_shared_memory: 65536,
            matrix_units: false,
            dot_accelerated: true,
        })
        .collect()
}

/// Audit a tuning table against a set of device fixtures for:
/// 1. Redundant defaults — `(row, param)` entries whose removal leaves every matching device with
///    the exact same resolved value.
/// 2. Multi-device default-audit candidates — non-redundant `(param, value)` entries (ignoring
///    per-card measured hardware facts such as `device.llc_bytes`) set by two or more distinct
///    rows to a value that differs from the generic default.
pub(crate) fn audit_table(rows: &[Row], fixtures: &[(String, DeviceFacts)]) -> TableAudit {
    use std::collections::BTreeMap;

    use infr_core::config::Config;

    use super::families;
    use super::resolve::{resolve_with, validate};

    let cfg = Config::default();
    let mut redundant_defaults = Vec::new();

    // Pre-resolve every fixture against the full table once.
    let fixture_baselines: Vec<Vec<(String, String)>> = fixtures
        .iter()
        .map(|(_, f)| {
            resolve_with(f, &cfg, rows, None)
                .expect("table resolves against fixture")
                .report
                .params
                .into_iter()
                .map(|p| (p.key, p.value))
                .collect()
        })
        .collect();

    struct CandidateAcc {
        row_ids: Vec<String>,
        defaults: Vec<String>,
        has_integrated: bool,
        has_discrete: bool,
    }
    let mut candidates: BTreeMap<(String, String), CandidateAcc> = BTreeMap::new();

    for (row_idx, row) in rows.iter().enumerate() {
        let matched_indices: Vec<usize> = fixtures
            .iter()
            .enumerate()
            .filter(|(_, (_, f))| row.matcher.matches(f))
            .map(|(i, _)| i)
            .collect();
        let synthetic: Vec<DeviceFacts> = if matched_indices.is_empty() {
            synthetic_facts(&row.matcher)
        } else {
            Vec::new()
        };
        let synthetic_baselines: Vec<Vec<(String, String)>> = synthetic
            .iter()
            .map(|f| {
                resolve_with(f, &cfg, rows, None)
                    .expect("table resolves against synthetic device")
                    .report
                    .params
                    .into_iter()
                    .map(|p| (p.key, p.value))
                    .collect()
            })
            .collect();

        for (param_idx, (key, raw)) in row.params.iter().enumerate() {
            let Ok((param, qual)) = families::lookup(key) else {
                continue;
            };
            let Ok(canonical_val) = validate(param, raw) else {
                continue;
            };
            let canonical_str = canonical_val.to_string();

            // Check 1: remove just this `(row_idx, param_idx)` entry and see whether every
            // matching device still resolves to the exact same parameter values.
            let mut without = rows.to_vec();
            without[row_idx].params.remove(param_idx);

            let is_redundant = if matched_indices.is_empty() {
                synthetic.iter().enumerate().all(|(si, synth)| {
                    let after: Vec<(String, String)> = resolve_with(synth, &cfg, &without, None)
                        .expect("table without entry resolves")
                        .report
                        .params
                        .into_iter()
                        .map(|p| (p.key, p.value))
                        .collect();
                    after == synthetic_baselines[si]
                })
            } else {
                matched_indices.iter().all(|&fi| {
                    let after: Vec<(String, String)> =
                        resolve_with(&fixtures[fi].1, &cfg, &without, None)
                            .expect("table without entry resolves")
                            .report
                            .params
                            .into_iter()
                            .map(|p| (p.key, p.value))
                            .collect();
                    after == fixture_baselines[fi]
                })
            };

            if is_redundant {
                redundant_defaults.push(RedundantDefault {
                    row_id: row.id.clone(),
                    param: key.clone(),
                    value: canonical_str,
                });
                continue;
            }

            // Check 2: non-redundant entries that differ from the generic default (skipping
            // per-card measured hardware facts like `device.llc_bytes`).
            if families::MEASURED.contains(&param.key().as_str()) {
                continue;
            }

            let slots: Vec<families::Qual> = match qual {
                Some(q) => vec![Some(q)],
                None => families::slots(param),
            };
            let mut row_defaults = Vec::new();
            let mut row_has_integrated = false;
            let mut row_has_discrete = false;
            let mut check_device = |f: &DeviceFacts| {
                let mut differed = false;
                for &slot in &slots {
                    let mut def = (param.default)(f, slot);
                    if let Some((used, _)) = families::in_use(param, f, &def) {
                        def = used;
                    }
                    if def != canonical_val {
                        differed = true;
                        let s = def.to_string();
                        if !row_defaults.contains(&s) {
                            row_defaults.push(s);
                        }
                    }
                }
                if differed {
                    if f.integrated {
                        row_has_integrated = true;
                    } else {
                        row_has_discrete = true;
                    }
                }
            };
            if matched_indices.is_empty() {
                for synth in &synthetic {
                    check_device(synth);
                }
            } else {
                for &fi in &matched_indices {
                    check_device(&fixtures[fi].1);
                }
            }
            if row_defaults.is_empty() {
                continue;
            }

            let acc = candidates
                .entry((key.clone(), canonical_str))
                .or_insert_with(|| CandidateAcc {
                    row_ids: Vec::new(),
                    defaults: Vec::new(),
                    has_integrated: false,
                    has_discrete: false,
                });
            if !acc.row_ids.contains(&row.id) {
                acc.row_ids.push(row.id.clone());
            }
            for d in row_defaults {
                if !acc.defaults.contains(&d) {
                    acc.defaults.push(d);
                }
            }
            acc.has_integrated |= row_has_integrated;
            acc.has_discrete |= row_has_discrete;
        }
    }

    let mut default_candidates: Vec<DefaultAuditCandidate> = candidates
        .into_iter()
        .filter(|(_, acc)| acc.row_ids.len() >= 2)
        .map(|((param, value), acc)| DefaultAuditCandidate {
            param,
            value,
            default_value: acc.defaults.join(" / "),
            row_ids: acc.row_ids,
            spans_integrated_and_discrete: acc.has_integrated && acc.has_discrete,
        })
        .collect();

    default_candidates.sort_by(|a, b| {
        b.spans_integrated_and_discrete
            .cmp(&a.spans_integrated_and_discrete)
            .then_with(|| a.param.cmp(&b.param))
            .then_with(|| a.value.cmp(&b.value))
    });

    TableAudit {
        redundant_defaults,
        default_candidates,
    }
}

/// Audit the built-in Vulkan tuning table (`table.toml`) against the built-in device fixtures
/// (`fixtures.toml`). Runs offline without opening any Vulkan device.
pub fn audit_builtin_table() -> TableAudit {
    audit_table(builtin(), builtin_fixtures())
}
