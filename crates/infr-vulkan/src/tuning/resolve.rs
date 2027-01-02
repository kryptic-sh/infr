//! Resolution: most specific wins, per parameter.
//!
//! Levels, lowest first: the generic default (derived from the device's facts), class rows,
//! device rows, the user's tuning file (class rows, then device rows), config, environment,
//! command line, a pin in code (`TuneMap::pin`). A setting replaces the
//! value below it only for the parameter (and qualifier) it names. Within one level:
//!
//! - rows apply in order of how many match fields they name, so the more specific row wins; an
//!   unqualified setting (`mmv_mw.decode_int8`) applies before a qualified one
//!   (`mmv_mw.decode_int8@q4_k`);
//! - at a config, environment, command-line or code-pin level, tuning keys apply unqualified
//!   before qualified, as rows do, and otherwise in the order the layers gave them, so the later
//!   wins.
//!
//! A built-in row value that fails validation is dropped with a warning and the parameter falls
//! through to the level below; a value the USER wrote (tuning file, config, environment, command
//! line) that fails is a hard error naming where it came from.

use std::path::{Path, PathBuf};

use infr_core::config::{Config, TuneLevel};

use super::families::{self, Kind, PARAMS, Param, Qual, Value};
use super::report::{ParamReport, RowReport, TuningReport};
use super::table::{self, Row, Verified};
use super::{DeviceFacts, LinearLineup, Tuning, width};

/// The resolved set and its report.
#[derive(Debug)]
pub struct Resolved {
    pub tuning: Tuning,
    pub report: TuningReport,
}

/// Where a setting sits in the order. Later stages win.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Stage {
    ClassRow,
    DeviceRow,
    FileClassRow,
    FileDeviceRow,
    User(TuneLevel),
}

/// One setting of one parameter, from any level.
struct Setting {
    stage: Stage,
    /// The order within the stage (see the module docs); later wins.
    rank: (usize, bool, usize),
    param: &'static Param,
    qual: Qual,
    value: Value,
    label: String,
}

/// The user's tuning file, read and parsed once by [`read_tuning_file`].
pub type TuningFile = (PathBuf, Vec<Row>);

/// Read and parse the tuning file `cfg` names, if any: a listing that resolves several devices
/// reads it once rather than once per device.
pub fn read_tuning_file(cfg: &Config) -> Result<Option<TuningFile>, String> {
    match &cfg.kernels.vulkan.tuning.file {
        Some(path) => Ok(Some((path.clone(), read_file(path)?))),
        None => Ok(None),
    }
}

/// Resolve against the built-in table and the tuning file `cfg` names.
pub fn resolve(facts: &DeviceFacts, cfg: &Config) -> Result<Resolved, String> {
    let file = read_tuning_file(cfg)?;
    resolve_with_file(facts, cfg, file.as_ref())
}

/// [`resolve`], over a tuning file [`read_tuning_file`] already returned.
pub fn resolve_with_file(
    facts: &DeviceFacts,
    cfg: &Config,
    file: Option<&TuningFile>,
) -> Result<Resolved, String> {
    check_file(cfg, file);
    resolve_with_file_quiet(facts, cfg, file)
}

/// [`resolve_with_file`] without the tuning file's and the config's own warnings: a listing that
/// resolves several devices gives those once through [`check_file`].
pub fn resolve_with_file_quiet(
    facts: &DeviceFacts,
    cfg: &Config,
    file: Option<&TuningFile>,
) -> Result<Resolved, String> {
    resolve_only(
        facts,
        cfg,
        table::builtin(),
        file.map(|(path, rows)| (path.as_path(), rows.clone())),
    )
}

/// The warnings that are a property of the tuning file and the config rather than of one device:
/// a row conflict in the file, and a `disable` id that names no row. A listing that resolves
/// several devices runs this once instead of repeating each warning per device.
pub fn check_file(cfg: &Config, file: Option<&TuningFile>) {
    check_scope(
        cfg,
        table::builtin(),
        file.map(|(path, rows)| (path.as_path(), rows.as_slice())),
    );
}

fn check_scope(cfg: &Config, builtin: &[Row], file: Option<(&Path, &[Row])>) {
    if let Some((path, rows)) = file {
        for c in table::conflicts(rows) {
            tracing::warn!(
                "[infr] tuning file {}: {c} — the later row wins",
                path.display()
            );
        }
    }
    for id in &cfg.kernels.vulkan.tuning.disable {
        let known = builtin.iter().any(|r| &r.id == id)
            || file.is_some_and(|(_, rows)| rows.iter().any(|r| &r.id == id));
        if !known {
            tracing::warn!("[infr] tuning: kernels.vulkan.tuning.disable names no row `{id}`");
        }
    }
}

fn read_file(path: &Path) -> Result<Vec<Row>, String> {
    let label = format!("tuning file {}", path.display());
    let text = std::fs::read_to_string(path).map_err(|e| format!("{label}: {e}"))?;
    table::parse(&text, &label)
}

/// [`resolve`] over explicit rows, for the tests: `builtin` stands in for the compiled-in table.
pub fn resolve_with(
    facts: &DeviceFacts,
    cfg: &Config,
    builtin: &[Row],
    file: Option<(&Path, Vec<Row>)>,
) -> Result<Resolved, String> {
    check_scope(
        cfg,
        builtin,
        file.as_ref().map(|(path, rows)| (*path, rows.as_slice())),
    );
    resolve_only(facts, cfg, builtin, file)
}

/// The resolution itself: what a device's facts and the settings make of the table and the file,
/// with [`check_scope`]'s warnings left to the caller.
fn resolve_only(
    facts: &DeviceFacts,
    cfg: &Config,
    builtin: &[Row],
    file: Option<(&Path, Vec<Row>)>,
) -> Result<Resolved, String> {
    let tcfg = &cfg.kernels.vulkan.tuning;
    let disabled = |id: &str| tcfg.disable.iter().any(|d| d == id);
    let mut settings: Vec<Setting> = Vec::new();
    let mut rows_report: Vec<RowReport> = Vec::new();

    // ── rows: built-in (class, device), then the user's file ─────────────────
    let builtin_rows = if tcfg.rows { builtin } else { &[] };
    for (i, row) in builtin_rows.iter().enumerate() {
        if disabled(&row.id) || !row.matcher.matches(facts) {
            continue;
        }
        let stage = if row.matcher.is_device() {
            Stage::DeviceRow
        } else {
            Stage::ClassRow
        };
        let set = row_settings(facts, row, stage, i, "row", &mut settings, |msg| {
            tracing::warn!("[infr] tuning: {msg} — value dropped, the level below applies");
            Ok(())
        })?;
        note_row(row, &set, &mut rows_report, stage);
    }
    if let Some((path, rows)) = &file {
        for (i, row) in rows.iter().enumerate() {
            if disabled(&row.id) || !row.matcher.matches(facts) {
                continue;
            }
            let (stage, label) = if row.matcher.is_device() {
                (
                    Stage::FileDeviceRow,
                    format!("tuning file {} device row", path.display()),
                )
            } else {
                (
                    Stage::FileClassRow,
                    format!("tuning file {} row", path.display()),
                )
            };
            let set = row_settings(facts, row, stage, i, &label, &mut settings, Err)?;
            note_row(row, &set, &mut rows_report, stage);
        }
    }

    // ── config, environment, command line ────────────────────────────────────
    let tune = &cfg.kernels.vulkan.tune;
    for (i, e) in tune.entries.iter().enumerate() {
        let label = key_label(e.level, &e.key);
        let (param, qual) = families::lookup(&e.key).map_err(|m| format!("{label}: {m}"))?;
        let value =
            validate_on(facts, param, &e.value).map_err(|m| format!("{label}: `{}` {m}", e.key))?;
        // The order `TuneMap::value_for` reads the same entries in (`tuning::tests` holds the two
        // equal).
        let (level, qualified, index) = infr_core::config::tune::apply_order(e, i);
        settings.push(Setting {
            stage: Stage::User(level),
            rank: (0, qualified, index),
            param,
            qual,
            value,
            label,
        });
    }

    // ── apply, per parameter and qualifier ───────────────────────────────────
    settings.sort_by_key(|s| (s.stage, s.rank));
    let mut tuning = Tuning::default();
    let mut params = Vec::new();
    for p in PARAMS {
        for slot in families::slots(p) {
            let mut value = (p.default)(facts, slot);
            let mut source = if p.kind == Kind::Fixed {
                "fixed"
            } else {
                "default"
            }
            .to_string();
            for s in settings
                .iter()
                .filter(|s| std::ptr::eq(s.param, p) && (s.qual.is_none() || s.qual == slot))
            {
                value = s.value.clone();
                source.clone_from(&s.label);
            }
            let resolved = |key: &str| {
                params
                    .iter()
                    .find(|r: &&ParamReport| r.key == key)
                    .map(|r| r.source.as_str())
            };
            if let Some((followed, from)) = width::follow(p, &source, facts, &tuning, resolved) {
                (value, source) = (followed, from);
            }
            if let Some((followed, from)) =
                families::follow_one_subgroup_width(p, &source, &tuning, resolved)
            {
                (value, source) = (followed, from);
            }
            if let Some((followed, from)) = follow_lineup(p, &source, &tuning, resolved) {
                (value, source) = (followed, from);
            }
            if let Some((used, why)) = families::in_use(p, facts, &value) {
                tracing::warn!("[infr] tuning: `{}` {why} — using {used}", p.key());
                source = format!("{source}; {why}, so {used} is used");
                value = used;
            }
            if p.kind != Kind::Fixed {
                (p.set)(&mut tuning, slot, &value);
            }
            let key = match families::qual_name(p, slot) {
                Some(q) => format!("{}@{q}", p.key()),
                None => p.key(),
            };
            params.push(ParamReport {
                key,
                value: value.to_string(),
                source,
                kind: p.kind.name(),
                range: p.ty.describe(),
                axis: p.axis.name(),
                rule: p.rule,
                doc: p.doc,
            });
        }
    }
    for r in &rows_report {
        if r.verified == "contributor" && !r.params.is_empty() {
            tracing::info!(
                "[infr] tuning: contributed row `{}` is in use (unverified here); \
                 `--set kernels.vulkan.tuning.disable={}` turns it off",
                r.id,
                r.id
            );
        }
    }
    Ok(Resolved {
        tuning,
        report: TuningReport::new(facts, rows_report, params, !tcfg.rows),
    })
}

/// Validate one written value for `p`: the parameter must not be fixed, and the value must parse
/// into its type and range.
pub fn validate(p: &Param, raw: &str) -> Result<Value, String> {
    if p.kind == Kind::Fixed {
        return Err(format!(
            "is fixed: it must equal the literal its shader is compiled with ({})",
            p.rule
        ));
    }
    p.ty.parse(raw)
}

/// [`validate`], and whether the device `facts` describes can take the value.
fn validate_on(facts: &DeviceFacts, p: &Param, raw: &str) -> Result<Value, String> {
    let value = validate(p, raw)?;
    width::check(p, facts, &value)?;
    Ok(value)
}

/// Turn one matched row's params into settings. `on_bad` decides what an unknown key or a value
/// that fails validation does: a built-in row's is warned about and skipped (`Ok`), a user
/// file's is fatal (`Err`). Returns the keys the row set.
fn row_settings(
    facts: &DeviceFacts,
    row: &Row,
    stage: Stage,
    index: usize,
    what: &str,
    out: &mut Vec<Setting>,
    on_bad: impl Fn(String) -> Result<(), String>,
) -> Result<Vec<String>, String> {
    let mut set = Vec::new();
    let label = match stage {
        Stage::DeviceRow => format!("device {what} {}", row.id),
        _ => format!("{what} {}", row.id),
    };
    for (key, raw) in &row.params {
        let resolved = families::lookup(key)
            .and_then(|(p, q)| validate_on(facts, p, raw).map(|v| (p, q, v)))
            .map_err(|m| format!("{label}: `{key}` {m}"));
        match resolved {
            Ok((param, qual, value)) => {
                out.push(Setting {
                    stage,
                    rank: (row.matcher.fields(), qual.is_some(), index),
                    param,
                    qual,
                    value,
                    label: label.clone(),
                });
                set.push(key.clone());
            }
            Err(msg) => on_bad(msg)?,
        }
    }
    Ok(set)
}

fn note_row(row: &Row, set: &[String], out: &mut Vec<RowReport>, stage: Stage) {
    out.push(RowReport {
        id: row.id.clone(),
        level: match stage {
            Stage::ClassRow => "class",
            Stage::DeviceRow => "device",
            Stage::FileClassRow | Stage::FileDeviceRow | Stage::User(_) => "file",
        },
        verified: match row.verified {
            Verified::Maintainer => "maintainer",
            Verified::Contributor => "contributor",
        },
        params: set.to_vec(),
    });
}

/// When `linear.lineup` was set by a non-default level to `Float` or `Int8`, `gemv.kq_fma` and
/// `gemm.kq_fma` follow it unless they were themselves set explicitly.
fn follow_lineup<'a>(
    p: &Param,
    source: &str,
    tuning: &Tuning,
    resolved: impl Fn(&str) -> Option<&'a str>,
) -> Option<(Value, String)> {
    let is_kq_fma = (p.family == "gemv" || p.family == "gemm") && p.name == "kq_fma";
    if !is_kq_fma || source != "default" {
        return None;
    }
    let from = resolved("linear.lineup")?;
    if from == "default" {
        return None;
    }
    let followed = match tuning.linear_lineup {
        LinearLineup::Float => true,
        LinearLineup::Int8 => false,
        LinearLineup::Auto => return None,
    };
    Some((
        Value::Bool(followed),
        format!("follows linear.lineup: {from}"),
    ))
}

/// The source label of a tuning key set at `level`.
fn key_label(level: TuneLevel, key: &str) -> String {
    match level {
        TuneLevel::Config => format!("config kernels.vulkan.tune.{key}"),
        TuneLevel::Env => format!("env INFR_TUNE ({key})"),
        TuneLevel::Cli => format!("cli --set kernels.vulkan.tune.{key}"),
        TuneLevel::Code => format!("code pin {key}"),
    }
}
