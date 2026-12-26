//! The config-file layer: TOML → [`PartialConfig`], plus the file lookup.
//!
//! **Format.** Section path == struct path, and the file speaks the POSITIVE field names —
//! `gemm_warp = false` — and so does the environment (`INFR_GEMM_WARP=0`).
//!
//! ```toml
//! [device]
//! ctx = "32k"          # the shared size grammar: 8192 / 256k / 50%
//!
//! [kv]
//! type_k = "q8_0"
//!
//! [kernels.vulkan]
//! gemm_warp = false
//! ```
//!
//! **Lookup (first EXISTING file wins, no merging across files):**
//! 1. `--config <PATH>` — an error if the path does not exist,
//! 2. `./infr.toml`,
//! 3. `$XDG_CONFIG_HOME/infr/config.toml`, else `~/.config/infr/config.toml`.
//!
//! An absent file is a no-op, never an error. A MALFORMED file is an error.
//!
//! **Unknown keys warn and are ignored.** That is what lets an older binary read
//! a file written for a newer one, and keeps a file that names a deleted knob loading. Typo
//! protection comes from the warning line, not from a hard failure. `--set` is the opposite: an
//! unknown path there is a hard error, because it was typed for this run. A value of the wrong
//! TYPE for a KNOWN key stays a hard error either way.
//!
//! The walk is over `toml::Value` rather than a serde-derived struct precisely because
//! `deny_unknown_fields` can only fail — it cannot warn-and-continue, and it cannot name the
//! surviving keys.

use std::path::{Path, PathBuf};

use super::partial::Spelled;
use super::{Config, ConfigError, PartialConfig, SetPathError};

/// Resolve and parse the config file. Returns the layer plus the file it came from; `None` means
/// no file was found anywhere in the lookup, which is a no-op.
///
/// Any unknown-key warnings are emitted through `tracing::warn!` here; use [`parse_str`] for the
/// pure half.
pub fn load(explicit: Option<&Path>) -> Result<(PartialConfig, Option<PathBuf>), ConfigError> {
    let Some(path) = discover(explicit)? else {
        return Ok((PartialConfig::default(), None));
    };
    let text = std::fs::read_to_string(&path).map_err(|source| ConfigError::Io {
        path: path.clone(),
        source,
    })?;
    let (partial, warnings) = parse_str(&text, &path)?;
    for w in warnings {
        tracing::warn!("{w}");
    }
    Ok((partial, Some(path)))
}

/// The lookup (module docs). `Ok(None)` = nothing found (not an error).
pub fn discover(explicit: Option<&Path>) -> Result<Option<PathBuf>, ConfigError> {
    if let Some(p) = explicit {
        // An EXPLICIT path that is not there is a user error — unlike the default locations.
        return if p.exists() {
            Ok(Some(p.to_path_buf()))
        } else {
            Err(ConfigError::Missing(p.to_path_buf()))
        };
    }
    let cwd = PathBuf::from("infr.toml");
    if cwd.exists() {
        return Ok(Some(cwd));
    }
    // Not `INFR_*` and not engine configuration — the standard XDG location of the file itself,
    // which by definition cannot come from the file. Resolved through `infr-plat` because a
    // `$HOME` spelling finds nothing on Windows, where that variable is not normally set, and
    // the global step would be skipped there silently.
    let global = infr_plat::paths::config_dir().map(|b| b.join("config.toml"));
    Ok(global.filter(|p| p.exists()))
}

/// Parse TOML text into a layer. Returns the layer plus one warning line per unknown key.
///
/// `label` only appears in messages — it does not have to exist on disk, which is what lets the
/// precedence tests drive this with a string literal.
pub fn parse_str(text: &str, label: &Path) -> Result<(PartialConfig, Vec<String>), ConfigError> {
    let doc: toml::Table = toml::from_str(text).map_err(|e| ConfigError::Toml {
        path: label.to_path_buf(),
        message: e.message().to_string(),
    })?;
    let known = Config::all_paths();
    let mut partial = PartialConfig::default();
    let mut warnings = Vec::new();
    walk(&doc, "", &known, &mut partial, &mut warnings)?;
    // A relative tuning-file path inside a config file names a file beside THAT file, the usual
    // convention for a path in a config file; `INFR_TUNE_FILE` and `--set` stay relative to the
    // working directory.
    if let Some(Some(tf)) = &mut partial.kernels.vulkan.tuning.file
        && tf.is_relative()
        && let Some(dir) = label.parent().filter(|d| !d.as_os_str().is_empty())
    {
        *tf = dir.join(&*tf);
    }
    // Same convention for `chat.template_file` inside a config file; `INFR_CHAT_TEMPLATE_FILE`,
    // `--chat-template-file` and `--set` stay relative to the working directory.
    if let Some(Some(tf)) = &mut partial.chat.template_file
        && tf.is_relative()
        && let Some(dir) = label.parent().filter(|d| !d.as_os_str().is_empty())
    {
        *tf = dir.join(&*tf);
    }
    super::tune::stamp_layer(&mut partial, super::TuneLevel::Config);
    Ok((partial, warnings))
}

/// Recursive descent over the document, turning each leaf into a `set_path` call, an array with
/// its elements kept apart.
fn walk(
    table: &toml::Table,
    prefix: &str,
    known: &[String],
    out: &mut PartialConfig,
    warnings: &mut Vec<String>,
) -> Result<(), ConfigError> {
    for (key, value) in table {
        let path = format!("{prefix}{key}");
        if let toml::Value::Table(sub) = value {
            // A table is only a SECTION if some known path lives under it, or if it IS a known
            // leaf (an open map such as `kernels.vulkan.tune`, whose keys the schema does not fix
            // and whose leaf type checks them); otherwise the whole subtree is unknown and
            // warning once beats warning per leaf.
            let section_prefix = format!("{path}.");
            if known
                .iter()
                .any(|k| k.starts_with(&section_prefix) || *k == path)
                || is_below_open_map(&path, known)
            {
                walk(sub, &section_prefix, known, out, warnings)?;
            } else {
                warnings.push(unknown_line(&path));
            }
            continue;
        }
        // Checked before the value is: `set_path` calls a section's own name unknown, which
        // would only warn and drop all the section holds.
        let section_prefix = format!("{path}.");
        if known.iter().any(|k| k.starts_with(&section_prefix)) {
            return Err(ConfigError::Value {
                message: format!("is a section, which must be written as `[{path}]`"),
                path,
            });
        }
        let set = match value {
            toml::Value::Array(items) => items
                .iter()
                .map(scalar)
                .collect::<Option<Vec<_>>>()
                .map(|items| out.set_spelled(&path, Spelled::Array(&items))),
            _ => scalar(value).map(|raw| out.set_path(&path, &raw)),
        };
        let Some(set) = set else {
            // A value of a shape no key takes is an error only on a key that exists.
            if matches!(
                PartialConfig::default().set_path(&path, ""),
                Err(SetPathError::Unknown)
            ) {
                warnings.push(unknown_line(&path));
                continue;
            }
            return Err(ConfigError::Value {
                path,
                message: "expected a string, number, boolean, or an array of those".to_string(),
            });
        };
        match set {
            Ok(()) => {}
            Err(SetPathError::Unknown) => warnings.push(unknown_line(&path)),
            Err(SetPathError::Value(message)) => return Err(ConfigError::Value { path, message }),
        }
    }
    Ok(())
}

/// Whether `path` lies strictly below a known leaf — a nested table inside an open map
/// (`[kernels.vulkan.tune.gemv_sg]`).
fn is_below_open_map(path: &str, known: &[String]) -> bool {
    known.iter().any(|k| {
        path.strip_prefix(k.as_str())
            .is_some_and(|r| r.starts_with('.'))
    })
}

/// The one line an unknown key prints. Shaped so a typo is obvious at a glance.
fn unknown_line(path: &str) -> String {
    match super::suggest_path(path) {
        Some(s) => format!("[infr] config: unknown key `{path}` (ignored) — did you mean `{s}`?"),
        None => format!("[infr] config: unknown key `{path}` (ignored)"),
    }
}

/// A TOML scalar in the `--set` spelling. `None` for a value shape no config field can hold.
fn scalar(value: &toml::Value) -> Option<String> {
    Some(match value {
        toml::Value::String(s) => s.clone(),
        toml::Value::Integer(i) => i.to_string(),
        toml::Value::Float(f) => f.to_string(),
        toml::Value::Boolean(b) => b.to_string(),
        toml::Value::Array(_) | toml::Value::Datetime(_) | toml::Value::Table(_) => return None,
    })
}
