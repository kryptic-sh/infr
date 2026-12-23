//! Resolving the layers into a `Config`, and what is reported on the way.

use std::path::{Path, PathBuf};

use super::{cli, env, file, manifest, Config, ConfigError, ConfigOverrides, PartialConfig};

impl Config {
    /// Fold `layers` (LOWEST precedence first) over [`Config::default`].
    ///
    /// `load_from_layers(&[])` is exactly `Config::default()` — the property
    /// `default_config_matches_documented_defaults` pins.
    pub fn load_from_layers(layers: &[PartialConfig]) -> Config {
        let mut merged = PartialConfig::default();
        for layer in layers {
            merged.merge(layer.clone());
        }
        let mut cfg = Config::default();
        // Any layer (file, env, CLI) that named the key counts; the field is set here from the
        // merge, not through a layer of its own.
        let overflow_specified = merged.is_path_set("kv.overflow");
        merged.apply(&mut cfg);
        cfg.kv.overflow_specified = overflow_specified;
        cfg
    }

    /// [`Config::load_from_layers`], then refuse a merged value outside its accepted range.
    ///
    /// The fold itself stays infallible so `load_from_layers(&[]) == Config::default()` holds for
    /// callers that build a config by hand; every route that turns user input into a `Config`
    /// ([`Config::load`], [`Config::load_from_env`]) goes through this instead.
    pub fn resolve(layers: &[PartialConfig]) -> Result<Config, ConfigError> {
        let cfg = Config::load_from_layers(layers);
        cfg.sampling.validate()?;
        cfg.kernels.vulkan.validate()?;
        Ok(cfg)
    }

    /// Resolve the four layers: `Default` < file < env < CLI.
    ///
    /// Reads the process environment (through [`ConfigLayer::env`]) and the filesystem; every
    /// other entry point in this module is pure, so the tests never need either.
    pub fn load(overrides: &ConfigOverrides) -> Result<Config, ConfigError> {
        let (file_layer, file_path) = ConfigLayer::file(overrides.config_path.as_deref())?;
        let env_layer = ConfigLayer::env()?;
        let cli_layer = ConfigLayer::cli(overrides)?;
        let cfg = Config::resolve(&[file_layer.clone(), env_layer, cli_layer])?;
        // The file MAY set the diagnostic knobs, but it has to say so — otherwise
        // "why is my server printing timings" is unanswerable from the command line.
        if let Some(path) = &file_path {
            if let Some(line) = announce_file_diagnostics(&file_layer, path) {
                tracing::info!("{line}");
            }
        }
        Ok(cfg)
    }

    /// The `Default` < environment fold, with no file and no CLI layer.
    ///
    /// For `CpuBackend::new` / `CpuBackend::reference`, the env-sourced twins of
    /// `new_with`/`reference_with` that a library caller may legitimately want.
    ///
    /// It is NOT `Config::load`: no file layer (these knobs were env-only before the migration, so
    /// reading a file here would ADD behaviour, and the diagnostics banner would print twice).
    ///
    /// Fallible, like [`Config::load`]: an `INFR_*` value the engine rejects (a malformed number,
    /// size or MiB count, a bad device list, `INFR_TUNE`) is an error the caller propagates.
    /// Falling back to the defaults would silently drop the limit the user tried to set.
    pub fn load_from_env() -> Result<Config, ConfigError> {
        let layer = ConfigLayer::env()?;
        Config::resolve(&[layer])
    }

    /// Every dotted config path, in declaration order. The TOML schema, `--set`'s path set and
    /// the manifest's `path` column are all checked against THIS list.
    pub fn all_paths() -> Vec<String> {
        let mut out = Vec::new();
        Config::collect_paths("", &mut out);
        out
    }
}

/// The one line printed when a config FILE moved a `prof.*` / `debug.*` knob off its default.
/// Returns `None` when the file set no diagnostics. Split out from
/// [`Config::load`] so it is testable without capturing stderr.
pub fn announce_file_diagnostics(file_layer: &PartialConfig, path: &Path) -> Option<String> {
    let defaults = Config::default();
    let mut applied = Config::default();
    file_layer.clone().apply(&mut applied);
    let changed: Vec<String> = Config::all_paths()
        .into_iter()
        .filter(|p| p.starts_with("prof.") || p.starts_with("debug."))
        .filter(|p| file_layer.is_path_set(p) && applied.path_value(p) != defaults.path_value(p))
        .map(|p| format!("{p} = {}", applied.path_value(&p).unwrap_or_default()))
        .collect();
    if changed.is_empty() {
        return None;
    }
    Some(format!(
        "[infr] config: {} changed diagnostics: {}",
        path.display(),
        changed.join(", ")
    ))
}

/// Warn, once per process, about each set `INFR_*` variable that nothing reads: a misspelt or
/// removed one would otherwise change nothing without a word.
fn warn_unknown_env() {
    static WARNED: std::sync::Once = std::sync::Once::new();
    WARNED.call_once(|| {
        for name in unknown_env_names(std::env::vars_os().map(|(name, _)| name)) {
            let message = format!("{name} is not a setting infr knows; it is ignored");
            if tracing::dispatcher::has_been_set() {
                tracing::warn!("{message}");
            } else {
                // print-ok: a test or gate run installs no subscriber, and must still say it
                eprintln!("warning: {message}");
            }
        }
    });
}

/// The `INFR_*` names among `set` that are neither a config key's variable nor a test, probe or
/// build variable, sorted.
pub(super) fn unknown_env_names(set: impl Iterator<Item = std::ffi::OsString>) -> Vec<String> {
    let known = |name: &str| {
        name.contains("_TEST_")
            || manifest::KEYS.iter().any(|key| key.env == name)
            || manifest::NOT_MIGRATED.iter().any(|(env, _)| *env == name)
    };
    let mut unknown: Vec<String> = set
        .filter_map(|name| name.into_string().ok())
        .filter(|name| name.starts_with("INFR_") && !known(name))
        .collect();
    unknown.sort_unstable();
    unknown
}

/// The four layer parsers. Each returns a [`PartialConfig`] — never a resolved `Config` — so the
/// fold, not the parser, decides precedence.
pub struct ConfigLayer;

impl ConfigLayer {
    /// The config-file layer, resolved through the 3-step lookup (`--config <PATH>` →
    /// `./infr.toml` → `$XDG_CONFIG_HOME/infr/config.toml`, else `~/.config/infr/config.toml`).
    /// First existing file wins; there is no merging across files.
    ///
    /// Returns the layer AND the file it came from (`None` = no file found, which is a no-op, not
    /// an error). Unknown keys are warned about on stderr and ignored.
    pub fn file(explicit: Option<&Path>) -> Result<(PartialConfig, Option<PathBuf>), ConfigError> {
        file::load(explicit)
    }

    /// The environment layer, over the REAL process environment.
    ///
    /// This thin wrapper is the only impure entry point; [`env::parse`] takes an injected reader,
    /// so tests drive it with a `HashMap` and never touch the process environment.
    pub fn env() -> Result<PartialConfig, ConfigError> {
        warn_unknown_env();
        env::parse(&|k| std::env::var(k).ok())
    }

    /// The CLI layer: bespoke flags plus `--set <config.path>=<value>`.
    pub fn cli(overrides: &ConfigOverrides) -> Result<PartialConfig, ConfigError> {
        cli::parse(overrides)
    }
}
