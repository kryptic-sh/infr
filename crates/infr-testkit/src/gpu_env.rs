//! The test-environment knobs every GPU test helper must honour, in one place.
//!
//! `INFR_FORCE_WAVE64` (`kernels.vulkan.force_wave64`) runs the Vulkan backend's wave64 path, the
//! one AMD GCN takes, on a GPU that could pin 32 — so a run with it set is a test OF that path.
//! Helpers that build a backend through `VulkanBackend::new` get it from the environment layer
//! already; helpers that start from `Config::default()` must apply it with [`honour_env`]. And a
//! helper that SKIPS when no backend opens must not skip when the knob is set, nor when `INFR_DEV`
//! names a Vulkan device: there the failure to open IS the result, so [`gpu_or_skip`] panics with
//! it instead. [`gpu_or_skip_noted`] also writes the skip line, [`gpu_devices_or_skip_noted`]
//! is its twin for a test that lists the devices.
//!
//! It also hosts [`env_config`], the config the environment alone loads, which GPU and CPU tests
//! alike take their `INFR_*` knobs from, so each holds the value the CLI resolves.

use std::ffi::OsString;
use std::fmt::Display;
use std::io::Write;

use infr_core::config::manifest::KEYS;
use infr_core::config::{Config, ConfigLayer, PartialConfig};

/// The config the test environment alone loads: the shipped defaults under the environment
/// layer, so each `INFR_*` knob a helper takes from it holds the value the CLI resolves from the
/// same environment.
pub fn env_config() -> Config {
    Config::load_from_layers(&[ConfigLayer::env().expect("test environment config")])
}

/// Whether `INFR_FORCE_WAVE64` is set, read through the config's environment layer like every
/// other `INFR_*` knob.
pub fn force_wave64() -> bool {
    env_config().kernels.vulkan.force_wave64
}

/// Apply the GPU-path knobs of the test environment to a config a helper built by hand: the forced
/// wave64 path (which, like the masks below, only switches on: unset, it leaves a helper's own
/// `true` alone); `INFR_TUNE_ROWS=0` (`kernels.vulkan.tuning.rows`), which runs every tuning
/// parameter at its generic default, so a run with it set tests the kernels a device with no table
/// row gets, and which unset leaves a helper's own `false` alone; `INFR_TUNE`
/// (`kernels.vulkan.tune`), which forces single tuning parameters, so a run with
/// `INFR_TUNE=gemv.kq_fma=true` tests the kernels a device without an accelerated int8 dot gets;
/// `INFR_TUNE_FILE` (`kernels.vulkan.tuning.file`), a tuning file of rows applied above the
/// built-in table's, and `INFR_TUNE_DISABLE` (`kernels.vulkan.tuning.disable`), the ids of table
/// rows to ignore, each replacing the helper's own value when set, as a higher config layer does;
/// and `INFR_COOPMAT=0` (`kernels.vulkan.coopmat`),
/// `INFR_F16=0` (`kernels.vulkan.f16`) and `INFR_I8_DOT=0` (`kernels.vulkan.i8_dot`), which mask
/// the cooperative-matrix tiers, float16 and the packed int8 dot, so a run with them set tests the
/// kernels a device without them gets. They only mask: unset, they leave a helper's own `false`
/// alone. A test that pins a parameter itself adds its setting after this, at a higher level (see
/// [`env_config_with_tune`]).
pub fn honour_env(cfg: &mut Config) {
    carry_gpu_knobs(&ConfigLayer::env().expect("test environment config"), cfg);
}

/// The config a GPU test helper starts from: the shipped defaults, on the device the environment
/// names (`INFR_DEV`, `device.dev`; unset keeps the backend's default pick), with [`honour_env`]'s
/// GPU knobs. No other environment knob reaches it, so a test's own settings are the only ones
/// that differ from the defaults; set them on the result.
pub fn env_device_config() -> Config {
    env_device_config_in(&ConfigLayer::env().expect("test environment config"))
}

/// The `INFR_*` config settings among the variables named in `set` whose config path neither
/// [`env_device_config`] takes nor `also_taken` answers for. Variables that are not config
/// settings (test and probe knobs) are never listed.
pub fn env_settings_left_out(
    set: impl Iterator<Item = OsString>,
    also_taken: impl Fn(&str) -> bool,
) -> Vec<&'static str> {
    let set: Vec<OsString> = set.collect();
    KEYS.iter()
        .filter(|key| set.iter().any(|name| name == key.env))
        .filter(|key| {
            key.path != DEVICE_PATH && !GPU_KNOBS.contains(&key.path) && !also_taken(key.path)
        })
        .map(|key| key.env)
        .collect()
}

/// Format the warning line for any `INFR_*` config settings among `set` that neither
/// [`env_device_config`] takes nor `also_taken` answers for, or `None` when none are left out.
/// Only variable names are included, never values, because values can hold secrets.
pub fn env_settings_left_out_line(
    set: impl Iterator<Item = OsString>,
    label: &str,
    also_taken: impl Fn(&str) -> bool,
) -> Option<String> {
    let left_out = env_settings_left_out(set, also_taken);
    if left_out.is_empty() {
        return None;
    }
    Some(format!(
        "{label}: set but not in this config: {}",
        left_out.join(", ")
    ))
}

/// Name, once per `noted`, the `INFR_*` config settings in the process environment that neither
/// [`env_device_config`] takes nor `also_taken` answers for. Names only, since a value can be
/// a secret. Written past libtest's capture, as [`note_skip`] is.
pub fn note_env_settings_left_out(
    noted: &std::sync::Once,
    label: &str,
    also_taken: impl Fn(&str) -> bool,
) {
    noted.call_once(|| {
        let set = std::env::vars_os().map(|(name, _)| name);
        if let Some(line) = env_settings_left_out_line(set, label, also_taken) {
            writeln!(std::io::stderr(), "{line}").expect("stderr");
        }
    });
}

/// [`env_device_config`] over an environment layer the caller parsed.
pub fn env_device_config_in(layer: &PartialConfig) -> Config {
    let mut cfg = Config::default();
    cfg.device.dev = Config::load_from_layers(std::slice::from_ref(layer))
        .device
        .dev;
    carry_gpu_knobs(layer, &mut cfg);
    cfg
}

/// The setting [`env_device_config`] takes beside [`GPU_KNOBS`].
const DEVICE_PATH: &str = "device.dev";

/// The config paths [`carry_gpu_knobs`] takes from an environment layer. It reads a copy of the
/// layer that holds only these, so a knob it applies and this list lacks does nothing.
const GPU_KNOBS: &[&str] = &[
    "kernels.vulkan.force_wave64",
    "kernels.vulkan.subgroup_width",
    "kernels.vulkan.coopmat",
    "kernels.vulkan.f16",
    "kernels.vulkan.i8_dot",
    "kernels.vulkan.tune",
    "kernels.vulkan.tuning.rows",
    "kernels.vulkan.tuning.file",
    "kernels.vulkan.tuning.disable",
];

/// The tuning-resolution settings [`carry_gpu_knobs`] carries as a layer over the helper's config:
/// the built-in rows switch (`INFR_TUNE_ROWS`), the tuning file (`INFR_TUNE_FILE`) and the
/// ids of the table rows to ignore (`INFR_TUNE_DISABLE`).
const TUNING_LAYERED: &[&str] = &[
    "kernels.vulkan.tuning.rows",
    "kernels.vulkan.tuning.file",
    "kernels.vulkan.tuning.disable",
];

/// [`honour_env`] over an environment layer the caller parsed.
fn carry_gpu_knobs(layer: &PartialConfig, cfg: &mut Config) {
    let mut taken = PartialConfig::default();
    for &path in GPU_KNOBS {
        layer.copy_path_to(path, &mut taken);
    }
    let env = Config::load_from_layers(std::slice::from_ref(&taken));
    cfg.kernels.vulkan.force_wave64 |= env.kernels.vulkan.force_wave64;
    if env.kernels.vulkan.subgroup_width.is_some() {
        cfg.kernels.vulkan.subgroup_width = env.kernels.vulkan.subgroup_width;
    }
    cfg.kernels.vulkan.coopmat &= env.kernels.vulkan.coopmat;
    cfg.kernels.vulkan.f16 &= env.kernels.vulkan.f16;
    cfg.kernels.vulkan.i8_dot &= env.kernels.vulkan.i8_dot;
    // The rows switch, the tuning file and the disabled rows the environment set, each by its
    // config path as a typed value, so each replaces the helper's own value as a higher layer does
    // and leaves it alone when unset.
    let mut layered = PartialConfig::default();
    for &path in TUNING_LAYERED {
        taken.copy_path_to(path, &mut layered);
    }
    layered.apply(cfg);
    // The tuning settings, each stamped with the environment's level.
    cfg.kernels
        .vulkan
        .tune
        .entries
        .extend(env.kernels.vulkan.tune.entries);
}

/// The Vulkan device the environment layer names (`INFR_DEV`, `device.dev`), if it names one,
/// decided by the predicate the backend's own resolver is built on
/// ([`infr_core::config::vulkan_dev_spec`]): a bare index and a padded value name a device as
/// much as `VulkanN` does, and `cpu`, `metal` and an empty value name none.
fn named_vulkan_device_in(layer: &PartialConfig) -> Option<String> {
    let cfg = Config::load_from_layers(std::slice::from_ref(layer));
    infr_core::config::vulkan_dev_spec(cfg.device.dev.as_deref()).map(str::to_string)
}

/// [`named_vulkan_device_in`] the process environment.
fn named_vulkan_device() -> Option<String> {
    named_vulkan_device_in(&ConfigLayer::env().expect("test environment config"))
}

/// Panic with `e` if the test environment says a backend was expected (the cases
/// [`gpu_or_skip`] lists). The skip policy of every test that goes through this module's
/// helpers; a test that classifies the failure itself has its own.
fn refuse_an_expected_backend(e: &dyn Display) {
    if force_wave64() {
        panic!("INFR_FORCE_WAVE64 is set but the Vulkan backend did not open: {e}");
    }
    if let Some(dev) = named_vulkan_device() {
        panic!("INFR_DEV={dev} is set but the Vulkan backend did not open: {e}");
    }
}

/// Write a test's `skip:` line. It goes to stderr with `writeln!`: the libtest harness shows it
/// beside a passing test, where it would capture an `eprintln!`; nextest hides a passing test's
/// output either way, and shows it with `--success-output immediate` or `--no-capture`.
pub fn note_skip(why: &dyn Display) {
    writeln!(std::io::stderr(), "skip: {why}").expect("stderr");
}

/// A backend for a test that skips when there is none: `Some` on success; on failure, `None` (the
/// caller prints its own skip line) — unless the environment says a backend was expected, where
/// the failure to open IS the result and this panics with it rather than letting the test report
/// a pass it never ran: `INFR_FORCE_WAVE64` is set (the forced path is unavailable on this
/// device), or `INFR_DEV` names a Vulkan device (every GPU gate run does).
pub fn gpu_or_skip<B, E: Display>(opened: Result<B, E>) -> Option<B> {
    match opened {
        Ok(be) => Some(be),
        Err(e) => {
            refuse_an_expected_backend(&e);
            None
        }
    }
}

/// [`gpu_or_skip`] that writes the `skip:` line itself, with the reason the backend did not open,
/// so every test that skips for want of a backend says so in the same words.
pub fn gpu_or_skip_noted<B, E: Display>(opened: Result<B, E>) -> Option<B> {
    match opened {
        Ok(be) => Some(be),
        Err(e) => {
            refuse_an_expected_backend(&e);
            note_skip(&format_args!("the Vulkan backend did not open: {e}"));
            None
        }
    }
}

/// [`gpu_or_skip_noted`] for a test that lists the devices instead of opening one. A listing
/// succeeds even when `INFR_DEV` names a device that is not there (it only marks no device as
/// the pick), so with a Vulkan device named this also panics when `is_pick` holds for none of
/// the listed devices, where a backend would not have opened.
pub fn gpu_devices_or_skip_noted<D, E: Display>(
    listed: Result<Vec<D>, E>,
    is_pick: impl Fn(&D) -> bool,
) -> Option<Vec<D>> {
    match listed {
        Ok(devs) => {
            if let Some(dev) = named_vulkan_device() {
                assert!(
                    devs.iter().any(is_pick),
                    "INFR_DEV={dev} is set but names none of the {} Vulkan devices listed",
                    devs.len()
                );
            }
            Some(devs)
        }
        Err(e) => {
            refuse_an_expected_backend(&e);
            note_skip(&format_args!("no Vulkan devices were listed: {e}"));
            None
        }
    }
}

/// The test environment's config with Vulkan tuning parameters pinned on top of it, in code, so
/// each wins over the table, a tuning file, `INFR_TUNE` and `--set`. For a test
/// that must run one side of a tuning parameter on every device, whatever the device's default:
/// `env_config_with_tune(&[("gemv.kq_fma", "true")])`. Every other knob of the environment
/// (`INFR_DEV`, the capability masks, `INFR_FORCE_WAVE64`) still applies.
pub fn env_config_with_tune(settings: &[(&str, &str)]) -> Config {
    let mut cfg = env_config();
    for (key, value) in settings {
        cfg.kernels.vulkan.tune.pin(key, value);
    }
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::config::manifest::{Grammar, NOT_KNOBS, NOT_MIGRATED};
    use infr_core::config::{TuneEntry, TuneLevel};

    /// The environment layer of `vars`, parsed as the process environment is.
    fn env_layer(vars: &[(&str, &str)]) -> PartialConfig {
        infr_core::config::env::parse(&|k| {
            vars.iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| (*v).to_string())
        })
        .expect("environment layer")
    }

    /// A Vulkan device is named by whatever the backend's resolver takes as an index, however it
    /// is spelled, and by nothing else.
    #[test]
    fn a_vulkan_device_is_named_as_the_backend_reads_it() {
        let named = |v: &str| named_vulkan_device_in(&env_layer(&[("INFR_DEV", v)]));
        assert_eq!(named("Vulkan1").as_deref(), Some("Vulkan1"));
        assert_eq!(named("vulkan1").as_deref(), Some("vulkan1"));
        assert_eq!(named("9").as_deref(), Some("9"), "a bare index");
        assert_eq!(named(" Vulkan9 ").as_deref(), Some("Vulkan9"), "padded");
        assert_eq!(named(" 9\t").as_deref(), Some("9"), "a padded bare index");
        // A value the resolver refuses is still a Vulkan device asked for.
        assert_eq!(named("VulkanX").as_deref(), Some("VulkanX"));
        for none in ["", "  ", "cpu", "CPU", "metal", " Metal "] {
            assert_eq!(named(none), None, "{none:?}");
        }
        assert_eq!(named_vulkan_device_in(&env_layer(&[])), None, "unset");
    }

    /// `INFR_TUNE`, `INFR_TUNE_ROWS=0` and `INFR_FORCE_WAVE64` arrive, after what the helper set
    /// itself, and a knob that is not a GPU-path one does not.
    #[test]
    fn honour_env_keeps_the_helpers_own_settings() {
        let mut cfg = Config::default();
        cfg.kernels.vulkan.tune.entries.push(TuneEntry {
            key: "gemv.kq_fma".to_string(),
            value: "true".to_string(),
            level: TuneLevel::Config,
        });
        carry_gpu_knobs(
            &env_layer(&[
                ("INFR_TUNE", "gemv_sg.rows=4"),
                ("INFR_TUNE_ROWS", "0"),
                ("INFR_FORCE_WAVE64", "1"),
                ("INFR_DEV", "Vulkan7"),
            ]),
            &mut cfg,
        );
        let keys: Vec<&str> = cfg
            .kernels
            .vulkan
            .tune
            .entries
            .iter()
            .map(|e| e.key.as_str())
            .collect();
        assert_eq!(keys, ["gemv.kq_fma", "gemv_sg.rows"]);
        assert!(!cfg.kernels.vulkan.tuning.rows);
        assert!(cfg.kernels.vulkan.force_wave64);
        assert_eq!(cfg.device.dev, None);
    }

    /// The device and the GPU knobs arrive; a knob that is neither does not.
    #[test]
    fn env_device_config_takes_the_device_and_the_gpu_knobs_only() {
        let cfg = env_device_config_in(&env_layer(&[
            ("INFR_DEV", "Vulkan7"),
            ("INFR_FORCE_WAVE64", "1"),
            ("INFR_SEAM_REPLAY", "0"),
        ]));
        assert_eq!(cfg.device.dev.as_deref(), Some("Vulkan7"));
        assert!(cfg.kernels.vulkan.force_wave64);
        assert!(cfg.kernels.vulkan.replay, "not a GPU-path knob");
        let unset = env_device_config_in(&env_layer(&[]));
        assert_eq!(unset.device.dev, None, "unset keeps the default pick");
    }

    /// `INFR_TUNE_ROWS=0` turns the built-in rows off in a hand-built config as a config loaded
    /// from the environment does; unset, it leaves a helper that turned them off itself alone.
    #[test]
    fn honour_env_carries_the_rows_switch() {
        let layer = env_layer(&[("INFR_TUNE_ROWS", "0")]);
        let want = Config::load_from_layers(std::slice::from_ref(&layer));
        assert!(!want.kernels.vulkan.tuning.rows);
        let mut cfg = Config::default();
        carry_gpu_knobs(&layer, &mut cfg);
        assert_eq!(
            cfg.kernels.vulkan.tuning.rows,
            want.kernels.vulkan.tuning.rows
        );
        let mut cfg = Config::default();
        cfg.kernels.vulkan.tuning.rows = false;
        carry_gpu_knobs(&env_layer(&[]), &mut cfg);
        assert!(!cfg.kernels.vulkan.tuning.rows);
    }

    /// `INFR_TUNE_FILE` reaches a hand-built config as the path a config loaded from the
    /// environment holds, over the helper's own; unset, it leaves the helper's own alone.
    #[test]
    fn honour_env_carries_the_tuning_file() {
        let layer = env_layer(&[("INFR_TUNE_FILE", "env-tune.toml")]);
        let want = Config::load_from_layers(std::slice::from_ref(&layer));
        assert_eq!(
            want.kernels.vulkan.tuning.file.as_deref(),
            Some(std::path::Path::new("env-tune.toml"))
        );
        let mut cfg = Config::default();
        cfg.kernels.vulkan.tuning.file = Some("own-tune.toml".into());
        carry_gpu_knobs(&layer, &mut cfg);
        assert_eq!(
            cfg.kernels.vulkan.tuning.file,
            want.kernels.vulkan.tuning.file
        );
        let mut cfg = Config::default();
        cfg.kernels.vulkan.tuning.file = Some("own-tune.toml".into());
        carry_gpu_knobs(&env_layer(&[]), &mut cfg);
        assert_eq!(
            cfg.kernels.vulkan.tuning.file.as_deref(),
            Some(std::path::Path::new("own-tune.toml"))
        );
    }

    /// `INFR_TUNE_DISABLE` reaches a hand-built config as the row ids a config loaded from the
    /// environment holds, replacing the helper's own list as a higher layer does; unset, it leaves
    /// the helper's own alone.
    #[test]
    fn honour_env_carries_the_disabled_tuning_rows() {
        let layer = env_layer(&[("INFR_TUNE_DISABLE", "row-a, row-b")]);
        let want = Config::load_from_layers(std::slice::from_ref(&layer));
        assert_eq!(want.kernels.vulkan.tuning.disable, ["row-a", "row-b"]);
        let mut cfg = Config::default();
        cfg.kernels.vulkan.tuning.disable = vec!["own-row".to_string()];
        carry_gpu_knobs(&layer, &mut cfg);
        assert_eq!(
            cfg.kernels.vulkan.tuning.disable,
            want.kernels.vulkan.tuning.disable
        );
        let mut cfg = Config::default();
        cfg.kernels.vulkan.tuning.disable = vec!["own-row".to_string()];
        carry_gpu_knobs(&env_layer(&[]), &mut cfg);
        assert_eq!(cfg.kernels.vulkan.tuning.disable, ["own-row"]);
    }

    /// `INFR_COOPMAT=0`, `INFR_F16=0` and `INFR_I8_DOT=0` mask their capability in a
    /// helper-built config, and their absence does not undo a helper that masked it itself.
    #[test]
    fn honour_env_carries_the_capability_masks() {
        type Field = fn(&mut Config) -> &mut bool;
        let cases: [(&str, Field); 3] = [
            ("INFR_COOPMAT", |c| &mut c.kernels.vulkan.coopmat),
            ("INFR_F16", |c| &mut c.kernels.vulkan.f16),
            ("INFR_I8_DOT", |c| &mut c.kernels.vulkan.i8_dot),
        ];
        for (env, field) in cases {
            let mut cfg = Config::default();
            assert!(*field(&mut cfg), "{env}");
            carry_gpu_knobs(&env_layer(&[(env, "0")]), &mut cfg);
            assert!(!*field(&mut cfg), "{env}");
            carry_gpu_knobs(&env_layer(&[]), &mut cfg);
            assert!(!*field(&mut cfg), "{env}");
            let mut cfg = Config::default();
            carry_gpu_knobs(&env_layer(&[]), &mut cfg);
            assert!(*field(&mut cfg), "{env}");
        }
    }

    /// The settings left out of the variables `names`, with nothing else taken.
    fn left_out(names: &[&str]) -> Vec<&'static str> {
        env_settings_left_out(names.iter().map(OsString::from), |_| false)
    }

    /// A setting the helper config does not take is listed, whatever its value would be; the
    /// device and the GPU knobs are not, nor is a variable that is no config setting.
    #[test]
    fn a_setting_the_config_does_not_take_is_listed() {
        assert_eq!(
            left_out(&["INFR_SEAM_REPLAY", "INFR_DEV", "HOME", "INFR_FUSE_ADD"]),
            ["INFR_SEAM_REPLAY", "INFR_FUSE_ADD"]
        );
        assert!(left_out(&["INFR_DEV", "INFR_COOPMAT", "INFR_TUNE"]).is_empty());
        let not_settings: Vec<&str> = NOT_MIGRATED
            .iter()
            .map(|(name, _)| *name)
            .chain(NOT_KNOBS.iter().copied())
            .collect();
        assert!(left_out(&not_settings).is_empty());
        assert!(left_out(&[]).is_empty());
        let rope = env_settings_left_out(
            ["INFR_ROPE_SCALE", "INFR_FUSE_ADD"]
                .into_iter()
                .map(OsString::from),
            |path| path.starts_with("rope."),
        );
        assert_eq!(rope, ["INFR_FUSE_ADD"], "what the caller takes itself");
    }

    /// The warning line formats only left-out `INFR_*` names with the caller's label, returns
    /// `None` when every set variable is honored or not a config setting, and respects `Once`.
    #[test]
    fn env_settings_left_out_line_formats_with_label_and_once_guard() {
        let vars = |names: &[&str]| {
            names
                .iter()
                .map(OsString::from)
                .collect::<Vec<_>>()
                .into_iter()
        };
        assert_eq!(
            env_settings_left_out_line(vars(&["INFR_DEV", "HOME"]), "cpu_backend", |_| false),
            None
        );
        assert_eq!(
            env_settings_left_out_line(
                vars(&["INFR_ROPE_SCALE", "INFR_DEV"]),
                "cpu_backend",
                |path| path.starts_with("rope."),
            ),
            None
        );
        assert_eq!(
            env_settings_left_out_line(
                vars(&[
                    "INFR_ROPE_SCALE",
                    "INFR_FUSE_ADD",
                    "INFR_DEV",
                    "INFR_API_KEYS",
                    "HOME",
                ]),
                "harness",
                |path| path.starts_with("rope."),
            )
            .as_deref(),
            Some("harness: set but not in this config: INFR_FUSE_ADD, INFR_API_KEYS")
        );
        assert_eq!(
            env_settings_left_out_line(
                vars(&["INFR_ROPE_SCALE", "INFR_FUSE_ADD"]),
                "synthetic_deepseek2",
                |_| false,
            )
            .as_deref(),
            Some("synthetic_deepseek2: set but not in this config: INFR_FUSE_ADD, INFR_ROPE_SCALE")
        );

        let noted = std::sync::Once::new();
        assert!(!noted.is_completed());
        note_env_settings_left_out(&noted, "unit_test", |_| true);
        assert!(noted.is_completed());
        note_env_settings_left_out(&noted, "unit_test", |_| false);
        assert!(noted.is_completed());
    }

    /// What is listed and what [`env_device_config`] applies agree for every setting: one that
    /// is not listed changes the config, one that is listed leaves it alone. A listed switch is
    /// tried both ways, so that one of the two differs from its default; any other listed
    /// setting is tried at its sample, which is checked to differ from the default.
    #[test]
    fn every_setting_is_either_taken_or_listed() {
        // A value that moves the setting off its default, for each one that is taken.
        let moved = |path: &str| match path {
            "device.dev" => "Vulkan7",
            "kernels.vulkan.force_wave64" => "1",
            "kernels.vulkan.subgroup_width" => "32",
            "kernels.vulkan.coopmat" | "kernels.vulkan.f16" | "kernels.vulkan.i8_dot" => "0",
            "kernels.vulkan.tune" => "gemv_sg.rows=4",
            "kernels.vulkan.tuning.rows" => "0",
            "kernels.vulkan.tuning.file" => "env-tune.toml",
            "kernels.vulkan.tuning.disable" => "row-a",
            other => panic!("{other} is taken: give it a value here"),
        };
        for path in GPU_KNOBS {
            assert!(KEYS.iter().any(|key| key.path == *path), "{path}");
        }
        let base = env_device_config_in(&env_layer(&[]));
        for key in KEYS {
            let listed = !left_out(&[key.env]).is_empty();
            let switch = key.grammar == Grammar::Switch;
            let values = match (listed, switch) {
                (false, _) => vec![moved(key.path)],
                (true, true) => vec!["0", "1"],
                (true, false) => vec![key.sample],
            };
            for value in values {
                let layer = env_layer(&[(key.env, value)]);
                let changed = env_device_config_in(&layer) != base;
                assert_eq!(changed, !listed, "{}={value}", key.env);
                if listed && !switch {
                    let resolved = Config::load_from_layers(std::slice::from_ref(&layer));
                    assert_ne!(resolved, Config::default(), "{}={value}", key.env);
                }
            }
        }
    }
}
