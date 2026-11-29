//! The test-environment knobs every GPU test helper must honour, in one place.
//!
//! `INFR_FORCE_WAVE64` (`kernels.vulkan.force_wave64`) runs the Vulkan backend's wave64 path, the
//! one AMD GCN takes, on a GPU that could pin 32 — so a run with it set is a test OF that path.
//! Helpers that build a backend through `VulkanBackend::new` get it from the environment layer
//! already; helpers that start from `Config::default()` must apply it with [`honour_env`]. And a
//! helper that SKIPS when no backend opens must not skip when the knob is set, nor when `INFR_DEV`
//! names a Vulkan device: there the failure to open IS the result, so [`gpu_or_skip`] panics with
//! it instead. [`gpu_or_skip_noted`] also writes the skip line, [`gpu_devices_or_skip_noted`]
//! is its twin for a test that lists the devices, and [`gpu_devices_but_cpu_noted`] leaves the
//! CPU devices out of that listing.
//!
//! It also hosts [`env_config`], the config the environment alone loads, which GPU and CPU tests
//! alike take their `INFR_*` knobs from, so each holds the value the CLI resolves.

use std::fmt::Display;
use std::io::Write;

use infr_core::config::tune::TUNE_ALIASES;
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
/// wave64 path; `INFR_TUNE_NO_ROWS` (`kernels.vulkan.tuning.rows`), which runs every tuning
/// parameter at its generic default, so a run with it set tests the kernels a device with no table
/// row gets, and which unset leaves a helper's own `false` alone; `INFR_TUNE`
/// (`kernels.vulkan.tune`), which forces single tuning parameters, so a run with
/// `INFR_TUNE=gemv.kq_fma=true` tests the kernels a device without an accelerated int8 dot gets;
/// `INFR_TUNE_FILE` (`kernels.vulkan.tuning.file`), a tuning file of rows applied above the
/// built-in table's, and `INFR_TUNE_DISABLE` (`kernels.vulkan.tuning.disable`), the ids of table
/// rows to ignore, each replacing the helper's own value when set, as a higher config layer does;
/// every older knob that is an alias of a tuning parameter ([`TUNE_ALIASES`]: `INFR_KQ_FMA_GEMV`,
/// `INFR_GFX_QUEUE` and the rest), so the alias spelling selects the same kernels here as it does
/// in a backend opened from the environment; and `INFR_NO_COOPMAT` (`kernels.vulkan.coopmat`),
/// `INFR_NO_F16` (`kernels.vulkan.f16`) and `INFR_NO_I8DOT` (`kernels.vulkan.i8_dot`), which mask
/// the cooperative-matrix tiers, float16 and the packed int8 dot, so a run with them set tests the
/// kernels a device without them gets. They only mask: unset, they leave a helper's own `false`
/// alone. A test that pins a parameter itself adds its setting after this, at a higher level (see
/// [`env_config_with_tune`]).
pub fn honour_env(cfg: &mut Config) {
    carry_gpu_knobs(&ConfigLayer::env().expect("test environment config"), cfg);
}

/// The tuning-resolution settings [`carry_gpu_knobs`] carries as a layer over the helper's config:
/// the built-in rows switch (`INFR_TUNE_NO_ROWS`), the tuning file (`INFR_TUNE_FILE`) and the
/// ids of the table rows to ignore (`INFR_TUNE_DISABLE`).
const TUNING_LAYERED: &[&str] = &[
    "kernels.vulkan.tuning.rows",
    "kernels.vulkan.tuning.file",
    "kernels.vulkan.tuning.disable",
];

/// [`honour_env`] over an environment layer the caller parsed.
fn carry_gpu_knobs(layer: &PartialConfig, cfg: &mut Config) {
    let env = Config::load_from_layers(std::slice::from_ref(layer));
    cfg.kernels.vulkan.force_wave64 = env.kernels.vulkan.force_wave64;
    cfg.kernels.vulkan.coopmat &= env.kernels.vulkan.coopmat;
    cfg.kernels.vulkan.f16 &= env.kernels.vulkan.f16;
    cfg.kernels.vulkan.i8_dot &= env.kernels.vulkan.i8_dot;
    // The rows switch, the tuning file, the disabled rows and the alias knobs the environment set,
    // each by its config path as a typed value, so each replaces the helper's own value as a higher
    // layer does and leaves it alone when unset.
    let mut layered = PartialConfig::default();
    for &path in TUNING_LAYERED.iter().chain(TUNE_ALIASES) {
        layer.copy_path_to(path, &mut layered);
    }
    layered.apply(cfg);
    // The tuning settings, and the record of which aliases this layer set, which the tuning
    // resolver orders them by.
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.entries.extend(env.kernels.vulkan.tune.entries);
    tune.aliases.extend(env.kernels.vulkan.tune.aliases);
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
fn note_skip(why: &dyn Display) {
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

/// [`gpu_devices_or_skip_noted`] for a test that counts or opens several of the listed devices:
/// the listing without its CPU devices (`is_cpu`: llvmpipe, lavapipe), which enumerate beside a
/// real GPU but are no second GPU, and which the backend refuses. Each one left out gets a
/// `skip:` line; the pick is kept whatever it is, so a CPU device the environment names still
/// fails to open loudly. Every other device is kept, so one that does not open fails the test
/// rather than turning it into a skip.
pub fn gpu_devices_but_cpu_noted<D, E: Display>(
    listed: Result<Vec<D>, E>,
    is_pick: impl Fn(&D) -> bool,
    is_cpu: impl Fn(&D) -> bool,
) -> Option<Vec<D>> {
    let devs = gpu_devices_or_skip_noted(listed, &is_pick)?;
    let mut gpus = Vec::with_capacity(devs.len());
    for (pos, dev) in devs.into_iter().enumerate() {
        if is_cpu(&dev) && !is_pick(&dev) {
            note_skip(&format_args!(
                "listed device {pos} is left out: it is a CPU device, not a GPU"
            ));
        } else {
            gpus.push(dev);
        }
    }
    Some(gpus)
}

/// The test environment's config with Vulkan tuning parameters forced on top of it, at
/// command-line level, so each wins over the table, a tuning file and `INFR_TUNE`. For a test
/// that must run one side of a tuning parameter on every device, whatever the device's default:
/// `env_config_with_tune(&[("gemv.kq_fma", "true")])`. Every other knob of the environment
/// (`INFR_DEV`, the capability masks, `INFR_FORCE_WAVE64`) still applies.
pub fn env_config_with_tune(settings: &[(&str, &str)]) -> Config {
    use infr_core::config::tune::{TuneEntry, TuneLevel};
    let mut cfg = env_config();
    for (key, value) in settings {
        cfg.kernels.vulkan.tune.entries.push(TuneEntry {
            key: (*key).to_string(),
            value: (*value).to_string(),
            level: TuneLevel::Cli,
        });
    }
    cfg
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::config::manifest::KEYS;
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

    /// Every alias of a tuning parameter that the environment can set reaches a hand-built
    /// config with the value a config loaded from that environment holds, and with the record
    /// that the environment set it. The variables come from the config manifest, so an alias
    /// added there or to [`TUNE_ALIASES`] is held to this without a list here.
    #[test]
    fn honour_env_carries_every_tuning_alias() {
        let mut carried = Vec::new();
        for key in KEYS.iter().filter(|k| TUNE_ALIASES.contains(&k.path)) {
            let layer = env_layer(&[(key.env, key.sample)]);
            assert!(layer.is_path_set(key.path), "{} sets {}", key.env, key.path);
            let want = Config::load_from_layers(std::slice::from_ref(&layer));
            let mut cfg = Config::default();
            carry_gpu_knobs(&layer, &mut cfg);
            assert_eq!(
                cfg.get_path(key.path),
                want.get_path(key.path),
                "{}={}",
                key.env,
                key.sample
            );
            assert_eq!(
                cfg.kernels.vulkan.tune.alias_level(key.path),
                Some(TuneLevel::Env),
                "{}",
                key.env
            );
            // Nothing else moved: the whole config is the one the environment loads.
            assert_eq!(cfg, want, "{}={}", key.env, key.sample);
            carried.push(key.path);
        }
        for path in TUNE_ALIASES {
            assert!(
                carried.contains(path),
                "{path}: no environment variable in the manifest sets this alias"
            );
        }
    }

    /// An alias arrives as the typed value the environment gave it: an optional text holding
    /// the empty string or the word `none` stays set, which a copy through its display string
    /// reads back as unset.
    #[test]
    fn honour_env_carries_an_alias_as_its_typed_value() {
        let layer = env_layer(&[("INFR_GEMV_VARIANT", "")]);
        let mut cfg = Config::default();
        carry_gpu_knobs(&layer, &mut cfg);
        assert_eq!(cfg.kernels.vulkan.gemv.variant.as_deref(), Some(""));
        for key in KEYS.iter().filter(|k| TUNE_ALIASES.contains(&k.path)) {
            for value in ["", "none", "None", " "] {
                let get = |k: &str| (k == key.env).then(|| value.to_string());
                let Ok(layer) = infr_core::config::env::parse(&get) else {
                    continue; // this variable refuses the value outright
                };
                let want = Config::load_from_layers(std::slice::from_ref(&layer));
                let mut cfg = Config::default();
                carry_gpu_knobs(&layer, &mut cfg);
                assert_eq!(cfg, want, "{}={value:?}", key.env);
            }
        }
    }

    /// A listed CPU device is left out, so it is never counted as another GPU, and every other
    /// device is kept in listing order, so one that does not open fails the test that opens it.
    /// The pick is a GPU, so this holds whatever `INFR_DEV` the run sets.
    #[test]
    fn only_a_listed_cpu_device_is_left_out() {
        let listed: Result<Vec<(usize, bool)>, String> =
            Ok(vec![(0, false), (1, true), (2, false)]);
        let gpus = gpu_devices_but_cpu_noted(listed, |d| d.0 == 0, |d| d.1);
        assert_eq!(gpus, Some(vec![(0, false), (2, false)]));
    }

    /// A CPU device that is the pick stays, so a run naming it fails where it opens.
    #[test]
    fn a_cpu_device_that_is_the_pick_is_kept() {
        let listed: Result<Vec<(usize, bool)>, String> = Ok(vec![(0, true), (1, false)]);
        let gpus = gpu_devices_but_cpu_noted(listed, |d| d.0 == 0, |d| d.1);
        assert_eq!(gpus, Some(vec![(0, true), (1, false)]));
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

    /// The aliases the PR follow-ups added select their side of the parameter: a value that
    /// differs from the default arrives, not only the record of it.
    #[test]
    fn honour_env_carries_the_kq_fma_and_queue_aliases() {
        let mut cfg = Config::default();
        carry_gpu_knobs(
            &env_layer(&[("INFR_KQ_FMA_GEMV", "0"), ("INFR_GFX_QUEUE", "1")]),
            &mut cfg,
        );
        assert_eq!(cfg.kernels.vulkan.kq_fma_gemv, Some(false));
        assert!(cfg.kernels.vulkan.gfx_queue);
    }

    /// `INFR_TUNE`, `INFR_TUNE_NO_ROWS` and `INFR_FORCE_WAVE64` arrive, after what the helper set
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
                ("INFR_TUNE_NO_ROWS", "1"),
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

    /// `INFR_TUNE_NO_ROWS` turns the built-in rows off in a hand-built config as a config loaded
    /// from the environment does; unset, it leaves a helper that turned them off itself alone.
    #[test]
    fn honour_env_carries_the_rows_switch() {
        let layer = env_layer(&[("INFR_TUNE_NO_ROWS", "1")]);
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

    /// `INFR_NO_COOPMAT`, `INFR_NO_F16` and `INFR_NO_I8DOT` mask their capability in a
    /// helper-built config, and their absence does not undo a helper that masked it itself.
    #[test]
    fn honour_env_carries_the_capability_masks() {
        type Field = fn(&mut Config) -> &mut bool;
        let cases: [(&str, Field); 3] = [
            ("INFR_NO_COOPMAT", |c| &mut c.kernels.vulkan.coopmat),
            ("INFR_NO_F16", |c| &mut c.kernels.vulkan.f16),
            ("INFR_NO_I8DOT", |c| &mut c.kernels.vulkan.i8_dot),
        ];
        for (env, field) in cases {
            let mut cfg = Config::default();
            assert!(*field(&mut cfg), "{env}");
            carry_gpu_knobs(&env_layer(&[(env, "1")]), &mut cfg);
            assert!(!*field(&mut cfg), "{env}");
            carry_gpu_knobs(&env_layer(&[]), &mut cfg);
            assert!(!*field(&mut cfg), "{env}");
            let mut cfg = Config::default();
            carry_gpu_knobs(&env_layer(&[]), &mut cfg);
            assert!(*field(&mut cfg), "{env}");
        }
    }
}
