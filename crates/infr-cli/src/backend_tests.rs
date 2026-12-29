use super::*;
use crate::tests::{device_opts, resolve_cfg};

// ── unified backend decision (resolve_backend / selected_backend) ────────────────

/// Build a `BackendEnv` from an `INFR_DEV` value, for pure decision tests (no process env).
fn env(dev: Option<&str>) -> BackendEnv {
    BackendEnv {
        dev: dev.map(str::to_string),
    }
}

#[test]
fn dev_flag_beats_infr_dev_env() {
    // The `--dev` flag wins over INFR_DEV: `--dev metal` under `INFR_DEV=cpu` resolves to Metal.
    assert_eq!(
        resolve_backend(Some("metal"), env(Some("cpu"))).unwrap(),
        Backend::Metal
    );
    assert_eq!(
        resolve_backend(Some("cpu"), env(Some("Vulkan1"))).unwrap(),
        Backend::Cpu
    );
    // Case-insensitive; the original casing is preserved for the Vulkan spec.
    assert_eq!(
        resolve_backend(Some("Vulkan1"), BackendEnv::default()).unwrap(),
        Backend::Vulkan(Some("Vulkan1".to_string()))
    );
    // A bogus --dev is rejected.
    assert!(resolve_backend(Some("gpu9"), BackendEnv::default()).is_err());
}

#[test]
fn infr_dev_env_parses_same_grammar_as_dev_flag() {
    // No flag: INFR_DEV drives the pick, same grammar as `--dev`.
    assert_eq!(
        resolve_backend(None, env(Some("Vulkan1"))).unwrap(),
        Backend::Vulkan(Some("Vulkan1".to_string()))
    );
    assert_eq!(
        resolve_backend(None, env(Some("cpu"))).unwrap(),
        Backend::Cpu
    );
    assert_eq!(
        resolve_backend(None, env(Some("metal"))).unwrap(),
        Backend::Metal
    );
    // Garbage INFR_DEV errors early with a clear message (typo protection).
    let e = resolve_backend(None, env(Some("foo"))).unwrap_err();
    let msg = format!("{e:#}");
    assert!(msg.contains("INFR_DEV"), "message names the source: {msg}");
    assert!(msg.contains("foo"), "message echoes the bad value: {msg}");
    // No env at all → Metal on macOS, else first discrete Vulkan GPU.
    #[cfg(target_os = "macos")]
    assert_eq!(
        resolve_backend(None, BackendEnv::default()).unwrap(),
        Backend::Metal
    );
    #[cfg(not(target_os = "macos"))]
    assert_eq!(
        resolve_backend(None, BackendEnv::default()).unwrap(),
        Backend::Vulkan(None)
    );
}

#[test]
fn legacy_metal_cpu_flags_are_no_longer_read() {
    // The old INFR_METAL=1 / INFR_CPU=1 flags were removed cleanly — with no INFR_DEV set they
    // do NOT select a backend (they are not even config knobs: `manifest::NOT_KNOBS`), so the
    // resolver falls through to the OS default.
    let cfg = resolve_cfg(
        &[("INFR_CPU", "1"), ("INFR_METAL", "1")],
        PartialConfig::default(),
        &[],
    );
    assert_eq!(cfg.device.dev, None);
    #[cfg(target_os = "macos")]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Metal);
    #[cfg(not(target_os = "macos"))]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Vulkan(None));
}

#[test]
fn dev_flag_lands_on_the_config_and_beats_an_inherited_infr_dev() {
    // Inherit INFR_DEV=cpu AND a stale INFR_CPU (a dead env), then pass `--dev vulkan0`: the
    // CLI layer beats the env layer in the fold, so `device.dev` is the flag's spec and the
    // reader agrees. That spec is what the deep Vulkan device pick has to see.
    let mut flags = PartialConfig::default();
    device_opts(Some("vulkan0")).overrides(&mut flags).unwrap();
    let cfg = resolve_cfg(&[("INFR_DEV", "cpu"), ("INFR_CPU", "1")], flags, &[]);
    assert_eq!(cfg.device.dev.as_deref(), Some("vulkan0"));
    assert_eq!(
        selected_backend(&cfg).unwrap(),
        Backend::Vulkan(Some("vulkan0".to_string()))
    );

    // `--dev metal` resolves to the `metal` spec (never to the removed INFR_METAL flag).
    let mut flags = PartialConfig::default();
    device_opts(Some("metal")).overrides(&mut flags).unwrap();
    let cfg = resolve_cfg(&[("INFR_DEV", "Vulkan1")], flags, &[]);
    assert_eq!(cfg.device.dev.as_deref(), Some("metal"));
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Metal);
}

/// Off macOS, `build_chat_model` refuses the Metal backend at selection, before it touches the
/// model file: a path that does not exist still gets the Metal message, for the diffusion-gemma
/// funnel and the dense one alike.
#[cfg(not(target_os = "macos"))]
#[test]
fn metal_is_refused_before_the_model_loads_off_macos() {
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "metal")],
        PartialConfig::default(),
        &[],
    ));
    let missing = Path::new("/nonexistent/infr-r2-metal-refusal.gguf");
    for is_dg in [true, false] {
        let Err(err) = build_chat_model(missing, None, is_dg, &cfg) else {
            panic!("is_dg={is_dg}: the Metal backend must be refused off macOS");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("the Metal backend is only available on macOS"),
            "is_dg={is_dg}: {msg}"
        );
    }
}

/// On macOS, `build_chat_model` refuses the Vulkan backend at selection, before it touches the
/// model file: a path that does not exist still gets the Vulkan message, for the diffusion-gemma
/// funnel and the dense one alike.
#[cfg(target_os = "macos")]
#[test]
fn vulkan_is_refused_before_the_model_loads_on_macos() {
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "Vulkan0")],
        PartialConfig::default(),
        &[],
    ));
    let missing = Path::new("/nonexistent/infr-r2-vulkan-refusal.gguf");
    for is_dg in [true, false] {
        let Err(err) = build_chat_model(missing, None, is_dg, &cfg) else {
            panic!("is_dg={is_dg}: the Vulkan backend must be refused on macOS");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("the Vulkan backend is not available on macOS"),
            "is_dg={is_dg}: {msg}"
        );
    }
}

#[test]
fn unset_dev_flag_preserves_the_inherited_infr_dev() {
    // The other half of the precedence `DeviceOpts` has always documented: an UNSET `--dev`
    // specifies nothing, so whatever the environment (or the config file) said survives.
    let mut flags = PartialConfig::default();
    device_opts(None).overrides(&mut flags).unwrap();
    assert!(!flags.is_path_set("device.dev"));
    let cfg = resolve_cfg(&[("INFR_DEV", "Vulkan1")], flags, &[]);
    assert_eq!(cfg.device.dev.as_deref(), Some("Vulkan1"));
    assert_eq!(
        selected_backend(&cfg).unwrap(),
        Backend::Vulkan(Some("Vulkan1".to_string()))
    );
    // …and with neither, the default pick.
    let cfg = resolve_cfg(&[], PartialConfig::default(), &[]);
    #[cfg(target_os = "macos")]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Metal);
    #[cfg(not(target_os = "macos"))]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Vulkan(None));
}
