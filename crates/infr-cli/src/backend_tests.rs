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
    // No env at all → Metal when compiled in, Vulkan when compiled in, else CPU.
    #[cfg(metal_backend)]
    assert_eq!(
        resolve_backend(None, BackendEnv::default()).unwrap(),
        Backend::Metal
    );
    #[cfg(vulkan_backend)]
    assert_eq!(
        resolve_backend(None, BackendEnv::default()).unwrap(),
        Backend::Vulkan(None)
    );
    #[cfg(not(any(vulkan_backend, metal_backend)))]
    assert_eq!(
        resolve_backend(None, BackendEnv::default()).unwrap(),
        Backend::Cpu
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
    #[cfg(metal_backend)]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Metal);
    #[cfg(vulkan_backend)]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Vulkan(None));
    #[cfg(not(any(vulkan_backend, metal_backend)))]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Cpu);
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

/// In a CPU-only build off macOS, `build_chat_model` refuses Vulkan with a clear CPU-only message
/// before touching the model file.
#[cfg(all(not(target_os = "macos"), not(vulkan_backend)))]
#[test]
fn vulkan_is_refused_before_the_model_loads_in_cpu_only_build() {
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "Vulkan0")],
        PartialConfig::default(),
        &[],
    ));
    let missing = Path::new("/nonexistent/infr-cpu-only-vulkan-refusal.gguf");
    for is_dg in [true, false] {
        let Err(err) = build_chat_model(missing, None, is_dg, &cfg) else {
            panic!("is_dg={is_dg}: the Vulkan backend must be refused in a CPU-only build");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("built without Vulkan support"),
            "is_dg={is_dg}: {msg}"
        );
    }
}

/// In a CPU-only build on macOS, `build_chat_model` refuses Metal with a clear CPU-only message
/// before touching the model file.
#[cfg(all(target_os = "macos", not(metal_backend)))]
#[test]
fn metal_is_refused_before_the_model_loads_in_cpu_only_build() {
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "metal")],
        PartialConfig::default(),
        &[],
    ));
    let missing = Path::new("/nonexistent/infr-cpu-only-metal-refusal.gguf");
    for is_dg in [true, false] {
        let Err(err) = build_chat_model(missing, None, is_dg, &cfg) else {
            panic!("is_dg={is_dg}: the Metal backend must be refused in a CPU-only build");
        };
        let msg = format!("{err:#}");
        assert!(
            msg.contains("built without Metal support"),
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
    #[cfg(metal_backend)]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Metal);
    #[cfg(vulkan_backend)]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Vulkan(None));
    #[cfg(not(any(vulkan_backend, metal_backend)))]
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Cpu);
}

#[test]
fn multi_cfg_validation_refuses_conflicts_and_short_device_lists() {
    // Unset -> Ok(None).
    let cfg = Config::default();
    assert_eq!(crate::chat_model::validate_multi_cfg(&cfg).unwrap(), None);

    // Conflicting modes refused on all platforms.
    let mut cfg = Config::default();
    cfg.multi.pipeline = Some(vec![0, 1]);
    cfg.multi.tensor_parallel = Some(vec![0, 1]);
    let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
    assert!(
        err.to_string().contains("cannot combine multiple [multi]"),
        "{err:#}"
    );

    // Too-few devices refused on all platforms.
    let mut cfg = Config::default();
    cfg.multi.pipeline = Some(vec![0]);
    let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
    assert!(err.to_string().contains("at least 2 devices"), "{err:#}");

    let mut cfg = Config::default();
    cfg.multi.tensor_parallel = Some(vec![0]);
    let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
    assert!(err.to_string().contains("at least 2 devices"), "{err:#}");

    let mut cfg = Config::default();
    cfg.multi.expert_parallel = Some(vec![]);
    let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
    assert!(err.to_string().contains("at least 1 device"), "{err:#}");
}

#[test]
fn multi_cfg_validation_checks_backend_spec_and_diffusion() {
    use infr_llama::{BenchMulti, BenchMultiMode};

    // Diffusion models are always refused when `[multi]` is active.
    let sample = BenchMulti {
        mode: BenchMultiMode::Pipeline,
        devices: vec![0, 1],
        p2p: true,
    };
    assert!(crate::chat_model::validate_multi_arch(None, true, true).is_ok());
    assert!(crate::chat_model::validate_multi_arch(Some(&sample), false, false).is_ok());
    for (is_dg, is_td) in [(true, false), (false, true)] {
        let err = crate::chat_model::validate_multi_arch(Some(&sample), is_dg, is_td).unwrap_err();
        assert!(err.to_string().contains("diffusion"), "{err:#}");
    }

    // Without Vulkan (macOS or CPU-only build), any valid `[multi]` config is refused as
    // Vulkan-unavailable.
    #[cfg(not(vulkan_backend))]
    {
        let mut cfg = Config::default();
        cfg.multi.pipeline = Some(vec![0, 1]);
        let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
        assert_eq!(err.to_string(), vulkan_unavailable().to_string());
    }

    // With Vulkan, valid `[multi]` modes succeed on Vulkan and fail on CPU/Metal/spec/diffusion.
    #[cfg(vulkan_backend)]
    {
        let mut cfg = Config::default();
        cfg.multi.pipeline = Some(vec![0, 1]);
        let m = crate::chat_model::validate_multi_cfg(&cfg)
            .unwrap()
            .expect("pipeline");
        assert_eq!(m.mode, BenchMultiMode::Pipeline);

        let mut cfg = Config::default();
        cfg.multi.tensor_parallel = Some(vec![0, 1]);
        let m = crate::chat_model::validate_multi_cfg(&cfg)
            .unwrap()
            .expect("tp");
        assert_eq!(m.mode, BenchMultiMode::TensorParallel);

        let mut cfg = Config::default();
        cfg.multi.expert_parallel = Some(vec![0]);
        let m = crate::chat_model::validate_multi_cfg(&cfg)
            .unwrap()
            .expect("ep");
        assert_eq!(m.mode, BenchMultiMode::ExpertParallel);

        // Incompatible with `--dev cpu` / `--dev metal`.
        for dev in ["cpu", "metal"] {
            let mut cfg = Config::default();
            cfg.device.dev = Some(dev.to_string());
            cfg.multi.pipeline = Some(vec![0, 1]);
            let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
            assert!(
                err.to_string().contains("INFR_DEV=cpu / INFR_DEV=metal"),
                "dev={dev}: {err:#}"
            );
        }

        // Incompatible with speculative decoding (`spec.draft` or `spec.ngram`).
        let mut cfg = Config::default();
        cfg.multi.tensor_parallel = Some(vec![0, 1]);
        cfg.spec.draft = Some(PathBuf::from("/nonexistent/draft.gguf"));
        let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
        assert!(err.to_string().contains("speculative decoding"), "{err:#}");

        let mut cfg = Config::default();
        cfg.multi.expert_parallel = Some(vec![0, 1]);
        cfg.spec.ngram = true;
        let err = crate::chat_model::validate_multi_cfg(&cfg).unwrap_err();
        assert!(err.to_string().contains("speculative decoding"), "{err:#}");

        // `build_chat_model` refuses `[multi]` + diffusion before touching the model file.
        let mut cfg = Config::default();
        cfg.multi.pipeline = Some(vec![0, 1]);
        let missing = Path::new("/nonexistent/infr-multi-dg-refusal.gguf");
        let Err(err) = build_chat_model(missing, None, true, &Arc::new(cfg)) else {
            panic!("diffusion-gemma with [multi] must be refused");
        };
        assert!(err.to_string().contains("diffusion"), "{err:#}");
    }
}

#[test]
fn prepare_server_bypasses_parallel_seam_when_multi_is_configured() {
    let vk = Backend::Vulkan(None);
    let base = Config::default();
    assert!(
        crate::cmd::serve::use_parallel_seam(vk.clone(), false, false, &base),
        "single-GPU Vulkan dense/MoE uses ParallelSeam"
    );
    assert!(
        !crate::cmd::serve::use_parallel_seam(Backend::Cpu, false, false, &base),
        "CPU never uses ParallelSeam"
    );

    let mut pipeline_cfg = Config::default();
    pipeline_cfg.multi.pipeline = Some(vec![0, 1]);
    assert!(
        !crate::cmd::serve::use_parallel_seam(vk.clone(), false, false, &pipeline_cfg),
        "multi.pipeline must bypass single-GPU ParallelSeam"
    );

    let mut tp_cfg = Config::default();
    tp_cfg.multi.tensor_parallel = Some(vec![0, 1]);
    assert!(
        !crate::cmd::serve::use_parallel_seam(vk.clone(), false, false, &tp_cfg),
        "multi.tensor_parallel must bypass single-GPU ParallelSeam"
    );

    let mut ep_cfg = Config::default();
    ep_cfg.multi.expert_parallel = Some(vec![0, 1]);
    assert!(
        !crate::cmd::serve::use_parallel_seam(vk, false, false, &ep_cfg),
        "multi.expert_parallel must bypass single-GPU ParallelSeam"
    );
}
