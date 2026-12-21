use super::*;
use infr_llama::arch::*;

/// A layer carrying a value the sampler would misread is skipped for that value: the lower
/// layer's stays, and the layer does not count as a contributor.
#[test]
fn a_model_layer_outside_the_sampler_range_leaves_the_earlier_layer() {
    let arch = (0.6, 20, 0.95);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 3.0] {
        let (out, contributed) = fold_sampling_layer("gguf", arch, (Some(bad), None, None));
        assert_eq!(out, arch, "temp {bad}");
        assert!(!contributed, "temp {bad}");
    }
    for bad in [f32::NAN, f32::INFINITY, -0.1, 1.5] {
        let (out, contributed) = fold_sampling_layer("gguf", arch, (None, None, Some(bad)));
        assert_eq!(out, arch, "top_p {bad}");
        assert!(!contributed, "top_p {bad}");
    }
    // One bad value does not discard the layer's good ones.
    let (out, contributed) = fold_sampling_layer("gguf", arch, (Some(f32::NAN), Some(7), None));
    assert_eq!(out, (0.6, 7, 0.95));
    assert!(contributed);
    // In-range values, ends included, are applied.
    let (out, contributed) = fold_sampling_layer("gguf", arch, (Some(2.0), None, Some(0.0)));
    assert_eq!(out, (2.0, 20, 0.0));
    assert!(contributed);
}

/// A knob a layer specified is never touched by the model's recommendation, in range or not.
#[test]
fn a_specified_sampling_knob_ignores_the_model_recommendation() {
    let path = std::env::temp_dir().join("infr-no-such-model.gguf");
    let mut cfg = Config::default();
    cfg.sampling.temp = 0.3;
    cfg.sampling.top_p = 0.4;
    let specified = infr_core::config::cli::parse_reporting(&ConfigOverrides {
        sets: vec!["sampling.temp=0.3".into(), "sampling.top_p=0.4".into()],
        ..Default::default()
    })
    .expect("valid --set")
    .0;
    let out = apply_model_sampling_defaults(&Arc::new(cfg), &specified, &path);
    assert_eq!((out.sampling.temp, out.sampling.top_p), (0.3, 0.4));
}

/// The exit report is armed with `prof.ops` on, for the commands that can run a model here,
/// and for no other, so an exported `INFR_PROF_OPS=1` does not make `infr pull` report that it
/// timed nothing.
#[test]
fn only_commands_that_run_a_model_arm_the_device_report() {
    let mut on = Config::default();
    on.prof.ops = true;
    let off = Config::default();
    let arms = |cfg: &Config, argv: &[&str]| {
        let cli = Cli::try_parse_from(["infr"].iter().chain(argv)).expect("parses");
        wants_device_report(cfg, &cli.cmd.expect("a subcommand"))
    };
    for argv in [
        &["run", "m.gguf"][..],
        &["serve", "m.gguf"],
        &["multi", "a.gguf", "b.gguf"],
        &["bench", "m.gguf"],
        &["tune", "check", "m.gguf"],
    ] {
        assert!(arms(&on, argv), "{argv:?} runs a model");
        assert!(!arms(&off, argv), "{argv:?} with prof.ops off");
    }
    for argv in [
        &["pull", "m.gguf"][..],
        &["devices"],
        &["tune", "show"],
        &["tune", "list"],
        &["compare", "m.gguf"],
    ] {
        assert!(!arms(&on, argv), "{argv:?} runs no model in this process");
    }
}

/// A synthetic `INFR_*` environment, driven through the config env layer's INJECTED reader.
///
/// This is what replaced the module's old `static ENV_LOCK: Mutex<()>`: the tests that used to
/// mutate the real process environment — and therefore had to serialise
/// against each other and restore afterwards — now build a `Config` from a `HashMap` and assert
/// on the resolved value. Nothing here touches the process environment, so it all runs in
/// parallel with everything else in the binary.
fn env_layer(pairs: &[(&str, &str)]) -> PartialConfig {
    let map: std::collections::HashMap<String, String> = pairs
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    infr_core::config::env::parse(&|k| map.get(k).cloned())
        .expect("the env layer rejected a synthetic environment")
}

/// The layers a real invocation folds, minus the config file: `Default` < env < flags/`--set`.
fn resolve_cfg(env: &[(&str, &str)], flags: PartialConfig, sets: &[&str]) -> Config {
    let cli = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
        sets: sets.iter().map(|s| (*s).to_string()).collect(),
        flags,
        ..Default::default()
    })
    .expect("the cli layer rejected a valid override");
    Config::load_from_layers(&[env_layer(env), cli])
}

fn device_opts(dev: Option<&str>) -> DeviceOpts {
    DeviceOpts {
        dev: dev.map(str::to_string),
        ctx: None,
        ubatch: None,
        threads: None,
    }
}

#[test]
fn tool_parsing_requires_nonempty_tools() {
    let empty = serde_json::json!([]);
    let tools = serde_json::json!([{"type": "function", "function": {"name": "bash"}}]);

    assert!(!tool_parsing_allowed(None, None));
    assert!(!tool_parsing_allowed(Some(&empty), None));
    assert!(tool_parsing_allowed(Some(&tools), None));
    assert!(!tool_parsing_allowed(Some(&tools), Some("none")));
}

/// A request's `min_p` and `logit_bias` reach the sequence's sampling scope; absent, they stay
/// off.
#[test]
fn request_sampling_carries_min_p_and_logit_bias() {
    let p = infr_server::GenParams {
        min_p: Some(0.1),
        logit_bias: vec![(3, -100.0), (9, 2.0)],
        ..Default::default()
    };
    let s = request_sampling(&p);
    assert_eq!(s.min_p, Some(0.1));
    assert_eq!(s.logit_bias, [(3, -100.0), (9, 2.0)]);
    let s = request_sampling(&infr_server::GenParams::default());
    assert_eq!(s.min_p, None);
    assert!(!s.patches_logits());
}

/// `request_sampling` forwards `repeat_last_n` when set and keeps `RequestSampling::default`'s
/// window (`64`) when absent; `repeat_last_n = 0` disables `repeat_penalty`.
#[test]
fn request_sampling_forwards_repeat_last_n_and_defaults_to_64() {
    let def = request_sampling(&infr_server::GenParams::default());
    assert_eq!(def.repeat_last_n, 64);

    let custom = request_sampling(&infr_server::GenParams {
        repeat_penalty: Some(1.2),
        repeat_last_n: Some(256),
        ..Default::default()
    });
    assert_eq!(custom.repeat_penalty, 1.2);
    assert_eq!(custom.repeat_last_n, 256);
    assert!(custom.penalties_active());

    let disabled = request_sampling(&infr_server::GenParams {
        repeat_penalty: Some(1.2),
        repeat_last_n: Some(0),
        ..Default::default()
    });
    assert_eq!(disabled.repeat_last_n, 0);
    assert!(!disabled.penalties_active());
}

/// A backend's refusal of a sampling field reaches the server as its `ParamError`, which it
/// answers 400 naming the field; other errors are left alone.
#[test]
fn unsupported_sampling_becomes_a_param_error() {
    let e: anyhow::Error = infr_llama::sampling::UnsupportedSampling {
        param: "logit_bias",
        backend: "diffusion-gemma",
    }
    .into();
    let mapped = unsupported_sampling(&e).expect("mapped");
    let p = mapped
        .downcast_ref::<infr_server::ParamError>()
        .expect("a ParamError");
    assert_eq!(p.param, "logit_bias");
    assert_eq!(
        p.message,
        "logit_bias is not supported by the diffusion-gemma backend"
    );
    assert!(unsupported_sampling(&anyhow::anyhow!("boom")).is_none());
}

/// The forced-call parser accepts only a complete call. Every `None` here is now a failed
/// request rather than a silent fall back to ordinary text, so a body cut short must never
/// read as a call.
#[test]
fn forced_tool_call_needs_a_complete_named_call() {
    assert_eq!(
        forced_tool_call(r#"{"name": "get_weather", "arguments": {"city": "Oslo"}}"#),
        Some(("get_weather".into(), r#"{"city":"Oslo"}"#.into()))
    );
    assert_eq!(
        forced_tool_call("\n{\"name\": \"ls\"}\n</tool_call>"),
        Some(("ls".into(), "{}".into())),
        "a closing tag and absent arguments are both fine"
    );
    for bad in [
        r#"{"name": "get_weather", "argu"#, // cut short by max_tokens
        r#"{"arguments": {}}"#,
        r#"{"name": 7}"#,
        "",
    ] {
        assert_eq!(forced_tool_call(bad), None, "accepted {bad:?}");
    }
}

#[test]
fn metal_prefill_bench_materializes_depth_and_times_exact_rows() {
    let shallow = metal_bench_shape(4, 0, 0, None);
    assert_eq!(shallow.depth_warm_prompt, None);
    assert_eq!(shallow.measured_prompt, 5);
    assert_eq!(shallow.measured_gen, 0);
    assert_eq!(shallow.tokens, 4);
    assert_eq!(shallow.metric, MetalBenchMetric::Prompt);

    let deep = metal_bench_shape(4, 0, 4096, None);
    assert_eq!(deep.depth_warm_prompt, Some(4097));
    assert_eq!(deep.measured_prompt, 4101);
    assert_eq!(deep.measured_gen, 0);
    assert_eq!(deep.tokens, 4);
    assert_eq!(deep.metric, MetalBenchMetric::Prompt);
}

#[test]
fn metal_decode_and_turn_benches_preserve_depth_prefix() {
    let decode = metal_bench_shape(0, 128, 4096, None);
    assert_eq!(decode.depth_warm_prompt, Some(4097));
    assert_eq!(decode.measured_prompt, 4097);
    assert_eq!(decode.measured_gen, 128);
    assert_eq!(decode.tokens, 128);
    assert_eq!(decode.metric, MetalBenchMetric::Decode);

    let turn = metal_bench_shape(0, 0, 4096, Some((32, 16)));
    assert_eq!(turn.depth_warm_prompt, Some(4097));
    assert_eq!(turn.measured_prompt, 4128);
    assert_eq!(turn.measured_gen, 16);
    assert_eq!(turn.tokens, 48);
    assert_eq!(turn.metric, MetalBenchMetric::Turn);
}

#[test]
fn model_spec_parses_device_suffix() {
    assert_eq!(
        parse_model_spec("qwen.gguf@Vulkan1").unwrap(),
        ("qwen.gguf", Some(1))
    );
    assert_eq!(
        parse_model_spec("qwen.gguf@vulkan0").unwrap(),
        ("qwen.gguf", Some(0))
    );
    // Bare-digit suffix also accepted.
    assert_eq!(
        parse_model_spec("qwen.gguf@2").unwrap(),
        ("qwen.gguf", Some(2))
    );
    // No suffix.
    assert_eq!(parse_model_spec("qwen.gguf").unwrap(), ("qwen.gguf", None));
    // An `@` that isn't device-shaped (e.g. a revision) is left as part of the ref.
    assert_eq!(
        parse_model_spec("org/repo@main").unwrap(),
        ("org/repo@main", None)
    );
}

// ── finding 1: unified backend decision (resolve_backend / selected_backend) ────────────────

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
    // No env at all → the default, first discrete Vulkan GPU.
    assert_eq!(
        resolve_backend(None, BackendEnv::default()).unwrap(),
        Backend::Vulkan(None)
    );
}

#[test]
fn legacy_metal_cpu_flags_are_no_longer_read() {
    // The old INFR_METAL=1 / INFR_CPU=1 flags were removed cleanly — with no INFR_DEV set they
    // do NOT select a backend (they are not even config knobs: `manifest::NOT_KNOBS`), so the
    // resolver falls through to the Vulkan default.
    let cfg = resolve_cfg(
        &[("INFR_CPU", "1"), ("INFR_METAL", "1")],
        PartialConfig::default(),
        &[],
    );
    assert_eq!(cfg.device.dev, None);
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
    assert_eq!(selected_backend(&cfg).unwrap(), Backend::Vulkan(None));
}

/// `infr multi` reads its per-slot context from `device.ctx`, as `serve` does: its own `--ctx`
/// lands there (and wins over the environment), and without it `INFR_CTX` comes through.
/// It used to parse `--ctx` privately, so `INFR_CTX` and `[device] ctx` never reached it.
#[test]
fn multi_ctx_reaches_the_config_like_serve() {
    let multi = |ctx: Option<&str>| Cmd::Multi {
        models: vec!["org/repo".into()],
        addr: "127.0.0.1:8080".into(),
        parallel: 1,
        ctx: ctx.map(str::to_string),
    };
    let flags = cli_flag_layer(&multi(Some("32k"))).unwrap();
    let cfg = resolve_cfg(&[("INFR_CTX", "16k")], flags, &[]);
    assert_eq!(cfg.device.ctx, Some(infr_core::SizeSpec::Bytes(32 * 1024)));

    let flags = cli_flag_layer(&multi(None)).unwrap();
    let cfg = resolve_cfg(&[("INFR_CTX", "16k")], flags, &[]);
    assert_eq!(cfg.device.ctx, Some(infr_core::SizeSpec::Bytes(16 * 1024)));

    assert!(
        cli_flag_layer(&multi(Some("lots"))).is_err(),
        "a bad --ctx fails fast"
    );
}

#[test]
fn device_flags_land_on_the_config_layer() {
    let opts = DeviceOpts {
        dev: None,
        ctx: Some("32k".to_string()),
        ubatch: Some(512),
        threads: Some(6),
    };
    let mut flags = PartialConfig::default();
    opts.overrides(&mut flags).unwrap();
    let cfg = resolve_cfg(&[], flags, &[]);
    assert_eq!(cfg.device.ctx, Some(infr_core::SizeSpec::Bytes(32 * 1024)));
    assert_eq!(cfg.device.ubatch, Some(512));
    assert!(cfg.device.ubatch_specified, "-u pins the chunk height");
    assert_eq!(cfg.device.threads, Some(6));

    // `-u 0` keeps its "adaptive" meaning: carried verbatim, filtered by the seam (`v > 0`) —
    // but it is still SPECIFIED, which is what keeps the dense placement sweeps off.
    let mut flags = PartialConfig::default();
    DeviceOpts {
        dev: None,
        ctx: None,
        ubatch: Some(0),
        threads: None,
    }
    .overrides(&mut flags)
    .unwrap();
    let zero = resolve_cfg(&[], flags, &[]);
    assert_eq!(zero.device.ubatch, Some(0));
    assert!(
        zero.device.ubatch_specified,
        "`-u 0` must still count as a pin — the value is unusable, the intent is not"
    );

    // …and NO `-u` at all specifies neither half.
    let none = resolve_cfg(&[], PartialConfig::default(), &[]);
    assert_eq!(none.device.ubatch, None);
    assert!(!none.device.ubatch_specified);

    // A garbage `--ctx` still fails fast, with the same message.
    let e = DeviceOpts {
        dev: None,
        ctx: Some("banana".to_string()),
        ubatch: None,
        threads: None,
    }
    .overrides(&mut PartialConfig::default())
    .unwrap_err();
    assert!(format!("{e:#}").contains("invalid --ctx"), "{e:#}");
}

#[test]
fn sampling_flags_land_on_the_config_layer_and_beat_the_env() {
    let opts = SamplingOpts {
        temp: Some(0.0),
        top_k: Some(40),
        top_p: Some(0.8),
        seed: Some(7),
        max_new: Some(64),
        no_think: false,
        think: false,
    };
    let mut flags = PartialConfig::default();
    opts.overrides(&mut flags);
    // An explicit `--temp 0` is NOT the same as an unspecified temp, even though 0.0 is also
    // the default: the layer records that it was ASKED for, which is what stops the
    // model-recommended default from filling it in.
    assert!(flags.is_path_set("sampling.temp"));
    let cfg = resolve_cfg(&[("INFR_TEMP", "0.6"), ("INFR_TOP_K", "20")], flags, &[]);
    assert_eq!(cfg.sampling.temp, 0.0);
    assert_eq!(cfg.sampling.top_k, 40);
    assert!((cfg.sampling.top_p - 0.8).abs() < 1e-6);
    assert_eq!(cfg.sampling.seed, Some(7));
    assert_eq!(cfg.sampling.max_new, 64);

    // `--no-think` / `--think` are the two INFR_NO_THINK polarities.
    let mut flags = PartialConfig::default();
    SamplingOpts {
        no_think: true,
        ..no_sampling_opts()
    }
    .overrides(&mut flags);
    assert!(resolve_cfg(&[], flags, &[]).sampling.no_think);
    let mut flags = PartialConfig::default();
    SamplingOpts {
        think: true,
        ..no_sampling_opts()
    }
    .overrides(&mut flags);
    assert!(
        !resolve_cfg(&[("INFR_NO_THINK", "1")], flags, &[])
            .sampling
            .no_think
    );
}

#[test]
fn bench_pins_ignore_eos_through_the_cli_layer() {
    // What `cmd_bench`'s `set_var("INFR_IGNORE_EOS", "1")` used to do: a flag-level override,
    // so it wins over the environment exactly as that overwrite did.
    let layer = cli_flag_layer(&bench_cmd()).unwrap();
    assert!(layer.is_path_set("sampling.ignore_eos"));
    assert!(resolve_cfg(&[], layer, &[]).sampling.ignore_eos);
    // …and `run` does NOT pin it.
    let layer = cli_flag_layer(&Cmd::Run {
        model: "m".to_string(),
        message: None,
        diffusion_visual: String::new(),
        device: device_opts(None),
        sampling: no_sampling_opts(),
    })
    .unwrap();
    assert!(!layer.is_path_set("sampling.ignore_eos"));
}

#[test]
fn set_reaches_a_knob_with_no_flag_and_loses_to_the_flag_that_has_one() {
    // `--set` is the escape hatch for the knobs with no dedicated flag…
    let cfg = resolve_cfg(
        &[],
        PartialConfig::default(),
        &["kernels.vulkan.tune.attn_flash.splits=2"],
    );
    let tune: Vec<(&str, &str)> = cfg
        .kernels
        .vulkan
        .tune
        .entries
        .iter()
        .map(|e| (e.key.as_str(), e.value.as_str()))
        .collect();
    assert_eq!(tune, [("attn_flash.splits", "2")]);
    // …it beats the environment…
    let cfg = resolve_cfg(
        &[("INFR_TEMP", "0.6")],
        PartialConfig::default(),
        &["sampling.temp=0.2"],
    );
    assert!((cfg.sampling.temp - 0.2).abs() < 1e-6);
    // …and it LOSES to the dedicated flag for the same field.
    let mut flags = PartialConfig::default();
    SamplingOpts {
        temp: Some(0.9),
        ..no_sampling_opts()
    }
    .overrides(&mut flags);
    let cfg = resolve_cfg(&[], flags, &["sampling.temp=0.2"]);
    assert!((cfg.sampling.temp - 0.9).abs() < 1e-6);
}

#[test]
fn unknown_set_path_is_a_hard_error_with_a_suggestion() {
    let err = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
        sets: vec!["nonsense.path=1".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    let msg = format!("{err}");
    assert!(msg.contains("unknown config path"), "{msg}");
    assert!(msg.contains("nonsense.path"), "{msg}");

    // A near miss suggests the real path.
    let err = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
        sets: vec!["kv.slot=2".to_string()],
        ..Default::default()
    })
    .unwrap_err();
    assert!(format!("{err}").contains("kv.slots"), "{err}");
}

/// A `bench` invocation with everything at its clap default — the shape `cli_flag_layer` sees.
fn bench_cmd() -> Cmd {
    Cmd::Bench {
        model: "m".to_string(),
        n_prompt: 512,
        n_gen: 0,
        depth: 0,
        pg: None,
        reps: 3,
        ngl: 999,
        json: false,
        workload: None,
        device: device_opts(None),
    }
}

fn no_sampling_opts() -> SamplingOpts {
    SamplingOpts {
        temp: None,
        top_k: None,
        top_p: None,
        seed: None,
        max_new: None,
        no_think: false,
        think: false,
    }
}

// ── finding 3: local `.gguf` FILE vs HF ref classifier ──────────────────────────────────────
#[test]
fn is_local_gguf_requires_an_existing_gguf_file() {
    // Unique scratch dir (no tempfile dep); cleaned at the end.
    let dir = std::env::temp_dir().join(format!(
        "infr-cli-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let gguf = dir.join("model.gguf");
    std::fs::write(&gguf, b"x").unwrap();
    assert!(is_local_gguf(&gguf), "an existing .gguf file is local");
    // Case-insensitive extension.
    let gguf_up = dir.join("model.GGUF");
    std::fs::write(&gguf_up, b"x").unwrap();
    assert!(is_local_gguf(&gguf_up));

    // A directory (even named `*.gguf`) is NOT local → falls through to the HF ref path.
    let dir_gguf = dir.join("weights.gguf");
    std::fs::create_dir_all(&dir_gguf).unwrap();
    assert!(!is_local_gguf(&dir_gguf));
    // A non-.gguf file is not local.
    let bin = dir.join("model.bin");
    std::fs::write(&bin, b"x").unwrap();
    assert!(!is_local_gguf(&bin));
    // A missing path is not local (a typo'd path → clearer error, not a network pull).
    assert!(!is_local_gguf(&dir.join("nope.gguf")));
    // An `org/repo` HF ref is obviously not a local file.
    assert!(!is_local_gguf(Path::new("qwen/Qwen3-8B")));

    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn arch_sampling_table_is_family_specific() {
    // Qwen3.x thinking rec; also the fallback for any unknown arch.
    assert_eq!(arch_sampling(QWEN3), (0.6, 20, 0.95));
    assert_eq!(arch_sampling(QWEN35_MOE), (0.6, 20, 0.95));
    assert_eq!(arch_sampling("some-future-arch"), (0.6, 20, 0.95));
    // Qwen2/2.5 runs hotter with a tighter nucleus.
    assert_eq!(arch_sampling(QWEN2), (0.7, 20, 0.8));
    // Gemma: high temp, wide top_k.
    assert_eq!(arch_sampling(GEMMA4), (1.0, 64, 0.95));
    // Llama: top_k off (0 = keep all), top_p 0.9.
    assert_eq!(arch_sampling(LLAMA), (0.6, 0, 0.9));
    // SmolLM3: Llama's top_k off, with its own top_p.
    assert_eq!(arch_sampling(SMOLLM3), (0.6, 0, 0.95));
    // ERNIE 4.5: its generation_config.json's temp and top_p, top_k off.
    assert_eq!(arch_sampling(ERNIE4_5), (0.8, 0, 0.8));
    assert_eq!(arch_sampling(ERNIE4_5_MOE), (0.8, 0, 0.8));
}

/// A `deepseek4` GGUF carrying `extra` metadata, written to `dir/model.gguf` (a directory of
/// its own, so a `generation_config.json` sibling can sit beside it).
fn sampling_fixture(dir: &std::path::Path, extra: Vec<(&str, infr_testkit::gguf::Meta)>) {
    use infr_testkit::gguf::{Meta, SyntheticModel};
    let mut meta = vec![(
        "general.architecture".to_string(),
        Meta::Str(DEEPSEEK4.into()),
    )];
    meta.extend(extra.into_iter().map(|(k, v)| (k.to_string(), v)));
    let model = SyntheticModel {
        meta,
        tensors: Vec::new(),
    };
    std::fs::write(dir.join("model.gguf"), model.to_gguf_bytes()).expect("write gguf");
}

fn sampling_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("infr-cli-sampling-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    dir
}

/// The model layers override the family table field by field, in the order sidecar
/// `generation_config.json`, then the GGUF's own `general.sampling.*` keys: the GGUF is what
/// actually runs. The first case is the shape of the real DeepSeek-V4 file: temp and top_p
/// declared, top_k left to the table.
#[test]
fn gguf_sampling_overrides_the_arch_table_and_the_sidecar() {
    use infr_testkit::gguf::Meta;
    let dir = sampling_dir("layers");
    let gguf = dir.join("model.gguf");
    let sidecar = dir.join("generation_config.json");
    let (table_t, table_k, table_p) = arch_sampling(DEEPSEEK4);

    sampling_fixture(&dir, Vec::new());
    let bare = model_sampling_defaults(&gguf);

    sampling_fixture(
        &dir,
        vec![
            ("general.sampling.temp", Meta::F32(1.0)),
            ("general.sampling.top_p", Meta::F32(1.0)),
        ],
    );
    let v4 = model_sampling_defaults(&gguf);

    // gguf-py writes top_k as an INT32, and llama.cpp reads a negative one as "keep all".
    sampling_fixture(&dir, vec![("general.sampling.top_k", Meta::I32(-1))]);
    let gguf_keep_all = model_sampling_defaults(&gguf).1;

    sampling_fixture(&dir, vec![("general.sampling.temp", Meta::F32(0.8))]);
    std::fs::write(&sidecar, r#"{"temperature": 0.3, "top_k": -1}"#).expect("write sidecar");
    let both = model_sampling_defaults(&gguf);

    std::fs::remove_file(&sidecar).expect("remove sidecar");
    std::fs::remove_file(&gguf).expect("remove gguf");
    std::fs::remove_dir(&dir).expect("remove temp dir");

    assert_eq!(bare, (table_t, table_k, table_p, DEEPSEEK4.to_string()));
    assert_eq!(v4, (1.0, table_k, 1.0, format!("{DEEPSEEK4}+gguf")));
    assert_eq!(gguf_keep_all, 0);
    assert_eq!(
        both,
        (
            0.8,
            0,
            table_p,
            format!("{DEEPSEEK4}+generation_config+gguf")
        ),
        "the GGUF's temp must win over the sidecar's, and the sidecar's top_k -1 means keep all"
    );
}

/// `infr pull` caches `generation_config.json` at the snapshot root, and an unsloth-style repo
/// keeps its GGUF a directory below that: the walk finds it there, prefers one beside the GGUF,
/// and never reaches past the snapshot root into the cache.
#[test]
fn generation_config_is_found_up_to_the_snapshot_root() {
    let base = sampling_dir("gencfg");
    let snap = base.join("models--org--repo/snapshots/c1");
    let gguf = snap.join("UD-Q4_K_XL/m.gguf");
    std::fs::create_dir_all(gguf.parent().unwrap()).expect("snapshot dirs");
    std::fs::write(&gguf, b"").expect("gguf");
    let write = |dir: &std::path::Path, t: f32| {
        std::fs::write(
            dir.join("generation_config.json"),
            format!(r#"{{"temperature": {t}}}"#),
        )
        .expect("write config")
    };

    // Above the snapshot root is the cache, not the model: never read.
    write(&base.join("models--org--repo"), 0.1);
    let above_root = generation_config_sampling(&gguf).0;
    write(&snap, 0.2);
    let at_root = generation_config_sampling(&gguf).0;
    write(gguf.parent().unwrap(), 0.3);
    let beside = generation_config_sampling(&gguf).0;

    // Outside any snapshot only the file beside the GGUF counts.
    let plain = base.join("plain/sub/m.gguf");
    std::fs::create_dir_all(plain.parent().unwrap()).expect("plain dirs");
    write(&base.join("plain"), 0.4);
    let plain_parent = generation_config_path(&plain);

    std::fs::remove_dir_all(&base).expect("remove temp dir");
    assert_eq!(above_root, None);
    assert_eq!(at_root, Some(0.2));
    assert_eq!(beside, Some(0.3));
    assert_eq!(plain_parent, None);
}

/// A Hugging Face model directory is a local model only with its `config.json`, resolves to
/// itself with no tokenizer sidecar, and reads the `generation_config.json` inside it.
#[test]
fn a_model_directory_is_local_and_reads_its_own_generation_config() {
    let base = sampling_dir("hfdir");
    let model = base.join("models--org--repo/snapshots/c1");
    std::fs::create_dir_all(&model).expect("snapshot dir");
    let bare = is_local_hf_dir(&model);
    std::fs::write(model.join("config.json"), b"{}").expect("config");
    std::fs::write(model.join("tokenizer.json"), b"{}").expect("tokenizer");
    std::fs::write(
        model.join("generation_config.json"),
        br#"{"temperature": 0.6}"#,
    )
    .expect("generation config");
    let local = is_local_hf_dir(&model);
    let resolved = resolve(model.to_str().unwrap(), &Config::default()).expect("resolve");
    let temp = generation_config_sampling(&model).0;
    std::fs::remove_dir_all(&base).expect("remove temp dir");
    assert!(!bare, "a directory without config.json is not a model");
    assert!(local);
    assert_eq!(resolved, (model.clone(), None));
    assert_eq!(temp, Some(0.6));
}

/// A model directory resolves the same sampler as the GGUF llama.cpp's converter makes of it:
/// the converter copies `generation_config.json` into `general.sampling.*`, and the directory
/// load leaves those keys out because the CLI reads the file itself. Holds the pairs in
/// `infr-llama`'s `hf_safetensors.rs` whose twins declare a sampler to that: the locally made
/// Qwen2.5 twin, and LiquidAI's LFM3 upload.
#[test]
#[ignore = "needs the checkouts and their BF16 twins on disk (see hf_safetensors.rs)"]
fn a_model_directory_samples_as_its_converted_gguf_declares() {
    let store = infr_hub::Store::discover().ok();
    let twins = infr_plat::paths::cache_dir().map(|d| d.join("twins"));
    // `(repo, twin, whether the twin declares top_p)`: LFM3's `generation_config.json` sets
    // no `top_p`, so its twin has none.
    let pairs = [
        (
            "Qwen/Qwen2.5-0.5B-Instruct",
            twins.map(|d| d.join("Qwen2.5-0.5B-Instruct-BF16.gguf")),
            true,
        ),
        (
            "LiquidAI/LFM3-1.7B",
            store
                .as_ref()
                .and_then(|s| s.snapshot_file("LiquidAI/LFM3-1.7B-GGUF", "LFM3-1.7B-BF16.gguf")),
            false,
        ),
    ];
    for (repo, twin, top_p) in pairs {
        let dir = store
            .as_ref()
            .and_then(|s| s.snapshot_file(repo, "model.safetensors"))
            .and_then(|p| p.parent().map(PathBuf::from));
        let (Some(dir), Some(twin)) = (dir, twin.filter(|p| p.is_file())) else {
            eprintln!("skip: the {repo} checkout or its twin is not on disk");
            continue;
        };
        let from_dir = generation_config_sampling(&dir);
        let declared = infr_llama::arch::declared_sampling(&twin);
        assert!(
            declared.0.is_some() && declared.1.is_some() && declared.2.is_some() == top_p,
            "{repo}: the twin declares a sampler: {declared:?}"
        );
        assert_eq!(from_dir, declared, "{repo}");
        let (dt, dk, dp, _) = model_sampling_defaults(&dir);
        let (gt, gk, gp, _) = model_sampling_defaults(&twin);
        assert_eq!((dt, dk, dp), (gt, gk, gp), "{repo}");
    }
}

/// The load-time warning names every `general.sampling.*` key infr does not apply, and nothing
/// for a file that carries only the applied ones.
#[test]
fn unapplied_sampling_keys_are_the_ones_infr_ignores() {
    use infr_testkit::gguf::Meta;
    let dir = sampling_dir("unapplied");
    let gguf = dir.join("model.gguf");

    sampling_fixture(
        &dir,
        vec![
            ("general.sampling.temp", Meta::F32(1.0)),
            ("general.sampling.top_k", Meta::I32(40)),
            ("general.sampling.top_p", Meta::F32(0.9)),
        ],
    );
    let applied_only = infr_llama::arch::unapplied_sampling_keys(&gguf);

    sampling_fixture(
        &dir,
        vec![
            ("general.sampling.temp", Meta::F32(1.5)),
            ("general.sampling.penalty_repeat", Meta::F32(1.1)),
            ("general.sampling.min_p", Meta::F32(0.05)),
            ("general.name", Meta::Str("not a sampling key".into())),
        ],
    );
    let mixed = infr_llama::arch::unapplied_sampling_keys(&gguf);

    std::fs::remove_file(&gguf).expect("remove gguf");
    std::fs::remove_dir(&dir).expect("remove temp dir");

    assert!(applied_only.is_empty(), "{applied_only:?}");
    assert_eq!(
        mixed,
        ["general.sampling.min_p", "general.sampling.penalty_repeat"]
    );
}

/// `infr bench --json` must emit PARSEABLE JSON whose first key is `avg_ts`, in every
/// combination of the optional MTP and placement blocks.
///
/// This guards the exact failure that made `infr compare --sweep` print `ERR` for all 35 rows
/// at 68a74b2: `ModelBench::infr_json` runs `serde_json::from_slice` over the
/// child's WHOLE stdout and reads `[0]["avg_ts"]`, so anything that malforms this line — or
/// any diagnostic printed beside it — takes down every cell of a sweep at once, silently, as
/// a measurement failure rather than a crash. The stdout-purity half is enforced in `main`
/// (the subscriber is pinned to stderr); this is the shape half.
#[test]
fn bench_json_line_parses_and_leads_with_avg_ts() {
    let samples = [100.0_f64, 110.0, 120.0];
    let mtp = MtpBenchStats {
        n_gen: 128,
        ts: 150.0,
        alpha: 0.51,
        draft_pct: 30.0,
        verify_pct: 60.0,
        catchup_pct: 10.0,
    };
    let place = infr_llama::BenchPlacement {
        ubatch: 256,
        ubatch_pinned: true,
        kv_k: infr_core::DType::Q8_0,
        kv_v: infr_core::DType::F16,
        submit_cap: 112,
        experts_paged: 48,
        expert_layers: 48,
    };
    for (name, line) in [
        ("bare", bench_json_line(&samples, "llama-bench", None, None)),
        (
            "placement",
            bench_json_line(&samples, "llama-bench", None, Some(&place)),
        ),
        (
            "mtp",
            bench_json_line(&samples, "llama-bench", Some(&mtp), None),
        ),
        (
            "both",
            bench_json_line(&samples, "llama-bench", Some(&mtp), Some(&place)),
        ),
    ] {
        assert!(
            line.starts_with("[{\"avg_ts\": "),
            "{name}: avg_ts must lead the object: {line}"
        );
        let v: serde_json::Value =
            serde_json::from_str(&line).unwrap_or_else(|e| panic!("{name}: {e}: {line}"));
        // Exactly what `ModelBench::infr_json` and `llama-bench -o json` readers do.
        assert_eq!(v[0]["avg_ts"].as_f64(), Some(110.0), "{name}");
        // The per-rep samples are carried, not just their mean (see docs/perf/benchmarking.md:
        // a single value hides the one leg in thirteen that was 8.9% low).
        assert_eq!(
            v[0]["reps_ts"].as_array().map(|a| a.len()),
            Some(3),
            "{name}: every rep is reported"
        );
        assert_eq!(
            v[0]["workload"].as_str(),
            Some("llama-bench"),
            "{name}: the workload is named"
        );
    }
    // A file workload's label is a path, quoted as JSON.
    let label = r#"text:C:\a "b".txt"#;
    let v: serde_json::Value =
        serde_json::from_str(&bench_json_line(&samples, label, None, None)).unwrap();
    assert_eq!(v[0]["workload"].as_str(), Some(label));
    // The placement block is what makes an archived number attributable after the fact.
    let v: serde_json::Value =
        serde_json::from_str(&bench_json_line(&samples, "text", Some(&mtp), Some(&place))).unwrap();
    assert_eq!(v[0]["ubatch"].as_u64(), Some(256));
    assert_eq!(v[0]["ubatch_pinned"].as_bool(), Some(true));
    assert_eq!(v[0]["kv_k"].as_str(), Some("q8_0"));
    assert_eq!(v[0]["kv_v"].as_str(), Some("f16"));
    assert!(v[0]["kv_q8"].is_null());
    assert_eq!(v[0]["submit_cap"].as_u64(), Some(112));
    // The expert placement rides the same block: a paged run must not read as a resident one.
    assert_eq!(v[0]["experts_paged"].as_u64(), Some(48));
    assert_eq!(v[0]["expert_layers"].as_u64(), Some(48));
    assert_eq!(v[0]["mtp_ts"].as_f64(), Some(150.0));
    // The MTP segment decodes its own sentence, whatever the baseline's workload.
    assert_eq!(v[0]["mtp_workload"].as_str(), Some(SENTENCE_WORKLOAD));
    // The CPU/Metal arms have no Vulkan placement: those keys must be ABSENT, not zeroed —
    // a `submit_cap: 0` there would read as "measured, unlimited" instead of "not applicable".
    let bare: serde_json::Value =
        serde_json::from_str(&bench_json_line(&samples, "text", None, None)).unwrap();
    assert!(bare[0]["ubatch"].is_null());
    assert!(bare[0]["submit_cap"].is_null());
    // A Vulkan run of a DENSE model has a placement but no expert placement: those two keys
    // must be absent as well, so a reader cannot take a zeroed count for a measured one.
    let dense = infr_llama::BenchPlacement {
        experts_paged: 0,
        expert_layers: 0,
        ..place
    };
    let v: serde_json::Value =
        serde_json::from_str(&bench_json_line(&samples, "text", None, Some(&dense))).unwrap();
    assert_eq!(v[0]["ubatch"].as_u64(), Some(256));
    assert!(v[0]["experts_paged"].is_null());
    assert!(v[0]["expert_layers"].is_null());
}

/// `--workload` names one of three workloads and nothing else, and a file is read when the
/// flag is parsed, so a bad one fails before a model loads.
#[test]
fn bench_workload_flag_parses_its_three_forms() {
    assert!(matches!(
        WorkloadArg::parse("llama-bench").unwrap(),
        WorkloadArg::LlamaBench
    ));
    let WorkloadArg::Text { label, text } = WorkloadArg::parse("text").unwrap() else {
        panic!("`text` is the built-in text");
    };
    assert_eq!(label, "text");
    assert_eq!(text, infr_llama::BENCH_TEXT_BUILTIN);
    let dir = std::env::temp_dir().join(format!("infr-bench-text-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join("sample.txt");
    std::fs::write(&file, "fn main() {}\n").unwrap();
    let arg = format!("text:{}", file.display());
    let WorkloadArg::Text { label, text } = WorkloadArg::parse(&arg).unwrap() else {
        panic!("`text:FILE` is a text workload");
    };
    assert_eq!(label, arg);
    assert_eq!(text, "fn main() {}\n");
    std::fs::remove_file(&file).unwrap();
    std::fs::remove_dir(&dir).unwrap();
    for bad in ["", "text:", "random", "llama_bench"] {
        let err = WorkloadArg::parse(bad).err().expect(bad).to_string();
        assert!(err.contains("--workload takes"), "{bad}: {err}");
    }
    let missing = format!("text:{}", dir.join("missing.txt").display());
    assert!(WorkloadArg::parse(&missing).is_err());
}

/// The spread note is the anti-average: it must show the peak-to-peak range, and say nothing
/// at all when there is only one sample to report (`-r 1`).
#[test]
fn spread_note_reports_peak_to_peak_and_is_silent_on_one_sample() {
    // 90..110 around a mean of 100 is a 20% peak-to-peak spread.
    let s = spread_note(&[90.0, 100.0, 110.0], 100.0);
    assert!(s.contains("90.0-110.0"), "{s}");
    assert!(s.contains("spread 20.0%"), "{s}");
    assert_eq!(spread_note(&[100.0], 100.0), "");
    assert_eq!(spread_note(&[], 0.0), "");
}

/// The placement note must distinguish "the splitter never armed" from "it armed at N" —
/// they are different runs and an A/B across them is not a comparison — and must name an MoE
/// run's expert placement, which is what tells a paged run (several times slower) from a
/// resident one. A dense model has no expert count and gets no fragment.
#[test]
fn placement_note_distinguishes_unlimited_from_split() {
    let base = infr_llama::BenchPlacement {
        ubatch: 1024,
        ubatch_pinned: false,
        kv_k: infr_core::DType::F16,
        kv_v: infr_core::DType::F16,
        submit_cap: 0,
        experts_paged: 0,
        expert_layers: 0,
    };
    let s = placement_note(Some(&base));
    assert_eq!(s, " [ubatch 1024, kv f16, submit unlimited]");
    let split = infr_llama::BenchPlacement {
        ubatch: 256,
        ubatch_pinned: true,
        kv_k: infr_core::DType::Q8_0,
        kv_v: infr_core::DType::Q8_0,
        submit_cap: 112,
        experts_paged: 48,
        expert_layers: 48,
    };
    assert_eq!(
        placement_note(Some(&split)),
        " [ubatch 256 pinned, kv q8_0, submit split/112, experts paged 48/48]"
    );
    // Mixed K/V prints `k/v` so an asymmetric cache (e.g. explicit `--set kv.type_k=q8_0
    // --set kv.type_v=f16`) stays distinguishable from a symmetric one.
    let mixed = infr_llama::BenchPlacement {
        kv_k: infr_core::DType::Q8_0,
        kv_v: infr_core::DType::F16,
        ..base
    };
    assert_eq!(
        placement_note(Some(&mixed)),
        " [ubatch 1024, kv q8_0/f16, submit unlimited]"
    );
    // Non-f16/q8_0 formats use their canonical lowercase names too.
    let turbo = infr_llama::BenchPlacement {
        kv_k: infr_core::DType::Turbo3,
        kv_v: infr_core::DType::F32,
        ..base
    };
    assert_eq!(
        placement_note(Some(&turbo)),
        " [ubatch 1024, kv turbo3/f32, submit unlimited]"
    );
    // The fast path still labels itself, so an all-resident MoE run is distinguishable too.
    let resident = infr_llama::BenchPlacement {
        experts_paged: 0,
        ..split
    };
    assert_eq!(
        placement_note(Some(&resident)),
        " [ubatch 256 pinned, kv q8_0, submit split/112, experts paged 0/48]"
    );
    assert_eq!(placement_note(None), "");
}

fn gen_stats(
    n_prompt: usize,
    n_cached: usize,
    n_gen: usize,
    ctx_full: bool,
) -> infr_llama::GenStats {
    infr_llama::GenStats {
        n_prompt,
        n_cached,
        n_gen,
        ctx_full,
        ..Default::default()
    }
}

/// B82: a reply the engine cut short because the context filled up is `length`, even though
/// it generated fewer tokens than the request's budget. EOS before the budget is still `stop`,
/// and a stop sequence wins over both.
#[test]
fn a_reply_cut_by_the_context_finishes_as_length() {
    use infr_server::Finish;
    assert_eq!(
        finish_reason(false, &gen_stats(4000, 0, 95, true), 2048),
        Finish::Length
    );
    assert_eq!(
        finish_reason(false, &gen_stats(10, 0, 95, false), 2048),
        Finish::Stop
    );
    assert_eq!(
        finish_reason(false, &gen_stats(10, 0, 2048, false), 2048),
        Finish::Length
    );
    assert_eq!(
        finish_reason(true, &gen_stats(4000, 0, 95, true), 2048),
        Finish::Stop
    );
    // EOS as the last allowed token: the model finished, it was not cut off.
    let eos_at_budget = infr_llama::GenStats {
        natural_stop: true,
        ..gen_stats(10, 0, 2048, false)
    };
    assert_eq!(finish_reason(false, &eos_at_budget, 2048), Finish::Stop);
}

/// B83: `prompt_tokens` is the whole prompt — the prefilled suffix plus the cached prefix — and
/// the cached part is reported on its own.
#[test]
fn the_outcome_counts_the_whole_prompt() {
    let o = chat_outcome(infr_server::Finish::Stop, &gen_stats(1, 19_999, 7, false));
    assert_eq!(
        (o.prompt_tokens, o.cached_tokens, o.completion_tokens),
        (20_000, 19_999, 7)
    );
}

/// B86: the engine's context overflow reaches the server as its typed error (which it answers
/// `400 context_length_exceeded`), also through added context; any other error is left alone.
#[test]
fn a_context_overflow_becomes_the_servers_typed_error() {
    let message = |input: &str, prompt, gen, client_set_max_tokens| {
        let overflow = anyhow::Error::new(infr_llama::ContextOverflow {
            prompt,
            gen,
            max_ctx: 4096,
        })
        .context("generating");
        context_length_exceeded(&overflow, input, client_set_max_tokens)
            .expect("an overflow must map")
            .downcast_ref::<infr_server::ContextLengthExceeded>()
            .expect("the server's type")
            .message
            .clone()
    };
    assert_eq!(
        message("messages", 5000, 0, true),
        "This model's maximum context length is 4095 tokens. However, your messages resulted \
         in 5000 tokens. Please reduce the length of the messages."
    );
    assert_eq!(
        message("messages", 3000, 2000, true),
        "This model's maximum context length is 4095 tokens. However, you requested 5000 \
         tokens (3000 in the messages, 2000 in the completion). Please reduce the length of \
         the messages or completion."
    );
    // A reply budget the client did not choose is not advice it can follow.
    assert!(message("messages", 3000, 2048, false)
        .ends_with("Please reduce the length of the messages."));
    // A request the size of the whole context is refused, and must not read as fitting.
    assert!(message("messages", 4096, 0, true)
        .contains("is 4095 tokens. However, your messages resulted in 4096"));
    // A raw completion's overflow names its prompt, in the same sentences.
    assert_eq!(
        message("prompt", 5000, 0, true),
        "This model's maximum context length is 4095 tokens. However, your prompt resulted \
         in 5000 tokens. Please reduce the length of the prompt."
    );
    assert_eq!(
        message("prompt", 3000, 2000, false),
        "This model's maximum context length is 4095 tokens. However, you requested 5000 \
         tokens (3000 in the prompt, 2000 in the completion). Please reduce the length of \
         the prompt."
    );
    assert!(context_length_exceeded(&anyhow::anyhow!("boom"), "messages", true).is_none());
}

/// Panics on its first generation, then generates normally; counts its KV resets.
struct PanicOnceChat {
    calls: usize,
    resets: Arc<std::sync::atomic::AtomicUsize>,
}

impl infr_llama::chat::ChatModel for PanicOnceChat {
    fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _req: Option<&infr_llama::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.calls += 1;
        if self.calls == 1 {
            panic!("boom: generation panicked");
        }
        Ok(infr_llama::GenStats::default())
    }

    fn reset_kv(&mut self) {
        self.resets
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// B84: one panicking generation must not take every later request down with it. The next
/// lock recovers the model, drops its KV session once, and generation works again.
#[test]
fn a_panicked_generation_does_not_poison_the_served_model() {
    let resets = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let model: std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>> =
        std::sync::Mutex::new(Box::new(PanicOnceChat {
            calls: 0,
            resets: resets.clone(),
        }));
    // The panic's message is expected in the captured output: no `set_hook` to hide it — it
    // is process-global and would also swallow another test's genuine failure.
    let first = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = lock_recovered(&model).generate("", 1, None, &mut |_| {});
    }));
    assert!(first.is_err(), "the first generation panics");
    for _ in 0..2 {
        assert!(lock_recovered(&model)
            .generate("", 1, None, &mut |_| {})
            .is_ok());
    }
    assert_eq!(
        resets.load(std::sync::atomic::Ordering::Relaxed),
        1,
        "the KV session is dropped once, after the panic, not on every request"
    );
}

// --- response_format: reply routing and request planning --------------------------------

/// Feed `pieces` through a [`ConstrainedReply`]; returns its deltas and whether it fired calls.
fn route_reply(calls_allowed: bool, pieces: &[&str]) -> (Vec<infr_chat::Delta>, bool) {
    let mut out = Vec::new();
    let mut reply = ConstrainedReply::new(
        calls_allowed.then(|| infr_chat::ToolSchemas::from_tools(&weather_tools())),
    );
    for p in pieces {
        reply.push(p, &mut |d| out.push(d));
    }
    let fired = reply.finish(&mut |d| out.push(d));
    (out, fired)
}

fn content_of(deltas: &[infr_chat::Delta]) -> String {
    deltas
        .iter()
        .filter_map(|d| match d {
            infr_chat::Delta::Content(t) => Some(t.as_str()),
            _ => None,
        })
        .collect()
}

/// A constrained JSON reply is content, streamed as it is decided — including text a
/// reasoning splitter would misread — while a reply that took the grammar's call branch
/// fires its calls, even with the opener split across pieces. A call block cut short is
/// shown as content, as an unforced reply's would be.
#[test]
fn a_constrained_reply_is_content_or_calls() {
    let (d, fired) = route_reply(false, &["{\"a\": ", "\"<think>\"}"]);
    assert!(!fired);
    assert_eq!(d.len(), 2, "content must stream piece by piece: {d:?}");
    assert_eq!(content_of(&d), "{\"a\": \"<think>\"}");

    let (d, fired) = route_reply(true, &[" ", "{\"name\": \"x\"", "}"]);
    assert!(!fired);
    assert_eq!(content_of(&d), " {\"name\": \"x\"}");

    let (d, fired) = route_reply(
        true,
        &[
            "<tool",
            "_call>\n{\"name\": \"get_weather\", ",
            "\"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>",
        ],
    );
    assert!(fired);
    assert_eq!(content_of(&d), "");
    match d.as_slice() {
        [infr_chat::Delta::ToolCall { name, arguments }] => {
            assert_eq!(name, "get_weather");
            assert_eq!(arguments, "{\"city\":\"Oslo\"}");
        }
        other => panic!("expected one call: {other:?}"),
    }

    let cut = "<tool_call>\n{\"name\": \"get_w";
    let (d, fired) = route_reply(true, &[cut]);
    assert!(!fired);
    assert_eq!(content_of(&d), cut);
}

/// A chat-template GGUF with no weights: a byte-level vocabulary plus Qwen's control and
/// marker tokens, and a template that honours `enable_thinking` as Qwen3's does — enough for
/// an [`infr_llama::chat::OaiRenderer`] and the grammar environment, with no model download.
fn chat_only_gguf() -> infr_testkit::gguf::TempGguf {
    chat_only_gguf_with(
        "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + \
         '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ \
         '<|im_start|>assistant\\n' }}{% if enable_thinking is defined and \
         enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% endif \
         %}{% endif %}",
    )
}

/// [`chat_only_gguf`] with the chat template `template`.
fn chat_only_gguf_with(template: &str) -> infr_testkit::gguf::TempGguf {
    use infr_testkit::gguf::{Meta, SyntheticModel, TempGguf};
    // The byte-level alphabet: one token per byte, as GPT-2's BPE spells bytes.
    let mut bytes: Vec<String> = (0u8..=255)
        .map(|b| {
            let c = match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                _ => char::from_u32(256 + u32::from(b)).expect("a char"),
            };
            c.to_string()
        })
        .collect();
    bytes.sort_unstable();
    bytes.dedup();
    let mut types = vec![1i32; bytes.len()];
    let mut tokens = bytes;
    for (t, ty) in [
        ("<|im_start|>", 3),
        ("<|im_end|>", 3),
        ("<think>", 4),
        ("</think>", 4),
        ("<tool_call>", 4),
        ("</tool_call>", 4),
    ] {
        tokens.push(t.to_string());
        types.push(ty);
    }
    let eos = tokens.iter().position(|t| t == "<|im_end|>").expect("eos") as u32;
    let model = SyntheticModel {
        meta: vec![
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens)),
            ("tokenizer.ggml.token_type".into(), Meta::I32Arr(types)),
            ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
            ("tokenizer.ggml.eos_token_id".into(), Meta::U32(eos)),
            ("tokenizer.chat_template".into(), Meta::Str(template.into())),
        ],
        tensors: Vec::new(),
    };
    TempGguf::write("chat-only", &model)
}

/// A serve backend over [`chat_only_gguf`]'s renderer, with no model: `generate` records the
/// prompt and replies with `reply`'s pieces. `renders` counts every reach for the renderer —
/// the render, the constraint build and the token count all go through it.
struct ScriptBackend {
    _gguf: infr_testkit::gguf::TempGguf,
    renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    constrains: bool,
    renders: std::sync::atomic::AtomicUsize,
    reply: Vec<&'static str>,
    /// What `generate` reports as `natural_stop`: whether the reply ended on EOS.
    natural_stop: bool,
    /// What `generate` reports as `grammar_stuck`.
    grammar_stuck: bool,
    prompts: std::sync::Mutex<Vec<String>>,
}

impl ScriptBackend {
    fn new(constrains: bool, reply: &[&'static str]) -> Self {
        Self::over(chat_only_gguf(), constrains, reply)
    }

    /// A backend whose chat template is `template`.
    fn with_template(template: &str, constrains: bool, reply: &[&'static str]) -> Self {
        Self::over(chat_only_gguf_with(template), constrains, reply)
    }

    fn over(gguf: infr_testkit::gguf::TempGguf, constrains: bool, reply: &[&'static str]) -> Self {
        Self {
            renderer: infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
                .expect("renderer"),
            watch: infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
            _gguf: gguf,
            constrains,
            renders: Default::default(),
            reply: reply.to_vec(),
            natural_stop: true,
            grammar_stuck: false,
            prompts: Default::default(),
        }
    }

    /// The same backend, reporting its reply as cut off (`natural_stop: false`).
    fn cut_off(mut self) -> Self {
        self.natural_stop = false;
        self
    }

    /// The same backend, reporting its grammar as stuck (`grammar_stuck: true`), which is no
    /// stop.
    fn stuck(mut self) -> Self {
        self.natural_stop = false;
        self.grammar_stuck = true;
        self
    }

    fn renders(&self) -> usize {
        self.renders.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl GenBackend for ScriptBackend {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        self.renders
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        &self.renderer
    }
    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }
    fn max_new_default(&self) -> usize {
        64
    }
    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        infr_llama::sampling::RequestCtx::new(sampling)
    }
    fn can_constrain(&self) -> bool {
        self.constrains
    }
    fn max_prompt_tokens(&self) -> Option<usize> {
        Some(4095)
    }
    fn generate(
        &self,
        prompt: &str,
        _max_new: usize,
        _constraint: Option<&mut infr_llama::grammar::Constraint>,
        _req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.prompts.lock().unwrap().push(prompt.to_string());
        for p in &self.reply {
            on_piece(p);
        }
        Ok(infr_llama::GenStats {
            n_gen: self.reply.len(),
            natural_stop: self.natural_stop,
            grammar_stuck: self.grammar_stuck,
            ..Default::default()
        })
    }
}

fn params_with(format: Option<infr_server::ResponseFormat>) -> infr_server::GenParams {
    infr_server::GenParams {
        response_format: format,
        ..Default::default()
    }
}

fn user_hi() -> [infr_chat::ChatMessage; 1] {
    [infr_chat::ChatMessage {
        role: "user".into(),
        content: "hi".into(),
        ..Default::default()
    }]
}

fn weather_tools() -> serde_json::Value {
    serde_json::json!([{"type": "function", "function": {
        "name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}
    }}])
}

/// A forced tool call that did not complete is a `200` with `finish_reason: "length"` and no
/// call, not a `500`: the budget ran out (`n_gen == max_new`, EOS not taken) or the request
/// was cancelled after prefill. A reply that ended on EOS mid-call is the grammar's fault and
/// stays an error.
#[test]
fn an_unfinished_forced_tool_call_finishes_as_length() {
    let tools = weather_tools();
    let cut: &[&'static str] = &[
        r#"{"name": "get_weather", "#,
        r#""arguments": "#,
        r#"{"city": "Os"#,
    ];
    let run = |be: &ScriptBackend, cancelled: bool| {
        let mut deltas = 0;
        let params = infr_server::GenParams {
            max_tokens: Some(cut.len() as u32),
            ..Default::default()
        };
        let out = run_chat(
            be,
            &user_hi(),
            Some(&tools),
            Some("required"),
            &params,
            &Arc::new(std::sync::atomic::AtomicBool::new(cancelled)),
            &mut |_| deltas += 1,
        );
        (out, deltas)
    };

    let (out, deltas) = run(&ScriptBackend::new(true, cut).cut_off(), false);
    let out = out.expect("a call cut by max_tokens is not an error");
    assert_eq!(out.finish, infr_server::Finish::Length);
    assert_eq!(deltas, 0, "no partial text or call goes out");

    let (out, deltas) = run(&ScriptBackend::new(true, cut), true);
    let out = out.expect("a cancelled call is not an error");
    assert_eq!(out.finish, infr_server::Finish::Length);
    assert_eq!(deltas, 0);

    let (out, deltas) = run(&ScriptBackend::new(true, cut), false);
    let err = out.expect_err("an EOS mid-call is the grammar's fault");
    assert!(err.to_string().contains("parseable"), "{err}");
    assert_eq!(deltas, 0);
}

/// A grammar that got stuck is never a normal stop, and never the client's fault: a schema
/// that accepts nothing is refused when it compiles. Under a forced tool call and under
/// `response_format` alike (with or without tokens out, with or without tools) it is a server
/// error, not a `ParamError`, not `length` and not the "parseable call" error of an EOS
/// mid-call. A reply cut by its budget stays `length`.
#[test]
fn a_stuck_grammar_is_a_server_error_never_a_400_or_a_stop() {
    let tools = weather_tools();
    let forced = |be: &ScriptBackend| {
        run_chat(
            be,
            &user_hi(),
            Some(&tools),
            Some("required"),
            &infr_server::GenParams::default(),
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |_| {},
        )
    };
    let err = forced(&ScriptBackend::new(true, &[r#"{"name": "get_"#]).stuck())
        .expect_err("a stuck call grammar is an error");
    assert!(
        err.downcast_ref::<infr_server::ParamError>().is_none(),
        "{err}"
    );
    assert!(err.to_string().contains("allowed no token"), "{err}");

    let json = |be: &ScriptBackend, tools: Option<&serde_json::Value>| {
        let mut content = String::new();
        let out = run_chat(
            be,
            &user_hi(),
            tools,
            None,
            &params_with(Some(infr_server::ResponseFormat::JsonObject)),
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| {
                if let infr_chat::Delta::Content(t) = d {
                    content.push_str(&t)
                }
            },
        );
        (out, content)
    };
    let stuck_json = [
        (
            "a stuck json_object request is a 500, not a 400: no tokens",
            ScriptBackend::new(true, &[]),
            None,
        ),
        (
            "json_object, mid-reply",
            ScriptBackend::new(true, &["{\"a\""]),
            None,
        ),
        (
            "with a tool-call branch",
            ScriptBackend::new(true, &[]),
            Some(&tools),
        ),
    ];
    for (what, be, offered) in stuck_json {
        let (out, _) = json(&be.stuck(), offered);
        let err = out.expect_err(what);
        assert!(
            err.downcast_ref::<infr_server::ParamError>().is_none(),
            "{what}: {err}"
        );
        assert!(
            err.to_string().contains("allowed no token"),
            "{what}: {err}"
        );
    }

    // A budget cut is `length`.
    let params = infr_server::GenParams {
        max_tokens: Some(1),
        ..params_with(Some(infr_server::ResponseFormat::JsonObject))
    };
    let out = run_chat(
        &ScriptBackend::new(true, &["{\"a\""]).cut_off(),
        &user_hi(),
        None,
        None,
        &params,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |_| {},
    )
    .expect("a budget cut is not an error");
    assert_eq!(out.finish, infr_server::Finish::Length);
}

/// A JSON reply with a `name` field is content while `get_weather` is the only tool offered,
/// not a call to a tool named after the field; a call to `get_weather` still fires.
#[test]
fn a_json_answer_with_a_name_field_is_content_not_a_call() {
    let tools = weather_tools();
    let run = |reply: &[&'static str]| {
        let be = ScriptBackend::new(false, reply);
        let (mut content, mut calls) = (String::new(), Vec::new());
        let outcome = run_chat(
            &be,
            &user_hi(),
            Some(&tools),
            None,
            &params_with(None),
            &Arc::new(std::sync::atomic::AtomicBool::new(false)),
            &mut |d| match d {
                infr_chat::Delta::Content(t) => content.push_str(&t),
                infr_chat::Delta::ToolCall { name, .. } => calls.push(name),
                _ => {}
            },
        )
        .expect("generate");
        (content, calls, outcome.finish)
    };
    let (content, calls, finish) = run(&["{\"name\": \"Alice\", ", "\"age\": 30}"]);
    assert_eq!(content, "{\"name\": \"Alice\", \"age\": 30}");
    assert!(calls.is_empty(), "{calls:?}");
    assert_eq!(finish, infr_server::Finish::Stop);

    let (content, calls, _) = run(&["{\"name\": \"get_weather\", ", "\"parameters\": {}}"]);
    assert_eq!(
        (content.as_str(), calls),
        ("", vec!["get_weather".to_string()])
    );
}

/// A `<think>` inside a tool call's arguments (a file being written that mentions the tag)
/// stays in the call: one `ToolCall` with the text intact and no reasoning (the wire layer then
/// answers `tool_calls`).
#[test]
fn a_think_inside_tool_arguments_fires_the_call() {
    let tools = serde_json::json!([{"type": "function", "function": {
        "name": "write_file",
        "parameters": {"type": "object", "properties": {"content": {"type": "string"}}}
    }}]);
    let be = ScriptBackend::new(
        false,
        &[
            "<tool_call>{\"name\":\"write_file\",\"arguments\":{\"content\":\"<th",
            "ink>x</think>\"}}</tool_call>",
        ],
    );
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    run_chat(
        &be,
        &user_hi(),
        Some(&tools),
        None,
        &params_with(None),
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |d| match d {
            infr_chat::Delta::Reasoning(t) => reasoning.push_str(&t),
            infr_chat::Delta::Content(t) => content.push_str(&t),
            infr_chat::Delta::ToolCall { name, arguments } => calls.push((name, arguments)),
            _ => {}
        },
    )
    .expect("generate");
    assert_eq!((reasoning.as_str(), content.as_str()), ("", ""));
    assert_eq!(
        calls,
        vec![(
            "write_file".to_string(),
            "{\"content\":\"<think>x</think>\"}".to_string()
        )]
    );
}

/// A forced tool call is rendered with thinking off, as `response_format` is: on a template that
/// prefills `<think>` when thinking is on, the prompt must not end inside that open block.
#[test]
fn a_forced_tool_call_is_not_written_inside_an_open_think() {
    let template = "{% for m in messages %}{{ '<|im_start|>' + m.role + '\\n' + m.content + \
                    '<|im_end|>\\n' }}{% endfor %}{% if add_generation_prompt %}{{ \
                    '<|im_start|>assistant\\n' }}{% if enable_thinking is defined and \
                    enable_thinking is false %}{{ '<think>\\n\\n</think>\\n\\n' }}{% \
                    else %}{{ '<think>\\n' }}{% endif %}{% endif %}";
    let be = ScriptBackend::with_template(template, true, &[]);
    let msgs = user_hi();
    let tools = weather_tools();
    // Thinking is on for the free arm: the template prefills the opener.
    let free = prepare(&be, &msgs, Some(&tools), None, &params_with(None)).expect("prepare");
    assert!(free.prompt.ends_with("<think>\n"), "{:?}", free.prompt);
    for forced in ["required", "get_weather"] {
        let p =
            prepare(&be, &msgs, Some(&tools), Some(forced), &params_with(None)).expect("prepare");
        assert!(matches!(p.plan, Plan::ForcedTool(_)), "{forced}");
        assert!(p.prompt.ends_with("<tool_call>\n"), "{forced}");
        let before_call = p
            .prompt
            .strip_suffix("<tool_call>\n")
            .expect("ends with the opener");
        assert!(
            before_call.ends_with("</think>\n\n"),
            "{forced}: {before_call:?}"
        );
    }
}

/// How `tools`, `tool_choice` and `response_format` combine (B137): a forced call wins and
/// primes the call opener; with tools callable (`auto` or unset) the JSON grammar also admits
/// calls, as OpenAI allows; `none` or no tools leaves JSON only. Every `response_format` plan
/// and every forced call renders with thinking off; free text keeps it. No model: a
/// template-only GGUF.
#[test]
fn response_format_and_tools_combine_as_openai_does() {
    let be = ScriptBackend::new(true, &[]);
    let msgs = user_hi();
    let tools = weather_tools();
    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let plan = |tools: Option<&serde_json::Value>, choice: Option<&str>| {
        prepare(&be, &msgs, tools, choice, &json).expect("prepare")
    };
    const NO_THINK: &str = "<think>\n\n</think>\n\n";

    for forced in ["required", "get_weather"] {
        let p = plan(Some(&tools), Some(forced));
        assert!(matches!(p.plan, Plan::ForcedTool(_)), "{forced}");
        assert!(
            p.prompt.ends_with(&format!("{NO_THINK}<tool_call>\n")),
            "{forced}: {:?}",
            p.prompt
        );
    }
    for choice in [None, Some("auto")] {
        let p = plan(Some(&tools), choice);
        assert!(
            matches!(p.plan, Plan::Json { calls: Some(_), .. }),
            "{choice:?}"
        );
        assert!(p.prompt.ends_with(NO_THINK), "{choice:?}: {:?}", p.prompt);
    }
    for (t, choice) in [(Some(&tools), Some("none")), (None, None)] {
        let p = plan(t, choice);
        assert!(
            matches!(p.plan, Plan::Json { calls: None, .. }),
            "{choice:?}"
        );
        assert!(p.prompt.ends_with(NO_THINK));
    }
    let free = prepare(&be, &msgs, Some(&tools), None, &params_with(None)).expect("prepare");
    assert!(matches!(&free.plan, Plan::Free { tools: Some(t) } if t.declares("get_weather")));
    assert!(
        !free.prompt.ends_with(NO_THINK),
        "thinking stays on: {:?}",
        free.prompt
    );

    // The count is the planned prompt's, against the backend's limit.
    let prepared = prepare_for_server(&be, &msgs, None, None, &json).expect("prepare");
    let want = be
        .renderer
        .count_tokens(&plan(None, None).prompt)
        .expect("tokenize");
    assert_eq!(prepared.prompt_tokens as usize, want);
    assert_eq!(prepared.context_length, Some(4095));
}

/// A request prepared for the server renders, builds its constraint and counts
/// its tokens once; generating from that preparation reaches for the renderer no more, and
/// generates the very prompt that was counted. Generation through the constrained reply path
/// still yields the reply as content.
#[test]
fn a_prepared_request_is_rendered_once() {
    let be = ScriptBackend::new(true, &["{\"a\"", ": 1}"]);
    let msgs = user_hi();
    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let prepared = prepare_for_server(&be, &msgs, None, None, &json).expect("prepare");
    let after_prepare = be.renders();
    assert!(after_prepare > 0);
    let state: Prepared = prepared.into_state().expect("our own state");
    let counted_prompt = state.prompt.clone();
    let mut content = String::new();
    let outcome = run_prepared(
        &be,
        state,
        &json,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |d| {
            if let infr_chat::Delta::Content(t) = d {
                content.push_str(&t);
            }
        },
    )
    .expect("generate");
    assert_eq!(be.renders(), after_prepare, "generation rendered again");
    assert_eq!(*be.prompts.lock().unwrap(), vec![counted_prompt]);
    assert_eq!(content, "{\"a\": 1}");
    assert_eq!(outcome.finish, infr_server::Finish::Stop);

    // Unprepared, `run_chat` prepares itself — once.
    let be = ScriptBackend::new(true, &["{}"]);
    run_chat(
        &be,
        &msgs,
        None,
        None,
        &json,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |_| {},
    )
    .expect("generate");
    let once = be.renders();
    let be2 = ScriptBackend::new(true, &[]);
    prepare(&be2, &msgs, None, None, &json).expect("prepare");
    assert_eq!(once, be2.renders(), "run_chat prepared more than once");
}

/// What cannot be honoured is a `400` naming the field at fault, before anything generates: a
/// schema the grammar engine rejects (the tools' fault when a tool's schema is), a malformed
/// tool, or a constraint on a backend that cannot apply one. A `oneOf` is no longer one of
/// them.
#[test]
fn an_unenforceable_request_is_a_param_error_naming_its_field() {
    let be = ScriptBackend::new(true, &[]);
    let plain = ScriptBackend::new(false, &[]);
    let msgs = user_hi();
    let param_of = |r: anyhow::Result<Prepared>| -> (&'static str, String) {
        let e = r.err().expect("must be refused");
        let p = e
            .downcast_ref::<infr_server::ParamError>()
            .unwrap_or_else(|| panic!("untyped: {e:#}"));
        (p.param, p.message.clone())
    };
    let schema = |v| params_with(Some(infr_server::ResponseFormat::JsonSchema(v)));
    let bad = schema(serde_json::json!({"if": {}}));
    let (param, msg) = param_of(prepare(&be, &msgs, None, None, &bad));
    assert_eq!(param, "response_format");
    assert!(msg.contains("if"), "{msg}");

    let json = params_with(Some(infr_server::ResponseFormat::JsonObject));
    let bad_tool = serde_json::json!([{"type": "function", "function": {
        "name": "f", "parameters": {"if": {}}
    }}]);
    assert_eq!(
        param_of(prepare(&be, &msgs, Some(&bad_tool), None, &json)).0,
        "tools"
    );
    assert_eq!(
        param_of(prepare(
            &be,
            &msgs,
            Some(&bad_tool),
            Some("required"),
            &params_with(None)
        ))
        .0,
        "tools"
    );
    let nameless = serde_json::json!([{"type": "function", "function": {}}]);
    assert_eq!(
        param_of(prepare(&be, &msgs, Some(&nameless), None, &json)).0,
        "tools"
    );
    let one_of = serde_json::json!([{"type": "function", "function": {
        "name": "f", "parameters": {"oneOf": [
            {"type": "object", "properties": {"a": {"type": "string"}}},
            {"type": "object", "properties": {"b": {"type": "integer"}}}
        ]}
    }}]);
    assert!(
        prepare(&be, &msgs, Some(&one_of), None, &json).is_ok(),
        "oneOf in a tool"
    );

    assert_eq!(
        param_of(prepare(&plain, &msgs, None, None, &json)).0,
        "response_format"
    );
    let tools = serde_json::json!([{"type": "function", "function": {"name": "f"}}]);
    assert_eq!(
        param_of(prepare(
            &plain,
            &msgs,
            Some(&tools),
            Some("required"),
            &params_with(None)
        ))
        .0,
        "tool_choice"
    );
    // A backend that cannot constrain is refused before any grammar is compiled: the bad
    // tool schema is never reached.
    assert_eq!(
        param_of(prepare(
            &plain,
            &msgs,
            Some(&bad_tool),
            Some("required"),
            &params_with(None)
        ))
        .0,
        "tool_choice"
    );
    assert_eq!(
        param_of(prepare(&plain, &msgs, None, None, &bad)).0,
        "response_format"
    );
    // Free text needs no constraint, so the same backend serves it.
    assert!(prepare(&plain, &msgs, None, None, &params_with(None)).is_ok());
}

/// A model that keeps `ChatModel`'s default `generate_constrained` fails a
/// constrained request with the typed `ConstraintUnsupported`, which serve answers as a `400`
/// naming the field that asked for the grammar — not a `500`.
#[test]
fn an_unsupported_constraint_from_the_backend_is_a_param_error() {
    for (field, want) in [
        ("response_format", "response_format"),
        ("tool_choice", "tool_choice"),
    ] {
        let e: anyhow::Error = infr_llama::grammar::ConstraintUnsupported.into();
        let mapped = unsupported_constraint(&e, want).expect("typed");
        let p = mapped
            .downcast_ref::<infr_server::ParamError>()
            .expect("a ParamError");
        assert_eq!(p.param, want, "{field}");
    }
    assert!(unsupported_constraint(&anyhow::anyhow!("other"), "tools").is_none());
}

/// A model whose session opens after the generator is built: `limit` is what it reports once
/// open, `0` before.
struct LateSession(Arc<std::sync::atomic::AtomicUsize>);

impl infr_llama::chat::ChatModel for LateSession {
    fn render(&self, _messages: &[(&str, &str)]) -> anyhow::Result<String> {
        Ok(String::new())
    }

    fn generate(
        &mut self,
        _prompt: &str,
        _max_new: usize,
        _req: Option<&infr_llama::sampling::RequestCtx>,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        Ok(Default::default())
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        match self.0.load(std::sync::atomic::Ordering::Relaxed) {
            0 => None,
            n => Some(n),
        }
    }
}

/// The serialised generator learns a session's size when a request is prepared, not only after
/// a generation: a session opened after construction bounds the very next request, and a
/// generation holding the model is never waited on.
#[test]
fn a_late_session_bounds_the_next_prepared_request() {
    let gguf = chat_only_gguf();
    let limit = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let generator = SeamGenerator {
        model: std::sync::Mutex::new(Box::new(LateSession(limit.clone()))),
        renderer: infr_llama::chat::OaiRenderer::open(gguf.path(), Arc::new(Config::default()))
            .expect("renderer"),
        watch: infr_llama::WeightWatch::open_model(gguf.path()).expect("watch"),
        backend: "cpu",
        vocab: 0,
        constrains: false,
        logprobs: false,
        max_prompt: 0.into(),
    };
    assert_eq!(GenBackend::max_prompt_tokens(&generator), None);
    limit.store(4095, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(GenBackend::max_prompt_tokens(&generator), Some(4095));
    // While a generation holds the model, the last value read stands.
    let held = generator.model.lock().unwrap();
    limit.store(10, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(GenBackend::max_prompt_tokens(&generator), Some(4095));
    drop(held);
}

/// A raw prompt that comes to no tokens (empty text, and a vocabulary that adds no BOS) is
/// the request's typed fault naming `prompt`, refused before the engine sees it.
#[test]
fn an_empty_raw_prompt_is_a_param_error_naming_prompt() {
    let be = ScriptBackend::new(false, &["x"]);
    let cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let err = run_completion(&be, "", &params_with(None), &cancel, &mut |_| {}, None)
        .expect_err("an empty prompt must be refused");
    assert_eq!(
        err.downcast_ref::<infr_server::ParamError>(),
        Some(&infr_server::ParamError::empty_prompt())
    );
    assert!(be.prompts.lock().unwrap().is_empty(), "never generated");
    // Any text at all is generated from.
    run_completion(&be, "a", &params_with(None), &cancel, &mut |_| {}, None).expect("generates");
}

// --- logprobs alignment -------------------------------------------------------------------

/// A serve backend whose decode is scripted token by token, as the seam decode loop runs:
/// each token's entry is queued on the request before its text, and the text arrives as the
/// detokenizer releases it — nothing for a special token the stream skips, or for the first
/// half of a character split across two tokens.
struct TokenScript {
    be: ScriptBackend,
    /// `(id, the token's own bytes, the text the stream releases once it is decoded)`.
    tokens: Vec<(u32, &'static [u8], &'static str)>,
    hidden: Vec<u32>,
}

impl TokenScript {
    fn new(tokens: &[(u32, &'static [u8], &'static str)], hidden: &[u32]) -> Self {
        Self {
            be: ScriptBackend::new(false, &[]),
            tokens: tokens.to_vec(),
            hidden: hidden.to_vec(),
        }
    }
}

impl GenBackend for TokenScript {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        self.be.renderer()
    }
    fn weights(&self) -> &infr_llama::WeightWatch {
        self.be.weights()
    }
    fn token_text(&self, id: u32) -> Option<(String, Vec<u8>)> {
        let (_, bytes, _) = self.tokens.iter().find(|t| t.0 == id)?;
        Some((String::from_utf8_lossy(bytes).into_owned(), bytes.to_vec()))
    }
    fn token_hidden(&self, id: u32) -> bool {
        self.hidden.contains(&id)
    }
    fn max_new_default(&self) -> usize {
        64
    }
    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        infr_llama::sampling::RequestCtx::new(sampling)
    }
    fn can_constrain(&self) -> bool {
        false
    }
    fn max_prompt_tokens(&self) -> Option<usize> {
        Some(4095)
    }
    fn generate(
        &self,
        _prompt: &str,
        _max_new: usize,
        _constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let mut n_gen = 0;
        for &(id, _, piece) in &self.tokens {
            n_gen += 1;
            req.push_logprob(infr_chat::TokenLogprob::unresolved(
                id,
                -(id as f32) / 100.0,
                Vec::new(),
            ));
            if !piece.is_empty() {
                on_piece(piece);
            }
            if req.aborted() {
                return Ok(infr_llama::GenStats {
                    n_gen,
                    ..Default::default()
                });
            }
        }
        Ok(infr_llama::GenStats {
            n_gen,
            natural_stop: true,
            ..Default::default()
        })
    }
}

fn logprob_params(stop: &[&str]) -> infr_server::GenParams {
    infr_server::GenParams {
        logprobs: true,
        stop: stop.iter().map(|s| s.to_string()).collect(),
        ..Default::default()
    }
}

/// One reply as a streaming client receives it: each text chunk with the entries the server
/// puts on it (those emitted since the previous chunk), and the entries left for the finish
/// chunk.
type Chunks = (
    Vec<(String, Vec<infr_chat::TokenLogprob>)>,
    Vec<infr_chat::TokenLogprob>,
);

/// `/v1/completions` on `be`: entries arrive through `on_logprob` ahead of the text they ride.
fn completion_chunks(be: &TokenScript, params: &infr_server::GenParams) -> Chunks {
    let pending = std::cell::RefCell::new(Vec::new());
    let mut chunks = Vec::new();
    run_completion(
        be,
        "a",
        params,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |text| chunks.push((text.to_owned(), pending.take())),
        Some(&mut |lp| pending.borrow_mut().push(lp)),
    )
    .expect("generate");
    (chunks, pending.take())
}

/// The chat route on `be`: entries arrive as `Delta::Logprob` ahead of the content they ride.
/// Only content chunks are kept; an entry riding anything else fails the test.
fn chat_chunks(be: &TokenScript, params: &infr_server::GenParams) -> Chunks {
    let mut pending = Vec::new();
    let mut chunks = Vec::new();
    run_chat(
        be,
        &user_hi(),
        None,
        None,
        params,
        &Arc::new(std::sync::atomic::AtomicBool::new(false)),
        &mut |d| match d {
            infr_chat::Delta::Logprob(lp) => pending.push(lp),
            infr_chat::Delta::Content(text) => chunks.push((text, std::mem::take(&mut pending))),
            other => assert!(pending.is_empty(), "{pending:?} rode {other:?}"),
        },
    )
    .expect("generate");
    (chunks, pending)
}

fn ids(chunks: &Chunks) -> Vec<u32> {
    chunks
        .0
        .iter()
        .flat_map(|c| &c.1)
        .chain(&chunks.1)
        .map(|lp| lp.token)
        .collect()
}

fn text(chunks: &Chunks) -> String {
    chunks.0.iter().map(|c| c.0.as_str()).collect()
}

/// Every chunk's entries spell exactly its text, byte for byte, and none is left over.
fn assert_aligned(route: &str, chunks: &Chunks) {
    for (text, lps) in &chunks.0 {
        let bytes: Vec<u8> = lps.iter().flat_map(|lp| lp.bytes.clone()).collect();
        assert_eq!(
            bytes,
            text.as_bytes(),
            "{route}: chunk {text:?} has {lps:?}"
        );
    }
    assert!(chunks.1.is_empty(), "{route}: left over {:?}", chunks.1);
}

/// A stop sequence spanning tokens: the reply ends before it, and so do the entries — the
/// stop's own tokens, and the one after it, report nothing. Both routes.
#[test]
fn logprobs_stop_with_the_text_at_a_stop_sequence() {
    let be = TokenScript::new(
        &[
            (1, b"The", "The"),
            (2, b" cat", " cat"),
            (3, b"EN", "EN"),
            (4, b"D", "D"),
            (5, b" x", " x"),
        ],
        &[],
    );
    let params = logprob_params(&["END"]);
    for (route, chunks) in [
        ("completions", completion_chunks(&be, &params)),
        ("chat", chat_chunks(&be, &params)),
    ] {
        assert_eq!(text(&chunks), "The cat", "{route}");
        assert_eq!(ids(&chunks), [1, 2], "{route}");
        assert_aligned(route, &chunks);
    }
}

/// A stop sequence that starts inside a token: the token's head is returned, so its entry is
/// too — the whole sampled token, as every entry is. Both routes.
#[test]
fn a_token_cut_by_a_stop_keeps_its_entry() {
    let be = TokenScript::new(
        &[
            (1, b"The", "The"),
            (2, b" ca", " ca"),
            (3, b"tEND", "tEND"),
            (4, b" x", " x"),
        ],
        &[],
    );
    let params = logprob_params(&["END"]);
    for (route, chunks) in [
        ("completions", completion_chunks(&be, &params)),
        ("chat", chat_chunks(&be, &params)),
    ] {
        assert_eq!(text(&chunks), "The cat", "{route}");
        assert_eq!(ids(&chunks), [1, 2, 3], "{route}");
        // The cut token's entry rides the chunk that ends with what it returned.
        let last = chunks.0.last().expect("a chunk");
        assert!(last.0.ends_with('t'), "{route}: {last:?}");
        assert_eq!(last.1.last().map(|lp| lp.text.as_str()), Some("tEND"));
        assert!(chunks.1.is_empty(), "{route}: left over {:?}", chunks.1);
    }
}

/// A special token the stream skips, in the middle of a reply, and a character split across
/// two tokens: the special token has no text in the reply and reports nothing, and every
/// entry after it still rides the chunk with its own text. Both routes.
#[test]
fn a_hidden_token_mid_reply_neither_stalls_nor_shifts_entries() {
    let be = TokenScript::new(
        &[
            (1, b"Hi", "Hi"),
            (2, b"<|im_start|>", ""),
            (3, b" there", " there"),
            (4, &[0xE4, 0xB8], ""),
            (5, &[0xAD], "\u{4E2D}"),
            (6, b"!", "!"),
        ],
        &[2],
    );
    let params = logprob_params(&[]);
    for (route, chunks) in [
        ("completions", completion_chunks(&be, &params)),
        ("chat", chat_chunks(&be, &params)),
    ] {
        assert_eq!(text(&chunks), "Hi there\u{4E2D}!", "{route}");
        assert_eq!(ids(&chunks), [1, 3, 4, 5, 6], "{route}");
        assert_aligned(route, &chunks);
    }
}

/// The renderer's hidden-token test reads the tokenizer's special flag: a control token is
/// left out of streamed text, a marker the stream keeps is not, and neither is plain text.
#[test]
fn control_tokens_are_hidden_and_markers_are_not() {
    let be = ScriptBackend::new(false, &[]);
    let r = &be.renderer;
    let id = |t: &str| {
        (0..1024)
            .find(|&i| r.decode_ids(&[i]).is_ok_and(|d| d == t))
            .unwrap_or_else(|| panic!("no token {t:?}"))
    };
    assert!(r.token_is_hidden(id("<|im_start|>")));
    assert!(!r.token_is_hidden(id("<think>")));
    assert!(!r.token_is_hidden(id("a")));
}

// --- /v1/completions on a real model ----------------------------------------------------

/// The served model these tests load when it is in the HF cache. With
/// `INFR_TEST_REQUIRE_MODELS` set a missing file fails the test instead of skipping it: a
/// skip passes, so a wrong cache path would otherwise report green without running anything.
fn cached_qwen3_0_6b() -> Option<PathBuf> {
    cached_model("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
}

/// [`cached_qwen3_0_6b`] for Gemma 3 1B, whose chat template raises on messages whose roles do
/// not alternate.
fn cached_gemma3_1b() -> Option<PathBuf> {
    cached_model("unsloth/gemma-3-1b-it-GGUF", "gemma-3-1b-it-Q4_K_M.gguf")
}

fn cached_model(repo: &str, file: &str) -> Option<PathBuf> {
    let found = infr_hub::Store::discover()
        .ok()
        .and_then(|s| s.snapshot_file(repo, file));
    assert!(
        found.is_some() || std::env::var_os("INFR_TEST_REQUIRE_MODELS").is_none(),
        "{repo}/{file} is not in the HF cache, and INFR_TEST_REQUIRE_MODELS requires it"
    );
    if found.is_none() {
        eprintln!("skip: {repo}/{file} not in the HF cache");
    }
    found
}

/// `gguf` served on the CPU backend, one slot, on a free local port, once it accepts
/// connections: the port and the server's task (abort it when done).
async fn serve_on_cpu(
    gguf: &Path,
    cfg: &Arc<Config>,
) -> (u16, tokio::task::JoinHandle<anyhow::Result<()>>) {
    let served = build_chat_model(gguf, None, false, cfg).expect("load");
    let generator: Arc<dyn infr_server::ChatGenerator> =
        Arc::new(SeamGenerator::new(gguf, None, served, "cpu", cfg.clone()).expect("generator"));
    let port = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|l| l.local_addr())
        .expect("a free port")
        .port();
    let addr: std::net::SocketAddr = ([127, 0, 0, 1], port).into();
    let server = tokio::spawn(infr_server::serve(
        generator,
        "qwen3".into(),
        addr,
        1,
        cfg.clone(),
    ));
    let mut ready = false;
    for _ in 0..200 {
        if tokio::net::TcpStream::connect(addr).await.is_ok() {
            ready = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }
    assert!(ready, "the server never accepted a connection");
    (port, server)
}

/// One HTTP/1.1 request to `port`, read to the end; the status and the body.
async fn http_post(port: u16, path: &str, body: &str) -> (u16, String) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let mut conn = tokio::net::TcpStream::connect(("127.0.0.1", port))
        .await
        .expect("connect");
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    conn.write_all(req.as_bytes()).await.expect("write");
    let mut raw = String::new();
    conn.read_to_string(&mut raw).await.expect("read");
    let (head, body) = raw.split_once("\r\n\r\n").expect("an HTTP response");
    let status = head
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .expect("a status line");
    (status, body.to_string())
}

/// A chat template's `raise_exception` is the request's fault, not the server's: Gemma 3's
/// template raises on roles that do not alternate, and the server answers `400`
/// `invalid_request_error` naming `messages` with the template's own message, streamed or not.
#[tokio::test(flavor = "multi_thread")]
async fn a_template_raise_answers_400_on_a_real_model() {
    let Some(gguf) = cached_gemma3_1b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    for stream in [false, true] {
        let body = serde_json::json!({
            "model": "gemma3",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "user", "content": "hello again"},
            ],
            "max_tokens": 4,
            "stream": stream,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
        assert_eq!(status, 400, "stream={stream}: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        assert_eq!(v["error"]["type"], "invalid_request_error", "{out}");
        assert_eq!(v["error"]["param"], "messages", "{out}");
        assert!(
            v["error"]["message"]
                .as_str()
                .is_some_and(|m| m.contains("roles must alternate")),
            "{out}"
        );
    }
    server.abort();
}

/// `/v1/completions` served by the real serve adapter on the CPU reference backend continues a
/// prompt exactly as the engine does when given the same prompt directly (greedy, so the two
/// must agree token for token), counts the whole prompt and the reply in `usage`, and reports
/// a reply cut by `max_tokens` as `length`.
#[tokio::test(flavor = "multi_thread")]
async fn completions_route_matches_the_engine_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    const MAX_TOKENS: usize = 8;
    let prompt = "The capital of France is";
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let renderer = infr_llama::chat::OaiRenderer::open_with_tokenizer(&gguf, None, cfg.clone())
        .expect("renderer");
    let seen = renderer.with_bos(prompt);

    // The engine directly, on its own instance so no KV state is shared with the server's.
    let mut direct = build_chat_model(&gguf, None, false, &cfg).expect("load");
    let req = infr_llama::sampling::RequestCtx::new(infr_llama::sampling::RequestSampling {
        temp: Some(0.0),
        ..Default::default()
    });
    let mut expected = String::new();
    let stats = direct
        .generate(&seen, MAX_TOKENS, Some(&req), &mut |p| expected.push_str(p))
        .expect("direct generation");
    drop(direct);
    assert!(
        stats.n_gen == MAX_TOKENS && !stats.natural_stop,
        "the prompt must run to the budget for the `length` check: {stats:?}"
    );

    let (port, server) = serve_on_cpu(&gguf, &cfg).await;

    let body = serde_json::json!({
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
    })
    .to_string();
    let (status, out) = http_post(port, "/v1/completions", &body).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
    assert_eq!(v["object"], "text_completion");
    assert_eq!(v["choices"][0]["text"], expected.as_str());
    assert_eq!(v["choices"][0]["finish_reason"], "length");
    let prompt_tokens = renderer.count_tokens(&seen).expect("count");
    assert_eq!(prompt_tokens, stats.n_prompt + stats.n_cached);
    assert_eq!(v["usage"]["prompt_tokens"], prompt_tokens);
    assert_eq!(v["usage"]["completion_tokens"], MAX_TOKENS);
    assert_eq!(v["usage"]["total_tokens"], prompt_tokens + MAX_TOKENS);
}

/// A reply cut off inside a multi-byte character returns its bytes as U+FFFD when it is not
/// streamed, as llama.cpp's server does, and a streamed one drops them: Qwen3-0.6B on CPU, one
/// greedy token forced by `logit_bias` to id 160, `ä` in the byte-level alphabet, the single
/// byte `E4` that never completes.
#[tokio::test(flavor = "multi_thread")]
async fn a_reply_ending_mid_character_is_flushed_only_when_not_streamed_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    let mut texts = Vec::new();
    for stream in [false, true] {
        let body = serde_json::json!({
            "prompt": "The capital of France is",
            "max_tokens": 1,
            "temperature": 0,
            "logit_bias": {"160": 100},
            "stream": stream,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/completions", &body).await;
        assert_eq!(status, 200, "stream={stream}: {out}");
        let text = if stream {
            // Every chunk's text, in order; a frame without one adds nothing.
            out.lines()
                .filter_map(|l| l.strip_prefix("data: "))
                .filter_map(|d| serde_json::from_str::<serde_json::Value>(d).ok())
                .filter_map(|v| v["choices"][0]["text"].as_str().map(str::to_owned))
                .collect::<String>()
        } else {
            let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
            assert_eq!(v["usage"]["completion_tokens"], 1, "{out}");
            v["choices"][0]["text"].as_str().expect("text").to_owned()
        };
        texts.push(text);
    }
    server.abort();
    assert_eq!(texts, ["\u{FFFD}", ""]);
}

/// A JSON answer with a `name` field is an answer on a real model, with tools offered: Qwen3-0.6B
/// (CPU, greedy, thinking off through config, since the server has no per-request toggle) asked
/// to reply with exactly `{"name": "Alice", "age": 30}` while `get_weather` is the only tool.
/// The reply comes back as content, never as a call to a tool named `Alice`.
#[tokio::test(flavor = "multi_thread")]
async fn a_json_answer_with_a_name_field_is_content_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[
            ("INFR_DEV", "cpu"),
            ("INFR_CTX", "512"),
            ("INFR_NO_THINK", "1"),
        ],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    let body = serde_json::json!({
        "model": "qwen3",
        "messages": [{
            "role": "user",
            "content": "Reply with exactly this JSON and nothing else: {\"name\": \"Alice\", \"age\": 30}",
        }],
        "tools": weather_tools(),
        "temperature": 0,
        "max_tokens": 40,
    })
    .to_string();
    let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
    server.abort();
    assert_eq!(status, 200, "{out}");
    let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
    let choice = &v["choices"][0];
    assert!(choice["message"]["tool_calls"].is_null(), "{out}");
    assert_eq!(choice["finish_reason"], "stop", "{out}");
    let content = choice["message"]["content"].as_str().expect("content");
    let answer: serde_json::Value = serde_json::from_str(content.trim())
        .unwrap_or_else(|e| panic!("the reply is not the JSON asked for ({e}): {content:?}"));
    assert_eq!(answer["name"], "Alice", "{content:?}");
}

/// A forced tool call cut by `max_tokens` is a `200` with `finish_reason: "length"` and no
/// `tool_calls` on a real model, streamed or not, not a `500`: Qwen3-0.6B on CPU,
/// `tool_choice: "required"`, four tokens, greedy.
#[tokio::test(flavor = "multi_thread")]
async fn a_forced_tool_call_cut_by_max_tokens_is_length_on_a_real_model() {
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let (port, server) = serve_on_cpu(&gguf, &cfg).await;
    for stream in [false, true] {
        let body = serde_json::json!({
            "model": "qwen3",
            "messages": [{"role": "user", "content": "What is the weather in Oslo?"}],
            "tools": weather_tools(),
            "tool_choice": "required",
            "temperature": 0,
            "max_tokens": 4,
            "stream": stream,
        })
        .to_string();
        let (status, out) = http_post(port, "/v1/chat/completions", &body).await;
        assert_eq!(status, 200, "stream={stream}: {out}");
        if stream {
            assert!(!out.contains("tool_calls"), "{out}");
            assert!(out.contains(r#""finish_reason":"length""#), "{out}");
            assert!(!out.contains("server_error"), "{out}");
        } else {
            let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
            let choice = &v["choices"][0];
            assert_eq!(choice["finish_reason"], "length", "{out}");
            assert!(choice["message"]["tool_calls"].is_null(), "{out}");
        }
    }
    server.abort();
}

/// `logprobs` on `/v1/completions`, served by the real serve adapter on the CPU backend, are the
/// model's: the first reply token's entry equals the log-softmax of the engine's own logits row
/// for that step (within [`LOGPROB_BOUND`]), the alternatives are that row's most likely
/// tokens, and none of it moves with `temperature` — the numbers are taken before it. The
/// entries' bytes spell the returned text, and `logprobs: 0` returns entries with no
/// alternatives.
#[tokio::test(flavor = "multi_thread")]
async fn completions_logprobs_are_the_models_on_a_real_model() {
    /// How far a reported log probability may sit from the reference's: the report is a
    /// binary32 value with a binary64 normalizer, the reference a binary64 log-softmax of
    /// the same row.
    const LOGPROB_BOUND: f64 = 1e-5;
    const MAX_TOKENS: usize = 6;
    const TOP: usize = 5;
    let Some(gguf) = cached_qwen3_0_6b() else {
        return;
    };
    let prompt = "The capital of France is";
    let cfg = Arc::new(resolve_cfg(
        &[("INFR_DEV", "cpu"), ("INFR_CTX", "512")],
        PartialConfig::default(),
        &[],
    ));
    let renderer = infr_llama::chat::OaiRenderer::open_with_tokenizer(&gguf, None, cfg.clone())
        .expect("renderer");

    // The reference: the engine's logits row for the first reply token, on its own instance.
    let direct = build_chat_model(&gguf, None, false, &cfg).expect("load");
    let ids = direct
        .render_model()
        .encode(&renderer.with_bos(prompt))
        .expect("encode");
    let row = direct
        .render_model()
        .prefill_logits_cpu(&ids)
        .expect("logits");
    drop(direct);
    let max = row
        .iter()
        .fold(f64::NEG_INFINITY, |m, &l| m.max(f64::from(l)));
    let lse = max
        + row
            .iter()
            .map(|&l| (f64::from(l) - max).exp())
            .sum::<f64>()
            .ln();
    let reference = |id: u64| f64::from(row[id as usize]) - lse;
    let greedy = (0..row.len())
        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
        .expect("a row") as u64;

    let (port, server) = serve_on_cpu(&gguf, &cfg).await;

    let complete = |body: serde_json::Value| async move {
        let (status, out) = http_post(port, "/v1/completions", &body.to_string()).await;
        assert_eq!(status, 200, "{body}: {out}");
        let v: serde_json::Value = serde_json::from_str(&out).expect("a JSON body");
        let text = v["choices"][0]["text"].as_str().expect("text").to_owned();
        let entries = v["choices"][0]["logprobs"]["content"]
            .as_array()
            .expect("logprobs.content")
            .clone();
        let finish = v["choices"][0]["finish_reason"]
            .as_str()
            .expect("finish_reason")
            .to_owned();
        (text, entries, finish)
    };
    let num = |e: &serde_json::Value| e["logprob"].as_f64().expect("a numeric logprob");
    // The entries cover the returned text byte for byte, one per generated token: all of
    // the budget unless the model ended the reply. Bytes rather than each token's text, since
    // a sampled character may be split across two tokens.
    let covers = |at: &str, text: &str, entries: &[serde_json::Value], finish: &str| {
        match finish {
            "length" => assert_eq!(entries.len(), MAX_TOKENS, "{at}"),
            "stop" => assert!((1..=MAX_TOKENS).contains(&entries.len()), "{at}"),
            other => panic!("{at}: finish_reason {other}"),
        }
        let bytes: Vec<u8> = entries
            .iter()
            .flat_map(|e| e["bytes"].as_array().expect("bytes").clone())
            .map(|b| b.as_u64().expect("a byte") as u8)
            .collect();
        assert_eq!(bytes, text.as_bytes(), "{at}");
    };

    let mut first: Option<serde_json::Value> = None;
    for temperature in [0.0, 0.1, 1.5] {
        let (text, entries, finish) = complete(serde_json::json!({
            "prompt": prompt,
            "max_tokens": MAX_TOKENS,
            "temperature": temperature,
            "seed": 7,
            "logprobs": true,
            "top_logprobs": TOP,
        }))
        .await;
        let at = format!("temperature {temperature}");
        covers(&at, &text, &entries, &finish);
        for e in &entries {
            let top = e["top_logprobs"].as_array().expect("top_logprobs");
            assert_eq!(top.len(), TOP, "{at}");
            for lp in std::iter::once(num(e)).chain(top.iter().map(num)) {
                assert!(lp.is_finite() && lp <= 0.0, "{at}: {e}");
            }
            assert!(
                top.windows(2).all(|w| num(&w[0]) >= num(&w[1])),
                "{at}: not descending: {e}"
            );
            if num(e) > num(&top[TOP - 1]) {
                assert!(
                    top.iter().any(|a| a["id"] == e["id"]),
                    "{at}: the chosen token is in the top {TOP} but not listed: {e}"
                );
            }
        }

        // The first reply token: its alternatives, and its own value when it is the same
        // token, are the reference row's and do not move with temperature.
        let e = &entries[0];
        let id = e["id"].as_u64().expect("an id");
        assert!(
            (num(e) - reference(id)).abs() <= LOGPROB_BOUND,
            "{at}: token {id} reported {} against {}",
            num(e),
            reference(id)
        );
        for a in e["top_logprobs"].as_array().expect("top") {
            let aid = a["id"].as_u64().expect("an id");
            assert!(
                (num(a) - reference(aid)).abs() <= LOGPROB_BOUND,
                "{at}: alternative {aid} reported {} against {}",
                num(a),
                reference(aid)
            );
        }
        assert_eq!(e["top_logprobs"][0]["id"], greedy, "{at}");
        match &first {
            None => {
                assert_eq!(id, greedy, "temperature 0 is greedy");
                first = Some(e.clone());
            }
            Some(f) => {
                assert_eq!(e["top_logprobs"], f["top_logprobs"], "{at}");
                if e["id"] == f["id"] {
                    assert_eq!(e["logprob"], f["logprob"], "{at}");
                }
            }
        }
    }

    // The legacy count `0`: the chosen tokens' entries, with no alternatives.
    let (text, entries, finish) = complete(serde_json::json!({
        "prompt": prompt,
        "max_tokens": MAX_TOKENS,
        "temperature": 0,
        "logprobs": 0,
    }))
    .await;
    server.abort();
    covers("logprobs 0", &text, &entries, &finish);
    let first = first.expect("the greedy run");
    assert_eq!(entries[0]["logprob"], first["logprob"]);
    for e in &entries {
        assert_eq!(e["top_logprobs"], serde_json::json!([]), "{e}");
    }
}

fn sample_tuning_report() -> infr_vulkan::tuning::TuningReport {
    infr_vulkan::tuning::TuningReport {
        device: infr_vulkan::tuning::DeviceFacts {
            name: "Test GPU".to_string(),
            vendor_id: 0x1002,
            device_id: 0x744c,
            driver: Some("MESA_RADV".to_string()),
            driver_version: 0x010203,
            arch: "AmdRdna3",
            integrated: false,
            compute_units: 96,
            subgroup_min: 32,
            subgroup_max: 64,
            wave64: false,
            max_shared_memory: 65536,
            matrix_units: true,
            dot_accelerated: true,
        },
        rows: vec![],
        params: vec![],
        rows_off: false,
    }
}

/// `infr tune show` inserts a `memory:` line immediately after `device:` (aligned with the
/// 9-column header) for unlimited, capped, and non-binding limits, as well as `!live` and
/// `uma` snapshots.
#[test]
fn tune_show_formats_memory_line_for_all_limit_states() {
    const GIB: u64 = 1 << 30;
    let report = sample_tuning_report();

    let unlimited = infr_vulkan::VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let text = format_tune_show(&report, &unlimited);
    let lines: Vec<&str> = text.lines().collect();
    assert!(lines[0].starts_with("device:  "), "{lines:?}");
    assert_eq!(lines[1], "memory:  20.00 GiB available / 24.00 GiB total");
    assert!(lines[2].starts_with("match:   "), "{lines:?}");

    let capped = infr_vulkan::VramInfo {
        total: 6 * GIB,
        available: 2 * GIB,
        live: true,
        uma: false,
        limited_from: Some(24 * GIB),
        configured_limit: Some(6 * GIB),
        ..Default::default()
    };
    let text = format_tune_show(&report, &capped);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  2.00 GiB available / 6.00 GiB total (limit 6.00 GiB, capping 24.00 GiB device)"
    );

    let non_binding = infr_vulkan::VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        limited_from: None,
        configured_limit: Some(32 * GIB),
        ..Default::default()
    };
    let text = format_tune_show(&report, &non_binding);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  20.00 GiB available / 24.00 GiB total (limit 32.00 GiB >= 24.00 GiB device, no effect)"
    );

    let static_uma_capped = infr_vulkan::VramInfo {
        total: 8 * GIB,
        available: 8 * GIB,
        live: false,
        uma: true,
        limited_from: Some(32 * GIB),
        configured_limit: Some(8 * GIB),
        ..Default::default()
    };
    let text = format_tune_show(&report, &static_uma_capped);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  8.00 GiB available / 8.00 GiB total (static, unified; limit 8.00 GiB, capping 32.00 GiB device)"
    );

    let static_only = infr_vulkan::VramInfo {
        total: 16 * GIB,
        available: 16 * GIB,
        live: false,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let text = format_tune_show(&report, &static_only);
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(
        lines[1],
        "memory:  16.00 GiB available / 16.00 GiB total (static)"
    );
}

/// `infr tune show --json` carries a `"memory"` object with the exact same fields as
/// `GET /status`'s `DeviceMemory`.
#[test]
fn tune_json_reports_memory_for_all_limit_states() {
    const GIB: u64 = 1 << 30;
    let report = sample_tuning_report();

    let unlimited = infr_vulkan::VramInfo {
        total: 24 * GIB,
        available: 20 * GIB,
        live: true,
        uma: false,
        limited_from: None,
        ..Default::default()
    };
    let j = tune_json(&report, &unlimited);
    assert_eq!(
        j["memory"],
        serde_json::json!({
            "total_bytes": 24 * GIB,
            "available_bytes": 20 * GIB,
            "device_total_bytes": 24 * GIB,
            "limit_bytes": serde_json::Value::Null,
            "live": true,
            "unified": false,
        })
    );

    let capped = infr_vulkan::VramInfo {
        total: 6 * GIB,
        available: 2 * GIB,
        live: true,
        uma: false,
        limited_from: Some(24 * GIB),
        configured_limit: Some(6 * GIB),
        ..Default::default()
    };
    let j = tune_json(&report, &capped);
    assert_eq!(
        j["memory"],
        serde_json::json!({
            "total_bytes": 6 * GIB,
            "available_bytes": 2 * GIB,
            "device_total_bytes": 24 * GIB,
            "limit_bytes": 6 * GIB,
            "live": true,
            "unified": false,
        })
    );

    let non_binding = infr_vulkan::VramInfo {
        total: 16 * GIB,
        available: 16 * GIB,
        live: false,
        uma: true,
        limited_from: None,
        configured_limit: Some(32 * GIB),
        ..Default::default()
    };
    let j = tune_json(&report, &non_binding);
    assert_eq!(
        j["memory"],
        serde_json::json!({
            "total_bytes": 16 * GIB,
            "available_bytes": 16 * GIB,
            "device_total_bytes": 16 * GIB,
            "limit_bytes": 32 * GIB,
            "live": false,
            "unified": true,
        })
    );
}

struct ScratchDir(std::path::PathBuf);

impl ScratchDir {
    fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("infr-cli-{tag}-{}-{seq}", std::process::id()));
        infr_plat::test_support::retry_denied(|| std::fs::create_dir_all(&dir))
            .expect("create temp dir");
        Self(dir)
    }
}

impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `model_id_of` keeps `file_stem()` for GGUF files, decodes `org/repo` for Hub refs and
/// cached HF snapshots, preserves dots in local HF model directories (`.6B`), and
/// canonicalises `.`/`..` paths.
#[test]
fn model_id_of_handles_gguf_hf_snapshots_and_local_dirs() {
    let root = ScratchDir::new("model-id");

    // 1. GGUF file -> file_stem().
    let gguf = root.0.join("Qwen3-0.6B-Q4_K_M.gguf");
    std::fs::write(&gguf, b"").expect("write dummy gguf");
    assert_eq!(
        model_id_of(gguf.to_str().unwrap(), &gguf),
        "Qwen3-0.6B-Q4_K_M"
    );
    assert_eq!(
        model_id_of("Qwen/Qwen3-0.6B:Q4_K_M", &gguf),
        "Qwen3-0.6B-Q4_K_M"
    );

    // 2. Cached HF snapshot dir: via repo ref (with or without hf:/quant/@VulkanN) and via
    //    direct snapshot path.
    let snap = root
        .0
        .join("models--Qwen--Qwen3-0.6B")
        .join("snapshots")
        .join("0123456789abcdef0123456789abcdef01234567");
    std::fs::create_dir_all(&snap).expect("create snapshot dir");
    assert_eq!(model_id_of("Qwen/Qwen3-0.6B", &snap), "Qwen/Qwen3-0.6B");
    assert_eq!(
        model_id_of("hf:Qwen/Qwen3-0.6B:3.0bpw", &snap),
        "Qwen/Qwen3-0.6B"
    );
    let (multi_ref, multi_dev) =
        parse_model_spec("Qwen/Qwen3-0.6B@Vulkan0").expect("parse multi spec");
    assert_eq!(multi_dev, Some(0));
    assert_eq!(model_id_of(multi_ref, &snap), "Qwen/Qwen3-0.6B");
    assert_eq!(
        model_id_of(snap.to_str().unwrap(), &snap),
        "Qwen/Qwen3-0.6B"
    );

    // 2b. Snapshot repo name containing `--` splits only on the first `--` (org/foo--bar).
    let snap_dashes = root
        .0
        .join("models--org--foo--bar")
        .join("snapshots")
        .join("fedcba9876543210fedcba9876543210fedcba98");
    std::fs::create_dir_all(&snap_dashes).expect("create dashed snapshot dir");
    assert_eq!(
        model_id_of(snap_dashes.to_str().unwrap(), &snap_dashes),
        "org/foo--bar"
    );

    // 2c. Snapshot reached through `sub/..` (where lexical `hf_snapshot_repo_id` misses and
    //     canonicalisation recovers the snapshot path).
    let snap_sub = snap.join("sub");
    std::fs::create_dir_all(&snap_sub).expect("create snapshot child dir");
    let snap_dot_dot = snap_sub.join("..");
    assert_eq!(
        model_id_of(snap_dot_dot.to_str().unwrap(), &snap_dot_dot),
        "Qwen/Qwen3-0.6B"
    );

    // 3. Local model directory with a dot in its name -> file_name(), never file_stem().
    let local = root.0.join("Qwen3-0.6B");
    std::fs::create_dir_all(&local).expect("create local model dir");
    assert_eq!(model_id_of(local.to_str().unwrap(), &local), "Qwen3-0.6B");

    // 4. Relative `.` and `..` directory paths resolve to their canonical directory name.
    let child = local.join("sub");
    std::fs::create_dir_all(&child).expect("create child dir");
    let dot_dot = child.join("..");
    assert_eq!(
        model_id_of(dot_dot.to_str().unwrap(), &dot_dot),
        "Qwen3-0.6B"
    );

    let expected_cwd_name = std::fs::canonicalize(".")
        .expect("canonicalize cwd")
        .file_name()
        .and_then(|s| s.to_str())
        .expect("cwd file name")
        .to_string();
    assert_eq!(
        model_id_of(".", std::path::Path::new(".")),
        expected_cwd_name
    );
}

/// Each model hosted by `infr multi` resolves its own `generation_config.json` defaults from
/// the shared base `Config` and `PartialConfig`, while explicit user overrides win for both.
#[test]
fn per_model_sampling_defaults_stay_independent_across_models() {
    let root = ScratchDir::new("multi-sampling");
    let dir_a = root.0.join("model-a");
    let dir_b = root.0.join("model-b");
    std::fs::create_dir_all(&dir_a).expect("dir a");
    std::fs::create_dir_all(&dir_b).expect("dir b");
    std::fs::write(
        dir_a.join("generation_config.json"),
        r#"{"temperature": 0.2, "top_k": 10, "top_p": 0.8}"#,
    )
    .expect("write config a");
    std::fs::write(
        dir_b.join("generation_config.json"),
        r#"{"temperature": 0.9, "top_k": 50, "top_p": 0.99}"#,
    )
    .expect("write config b");

    let base = Arc::new(Config::default());
    let empty = PartialConfig::default();
    let cfg_a = apply_model_sampling_defaults(&base, &empty, &dir_a);
    let cfg_b = apply_model_sampling_defaults(&base, &empty, &dir_b);

    assert_eq!(cfg_a.sampling.temp, 0.2);
    assert_eq!(cfg_a.sampling.top_k, 10);
    assert_eq!(cfg_a.sampling.top_p, 0.8);

    assert_eq!(cfg_b.sampling.temp, 0.9);
    assert_eq!(cfg_b.sampling.top_k, 50);
    assert_eq!(cfg_b.sampling.top_p, 0.99);

    // User-specified `--temp` overrides both models while unspecified knobs remain per-model.
    let mut user_cfg = Config::default();
    user_cfg.sampling.temp = 0.5;
    let user_cfg = Arc::new(user_cfg);
    let mut user_spec = PartialConfig::default();
    user_spec.sampling.temp = Some(0.5);

    let cfg_a = apply_model_sampling_defaults(&user_cfg, &user_spec, &dir_a);
    let cfg_b = apply_model_sampling_defaults(&user_cfg, &user_spec, &dir_b);
    assert_eq!(cfg_a.sampling.temp, 0.5);
    assert_eq!(cfg_a.sampling.top_k, 10);
    assert_eq!(cfg_b.sampling.temp, 0.5);
    assert_eq!(cfg_b.sampling.top_k, 50);
}

/// `ensure_vulkan_backend` (and `tune_backend`) accepts the default or an explicit Vulkan
/// device and refuses `cpu`, `metal`, and invalid `device.dev` values.
#[test]
fn ensure_vulkan_backend_refuses_non_vulkan_and_invalid_devices() {
    let mut cfg = Config::default();
    assert!(ensure_vulkan_backend(&cfg).is_ok());

    cfg.device.dev = Some("Vulkan0".into());
    assert!(ensure_vulkan_backend(&cfg).is_ok());

    for bad in ["cpu", "CPU", "metal", "Metal"] {
        cfg.device.dev = Some(bad.into());
        let err = ensure_vulkan_backend(&cfg).unwrap_err();
        assert!(
            err.to_string().contains("Vulkan"),
            "expected Vulkan error for `{bad}`, got: {err}"
        );
        assert!(
            tune_backend(&Arc::new(cfg.clone())).is_err(),
            "tune_backend must refuse `{bad}` before opening Vulkan"
        );
    }

    cfg.device.dev = Some("opencl0".into());
    assert!(ensure_vulkan_backend(&cfg).is_err());
    assert!(tune_backend(&Arc::new(cfg)).is_err());
}
