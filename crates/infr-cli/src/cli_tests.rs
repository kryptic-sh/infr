use super::*;
use crate::tests::{device_opts, resolve_cfg};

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
        min_p: Some(0.05),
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
    assert!(flags.is_path_set("sampling.min_p"));
    let cfg = resolve_cfg(
        &[
            ("INFR_TEMP", "0.6"),
            ("INFR_TOP_K", "20"),
            ("INFR_MIN_P", "0.2"),
        ],
        flags,
        &[],
    );
    assert_eq!(cfg.sampling.temp, 0.0);
    assert_eq!(cfg.sampling.top_k, 40);
    assert!((cfg.sampling.top_p - 0.8).abs() < 1e-6);
    assert!((cfg.sampling.min_p - 0.05).abs() < 1e-6);
    assert_eq!(cfg.sampling.seed, Some(7));
    assert_eq!(cfg.sampling.max_new, 64);

    // `--no-think` / `--think` set `sampling.think` either way.
    let mut flags = PartialConfig::default();
    SamplingOpts {
        no_think: true,
        ..no_sampling_opts()
    }
    .overrides(&mut flags);
    assert!(!resolve_cfg(&[], flags, &[]).sampling.think);
    let mut flags = PartialConfig::default();
    SamplingOpts {
        think: true,
        ..no_sampling_opts()
    }
    .overrides(&mut flags);
    assert!(
        resolve_cfg(&[("INFR_THINK", "0")], flags, &[])
            .sampling
            .think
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
        chat_template_file: None,
        device: device_opts(None),
        sampling: no_sampling_opts(),
        spec: SpecOpts {
            draft: None,
            spec_k: None,
            spec_ngram: false,
        },
        rope: no_rope_opts(),
    })
    .unwrap();
    assert!(!layer.is_path_set("sampling.ignore_eos"));
}

/// `infr bench`'s MTP arm is opt-in: `--mtp` is off at its clap default, and turns on when asked.
#[test]
fn bench_mtp_flag_is_off_by_default_and_parses_on() {
    let default = Cli::try_parse_from(["infr", "bench", "m"]).expect("parses `infr bench`");
    assert!(matches!(default.cmd, Some(Cmd::Bench { mtp: false, .. })));
    let on = Cli::try_parse_from(["infr", "bench", "m", "--mtp"]).expect("parses `--mtp`");
    assert!(matches!(on.cmd, Some(Cmd::Bench { mtp: true, .. })));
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
        n_prompt: None,
        n_gen: None,
        depth: None,
        pg: None,
        reps: 3,
        ngl: 999,
        json: false,
        workload: None,
        rep_pause_ms: 0.0,
        mtp: false,
        device: device_opts(None),
        rope: no_rope_opts(),
    }
}

fn no_rope_opts() -> RopeOpts {
    RopeOpts {
        rope_scaling: None,
        rope_scale: None,
        yarn_orig_ctx: None,
    }
}

fn no_sampling_opts() -> SamplingOpts {
    SamplingOpts {
        temp: None,
        top_k: None,
        top_p: None,
        min_p: None,
        seed: None,
        max_new: None,
        no_think: false,
        think: false,
    }
}

#[test]
fn min_p_flag_reaches_config_beats_env_and_set_and_validates_range() {
    for argv in [
        vec!["infr", "run", "m", "--min-p", "0.08"],
        vec!["infr", "serve", "m", "--min-p", "0.08"],
        vec!["infr", "launch", "claude", "m", "--min-p", "0.08"],
    ] {
        let cli = Cli::try_parse_from(&argv).expect("--min-p flag parses");
        let flags = cli_flag_layer(&cli.cmd.expect("subcommand")).unwrap();
        assert!(flags.is_path_set("sampling.min_p"));
        let cfg = resolve_cfg(&[("INFR_MIN_P", "0.2")], flags, &["sampling.min_p=0.3"]);
        assert!((cfg.sampling.min_p - 0.08).abs() < 1e-6, "{argv:?}");
    }

    for bad in ["1.5", "-0.1", "NaN"] {
        let cli = Cli::try_parse_from(["infr", "run", "m", &format!("--min-p={bad}")])
            .expect("clap parses numeric token");
        let flags = cli_flag_layer(&cli.cmd.expect("subcommand")).unwrap();
        let cli_layer = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
            flags,
            ..Default::default()
        })
        .unwrap();
        let err = Config::resolve(&[cli_layer]).unwrap_err().to_string();
        assert!(err.contains("sampling.min_p"), "{bad}: {err}");
    }
}

#[test]
fn diffusion_visual_takes_one_or_force_and_refuses_another_word() {
    let parse = |value: &str| {
        Cli::try_parse_from(["infr", "run", "m", &format!("--diffusion-visual={value}")])
    };
    for value in ["", "1", "force"] {
        assert!(parse(value).is_ok(), "{value:?}");
    }
    for value in ["0", "true", "yes", "Force"] {
        let err = parse(value).err().expect("refused").to_string();
        assert!(err.contains("expected `1` or `force`"), "{value:?}: {err}");
    }
}

#[test]
fn spec_flags_reach_config_on_run_and_serve_and_beat_env_and_set() {
    for argv in [
        vec!["infr", "run", "m", "--draft", "small.gguf", "--spec-k", "4"],
        vec![
            "infr",
            "serve",
            "m",
            "--draft",
            "small.gguf",
            "--spec-k",
            "4",
        ],
        vec![
            "infr",
            "launch",
            "claude",
            "m",
            "--draft",
            "small.gguf",
            "--spec-k",
            "4",
        ],
    ] {
        let cli = Cli::try_parse_from(&argv).expect("spec flags parse");
        let cmd = cli.cmd.expect("subcommand");
        let flags = cli_flag_layer(&cmd).unwrap();
        assert!(flags.is_path_set("spec.draft"));
        assert!(flags.is_path_set("spec.k"));
        let cfg = resolve_cfg(
            &[("INFR_SPEC_DRAFT", "env.gguf"), ("INFR_SPEC_K", "9")],
            flags,
            &["spec.draft=set.gguf", "spec.k=12"],
        );
        assert_eq!(cfg.spec.draft.as_deref(), Some(Path::new("small.gguf")));
        assert_eq!(cfg.spec.k, 4);
    }
}

#[test]
fn spec_ngram_flag_reaches_config_and_beats_env_and_set_and_refuses_draft() {
    for argv in [
        vec!["infr", "run", "m", "--spec-ngram", "--spec-k", "5"],
        vec!["infr", "serve", "m", "--spec-ngram", "--spec-k", "5"],
        vec![
            "infr",
            "launch",
            "claude",
            "m",
            "--spec-ngram",
            "--spec-k",
            "5",
        ],
    ] {
        let cli = Cli::try_parse_from(&argv).expect("spec-ngram flags parse");
        let cmd = cli.cmd.expect("subcommand");
        let flags = cli_flag_layer(&cmd).unwrap();
        assert!(flags.is_path_set("spec.ngram"));
        assert!(flags.is_path_set("spec.k"));
        let cfg = resolve_cfg(
            &[("INFR_SPEC_NGRAM", "0"), ("INFR_SPEC_K", "9")],
            flags,
            &["spec.ngram=false", "spec.k=12"],
        );
        assert!(cfg.spec.ngram);
        assert_eq!(cfg.spec.k, 5);
    }

    // Passing --draft and --spec-ngram together on CLI is refused by clap.
    let err = Cli::try_parse_from(["infr", "run", "m", "--draft", "d.gguf", "--spec-ngram"])
        .err()
        .expect("conflicting spec flags refused")
        .to_string();
    assert!(
        err.contains("--draft") || err.contains("--spec-ngram"),
        "{err}"
    );

    // Mixing spec.draft and spec.ngram across layers is refused by validate_spec_cfg.
    let mixed = resolve_cfg(
        &[("INFR_SPEC_DRAFT", "d.gguf"), ("INFR_SPEC_NGRAM", "1")],
        PartialConfig::default(),
        &[],
    );
    let mix_err = crate::chat_model::validate_spec_cfg(&mixed)
        .unwrap_err()
        .to_string();
    assert!(
        mix_err.contains("spec.draft") && mix_err.contains("spec.ngram"),
        "{mix_err}"
    );
}

#[test]
fn chat_template_file_flag_reaches_config_on_run_and_serve() {
    for argv in [
        vec!["infr", "run", "m", "--chat-template-file", "custom.jinja"],
        vec!["infr", "serve", "m", "--chat-template-file", "custom.jinja"],
    ] {
        let cli = Cli::try_parse_from(&argv).expect("flag parses");
        let cmd = cli.cmd.expect("subcommand");
        let flags = cli_flag_layer(&cmd).unwrap();
        assert!(flags.is_path_set("chat.template_file"));
        // Dedicated flag beats both `INFR_CHAT_TEMPLATE_FILE` and `--set chat.template_file=...`.
        let cfg = resolve_cfg(
            &[("INFR_CHAT_TEMPLATE_FILE", "env.jinja")],
            flags,
            &["chat.template_file=set.jinja"],
        );
        assert_eq!(
            cfg.chat.template_file.as_deref(),
            Some(Path::new("custom.jinja"))
        );
    }
}

#[test]
fn json_out_is_refused_without_standard() {
    let parse = |args: &[&str]| {
        let argv = ["infr", "compare", "m", "--json-out", "out.json"];
        Cli::try_parse_from(argv.iter().chain(args))
    };
    assert!(parse(&["--standard"]).is_ok());
    assert!(parse(&["--standard", "--format", "json"]).is_ok());
    for args in [&[][..], &["--sweep"]] {
        let err = parse(args).err().expect("refused").to_string();
        assert!(err.contains("--json-out"), "{args:?}: {err}");
    }
}

#[test]
fn compare_format_replaces_json_and_accepts_new_metadata_flags() {
    // `--json` is gone (replaced by `--format md|json`).
    assert!(Cli::try_parse_from(["infr", "compare", "m", "--standard", "--json"]).is_err());

    // Default format is `md` across all modes.
    for argv in [
        vec!["infr", "compare", "m"],
        vec!["infr", "compare", "m", "--sweep"],
        vec!["infr", "compare", "m", "--standard"],
    ] {
        let cli = Cli::try_parse_from(&argv).expect("parses default compare");
        let Some(Cmd::Compare {
            format,
            out_dir,
            host_label,
            llama_build_type,
            ..
        }) = cli.cmd
        else {
            panic!("expected Compare");
        };
        assert_eq!(format, CompareFormat::Md);
        assert_eq!(out_dir, None);
        assert_eq!(host_label, None);
        assert_eq!(llama_build_type, None);
    }

    let cli = Cli::try_parse_from([
        "infr",
        "compare",
        "m",
        "--sweep",
        "--format",
        "json",
        "--out-dir",
        "perf-out",
        "--host-label",
        "workstation",
        "--llama-build-type",
        "Release",
    ])
    .expect("parses new compare flags");
    let Some(Cmd::Compare {
        format,
        out_dir,
        host_label,
        llama_build_type,
        ..
    }) = cli.cmd
    else {
        panic!("expected Compare");
    };
    assert_eq!(format, CompareFormat::Json);
    assert_eq!(out_dir.as_deref(), Some(Path::new("perf-out")));
    assert_eq!(host_label.as_deref(), Some("workstation"));
    assert_eq!(llama_build_type.as_deref(), Some("Release"));
}

/// `infr launch <harness> <model>` parses every launch harness like `serve`, with `--slots` (and
/// `serve`'s `--parallel` / `--np` / `-n`), the loopback port, `--bin`, and the harness's own
/// arguments after `--`. Legacy `infr claude` is no longer accepted.
#[test]
fn launch_subcommand_parses_harnesses_flags_and_trailing_args() {
    for (arg, expected) in [
        ("claude", LaunchHarness::Claude),
        ("codex", LaunchHarness::Codex),
        ("hrdr", LaunchHarness::Hrdr),
        ("opencode", LaunchHarness::Opencode),
        ("aider", LaunchHarness::Aider),
        ("goose", LaunchHarness::Goose),
        ("qwen", LaunchHarness::Qwen),
        ("openhands", LaunchHarness::Openhands),
        ("hermes", LaunchHarness::Hermes),
        ("pi", LaunchHarness::Pi),
        ("omp", LaunchHarness::Omp),
        ("crush", LaunchHarness::Crush),
        ("vibe", LaunchHarness::Vibe),
        ("exec", LaunchHarness::Exec),
    ] {
        let cli = Cli::try_parse_from(["infr", "launch", arg, "unsloth/Qwen3-8B-GGUF:Q4_K_M"])
            .expect("parses");
        let Some(Cmd::Launch {
            harness,
            model,
            port,
            parallel,
            bin,
            harness_args,
            serve,
        }) = cli.cmd
        else {
            panic!("the launch subcommand");
        };
        assert_eq!(harness, expected);
        assert_eq!(model, "unsloth/Qwen3-8B-GGUF:Q4_K_M");
        assert_eq!(port, None, "unset picks an ephemeral loopback port");
        assert_eq!(parallel, None, "unset defaults to two slots");
        assert_eq!(bin, None, "unset uses harness default binary");
        assert!(harness_args.is_empty());
        assert!(serve.chat_template_file.is_none());
        assert!(serve.device.dev.is_none());
    }

    assert!(
        Cli::try_parse_from(["infr", "claude", "m"]).is_err(),
        "no legacy `infr claude` alias"
    );

    let cli = Cli::try_parse_from([
        "infr",
        "launch",
        "hrdr",
        "m",
        "--slots",
        "1",
        "--port",
        "9000",
        "--bin",
        "/opt/hrdr",
        "--",
        "--trust",
        "run",
        "hi",
    ])
    .expect("parses");
    let Some(Cmd::Launch {
        harness,
        port,
        parallel,
        bin,
        harness_args,
        ..
    }) = cli.cmd
    else {
        panic!("the launch subcommand");
    };
    assert_eq!(harness, LaunchHarness::Hrdr);
    assert_eq!(parallel, Some(1));
    assert_eq!(port, Some(9000));
    assert_eq!(bin, Some(PathBuf::from("/opt/hrdr")));
    assert_eq!(
        harness_args,
        [
            std::ffi::OsString::from("--trust"),
            std::ffi::OsString::from("run"),
            std::ffi::OsString::from("hi"),
        ]
    );

    for argv in [
        ["infr", "launch", "opencode", "m", "--slots", "3"],
        ["infr", "launch", "opencode", "m", "--parallel", "3"],
        ["infr", "launch", "opencode", "m", "--np", "3"],
        ["infr", "launch", "opencode", "m", "-n", "3"],
    ] {
        let cli = Cli::try_parse_from(argv).expect("slots parse");
        let Some(Cmd::Launch { parallel, .. }) = cli.cmd else {
            panic!("the launch subcommand");
        };
        assert_eq!(parallel, Some(3), "{argv:?}");
    }
    let cli = Cli::try_parse_from([
        "infr", "launch", "codex", "m", "--slots", "2", "--", "-m", "override", "exec", "hi",
    ])
    .expect("codex launch parses");
    let Some(Cmd::Launch {
        harness,
        parallel,
        harness_args,
        ..
    }) = cli.cmd
    else {
        panic!("the launch subcommand");
    };
    assert_eq!(harness, LaunchHarness::Codex);
    assert_eq!(parallel, Some(2));
    assert_eq!(
        harness_args,
        [
            std::ffi::OsString::from("-m"),
            std::ffi::OsString::from("override"),
            std::ffi::OsString::from("exec"),
            std::ffi::OsString::from("hi"),
        ]
    );
    let cli = Cli::try_parse_from([
        "infr", "launch", "exec", "m", "--", "python3", "agent.py", "--flag",
    ])
    .expect("exec launch parses");
    let Some(Cmd::Launch {
        harness,
        harness_args,
        ..
    }) = cli.cmd
    else {
        panic!("the launch subcommand");
    };
    assert_eq!(harness, LaunchHarness::Exec);
    assert_eq!(
        harness_args,
        [
            std::ffi::OsString::from("python3"),
            std::ffi::OsString::from("agent.py"),
            std::ffi::OsString::from("--flag"),
        ]
    );
}

/// `launch`'s shared serve flags reach the config layer the same way `serve`'s do.
#[test]
fn launch_flags_reach_the_config_like_serve() {
    for harness in ["claude", "codex"] {
        let cli = Cli::try_parse_from([
            "infr",
            "launch",
            harness,
            "m",
            "--dev",
            "cpu",
            "--ctx",
            "32k",
            "--temp",
            "0.2",
            "--chat-template-file",
            "custom.jinja",
        ])
        .expect("parses");
        let flags = cli_flag_layer(&cli.cmd.expect("subcommand")).expect("a clean layer");
        assert!(flags.is_path_set("chat.template_file"));
        assert!(flags.is_path_set("device.ctx"));
        assert!(flags.is_path_set("sampling.temp"));
        let cfg = resolve_cfg(&[("INFR_CTX", "16k"), ("INFR_TEMP", "0.9")], flags, &[]);
        assert_eq!(cfg.device.ctx, Some(infr_core::SizeSpec::Bytes(32 * 1024)));
        assert!((cfg.sampling.temp - 0.2).abs() < 1e-6);
        assert_eq!(
            cfg.chat.template_file.as_deref(),
            Some(Path::new("custom.jinja"))
        );
    }
}

#[test]
fn rope_flags_reach_config_on_inference_commands_and_beat_env_and_set() {
    use infr_core::config::{RopeScaling, YarnOptIn};

    for argv in [
        vec![
            "infr",
            "run",
            "m",
            "--rope-scaling",
            "yarn",
            "--rope-scale",
            "4",
            "--yarn-orig-ctx",
            "32768",
        ],
        vec![
            "infr",
            "serve",
            "m",
            "--rope-scaling",
            "yarn",
            "--rope-scale",
            "4",
            "--yarn-orig-ctx",
            "32768",
        ],
        vec![
            "infr",
            "launch",
            "claude",
            "m",
            "--rope-scaling",
            "yarn",
            "--rope-scale",
            "4",
            "--yarn-orig-ctx",
            "32768",
        ],
        vec![
            "infr",
            "bench",
            "m",
            "--rope-scaling",
            "yarn",
            "--rope-scale",
            "4",
            "--yarn-orig-ctx",
            "32768",
        ],
    ] {
        let cli = Cli::try_parse_from(&argv).expect("rope flags parse");
        let flags = cli_flag_layer(&cli.cmd.expect("subcommand")).unwrap();
        assert!(flags.is_path_set("rope.scaling"));
        assert!(flags.is_path_set("rope.scale"));
        assert!(flags.is_path_set("rope.yarn_orig_ctx"));

        let cfg = resolve_cfg(
            &[
                ("INFR_ROPE_SCALING", "file"),
                ("INFR_ROPE_SCALE", "2"),
                ("INFR_ROPE_YARN_ORIG_CTX", "8192"),
            ],
            flags,
            &[
                "rope.scaling=file",
                "rope.scale=3",
                "rope.yarn_orig_ctx=16384",
            ],
        );
        assert_eq!(cfg.rope.scaling, RopeScaling::Yarn, "{argv:?}");
        assert_eq!(cfg.rope.scale, Some(4.0), "{argv:?}");
        assert_eq!(cfg.rope.yarn_orig_ctx, Some(32768), "{argv:?}");
        assert_eq!(
            cfg.rope.yarn_opt_in(),
            Ok(Some(YarnOptIn {
                factor: 4.0,
                orig_ctx: Some(32768),
            })),
            "{argv:?}"
        );
    }

    // `--rope-scaling` is case-insensitive like `INFR_ROPE_SCALING` and `--set`, and a partial
    // flag layer merges cleanly with `INFR_ROPE_*` via `Config::resolve`.
    let cli = Cli::try_parse_from(["infr", "run", "m", "--rope-scale", "2.5"]).unwrap();
    let flags = cli_flag_layer(&cli.cmd.expect("subcommand")).unwrap();
    let cfg = resolve_cfg(&[("INFR_ROPE_SCALING", "YaRN")], flags, &[]);
    assert_eq!(
        cfg.rope.yarn_opt_in(),
        Ok(Some(YarnOptIn {
            factor: 2.5,
            orig_ctx: None,
        }))
    );

    let cli = Cli::try_parse_from(["infr", "run", "m", "--rope-scaling", "FILE"]).unwrap();
    let flags = cli_flag_layer(&cli.cmd.expect("subcommand")).unwrap();
    let cli_layer = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
        flags,
        ..Default::default()
    })
    .unwrap();
    let cfg = Config::resolve(&[cli_layer]).unwrap();
    assert_eq!(cfg.rope.scaling, RopeScaling::File);
    assert_eq!(cfg.rope.yarn_opt_in(), Ok(None));
}

#[test]
fn rope_flags_refuse_invalid_values_cleanly() {
    for bad in ["linear", "banana", ""] {
        let cli = Cli::try_parse_from(["infr", "run", "m", "--rope-scaling", bad])
            .expect("clap parses mode string");
        let err = cli_flag_layer(&cli.cmd.expect("subcommand"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("--rope-scaling"), "{bad:?}: {err}");
    }

    for bad in ["1", "0.5", "-2", "NaN", "inf"] {
        let cli = Cli::try_parse_from(["infr", "run", "m", &format!("--rope-scale={bad}")])
            .expect("clap parses numeric token");
        let err = cli_flag_layer(&cli.cmd.expect("subcommand"))
            .unwrap_err()
            .to_string();
        assert!(err.contains("--rope-scale"), "{bad:?}: {err}");
    }

    let cli = Cli::try_parse_from(["infr", "run", "m", "--yarn-orig-ctx", "0"])
        .expect("clap parses usize");
    let err = cli_flag_layer(&cli.cmd.expect("subcommand"))
        .unwrap_err()
        .to_string();
    assert!(err.contains("--yarn-orig-ctx"), "{err}");

    for argv in [
        vec!["infr", "run", "m", "--rope-scale", "four"],
        vec!["infr", "run", "m", "--yarn-orig-ctx", "-1"],
        vec!["infr", "run", "m", "--yarn-orig-ctx", "four"],
    ] {
        assert!(Cli::try_parse_from(&argv).is_err(), "{argv:?}");
    }

    // Cross-field mismatches (scale/orig_ctx without yarn, or yarn without scale) resolve to an
    // error naming the missing/conflicting key.
    for argv in [
        vec!["infr", "run", "m", "--rope-scaling", "yarn"],
        vec!["infr", "run", "m", "--rope-scale", "4"],
        vec!["infr", "run", "m", "--yarn-orig-ctx", "8192"],
    ] {
        let cli = Cli::try_parse_from(&argv).expect("parses");
        let flags = cli_flag_layer(&cli.cmd.expect("subcommand")).unwrap();
        let cli_layer = infr_core::config::ConfigLayer::cli(&ConfigOverrides {
            flags,
            ..Default::default()
        })
        .unwrap();
        let cfg = Config::resolve(&[cli_layer]).unwrap();
        assert!(cfg.rope.yarn_opt_in().is_err(), "{argv:?}");
    }
}

#[test]
fn doctor_subcommand_parses_default_and_json_flag() {
    let plain = Cli::try_parse_from(["infr", "doctor"]).expect("parses `infr doctor`");
    assert!(matches!(plain.cmd, Some(Cmd::Doctor { json: false })));

    let json =
        Cli::try_parse_from(["infr", "doctor", "--json"]).expect("parses `infr doctor --json`");
    assert!(matches!(json.cmd, Some(Cmd::Doctor { json: true })));
}
