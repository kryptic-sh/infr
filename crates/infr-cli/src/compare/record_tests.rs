use super::*;
use infr_core::config::TuneEntry;

#[test]
fn home_directory_is_redacted_to_tilde_with_boundary_check() {
    let tilde = "~";
    let home_str = "/sandbox/alice";
    let home = Path::new(home_str);
    assert_eq!(redact_home_path(home_str, Some(home)), tilde);
    assert_eq!(
        redact_home_path(&format!("{home_str}/.config/infr/config.toml"), Some(home)),
        format!("{tilde}/.config/infr/config.toml")
    );
    assert_eq!(
        redact_home_path("/sandbox/alice2/file.txt", Some(home)),
        "/sandbox/alice2/file.txt"
    );
    let win_str = r"C:\Sandbox\alice";
    let win_home = Path::new(win_str);
    assert_eq!(
        redact_home_path(&format!(r"{win_str}\perf\out.md"), Some(win_home)),
        format!(r"{tilde}\perf\out.md")
    );
}

#[test]
fn model_args_redact_to_repo_quant_or_filename() {
    let home_str = "/sandbox/alice";
    let home = Path::new(home_str);
    assert_eq!(
        redact_model_arg("unsloth/Qwen3-0.6B-GGUF:Q4_K_M", Some(home)),
        "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
    );
    assert_eq!(
        redact_model_arg(
            &format!(
                "{home_str}/.cache/huggingface/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/abc123/Qwen3-0.6B-Q4_K_M.gguf"
            ),
            Some(home)
        ),
        "unsloth/Qwen3-0.6B-GGUF:Q4_K_M"
    );
    assert_eq!(
        redact_model_arg(
            &format!("{home_str}/weights/custom-Q4_K_M.gguf"),
            Some(home)
        ),
        "custom-Q4_K_M.gguf"
    );
    assert_eq!(
        redact_model_arg(r"C:\Sandbox\alice\models\tiny.gguf", Some(home)),
        "tiny.gguf"
    );
}

#[test]
fn command_line_and_overrides_redact_binaries_paths_models_and_secrets() {
    let tilde = "~";
    let home_str = "/sandbox/alice";
    let home = Path::new(home_str);
    let raw = [
        format!("{home_str}/Projects/infr/target/release/infr"),
        "--config".into(),
        format!("{home_str}/.config/infr/bench.toml"),
        "--set".into(),
        "serve.api_keys=sk-super-secret-value".into(),
        format!("--set=paging.trace={home_str}/trace.bin"),
        "compare".into(),
        format!("{home_str}/local/my-model-Q4_K_M.gguf"),
        format!(
            "{home_str}/.cache/huggingface/hub/models--unsloth--Qwen3-0.6B-GGUF/snapshots/dead/Qwen3-0.6B-Q4_K_M.gguf"
        ),
        "--standard".into(),
        "--llama-bench".into(),
        format!("{home_str}/src/llama.cpp/build/bin/llama-bench"),
        "--out-dir".into(),
        format!("{home_str}/perf-out"),
    ];

    let redacted = redact_command(&raw, Some(home));
    assert_eq!(
        redacted,
        [
            "infr".to_string(),
            "--config".into(),
            format!("{tilde}/.config/infr/bench.toml"),
            "--set".into(),
            "serve.api_keys".into(),
            format!("--set=paging.trace={tilde}/trace.bin"),
            "compare".into(),
            "my-model-Q4_K_M.gguf".into(),
            "unsloth/Qwen3-0.6B-GGUF:Q4_K_M".into(),
            "--standard".into(),
            "--llama-bench".into(),
            "llama-bench".into(),
            "--out-dir".into(),
            format!("{tilde}/perf-out"),
        ]
    );
    let joined = redacted.join(" ");
    assert!(!joined.contains("sk-super-secret-value"), "{joined}");
    assert!(!joined.contains(home_str), "{joined}");

    let sets = redact_set_overrides(
        &[
            "serve.api_keys=another-secret".into(),
            format!("prof.out={home_str}/p.json"),
        ],
        Some(home),
    );
    assert_eq!(
        sets,
        [
            "serve.api_keys".to_string(),
            format!("prof.out={tilde}/p.json"),
        ]
    );

    let mut cfg = Config::default();
    cfg.kernels.vulkan.tune.entries.push(TuneEntry {
        key: "gemv_sg.rows".into(),
        value: "4".into(),
        level: TuneLevel::Env,
    });
    cfg.kernels.vulkan.tune.entries.push(TuneEntry {
        key: "gemm.kq_fma".into(),
        value: "true".into(),
        level: TuneLevel::Cli,
    });
    assert_eq!(redact_infr_tune(&cfg, Some(home)), ["gemv_sg.rows=4"]);
}

#[test]
fn git_remote_credentials_are_redacted_and_commit_mismatch_detected() {
    assert_eq!(
        redact_url_credentials("https://user:secret_token@github.com/org/llama.cpp.git"),
        "https://github.com/org/llama.cpp.git"
    );
    assert_eq!(
        redact_url_credentials("https://ghp_12345@github.com/org/llama.cpp"),
        "https://github.com/org/llama.cpp"
    );
    assert_eq!(
        redact_url_credentials("ssh://deploy:pass@git.example.com/llama.cpp.git"),
        "ssh://git.example.com/llama.cpp.git"
    );
    assert_eq!(
        redact_url_credentials("git@github.com:org/llama.cpp.git"),
        "git@github.com:org/llama.cpp.git"
    );
    assert_eq!(
        redact_url_credentials("user:pass@github.com:org/llama.cpp.git"),
        "user@github.com:org/llama.cpp.git"
    );

    assert_eq!(
        commits_match(Some("89a6a4701"), Some("89a6a470")),
        Some(true)
    );
    assert_eq!(
        commits_match(Some("deadbeef1"), Some("89a6a470")),
        Some(false)
    );
    assert_eq!(commits_match(Some("deadbeef1"), Some("unknown")), None);

    let fork = detect_fork_in_dir(Path::new("/repo"), |_, args| match args {
        ["rev-parse", "--show-toplevel"] => Some("/repo".into()),
        ["remote", "get-url", "origin"] => {
            Some("https://oauth:tok@github.com/PrismML-Eng/llama.cpp".into())
        }
        ["rev-parse", "--short=9", "HEAD"] => Some("ba8becb12".into()),
        _ => None,
    });
    assert_eq!(
        fork.remote_url.as_deref(),
        Some("https://github.com/PrismML-Eng/llama.cpp")
    );
    assert_eq!(fork.commit.as_deref(), Some("ba8becb12"));

    let no_git = detect_fork_in_dir(Path::new("/usr/bin"), |_, _| None);
    assert_eq!(no_git, ForkProbe::default());
}

#[test]
fn binary_resolution_searches_path_when_given_by_name() {
    let dir = crate::compare::standard::tests::TestDir::new("rec-bin-res");
    let bin_name = format!("fake-llama-bench{}", std::env::consts::EXE_SUFFIX);
    let bin = dir.path().join(&bin_name);
    std::fs::write(&bin, b"").unwrap();
    let path_var = std::env::join_paths([dir.path()]).unwrap();
    assert_eq!(
        resolve_binary_path("fake-llama-bench", Some(&path_var)),
        Some(bin)
    );
    assert_eq!(resolve_binary_path("missing-bench", Some(&path_var)), None);
}

#[test]
fn gatr_perf_probe_matches_id_and_ignores_host_cwd_command() {
    let status = r#"{
        "perf": {
            "state": "held",
            "record": {
                "id": "20261230T010203Z-secret-host-123-abcd",
                "what": "qwen3-8b standard sweep",
                "host": "secret-hostname",
                "cwd": "/sandbox/secret/work",
                "command": ["infr", "compare"]
            }
        }
    }"#;
    assert_eq!(
        probe_gatr_perf_with("20261230T010203Z-secret-host-123-abcd", || Some(
            status.into()
        ))
        .as_deref(),
        Some("qwen3-8b standard sweep")
    );
    assert_eq!(
        probe_gatr_perf_with("other-id", || Some(status.into())),
        None
    );
    assert_eq!(probe_gatr_perf_with("", || Some(status.into())), None);
}

#[test]
fn unavailable_fields_print_not_recorded_and_mismatch_is_shown() {
    let probe = RunProbe {
        start_utc: "20261230T010203Z".into(),
        start_load: None,
        command: vec!["infr".into(), "compare".into()],
        host: RunHost {
            os: None,
            cpu: None,
            ram_bytes: None,
            label: None,
        },
        fork: Some("https://github.com/ggml-org/llama.cpp".into()),
        checkout_commit: Some("cafebabe1".into()),
        gatr_perf_what: None,
        config_file: None,
        tuning_hash: None,
        tuning_match_key: None,
        set_overrides: Vec::new(),
        infr_tune: Vec::new(),
        utc_reader: || "20261230T010500Z".into(),
        load_reader: || None,
    };
    let mut info = RunInfo::start(
        CompareMode::Single,
        "98a401a02-dirty",
        "0.12.0",
        "Vulkan0",
        99,
        3,
        1,
        "single round".into(),
        0,
        0,
        "/opt/bin/llama-bench",
        None,
        probe,
    );
    info.observe_llama_row(&json!({
        "build_commit": "deadbeef",
        "build_number": 9999,
        "gpu_info": "Test GPU",
        "backends": "Vulkan",
        "cpu_info": "Test CPU",
    }));
    info.close(true, None);

    let j = info.to_json();
    assert_eq!(j["llama_cpp"]["binary"], "llama-bench");
    assert_eq!(j["llama_cpp"]["checkout_matches_build"], false);
    assert!(j["llama_cpp"]["build_type"].is_null());
    assert!(j["gatr_perf"].is_null());
    assert!(j["host"]["os"].is_null());
    assert!(j["host"]["cpu"].is_null());
    assert!(j["host"]["ram_bytes"].is_null());
    assert!(j["host"]["label"].is_null());
    assert!(j["load"]["start_1min"].is_null());
    assert!(j["load"]["end_1min"].is_null());

    let md = info.render_md_runs(&[]).join("\n");
    assert!(
        md.contains("checkout `cafebabe1` differs from build_commit"),
        "{md}"
    );
    assert!(md.contains("build type `not recorded`"), "{md}");
    assert!(md.contains("gatr perf: not recorded"), "{md}");
    assert!(md.contains("OS `not recorded`"), "{md}");
    assert!(md.contains("CPU `not recorded`"), "{md}");
    assert!(md.contains("RAM not recorded"), "{md}");
    assert!(
        md.contains("Load: start not recorded, end not recorded"),
        "{md}"
    );
    assert!(!md.contains(", label "), "label omitted when unset: {md}");
}
