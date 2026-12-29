//! `infr launch`'s launcher pieces: harness environments, args, config overlays, slot defaults,
//! command assembly, exit-status propagation, and clean server shutdown — none needs a real model
//! or harness binary.

use super::*;
use crate::tests::{ScratchDir, resolve_cfg};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn slots_default_to_two_and_an_explicit_value_is_kept() {
    assert_eq!(resolve_slots(None), 2);
    assert_eq!(resolve_slots(Some(4)), 4);
    assert_eq!(resolve_slots(Some(1)), 1, "one slot is honoured");
    assert_eq!(resolve_slots(Some(0)), 1, "zero slots still means one");
}

#[test]
fn claude_env_points_claude_code_at_the_embedded_server() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let env = claude_env("Qwen3-8B-Q4_K_M", addr, None, Some(32768));
    let get = |key: &str| {
        env.iter()
            .find(|(name, _)| *name == key)
            .and_then(|(_, value)| value.to_str())
    };
    assert_eq!(get("ANTHROPIC_BASE_URL"), Some("http://127.0.0.1:43117"));
    assert_eq!(get("ANTHROPIC_API_KEY"), Some(PLACEHOLDER_API_KEY));
    assert_eq!(get("ANTHROPIC_MODEL"), Some("Qwen3-8B-Q4_K_M"));
    assert_eq!(
        get("ANTHROPIC_DEFAULT_HAIKU_MODEL"),
        Some("Qwen3-8B-Q4_K_M")
    );
    assert_eq!(get("CLAUDE_CODE_MAX_CONTEXT_TOKENS"), Some("32768"));
    assert_eq!(get("CLAUDE_CODE_MAX_OUTPUT_TOKENS"), Some("4096"));
    assert_eq!(get("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"), Some("1"));
}

#[test]
fn codex_env_passes_configured_key_or_placeholder() {
    let get = |api_key: Option<&str>| {
        codex_env(api_key)
            .into_iter()
            .find(|(name, _)| *name == "OPENAI_API_KEY")
            .and_then(|(_, value)| value.into_string().ok())
            .expect("OPENAI_API_KEY is always set")
    };
    assert_eq!(get(Some("hunter2")), "hunter2");
    assert_eq!(get(Some("")), PLACEHOLDER_API_KEY);
    assert_eq!(get(None), PLACEHOLDER_API_KEY);
}

#[test]
fn codex_args_configure_responses_provider_and_context_without_clobbering_model() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    assert_eq!(
        codex_args(
            "unsloth/Qwen3-8B-GGUF:Q4_K_M",
            addr,
            Some(32768),
            &[OsString::from("exec"), OsString::from("hi")],
        ),
        [
            "-c",
            "model_provider=\"infr\"",
            "-c",
            "model_providers.infr.name=\"infr\"",
            "-c",
            "model_providers.infr.base_url=\"http://127.0.0.1:43117/v1\"",
            "-c",
            "model_providers.infr.wire_api=\"responses\"",
            "-c",
            "model_providers.infr.env_key=\"OPENAI_API_KEY\"",
            "-c",
            "model=\"unsloth/Qwen3-8B-GGUF:Q4_K_M\"",
            "-c",
            "model_context_window=32768",
            "exec",
            "hi",
        ]
        .map(OsString::from)
    );

    // Without a reported slot context, `model_context_window` is omitted rather than invented.
    let no_ctx = codex_args("m", addr, None, &[]);
    assert!(
        !no_ctx
            .iter()
            .filter_map(|a| a.to_str())
            .any(|a| a.starts_with("model_context_window=")),
        "{no_ctx:?}"
    );

    // Caller `-m` / `--model` in trailing args is preserved and skips `-c model=...`.
    for override_args in [
        vec![OsString::from("-m"), OsString::from("other")],
        vec![OsString::from("--model=other")],
        vec![
            OsString::from("exec"),
            OsString::from("--model"),
            OsString::from("other"),
        ],
    ] {
        let built = codex_args("served", addr, Some(8192), &override_args);
        assert!(
            !built
                .iter()
                .filter_map(|a| a.to_str())
                .any(|a| a.starts_with("model=")),
            "{built:?}"
        );
        assert!(built.ends_with(&override_args), "{built:?}");
    }
}

#[test]
fn codex_launch_builds_command_without_temp_overlay() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["hunter2".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Codex,
        "Qwen3-8B-Q4_K_M",
        addr,
        &cfg,
        Some(16384),
        &[OsString::from("--full-auto")],
    )
    .expect("prepares codex launch");
    assert!(spec._temp_dir.is_none());
    let command = launch_command(
        Path::new(LaunchHarness::Codex.default_bin()),
        &spec.args,
        &spec.env,
    );
    assert_eq!(command.get_program(), "codex");
    let got_args: Vec<&std::ffi::OsStr> = command.get_args().collect();
    assert!(got_args.contains(&std::ffi::OsStr::new("model=\"Qwen3-8B-Q4_K_M\"")));
    assert!(got_args.contains(&std::ffi::OsStr::new("model_context_window=16384")));
    assert_eq!(got_args.last(), Some(&std::ffi::OsStr::new("--full-auto")));
    let got_env: HashMap<&str, &str> = command
        .get_envs()
        .filter_map(|(name, value)| Some((name.to_str()?, value?.to_str()?)))
        .collect();
    assert_eq!(got_env.get("OPENAI_API_KEY"), Some(&"hunter2"));
}

#[test]
fn a_configured_server_key_is_passed_to_claude_code() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let key = |api_key: Option<&str>| {
        claude_env("m", addr, api_key, Some(4096))
            .into_iter()
            .find(|(name, _)| *name == "ANTHROPIC_API_KEY")
            .and_then(|(_, value)| value.into_string().ok())
            .expect("ANTHROPIC_API_KEY is always set")
    };
    assert_eq!(key(Some("hunter2")), "hunter2");
    assert_eq!(key(Some("")), PLACEHOLDER_API_KEY);
    assert_eq!(key(None), PLACEHOLDER_API_KEY);
}

#[test]
fn the_first_configured_api_key_is_the_one_harnesses_present() {
    let cfg = resolve_cfg(
        &[("INFR_API_KEYS", "alpha,bravo")],
        PartialConfig::default(),
        &[],
    );
    assert_eq!(api_key_of(&cfg), Some("alpha"));
    assert_eq!(api_key_of(&Config::default()), None);
}

#[test]
fn opencode_env_builds_valid_provider_config_and_limits() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let raw = opencode_config_json(
        "Qwen3-8B-Q4_K_M",
        addr,
        Some("hunter2"),
        Some(32768),
        131_072,
    );
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
    assert_eq!(parsed["model"], "infr/Qwen3-8B-Q4_K_M");
    let provider = &parsed["provider"]["infr"];
    assert_eq!(provider["npm"], "@ai-sdk/openai-compatible");
    assert_eq!(provider["options"]["baseURL"], "http://127.0.0.1:43117/v1");
    assert_eq!(provider["options"]["apiKey"], "hunter2");
    let model = &provider["models"]["Qwen3-8B-Q4_K_M"];
    assert_eq!(model["name"], "Qwen3-8B-Q4_K_M");
    assert_eq!(model["limit"]["context"], 32768);
    assert_eq!(model["limit"]["output"], 4096);

    // Without a reported slot context, `limit` is omitted rather than invented.
    let no_ctx = opencode_config_json("m", addr, None, None, 131_072);
    let parsed_no_ctx: serde_json::Value = serde_json::from_str(&no_ctx).expect("valid JSON");
    assert_eq!(
        parsed_no_ctx["provider"]["infr"]["options"]["apiKey"],
        PLACEHOLDER_API_KEY
    );
    assert!(
        parsed_no_ctx["provider"]["infr"]["models"]["m"]
            .get("limit")
            .is_none()
    );
}

#[test]
fn opencode_args_prepend_model_unless_caller_passed_one() {
    let model_id = "Qwen3-8B-Q4_K_M";
    assert_eq!(
        opencode_args(model_id, &[OsString::from("run"), OsString::from("hi")]),
        [
            OsString::from("-m"),
            OsString::from("infr/Qwen3-8B-Q4_K_M"),
            OsString::from("run"),
            OsString::from("hi"),
        ]
    );
    assert_eq!(
        opencode_args(model_id, &[OsString::from("-m"), OsString::from("other/m")]),
        [OsString::from("-m"), OsString::from("other/m")]
    );
    assert_eq!(
        opencode_args(model_id, &[OsString::from("--model=other/m")]),
        [OsString::from("--model=other/m")]
    );
}

#[test]
fn hrdr_config_toml_merges_existing_config_and_drops_infr_alias() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let existing = r#"
vim = true
model = "go://deepseek-v4.1-flash"

[providers.infr]
base_url = "http://localhost:8080/v1"

[providers.go]
base_url = "https://opencode.ai/zen/go/v1"
"#;
    let rendered = hrdr_config_toml(Some(existing), "Qwen3-8B-Q4_K_M", addr, Some(32768))
        .expect("merges valid TOML");
    let parsed: toml::Table = toml::from_str(&rendered).expect("valid TOML");
    assert_eq!(parsed.get("vim"), Some(&toml::Value::Boolean(true)));
    let providers = parsed["providers"].as_table().expect("providers table");
    assert!(
        !providers.contains_key("infr"),
        "infr alias removed so hrdr does not report an alias collision with local"
    );
    assert!(providers.contains_key("go"), "other providers preserved");
    let local = providers["local"].as_table().expect("local table");
    assert_eq!(
        local["base_url"],
        toml::Value::String("http://127.0.0.1:43117/v1".to_string())
    );
    assert_eq!(local["remote"], toml::Value::Boolean(false));
    assert_eq!(
        local["key_env"],
        toml::Value::String("HRDR_API_KEY".to_string())
    );
    assert_eq!(
        local["model"],
        toml::Value::String("Qwen3-8B-Q4_K_M".to_string())
    );
    assert_eq!(local["context_window"], toml::Value::Integer(32768));
}

#[test]
fn hrdr_launch_writes_overlay_preserves_siblings_and_sets_env_and_args() {
    let scratch = ScratchDir::new("hrdr-launch-overlay");
    let src_hrdr = scratch.0.join("src_xdg").join("hrdr");
    std::fs::create_dir_all(&src_hrdr).expect("src dir");
    std::fs::write(src_hrdr.join("auth.json"), "{\"go\":{\"key\":\"secret\"}}").expect("auth");
    std::fs::write(src_hrdr.join("config.toml"), "vim = true\n").expect("config");

    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let spec = prepare_hrdr_launch(
        Some(&src_hrdr),
        "Qwen3-8B-Q4_K_M",
        addr,
        Some("hunter2"),
        Some(16384),
        &[OsString::from("--trust")],
    )
    .expect("prepares hrdr overlay");

    assert_eq!(
        spec.args,
        [
            OsString::from("--model"),
            OsString::from("local://Qwen3-8B-Q4_K_M"),
            OsString::from("--trust"),
        ]
    );
    let env_map: HashMap<&str, &std::ffi::OsStr> =
        spec.env.iter().map(|(k, v)| (*k, v.as_os_str())).collect();
    assert_eq!(
        env_map.get("HRDR_MODEL").and_then(|v| v.to_str()),
        Some("local://Qwen3-8B-Q4_K_M")
    );
    assert_eq!(
        env_map.get("HRDR_API_KEY").and_then(|v| v.to_str()),
        Some("hunter2")
    );
    let xdg_root = Path::new(env_map["XDG_CONFIG_HOME"]);
    let overlay_hrdr = xdg_root.join("hrdr");
    assert!(overlay_hrdr.join("auth.json").exists(), "sibling preserved");
    let written_toml =
        std::fs::read_to_string(overlay_hrdr.join("config.toml")).expect("written config.toml");
    assert!(written_toml.contains("vim = true"));
    assert!(written_toml.contains("http://127.0.0.1:43117/v1"));

    let overlay_root = xdg_root.to_path_buf();
    drop(spec);
    assert!(!overlay_root.exists(), "temp overlay cleaned on drop");
}

#[test]
fn hrdr_source_config_dir_honours_absolute_xdg_and_falls_back_to_home() {
    let home = Path::new("/home/tester");
    let abs = if cfg!(windows) { r"C:\xdg" } else { "/var/xdg" };
    assert_eq!(
        hrdr_source_config_dir(Some(std::ffi::OsStr::new(abs)), Some(home)),
        Some(Path::new(abs).join("hrdr"))
    );
    assert_eq!(
        hrdr_source_config_dir(Some(std::ffi::OsStr::new("relative/path")), Some(home)),
        Some(home.join(".config").join("hrdr"))
    );
    assert_eq!(
        hrdr_source_config_dir(None, Some(home)),
        Some(home.join(".config").join("hrdr"))
    );
}

#[test]
fn hrdr_args_prepend_model_unless_caller_passed_one() {
    assert_eq!(
        hrdr_args("m", &[OsString::from("run"), OsString::from("hi")]),
        [
            OsString::from("--model"),
            OsString::from("local://m"),
            OsString::from("run"),
            OsString::from("hi"),
        ]
    );
    assert_eq!(
        hrdr_args("m", &[OsString::from("--model"), OsString::from("go://x")]),
        [OsString::from("--model"), OsString::from("go://x")]
    );
}

/// The command carries the binary, the harness arguments, and the environment `infr launch` sets,
/// over the caller's own environment left in place.
#[test]
fn launch_command_carries_the_args_and_environment() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let env = claude_env("m", addr, Some("hunter2"), Some(8192));
    let args = [OsString::from("--version"), OsString::from("-p")];
    let command = launch_command(Path::new("/opt/claude"), &args, &env);
    assert_eq!(command.get_program(), "/opt/claude");
    let got_args: Vec<&std::ffi::OsStr> = command.get_args().collect();
    assert_eq!(
        got_args,
        [
            std::ffi::OsStr::new("--version"),
            std::ffi::OsStr::new("-p")
        ]
    );
    let got_env: HashMap<&str, &str> = command
        .get_envs()
        .filter_map(|(name, value)| Some((name.to_str()?, value?.to_str()?)))
        .collect();
    assert_eq!(got_env.get("ANTHROPIC_MODEL"), Some(&"m"));
    assert_eq!(got_env.get("ANTHROPIC_API_KEY"), Some(&"hunter2"));
    assert_eq!(got_env.get("CLAUDE_CODE_MAX_CONTEXT_TOKENS"), Some(&"8192"));
}

/// A command that exits with `code`, using the platform's own shell.
fn exiting_command(code: i32) -> Command {
    #[cfg(unix)]
    let (program, args) = ("sh", vec!["-c".to_string(), format!("exit {code}")]);
    #[cfg(windows)]
    let (program, args) = ("cmd", vec!["/C".to_string(), format!("exit {code}")]);
    let mut command = Command::new(program);
    command.args(args);
    command
}

#[test]
fn a_childs_exit_status_maps_to_its_exit_code() {
    let status = exiting_command(7)
        .status()
        .expect("the platform shell runs");
    assert_eq!(exit_code(status), 7);
}

/// Serializes tests that exercise the process-wide `log_gate` mute counter so parallel `cargo
/// test` threads do not observe each other's active `MuteGuard`.
static GLOBAL_MUTE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The child's exit code comes back only after the server has been told to stop and has ended.
#[test]
fn the_childs_exit_code_is_propagated_after_the_server_stops() {
    let _lock = GLOBAL_MUTE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for harness in [
        LaunchHarness::Claude,
        LaunchHarness::Codex,
        LaunchHarness::Hrdr,
        LaunchHarness::Opencode,
    ] {
        let rt = tokio::runtime::Runtime::new().expect("a runtime");
        let stopped = Arc::new(AtomicBool::new(false));
        let flag = stopped.clone();
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = rt.spawn(async move {
            let _ = stop_rx.await;
            flag.store(true, Ordering::SeqCst);
            Ok::<(), anyhow::Error>(())
        });
        let mut command = exiting_command(7);
        let status = run_with_server(&mut command, harness, Path::new("sh"), stop_tx, server, &rt)
            .expect("the child ran and the server stopped");
        assert_eq!(exit_code(status), 7, "{harness:?}");
        assert!(
            stopped.load(Ordering::SeqCst),
            "the server was asked to stop when the child exited ({harness:?})"
        );
    }
}

/// A missing harness binary is named with its fix, and the server still stops cleanly.
#[test]
fn a_missing_harness_binary_stops_the_server_and_names_the_fix() {
    let _lock = GLOBAL_MUTE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for harness in [
        LaunchHarness::Claude,
        LaunchHarness::Codex,
        LaunchHarness::Hrdr,
        LaunchHarness::Opencode,
    ] {
        let rt = tokio::runtime::Runtime::new().expect("a runtime");
        let stopped = Arc::new(AtomicBool::new(false));
        let flag = stopped.clone();
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = rt.spawn(async move {
            let _ = stop_rx.await;
            flag.store(true, Ordering::SeqCst);
            Ok::<(), anyhow::Error>(())
        });
        let missing = Path::new("infr-no-such-harness-binary");
        let mut command = Command::new(missing);
        let err = run_with_server(&mut command, harness, missing, stop_tx, server, &rt)
            .expect_err("the binary does not exist");
        let message = format!("{err:#}");
        assert!(message.contains("not found"), "{message}");
        assert!(message.contains("--bin"), "{message}");
        assert!(message.contains("INFR_LAUNCH_BIN"), "{message}");
        assert!(
            message.contains(harness.display_name()),
            "{harness:?}: {message}"
        );
        assert!(
            stopped.load(Ordering::SeqCst),
            "the server stopped cleanly when the child could not start"
        );
    }
}

/// Muting the `SwitchableMakeWriter` silences all `tracing` output (even across in-flight writers)
/// while muted, and resumes emitting logs once unmuted.
#[test]
fn switchable_log_gate_emits_zero_bytes_while_muted_and_resumes() {
    use std::io::Write as _;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;
    use tracing_subscriber::fmt::MakeWriter as _;

    #[derive(Clone)]
    struct BufMakeWriter(Arc<Mutex<Vec<u8>>>);
    struct BufWriter(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for BufWriter {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0.lock().expect("log buffer").extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for BufMakeWriter {
        type Writer = BufWriter;
        fn make_writer(&'a self) -> Self::Writer {
            BufWriter(Arc::clone(&self.0))
        }
    }

    let buf = Arc::new(Mutex::new(Vec::new()));
    let depth = Arc::new(AtomicUsize::new(0));
    let gate = crate::log_gate::SwitchableMakeWriter::new(
        Arc::clone(&depth),
        BufMakeWriter(Arc::clone(&buf)),
    );
    let subscriber = tracing_subscriber::fmt().with_writer(gate.clone()).finish();

    tracing::subscriber::with_default(subscriber, || {
        tracing::info!("before-mute");
        let mut inflight = gate.make_writer();

        let guard = crate::log_gate::MuteGuard::on(Arc::clone(&depth));
        tracing::info!("during-mute");
        tracing::warn!("warn-during-mute");
        writeln!(inflight, "inflight-after-mute").expect("muted write succeeds");
        inflight.flush().expect("muted flush succeeds");

        drop(guard);
        tracing::info!("after-unmute");
    });

    let logged = String::from_utf8(buf.lock().expect("log buffer").clone()).expect("UTF-8 logs");
    assert!(logged.contains("before-mute"), "{logged:?}");
    assert!(!logged.contains("during-mute"), "{logged:?}");
    assert!(!logged.contains("warn-during-mute"), "{logged:?}");
    assert!(!logged.contains("inflight-after-mute"), "{logged:?}");
    assert!(logged.contains("after-unmute"), "{logged:?}");
}

/// Overlapping `MuteGuard`s dropped out of LIFO order keep the gate muted until the last guard
/// drops and never leak the muted state.
#[test]
fn overlapping_mute_guards_dropped_out_of_order_stay_balanced() {
    use std::sync::atomic::AtomicUsize;
    use tracing_subscriber::fmt::MakeWriter as _;

    let depth = Arc::new(AtomicUsize::new(0));
    let gate = crate::log_gate::SwitchableMakeWriter::new(Arc::clone(&depth), std::io::sink);

    let first = crate::log_gate::MuteGuard::on(Arc::clone(&depth));
    let second = crate::log_gate::MuteGuard::on(Arc::clone(&depth));
    assert_eq!(depth.load(Ordering::Acquire), 2);
    assert!(matches!(
        gate.make_writer(),
        crate::log_gate::SwitchableWriter::Muted
    ));

    // Drop in FIFO (non-LIFO) order: `second` is still alive, so the gate must remain muted.
    drop(first);
    assert_eq!(depth.load(Ordering::Acquire), 1);
    assert!(matches!(
        gate.make_writer(),
        crate::log_gate::SwitchableWriter::Muted
    ));

    drop(second);
    assert_eq!(depth.load(Ordering::Acquire), 0);
    assert!(matches!(
        gate.make_writer(),
        crate::log_gate::SwitchableWriter::Active { .. }
    ));
}

/// The global `log_gate::mute()` RAII guard silences `stderr_make_writer()` until dropped.
#[test]
fn global_mute_guard_restores_flag_on_drop() {
    use std::io::Write as _;
    use tracing_subscriber::fmt::MakeWriter as _;

    let _lock = GLOBAL_MUTE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let first = crate::log_gate::mute();
    let second = crate::log_gate::mute();
    let writer = crate::log_gate::stderr_make_writer().make_writer();
    assert!(
        matches!(writer, crate::log_gate::SwitchableWriter::Muted),
        "stderr_make_writer must return Muted while guards are held"
    );
    drop(first);
    assert!(
        matches!(
            crate::log_gate::stderr_make_writer().make_writer(),
            crate::log_gate::SwitchableWriter::Muted
        ),
        "stderr_make_writer must stay Muted until all overlapping guards drop"
    );
    drop(second);

    let mut active = crate::log_gate::stderr_make_writer().make_writer();
    assert!(
        matches!(active, crate::log_gate::SwitchableWriter::Active { .. }),
        "stderr_make_writer must resume Active once last guard drops"
    );
    active.flush().expect("flush active");
}
