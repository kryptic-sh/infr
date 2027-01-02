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
    let rendered = hrdr_config_toml(
        Some(existing),
        "Qwen3-8B-Q4_K_M",
        addr,
        Some(32768),
        131_072,
    )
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

/// Each input that can bind the reply budget does: the half-context clamp, `HRDR_MAX_TOKENS`, and
/// `serve.max_reply_tokens`.
#[test]
fn hrdr_overlay_writes_max_tokens_clamped_by_context_and_reply_budget() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let max_tokens = |ctx_per_slot: Option<usize>, max_reply_tokens: u32| {
        let rendered = hrdr_config_toml(None, "m", addr, ctx_per_slot, max_reply_tokens)
            .expect("renders config.toml");
        let parsed: toml::Table = toml::from_str(&rendered).expect("valid TOML");
        assert!(
            !parsed["providers"]["local"]
                .as_table()
                .expect("local table")
                .contains_key("max_tokens"),
            "max_tokens belongs at the top level, not under [providers.local]"
        );
        parsed
            .get("max_tokens")
            .cloned()
            .expect("max_tokens is always written")
    };

    // Half of an 8,192-token slot context is below HRDR_MAX_TOKENS.
    assert_eq!(max_tokens(Some(8192), 131_072), toml::Value::Integer(4096));
    // A slot wide enough leaves HRDR_MAX_TOKENS binding.
    assert_eq!(max_tokens(Some(32768), 131_072), toml::Value::Integer(8192));
    // A smaller serve.max_reply_tokens binds over both.
    assert_eq!(max_tokens(Some(32768), 1024), toml::Value::Integer(1024));
}

/// A reply budget the user's own config already sets is left alone.
#[test]
fn hrdr_overlay_keeps_a_user_set_max_tokens() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let rendered = hrdr_config_toml(Some("max_tokens = 1000\n"), "m", addr, Some(8192), 1024)
        .expect("renders config.toml");
    let parsed: toml::Table = toml::from_str(&rendered).expect("valid TOML");
    assert_eq!(parsed["max_tokens"], toml::Value::Integer(1000));
}

/// Without a reported slot context the half-context clamp has nothing to bind it, so the cap is
/// `HRDR_MAX_TOKENS` clamped by `serve.max_reply_tokens`.
#[test]
fn hrdr_overlay_writes_max_tokens_without_a_slot_context() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let max_tokens = |max_reply_tokens: u32| {
        let rendered =
            hrdr_config_toml(None, "m", addr, None, max_reply_tokens).expect("renders config.toml");
        let parsed: toml::Table = toml::from_str(&rendered).expect("valid TOML");
        parsed["max_tokens"].clone()
    };
    assert_eq!(max_tokens(131_072), toml::Value::Integer(8192));
    assert_eq!(max_tokens(2048), toml::Value::Integer(2048));
}

/// `serve.max_reply_tokens = 0` means the server's own default, so every harness's reservation is
/// clamped by that budget rather than cut to one token.
#[test]
fn a_zero_reply_budget_means_the_server_default_for_every_harness() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    assert!(
        Config::default().serve.max_reply_tokens > 1,
        "the server default is a real reply budget"
    );

    let hrdr = |ctx_per_slot: Option<usize>| {
        let rendered =
            hrdr_config_toml(None, "m", addr, ctx_per_slot, 0).expect("renders config.toml");
        let parsed: toml::Table = toml::from_str(&rendered).expect("valid TOML");
        parsed["max_tokens"].clone()
    };
    assert_eq!(hrdr(Some(32768)), toml::Value::Integer(8192));
    assert_eq!(hrdr(None), toml::Value::Integer(8192));

    let opencode: serde_json::Value =
        serde_json::from_str(&opencode_config_json("m", addr, None, Some(32768), 0))
            .expect("valid JSON");
    assert_eq!(
        opencode["provider"]["infr"]["models"]["m"]["limit"]["output"],
        4096
    );

    let crush: serde_json::Value =
        serde_json::from_str(&crush_config_json("m", addr, Some(32768), 0)).expect("valid JSON");
    assert_eq!(
        crush["providers"]["infr"]["models"][0]["default_max_tokens"],
        4096
    );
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
        131_072,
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
    let written: toml::Table = toml::from_str(&written_toml).expect("written config.toml is TOML");
    assert_eq!(written["max_tokens"], toml::Value::Integer(8192));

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

/// Serializes tests that hand over the process's terminal so parallel `cargo test` threads do not
/// observe each other's guard.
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
        LaunchHarness::Aider,
        LaunchHarness::Goose,
        LaunchHarness::Qwen,
        LaunchHarness::Openhands,
        LaunchHarness::Hermes,
        LaunchHarness::Pi,
        LaunchHarness::Omp,
        LaunchHarness::Crush,
        LaunchHarness::Vibe,
        LaunchHarness::Exec,
    ] {
        let rt = tokio::runtime::Runtime::new().expect("a runtime");
        let stopped = Arc::new(AtomicBool::new(false));
        let flag = stopped.clone();
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = rt.spawn(async move {
            let _ = stop_rx.await;
            assert!(
                infr_core::progress::screen().is_handed_over(),
                "the terminal is the harness's until the server has stopped"
            );
            flag.store(true, Ordering::SeqCst);
            Ok::<(), anyhow::Error>(())
        });
        let mut command = exiting_command(7);
        let status = run_with_server(&mut command, harness, Path::new("sh"), stop_tx, server, &rt)
            .expect("the child ran and the server stopped");
        assert_eq!(exit_code(status), 7, "{harness:?}");
        assert!(!infr_core::progress::screen().is_handed_over());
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
        LaunchHarness::Aider,
        LaunchHarness::Goose,
        LaunchHarness::Qwen,
        LaunchHarness::Openhands,
        LaunchHarness::Hermes,
        LaunchHarness::Pi,
        LaunchHarness::Omp,
        LaunchHarness::Crush,
        LaunchHarness::Vibe,
        LaunchHarness::Exec,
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
        assert!(
            !infr_core::progress::screen().is_handed_over(),
            "a child that never started leaves the terminal with us"
        );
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

/// A generator no request ever reaches.
struct NeverAsked;
impl infr_server::ChatGenerator for NeverAsked {
    fn status(&self) -> infr_server::GeneratorStatus {
        infr_server::GeneratorStatus {
            backend: "cpu",
            device: None,
            ctx_per_slot: None,
            memory: None,
        }
    }

    fn vocab_size(&self) -> usize {
        1
    }

    fn chat(
        &self,
        _messages: &[infr_chat::ChatMessage],
        _tools: Option<&serde_json::Value>,
        _tool_choice: Option<&infr_chat::ToolChoice>,
        _params: &infr_server::GenParams,
        _cancel: &Arc<AtomicBool>,
        _on_delta: &mut dyn FnMut(infr_chat::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        anyhow::bail!("never asked")
    }
}

/// A harness that waits for its user sends nothing, for longer than any idle interval.
#[test]
fn the_launch_server_does_not_exit_for_idle() {
    let mut cfg = Config::default();
    cfg.serve.idle_exit_secs = 1;
    let rt = tokio::runtime::Runtime::new().expect("a runtime");
    let listener = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("a loopback listener");
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let mut server = rt.spawn(serve_harness(
        Arc::new(NeverAsked),
        "m".into(),
        listener,
        1,
        cfg,
        async move {
            let _ = stop_rx.await;
        },
    ));
    rt.block_on(async {
        tokio::time::timeout(Duration::from_secs(3), &mut server)
            .await
            .expect_err("the server exited while the harness was still there");
        stop_tx
            .send(())
            .expect("the server is listening for the stop");
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .expect("the server did not stop")
            .expect("join")
            .expect("serve");
    });
}

fn env_map(env: &[(&'static str, OsString)]) -> HashMap<&'static str, String> {
    env.iter()
        .map(|(k, v)| (*k, v.to_str().expect("UTF-8 env value").to_string()))
        .collect()
}

#[test]
fn every_harness_reports_expected_binary_cli_name_and_display_name() {
    let expected = [
        (LaunchHarness::Claude, "claude", "claude", "Claude Code"),
        (LaunchHarness::Codex, "codex", "codex", "Codex"),
        (LaunchHarness::Hrdr, "hrdr", "hrdr", "hrdr"),
        (LaunchHarness::Opencode, "opencode", "opencode", "opencode"),
        (LaunchHarness::Aider, "aider", "aider", "Aider"),
        (LaunchHarness::Goose, "goose", "goose", "Goose"),
        (LaunchHarness::Qwen, "qwen", "qwen", "Qwen Code"),
        (
            LaunchHarness::Openhands,
            "openhands",
            "openhands",
            "OpenHands",
        ),
        (LaunchHarness::Hermes, "hermes", "hermes", "Hermes Agent"),
        (LaunchHarness::Pi, "pi", "pi", "Pi"),
        (LaunchHarness::Omp, "omp", "omp", "Oh My Pi"),
        (LaunchHarness::Crush, "crush", "crush", "Crush"),
        (LaunchHarness::Vibe, "vibe", "vibe", "Mistral Vibe"),
        (LaunchHarness::Exec, "", "exec", "exec"),
    ];
    for (harness, bin, cli, display) in expected {
        assert_eq!(harness.default_bin(), bin, "{harness:?}");
        assert_eq!(harness.cli_name(), cli, "{harness:?}");
        assert_eq!(harness.display_name(), display, "{harness:?}");
    }
}

#[test]
fn aider_launch_sets_openai_env_and_model_flag_without_colliding_with_message_flag() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["hunter2".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Aider,
        "unsloth/Qwen3-8B-GGUF:Q4_K_M",
        addr,
        &cfg,
        Some(16384),
        &[OsString::from("-m"), OsString::from("fix bug")],
    )
    .expect("prepares aider launch");
    assert!(spec._temp_dir.is_none());
    assert_eq!(
        spec.args,
        [
            OsString::from("--model"),
            OsString::from("openai/unsloth/Qwen3-8B-GGUF:Q4_K_M"),
            OsString::from("-m"),
            OsString::from("fix bug"),
        ],
        "Aider's `-m` is `--message`, so `--model` must still be prepended"
    );
    let env = env_map(&spec.env);
    assert_eq!(env["OPENAI_API_BASE"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "hunter2");

    // Explicit `--model` in trailing args is not duplicated, and unset key uses placeholder.
    let overridden = prepare_harness_launch(
        LaunchHarness::Aider,
        "m",
        addr,
        &Config::default(),
        None,
        &[OsString::from("--model"), OsString::from("openai/other")],
    )
    .expect("prepares aider override");
    assert_eq!(
        overridden.args,
        [OsString::from("--model"), OsString::from("openai/other")]
    );
    assert_eq!(
        env_map(&overridden.env)["OPENAI_API_KEY"],
        PLACEHOLDER_API_KEY
    );
}

#[test]
fn goose_launch_sets_provider_host_without_v1_and_forwards_args() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let spec = prepare_harness_launch(
        LaunchHarness::Goose,
        "Qwen3-8B-Q4_K_M",
        addr,
        &Config::default(),
        Some(32768),
        &[OsString::from("session"), OsString::from("--name=local")],
    )
    .expect("prepares goose launch");
    assert!(spec._temp_dir.is_none());
    assert_eq!(
        spec.args,
        [OsString::from("session"), OsString::from("--name=local")]
    );
    let env = env_map(&spec.env);
    assert_eq!(env["GOOSE_PROVIDER"], "openai");
    assert_eq!(env["OPENAI_HOST"], "http://127.0.0.1:43117");
    assert_eq!(env["OPENAI_BASE_PATH"], "v1/chat/completions");
    assert_eq!(env["OPENAI_API_KEY"], PLACEHOLDER_API_KEY);
    assert_eq!(env["GOOSE_MODEL"], "Qwen3-8B-Q4_K_M");
}

#[test]
fn qwen_launch_sets_openai_and_qwen_model_env_and_forwards_args() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["qwen-key".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Qwen,
        "Qwen3-Coder-30B",
        addr,
        &cfg,
        Some(32768),
        &[OsString::from("-p"), OsString::from("hello")],
    )
    .expect("prepares qwen launch");
    assert!(spec._temp_dir.is_none());
    assert_eq!(spec.args, [OsString::from("-p"), OsString::from("hello")]);
    let env = env_map(&spec.env);
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "qwen-key");
    assert_eq!(env["OPENAI_MODEL"], "Qwen3-Coder-30B");
    assert_eq!(env["QWEN_MODEL"], "Qwen3-Coder-30B");
}

#[test]
fn openhands_launch_sets_llm_env_and_override_flag() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let spec = prepare_harness_launch(
        LaunchHarness::Openhands,
        "Qwen3-8B-Q4_K_M",
        addr,
        &Config::default(),
        Some(16384),
        &[OsString::from("--headless")],
    )
    .expect("prepares openhands launch");
    assert!(spec._temp_dir.is_none());
    assert_eq!(
        spec.args,
        [
            OsString::from("--override-with-envs"),
            OsString::from("--headless"),
        ]
    );
    let env = env_map(&spec.env);
    assert_eq!(env["LLM_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["LLM_API_KEY"], PLACEHOLDER_API_KEY);
    assert_eq!(env["LLM_MODEL"], "openai/Qwen3-8B-Q4_K_M");

    let dedup = prepare_harness_launch(
        LaunchHarness::Openhands,
        "m",
        addr,
        &Config::default(),
        None,
        &[OsString::from("--override-with-envs")],
    )
    .expect("prepares openhands dedup");
    assert_eq!(dedup.args, [OsString::from("--override-with-envs")]);
}

#[test]
fn hermes_launch_writes_yaml_overlay_sets_env_and_cleans_up() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let model = "org/model\"quoted\\name";
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["hermes-key".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Hermes,
        model,
        addr,
        &cfg,
        Some(32768),
        &[OsString::from("--quiet")],
    )
    .expect("prepares hermes launch");
    assert_eq!(
        spec.args,
        [
            OsString::from("--model"),
            OsString::from(model),
            OsString::from("--quiet"),
        ]
    );
    let env = env_map(&spec.env);
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "hermes-key");
    assert_eq!(env["OPENAI_MODEL"], model);

    let root = PathBuf::from(&env["HERMES_HOME"]);
    let yaml = std::fs::read_to_string(root.join("config.yaml")).expect("config.yaml");
    let lines: Vec<&str> = yaml.lines().collect();
    assert_eq!(lines[0], "model:");
    assert_eq!(lines[1], "  provider: custom");
    let default_val = lines[2].strip_prefix("  default: ").expect("default line");
    assert_eq!(
        serde_json::from_str::<String>(default_val).expect("valid YAML double-quoted scalar"),
        model
    );
    let url_val = lines[3]
        .strip_prefix("  base_url: ")
        .expect("base_url line");
    assert_eq!(
        serde_json::from_str::<String>(url_val).expect("valid YAML double-quoted scalar"),
        "http://127.0.0.1:43117/v1"
    );

    drop(spec);
    assert!(!root.exists(), "HERMES_HOME temp dir cleaned on drop");
}

#[test]
fn pi_launch_writes_models_json_overlay_sets_env_args_and_cleans_up() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let model = "unsloth/Qwen3\"8B";
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["pi-key".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Pi,
        model,
        addr,
        &cfg,
        Some(32768),
        &[OsString::from("--no-session")],
    )
    .expect("prepares pi launch");
    assert_eq!(
        spec.args,
        [
            OsString::from("--provider"),
            OsString::from("infr"),
            OsString::from("--model"),
            OsString::from(model),
            OsString::from("--no-session"),
        ]
    );
    let env = env_map(&spec.env);
    assert_eq!(env["INFR_API_KEY"], "pi-key");
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "pi-key");

    let root = PathBuf::from(&env["PI_CODING_AGENT_DIR"]);
    let raw = std::fs::read_to_string(root.join("models.json")).expect("models.json");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
    let provider = &parsed["providers"]["infr"];
    assert_eq!(provider["baseUrl"], "http://127.0.0.1:43117/v1");
    assert_eq!(provider["api"], "openai-completions");
    assert_eq!(provider["apiKey"], "INFR_API_KEY");
    let entry = &provider["models"][0];
    assert_eq!(entry["id"], model);
    assert_eq!(entry["name"], model);
    assert_eq!(entry["input"], serde_json::json!(["text"]));
    assert_eq!(entry["contextWindow"], 32768);

    // Without reported slot context, contextWindow is omitted rather than invented.
    let no_ctx = pi_models_json("m", addr, None);
    let parsed_no_ctx: serde_json::Value = serde_json::from_str(&no_ctx).expect("valid JSON");
    assert!(
        parsed_no_ctx["providers"]["infr"]["models"][0]
            .get("contextWindow")
            .is_none()
    );

    drop(spec);
    assert!(
        !root.exists(),
        "PI_CODING_AGENT_DIR temp dir cleaned on drop"
    );
}

#[test]
fn omp_launch_writes_models_yaml_overlay_sets_env_args_and_cleans_up() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let model = "unsloth/Qwen3\"8B";
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["omp-key".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Omp,
        model,
        addr,
        &cfg,
        Some(16384),
        &[OsString::from("--continue")],
    )
    .expect("prepares omp launch");
    assert_eq!(
        spec.args,
        [
            OsString::from("--model"),
            OsString::from(format!("infr/{model}")),
            OsString::from("--continue"),
        ]
    );
    let env = env_map(&spec.env);
    let root = PathBuf::from(&env["PI_CONFIG_DIR"]);
    assert_eq!(
        PathBuf::from(&env["PI_CODING_AGENT_DIR"]),
        root.join("agent")
    );
    assert_eq!(env["INFR_API_KEY"], "omp-key");
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "omp-key");
    assert_eq!(env["CUSTOM_OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["CUSTOM_OPENAI_API_KEY"], "omp-key");
    assert_eq!(env["CUSTOM_OPENAI_MODEL"], model);

    let yaml = std::fs::read_to_string(root.join("agent").join("models.yml")).expect("models.yml");
    let lines: Vec<&str> = yaml.lines().collect();
    assert_eq!(lines[0], "providers:");
    assert_eq!(lines[1], "  infr:");
    let url_val = lines[2].strip_prefix("    baseUrl: ").expect("baseUrl");
    assert_eq!(
        serde_json::from_str::<String>(url_val).expect("valid scalar"),
        "http://127.0.0.1:43117/v1"
    );
    assert_eq!(lines[3], "    api: openai-completions");
    assert_eq!(lines[4], "    apiKey: INFR_API_KEY");
    assert_eq!(lines[5], "    models:");
    let id_val = lines[6].strip_prefix("      - id: ").expect("id");
    assert_eq!(
        serde_json::from_str::<String>(id_val).expect("valid scalar"),
        model
    );
    let name_val = lines[7].strip_prefix("        name: ").expect("name");
    assert_eq!(
        serde_json::from_str::<String>(name_val).expect("valid scalar"),
        model
    );
    assert_eq!(lines[8], "        contextWindow: 16384");

    let no_ctx = omp_models_yaml("m", addr, None).expect("yaml without ctx");
    assert!(!no_ctx.contains("contextWindow"), "{no_ctx}");

    drop(spec);
    assert!(!root.exists(), "PI_CONFIG_DIR temp dir cleaned on drop");
}

#[test]
fn crush_launch_writes_json_overlay_with_offline_options_and_cleans_up() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let model = "org/model\"quoted";
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["crush-key".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Crush,
        model,
        addr,
        &cfg,
        Some(4096),
        &[OsString::from("--cwd"), OsString::from(".")],
    )
    .expect("prepares crush launch");
    assert_eq!(spec.args, [OsString::from("--cwd"), OsString::from(".")]);
    let env = env_map(&spec.env);
    assert_eq!(env["INFR_API_KEY"], "crush-key");
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "crush-key");

    let root = PathBuf::from(&env["XDG_CONFIG_HOME"]);
    let raw = std::fs::read_to_string(root.join("crush").join("crush.json")).expect("crush.json");
    let parsed: serde_json::Value = serde_json::from_str(&raw).expect("valid JSON");
    assert_eq!(parsed["options"]["disable_provider_auto_update"], true);
    assert_eq!(parsed["options"]["disable_metrics"], true);
    let provider = &parsed["providers"]["infr"];
    assert_eq!(provider["type"], "openai-compat");
    assert_eq!(provider["base_url"], "http://127.0.0.1:43117/v1");
    assert_eq!(provider["api_key"], "$INFR_API_KEY");
    let entry = &provider["models"][0];
    assert_eq!(entry["id"], model);
    assert_eq!(entry["name"], model);
    assert_eq!(entry["context_window"], 4096);
    assert_eq!(entry["default_max_tokens"], 2048);

    let no_ctx = crush_config_json("m", addr, None, 131_072);
    let parsed_no_ctx: serde_json::Value = serde_json::from_str(&no_ctx).expect("valid JSON");
    assert!(
        parsed_no_ctx["providers"]["infr"]["models"][0]
            .get("context_window")
            .is_none()
    );

    drop(spec);
    assert!(!root.exists(), "XDG_CONFIG_HOME temp dir cleaned on drop");
}

#[test]
fn vibe_launch_writes_toml_overlay_with_active_model_and_cleans_up() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let model = "org/model\"quoted\\path";
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["vibe-key".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Vibe,
        model,
        addr,
        &cfg,
        Some(32768),
        &[OsString::from("--auto-approve")],
    )
    .expect("prepares vibe launch");
    assert_eq!(spec.args, [OsString::from("--auto-approve")]);
    let env = env_map(&spec.env);
    assert_eq!(env["INFR_API_KEY"], "vibe-key");
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "vibe-key");

    let root = PathBuf::from(&env["VIBE_HOME"]);
    let raw = std::fs::read_to_string(root.join("config.toml")).expect("config.toml");
    let parsed: toml::Table = toml::from_str(&raw).expect("valid TOML");
    assert_eq!(
        parsed["active_model"],
        toml::Value::String(model.to_string())
    );
    let providers = parsed["providers"].as_array().expect("providers array");
    let provider = providers[0].as_table().expect("provider table");
    assert_eq!(provider["name"], toml::Value::String("infr".to_string()));
    assert_eq!(
        provider["api_base"],
        toml::Value::String("http://127.0.0.1:43117/v1".to_string())
    );
    assert_eq!(
        provider["api_key_env_var"],
        toml::Value::String("INFR_API_KEY".to_string())
    );
    assert_eq!(
        provider["api_style"],
        toml::Value::String("openai".to_string())
    );
    assert_eq!(
        provider["backend"],
        toml::Value::String("GENERIC".to_string())
    );
    let models = parsed["models"].as_array().expect("models array");
    let entry = models[0].as_table().expect("model table");
    assert_eq!(entry["name"], toml::Value::String(model.to_string()));
    assert_eq!(entry["provider"], toml::Value::String("infr".to_string()));
    assert_eq!(entry["alias"], toml::Value::String(model.to_string()));

    drop(spec);
    assert!(!root.exists(), "VIBE_HOME temp dir cleaned on drop");
}

#[test]
fn exec_resolves_trailing_command_or_bin_and_rejects_empty_before_server() {
    let trailing = [
        OsString::from("my-agent"),
        OsString::from("--flag"),
        OsString::from("val"),
    ];
    let (bin, args) = resolve_launch_target(LaunchHarness::Exec, None, &trailing)
        .expect("resolves command after --");
    assert_eq!(bin, Path::new("my-agent"));
    assert_eq!(args, &trailing[1..]);

    let (bin_override, args_override) =
        resolve_launch_target(LaunchHarness::Exec, Some(Path::new("/opt/tool")), &trailing)
            .expect("resolves --bin override");
    assert_eq!(bin_override, Path::new("/opt/tool"));
    assert_eq!(args_override, &trailing);

    let err = resolve_launch_target(LaunchHarness::Exec, None, &[])
        .expect_err("exec without --bin or trailing command fails");
    let msg = format!("{err:#}");
    assert!(msg.contains("infr launch exec"), "{msg}");
    assert!(msg.contains("--bin"), "{msg}");

    // `cmd_launch` must fail fast before loading a model or starting a server when `exec` has no command.
    let cfg = Arc::new(Config::default());
    let early_err = cmd_launch(
        LaunchHarness::Exec,
        "nonexistent-org/nonexistent-model-should-not-resolve",
        None,
        None,
        None,
        &[],
        &cfg,
        &PartialConfig::default(),
    )
    .expect_err("missing exec command fails before prepare_server");
    let early_msg = format!("{early_err:#}");
    assert!(early_msg.contains("infr launch exec"), "{early_msg}");
}

#[test]
fn exec_env_exports_openai_anthropic_and_infr_variables() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let mut cfg = Config::default();
    cfg.serve.api_keys = Some(vec!["exec-key".to_string()]);
    let spec = prepare_harness_launch(
        LaunchHarness::Exec,
        "Qwen3-8B-Q4_K_M",
        addr,
        &cfg,
        Some(32768),
        &[OsString::from("--help")],
    )
    .expect("prepares exec env");
    assert!(spec._temp_dir.is_none());
    assert_eq!(spec.args, [OsString::from("--help")]);
    let env = env_map(&spec.env);
    assert_eq!(env["OPENAI_BASE_URL"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_BASE"], "http://127.0.0.1:43117/v1");
    assert_eq!(env["OPENAI_API_KEY"], "exec-key");
    assert_eq!(env["OPENAI_MODEL"], "Qwen3-8B-Q4_K_M");
    assert_eq!(env["ANTHROPIC_BASE_URL"], "http://127.0.0.1:43117");
    assert_eq!(env["ANTHROPIC_AUTH_TOKEN"], "exec-key");
    assert_eq!(env["ANTHROPIC_API_KEY"], "exec-key");
    assert_eq!(env["ANTHROPIC_MODEL"], "Qwen3-8B-Q4_K_M");
    assert_eq!(env["INFR_BASE_URL"], "http://127.0.0.1:43117");
    assert_eq!(env["INFR_MODEL"], "Qwen3-8B-Q4_K_M");

    let default_env = env_map(&exec_env("m", addr, None));
    assert_eq!(default_env["OPENAI_API_KEY"], PLACEHOLDER_API_KEY);
    assert_eq!(default_env["ANTHROPIC_AUTH_TOKEN"], PLACEHOLDER_API_KEY);
    assert_eq!(default_env["ANTHROPIC_API_KEY"], PLACEHOLDER_API_KEY);
}

#[cfg(unix)]
#[test]
fn temp_config_dir_creates_owner_only_directory_and_removes_on_drop() {
    use std::os::unix::fs::PermissionsExt;

    let temp = TempConfigDir::new("perm-check").expect("creates temp config dir");
    let path = temp.0.clone();
    let mode = std::fs::metadata(&path)
        .expect("temp dir metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o700, "temp config dir must be owner-only (0700)");
    drop(temp);
    assert!(!path.exists(), "temp config dir removed on drop");
}

/// Muting the `SwitchableMakeWriter` silences all `tracing` output (even across in-flight writers)
/// while muted, and resumes emitting logs once unmuted.
#[test]
fn switchable_log_gate_emits_zero_bytes_while_muted_and_resumes() {
    use std::io::Write as _;
    use std::sync::Mutex;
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
    let screen = infr_core::progress::Screen::hidden();
    let gate =
        crate::log_gate::SwitchableMakeWriter::new(screen.clone(), BufMakeWriter(Arc::clone(&buf)));
    let subscriber = tracing_subscriber::fmt().with_writer(gate.clone()).finish();

    tracing::subscriber::with_default(subscriber, || {
        tracing::info!("before-mute");
        let mut inflight = gate.make_writer();

        let guard = screen.hand_over();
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

/// The process's hand-over silences `stderr_make_writer()` until the last guard drops, in
/// whatever order the guards go.
#[test]
fn handing_over_the_terminal_mutes_the_log_writer() {
    use std::io::Write as _;
    use tracing_subscriber::fmt::MakeWriter as _;

    let _lock = GLOBAL_MUTE_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let muted = || {
        matches!(
            crate::log_gate::stderr_make_writer().make_writer(),
            crate::log_gate::SwitchableWriter::Muted
        )
    };
    let first = infr_core::progress::hand_over_terminal();
    let second = infr_core::progress::hand_over_terminal();
    assert!(muted(), "muted while guards are held");
    drop(first);
    assert!(muted(), "muted until all overlapping guards drop");
    drop(second);

    let mut active = crate::log_gate::stderr_make_writer().make_writer();
    assert!(
        matches!(active, crate::log_gate::SwitchableWriter::Active { .. }),
        "stderr_make_writer must resume Active once last guard drops"
    );
    active.flush().expect("flush active");
}

#[test]
fn a_chat_harness_is_refused_an_embedding_only_model_and_exec_is_not() {
    let err = refuse_embedding_only(LaunchHarness::Claude, false)
        .expect_err("a chat harness has nothing to talk to");
    assert!(err.to_string().contains("/v1/embeddings"), "{err}");
    refuse_embedding_only(LaunchHarness::Exec, false).expect("exec may run an embedding client");
    refuse_embedding_only(LaunchHarness::Claude, true).expect("a generating model is served");
}
