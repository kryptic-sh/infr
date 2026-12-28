//! `infr claude`'s launcher pieces: the child's environment, its slot default, its command line,
//! its exit status, and the server stopping with it — none needs a model or a real Claude Code.

use super::*;
use crate::tests::resolve_cfg;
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
            .map(|(_, value)| value.as_str())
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

/// A configured key is passed on, so a keyed server accepts Claude Code; an empty one is no key.
#[test]
fn a_configured_server_key_is_passed_to_claude_code() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let key = |api_key: Option<&str>| {
        claude_env("m", addr, api_key, Some(4096))
            .into_iter()
            .find(|(name, _)| *name == "ANTHROPIC_API_KEY")
            .map(|(_, value)| value)
            .expect("ANTHROPIC_API_KEY is always set")
    };
    assert_eq!(key(Some("hunter2")), "hunter2");
    assert_eq!(key(Some("")), PLACEHOLDER_API_KEY);
    assert_eq!(key(None), PLACEHOLDER_API_KEY);
}

#[test]
fn the_first_configured_api_key_is_the_one_claude_code_presents() {
    let cfg = resolve_cfg(
        &[("INFR_API_KEYS", "alpha,bravo")],
        PartialConfig::default(),
        &[],
    );
    assert_eq!(api_key_of(&cfg), Some("alpha"));
    assert_eq!(api_key_of(&Config::default()), None);
}

/// The command carries the binary, the trailing Claude Code arguments and the environment `infr
/// claude` sets, over the caller's own environment left in place.
#[test]
fn claude_command_carries_the_args_and_environment() {
    let addr: SocketAddr = "127.0.0.1:43117".parse().expect("loopback addr");
    let env = claude_env("m", addr, Some("hunter2"), Some(8192));
    let args = [OsString::from("--version"), OsString::from("-p")];
    let command = claude_command(Path::new("/opt/claude"), &args, &env);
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

/// The child's exit code comes back only after the server has been told to stop and has ended.
#[test]
fn the_childs_exit_code_is_propagated_after_the_server_stops() {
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
    let status = run_with_server(&mut command, Path::new("sh"), stop_tx, server, &rt)
        .expect("the child ran and the server stopped");
    assert_eq!(exit_code(status), 7);
    assert!(
        stopped.load(Ordering::SeqCst),
        "the server was asked to stop when the child exited"
    );
}

/// A missing Claude Code binary is named with its fix, and the server still stops cleanly.
#[test]
fn a_missing_claude_binary_stops_the_server_and_names_the_fix() {
    let rt = tokio::runtime::Runtime::new().expect("a runtime");
    let stopped = Arc::new(AtomicBool::new(false));
    let flag = stopped.clone();
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let server = rt.spawn(async move {
        let _ = stop_rx.await;
        flag.store(true, Ordering::SeqCst);
        Ok::<(), anyhow::Error>(())
    });
    let missing = Path::new("infr-no-such-claude-binary");
    let mut command = Command::new(missing);
    let err = run_with_server(&mut command, missing, stop_tx, server, &rt)
        .expect_err("the binary does not exist");
    let message = format!("{err:#}");
    assert!(message.contains("not found"), "{message}");
    assert!(message.contains("--claude-bin"), "{message}");
    assert!(message.contains("INFR_CLAUDE_BIN"), "{message}");
    assert!(
        stopped.load(Ordering::SeqCst),
        "the server stopped cleanly when the child could not start"
    );
}
