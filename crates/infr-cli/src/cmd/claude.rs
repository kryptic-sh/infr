//! `infr claude`: start `infr serve` on a loopback port and open Claude Code pointed at it.

use super::serve::{ReadyServer, prepare_server};
use crate::*;
use std::ffi::OsString;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

/// Slots `infr claude` serves with when `--slots` is unset: a side request (a tool search or a
/// summarising call) takes a slot of its own instead of evicting the conversation's prefix cache.
const DEFAULT_SLOTS: usize = 2;

/// The reply budget `infr claude` gives Claude Code. Its own default counts as 20,000 tokens and
/// leaves too little room in a small context for its first request; 4,096 leaves about 12,000
/// tokens of work at 32,768 tokens of context (docs/server.md, "Using Claude Code").
const CLAUDE_CODE_MAX_OUTPUT_TOKENS: usize = 4096;

/// The key Claude Code sends when the server sets none of its own (`serve.api_keys` unset): Claude
/// Code expects the variable to be set, and the server ignores it while no key is configured.
const PLACEHOLDER_API_KEY: &str = "unused";

/// `infr claude`'s exit status once Claude Code has exited non-zero: `main` returns it as the
/// command's own, without printing an error of its own.
#[derive(Debug, Clone, Copy)]
pub struct ClaudeExit(pub i32);

impl std::fmt::Display for ClaudeExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Claude Code exited with status {}", self.0)
    }
}

impl std::error::Error for ClaudeExit {}

/// The slot count `infr claude` serves with: [`DEFAULT_SLOTS`] when unset, else the caller's value
/// (at least one).
fn resolve_slots(parallel: Option<usize>) -> usize {
    parallel.unwrap_or(DEFAULT_SLOTS).max(1)
}

/// The environment `infr claude` gives its child: Claude Code's connection to the embedded server,
/// the served model, and its client-side limits (docs/server.md, "Using Claude Code").
fn claude_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
) -> Vec<(&'static str, String)> {
    let api_key = api_key
        .filter(|key| !key.is_empty())
        .unwrap_or(PLACEHOLDER_API_KEY);
    let mut env = vec![
        ("ANTHROPIC_BASE_URL", format!("http://{addr}")),
        ("ANTHROPIC_API_KEY", api_key.to_string()),
        ("ANTHROPIC_MODEL", model_id.to_string()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", model_id.to_string()),
        (
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
            CLAUDE_CODE_MAX_OUTPUT_TOKENS.to_string(),
        ),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".to_string()),
    ];
    if let Some(ctx) = ctx_per_slot {
        env.push(("CLAUDE_CODE_MAX_CONTEXT_TOKENS", ctx.to_string()));
    }
    env
}

/// The first configured `serve.api_keys` entry, if any: what Claude Code presents to the embedded
/// server.
fn api_key_of(cfg: &Config) -> Option<&str> {
    cfg.serve
        .api_keys
        .iter()
        .flatten()
        .map(String::as_str)
        .find(|key| !key.is_empty())
}

/// The command that runs Claude Code with the trailing arguments and the embedded server's
/// environment overlaid on the caller's own.
fn claude_command(bin: &Path, args: &[OsString], env: &[(&str, String)]) -> Command {
    let mut command = Command::new(bin);
    command.args(args);
    for (key, value) in env {
        command.env(*key, value.as_str());
    }
    command
}

/// `status` as an exit code: the child's own, or `128 + signal` on Unix when a signal ended it.
fn exit_code(status: ExitStatus) -> i32 {
    if let Some(code) = status.code() {
        return code;
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        128 + status.signal().unwrap_or(1)
    }
    #[cfg(not(unix))]
    {
        1
    }
}

/// Wait for `child` to exit. Once the process has been signalled, give the child a short grace to
/// leave on its own and then end it, so Ctrl-C or a kill of `infr claude` never leaves Claude Code
/// running behind the exiting wrapper.
fn wait_for_child(child: &mut Child) -> std::io::Result<ExitStatus> {
    /// How long a signalled wrapper lets its child finish before ending it.
    const SHUTDOWN_GRACE: Duration = Duration::from_secs(5);
    const POLL: Duration = Duration::from_millis(50);
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(status);
        }
        if infr_core::shutdown::shutdown_requested() {
            let deadline = Instant::now() + SHUTDOWN_GRACE;
            while Instant::now() < deadline {
                if let Some(status) = child.try_wait()? {
                    return Ok(status);
                }
                std::thread::sleep(POLL);
            }
            let _ = child.kill();
            return child.wait();
        }
        std::thread::sleep(POLL);
    }
}

/// Run `command` while `server` runs on `rt`, wait for the child, then ask the server to stop
/// through `stop` and wait for it to drain — whichever way the child ended.
fn run_with_server(
    command: &mut Command,
    bin: &Path,
    stop: tokio::sync::oneshot::Sender<()>,
    server: tokio::task::JoinHandle<anyhow::Result<()>>,
    rt: &tokio::runtime::Runtime,
) -> anyhow::Result<ExitStatus> {
    let wait = match command.spawn() {
        Ok(mut child) => wait_for_child(&mut child),
        Err(e) => Err(e),
    };
    let _ = stop.send(());
    let served = rt.block_on(server);
    let status = match wait {
        Ok(status) => status,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            anyhow::bail!(
                "could not start Claude Code: `{}` was not found on PATH — install Claude Code \
                 from https://code.claude.com, or pass its path with `--claude-bin` (or set \
                 `INFR_CLAUDE_BIN`)",
                bin.display()
            );
        }
        Err(e) => {
            return Err(
                anyhow::Error::new(e).context(format!("running Claude Code `{}`", bin.display()))
            );
        }
    };
    let served = served.map_err(|e| anyhow::anyhow!("the embedded server task failed: {e}"))?;
    served?;
    Ok(status)
}

pub fn cmd_claude(
    model: &str,
    port: Option<u16>,
    parallel: Option<usize>,
    claude_bin: &Path,
    claude_args: &[OsString],
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    if let Some(path) = cfg.chat.template_file.as_deref() {
        infr_chat::load_template_file(path)?;
    }
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port.unwrap_or(0));
    infr_server::check_serve_config(cfg, bind_addr)?;
    if resolve_slots(parallel) == 1 {
        tracing::warn!(
            "note: one slot: a side request takes the only slot and evicts the conversation's \
             prefix cache; --slots 2 or more avoids that"
        );
    }
    let ready = prepare_server(model, parallel, DEFAULT_SLOTS, cfg, specified)?;
    if ready.model_id.starts_with("claude-") {
        tracing::warn!(
            model = %ready.model_id,
            "the served model's name starts with `claude-`, which Claude Code treats as one of \
             its own"
        );
    }
    let rt = tokio::runtime::Runtime::new()?;
    let listener = rt
        .block_on(tokio::net::TcpListener::bind(bind_addr))
        .with_context(|| format!("binding {bind_addr}"))?;
    let addr = listener.local_addr().context("reading the bound address")?;
    let ctx_per_slot = ready.generator.status().ctx_per_slot;
    if ctx_per_slot.is_none() {
        tracing::warn!(
            "the model did not report a context per slot; Claude Code will assume its own \
             default rather than the served slot's context"
        );
    }
    let env = claude_env(&ready.model_id, addr, api_key_of(cfg), ctx_per_slot);
    let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
    let stop = async move {
        let _ = stop_rx.await;
    };
    let ReadyServer {
        generator,
        model_id,
        n_slots,
        ..
    } = ready;
    let server = rt.spawn(infr_server::serve_listener_with_shutdown(
        generator,
        model_id.clone(),
        listener,
        n_slots,
        cfg.clone(),
        stop,
    ));
    tracing::info!(
        model = %model_id,
        %addr,
        slots = n_slots,
        ctx_per_slot,
        "infr claude: serving on http://{addr}; starting `{}`",
        claude_bin.display()
    );
    let mut command = claude_command(claude_bin, claude_args, &env);
    let status = run_with_server(&mut command, claude_bin, stop_tx, server, &rt)?;
    if status.success() {
        Ok(())
    } else {
        Err(ClaudeExit(exit_code(status)).into())
    }
}

#[cfg(test)]
#[path = "claude_tests.rs"]
mod tests;
