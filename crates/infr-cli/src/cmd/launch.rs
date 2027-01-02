//! `infr launch`: start `infr serve` on a loopback port and open a coding harness pointed at it.

mod harnesses;

use super::serve::{ReadyServer, prepare_server};
use crate::cli::LaunchHarness;
use crate::*;
#[cfg(test)]
use harnesses::*;
use harnesses::{prepare_harness_launch, resolve_launch_target};
use std::ffi::OsString;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

/// Slots `infr launch` serves with when `--slots` is unset: a side request or delegated subagent
/// takes a slot of its own instead of evicting the main conversation's prefix cache.
const DEFAULT_SLOTS: usize = 2;

/// `infr launch`'s exit status once the child harness has exited non-zero: `main` returns `code`
/// as the command's own, without printing an extra error line.
#[derive(Debug, Clone, Copy)]
pub struct LaunchExit {
    pub harness: LaunchHarness,
    pub code: i32,
}

impl std::fmt::Display for LaunchExit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{} exited with status {}",
            self.harness.display_name(),
            self.code
        )
    }
}

impl std::error::Error for LaunchExit {}

/// The slot count `infr launch` serves with: [`DEFAULT_SLOTS`] when unset, else the caller's value
/// (at least one).
fn resolve_slots(parallel: Option<usize>) -> usize {
    parallel.unwrap_or(DEFAULT_SLOTS).max(1)
}

/// Refuse a chat harness on a model that cannot generate text, whose every turn would fail.
/// `exec` may run an embedding client, so it takes any model.
fn refuse_embedding_only(harness: LaunchHarness, generates: bool) -> anyhow::Result<()> {
    if generates || harness == LaunchHarness::Exec {
        return Ok(());
    }
    anyhow::bail!("{}", crate::chat_model::EMBEDDING_ONLY_REFUSAL)
}

/// Build the child [`Command`] with `args` and `env` overlaid on the caller's environment.
fn launch_command(bin: &Path, args: &[OsString], env: &[(&str, OsString)]) -> Command {
    let mut command = Command::new(bin);
    command.args(args);
    for (key, value) in env {
        command.env(*key, value);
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

/// Serve the harness until `stop`. `serve.idle_exit_secs` does not apply: an idle exit would take
/// the server from under a harness that is only waiting for its user.
async fn serve_harness(
    generator: Arc<dyn infr_server::ChatGenerator>,
    model_id: String,
    listener: tokio::net::TcpListener,
    n_slots: usize,
    mut cfg: Config,
    stop: impl std::future::Future<Output = ()> + Send + 'static,
) -> anyhow::Result<()> {
    cfg.serve.idle_exit_secs = 0;
    let cfg = Arc::new(cfg);
    infr_server::serve_listener_with_shutdown(generator, model_id, listener, n_slots, cfg, stop)
        .await
}

/// Wait for `child` to exit. Once the process has been signalled, give the child a short grace to
/// leave on its own and then end it, so Ctrl-C or a kill of `infr launch` never leaves the harness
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
    harness: LaunchHarness,
    bin: &Path,
    stop: tokio::sync::oneshot::Sender<()>,
    server: tokio::task::JoinHandle<anyhow::Result<()>>,
    rt: &tokio::runtime::Runtime,
) -> anyhow::Result<ExitStatus> {
    // Keep the embedded server's logs and progress bars off the terminal while the child harness
    // owns it, and restore them once the child exits and the server drains.
    let handover = infr_core::progress::hand_over_terminal();
    let wait = match command.spawn() {
        Ok(mut child) => wait_for_child(&mut child),
        Err(e) => Err(e),
    };
    let _ = stop.send(());
    let served = rt.block_on(server);
    drop(handover);
    let status = match wait {
        Ok(status) => status,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            anyhow::bail!(
                "could not start {}: `{}` was not found on PATH — pass its path with `--bin` \
                 (or set `INFR_LAUNCH_BIN`)",
                harness.display_name(),
                bin.display()
            );
        }
        Err(e) => {
            return Err(anyhow::Error::new(e).context(format!(
                "running {} `{}`",
                harness.display_name(),
                bin.display()
            )));
        }
    };
    let served = served.map_err(|e| anyhow::anyhow!("the embedded server task failed: {e}"))?;
    served?;
    Ok(status)
}

#[expect(
    clippy::too_many_arguments,
    reason = "CLI subcommand entry mirrors the clap variant fields directly"
)]
pub fn cmd_launch(
    harness: LaunchHarness,
    model: &str,
    port: Option<u16>,
    parallel: Option<usize>,
    bin: Option<&Path>,
    harness_args: &[OsString],
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    let (resolved_bin, forwarded_args) = resolve_launch_target(harness, bin, harness_args)?;
    if let Some(path) = cfg.chat.template_file.as_deref() {
        infr_chat::load_template_file(path)?;
    }
    let bind_addr = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port.unwrap_or(0));
    infr_server::check_serve_config(cfg, bind_addr)?;
    if resolve_slots(parallel) == 1 {
        tracing::warn!(
            "note: one slot: a side request or subagent takes the only slot and evicts the \
             conversation's prefix cache; --slots 2 or more avoids that"
        );
    }
    let ready = prepare_server(model, parallel, DEFAULT_SLOTS, cfg, specified)?;
    refuse_embedding_only(harness, ready.generates)?;
    if harness == LaunchHarness::Claude && ready.model_id.starts_with("claude-") {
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
            "the model did not report a context per slot; {} will assume its own default rather \
             than the served slot's context",
            harness.display_name()
        );
    }

    let spec = prepare_harness_launch(
        harness,
        &ready.model_id,
        addr,
        cfg,
        ctx_per_slot,
        forwarded_args,
    )?;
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
    let server = rt.spawn(serve_harness(
        generator,
        model_id.clone(),
        listener,
        n_slots,
        Config::clone(cfg),
        stop,
    ));
    tracing::info!(
        harness = %harness.cli_name(),
        model = %model_id,
        %addr,
        slots = n_slots,
        ctx_per_slot,
        "infr launch {}: serving on http://{addr}; starting `{}`",
        harness.cli_name(),
        resolved_bin.display()
    );
    let mut command = launch_command(&resolved_bin, &spec.args, &spec.env);
    let status = run_with_server(&mut command, harness, &resolved_bin, stop_tx, server, &rt)?;
    drop(spec);
    if status.success() {
        Ok(())
    } else {
        Err(LaunchExit {
            harness,
            code: exit_code(status),
        }
        .into())
    }
}

#[cfg(test)]
#[path = "launch_tests.rs"]
mod tests;
