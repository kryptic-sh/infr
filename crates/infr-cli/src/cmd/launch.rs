//! `infr launch`: start `infr serve` on a loopback port and open a coding harness pointed at it.

use super::serve::{ReadyServer, prepare_server};
use crate::cli::LaunchHarness;
use crate::*;
use std::ffi::{OsStr, OsString};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

/// Slots `infr launch` serves with when `--slots` is unset: a side request or delegated subagent
/// takes a slot of its own instead of evicting the main conversation's prefix cache.
const DEFAULT_SLOTS: usize = 2;

/// The reply budget `infr launch claude` gives Claude Code. Its own default counts as 20,000
/// tokens and leaves too little room in a small context for its first request; 4,096 leaves about
/// 12,000 tokens of work at 32,768 tokens of context (docs/server.md, "Using Claude Code").
const CLAUDE_CODE_MAX_OUTPUT_TOKENS: usize = 4096;

/// Default output-token reservation for OpenCode's model `limit.output` (required alongside
/// `limit.context`), clamped below the slot context so compaction does not fire immediately.
const OPENCODE_MAX_OUTPUT_TOKENS: usize = 4096;

/// Placeholder API key for harnesses that require an API key variable when `serve.api_keys` is
/// unset; the server ignores it while no key is configured.
const PLACEHOLDER_API_KEY: &str = "unused";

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

/// RAII temporary directory holding a generated `XDG_CONFIG_HOME` overlay (used by `hrdr`, which
/// resolves endpoints strictly from `[providers.<name>]` in `config.toml`).
struct TempConfigDir(PathBuf);

impl TempConfigDir {
    fn new(tag: &str) -> anyhow::Result<Self> {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("infr-{tag}-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir)
            .with_context(|| format!("creating temp config dir {}", dir.display()))?;
        Ok(Self(dir))
    }
}

impl Drop for TempConfigDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Resolved launch invocation for the child harness.
struct LaunchSpec {
    args: Vec<OsString>,
    env: Vec<(&'static str, OsString)>,
    _temp_dir: Option<TempConfigDir>,
}

/// The slot count `infr launch` serves with: [`DEFAULT_SLOTS`] when unset, else the caller's value
/// (at least one).
fn resolve_slots(parallel: Option<usize>) -> usize {
    parallel.unwrap_or(DEFAULT_SLOTS).max(1)
}

/// The first configured `serve.api_keys` entry, if any: what the launched harness presents to the
/// embedded server.
fn api_key_of(cfg: &Config) -> Option<&str> {
    cfg.serve
        .api_keys
        .iter()
        .flatten()
        .map(String::as_str)
        .find(|key| !key.is_empty())
}

/// True when `args` already contains any CLI flag in `names` (exact or `--flag=...`).
fn has_cli_flag(args: &[OsString], names: &[&str]) -> bool {
    args.iter().filter_map(|a| a.to_str()).any(|arg| {
        names.iter().any(|flag| {
            arg.strip_prefix(flag)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('='))
        })
    })
}

/// Environment variables `infr launch claude` gives Claude Code: connection to the embedded
/// server, served model, and client-side limits (docs/server.md, "Using Claude Code").
fn claude_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
) -> Vec<(&'static str, OsString)> {
    let api_key = api_key
        .filter(|key| !key.is_empty())
        .unwrap_or(PLACEHOLDER_API_KEY);
    let mut env = vec![
        (
            "ANTHROPIC_BASE_URL",
            OsString::from(format!("http://{addr}")),
        ),
        ("ANTHROPIC_API_KEY", OsString::from(api_key)),
        ("ANTHROPIC_MODEL", OsString::from(model_id)),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", OsString::from(model_id)),
        (
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS",
            OsString::from(CLAUDE_CODE_MAX_OUTPUT_TOKENS.to_string()),
        ),
        (
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
            OsString::from("1"),
        ),
    ];
    if let Some(ctx) = ctx_per_slot {
        env.push((
            "CLAUDE_CODE_MAX_CONTEXT_TOKENS",
            OsString::from(ctx.to_string()),
        ));
    }
    env
}

/// JSON string passed via `OPENCODE_CONFIG_CONTENT` defining the `infr` OpenAI-compatible
/// provider and model entry for `opencode`.
fn opencode_config_json(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    max_reply_tokens: u32,
) -> String {
    let api_key = api_key
        .filter(|key| !key.is_empty())
        .unwrap_or(PLACEHOLDER_API_KEY);
    let mut model_entry = serde_json::Map::new();
    model_entry.insert(
        "name".to_string(),
        serde_json::Value::String(model_id.to_string()),
    );
    if let Some(ctx) = ctx_per_slot {
        let half_ctx = (ctx / 2).max(1);
        let output = OPENCODE_MAX_OUTPUT_TOKENS
            .min(half_ctx)
            .min((max_reply_tokens as usize).max(1))
            .max(1);
        model_entry.insert(
            "limit".to_string(),
            serde_json::json!({
                "context": ctx,
                "output": output,
            }),
        );
    }
    let mut models = serde_json::Map::new();
    models.insert(model_id.to_string(), serde_json::Value::Object(model_entry));
    serde_json::json!({
        "$schema": "https://opencode.ai/config.json",
        "model": format!("infr/{model_id}"),
        "provider": {
            "infr": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "infr",
                "options": {
                    "baseURL": format!("http://{addr}/v1"),
                    "apiKey": api_key,
                },
                "models": models,
            }
        }
    })
    .to_string()
}

/// Environment variables for `opencode`.
fn opencode_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    max_reply_tokens: u32,
) -> Vec<(&'static str, OsString)> {
    vec![(
        "OPENCODE_CONFIG_CONTENT",
        OsString::from(opencode_config_json(
            model_id,
            addr,
            api_key,
            ctx_per_slot,
            max_reply_tokens,
        )),
    )]
}

/// Arguments for `opencode`, prepending `-m infr/<model_id>` unless the caller already passed
/// `-m` or `--model`.
fn opencode_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 2);
    if !has_cli_flag(harness_args, &["-m", "--model"]) {
        args.push(OsString::from("-m"));
        args.push(OsString::from(format!("infr/{model_id}")));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// Format a `key=value` TOML override for `codex -c`, quoting `value` as a TOML string so model
/// names containing `:`, `/`, or whitespace are never misparsed.
fn codex_string_override(key: &str, value: &str) -> OsString {
    OsString::from(format!("{key}={}", toml::Value::String(value.to_string())))
}

/// Environment variables for `codex`: `OPENAI_API_KEY` set to the first configured `serve.api_keys`
/// entry, or a placeholder the unauthenticated embedded server ignores.
fn codex_env(api_key: Option<&str>) -> Vec<(&'static str, OsString)> {
    let api_key = api_key
        .filter(|key| !key.is_empty())
        .unwrap_or(PLACEHOLDER_API_KEY);
    vec![("OPENAI_API_KEY", OsString::from(api_key))]
}

/// Arguments for `codex`, prepending `-c` config overrides pointing the `infr` provider at the
/// embedded `/v1` Responses endpoint without mutating `~/.codex/config.toml`. Skips `-c model=…`
/// when the caller already passed `-m` or `--model` after `--`.
fn codex_args(
    model_id: &str,
    addr: SocketAddr,
    ctx_per_slot: Option<usize>,
    harness_args: &[OsString],
) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 14);
    let mut push_cfg = |kv: OsString| {
        args.push(OsString::from("-c"));
        args.push(kv);
    };
    push_cfg(codex_string_override("model_provider", "infr"));
    push_cfg(codex_string_override("model_providers.infr.name", "infr"));
    push_cfg(codex_string_override(
        "model_providers.infr.base_url",
        &format!("http://{addr}/v1"),
    ));
    push_cfg(codex_string_override(
        "model_providers.infr.wire_api",
        "responses",
    ));
    push_cfg(codex_string_override(
        "model_providers.infr.env_key",
        "OPENAI_API_KEY",
    ));
    if !has_cli_flag(harness_args, &["-m", "--model"]) {
        push_cfg(codex_string_override("model", model_id));
    }
    if let Some(ctx) = ctx_per_slot {
        push_cfg(OsString::from(format!("model_context_window={ctx}")));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// Resolve the caller's existing `hrdr` configuration directory (`$XDG_CONFIG_HOME/hrdr`, or
/// `~/.config/hrdr` when unset or relative).
fn hrdr_source_config_dir(xdg_config_home: Option<&OsStr>, home: Option<&Path>) -> Option<PathBuf> {
    let base = match xdg_config_home
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        Some(p) => p,
        None => home?.join(".config"),
    };
    Some(base.join("hrdr"))
}

/// Build `hrdr`'s `config.toml` content, preserving any existing user settings while pointing
/// `[providers.local]` at the ephemeral loopback endpoint. Any `[providers.infr]` alias entry is
/// removed because `hrdr` rejects defining both `local` and `infr`.
fn hrdr_config_toml(
    existing: Option<&str>,
    model_id: &str,
    addr: SocketAddr,
    ctx_per_slot: Option<usize>,
) -> anyhow::Result<String> {
    let mut root = match existing {
        Some(text) => toml::from_str::<toml::Table>(text)
            .context("parsing existing hrdr config.toml for launch overlay")?,
        None => toml::Table::new(),
    };
    let providers_val = root
        .entry("providers")
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    let providers = providers_val
        .as_table_mut()
        .ok_or_else(|| anyhow::anyhow!("existing hrdr config.toml has a non-table `providers`"))?;
    providers.remove("infr");

    let mut local = toml::Table::new();
    local.insert(
        "base_url".to_string(),
        toml::Value::String(format!("http://{addr}/v1")),
    );
    local.insert("remote".to_string(), toml::Value::Boolean(false));
    local.insert(
        "key_env".to_string(),
        toml::Value::String("HRDR_API_KEY".to_string()),
    );
    local.insert(
        "model".to_string(),
        toml::Value::String(model_id.to_string()),
    );
    if let Some(ctx) = ctx_per_slot {
        let ctx_i64 =
            i64::try_from(ctx).context("slot context window exceeds TOML integer range")?;
        local.insert("context_window".to_string(), toml::Value::Integer(ctx_i64));
    }
    providers.insert("local".to_string(), toml::Value::Table(local));
    toml::to_string(&root).context("serializing hrdr launch config.toml")
}

/// Best-effort link (or file copy fallback) of an entry from the user's real `hrdr` config dir
/// into the temporary overlay directory so `auth.json`, `themes/`, `AGENTS.md`, etc. stay visible.
fn link_config_entry(src: &Path, dst: &Path) {
    #[cfg(unix)]
    {
        let _ = std::os::unix::fs::symlink(src, dst);
    }
    #[cfg(windows)]
    {
        if src.is_dir() {
            let _ = std::os::windows::fs::symlink_dir(src, dst);
        } else if std::os::windows::fs::symlink_file(src, dst).is_err() {
            let _ = std::fs::copy(src, dst);
        }
    }
}

/// Arguments for `hrdr`, prepending `--model local://<model_id>` unless the caller already passed
/// `--model` (explicit `--model` outranks `auto_resume` in `hrdr`).
fn hrdr_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 2);
    if !has_cli_flag(harness_args, &["--model"]) {
        args.push(OsString::from("--model"));
        args.push(OsString::from(format!("local://{model_id}")));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// Prepare `hrdr`'s temporary `XDG_CONFIG_HOME` overlay, environment, and CLI args.
///
/// `hrdr` has no `--base-url` flag or `$HRDR_BASE_URL` env var by design: endpoints belong to
/// `[providers.<name>]` in `$XDG_CONFIG_HOME/hrdr/config.toml`.
fn prepare_hrdr_launch(
    source_config_dir: Option<&Path>,
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    harness_args: &[OsString],
) -> anyhow::Result<LaunchSpec> {
    let temp = TempConfigDir::new("launch-hrdr")?;
    let overlay_dir = temp.0.join("hrdr");
    std::fs::create_dir_all(&overlay_dir)
        .with_context(|| format!("creating {}", overlay_dir.display()))?;

    let mut existing_toml = None;
    if let Some(src_dir) = source_config_dir
        && src_dir.is_dir()
    {
        if let Ok(entries) = std::fs::read_dir(src_dir) {
            for entry in entries.flatten() {
                let name = entry.file_name();
                if name == "config.toml" {
                    continue;
                }
                link_config_entry(&entry.path(), &overlay_dir.join(name));
            }
        }
        let cfg_path = src_dir.join("config.toml");
        if cfg_path.is_file() {
            existing_toml = Some(
                std::fs::read_to_string(&cfg_path)
                    .with_context(|| format!("reading {}", cfg_path.display()))?,
            );
        }
    }

    let rendered = hrdr_config_toml(existing_toml.as_deref(), model_id, addr, ctx_per_slot)?;
    let out_cfg = overlay_dir.join("config.toml");
    std::fs::write(&out_cfg, rendered).with_context(|| format!("writing {}", out_cfg.display()))?;

    let mut env = vec![
        ("XDG_CONFIG_HOME", temp.0.as_os_str().to_os_string()),
        ("HRDR_MODEL", OsString::from(format!("local://{model_id}"))),
    ];
    if let Some(key) = api_key.filter(|k| !k.is_empty()) {
        env.push(("HRDR_API_KEY", OsString::from(key)));
    }
    Ok(LaunchSpec {
        args: hrdr_args(model_id, harness_args),
        env,
        _temp_dir: Some(temp),
    })
}

/// Build the launch environment and arguments for `harness`.
fn prepare_harness_launch(
    harness: LaunchHarness,
    model_id: &str,
    addr: SocketAddr,
    cfg: &Config,
    ctx_per_slot: Option<usize>,
    harness_args: &[OsString],
) -> anyhow::Result<LaunchSpec> {
    let api_key = api_key_of(cfg);
    match harness {
        LaunchHarness::Claude => Ok(LaunchSpec {
            args: harness_args.to_vec(),
            env: claude_env(model_id, addr, api_key, ctx_per_slot),
            _temp_dir: None,
        }),
        LaunchHarness::Codex => Ok(LaunchSpec {
            args: codex_args(model_id, addr, ctx_per_slot, harness_args),
            env: codex_env(api_key),
            _temp_dir: None,
        }),
        LaunchHarness::Hrdr => {
            let xdg = std::env::var_os("XDG_CONFIG_HOME");
            let home = infr_plat::paths::home_dir();
            let src_dir = hrdr_source_config_dir(xdg.as_deref(), home.as_deref());
            prepare_hrdr_launch(
                src_dir.as_deref(),
                model_id,
                addr,
                api_key,
                ctx_per_slot,
                harness_args,
            )
        }
        LaunchHarness::Opencode => Ok(LaunchSpec {
            args: opencode_args(model_id, harness_args),
            env: opencode_env(
                model_id,
                addr,
                api_key,
                ctx_per_slot,
                cfg.serve.max_reply_tokens,
            ),
            _temp_dir: None,
        }),
    }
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
    // Silence all tracing output from the embedded server while the child harness owns the
    // terminal, and restore it once the child exits and the server drains.
    let _mute = crate::log_gate::mute();
    let wait = match command.spawn() {
        Ok(mut child) => wait_for_child(&mut child),
        Err(e) => Err(e),
    };
    let _ = stop.send(());
    let served = rt.block_on(server);
    drop(_mute);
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
        harness_args,
    )?;
    let resolved_bin = bin.unwrap_or_else(|| Path::new(harness.default_bin()));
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
        harness = %harness.default_bin(),
        model = %model_id,
        %addr,
        slots = n_slots,
        ctx_per_slot,
        "infr launch {}: serving on http://{addr}; starting `{}`",
        harness.default_bin(),
        resolved_bin.display()
    );
    let mut command = launch_command(resolved_bin, &spec.args, &spec.env);
    let status = run_with_server(&mut command, harness, resolved_bin, stop_tx, server, &rt)?;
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
