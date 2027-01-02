//! Per-harness environment, CLI flags, and temporary config overlays for `infr launch`.

use crate::cli::LaunchHarness;
use crate::*;
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};

/// The reply budget `infr launch claude` gives Claude Code. Its own default counts as 20,000
/// tokens and leaves too little room in a small context for its first request; 4,096 leaves about
/// 12,000 tokens of work at 32,768 tokens of context (docs/server.md, "Using Claude Code").
const CLAUDE_CODE_MAX_OUTPUT_TOKENS: usize = 4096;

/// Default output-token reservation for OpenCode's model `limit.output` (required alongside
/// `limit.context`), clamped below the slot context so compaction does not fire immediately.
const OPENCODE_MAX_OUTPUT_TOKENS: usize = 4096;

/// Default output-token reservation for Charm Crush's model `default_max_tokens`, clamped below
/// the slot context.
const CRUSH_DEFAULT_MAX_TOKENS: usize = 4096;

/// Default reply budget written to hrdr's top-level `max_tokens`, mirroring the fallback hrdr's
/// own Anthropic path applies; the overlay clamps it to the slot context and `serve.max_reply_tokens`.
const HRDR_MAX_TOKENS: usize = 8192;

/// Placeholder API key for harnesses that require an API key variable when `serve.api_keys` is
/// unset; the server ignores it while no key is configured.
pub(super) const PLACEHOLDER_API_KEY: &str = "unused";

/// RAII temporary directory holding generated config overlays (`hrdr`, `hermes`, `pi`, `omp`,
/// `crush`, `vibe`).
pub(super) struct TempConfigDir(pub(super) PathBuf);

impl TempConfigDir {
    pub(super) fn new(tag: &str) -> anyhow::Result<Self> {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        const MAX_ATTEMPTS: usize = 64;

        let base = std::env::temp_dir();
        let pid = std::process::id();
        #[cfg(unix)]
        let builder = {
            use std::os::unix::fs::DirBuilderExt;
            let mut b = std::fs::DirBuilder::new();
            b.mode(0o700);
            b
        };
        #[cfg(not(unix))]
        let builder = std::fs::DirBuilder::new();

        for _ in 0..MAX_ATTEMPTS {
            let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = base.join(format!("infr-{tag}-{pid}-{seq}"));
            match builder.create(&dir) {
                Ok(()) => return Ok(Self(dir)),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(e)
                        .with_context(|| format!("creating temp config dir {}", dir.display()));
                }
            }
        }
        anyhow::bail!(
            "creating temp config dir under {} for `{tag}`: exceeded {MAX_ATTEMPTS} attempts",
            base.display()
        )
    }

    pub(super) fn write_file(&self, rel_path: &str, contents: &str) -> anyhow::Result<()> {
        let dst = self.0.join(rel_path);
        if let Some(parent) = dst.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        std::fs::write(&dst, contents).with_context(|| format!("writing {}", dst.display()))
    }
}

impl Drop for TempConfigDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Resolved launch invocation for the child harness.
pub(super) struct LaunchSpec {
    pub(super) args: Vec<OsString>,
    pub(super) env: Vec<(&'static str, OsString)>,
    pub(super) _temp_dir: Option<TempConfigDir>,
}

/// Resolve the binary path and the slice of user arguments forwarded to the harness.
///
/// For `LaunchHarness::Exec`, either `--bin` / `INFR_LAUNCH_BIN` or a command after `--` must be
/// provided; checked before loading a model or binding the embedded server.
pub(super) fn resolve_launch_target<'a>(
    harness: LaunchHarness,
    bin: Option<&'a Path>,
    harness_args: &'a [OsString],
) -> anyhow::Result<(PathBuf, &'a [OsString])> {
    let explicit_bin = bin.filter(|p| !p.as_os_str().is_empty());
    if harness == LaunchHarness::Exec {
        if let Some(path) = explicit_bin {
            return Ok((path.to_path_buf(), harness_args));
        }
        if let Some((cmd, rest)) = harness_args.split_first()
            && !cmd.is_empty()
        {
            return Ok((PathBuf::from(cmd), rest));
        }
        anyhow::bail!(
            "`infr launch exec` requires a command after `--` (for example: \
             `infr launch exec <MODEL> -- <CMD> [ARGS...]`) or via `--bin <CMD>` / \
             `INFR_LAUNCH_BIN`"
        );
    }
    let resolved =
        explicit_bin.map_or_else(|| PathBuf::from(harness.default_bin()), Path::to_path_buf);
    Ok((resolved, harness_args))
}

/// The first configured `serve.api_keys` entry, if any: what the launched harness presents to the
/// embedded server.
pub(super) fn api_key_of(cfg: &Config) -> Option<&str> {
    cfg.serve
        .api_keys
        .iter()
        .flatten()
        .map(String::as_str)
        .find(|key| !key.is_empty())
}

/// Effective API key passed to harnesses: the configured key if non-empty, else
/// [`PLACEHOLDER_API_KEY`].
pub(super) fn resolve_api_key(api_key: Option<&str>) -> &str {
    api_key
        .filter(|key| !key.is_empty())
        .unwrap_or(PLACEHOLDER_API_KEY)
}

/// True when `args` already contains any CLI flag in `names` (exact or `--flag=...`).
pub(super) fn has_cli_flag(args: &[OsString], names: &[&str]) -> bool {
    args.iter().filter_map(|a| a.to_str()).any(|arg| {
        names.iter().any(|flag| {
            arg.strip_prefix(flag)
                .is_some_and(|rest| rest.is_empty() || rest.starts_with('='))
        })
    })
}

/// The reply budget a harness reservation may use: `serve.max_reply_tokens`, where `0` (from a
/// config file or `--set`) means the server's own default — the `> 0` grammar `infr-server`'s
/// `max_reply_tokens` applies — and never a one-token reply.
fn resolve_reply_budget(max_reply_tokens: u32) -> u32 {
    match max_reply_tokens {
        0 => Config::default().serve.max_reply_tokens,
        cap => cap,
    }
}

/// Clamp a default output-token reservation below half the slot context and `max_reply_tokens`.
fn clamped_output_tokens(cap: usize, ctx_per_slot: usize, max_reply_tokens: u32) -> usize {
    let half_ctx = (ctx_per_slot / 2).max(1);
    cap.min(half_ctx)
        .min((resolve_reply_budget(max_reply_tokens) as usize).max(1))
        .max(1)
}

/// Environment variables `infr launch claude` gives Claude Code: connection to the embedded
/// server, served model, and client-side limits (docs/server.md, "Using Claude Code").
pub(super) fn claude_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
) -> Vec<(&'static str, OsString)> {
    let api_key = resolve_api_key(api_key);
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
pub(super) fn opencode_config_json(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    max_reply_tokens: u32,
) -> String {
    let api_key = resolve_api_key(api_key);
    let mut model_entry = serde_json::Map::new();
    model_entry.insert(
        "name".to_string(),
        serde_json::Value::String(model_id.to_string()),
    );
    if let Some(ctx) = ctx_per_slot {
        let output = clamped_output_tokens(OPENCODE_MAX_OUTPUT_TOKENS, ctx, max_reply_tokens);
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
pub(super) fn opencode_env(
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
pub(super) fn opencode_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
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
pub(super) fn codex_env(api_key: Option<&str>) -> Vec<(&'static str, OsString)> {
    vec![("OPENAI_API_KEY", OsString::from(resolve_api_key(api_key)))]
}

/// Arguments for `codex`, prepending `-c` config overrides pointing the `infr` provider at the
/// embedded `/v1` Responses endpoint without mutating `~/.codex/config.toml`. Skips `-c model=…`
/// when the caller already passed `-m` or `--model` after `--`.
pub(super) fn codex_args(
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
pub(super) fn hrdr_source_config_dir(
    xdg_config_home: Option<&OsStr>,
    home: Option<&Path>,
) -> Option<PathBuf> {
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
/// removed because `hrdr` rejects defining both `local` and `infr`. A top-level `max_tokens`
/// reply budget is written from the launch reservation unless the user's config already sets one.
pub(super) fn hrdr_config_toml(
    existing: Option<&str>,
    model_id: &str,
    addr: SocketAddr,
    ctx_per_slot: Option<usize>,
    max_reply_tokens: u32,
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

    if !root.contains_key("max_tokens") {
        let max_tokens = ctx_per_slot.map_or_else(
            || (HRDR_MAX_TOKENS as u32).min(resolve_reply_budget(max_reply_tokens)) as usize,
            |ctx| clamped_output_tokens(HRDR_MAX_TOKENS, ctx, max_reply_tokens),
        );
        let max_tokens_i64 = i64::try_from(max_tokens)
            .context("hrdr output reservation exceeds TOML integer range")?;
        root.insert(
            "max_tokens".to_string(),
            toml::Value::Integer(max_tokens_i64),
        );
    }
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
pub(super) fn hrdr_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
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
pub(super) fn prepare_hrdr_launch(
    source_config_dir: Option<&Path>,
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    max_reply_tokens: u32,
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

    let rendered = hrdr_config_toml(
        existing_toml.as_deref(),
        model_id,
        addr,
        ctx_per_slot,
        max_reply_tokens,
    )?;
    temp.write_file("hrdr/config.toml", &rendered)?;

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

/// Environment variables for `aider`.
pub(super) fn aider_env(addr: SocketAddr, api_key: Option<&str>) -> Vec<(&'static str, OsString)> {
    let base_url = format!("http://{addr}/v1");
    let key = resolve_api_key(api_key);
    vec![
        ("OPENAI_API_BASE", OsString::from(&base_url)),
        ("OPENAI_BASE_URL", OsString::from(base_url)),
        ("OPENAI_API_KEY", OsString::from(key)),
    ]
}

/// Arguments for `aider`, prepending `--model openai/<model_id>` unless the caller already passed
/// `--model` (`-m` is Aider's `--message` flag, so it is not treated as a model override).
pub(super) fn aider_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 2);
    if !has_cli_flag(harness_args, &["--model"]) {
        args.push(OsString::from("--model"));
        args.push(OsString::from(format!("openai/{model_id}")));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// Environment variables for `goose` (`OPENAI_HOST` omits `/v1` because Goose joins
/// `OPENAI_BASE_PATH`).
pub(super) fn goose_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
) -> Vec<(&'static str, OsString)> {
    vec![
        ("GOOSE_PROVIDER", OsString::from("openai")),
        ("OPENAI_HOST", OsString::from(format!("http://{addr}"))),
        ("OPENAI_BASE_PATH", OsString::from("v1/chat/completions")),
        ("OPENAI_API_KEY", OsString::from(resolve_api_key(api_key))),
        ("GOOSE_MODEL", OsString::from(model_id)),
    ]
}

/// Environment variables for `qwen` (Qwen Code CLI).
pub(super) fn qwen_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
) -> Vec<(&'static str, OsString)> {
    vec![
        (
            "OPENAI_BASE_URL",
            OsString::from(format!("http://{addr}/v1")),
        ),
        ("OPENAI_API_KEY", OsString::from(resolve_api_key(api_key))),
        ("OPENAI_MODEL", OsString::from(model_id)),
        ("QWEN_MODEL", OsString::from(model_id)),
    ]
}

/// Environment variables for `openhands`.
pub(super) fn openhands_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
) -> Vec<(&'static str, OsString)> {
    vec![
        ("LLM_BASE_URL", OsString::from(format!("http://{addr}/v1"))),
        ("LLM_API_KEY", OsString::from(resolve_api_key(api_key))),
        ("LLM_MODEL", OsString::from(format!("openai/{model_id}"))),
    ]
}

/// Arguments for `openhands`, prepending `--override-with-envs` unless already passed.
pub(super) fn openhands_args(harness_args: &[OsString]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 1);
    if !has_cli_flag(harness_args, &["--override-with-envs"]) {
        args.push(OsString::from("--override-with-envs"));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// YAML `config.yaml` content for Hermes Agent, pinning `model.provider: custom`.
pub(super) fn hermes_config_yaml(model_id: &str, addr: SocketAddr) -> anyhow::Result<String> {
    // JSON double-quoted strings are valid YAML 1.2 scalars and safely escape quotes/slashes.
    let model_json = serde_json::to_string(model_id)?;
    let url_json = serde_json::to_string(&format!("http://{addr}/v1"))?;
    let mut yaml = String::new();
    writeln!(yaml, "model:")?;
    writeln!(yaml, "  provider: custom")?;
    writeln!(yaml, "  default: {model_json}")?;
    writeln!(yaml, "  base_url: {url_json}")?;
    Ok(yaml)
}

/// Arguments for `hermes`, prepending `--model <model_id>` unless the caller passed `-m` / `--model`.
pub(super) fn hermes_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 2);
    if !has_cli_flag(harness_args, &["-m", "--model"]) {
        args.push(OsString::from("--model"));
        args.push(OsString::from(model_id));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// Prepare Hermes Agent's temporary `HERMES_HOME` overlay, environment, and CLI args.
pub(super) fn prepare_hermes_launch(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    harness_args: &[OsString],
) -> anyhow::Result<LaunchSpec> {
    let temp = TempConfigDir::new("launch-hermes")?;
    let yaml = hermes_config_yaml(model_id, addr)?;
    temp.write_file("config.yaml", &yaml)?;

    let key = resolve_api_key(api_key);
    let env = vec![
        ("HERMES_HOME", temp.0.as_os_str().to_os_string()),
        (
            "OPENAI_BASE_URL",
            OsString::from(format!("http://{addr}/v1")),
        ),
        ("OPENAI_API_KEY", OsString::from(key)),
        ("OPENAI_MODEL", OsString::from(model_id)),
    ];
    Ok(LaunchSpec {
        args: hermes_args(model_id, harness_args),
        env,
        _temp_dir: Some(temp),
    })
}

/// JSON `models.json` content for Pi Coding Agent defining the `infr` provider.
pub(super) fn pi_models_json(
    model_id: &str,
    addr: SocketAddr,
    ctx_per_slot: Option<usize>,
) -> String {
    let mut model_entry = serde_json::json!({
        "id": model_id,
        "name": model_id,
        "input": ["text"],
    });
    if let Some(ctx) = ctx_per_slot
        && let Some(obj) = model_entry.as_object_mut()
    {
        obj.insert("contextWindow".to_string(), serde_json::json!(ctx));
    }
    serde_json::json!({
        "providers": {
            "infr": {
                "baseUrl": format!("http://{addr}/v1"),
                "api": "openai-completions",
                "apiKey": "INFR_API_KEY",
                "models": [model_entry],
            }
        }
    })
    .to_string()
}

/// Arguments for `pi`, prepending `--provider infr` and `--model <model_id>` unless overridden.
pub(super) fn pi_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 4);
    if !has_cli_flag(harness_args, &["--provider"]) {
        args.push(OsString::from("--provider"));
        args.push(OsString::from("infr"));
    }
    if !has_cli_flag(harness_args, &["-m", "--model"]) {
        args.push(OsString::from("--model"));
        args.push(OsString::from(model_id));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// Prepare Pi Coding Agent's temporary `PI_CODING_AGENT_DIR` overlay, environment, and CLI args.
pub(super) fn prepare_pi_launch(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    harness_args: &[OsString],
) -> anyhow::Result<LaunchSpec> {
    let temp = TempConfigDir::new("launch-pi")?;
    let rendered = pi_models_json(model_id, addr, ctx_per_slot);
    temp.write_file("models.json", &rendered)?;

    let key = resolve_api_key(api_key);
    let env = vec![
        ("PI_CODING_AGENT_DIR", temp.0.as_os_str().to_os_string()),
        ("INFR_API_KEY", OsString::from(key)),
        (
            "OPENAI_BASE_URL",
            OsString::from(format!("http://{addr}/v1")),
        ),
        ("OPENAI_API_KEY", OsString::from(key)),
    ];
    Ok(LaunchSpec {
        args: pi_args(model_id, harness_args),
        env,
        _temp_dir: Some(temp),
    })
}

/// YAML `agent/models.yml` content for Oh My Pi defining the `infr` provider.
pub(super) fn omp_models_yaml(
    model_id: &str,
    addr: SocketAddr,
    ctx_per_slot: Option<usize>,
) -> anyhow::Result<String> {
    let url_json = serde_json::to_string(&format!("http://{addr}/v1"))?;
    let id_json = serde_json::to_string(model_id)?;
    let mut yaml = String::new();
    writeln!(yaml, "providers:")?;
    writeln!(yaml, "  infr:")?;
    writeln!(yaml, "    baseUrl: {url_json}")?;
    writeln!(yaml, "    api: openai-completions")?;
    writeln!(yaml, "    apiKey: INFR_API_KEY")?;
    writeln!(yaml, "    models:")?;
    writeln!(yaml, "      - id: {id_json}")?;
    writeln!(yaml, "        name: {id_json}")?;
    if let Some(ctx) = ctx_per_slot {
        writeln!(yaml, "        contextWindow: {ctx}")?;
    }
    Ok(yaml)
}

/// Arguments for `omp`, prepending `--model infr/<model_id>` unless `-m` / `--model` is present.
pub(super) fn omp_args(model_id: &str, harness_args: &[OsString]) -> Vec<OsString> {
    let mut args = Vec::with_capacity(harness_args.len() + 2);
    if !has_cli_flag(harness_args, &["-m", "--model"]) {
        args.push(OsString::from("--model"));
        args.push(OsString::from(format!("infr/{model_id}")));
    }
    args.extend(harness_args.iter().cloned());
    args
}

/// Prepare Oh My Pi's temporary `PI_CONFIG_DIR` / `PI_CODING_AGENT_DIR` overlay, env, and args.
pub(super) fn prepare_omp_launch(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    harness_args: &[OsString],
) -> anyhow::Result<LaunchSpec> {
    let temp = TempConfigDir::new("launch-omp")?;
    let yaml = omp_models_yaml(model_id, addr, ctx_per_slot)?;
    temp.write_file("agent/models.yml", &yaml)?;

    let agent_dir = temp.0.join("agent");
    let key = resolve_api_key(api_key);
    let base_url = format!("http://{addr}/v1");
    let env = vec![
        ("PI_CONFIG_DIR", temp.0.as_os_str().to_os_string()),
        ("PI_CODING_AGENT_DIR", agent_dir.into_os_string()),
        ("INFR_API_KEY", OsString::from(key)),
        ("OPENAI_BASE_URL", OsString::from(&base_url)),
        ("OPENAI_API_KEY", OsString::from(key)),
        ("CUSTOM_OPENAI_BASE_URL", OsString::from(base_url)),
        ("CUSTOM_OPENAI_API_KEY", OsString::from(key)),
        ("CUSTOM_OPENAI_MODEL", OsString::from(model_id)),
    ];
    Ok(LaunchSpec {
        args: omp_args(model_id, harness_args),
        env,
        _temp_dir: Some(temp),
    })
}

/// JSON `crush/crush.json` content for Charm Crush, disabling remote provider catalog updates
/// and metrics while configuring the local `infr` `openai-compat` provider.
pub(super) fn crush_config_json(
    model_id: &str,
    addr: SocketAddr,
    ctx_per_slot: Option<usize>,
    max_reply_tokens: u32,
) -> String {
    let mut model_entry = serde_json::json!({
        "id": model_id,
        "name": model_id,
    });
    if let Some(ctx) = ctx_per_slot
        && let Some(obj) = model_entry.as_object_mut()
    {
        let default_max_tokens =
            clamped_output_tokens(CRUSH_DEFAULT_MAX_TOKENS, ctx, max_reply_tokens);
        obj.insert("context_window".to_string(), serde_json::json!(ctx));
        obj.insert(
            "default_max_tokens".to_string(),
            serde_json::json!(default_max_tokens),
        );
    }
    serde_json::json!({
        "options": {
            "disable_provider_auto_update": true,
            "disable_metrics": true,
        },
        "providers": {
            "infr": {
                "type": "openai-compat",
                "base_url": format!("http://{addr}/v1"),
                "api_key": "$INFR_API_KEY",
                "models": [model_entry],
            }
        }
    })
    .to_string()
}

/// Prepare Charm Crush's temporary `XDG_CONFIG_HOME` overlay, environment, and CLI args.
pub(super) fn prepare_crush_launch(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    ctx_per_slot: Option<usize>,
    max_reply_tokens: u32,
    harness_args: &[OsString],
) -> anyhow::Result<LaunchSpec> {
    let temp = TempConfigDir::new("launch-crush")?;
    let json = crush_config_json(model_id, addr, ctx_per_slot, max_reply_tokens);
    temp.write_file("crush/crush.json", &json)?;

    let key = resolve_api_key(api_key);
    let env = vec![
        ("XDG_CONFIG_HOME", temp.0.as_os_str().to_os_string()),
        ("INFR_API_KEY", OsString::from(key)),
        (
            "OPENAI_BASE_URL",
            OsString::from(format!("http://{addr}/v1")),
        ),
        ("OPENAI_API_KEY", OsString::from(key)),
    ];
    Ok(LaunchSpec {
        args: harness_args.to_vec(),
        env,
        _temp_dir: Some(temp),
    })
}

/// TOML `config.toml` content for Mistral Vibe, setting `active_model` and the `infr` provider.
pub(super) fn vibe_config_toml(model_id: &str, addr: SocketAddr) -> anyhow::Result<String> {
    let mut provider = toml::Table::new();
    provider.insert("name".to_string(), toml::Value::String("infr".to_string()));
    provider.insert(
        "api_base".to_string(),
        toml::Value::String(format!("http://{addr}/v1")),
    );
    provider.insert(
        "api_key_env_var".to_string(),
        toml::Value::String("INFR_API_KEY".to_string()),
    );
    provider.insert(
        "api_style".to_string(),
        toml::Value::String("openai".to_string()),
    );
    provider.insert(
        "backend".to_string(),
        toml::Value::String("GENERIC".to_string()),
    );

    let mut model = toml::Table::new();
    model.insert(
        "name".to_string(),
        toml::Value::String(model_id.to_string()),
    );
    model.insert(
        "provider".to_string(),
        toml::Value::String("infr".to_string()),
    );
    model.insert(
        "alias".to_string(),
        toml::Value::String(model_id.to_string()),
    );

    let mut root = toml::Table::new();
    root.insert(
        "active_model".to_string(),
        toml::Value::String(model_id.to_string()),
    );
    root.insert(
        "providers".to_string(),
        toml::Value::Array(vec![toml::Value::Table(provider)]),
    );
    root.insert(
        "models".to_string(),
        toml::Value::Array(vec![toml::Value::Table(model)]),
    );
    toml::to_string(&root).context("serializing vibe launch config.toml")
}

/// Prepare Mistral Vibe's temporary `VIBE_HOME` overlay, environment, and CLI args.
pub(super) fn prepare_vibe_launch(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
    harness_args: &[OsString],
) -> anyhow::Result<LaunchSpec> {
    let temp = TempConfigDir::new("launch-vibe")?;
    let rendered = vibe_config_toml(model_id, addr)?;
    temp.write_file("config.toml", &rendered)?;

    let key = resolve_api_key(api_key);
    let env = vec![
        ("VIBE_HOME", temp.0.as_os_str().to_os_string()),
        ("INFR_API_KEY", OsString::from(key)),
        (
            "OPENAI_BASE_URL",
            OsString::from(format!("http://{addr}/v1")),
        ),
        ("OPENAI_API_KEY", OsString::from(key)),
    ];
    Ok(LaunchSpec {
        args: harness_args.to_vec(),
        env,
        _temp_dir: Some(temp),
    })
}

/// Environment variables exported for the `exec` escape hatch (OpenAI, Anthropic, and `INFR_*`).
pub(super) fn exec_env(
    model_id: &str,
    addr: SocketAddr,
    api_key: Option<&str>,
) -> Vec<(&'static str, OsString)> {
    let key = resolve_api_key(api_key);
    let base_url = format!("http://{addr}");
    let v1_url = format!("http://{addr}/v1");
    vec![
        ("OPENAI_BASE_URL", OsString::from(&v1_url)),
        ("OPENAI_API_BASE", OsString::from(v1_url)),
        ("OPENAI_API_KEY", OsString::from(key)),
        ("OPENAI_MODEL", OsString::from(model_id)),
        ("ANTHROPIC_BASE_URL", OsString::from(&base_url)),
        ("ANTHROPIC_AUTH_TOKEN", OsString::from(key)),
        ("ANTHROPIC_API_KEY", OsString::from(key)),
        ("ANTHROPIC_MODEL", OsString::from(model_id)),
        ("INFR_BASE_URL", OsString::from(base_url)),
        ("INFR_MODEL", OsString::from(model_id)),
    ]
}

/// Build the launch environment and arguments for `harness`.
pub(super) fn prepare_harness_launch(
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
                cfg.serve.max_reply_tokens,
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
        LaunchHarness::Aider => Ok(LaunchSpec {
            args: aider_args(model_id, harness_args),
            env: aider_env(addr, api_key),
            _temp_dir: None,
        }),
        LaunchHarness::Goose => Ok(LaunchSpec {
            args: harness_args.to_vec(),
            env: goose_env(model_id, addr, api_key),
            _temp_dir: None,
        }),
        LaunchHarness::Qwen => Ok(LaunchSpec {
            args: harness_args.to_vec(),
            env: qwen_env(model_id, addr, api_key),
            _temp_dir: None,
        }),
        LaunchHarness::Openhands => Ok(LaunchSpec {
            args: openhands_args(harness_args),
            env: openhands_env(model_id, addr, api_key),
            _temp_dir: None,
        }),
        LaunchHarness::Hermes => prepare_hermes_launch(model_id, addr, api_key, harness_args),
        LaunchHarness::Pi => prepare_pi_launch(model_id, addr, api_key, ctx_per_slot, harness_args),
        LaunchHarness::Omp => {
            prepare_omp_launch(model_id, addr, api_key, ctx_per_slot, harness_args)
        }
        LaunchHarness::Crush => prepare_crush_launch(
            model_id,
            addr,
            api_key,
            ctx_per_slot,
            cfg.serve.max_reply_tokens,
            harness_args,
        ),
        LaunchHarness::Vibe => prepare_vibe_launch(model_id, addr, api_key, harness_args),
        LaunchHarness::Exec => Ok(LaunchSpec {
            args: harness_args.to_vec(),
            env: exec_env(model_id, addr, api_key),
            _temp_dir: None,
        }),
    }
}
