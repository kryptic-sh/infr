//! `infr serve` and `infr multi`.

#[cfg(test)]
#[path = "serve/chat_system_tests.rs"]
mod chat_system_tests;
mod constrained;
mod embeddings;
#[cfg(test)]
#[path = "serve/embeddings_tests.rs"]
mod embeddings_tests;
mod generator;
mod managed;
#[cfg(test)]
#[path = "serve/managed_tests.rs"]
mod managed_tests;
#[cfg(test)]
#[path = "serve/messages_tests.rs"]
mod messages_tests;
#[cfg(test)]
#[path = "serve/multi_tests.rs"]
mod multi_tests;
mod prepare;
mod reply;
mod stops;
#[cfg(test)]
#[path = "serve/stops_tests.rs"]
mod stops_tests;
mod thinking;
#[cfg(test)]
#[path = "serve/thinking_tests.rs"]
mod thinking_tests;
#[cfg(test)]
#[path = "serve/token_ids_tests.rs"]
mod token_ids_tests;

use crate::*;
use embeddings::{PreparedEmbeddings, prepare_embeddings_for_server, run_embeddings};
#[cfg(vulkan_backend)]
use generator::ParallelGenerator;
use generator::{GenBackend, SeamGenerator};
use prepare::{Prepared, PreparedCompletion, prepare_completion_for_server, prepare_for_server};
use reply::{run_chat, run_completion, run_completion_tokens, run_prepared};

/// Decode `org/repo` from a Hugging Face Hub cache snapshot directory
/// (`.../models--<org>--<repo>/snapshots/<commit>`). Returns `None` for any other path.
fn hf_snapshot_repo_id(dir: &std::path::Path) -> Option<String> {
    let snapshots_dir = dir.parent()?;
    if snapshots_dir.file_name()?.to_str()? != "snapshots" {
        return None;
    }
    let repo_dir = snapshots_dir.parent()?.file_name()?.to_str()?;
    let encoded = repo_dir.strip_prefix("models--")?;
    if encoded.is_empty() {
        return None;
    }
    match encoded.split_once("--") {
        Some((org, repo)) if !org.is_empty() && !repo.is_empty() => Some(format!("{org}/{repo}")),
        Some(_) => None,
        None => Some(encoded.to_string()),
    }
}

/// Wire model identifier for `infr serve` and `infr multi`:
/// - GGUF file: the file's stem (e.g. `Qwen3-0.6B-Q4_K_M`), falling back to `"model"`.
/// - Hugging Face model directory (safetensors / EXL3): the `org/repo` id when invoked with a Hub
///   ref (`ModelRef::Repo`) or when `resolved` is a Hub cache snapshot
///   (`.../models--<org>--<repo>/snapshots/<commit>`); otherwise the directory's own `file_name()`
///   (canonicalising `.`/`..` when needed, and never calling `file_stem()`, which would strip
///   `.6B` off `Qwen3-0.6B`).
fn model_id_of(arg: &str, resolved: &std::path::Path) -> String {
    if !resolved.is_dir() {
        return resolved
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("model")
            .to_string();
    }
    if let Ok(infr_hub::ModelRef::Repo { repo, .. }) = infr_hub::ModelRef::parse(arg) {
        return repo;
    }
    if let Some(repo) = hf_snapshot_repo_id(resolved) {
        return repo;
    }
    let canon = if resolved.file_name().is_none() || !resolved.is_absolute() {
        std::fs::canonicalize(resolved).ok()
    } else {
        None
    };
    if let Some(repo) = canon.as_deref().and_then(hf_snapshot_repo_id) {
        return repo;
    }
    let effective = if resolved.file_name().is_none() {
        canon.as_deref().unwrap_or(resolved)
    } else {
        resolved
    };
    effective
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or("model")
        .to_string()
}

/// Whether `prepare_server` should take the single-GPU concurrent Vulkan `ParallelSeam` path.
/// Returns `false` for diffusion models, speculative decoding, multi-GPU `[multi]` splits, and
/// non-Vulkan backends (all of which route through `build_chat_model` -> `SeamGenerator`).
#[cfg(any(test, vulkan_backend))]
pub fn use_parallel_seam(backend: Backend, is_dg: bool, is_text_diff: bool, cfg: &Config) -> bool {
    !is_dg
        && !is_text_diff
        && cfg.spec.draft.is_none()
        && !cfg.spec.ngram
        && cfg.multi.pipeline.is_none()
        && cfg.multi.tensor_parallel.is_none()
        && cfg.multi.expert_parallel.is_none()
        && matches!(backend, Backend::Vulkan(_))
}

/// A model loaded and warmed up, ready to be served on an HTTP listener: the engine and generator
/// `infr serve` runs until the process stops, and `infr launch` runs until its harness child
/// exits.
pub(super) struct ReadyServer {
    pub(super) generator: std::sync::Arc<dyn infr_server::ChatGenerator>,
    pub(super) model_id: String,
    pub(super) n_slots: usize,
    /// The Vulkan concurrent engine's per-slot context, which the `infr serve` banner names with
    /// the slot count; `None` for the serialised backends (one slot, `agnostic seam`).
    pub(super) concurrent_ctx: Option<usize>,
    /// Human-readable multi-GPU split summary (e.g. `"pipeline Vulkan0,Vulkan1"`) when `[multi]`
    /// is active; `None` for single-device runs.
    pub(super) multi_tag: Option<String>,
    /// Whether the model can generate text, which an embedding-only encoder cannot.
    pub(super) generates: bool,
}

/// Resolve, load and warm up `model` for an HTTP server: the shared half of `infr serve` and
/// `infr launch`. `parallel` is the caller's explicit slot count; unset means `default_slots`.
pub(super) fn prepare_server(
    model: &str,
    parallel: Option<usize>,
    default_slots: usize,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<ReadyServer> {
    crate::chat_model::validate_spec_cfg(cfg)?;
    let multi = crate::chat_model::validate_multi_cfg(cfg)?;
    cfg.rope.yarn_opt_in().map_err(anyhow::Error::msg)?;
    if cfg!(not(vulkan_backend)) && matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
        return Err(vulkan_unavailable());
    }
    let (gguf, tok) = resolve(model, cfg)?;
    let model_id = model_id_of(model, &gguf);
    start_template_worker();
    // `--parallel` was EXPLICITLY set iff `Some`; the concurrent-path slot count defaults to
    // `default_slots`.
    let parallel_explicit = parallel;
    #[cfg(not(vulkan_backend))]
    let _ = default_slots;
    #[cfg(vulkan_backend)]
    let parallel = parallel.unwrap_or(default_slots).max(1);

    // `--ctx` is the PER-SLOT context. `DeviceOpts::overrides` already validated it into
    // `device.ctx` (shared size grammar `8192`/`256k`/`50%`); the ParallelSeam below takes it from
    // the resolved config: a token count is each slot's window, a percentage a share of the VRAM
    // fit divided among the slots. One grammar, one meaning
    // (`infr_core::parse_size`, which is also what the `INFR_CTX` env layer parses).
    let is_dg = infr_llama::diffusion::is_diffusion_gemma(&gguf)?;
    #[cfg(vulkan_backend)]
    let is_text_diff = infr_llama::diffusion::is_text_diffusion(&gguf)?;
    #[cfg(not(vulkan_backend))]
    let is_text_diff = false;
    crate::chat_model::validate_multi_arch(multi.as_ref(), is_dg, is_text_diff)?;
    #[cfg(vulkan_backend)]
    let is_vulkan = use_parallel_seam(selected_backend(cfg)?, is_dg, is_text_diff, cfg);

    let cfg = &apply_model_sampling_defaults(cfg, specified, &gguf);

    // ── the CONCURRENT path: dense/MoE/qwen35 on the Vulkan seam ────────────────────────────────
    // N KV slots off ONE weight upload, round-robin on the GPU at token granularity. This is the
    // default `infr serve` engine when Vulkan is compiled in.
    #[cfg(vulkan_backend)]
    if is_vulkan {
        let loaded = infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), cfg.clone())?;
        // `--ctx` (or INFR_CTX) is the PER-SLOT window: an explicit token count is used verbatim,
        // a `%` is a fraction of the whole device's KV capacity split across the slots, and unset
        // derives it from the VRAM fit divided by N. See `SeamModel::vulkan_slot_ctx`.
        let want_ctx = cfg.device.ctx;
        let t0 = std::time::Instant::now();
        let engine = infr_llama::parallel::ParallelSeam::new(loaded, parallel, want_ctx)?;
        tracing::info!(
            "warmup: pipelines compiled in {:.1}s",
            t0.elapsed().as_secs_f32()
        );
        let n_slots = engine.n_slots();
        let max_ctx = engine.max_ctx();
        let generates = generator::generates_text(engine.model().config());
        let generator: std::sync::Arc<dyn infr_server::ChatGenerator> = std::sync::Arc::new(
            ParallelGenerator::new(&gguf, tok.as_deref(), engine, cfg.clone())?,
        );
        return Ok(ReadyServer {
            generator,
            model_id,
            n_slots,
            concurrent_ctx: Some(max_ctx),
            multi_tag: None,
            generates,
        });
    }

    // ── the SERIALISED path: multi-GPU / CPU / Metal / diffusion-gemma / spec ─────────
    // These have no multi-slot engine (one `&mut` ChatModel, one KV session), so concurrent
    // requests would only queue behind a Mutex. Warn ONLY when the user EXPLICITLY asked for
    // parallelism (`--parallel N>1`) — the default (unset) must stay silent, since every
    // CPU/Metal/diffusion/multi-GPU serve would otherwise print a spurious "ignored" note.
    if let Some(n) = parallel_explicit.filter(|&n| n > 1) {
        tracing::warn!(
            "note: --parallel {n} ignored on the multi-GPU/CPU/Metal/diffusion backends (no \
             multi-slot engine); serving 1 request at a time. The single-GPU Vulkan seam is the \
             concurrent engine."
        );
    }

    // Seam-backed serve — the ONE engine: the SAME ChatModel + multi-slot session `infr run` uses
    // (built through the SAME `build_chat_model` funnel), so serve gets per-request suffix-only
    // prefill and cross-conversation prefix seeding for free. INFR_DEV=cpu / INFR_DEV=metal select
    // the reference backends; Vulkan is the default. qwen35 shares the SAME funnel as every other
    // arch (issue #30). Metal also honours INFR_SPEC_DRAFT (draft-verify speculative decode) via
    // `metal_chat_model` inside the funnel.
    let backend = match selected_backend(cfg)? {
        Backend::Vulkan(_) => "vulkan",
        Backend::Metal => "metal",
        Backend::Cpu => "cpu",
    };
    let mut m = build_chat_model(&gguf, tok.as_deref(), is_dg, cfg)?;
    {
        // Compile every lazily-built pipeline NOW (a tiny throwaway generation) so the first
        // request doesn't pay seconds of pipeline builds on top of its own prefill.
        let t0 = std::time::Instant::now();
        m.warmup()?;
        tracing::info!(
            "warmup: pipelines compiled in {:.1}s",
            t0.elapsed().as_secs_f32()
        );
        let generates = generator::generates_text(m.render_model().config());
        let generator: std::sync::Arc<dyn infr_server::ChatGenerator> = std::sync::Arc::new(
            SeamGenerator::new(&gguf, tok.as_deref(), m, backend, cfg.clone())?,
        );
        Ok(ReadyServer {
            generator,
            model_id,
            n_slots: 1,
            concurrent_ctx: None,
            multi_tag: multi.as_ref().map(infr_llama::BenchMulti::summary),
            generates,
        })
    }
}

pub fn cmd_serve(
    models: &[String],
    addr: &str,
    parallel: Option<usize>,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    // Fail fast on a missing/unreadable/malformed template file before downloading or loading weights.
    if let Some(path) = cfg.chat.template_file.as_deref() {
        infr_chat::load_template_file(path)?;
    }
    let listen = Listen::resolve(addr)?;
    infr_server::check_serve_config(cfg, listen.check_addr()?)?;
    if models.len() == 1 && cfg.serve.models.is_empty() {
        let ready = prepare_server(&models[0], parallel, 1, cfg, specified)?;
        let rt = tokio::runtime::Runtime::new()?;
        let on = listen.banner();
        // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
        let banner = match (ready.concurrent_ctx, ready.multi_tag.as_deref()) {
            (Some(max_ctx), _) => format!(
                "infr serve: {} on {on}  (OpenAI /v1, {} slot{} x {max_ctx} ctx)",
                ready.model_id,
                ready.n_slots,
                if ready.n_slots == 1 { "" } else { "s" },
            ),
            (None, Some(tag)) => format!(
                "infr serve: {} on {on}  (OpenAI /v1, {tag})",
                ready.model_id,
            ),
            (None, None) => format!(
                "infr serve: {} on {on}  (OpenAI /v1, agnostic seam)",
                ready.model_id,
            ),
        };
        // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
        println!("{banner}");
        return match listen {
            Listen::Addr(sockaddr) => rt.block_on(infr_server::serve(
                ready.generator,
                ready.model_id,
                sockaddr,
                ready.n_slots,
                cfg.clone(),
            )),
            Listen::Inherited(listener) => rt.block_on(infr_server::serve_activated(
                ready.generator,
                ready.model_id,
                listener,
                ready.n_slots,
                cfg.clone(),
            )),
        };
    }
    managed::cmd_serve_managed(models, listen, parallel, cfg, specified)
}

/// The listener `infr serve` and `infr multi` serve on: the `--addr` this process binds, or the
/// listener systemd handed it (see `infr_plat::socket`). The CLI owns socket activation;
/// `infr_server::serve` keeps binding `addr` and does not read `LISTEN_*`, so an embedder that
/// called it is unchanged.
pub(super) enum Listen {
    Addr(std::net::SocketAddr),
    Inherited(infr_plat::socket::ActivatedListener),
}

impl Listen {
    /// The listener inherited from systemd, if this process was socket-activated; otherwise
    /// `addr`, the `--addr` the user asked for.
    pub(super) fn resolve(addr: &str) -> anyhow::Result<Self> {
        match inherited_listener()? {
            Some(listener) => Ok(Self::Inherited(listener)),
            None => Ok(Self::Addr(addr.parse().context("invalid --addr")?)),
        }
    }

    /// The address [`infr_server::check_serve_config`]'s exposure rule reads.
    pub(super) fn check_addr(&self) -> anyhow::Result<std::net::SocketAddr> {
        match self {
            Self::Addr(addr) => Ok(*addr),
            Self::Inherited(listener) => infr_server::activated_addr(listener),
        }
    }

    /// How a startup banner names this listener.
    pub(super) fn banner(&self) -> String {
        match self {
            Self::Addr(addr) => format!("http://{addr}"),
            Self::Inherited(listener) => activated_where(listener),
        }
    }
}

/// The listener systemd handed this process, if any. `None` when this process was not
/// socket-activated. An error when the inherited socket is unusable, including on a platform
/// that cannot import one.
fn inherited_listener() -> anyhow::Result<Option<infr_plat::socket::ActivatedListener>> {
    infr_plat::socket::activated_listener().context("systemd socket activation")
}

/// A banner phrase for an inherited listener: the TCP address, or the Unix socket path.
fn activated_where(listener: &infr_plat::socket::ActivatedListener) -> String {
    use infr_plat::socket::ActivatedListener;
    match listener {
        ActivatedListener::Tcp(listener) => match listener.local_addr() {
            Ok(addr) => format!("systemd tcp {addr}"),
            Err(_) => "systemd tcp".to_string(),
        },
        #[cfg(unix)]
        ActivatedListener::Unix(listener) => listener
            .local_addr()
            .ok()
            .and_then(|addr| {
                addr.as_pathname()
                    .map(|path| format!("systemd unix {}", path.display()))
            })
            .unwrap_or_else(|| "systemd unix".to_string()),
        _ => "systemd socket".to_string(),
    }
}

/// Split a `MODEL[@VulkanN]` spec into (model_ref, Option<device_index>). The device suffix is the
/// text after the LAST `@` when it is `VulkanN` (case-insensitive) or bare digits; anything else is
/// treated as part of the model reference (so an `@` inside a path or HF ref is left alone).
/// Returns an error for an `@`-suffix that looks device-shaped but isn't a valid index.
fn parse_model_spec(spec: &str) -> anyhow::Result<(&str, Option<usize>)> {
    let Some(at) = spec.rfind('@') else {
        return Ok((spec, None));
    };
    let (head, tail) = (&spec[..at], &spec[at + 1..]);
    let lower = tail.to_ascii_lowercase();
    let digits = lower.strip_prefix("vulkan").unwrap_or(&lower);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        let idx: usize = digits
            .parse()
            .map_err(|_| anyhow!("invalid device suffix `@{tail}` in `{spec}`"))?;
        Ok((head, Some(idx)))
    } else {
        // Not a device suffix (e.g. an `@` inside the ref) — keep the whole thing as the model.
        Ok((spec, None))
    }
}

/// Record `(model_id, dev)` as a hosted replica. Multiple replicas of the same `model_id` on
/// DIFFERENT devices are allowed and load-balanced behind one wire id; two replicas of the same
/// `model_id` on the SAME device are rejected (use `--parallel N` instead).
#[cfg(any(test, vulkan_backend))]
fn register_multi_replica(
    seen: &mut std::collections::HashSet<(String, usize)>,
    model_id: &str,
    dev: usize,
) -> anyhow::Result<()> {
    if !seen.insert((model_id.to_string(), dev)) {
        anyhow::bail!(
            "duplicate replica `{model_id}` on Vulkan{dev}: use `--parallel N` for multiple slots \
             on one device, or pin each replica to a different GPU"
        );
    }
    Ok(())
}

/// Format the `infr multi` startup banner and routing table, grouping replicas that share a wire
/// `model_id` in first-seen order. `on` is how the banner names the listener
/// ([`Listen::banner`]).
#[cfg(any(test, vulkan_backend))]
fn format_multi_banner(on: &str, routing: &[(String, usize, String)]) -> String {
    use std::fmt::Write as _;

    let mut groups: Vec<(&str, Vec<(usize, &str)>)> = Vec::new();
    for (id, dev, name) in routing {
        if let Some((_, devs)) = groups.iter_mut().find(|(gid, _)| *gid == id.as_str()) {
            devs.push((*dev, name.as_str()));
        } else {
            groups.push((id.as_str(), vec![(*dev, name.as_str())]));
        }
    }

    let n_models = groups.len();
    let n_replicas = routing.len();
    let mut out = String::new();
    if n_replicas > n_models {
        let _ = writeln!(
            out,
            "\ninfr multi: {n_models} model(s), {n_replicas} replicas on {on}  (OpenAI /v1)"
        );
    } else {
        let _ = writeln!(
            out,
            "\ninfr multi: {n_models} model(s) on {on}  (OpenAI /v1)"
        );
    }
    let _ = writeln!(out, "  routing (model -> device):");
    for (id, devs) in &groups {
        if devs.len() == 1 {
            let (dev, name) = devs[0];
            let _ = writeln!(out, "    {id}  ->  Vulkan{dev} ({name})");
        } else {
            let _ = writeln!(out, "    {id} ({} replicas, least-loaded):", devs.len());
            for (dev, name) in devs {
                let _ = writeln!(out, "      ->  Vulkan{dev} ({name})");
            }
        }
    }
    out
}

/// Start the process chat templates render in, so that a system which refuses it shows in the log
/// now and not first in the answer to a request. The server starts all the same: each render tries
/// again.
fn start_template_worker() {
    if let Err(e) = infr_chat::worker::start() {
        tracing::error!("{e}. Until it can, every chat request fails.");
    }
}

/// `infr multi` — host several models (or multiple load-balanced replicas of the same model) at
/// once, each pinned to a physical GPU, on ONE OpenAI server routed by model name. Data-parallel
/// multi-device serving: each replica is a self-contained concurrent-slot
/// [`infr_llama::parallel::ParallelSeam`] on its OWN backend/device (`new_on`), so nothing crosses
/// devices; the server dispatches a request to the least-loaded replica for the model it names.
/// Graceful shutdown drains EVERY device (the server aborts all in-flight requests, then each
/// generator — and its backend — drops as `serve_multi` returns).
pub fn cmd_multi(
    specs: &[String],
    addr: &str,
    parallel: usize,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    let listen = Listen::resolve(addr)?;
    infr_server::check_serve_config(cfg, listen.check_addr()?)?;
    #[cfg(not(vulkan_backend))]
    {
        let _ = (specs, parallel, specified, listen);
        Err(vulkan_unavailable())
    }
    #[cfg(vulkan_backend)]
    {
        let parallel = parallel.max(1);

        // `infr multi` is the VULKAN concurrent engine only — the reference backends have no multi-slot
        // engine and no device pool to spread across. Refuse the reference-backend envs up front rather
        // than silently ignoring them.
        if !matches!(selected_backend(cfg)?, Backend::Vulkan(_)) {
            anyhow::bail!(
                "`infr multi` hosts models on the Vulkan device pool; drop INFR_DEV=cpu/INFR_DEV=metal \
                 (the CPU/Metal reference backends have no multi-slot engine)"
            );
        }
        start_template_worker();

        // The per-slot context for every hosted model, from `device.ctx` exactly as `serve` reads it:
        // `--ctx` (validated into that field by `cli_flag_layer`), else `INFR_CTX` or `[device] ctx`.
        let want_ctx = cfg.device.ctx;

        // Enumerate the device pool once: for validation, round-robin assignment of specs that omit a
        // device, and the routing table's device names.
        let devices = infr_vulkan::VulkanBackend::enumerate_devices(cfg)
            .context("listing the Vulkan devices")?;
        if devices.is_empty() {
            anyhow::bail!("no Vulkan physical devices found (see `infr devices`)");
        }

        // Load each model on its assigned device. Sequential on purpose: two concurrent multi-GiB
        // weight uploads to two devices would spike total memory; one at a time is the safe order (the
        // iGPU shares system RAM). Each `ParallelSeam::new_on` prints its own device selection + warmup
        // line.
        let mut entries: Vec<(
            String,
            std::sync::Arc<dyn infr_server::ChatGenerator>,
            usize,
        )> = Vec::with_capacity(specs.len());
        let mut routing: Vec<(String, usize, String)> = Vec::with_capacity(specs.len());
        let mut seen_replicas: std::collections::HashSet<(String, usize)> =
            std::collections::HashSet::new();

        for (i, spec) in specs.iter().enumerate() {
            let (model_ref, dev_opt) = parse_model_spec(spec)?;
            // Round-robin the pool for specs without an explicit device. Looked up by `index`, not by
            // position: a GPU that dropped out mid-process leaves a gap in the indices.
            let device = match dev_opt {
                Some(want) => devices.iter().find(|d| d.index == want).ok_or_else(|| {
                    let listed: Vec<String> = devices
                        .iter()
                        .map(|d| format!("Vulkan{}", d.index))
                        .collect();
                    anyhow!(
                        "`{spec}` asks for Vulkan{want}, which is not listed (listed: {}; see \
                         `infr devices`)",
                        listed.join(", ")
                    )
                })?,
                None => &devices[i % devices.len()],
            };
            let dev = device.index;
            let (gguf, tok) = resolve(model_ref, cfg)?;
            if infr_llama::diffusion::is_diffusion_gemma(&gguf)?
                || infr_llama::diffusion::is_text_diffusion(&gguf)?
            {
                anyhow::bail!(
                    "`{model_ref}` is a diffusion model, which `infr multi` does not host \
                     (no multi-slot engine); serve it on its own with `infr serve`"
                );
            }
            // Each hosted model resolves its own recommended sampling defaults over the shared base
            // `cfg` (user-specified overrides in `specified` still win for every model).
            let model_cfg = apply_model_sampling_defaults(cfg, specified, &gguf);

            // Replicas of the same model on different GPUs share one wire `model_id` and are
            // load-balanced by `infr-server`; duplicates on the same GPU are rejected up front.
            let model_id = model_id_of(model_ref, &gguf);
            register_multi_replica(&mut seen_replicas, &model_id, dev)?;

            tracing::info!(
                "[multi] loading {model_id} on Vulkan{dev} ({})",
                device.name
            );
            let loaded =
                infr_llama::SeamModel::load_with(&gguf, tok.as_deref(), model_cfg.clone())?;
            let engine =
                infr_llama::parallel::ParallelSeam::new_on(Some(dev), loaded, parallel, want_ctx)?;
            let n_slots = engine.n_slots();
            let dev_name = engine.device_name();
            let generator: std::sync::Arc<dyn infr_server::ChatGenerator> = std::sync::Arc::new(
                ParallelGenerator::new(&gguf, tok.as_deref(), engine, model_cfg)?,
            );
            routing.push((model_id.clone(), dev, dev_name));
            entries.push((model_id, generator, n_slots));
        }

        // Print the model → device routing so the demo shows exactly which model landed on which GPU.
        // print-ok: program OUTPUT — the serve/multi startup banner and routing listing.
        println!("{}", format_multi_banner(&listen.banner(), &routing));

        let rt = tokio::runtime::Runtime::new()?;
        match listen {
            Listen::Addr(sockaddr) => {
                rt.block_on(infr_server::serve_multi(entries, sockaddr, cfg.clone()))
            }
            Listen::Inherited(listener) => rt.block_on(infr_server::serve_multi_activated(
                entries,
                listener,
                cfg.clone(),
            )),
        }
    }
}

#[cfg(test)]
#[path = "serve/serve_tests.rs"]
mod tests;
