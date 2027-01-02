//! Multi-model `infr serve` planning, validation, lazy loader wiring, and startup banner.

use std::{collections::HashSet, fmt::Write as _, path::PathBuf, sync::Arc, time::Duration};

use infr_core::SizeSpec;

#[cfg(vulkan_backend)]
use super::ParallelGenerator;
#[cfg(vulkan_backend)]
use super::use_parallel_seam;
use super::{SeamGenerator, model_id_of, parse_model_spec, start_template_worker};
use crate::*;

/// Normalized per-model specification for multi-model `infr serve` (from `[serve.models.<id>]`
/// or positional CLI arguments).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct ManagedModelSpec {
    /// Explicit wire model id from `[serve.models.<id>]`, or `None` for a positional CLI model
    /// whose wire id is derived after resolving the path/Hub ref.
    pub(super) id: Option<String>,
    /// Model reference passed to `resolve()` (path or `org/repo[:quant]`).
    pub(super) path: String,
    /// Per-model device override (`device.dev` grammar), if any.
    pub(super) dev: Option<String>,
    /// Per-model context length per slot, if any (`None` inherits `device.ctx`).
    pub(super) ctx: Option<SizeSpec>,
    /// Effective slot count (`>= 1`).
    pub(super) parallel: usize,
    /// Explicit slot count requested by the user (for serialised-backend warning parity).
    pub(super) parallel_explicit: Option<usize>,
    /// Configured device memory share (`serve.models.<id>.vram`).
    pub(super) vram: Option<SizeSpec>,
    /// Smallest demoted share (`serve.models.<id>.min_vram`).
    pub(super) min_vram: Option<SizeSpec>,
    /// Whether this model is pinned (loaded eagerly at startup, never parked).
    pub(super) pin: bool,
    /// Eviction priority (higher is demoted/parked later).
    pub(super) priority: i32,
    /// Idle park timeout in seconds (`0` = never park for idleness).
    pub(super) idle_secs: u64,
}

/// One row of the multi-model `infr serve` startup banner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ManagedBannerRow {
    pub(super) id: String,
    pub(super) pinned: bool,
    pub(super) slots: usize,
    pub(super) max_ctx: Option<usize>,
    pub(super) dev: Option<String>,
    pub(super) idle_secs: u64,
}

/// Validate and normalize the model list for multi-model `infr serve` from `[serve.models.*]`
/// and any positional CLI model specs.
pub(super) fn build_managed_specs(
    cli_models: &[String],
    parallel: Option<usize>,
    cfg: &Config,
) -> anyhow::Result<Vec<ManagedModelSpec>> {
    cfg.serve.models.validate().map_err(anyhow::Error::msg)?;

    let has_multi_split = cfg.multi.pipeline.is_some()
        || cfg.multi.tensor_parallel.is_some()
        || cfg.multi.expert_parallel.is_some();
    if has_multi_split {
        if !cfg.serve.models.is_empty() {
            let ids: Vec<&str> = cfg.serve.models.keys().collect();
            anyhow::bail!(
                "declared model(s) {} under `[serve.models.*]` cannot be combined with `[multi]` \
                 pipeline/tensor-parallel/expert-parallel splits; serve a multi-GPU split on its \
                 own with single-model `infr serve <MODEL>`",
                ids.join(", ")
            );
        }
        if cli_models.len() > 1 {
            anyhow::bail!(
                "multi-model `infr serve` cannot be combined with `[multi]` \
                 pipeline/tensor-parallel/expert-parallel splits; serve a multi-GPU split on its \
                 own with single-model `infr serve <MODEL>`"
            );
        }
    }

    let total = cfg.serve.models.len() + cli_models.len();
    if total == 0 {
        anyhow::bail!(
            "no models specified: pass one or more model paths/refs on the command line or \
             declare `[serve.models.<id>]` in config"
        );
    }

    let single_model_server = total == 1;
    let mut specs = Vec::with_capacity(total);

    for (id, entry) in cfg.serve.models.iter() {
        let parallel_explicit = entry.parallel.or(parallel);
        let effective_parallel = parallel_explicit.unwrap_or(1).max(1);
        let pin = entry.pin.unwrap_or(single_model_server);
        specs.push(ManagedModelSpec {
            id: Some(id.to_string()),
            path: entry.path.clone(),
            dev: entry.dev.clone(),
            ctx: entry.ctx,
            parallel: effective_parallel,
            parallel_explicit,
            vram: entry.vram,
            min_vram: entry.min_vram,
            pin,
            priority: entry.priority,
            idle_secs: entry.idle_secs,
        });
    }

    for raw_spec in cli_models {
        let (model_ref, dev_idx) = parse_model_spec(raw_spec)?;
        let dev = dev_idx.map(|idx| format!("Vulkan{idx}"));
        let effective_parallel = parallel.unwrap_or(1).max(1);
        specs.push(ManagedModelSpec {
            id: None,
            path: model_ref.to_string(),
            dev,
            ctx: None,
            parallel: effective_parallel,
            parallel_explicit: parallel,
            vram: None,
            min_vram: None,
            pin: single_model_server,
            priority: 0,
            idle_secs: 0,
        });
    }

    Ok(specs)
}

/// Build the per-model [`Config`] overlay from the shared base config and a [`ManagedModelSpec`].
///
/// Leaves `kernels.vulkan.max_vram` untouched as the device-wide ceiling: per-model
/// `serve.models.<id>.vram` shares are enforced by [`infr_server::ModelManager`]'s per-device
/// ledger rather than by overriding `max_vram` (which subtracts device-wide usage from its limit).
pub(super) fn model_config(base: &Config, spec: &ManagedModelSpec) -> Arc<Config> {
    let mut cfg = base.clone();
    if let Some(dev) = &spec.dev {
        cfg.device.dev = Some(dev.clone());
    }
    if let Some(ctx) = spec.ctx {
        cfg.device.ctx = Some(ctx);
    }
    Arc::new(cfg)
}

/// Map a [`ManagedModelSpec`] onto `infr-server`'s [`infr_server::ModelPolicy`].
///
/// Explicit byte `vram` shares (`SizeSpec::Bytes`) populate `ModelPolicy::share_bytes` for the
/// manager's per-device ledger; percentage shares (`SizeSpec::Percent`) leave `share_bytes` unset
/// until resolved against the target device's total memory.
pub(super) fn model_policy(spec: &ManagedModelSpec) -> infr_server::ModelPolicy {
    let share_bytes = match spec.vram {
        Some(SizeSpec::Bytes(bytes)) => Some(bytes),
        Some(SizeSpec::Percent(_)) | None => None,
    };
    infr_server::ModelPolicy {
        pin: spec.pin,
        idle_timeout: (spec.idle_secs > 0).then(|| Duration::from_secs(spec.idle_secs)),
        share_bytes,
        retry_backoff: Duration::ZERO,
        park_timeout: None,
    }
}

/// Format the resolved KV format label for placement fingerprinting, if configured.
fn kv_format_label(cfg: &Config) -> Option<String> {
    match (cfg.kv.type_k, cfg.kv.type_v) {
        (Some(k), Some(v)) => Some(format!("{k:?}/{v:?}")),
        (Some(k), None) => Some(format!("{k:?}/default")),
        (None, Some(v)) => Some(format!("default/{v:?}")),
        (None, None) => None,
    }
}

/// Format the startup banner for multi-model / managed `infr serve`. `on` is how the banner names
/// the listener ([`Listen::banner`](super::Listen::banner)).
pub(super) fn format_managed_banner(on: &str, rows: &[ManagedBannerRow]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "infr serve: {} model(s) on {on}  (OpenAI /v1)",
        rows.len()
    );
    for row in rows {
        let mode = if row.pinned {
            "resident, pinned"
        } else {
            "declared, on-demand"
        };
        let slot_word = if row.slots == 1 { "slot" } else { "slots" };
        let _ = write!(out, "  {}  ({mode}, {} {slot_word}", row.id, row.slots);
        if let Some(ctx) = row.max_ctx {
            let _ = write!(out, " x {ctx} ctx");
        }
        if let Some(dev) = &row.dev {
            let _ = write!(out, ", dev={dev}");
        }
        if row.idle_secs > 0 && !row.pinned {
            let _ = write!(out, ", idle={}s", row.idle_secs);
        }
        let _ = writeln!(out, ")");
    }
    out
}

/// Load a resolved model into an [`infr_server::LoadedModel`] using the same Vulkan-concurrent vs.
/// serialised backend split as single-model `infr serve`.
fn load_resolved_model(
    gguf: &std::path::Path,
    tok: Option<&std::path::Path>,
    parallel: usize,
    parallel_explicit: Option<usize>,
    cfg: &Arc<Config>,
) -> anyhow::Result<infr_server::LoadedModel> {
    let is_dg = infr_llama::diffusion::is_diffusion_gemma(gguf)?;
    #[cfg(vulkan_backend)]
    let is_text_diff = infr_llama::diffusion::is_text_diffusion(gguf)?;
    #[cfg(not(vulkan_backend))]
    let _ = parallel;

    #[cfg(vulkan_backend)]
    if use_parallel_seam(selected_backend(cfg)?, is_dg, is_text_diff, cfg) {
        let loaded = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        let t0 = std::time::Instant::now();
        let engine = infr_llama::parallel::ParallelSeam::new(loaded, parallel, cfg.device.ctx)?;
        tracing::info!(
            "warmup: pipelines compiled in {:.1}s",
            t0.elapsed().as_secs_f32()
        );
        let max_ctx = engine.max_ctx();
        let placement = infr_server::PlacementFingerprint {
            max_ctx,
            prefill_chunk: cfg.device.ubatch,
            kv_format: kv_format_label(cfg),
        };
        let generator: Arc<dyn infr_server::ChatGenerator> =
            Arc::new(ParallelGenerator::new(gguf, tok, engine, cfg.clone())?);
        return Ok(infr_server::LoadedModel::new(generator)
            .with_max_ctx(Some(max_ctx))
            .with_placement(Some(placement)));
    }

    if let Some(n) = parallel_explicit.filter(|&n| n > 1) {
        tracing::warn!(
            "note: --parallel {n} ignored on the multi-GPU/CPU/Metal/diffusion backends (no \
             multi-slot engine); serving 1 request at a time. The single-GPU Vulkan seam is the \
             concurrent engine."
        );
    }

    let backend = match selected_backend(cfg)? {
        Backend::Vulkan(_) => "vulkan",
        Backend::Metal => "metal",
        Backend::Cpu => "cpu",
    };
    let mut m = build_chat_model(gguf, tok, is_dg, cfg)?;
    let t0 = std::time::Instant::now();
    m.warmup()?;
    tracing::info!(
        "warmup: pipelines compiled in {:.1}s",
        t0.elapsed().as_secs_f32()
    );
    let generator: Arc<dyn infr_server::ChatGenerator> =
        Arc::new(SeamGenerator::new(gguf, tok, m, backend, cfg.clone())?);
    let placement = generator
        .context_length()
        .map(|max_ctx| infr_server::PlacementFingerprint {
            max_ctx,
            prefill_chunk: cfg.device.ubatch,
            kv_format: kv_format_label(cfg),
        });
    Ok(infr_server::LoadedModel::new(generator).with_placement(placement))
}

/// Slot capacity for a declared model before it loads: `spec.parallel` on the Vulkan concurrent
/// path, `1` on serialised backends.
fn effective_slots(
    gguf: &std::path::Path,
    spec: &ManagedModelSpec,
    cfg: &Config,
) -> anyhow::Result<usize> {
    #[cfg(vulkan_backend)]
    {
        let is_dg = infr_llama::diffusion::is_diffusion_gemma(gguf)?;
        let is_text_diff = infr_llama::diffusion::is_text_diffusion(gguf)?;
        if use_parallel_seam(selected_backend(cfg)?, is_dg, is_text_diff, cfg) {
            return Ok(spec.parallel.max(1));
        }
    }
    #[cfg(not(vulkan_backend))]
    let _ = (gguf, spec, cfg);
    Ok(1)
}

/// Run `infr serve` under [`infr_server::ModelManager`] for multiple positional models and/or
/// `[serve.models.<id>]` declarations.
pub(super) fn cmd_serve_managed(
    cli_models: &[String],
    listen: super::Listen,
    parallel: Option<usize>,
    cfg: &Arc<Config>,
    specified: &PartialConfig,
) -> anyhow::Result<()> {
    let specs = build_managed_specs(cli_models, parallel, cfg)?;
    crate::chat_model::validate_spec_cfg(cfg)?;
    cfg.rope.yarn_opt_in().map_err(anyhow::Error::msg)?;
    start_template_worker();

    let mut managed_models = Vec::with_capacity(specs.len());
    let mut banner_rows = Vec::with_capacity(specs.len());
    let mut seen_ids = HashSet::with_capacity(specs.len());

    for spec in &specs {
        let base_model_cfg = model_config(cfg, spec);
        if cfg!(not(vulkan_backend))
            && matches!(selected_backend(&base_model_cfg)?, Backend::Vulkan(_))
        {
            return Err(vulkan_unavailable());
        }
        let (gguf, tok) = resolve(&spec.path, &base_model_cfg)?;
        let model_id = spec
            .id
            .clone()
            .unwrap_or_else(|| model_id_of(&spec.path, &gguf));
        if !seen_ids.insert(model_id.clone()) {
            anyhow::bail!("duplicate model id `{model_id}` in `infr serve`");
        }

        let model_cfg = apply_model_sampling_defaults(&base_model_cfg, specified, &gguf);
        let n_slots = effective_slots(&gguf, spec, &model_cfg)?;
        let policy = model_policy(spec);

        let loader_gguf: PathBuf = gguf;
        let loader_tok: Option<PathBuf> = tok;
        let loader_cfg = model_cfg.clone();
        let loader_parallel = spec.parallel;
        let loader_parallel_explicit = spec.parallel_explicit;
        let loader: Arc<dyn infr_server::ModelLoader> = Arc::new(move || {
            load_resolved_model(
                &loader_gguf,
                loader_tok.as_deref(),
                loader_parallel,
                loader_parallel_explicit,
                &loader_cfg,
            )
        });

        let device_key = spec
            .dev
            .clone()
            .or_else(|| model_cfg.device.dev.clone())
            .unwrap_or_else(|| "default".to_string());

        let (entry, max_ctx) = if spec.pin {
            let loaded = loader.load()?;
            let max_ctx = loaded.max_ctx;
            let entry = infr_server::ManagedModel::resident_with_loader(
                &model_id, loaded, n_slots, policy, loader,
            )
            .with_device_key(device_key);
            (entry, max_ctx)
        } else {
            let entry = infr_server::ManagedModel::declared(&model_id, n_slots, policy, loader)
                .with_device_key(device_key);
            (entry, None)
        };

        banner_rows.push(ManagedBannerRow {
            id: model_id,
            pinned: spec.pin,
            slots: n_slots,
            max_ctx,
            dev: spec.dev.clone(),
            idle_secs: spec.idle_secs,
        });
        managed_models.push(entry);
    }

    let manager = infr_server::ModelManager::new(managed_models)
        .with_policy(infr_server::ManagerPolicy::from_config(cfg));
    let on = listen.banner();
    let (bound, _socket_file) = listen.open()?;
    // print-ok: program OUTPUT — the serve startup banner and model listing.
    print!("{}", format_managed_banner(&on, &banner_rows));

    let rt = tokio::runtime::Runtime::new()?;
    match bound {
        super::Bound::Addr(sockaddr) => {
            rt.block_on(infr_server::serve_manager(manager, sockaddr, cfg.clone()))
        }
        super::Bound::Listener(listener) => rt.block_on(infr_server::serve_manager_activated(
            manager,
            listener,
            cfg.clone(),
        )),
    }
}
