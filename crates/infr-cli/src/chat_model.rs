//! The chat-model funnel: build the [`infr_llama::chat::ChatModel`] for the selected backend.

use crate::*;

/// Why a model without an LM head is refused anything that generates text.
pub const EMBEDDING_ONLY_REFUSAL: &str =
    "this model is embedding-only and cannot generate text; use /v1/embeddings";

/// The backends the chat funnel ([`build_chat_model`]) builds a model for: only the backends
/// compiled for the current target OS, so a match over it is exhaustive on every target.
enum ChatBackend {
    Cpu,
    #[cfg(vulkan_backend)]
    Vulkan,
    #[cfg(metal_backend)]
    Metal,
}

/// Narrow `backend` to what the chat funnel can build; unavailable backends are refused here,
/// before any model is opened.
fn chat_backend(backend: Backend) -> anyhow::Result<ChatBackend> {
    match backend {
        Backend::Cpu => Ok(ChatBackend::Cpu),
        #[cfg(vulkan_backend)]
        Backend::Vulkan(_) => Ok(ChatBackend::Vulkan),
        #[cfg(not(vulkan_backend))]
        Backend::Vulkan(_) => Err(vulkan_unavailable()),
        #[cfg(metal_backend)]
        Backend::Metal => Ok(ChatBackend::Metal),
        #[cfg(not(metal_backend))]
        Backend::Metal => Err(metal_unavailable()),
    }
}

/// Refuse incompatible speculative-decoding combinations (`spec.draft` + `spec.ngram`) before
/// resolving or loading models.
pub fn validate_spec_cfg(cfg: &Config) -> anyhow::Result<()> {
    if cfg.spec.draft.is_some() && cfg.spec.ngram {
        anyhow::bail!(
            "cannot combine `spec.draft` (--draft / INFR_SPEC_DRAFT) with `spec.ngram` \
             (--spec-ngram / INFR_SPEC_NGRAM); choose one speculative decoding mode"
        );
    }
    Ok(())
}

/// Resolve and validate `[multi]` (`pipeline`, `tensor_parallel`, `expert_parallel`) against the
/// target OS, selected backend, and speculative-decoding flags before resolving or loading any
/// model. Returns `Ok(None)` when no `[multi]` mode is configured.
pub fn validate_multi_cfg(cfg: &Config) -> anyhow::Result<Option<infr_llama::BenchMulti>> {
    let Some(multi) = infr_llama::BenchMulti::resolve(cfg)? else {
        return Ok(None);
    };
    #[cfg(not(vulkan_backend))]
    {
        let _ = multi;
        Err(vulkan_unavailable())
    }
    #[cfg(vulkan_backend)]
    {
        let backend = selected_backend(cfg)?;
        if !matches!(backend, Backend::Vulkan(_)) {
            anyhow::bail!(
                "{} is a Vulkan {} path — not compatible with INFR_DEV=cpu / INFR_DEV=metal",
                multi.mode.env_var(),
                multi.mode.model_kind(),
            );
        }
        if cfg.spec.draft.is_some() || cfg.spec.ngram {
            anyhow::bail!(
                "{} is not compatible with speculative decoding (--draft / --spec-ngram)",
                multi.mode.env_var(),
            );
        }
        Ok(Some(multi))
    }
}

/// Refuse `[multi]` combined with a diffusion model (diffusion-gemma or masked text-diffusion).
pub fn validate_multi_arch(
    multi: Option<&infr_llama::BenchMulti>,
    is_dg: bool,
    is_text_diff: bool,
) -> anyhow::Result<()> {
    if let Some(m) = multi
        && (is_dg || is_text_diff)
    {
        anyhow::bail!(
            "{} is a Vulkan {} path — not compatible with diffusion models",
            m.mode.env_var(),
            m.mode.model_kind(),
        );
    }
    Ok(())
}

/// Build the per-backend generation primitive (`ChatModel`) for run AND serve, from the backend the
/// resolved config selects ([`selected_backend`]) and the cheap diffusion-gemma arch peek the caller
/// already did. ONE funnel so `cmd_run` and `cmd_serve` can never disagree on how a backend is
/// constructed (the DG→Metal→CPU→Vulkan selection used to be copy-pasted in both). The backend
/// banner goes to stderr on both surfaces.
pub fn build_chat_model(
    gguf: &Path,
    tok: Option<&Path>,
    is_dg: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<Box<dyn infr_llama::chat::ChatModel + Send>> {
    validate_spec_cfg(cfg)?;
    let multi = validate_multi_cfg(cfg)?;
    validate_multi_arch(multi.as_ref(), is_dg, false)?;
    let backend = chat_backend(selected_backend(cfg)?)?;
    if is_dg {
        // diffusion-gemma (docs/models/diffusion-gemma.md): the entropy-bound block-diffusion
        // loop over a persistent session — Vulkan by default, CPU under INFR_DEV=cpu, Metal under
        // INFR_DEV=metal (macOS only; `chat_backend` refuses it on other targets).
        tracing::info!(
            "[{} — diffusion-gemma entropy-bound block decode]",
            match backend {
                ChatBackend::Cpu => "cpu backend",
                #[cfg(metal_backend)]
                ChatBackend::Metal => "metal backend",
                #[cfg(vulkan_backend)]
                ChatBackend::Vulkan => "vulkan seam",
            }
        );
        let loaded = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        return Ok(match backend {
            ChatBackend::Cpu => Box::new(infr_llama::chat::DiffusionGemmaChat::new_cpu(loaded)),
            #[cfg(metal_backend)]
            ChatBackend::Metal => Box::new(infr_llama::chat::DiffusionGemmaChat::new_metal(loaded)),
            #[cfg(vulkan_backend)]
            ChatBackend::Vulkan => Box::new(infr_llama::chat::DiffusionGemmaChat::new(loaded)),
        });
    }
    if let Some(draft_path) = cfg.spec.draft.as_deref() {
        return spec_chat_model(backend, gguf, tok, draft_path, cfg);
    }
    if cfg.spec.ngram {
        return ngram_spec_chat_model(backend, gguf, tok, cfg);
    }
    match backend {
        #[cfg(metal_backend)]
        ChatBackend::Metal => {
            let loaded = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
            if loaded.config().is_text_diffusion() {
                tracing::info!(
                    "[metal backend — masked text-diffusion forward on Metal via the agnostic compute graph]"
                );
                return Ok(Box::new(infr_llama::chat::TextDiffusionChat::new_metal(
                    loaded,
                )));
            }
            tracing::info!(
                "[metal backend — dense/MoE forward on Apple GPU via the agnostic compute graph, persistent KV session]"
            );
            Ok(Box::new(infr_llama::chat::MetalSeamChat::new(loaded)))
        }
        ChatBackend::Cpu => {
            let loaded = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
            if loaded.config().is_text_diffusion() {
                tracing::info!(
                    "[cpu backend — masked text-diffusion forward on CPU via the agnostic compute graph]"
                );
                return Ok(Box::new(infr_llama::chat::TextDiffusionChat::new(loaded)));
            }
            tracing::info!(
                "[cpu backend — dense/MoE forward on CPU via the agnostic compute graph, no GPU]"
            );
            Ok(Box::new(infr_llama::chat::CpuDenseChat::new(loaded)))
        }
        // Dense/MoE on the VULKAN agnostic seam — persistent multi-slot KV sessions (per-turn
        // suffix-only prefill), record-once decode replay, MoE expert auto-fit.
        #[cfg(vulkan_backend)]
        ChatBackend::Vulkan => {
            let loaded = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
            let is_text_diff = loaded.config().is_text_diffusion();
            validate_multi_arch(multi.as_ref(), is_dg, is_text_diff)?;
            if is_text_diff {
                tracing::info!(
                    "[vulkan seam — masked text-diffusion forward on Vulkan via the agnostic compute graph]"
                );
                return Ok(Box::new(infr_llama::chat::TextDiffusionChat::new_vulkan(
                    loaded,
                )));
            }
            if let Some(multi) = multi {
                tracing::info!(
                    "[vulkan multi-gpu — {}, persistent KV session]",
                    multi.summary(),
                );
                return Ok(Box::new(infr_llama::chat::MultiGpuVulkanChat::new(
                    loaded, multi,
                )?));
            }
            tracing::info!(
                "[vulkan seam — dense/MoE on the agnostic compute graph, persistent KV session]"
            );
            Ok(Box::new(infr_llama::chat::DenseSeamChat::new(loaded)))
        }
    }
}

/// Build the backend-generic speculative [`ChatModel`](infr_llama::chat::ChatModel) for run AND
/// serve when `spec.draft` (`--draft` / `INFR_SPEC_DRAFT`) is configured: supports CPU, Vulkan,
/// and Metal for both greedy (`sampling.temp == 0`) and stochastic (`sampling.temp > 0`) decoding.
fn spec_chat_model(
    backend: ChatBackend,
    gguf: &Path,
    tok: Option<&Path>,
    draft_path: &Path,
    cfg: &Arc<Config>,
) -> anyhow::Result<Box<dyn infr_llama::chat::ChatModel + Send>> {
    let target = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
    let draft = infr_llama::SeamModel::load_with(draft_path, None, cfg.clone())?;
    if draft.config().is_speculative_drafter() {
        infr_llama::seam::model::validate_specialized_draft(&target, &draft)?;
    }
    let k = cfg.spec.k;
    let (tb, db) = (
        std::fs::metadata(gguf).map_or(0, |m| m.len()),
        std::fs::metadata(draft_path).map_or(0, |m| m.len()),
    );
    if tb > 0 && db * 4 > tb {
        tracing::warn!(
            "[spec] warning: draft is more than 1/4 the target's size — \
             speculation only pays when the target is much larger"
        );
    }
    let backend_label = match backend {
        ChatBackend::Cpu => "cpu",
        #[cfg(vulkan_backend)]
        ChatBackend::Vulkan => "vulkan",
        #[cfg(metal_backend)]
        ChatBackend::Metal => "metal",
    };
    let drafter_label = if draft.config().eagle3 {
        "eagle3"
    } else if draft.config().dflash {
        "dflash"
    } else if draft.config().gemma4_assistant {
        "gemma4-assistant"
    } else {
        "draft"
    };
    let mode = if cfg.sampling.temp <= 0.0 || cfg.sampling.top_k == 1 {
        "greedy".to_string()
    } else {
        format!("stochastic (temp={})", cfg.sampling.temp)
    };
    tracing::info!("[{backend_label} spec — target + {k}-token {drafter_label} verify, {mode}]");
    Ok(Box::new(match backend {
        ChatBackend::Cpu => infr_llama::chat::SpecChat::new_cpu(target, draft, k),
        #[cfg(vulkan_backend)]
        ChatBackend::Vulkan => infr_llama::chat::SpecChat::new_vulkan(target, draft, k),
        #[cfg(metal_backend)]
        ChatBackend::Metal => infr_llama::chat::SpecChat::new_metal(target, draft, k),
    }))
}

/// Build the draft-free prompt-lookup n-gram [`ChatModel`](infr_llama::chat::ChatModel) for run
/// AND serve when `spec.ngram` (`--spec-ngram` / `INFR_SPEC_NGRAM`) is enabled: supports CPU,
/// Vulkan, and Metal for both greedy and stochastic decoding.
fn ngram_spec_chat_model(
    backend: ChatBackend,
    gguf: &Path,
    tok: Option<&Path>,
    cfg: &Arc<Config>,
) -> anyhow::Result<Box<dyn infr_llama::chat::ChatModel + Send>> {
    let target = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
    let k = cfg.spec.k;
    let ngram_min = cfg.spec.ngram_min;
    let ngram_max = cfg.spec.ngram_max;
    let backend_label = match backend {
        ChatBackend::Cpu => "cpu",
        #[cfg(vulkan_backend)]
        ChatBackend::Vulkan => "vulkan",
        #[cfg(metal_backend)]
        ChatBackend::Metal => "metal",
    };
    let mode = if cfg.sampling.temp <= 0.0 || cfg.sampling.top_k == 1 {
        "greedy".to_string()
    } else {
        format!("stochastic (temp={})", cfg.sampling.temp)
    };
    tracing::info!(
        "[{backend_label} spec — target + {k}-token prompt-lookup n-gram ({ngram_min}..={ngram_max}), {mode}]"
    );
    Ok(Box::new(match backend {
        ChatBackend::Cpu => {
            infr_llama::chat::SpecChat::new_ngram_cpu(target, k, ngram_min, ngram_max)
        }
        #[cfg(vulkan_backend)]
        ChatBackend::Vulkan => {
            infr_llama::chat::SpecChat::new_ngram_vulkan(target, k, ngram_min, ngram_max)
        }
        #[cfg(metal_backend)]
        ChatBackend::Metal => {
            infr_llama::chat::SpecChat::new_ngram_metal(target, k, ngram_min, ngram_max)
        }
    }))
}
