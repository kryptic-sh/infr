//! The chat-model funnel: build the [`infr_llama::chat::ChatModel`] for the selected backend.

use crate::*;

/// The backends the chat funnel ([`build_chat_model`]) builds a model for: [`Backend`] without
/// Metal off macOS, so a match over it is exhaustive on every target.
enum ChatBackend {
    Cpu,
    Vulkan,
    #[cfg(target_os = "macos")]
    Metal,
}

/// Narrow `backend` to what the chat funnel can build; off macOS the Metal backend is refused here,
/// before any model is opened.
fn chat_backend(backend: Backend) -> anyhow::Result<ChatBackend> {
    match backend {
        Backend::Cpu => Ok(ChatBackend::Cpu),
        Backend::Vulkan(_) => Ok(ChatBackend::Vulkan),
        #[cfg(target_os = "macos")]
        Backend::Metal => Ok(ChatBackend::Metal),
        #[cfg(not(target_os = "macos"))]
        Backend::Metal => anyhow::bail!("the Metal backend is only available on macOS"),
    }
}

/// Build the per-backend generation primitive (`ChatModel`) for run AND serve, from the backend the
/// resolved config selects ([`selected_backend`]) and the cheap diffusion-gemma arch peek the caller
/// already did. ONE funnel so `cmd_run` and `cmd_serve` can never disagree on how a backend is
/// constructed (the DG→Metal→CPU→Vulkan selection used to be copy-pasted in both). The backend
/// banner goes to stderr on both surfaces.
pub(super) fn build_chat_model(
    gguf: &Path,
    tok: Option<&Path>,
    is_dg: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<Box<dyn infr_llama::chat::ChatModel + Send>> {
    let backend = chat_backend(selected_backend(cfg)?)?;
    if is_dg {
        // diffusion-gemma (Phase 3/D, docs/models/diffusion-gemma.md): the entropy-bound block-diffusion
        // loop over a persistent session — Vulkan by default, CPU under INFR_DEV=cpu, Metal under
        // INFR_DEV=metal (macOS only; `chat_backend` refuses it on other targets).
        tracing::info!(
            "[{} — diffusion-gemma entropy-bound block decode]",
            match backend {
                ChatBackend::Cpu => "cpu backend",
                #[cfg(target_os = "macos")]
                ChatBackend::Metal => "metal backend",
                ChatBackend::Vulkan => "vulkan seam",
            }
        );
        let loaded = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        return Ok(match backend {
            ChatBackend::Cpu => Box::new(infr_llama::chat::DiffusionGemmaChat::new_cpu(loaded)),
            #[cfg(target_os = "macos")]
            ChatBackend::Metal => Box::new(infr_llama::chat::DiffusionGemmaChat::new_metal(loaded)),
            ChatBackend::Vulkan => Box::new(infr_llama::chat::DiffusionGemmaChat::new(loaded)),
        });
    }
    match backend {
        #[cfg(target_os = "macos")]
        ChatBackend::Metal => {
            tracing::info!(
                "[metal backend — dense/MoE forward on Apple GPU via the agnostic compute graph, persistent KV session]"
            );
            metal_chat_model(gguf, tok, cfg)
        }
        ChatBackend::Cpu => {
            tracing::info!(
                "[cpu backend — dense/MoE forward on CPU via the agnostic compute graph, no GPU]"
            );
            Ok(Box::new(infr_llama::chat::CpuDenseChat::new(
                infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?,
            )))
        }
        // The default: dense/MoE on the VULKAN agnostic seam — persistent multi-slot KV sessions
        // (per-turn suffix-only prefill), record-once decode replay, MoE expert auto-fit. qwen35
        // (Qwen3.5) lands here too (same seam, `Config::from_gguf` + `MixerW::DeltaNet`), as does
        // llama4 Scout (its Q2_K bank runs on the paged expert cache).
        ChatBackend::Vulkan => {
            tracing::info!(
                "[vulkan seam — dense/MoE on the agnostic compute graph, persistent KV session]"
            );
            Ok(Box::new(infr_llama::chat::DenseSeamChat::new(
                infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?,
            )))
        }
    }
}

/// The Metal dense/MoE [`ChatModel`] for run AND serve: the persistent-session seam chat, or —
/// with `INFR_SPEC_DRAFT=<gguf>` — speculative decoding (a small same-tokenizer draft proposes up
/// to `INFR_SPEC_K` tokens per round, default 6; one batched target forward verifies; greedy-only,
/// pays off for ~8B-class targets — issue #16). One selection funnel so run and serve can never
/// disagree on how the Metal model is built.
#[cfg(target_os = "macos")]
fn metal_chat_model(
    gguf: &Path,
    tok: Option<&Path>,
    cfg: &Arc<Config>,
) -> anyhow::Result<Box<dyn infr_llama::chat::ChatModel + Send>> {
    if let Some(draft_path) = cfg.spec.draft.clone() {
        // Spec decode is GREEDY-ONLY: the draft/verify equality check assumes argmax, so a
        // non-zero temperature would reject every correctly-drafted token. This used to be forced
        // by writing `INFR_TEMP=0` into the process (`publish_transitional_greedy`, since
        // deleted); now it is pinned on the VALUE the two models are loaded with, which is where
        // the sampler reads it — the env write had already stopped being observed by anything.
        let cfg = &{
            let mut greedy = (**cfg).clone();
            greedy.sampling.temp = 0.0;
            Arc::new(greedy)
        };
        // Target and draft get the SAME config — a process loading both hands them one value,
        // which is exactly what the shared environment did.
        let target = infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?;
        let draft = infr_llama::SeamModel::load_with(&draft_path, None, cfg.clone())?;
        // Upper bound on the draft length; the driver adapts the actual k per round to recent
        // acceptance (verify cost scales with rows on this hardware, so over-drafting
        // low-acceptance text costs real time).
        let k = cfg.spec.k;
        let (tb, db) = (
            std::fs::metadata(gguf).map(|m| m.len()).unwrap_or(0),
            std::fs::metadata(&draft_path).map(|m| m.len()).unwrap_or(0),
        );
        if db * 4 > tb {
            tracing::warn!(
                "[spec] warning: draft is more than 1/4 the target's size — \
                 speculation only pays when the target is much larger (see #16)"
            );
        }
        tracing::info!("[metal spec — target + {k}-token draft verify, greedy (sampling.temp=0)]");
        Ok(Box::new(infr_llama::chat::SpecMetalChat::new(
            target, draft, k,
        )))
    } else {
        Ok(Box::new(infr_llama::chat::MetalSeamChat::new(
            infr_llama::SeamModel::load_with(gguf, tok, cfg.clone())?,
        )))
    }
}
