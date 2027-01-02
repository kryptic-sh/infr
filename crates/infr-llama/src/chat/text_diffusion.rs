//! [`TextDiffusionChat`]: the masked text-diffusion [`ChatModel`] (`dream`, `llada`, `llada-moe`)
//! on CPU, Vulkan, or Metal.

use super::ChatModel;
#[cfg(metal_backend)]
use crate::diffusion::MetalMaskedDiffusionSession;
#[cfg(vulkan_backend)]
use crate::diffusion::VulkanMaskedDiffusionSession;
use crate::diffusion::{
    CpuMaskedDiffusionSession, MaskedDiffusionParams, MaskedDiffusionSession, StepView,
    masked_diffusion_generate,
};
use crate::{GenStats, SeamModel};
use anyhow::Result;

enum TextDiffusionSession {
    Cpu(Box<CpuMaskedDiffusionSession>),
    #[cfg(vulkan_backend)]
    Vulkan(Box<VulkanMaskedDiffusionSession>),
    #[cfg(metal_backend)]
    Metal(Box<MetalMaskedDiffusionSession>),
}

impl TextDiffusionSession {
    fn reset(&mut self) {
        match self {
            Self::Cpu(s) => s.reset(),
            #[cfg(vulkan_backend)]
            Self::Vulkan(s) => s.reset(),
            #[cfg(metal_backend)]
            Self::Metal(s) => s.reset(),
        }
    }
}

impl MaskedDiffusionSession for TextDiffusionSession {
    fn step_logits(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<Vec<f32>> {
        match self {
            Self::Cpu(s) => s.step_logits(model, tokens),
            #[cfg(vulkan_backend)]
            Self::Vulkan(s) => s.step_logits(model, tokens),
            #[cfg(metal_backend)]
            Self::Metal(s) => s.step_logits(model, tokens),
        }
    }
}

/// Masked text-diffusion chat adapter (`dream`, `llada`, `llada-moe`) running on CPU
/// ([`CpuMaskedDiffusionSession`]) or Vulkan (`VulkanMaskedDiffusionSession`) via
/// [`masked_diffusion_generate`].
pub struct TextDiffusionChat {
    model: SeamModel,
    sess: TextDiffusionSession,
    owner: super::CacheOwner,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl TextDiffusionChat {
    /// Reference CPU session (`INFR_DEV=cpu`).
    pub fn new(model: SeamModel) -> Self {
        Self::new_cpu(model)
    }

    /// Reference CPU session (`INFR_DEV=cpu`).
    pub fn new_cpu(model: SeamModel) -> Self {
        Self {
            model,
            sess: TextDiffusionSession::Cpu(Box::new(CpuMaskedDiffusionSession::new())),
            owner: Default::default(),
        }
    }

    /// Production Vulkan session on the default GPU.
    #[cfg(vulkan_backend)]
    pub fn new_vulkan(model: SeamModel) -> Self {
        Self {
            model,
            sess: TextDiffusionSession::Vulkan(Box::new(VulkanMaskedDiffusionSession::new())),
            owner: Default::default(),
        }
    }

    /// Production Vulkan session pinned to physical device `idx` (`VulkanN`).
    #[cfg(vulkan_backend)]
    pub fn new_vulkan_on(model: SeamModel, idx: usize) -> Self {
        Self {
            model,
            sess: TextDiffusionSession::Vulkan(Box::new(VulkanMaskedDiffusionSession::new_on(idx))),
            owner: Default::default(),
        }
    }

    /// Production Metal session on Apple Silicon.
    #[cfg(metal_backend)]
    pub fn new_metal(model: SeamModel) -> Self {
        Self {
            model,
            sess: TextDiffusionSession::Metal(Box::new(MetalMaskedDiffusionSession::new())),
            owner: Default::default(),
        }
    }

    fn effective_max_ctx(&mut self) -> Result<usize> {
        match &mut self.sess {
            TextDiffusionSession::Cpu(_) => Ok(crate::seam::one_shot_ctx(
                self.model.config(),
                self.model.engine_cfg(),
            )),
            #[cfg(vulkan_backend)]
            TextDiffusionSession::Vulkan(s) => Ok(s.ensure_session(&self.model)?.max_ctx),
            #[cfg(metal_backend)]
            TextDiffusionSession::Metal(s) => Ok(s.ensure_session(&self.model)?.max_ctx),
        }
    }

    fn generate_impl(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
        on_step: Option<&mut dyn FnMut(StepView)>,
    ) -> Result<GenStats> {
        let arch = self
            .model
            .config()
            .text_diffusion_arch()
            .unwrap_or("text-diffusion");
        if let Some(r) = req {
            r.sampling().refuse_seam_only_fields(arch)?;
        }
        if self
            .owner
            .hand_to(req.and_then(crate::sampling::RequestCtx::tenant))
        {
            self.sess.reset();
        }

        let Some(mask_token_id) = self.model.config().mask_token else {
            anyhow::bail!(
                "arch={arch} has no mask token (`tokenizer.ggml.mask_token_id` or `<|mask|>`/`[MASK]` in vocabulary)"
            );
        };

        let max_ctx = self.effective_max_ctx()?;
        let cfg = self.model.config();
        if prompt_tokens.len() >= max_ctx {
            return Err(crate::ContextOverflow {
                prompt: prompt_tokens.len(),
                r#gen: 0,
                max_ctx,
            }
            .into());
        }
        let room = max_ctx.saturating_sub(prompt_tokens.len());
        let plan_max_new = max_new.min(room);
        let trimmed = plan_max_new < max_new;

        let seed = req
            .and_then(|r| r.sampling().seed)
            .or_else(|| self.model.engine_cfg().sampling.seed)
            .unwrap_or(42);
        let sampler = crate::sampling::Sampler::resolve(req, &self.model.engine_cfg().sampling);
        let mut params = MaskedDiffusionParams::for_config(cfg, plan_max_new, seed);
        params.mask_token_id = mask_token_id;
        params.temperature = sampler.temp;
        params.top_k = sampler.top_k;
        params.top_p = sampler.top_p;

        let stop = || crate::sampling::abort_requested(req);
        let result = masked_diffusion_generate(
            &mut self.sess,
            &self.model,
            prompt_tokens,
            cfg.vocab,
            &cfg.eos_ids,
            &params,
            plan_max_new,
            on_step,
            Some(&stop),
        )?;

        let tokenizer = self.model.tokenizer();
        let mut printed = crate::StreamOffsets::default();
        crate::stream_block(
            tokenizer,
            &mut printed,
            &result.tokens,
            req,
            &mut |p: &str| on_piece(p),
        );
        crate::finish_stream(&mut printed, crate::tail_flush(req), &mut |p: &str| {
            on_piece(p)
        });

        let mut stats = result.stats;
        stats.ctx_full |= trimmed && stats.n_gen >= plan_max_new && !stats.natural_stop;
        Ok(stats)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for TextDiffusionChat {
    fn render_model(&self) -> &SeamModel {
        &self.model
    }

    fn supports_constraint(&self) -> bool {
        false
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        self.ctx_len().map(|c| c.saturating_sub(1))
    }

    fn device_name(&self) -> Option<String> {
        match &self.sess {
            TextDiffusionSession::Cpu(_) => Some("cpu".into()),
            #[cfg(vulkan_backend)]
            TextDiffusionSession::Vulkan(s) => s.device_name(),
            #[cfg(metal_backend)]
            TextDiffusionSession::Metal(s) => s.device_name(),
        }
    }

    fn ctx_len(&self) -> Option<usize> {
        match &self.sess {
            TextDiffusionSession::Cpu(_) => Some(crate::seam::one_shot_ctx(
                self.model.config(),
                self.model.engine_cfg(),
            )),
            #[cfg(vulkan_backend)]
            TextDiffusionSession::Vulkan(s) => s.max_ctx().or_else(|| {
                Some(crate::seam::one_shot_ctx(
                    self.model.config(),
                    self.model.engine_cfg(),
                ))
            }),
            #[cfg(metal_backend)]
            TextDiffusionSession::Metal(s) => s.max_ctx().or_else(|| {
                Some(crate::seam::one_shot_ctx(
                    self.model.config(),
                    self.model.engine_cfg(),
                ))
            }),
        }
    }

    fn reset_kv(&mut self) {
        self.sess.reset();
    }

    fn warmup(&mut self) -> Result<()> {
        #[cfg(vulkan_backend)]
        let is_gpu = matches!(self.sess, TextDiffusionSession::Vulkan(_));
        #[cfg(metal_backend)]
        let is_gpu = matches!(self.sess, TextDiffusionSession::Metal(_));
        #[cfg(not(any(vulkan_backend, metal_backend)))]
        let is_gpu = false;
        if is_gpu {
            crate::with_profiling_suppressed(|| -> Result<()> {
                let tok = self.model.config().mask_token.unwrap_or(0);
                let _ = self.sess.step_logits(&self.model, &[tok, tok])?;
                self.sess.reset();
                Ok(())
            })?;
        }
        Ok(())
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        let prompt_tokens = self.model.encode(prompt)?;
        self.generate_impl(&prompt_tokens, max_new, req, on_piece, None)
    }

    fn generate_ids(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        Some(self.generate_impl(prompt_tokens, max_new, req, on_piece, None))
    }

    fn generate_with_step_hook(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
        on_step: Option<&mut dyn FnMut(StepView)>,
    ) -> Result<GenStats> {
        let prompt_tokens = self.model.encode(prompt)?;
        self.generate_impl(&prompt_tokens, max_new, req, on_piece, on_step)
    }
}
