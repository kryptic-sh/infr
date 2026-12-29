//! [`TextDiffusionChat`]: the CPU masked text-diffusion [`ChatModel`] (`dream`, `llada`, `llada-moe`).

use super::ChatModel;
use crate::diffusion::{
    CpuMaskedDiffusionSession, MaskedDiffusionParams, StepView, masked_diffusion_generate,
};
use crate::{GenStats, SeamModel};
use anyhow::Result;

/// Masked text-diffusion chat adapter (`dream`, `llada`, `llada-moe`) running on CPU via
/// [`CpuMaskedDiffusionSession`] and [`masked_diffusion_generate`].
pub struct TextDiffusionChat {
    model: SeamModel,
    sess: CpuMaskedDiffusionSession,
    owner: super::CacheOwner,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl TextDiffusionChat {
    pub fn new(model: SeamModel) -> Self {
        Self {
            model,
            sess: CpuMaskedDiffusionSession::new(),
            owner: Default::default(),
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

        let cfg = self.model.config();
        let Some(mask_token_id) = cfg.mask_token else {
            anyhow::bail!(
                "arch={arch} has no mask token (`tokenizer.ggml.mask_token_id` or `<|mask|>`/`[MASK]` in vocabulary)"
            );
        };

        let max_ctx = crate::seam::one_shot_ctx(cfg, self.model.engine_cfg());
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
        Some(
            crate::seam::one_shot_ctx(self.model.config(), self.model.engine_cfg())
                .saturating_sub(1),
        )
    }

    fn device_name(&self) -> Option<String> {
        Some("cpu".into())
    }

    fn ctx_len(&self) -> Option<usize> {
        Some(crate::seam::one_shot_ctx(
            self.model.config(),
            self.model.engine_cfg(),
        ))
    }

    fn reset_kv(&mut self) {
        self.sess.reset();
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
