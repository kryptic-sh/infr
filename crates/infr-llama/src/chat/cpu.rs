//! [`CpuDenseChat`]: the CPU reference [`ChatModel`] for dense/MoE (`INFR_DEV=cpu`).

use super::ChatModel;
use crate::{GenStats, SeamModel};
use anyhow::Result;

/// CPU reference backend (`INFR_DEV=cpu`) for dense/MoE: the agnostic compute-graph forward, no
/// GPU. It keeps its conversations' KV caches (and per-slot MTP head cache + draft state when
/// `INFR_MTP=1`) between turns, so each turn prefills only what follows the prefix a slot holds.
pub struct CpuDenseChat {
    model: SeamModel,
    mtp: crate::mtp::MtpGate,
    session: crate::seam::model::CpuSession,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuDenseChat {
    pub fn new(model: SeamModel) -> Self {
        Self {
            model,
            mtp: Default::default(),
            session: Default::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn session(&self) -> &crate::seam::model::CpuSession {
        &self.session
    }

    fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        // CPU MTP (INFR_MTP=1 on a head-bearing qwen35 GGUF): the exact-f32 reference for the
        // draft-verify loop — its acceptance rate is the oracle a GPU backend's alpha is judged
        // against (a backend whose head numerics drift from its trunk shows a lower alpha here).
        if self.mtp.wants(&self.model)? {
            let head = self.mtp.head().expect("the gate loaded it");
            return self.model.generate_cpu_mtp_session_tokens(
                &mut self.session,
                head,
                prompt_tokens,
                max_new,
                req,
                |p| on_piece(p),
            );
        }
        self.model.generate_cpu_session_tokens(
            &mut self.session,
            prompt_tokens,
            max_new,
            None, // constraint
            req,
            |p| on_piece(p),
        )
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for CpuDenseChat {
    fn render_model(&self) -> &SeamModel {
        &self.model
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn reset_kv(&mut self) {
        self.session.reset_cache();
    }

    /// As a session's: one row of the context is kept for the first reply token.
    fn max_prompt_tokens(&self) -> Option<usize> {
        let ctx = crate::seam::one_shot_ctx(self.model.config(), self.model.engine_cfg());
        Some(ctx.saturating_sub(1))
    }

    fn device_name(&self) -> Option<String> {
        Some("cpu".into())
    }

    fn bench_device(&self) -> Option<crate::BenchDevice> {
        Some(crate::BenchDevice::cpu())
    }

    fn ctx_len(&self) -> Option<usize> {
        Some(crate::seam::one_shot_ctx(
            self.model.config(),
            self.model.engine_cfg(),
        ))
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        let prompt_tokens = self.model.encode(prompt)?;
        self.generate_tokens(&prompt_tokens, max_new, req, on_piece)
    }

    fn generate_ids(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        Some(self.generate_tokens(prompt_tokens, max_new, req, on_piece))
    }

    fn supports_constraint(&self) -> bool {
        true
    }

    /// The constrained span runs on the plain CPU forward, never MTP: as on Vulkan, the grammar
    /// steps one token at a time and has nothing to verify a draft against.
    fn generate_constrained(
        &mut self,
        prompt: &str,
        max_new: usize,
        constraint: &mut crate::grammar::Constraint,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        self.model.generate_cpu_session(
            &mut self.session,
            prompt,
            max_new,
            Some(constraint),
            req,
            |p| on_piece(p),
        )
    }

    fn generate_ids_constrained(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: &mut crate::grammar::Constraint,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        Some(self.model.generate_cpu_session_tokens(
            &mut self.session,
            prompt_tokens,
            max_new,
            Some(constraint),
            req,
            |p| on_piece(p),
        ))
    }

    fn supports_embeddings(&self) -> bool {
        true
    }

    fn embed_ids_with_stats(
        &mut self,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<(Vec<f32>, usize)> {
        self.model
            .embed_cpu_session_ids(&mut self.session, tokens, req)
    }
}
