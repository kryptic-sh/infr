//! Metal-backed [`ChatModel`]s (macOS only): [`MetalSeamChat`] (dense/MoE persistent-session
//! twin of `DenseSeamChat`) and [`SpecMetalChat`] (target+draft speculative decode).

#[cfg(metal_backend)]
use super::ChatModel;
#[cfg(metal_backend)]
use crate::{GenStats, SeamModel};
#[cfg(metal_backend)]
use anyhow::Result;
#[cfg(metal_backend)]
use infr_core::backend::Backend;

/// Metal seam backend for dense/MoE with a persistent session — the Apple-GPU twin of
/// `DenseSeamChat`: weights upload once, the KV cache persists
/// across turns, and each turn prefills only the suffix that differs from the previous rendered
/// history.
#[cfg(metal_backend)]
pub struct MetalSeamChat {
    model: SeamModel,
    session: Option<crate::seam::model::DenseMetalSession>,
    mtp: crate::mtp::MtpGate,
}

#[cfg(metal_backend)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl MetalSeamChat {
    pub fn new(model: SeamModel) -> Self {
        Self {
            model,
            session: None,
            mtp: Default::default(),
        }
    }

    fn ensure_session(&mut self) -> Result<()> {
        if self.session.is_none() {
            // `device.ctx` (INFR_CTX) shared size grammar; % resolves against the trained context
            // (this path has no VRAM-fit calc — the Metal working-set guard is the backstop).
            let train = self.model.config().n_ctx_train;
            let max_ctx = super::cfg_ctx(self.model.engine_cfg(), train).unwrap_or(train);
            self.session = Some(self.model.metal_session(max_ctx)?);
        }
        Ok(())
    }

    fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        // MTP (INFR_MTP=1 on a qwen35 head-bearing GGUF): the draft-verify-catchup loop over the
        // Metal trunk + head, instead of the plain session decode. The committed stream is the
        // target's greedy stream (the same invariant Vulkan MTP holds), so the two are
        // token-identical — pinned by the greedy-equivalence check in the CLI validation.
        if self.mtp.wants(&self.model)? {
            let head = self.mtp.head().expect("the gate loaded it");
            return crate::mtp::generate_mtp_spec_metal_tokens(
                &self.model,
                head,
                prompt_tokens,
                max_new,
                req,
                |p| on_piece(p),
            );
        }
        self.ensure_session()?;
        self.model.generate_metal_session_tokens(
            self.session.as_mut().expect("ensure_session opened it"),
            prompt_tokens,
            max_new,
            None,
            req,
            |p| on_piece(p),
        )
    }
}

#[cfg(metal_backend)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for MetalSeamChat {
    fn render_model(&self) -> &SeamModel {
        &self.model
    }

    fn reset_kv(&mut self) {
        super::reset_session(&mut self.session);
    }

    fn warmup(&mut self) -> Result<()> {
        // The shared session warmup, UNWRAPPED — no `with_profiling_suppressed` here, unlike the
        // vulkan/diffusion paths. The Metal backend resolves `prof.ops` at CONSTRUCTION, which
        // happens inside this first generate, so wrapping the call would resolve `profiling: false`
        // and disable the profiler for the whole session rather than just the warmup.
        //
        // The warmup forward is still excluded from the profile: `ProfileGate::enabled` consults
        // the process-wide suppression flag at CALL time (and this backend's own RAII counter),
        // so a bench that suppresses around its untimed turns gets a table of the timed reps.
        self.warmup_session()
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

    /// One row of the session is kept for the first reply token (see `reply_budget`).
    fn max_prompt_tokens(&self) -> Option<usize> {
        self.session.as_ref().map(|s| s.max_ctx.saturating_sub(1))
    }

    fn device_name(&self) -> Option<String> {
        self.session.as_ref().map(|s| s.be.capabilities().name)
    }

    fn bench_device(&self) -> Option<crate::BenchDevice> {
        self.device_name().map(crate::BenchDevice::metal)
    }

    fn ctx_len(&self) -> Option<usize> {
        self.session.as_ref().map(|s| s.max_ctx)
    }

    fn generate_constrained(
        &mut self,
        prompt: &str,
        max_new: usize,
        constraint: &mut crate::grammar::Constraint,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        self.ensure_session()?;
        self.model.generate_metal_session_constrained(
            self.session.as_mut().expect("ensure_session opened it"),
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
        Some((|| {
            self.ensure_session()?;
            self.model.generate_metal_session_tokens(
                self.session.as_mut().expect("ensure_session opened it"),
                prompt_tokens,
                max_new,
                Some(constraint),
                req,
                |p| on_piece(p),
            )
        })())
    }

    fn supports_embeddings(&self) -> bool {
        true
    }

    fn embed_ids_with_stats(
        &mut self,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<(Vec<f32>, usize)> {
        self.ensure_session()?;
        self.model.embed_metal_session_ids(
            self.session.as_mut().expect("ensure_session opened it"),
            tokens,
            req,
        )
    }
}

/// Speculative Metal chat (`INFR_SPEC_DRAFT=<gguf>`): thin macOS compatibility wrapper delegating
/// to the backend-generic [`super::SpecChat`].
#[cfg(metal_backend)]
pub struct SpecMetalChat(super::SpecChat);

#[cfg(metal_backend)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SpecMetalChat {
    pub fn new(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        Self(super::SpecChat::new_metal(target, draft, k))
    }
}

#[cfg(metal_backend)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for SpecMetalChat {
    fn render_model(&self) -> &SeamModel {
        self.0.render_model()
    }

    fn supports_constraint(&self) -> bool {
        self.0.supports_constraint()
    }

    fn reset_kv(&mut self) {
        self.0.reset_kv();
    }

    fn device_name(&self) -> Option<String> {
        self.0.device_name()
    }

    fn ctx_len(&self) -> Option<usize> {
        self.0.ctx_len()
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        self.0.max_prompt_tokens()
    }

    fn warmup(&mut self) -> Result<()> {
        self.0.warmup()
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        self.0.generate(prompt, max_new, req, on_piece)
    }

    fn generate_ids(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        self.0.generate_ids(prompt_tokens, max_new, req, on_piece)
    }
}
