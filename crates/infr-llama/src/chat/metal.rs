//! Metal-backed [`ChatModel`]s (macOS only): [`MetalSeamChat`] (dense/MoE persistent-session
//! twin of [`crate::chat::DenseSeamChat`]) and [`SpecMetalChat`] (target+draft speculative decode).

#[cfg(target_os = "macos")]
use super::ChatModel;
#[cfg(target_os = "macos")]
use crate::{GenStats, SeamModel};
#[cfg(target_os = "macos")]
use anyhow::Result;
#[cfg(target_os = "macos")]
use infr_core::backend::Backend;

/// Metal seam backend for dense/MoE with a persistent session — the Apple-GPU twin of
/// [`DenseSeamChat`](crate::chat::DenseSeamChat): weights upload once, the KV cache persists
/// across turns, and each turn prefills only the suffix that differs from the previous rendered
/// history.
#[cfg(target_os = "macos")]
pub struct MetalSeamChat {
    model: SeamModel,
    session: Option<crate::seam::model::DenseMetalSession>,
    mtp: crate::mtp::MtpGate,
}

#[cfg(target_os = "macos")]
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
        if !crate::sampling::adjusts_logits(req) && self.mtp.wants(&self.model)? {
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

#[cfg(target_os = "macos")]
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

/// Speculative Metal chat (`INFR_SPEC_DRAFT=<gguf>`): TARGET model verified decode with a small
/// same-tokenizer DRAFT proposing k tokens per round. Greedy-only — the committed stream is
/// exactly the target's greedy stream. Pays off for ≥8B-class targets (see issue #16's
/// measurements); the CLI warns when the size ratio looks too thin.
#[cfg(target_os = "macos")]
pub struct SpecMetalChat {
    target: SeamModel,
    draft: SeamModel,
    k: usize,
    target_session: Option<crate::seam::model::DenseMetalSession>,
    draft_session: Option<crate::seam::model::DenseMetalSession>,
    owner: super::CacheOwner,
}

#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SpecMetalChat {
    pub fn new(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        Self {
            target,
            draft,
            k,
            target_session: None,
            draft_session: None,
            owner: Default::default(),
        }
    }

    fn ensure_sessions(&mut self) -> Result<()> {
        if self.target_session.is_none() {
            // TWO models + TWO KV caches share the working set — a full-n_ctx_train pair
            // (40k tokens on qwen3) thrashes an 18 GB machine into second-long forwards.
            // Default to 8k unless `device.ctx` (INFR_CTX) says otherwise (shared size grammar;
            // % of the trained context, same note as ensure_session above).
            let train = self.target.config().n_ctx_train;
            let max_ctx =
                super::cfg_ctx(self.target.engine_cfg(), train).unwrap_or_else(|| train.min(8192));
            // Stored together: the guard above reads only one of the two.
            let target = self.target.metal_session(max_ctx)?;
            let draft = self.draft.metal_session(max_ctx)?;
            self.target_session = Some(target);
            self.draft_session = Some(draft);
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
        // `generate_metal_spec` decodes greedily on the process sampler (reading only the cancel
        // latch and tail-flush flag from `req`), so a request's logit bias, min-p, logprobs or
        // penalties would be ignored.
        if let Some(r) = req {
            r.sampling().refuse_seam_only_fields("Metal speculative")?;
        }
        // Its slots are picked without a tenant, so one pair of caches serves every request: a
        // change of tenant starts from empty ones, and nothing of another's is reused.
        if self
            .owner
            .hand_to(req.and_then(crate::sampling::RequestCtx::tenant))
        {
            super::reset_session(&mut self.target_session);
            super::reset_session(&mut self.draft_session);
        }
        self.ensure_sessions()?;
        // Split borrows: sessions come out of the options for the call.
        let mut ts = self
            .target_session
            .take()
            .expect("ensure_sessions opened it");
        let mut ds = self
            .draft_session
            .take()
            .expect("ensure_sessions opened it");
        let r = self.target.generate_metal_spec_tokens(
            &mut ts,
            &self.draft,
            &mut ds,
            prompt_tokens,
            max_new,
            self.k,
            req,
            |p| on_piece(p),
        );
        self.target_session = Some(ts);
        self.draft_session = Some(ds);
        r
    }
}

#[cfg(target_os = "macos")]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for SpecMetalChat {
    fn render_model(&self) -> &SeamModel {
        &self.target
    }

    /// The draft/verify loop has no grammar path.
    fn supports_constraint(&self) -> bool {
        false
    }

    fn device_name(&self) -> Option<String> {
        self.target_session
            .as_ref()
            .map(|s| s.be.capabilities().name)
    }

    fn ctx_len(&self) -> Option<usize> {
        self.target_session.as_ref().map(|s| s.max_ctx)
    }

    fn warmup(&mut self) -> Result<()> {
        // Compile BOTH models' pipelines now (a spec round drives target prefill, draft decode,
        // and the batched verify) so serve's first request doesn't pay two cold starts.
        self.generate("Hi", 2, None, &mut |_| {})?;
        // Drop the warmup tokens so the first real prompt prefills clean slots from row 0. Both
        // sessions, so this can't use the shared `warmup_session` (whose discard is `reset_kv`,
        // which this backend deliberately leaves a no-op — see the trait's doc).
        super::reset_session(&mut self.target_session);
        super::reset_session(&mut self.draft_session);
        Ok(())
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        let prompt_tokens = self.target.encode(prompt)?;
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
}
