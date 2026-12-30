//! [`SeamModel`] on the Metal backend: the persistent session, generation and bench.

use super::reply::ReplyStream;
use super::*;

/// A persistent Metal seam session — the Apple-GPU twin of [`DenseVulkanSession`]: owns the
/// backend and the conversation `SlotPool`, so every later
/// [`SeamModel::generate_metal_session`] call prefills only the suffix that differs from its
/// slot's previous turn, and concurrent conversations (serve) each keep their own KV slot off
/// the one shared weight upload. Slot switches re-record the decode replay tape (its fingerprint
/// covers the bound KV/IO buffers' allocation uids) — one graph-walk token per switch, never a
/// stale replay.
#[cfg(target_os = "macos")]
pub type DenseMetalSession = DenseSession<infr_metal::MetalBackend>;

#[cfg(target_os = "macos")]
impl DenseMetalSession {
    /// The name of the physical Metal device this session bound (`MTLDevice.name`).
    pub fn device_name(&self) -> String {
        self.be.capabilities().name
    }

    /// Record every Metal kernel name dispatched through this session's backend.
    pub fn observe_dispatches(&self, on: bool) {
        self.be.observe_dispatches(on);
    }

    /// Return the Metal kernel names dispatched since observation was enabled.
    pub fn dispatched_kernel_names(&self) -> Vec<&'static str> {
        self.be.dispatched_kernel_names()
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SeamModel {
    /// Open a persistent Metal seam session (the Apple-GPU twin of
    /// [`vulkan_session`](Self::vulkan_session)): weights uploaded ONCE, KV sized to `max_ctx`,
    /// later calls prefill only the un-cached suffix.
    #[cfg(target_os = "macos")]
    pub fn metal_session(&self, max_ctx: usize) -> Result<DenseMetalSession> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "metal")?;
        let mtl = infr_metal::MetalBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("metal init: {e}"))?;
        Ok(DenseMetalSession {
            be: mtl,
            pool: SlotPool::new(),
            max_ctx: self.session_ctx(max_ctx),
            cfg: self.ecfg.clone(),
            ext: (),
        })
    }

    /// Greedy generation on the Metal seam through a persistent session (see
    /// [`metal_session`](Self::metal_session)). `stats.n_prompt` reports the tokens actually
    /// PREFILLED (the un-cached suffix) — the TTFT-honest count.
    #[cfg(target_os = "macos")]
    pub fn generate_metal_session(
        &self,
        session: &mut DenseMetalSession,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        self.generate_metal_session_constrained(session, prompt, max_new, None, req, on_piece)
    }

    /// [`generate_metal_session`](Self::generate_metal_session) with an optional llguidance
    /// grammar constraint (serve's forced tool_choice) applied to the decode.
    #[cfg(target_os = "macos")]
    pub fn generate_metal_session_constrained(
        &self,
        session: &mut DenseMetalSession,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        self.generate_metal_session_tokens(
            session,
            &prompt_tokens,
            max_new,
            constraint,
            req,
            on_piece,
        )
    }

    /// Token-id twin of [`generate_metal_session_constrained`](Self::generate_metal_session_constrained),
    /// streaming decoded text through `on_piece`.
    #[cfg(target_os = "macos")]
    pub fn generate_metal_session_tokens(
        &self,
        session: &mut DenseMetalSession,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        let mut reply = ReplyStream::new(&self.tokenizer, req, on_piece);
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            prompt_tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let budget = reply_budget(max_new, session.max_ctx, prompt_tokens.len());
        let res = crate::seam::generate_dense_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            prompt_tokens,
            budget,
            |id| reply.push(id),
            &mut session.pool.slots[slot],
            session.max_ctx,
            constraint,
            req,
        );
        session.refresh_max_ctx(slot);
        let (_generated, mut stats) = res?;
        reply.finish();
        let effective_budget = reply_budget(max_new, session.max_ctx, prompt_tokens.len());
        stats.ctx_full = crate::ran_out_of_context(max_new, effective_budget, &stats);
        Ok(stats)
    }

    /// Sequence embedding through a persistent Metal session; returns `(vector, n_cached)`.
    #[cfg(target_os = "macos")]
    pub fn embed_metal_session_ids(
        &self,
        session: &mut DenseMetalSession,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<(Vec<f32>, usize)> {
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let res = crate::seam::embed_dense_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
            &mut session.pool.slots[slot],
            session.max_ctx,
            req,
        );
        session.refresh_max_ctx(slot);
        res
    }

    /// Run one non-causal text diffusion forward over `tokens` on a persistent Metal session
    /// ([`DenseMetalSession`]), keeping weights and session buffers warm across diffusion steps.
    #[cfg(target_os = "macos")]
    pub fn text_diffusion_step_logits_metal(
        &self,
        session: &mut DenseMetalSession,
        tokens: &[u32],
        req: Option<&crate::sampling::RequestCtx>,
    ) -> Result<Vec<f32>> {
        let slot = session.pool.pick(
            &session.be,
            &self.cfg,
            &session.cfg,
            tokens,
            req.and_then(|r| r.tenant()),
        )?;
        let max_ctx = session.max_ctx;
        let res = crate::seam::text_diffusion_logits_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            tokens,
            &mut session.pool.slots[slot],
            max_ctx,
            req,
        );
        session.refresh_max_ctx(slot);
        res
    }

    /// Greedy generation on the reference **Metal** backend through the agnostic seam (the
    /// Apple-GPU twin of [`generate_cpu`](Self::generate_cpu)): weights are uploaded to Metal
    /// buffers, the per-token [`infr_core::graph::Graph`] is compiled + executed by `MetalBackend`,
    /// and generated tokens stream through `on_piece`.
    #[cfg(target_os = "macos")]
    pub fn generate_metal(
        &self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: impl FnMut(&str),
    ) -> Result<crate::GenStats> {
        crate::seam::runner::refuse_unimplemented_arch_on(&self.cfg, "metal")?;
        let prompt_tokens: Vec<u32> = self.encode(prompt)?;
        let mtl = infr_metal::MetalBackend::new_with(self.ecfg.clone())
            .map_err(|e| anyhow!("metal init: {e}"))?;
        let mut reply = ReplyStream::new(&self.tokenizer, req, on_piece);
        let (_generated, stats) = crate::seam::generate_dense_metal(
            &mtl,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt_tokens,
            max_new,
            req,
            |id| reply.push(id),
        )?;
        reply.finish();
        Ok(stats)
    }

    /// Token-level bench on the **Metal** backend through the agnostic seam (the Apple-GPU twin of
    /// [`bench_cpu`](Self::bench_cpu)): prefill `n_prompt` tokens of `workload`, decode `n_gen` as
    /// it says, return the timing.
    /// Lets `infr bench` (with `INFR_METAL=1`) measure pp/tg directly comparable to `llama-bench`
    /// on the Metal build.
    /// Runs through a persistent [`DenseMetalSession`] so backend, uploaded weights, compiled
    /// pipelines, and the dequant/repack weight caches all survive across reps — a fresh backend
    /// per rep re-paid every one-time cost inside the measurement (a factored-format checkpoint
    /// re-repacked hundreds of MB per rep). `reset_tokens` starts a fresh repetition; leaving it
    /// false preserves a preceding untimed depth warm so the next call measures only its suffix.
    /// `profile` controls whether this call contributes to the backend's profiler summary.
    #[cfg(target_os = "macos")]
    pub fn bench_metal(
        &self,
        session: &mut DenseMetalSession,
        workload: &BenchWorkload,
        n_prompt: usize,
        n_gen: usize,
        reset_tokens: bool,
        profile: bool,
    ) -> Result<crate::GenStats> {
        let prompt = workload.prompt(n_prompt.max(1), self.cfg.vocab)?;
        let req = workload.decode_req(prompt.len(), n_gen, self.cfg.vocab);
        if reset_tokens && let Some(s) = session.pool.single().as_mut() {
            s.reset_tokens();
        }
        let _profile_guard = (!profile).then(|| session.be.suppress_profiling());
        let (_, stats) = crate::seam::generate_dense_metal_session(
            &session.be,
            &self.gguf,
            &self.cfg,
            &session.cfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            &prompt,
            n_gen,
            |_| {},
            session.pool.single(),
            session.max_ctx,
            None,
            req.as_ref(),
        )?;
        // A stop cuts a generation short, and its time over the tokens asked for is no rate.
        infr_core::shutdown::ensure_not_requested()?;
        Ok(stats)
    }

    /// Rewind the Metal bench session's KV cache back to `depth` materialized rows when
    /// [`Config::can_truncate_to_depth`] holds and at least `depth` rows are cached. Returns
    /// `true` when the cache is ready at `depth`, or `false` when the caller must reset and
    /// refill the depth.
    #[cfg(target_os = "macos")]
    pub fn bench_metal_truncate_depth(
        &self,
        session: &mut DenseMetalSession,
        depth: usize,
    ) -> bool {
        if !self.cfg.can_truncate_to_depth() {
            return false;
        }
        if let Some(s) = session
            .pool
            .single()
            .as_mut()
            .filter(|s| s.cached_len() >= depth)
        {
            s.truncate_to(depth);
            true
        } else {
            false
        }
    }
}
