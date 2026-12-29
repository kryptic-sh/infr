//! Backend-generic [`SpecTarget`] abstraction over CPU, Vulkan, and Metal persistent sessions.

use super::super::*;
use crate::sampling::{RequestCtx, Sampler, abort_requested, sample_logits};
use crate::seam::{TargetTapSpec, TargetTaps, VerifyOutput};
#[cfg(target_os = "macos")]
use infr_core::backend::Backend;

/// Whether a model with [`Config::has_unrewindable_state`] can roll back its recurrent state via
/// `SeamKv::mtp_snapshot_delta` / `SeamKv::mtp_restore_delta`.
///
/// DeltaNet / short-convolution / Mamba-2 / Qwen4 PLE state buffers are snapshotted device-side;
/// Falcon-H1, DeepSeek V4 compressed tiers, and lightning-indexer kpool caches are not.
pub(super) fn supports_delta_snapshot(cfg: &crate::Config) -> bool {
    !cfg.falcon_h1
        && !(cfg.deepseek4 && (0..cfg.n_layer).any(|il| cfg.layer_compress_ratio(il) != 0))
        && !((cfg.qwen4exp || cfg.hy_v4_flash || cfg.glm5_next) && cfg.indexer_kpool > 0)
}

/// Refuse a model whose unrewindable session state has no snapshot rollback support.
pub(super) fn ensure_rewindable(cfg: &crate::Config, role: &str) -> Result<()> {
    if cfg.has_unrewindable_state() && !supports_delta_snapshot(cfg) {
        return Err(anyhow!(
            "speculative decoding: {role} architecture has unrewindable state without snapshot \
             rollback support"
        ));
    }
    Ok(())
}

/// True when `err` is an abort caused by a live cancel/shutdown request on `req`.
pub(super) fn is_cancel_err(err: &anyhow::Error, req: Option<&RequestCtx>) -> bool {
    (err.is::<infr_core::RequestCancelled>() || infr_core::shutdown::is_shutdown_abort(&**err))
        && abort_requested(req)
}

/// Target-model persistent session interface driven by [`super::generate_spec_core`].
pub trait SpecTarget {
    /// Target vocabulary size.
    fn vocab(&self) -> usize;

    /// Effective context window of this target session in tokens.
    fn max_ctx(&self) -> usize;

    /// Human-readable device name (`"cpu"`, Vulkan GPU name, or Metal GPU name).
    fn device_name(&self) -> String;

    /// Prefill `prompt` and sample the first continuation token using `sampler` and `rng`.
    /// Returns `(Some(token), prompt_secs)`, or `(None, prompt_secs)` if cancelled.
    fn prefill_first_token(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64)>;

    /// Prefill `prompt` with optional intermediate target tap extraction for specialized drafters.
    /// When `tap_spec.is_empty()`, delegates directly to [`prefill_first_token`](Self::prefill_first_token).
    fn prefill_first_token_with_taps(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64, TargetTaps)> {
        if !tap_spec.is_empty() {
            return Err(anyhow!(
                "speculative target does not support intermediate tap extraction"
            ));
        }
        let (tok, secs) = self.prefill_first_token(prompt, sampler, rng, req)?;
        Ok((tok, secs, TargetTaps::default()))
    }

    /// Run one batched verify forward over `feed`'s un-cached suffix.
    ///
    /// When `want_ids` is true and the backend supports multi-row device argmax, `VerifyOutput::ids`
    /// is populated and `logits` stays empty; otherwise `logits` holds `[m * vocab]` floats.
    fn verify_suffix(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput>;

    /// Run one batched verify forward with optional intermediate target tap extraction.
    /// When `tap_spec.is_empty()`, delegates directly to [`verify_suffix`](Self::verify_suffix).
    fn verify_suffix_with_taps(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput> {
        if !tap_spec.is_empty() {
            return Err(anyhow!(
                "speculative target does not support intermediate tap extraction"
            ));
        }
        self.verify_suffix(feed, want_ids, req)
    }

    /// Roll back rejected tail rows after a partial or zero-accept verify round so the next round
    /// resumes cleanly from `committed_len` (or from the pre-verify recurrent snapshot).
    fn truncate_or_restore(&mut self, committed_len: usize) -> Result<()>;
}

/// CPU persistent-session [`SpecTarget`] over [`CpuSession`].
pub struct CpuSpecTarget<'a> {
    model: &'a SeamModel,
    session: &'a mut CpuSession,
    slot: usize,
    want_ctx: usize,
}

impl<'a> CpuSpecTarget<'a> {
    /// Prepare a CPU target session slot sized for `prompt` plus up to `max_new` tokens.
    pub fn new(
        model: &'a SeamModel,
        session: &'a mut CpuSession,
        prompt: &[u32],
        max_new: usize,
        tenant: Option<u32>,
    ) -> Result<Self> {
        ensure_rewindable(&model.cfg, "target")?;
        let ctx = crate::seam::one_shot_ctx(&model.cfg, &model.ecfg);
        if prompt.len() >= ctx {
            return Err(crate::ContextOverflow {
                prompt: prompt.len(),
                r#gen: max_new,
                max_ctx: ctx,
            }
            .into());
        }
        let budget = reply_budget(max_new, ctx, prompt.len());
        let need = reply_rows(prompt.len(), budget, ctx);
        let (slot, want_ctx) =
            model.with_cpu(|res| session.prepare_slot(res, model, prompt, tenant, need, ctx))?;
        Ok(Self {
            model,
            session,
            slot,
            want_ctx,
        })
    }
}

impl SpecTarget for CpuSpecTarget<'_> {
    fn vocab(&self) -> usize {
        self.model.cfg.vocab
    }

    fn max_ctx(&self) -> usize {
        self.session.pool.slots[self.slot]
            .as_ref()
            .map_or(self.want_ctx, crate::seam::SeamKv::max_ctx)
    }

    fn device_name(&self) -> String {
        "cpu".to_string()
    }

    fn prefill_first_token(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64)> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let t0 = std::time::Instant::now();
        let res = self.model.with_cpu(|res| {
            crate::seam::prefill_logits_cpu_session(
                res,
                &self.model.gguf,
                &self.model.cfg,
                &self.model.ecfg,
                self.model.embd(),
                self.model.per_layer_embd.as_ref(),
                prompt,
                &mut self.session.pool.slots[self.slot],
                self.want_ctx,
                cancel_req.as_ref(),
            )
        });
        let prompt_secs = t0.elapsed().as_secs_f64();
        let (logits, _stats) = match res {
            Ok(v) => v,
            Err(e) if is_cancel_err(&e, req) => return Ok((None, prompt_secs)),
            Err(e) => return Err(e),
        };
        if abort_requested(req) || logits.is_empty() {
            return Ok((None, prompt_secs));
        }
        let tok = sample_logits(&logits, sampler, rng);
        Ok((Some(tok), prompt_secs))
    }

    fn prefill_first_token_with_taps(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64, TargetTaps)> {
        if tap_spec.is_empty() {
            let (tok, secs) = self.prefill_first_token(prompt, sampler, rng, req)?;
            return Ok((tok, secs, TargetTaps::default()));
        }
        if let Some(kv) = self.session.pool.slots[self.slot].as_mut()
            && kv.cached_len() > 0
        {
            kv.reset();
        }
        let cancel_req = req.map(RequestCtx::cancel_only);
        let t0 = std::time::Instant::now();
        let res = self.model.with_cpu(|res| {
            crate::seam::verify_dense_cpu_session_with_taps(
                res,
                &self.model.gguf,
                &self.model.cfg,
                &self.model.ecfg,
                self.model.embd(),
                self.model.per_layer_embd.as_ref(),
                prompt,
                &mut self.session.pool.slots[self.slot],
                self.want_ctx,
                false,
                tap_spec,
                cancel_req.as_ref(),
            )
        });
        let prompt_secs = t0.elapsed().as_secs_f64();
        let vout = match res {
            Ok(v) => v,
            Err(e) if is_cancel_err(&e, req) => {
                return Ok((None, prompt_secs, TargetTaps::default()));
            }
            Err(e) => return Err(e),
        };
        let vocab = self.model.cfg.vocab;
        if abort_requested(req) || vout.logits.len() < vocab {
            return Ok((None, prompt_secs, vout.taps));
        }
        let last_logits = &vout.logits[vout.logits.len() - vocab..];
        let tok = sample_logits(last_logits, sampler, rng);
        Ok((Some(tok), prompt_secs, vout.taps))
    }

    fn verify_suffix(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        self.model.with_cpu(|res| {
            if self.model.cfg.has_unrewindable_state()
                && let Some(kv) = self.session.pool.slots[self.slot].as_mut()
            {
                kv.mtp_snapshot_delta(&res.be, &self.model.cfg)?;
            }
            crate::seam::verify_dense_cpu_session(
                res,
                &self.model.gguf,
                &self.model.cfg,
                &self.model.ecfg,
                self.model.embd(),
                self.model.per_layer_embd.as_ref(),
                feed,
                &mut self.session.pool.slots[self.slot],
                self.want_ctx,
                want_ids,
                cancel_req.as_ref(),
            )
        })
    }

    fn verify_suffix_with_taps(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        self.model.with_cpu(|res| {
            if self.model.cfg.has_unrewindable_state()
                && let Some(kv) = self.session.pool.slots[self.slot].as_mut()
            {
                kv.mtp_snapshot_delta(&res.be, &self.model.cfg)?;
            }
            crate::seam::verify_dense_cpu_session_with_taps(
                res,
                &self.model.gguf,
                &self.model.cfg,
                &self.model.ecfg,
                self.model.embd(),
                self.model.per_layer_embd.as_ref(),
                feed,
                &mut self.session.pool.slots[self.slot],
                self.want_ctx,
                want_ids,
                tap_spec,
                cancel_req.as_ref(),
            )
        })
    }

    fn truncate_or_restore(&mut self, committed_len: usize) -> Result<()> {
        self.model.with_cpu(|res| {
            if let Some(kv) = self.session.pool.slots[self.slot].as_mut() {
                if self.model.cfg.has_unrewindable_state() {
                    kv.mtp_restore_delta(&res.be)?;
                } else if self.model.cfg.can_truncate_to_depth() && kv.cached_len() >= committed_len
                {
                    kv.truncate_to(committed_len);
                }
            }
            Ok(())
        })
    }
}

/// Vulkan persistent-session [`SpecTarget`] over [`DenseVulkanSession`].
#[cfg(not(target_os = "macos"))]
pub struct VulkanSpecTarget<'a> {
    model: &'a SeamModel,
    session: &'a mut DenseVulkanSession,
    slot: usize,
}

#[cfg(not(target_os = "macos"))]
impl<'a> VulkanSpecTarget<'a> {
    /// Prepare a Vulkan target session slot for `prompt`.
    pub fn new(
        model: &'a SeamModel,
        session: &'a mut DenseVulkanSession,
        prompt: &[u32],
        tenant: Option<u32>,
    ) -> Result<Self> {
        ensure_rewindable(&model.cfg, "target")?;
        let slot = session
            .pool
            .pick(&session.be, &model.cfg, &session.cfg, prompt, tenant)?;
        Ok(Self {
            model,
            session,
            slot,
        })
    }
}

#[cfg(not(target_os = "macos"))]
impl SpecTarget for VulkanSpecTarget<'_> {
    fn vocab(&self) -> usize {
        self.model.cfg.vocab
    }

    fn max_ctx(&self) -> usize {
        self.session.max_ctx
    }

    fn device_name(&self) -> String {
        self.session.device_name()
    }

    fn prefill_first_token(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64)> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let t0 = std::time::Instant::now();
        let max_ctx = self.session.max_ctx;
        let _scope = crate::seam::PlacementScope::enter(self.session.pins().clone());
        let res = crate::seam::prefill_logits_vulkan_session(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            prompt,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        let prompt_secs = t0.elapsed().as_secs_f64();
        let (logits, _stats) = match res {
            Ok(v) => v,
            Err(e) if is_cancel_err(&e, req) => return Ok((None, prompt_secs)),
            Err(e) => return Err(e),
        };
        if abort_requested(req) || logits.is_empty() {
            return Ok((None, prompt_secs));
        }
        let tok = sample_logits(&logits, sampler, rng);
        Ok((Some(tok), prompt_secs))
    }

    fn prefill_first_token_with_taps(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64, TargetTaps)> {
        if tap_spec.is_empty() {
            let (tok, secs) = self.prefill_first_token(prompt, sampler, rng, req)?;
            return Ok((tok, secs, TargetTaps::default()));
        }
        if let Some(kv) = self.session.pool.slots[self.slot].as_mut()
            && kv.cached_len() > 0
        {
            kv.reset();
        }
        let cancel_req = req.map(RequestCtx::cancel_only);
        let t0 = std::time::Instant::now();
        let max_ctx = self.session.max_ctx;
        let _scope = crate::seam::PlacementScope::enter(self.session.pins().clone());
        let res = crate::seam::verify_dense_vulkan_session_with_taps(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            prompt,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            false,
            tap_spec,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        let prompt_secs = t0.elapsed().as_secs_f64();
        let vout = match res {
            Ok(v) => v,
            Err(e) if is_cancel_err(&e, req) => {
                return Ok((None, prompt_secs, TargetTaps::default()));
            }
            Err(e) => return Err(e),
        };
        let vocab = self.model.cfg.vocab;
        if abort_requested(req) || vout.logits.len() < vocab {
            return Ok((None, prompt_secs, vout.taps));
        }
        let last_logits = &vout.logits[vout.logits.len() - vocab..];
        let tok = sample_logits(last_logits, sampler, rng);
        Ok((Some(tok), prompt_secs, vout.taps))
    }

    fn verify_suffix(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let max_ctx = self.session.max_ctx;
        let _scope = crate::seam::PlacementScope::enter(self.session.pins().clone());
        if self.model.cfg.has_unrewindable_state()
            && let Some(kv) = self.session.pool.slots[self.slot].as_mut()
        {
            kv.mtp_snapshot_delta(&self.session.be, &self.model.cfg)?;
        }
        let res = crate::seam::verify_dense_vulkan_session(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            feed,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            want_ids,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        res
    }

    fn verify_suffix_with_taps(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let max_ctx = self.session.max_ctx;
        let _scope = crate::seam::PlacementScope::enter(self.session.pins().clone());
        if self.model.cfg.has_unrewindable_state()
            && let Some(kv) = self.session.pool.slots[self.slot].as_mut()
        {
            kv.mtp_snapshot_delta(&self.session.be, &self.model.cfg)?;
        }
        let res = crate::seam::verify_dense_vulkan_session_with_taps(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            feed,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            want_ids,
            tap_spec,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        res
    }

    fn truncate_or_restore(&mut self, committed_len: usize) -> Result<()> {
        if let Some(kv) = self.session.pool.slots[self.slot].as_mut() {
            if self.model.cfg.has_unrewindable_state() {
                kv.mtp_restore_delta(&self.session.be)?;
            } else if self.model.cfg.can_truncate_to_depth() && kv.cached_len() >= committed_len {
                kv.truncate_to(committed_len);
            }
        }
        Ok(())
    }
}

/// Metal persistent-session [`SpecTarget`] over [`DenseMetalSession`] (macOS only).
#[cfg(target_os = "macos")]
pub struct MetalSpecTarget<'a> {
    model: &'a SeamModel,
    session: &'a mut DenseMetalSession,
    slot: usize,
}

#[cfg(target_os = "macos")]
impl<'a> MetalSpecTarget<'a> {
    /// Prepare a Metal target session slot for `prompt`.
    pub fn new(
        model: &'a SeamModel,
        session: &'a mut DenseMetalSession,
        prompt: &[u32],
        tenant: Option<u32>,
    ) -> Result<Self> {
        ensure_rewindable(&model.cfg, "target")?;
        let slot = session
            .pool
            .pick(&session.be, &model.cfg, &session.cfg, prompt, tenant)?;
        Ok(Self {
            model,
            session,
            slot,
        })
    }
}

#[cfg(target_os = "macos")]
impl SpecTarget for MetalSpecTarget<'_> {
    fn vocab(&self) -> usize {
        self.model.cfg.vocab
    }

    fn max_ctx(&self) -> usize {
        self.session.max_ctx
    }

    fn device_name(&self) -> String {
        self.session.be.capabilities().name
    }

    fn prefill_first_token(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64)> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let t0 = std::time::Instant::now();
        let max_ctx = self.session.max_ctx;
        let res = crate::seam::prefill_logits_metal_session(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            prompt,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        let prompt_secs = t0.elapsed().as_secs_f64();
        let (logits, _stats) = match res {
            Ok(v) => v,
            Err(e) if is_cancel_err(&e, req) => return Ok((None, prompt_secs)),
            Err(e) => return Err(e),
        };
        if abort_requested(req) || logits.is_empty() {
            return Ok((None, prompt_secs));
        }
        let tok = sample_logits(&logits, sampler, rng);
        Ok((Some(tok), prompt_secs))
    }

    fn prefill_first_token_with_taps(
        &mut self,
        prompt: &[u32],
        sampler: Sampler,
        rng: &mut u64,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<(Option<u32>, f64, TargetTaps)> {
        if tap_spec.is_empty() {
            let (tok, secs) = self.prefill_first_token(prompt, sampler, rng, req)?;
            return Ok((tok, secs, TargetTaps::default()));
        }
        if let Some(kv) = self.session.pool.slots[self.slot].as_mut()
            && kv.cached_len() > 0
        {
            kv.reset();
        }
        let cancel_req = req.map(RequestCtx::cancel_only);
        let t0 = std::time::Instant::now();
        let max_ctx = self.session.max_ctx;
        let res = crate::seam::verify_dense_metal_session_with_taps(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            prompt,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            false,
            tap_spec,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        let prompt_secs = t0.elapsed().as_secs_f64();
        let vout = match res {
            Ok(v) => v,
            Err(e) if is_cancel_err(&e, req) => {
                return Ok((None, prompt_secs, TargetTaps::default()));
            }
            Err(e) => return Err(e),
        };
        let vocab = self.model.cfg.vocab;
        if abort_requested(req) || vout.logits.len() < vocab {
            return Ok((None, prompt_secs, vout.taps));
        }
        let last_logits = &vout.logits[vout.logits.len() - vocab..];
        let tok = sample_logits(last_logits, sampler, rng);
        Ok((Some(tok), prompt_secs, vout.taps))
    }

    fn verify_suffix(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let max_ctx = self.session.max_ctx;
        if self.model.cfg.has_unrewindable_state()
            && let Some(kv) = self.session.pool.slots[self.slot].as_mut()
        {
            kv.mtp_snapshot_delta(&self.session.be, &self.model.cfg)?;
        }
        let res = crate::seam::verify_dense_metal_session(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            feed,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            want_ids,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        res
    }

    fn verify_suffix_with_taps(
        &mut self,
        feed: &[u32],
        want_ids: bool,
        tap_spec: &TargetTapSpec,
        req: Option<&RequestCtx>,
    ) -> Result<VerifyOutput> {
        let cancel_req = req.map(RequestCtx::cancel_only);
        let max_ctx = self.session.max_ctx;
        if self.model.cfg.has_unrewindable_state()
            && let Some(kv) = self.session.pool.slots[self.slot].as_mut()
        {
            kv.mtp_snapshot_delta(&self.session.be, &self.model.cfg)?;
        }
        let res = crate::seam::verify_dense_metal_session_with_taps(
            &self.session.be,
            &self.model.gguf,
            &self.model.cfg,
            &self.session.cfg,
            self.model.embd(),
            self.model.per_layer_embd.as_ref(),
            feed,
            &mut self.session.pool.slots[self.slot],
            max_ctx,
            want_ids,
            tap_spec,
            cancel_req.as_ref(),
        );
        self.session.refresh_max_ctx(self.slot);
        res
    }

    fn truncate_or_restore(&mut self, committed_len: usize) -> Result<()> {
        if let Some(kv) = self.session.pool.slots[self.slot].as_mut() {
            if self.model.cfg.has_unrewindable_state() {
                kv.mtp_restore_delta(&self.session.be)?;
            } else if self.model.cfg.can_truncate_to_depth() && kv.cached_len() >= committed_len {
                kv.truncate_to(committed_len);
            }
        }
        Ok(())
    }
}
