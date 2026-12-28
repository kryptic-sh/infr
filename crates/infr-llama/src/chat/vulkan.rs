//! Vulkan-backed [`ChatModel`]: [`DenseSeamChat`] (dense/MoE and qwen35 on the Vulkan agnostic seam
//! with a persistent KV session).

use super::ChatModel;
use crate::{GenStats, SeamModel};
use anyhow::Result;
use infr_core::backend::Backend;

/// Dense/MoE on the VULKAN agnostic seam with a persistent KV session: weights upload once, and
/// every turn prefills only the token suffix that differs from the previous turn — the session
/// keeps the materialized tokens and diffs against them.
///
/// This is the default `infr run`/`infr serve` path for EVERY arch including qwen35, so it's also
/// where MTP mode (issue #33, `docs/models/mtp.md`) lives: the `mtp` gate (`crate::mtp::MtpGate`)
/// loads the head lazily on the first [`generate`](ChatModel::generate) call when MTP is on (opt-in
/// `INFR_MTP=1`, and only for a qwen35 GGUF that actually ships an MTP head —
/// `Config::n_layer_nextn`'s doc). `INFR_MTP` unset/`0`, or a GGUF without an MTP head: the gate
/// always says no, and `generate` takes the EXACT same `session` path it always has — zero risk to
/// non-MTP models/GGUFs. Vulkan needs no backend gate here (`DenseSeamChat` IS always Vulkan); the
/// CPU and Metal sessions ask their own gates, see `docs/models/mtp.md`.
pub struct DenseSeamChat {
    model: SeamModel,
    session: Option<crate::seam::model::DenseVulkanSession>,
    mtp: crate::mtp::MtpGate,
    /// The ONE Vulkan backend MTP mode's trunk+head share across every `generate()` call
    /// (`ensure_mtp_backend`). MTP's driver rebuilds a fresh trunk+head SESSION every call by
    /// design (`crate::mtp`'s "no cross-turn KV reuse" doc) — but that's an ordinary allocation,
    /// not a device re-init, so this field is what keeps `warmup()`'s call and every real chat
    /// turn on the SAME VkDevice/allocator/pipeline-cache instead of constructing a new one each
    /// time.
    mtp_vk: Option<infr_vulkan::VulkanBackend>,
    /// Physical device this chat's session pins: `Some(idx)` = `VulkanN` (the multi-device path,
    /// `new_on`), `None` = the default device (`new`). Threaded into
    /// [`ensure_session`](Self::ensure_session) and
    /// [`ensure_mtp_backend`](Self::ensure_mtp_backend) so the whole model — weights, KV, MTP
    /// trunk/head — lands on the one chosen GPU.
    dev: Option<usize>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DenseSeamChat {
    pub fn new(model: SeamModel) -> Self {
        Self {
            model,
            session: None,
            mtp: Default::default(),
            mtp_vk: None,
            dev: None,
        }
    }

    /// [`new`](Self::new) pinned to physical device `idx` (`VulkanN`) — the multi-device `infr run`
    /// / serialised-serve path. Everything this chat allocates lands on that GPU. `new` (the default
    /// device) is unchanged.
    pub fn new_on(model: SeamModel, idx: usize) -> Self {
        Self {
            model,
            session: None,
            mtp: Default::default(),
            mtp_vk: None,
            dev: Some(idx),
        }
    }

    /// Lazily open the persistent Vulkan session. Explicit `INFR_CTX` = user override (shared
    /// size grammar: `8192`, `256k`, or `50%` of the free-VRAM KV capacity — see
    /// `infr_core::parse_size`); token counts are used verbatim (NEVER clamped — the Vulkan VRAM
    /// budget guard still errors cleanly at alloc time if it truly doesn't fit); unset = the
    /// model's trained context, clamped to the VRAM budget (`vulkan_session_default`) so a
    /// long-context model's default KV cache can't blow VRAM.
    fn ensure_session(&mut self) -> Result<()> {
        if self.session.is_none() {
            let user_ctx = super::cfg_ctx_spec(self.model.engine_cfg());
            self.session = Some(match user_ctx {
                Some(infr_core::SizeSpec::Bytes(ctx)) => {
                    self.model.vulkan_session_on(self.dev, ctx as usize)?
                }
                Some(infr_core::SizeSpec::Percent(f)) => {
                    self.model.vulkan_session_frac_on(self.dev, f)?
                }
                None => self.model.vulkan_session_default_on(self.dev)?,
            });
        }
        Ok(())
    }

    /// Lazily construct the shared MTP Vulkan backend (see [`mtp_vk`](Self::mtp_vk)'s doc) —
    /// `generate`'s MTP branch calls this instead of letting `crate::mtp::generate_mtp_spec_vulkan`
    /// construct its own per-call backend.
    fn ensure_mtp_backend(&mut self) -> Result<()> {
        if self.mtp_vk.is_none() {
            let cfg = self.model.cfg().clone();
            self.mtp_vk = Some(match self.dev {
                Some(idx) => infr_vulkan::VulkanBackend::new_on_with(idx, cfg)
                    .map_err(|e| anyhow::anyhow!("vulkan init (Vulkan{idx}): {e}"))?,
                None => infr_vulkan::VulkanBackend::new_with(cfg)
                    .map_err(|e| anyhow::anyhow!("vulkan init: {e}"))?,
            });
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
        let mtp_ok = !crate::sampling::adjusts_logits(req);
        if mtp_ok && self.mtp.wants(&self.model)? {
            self.ensure_mtp_backend()?;
            let head = self.mtp.head().expect("the gate loaded it");
            let vk = self.mtp_vk.as_ref().expect("ensure_mtp_backend set it");
            return crate::mtp::generate_mtp_spec_vulkan_timed_on_tokens(
                vk,
                &self.model,
                head,
                prompt_tokens,
                max_new,
                req,
                |p| on_piece(p),
            )
            .map(|(stats, _)| stats);
        }
        self.ensure_session()?;
        self.model.generate_vulkan_session_tokens(
            self.session.as_mut().expect("ensure_session opened it"),
            prompt_tokens,
            max_new,
            None,
            req,
            |p| on_piece(p),
        )
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for DenseSeamChat {
    fn render_model(&self) -> &SeamModel {
        &self.model
    }

    fn reset_kv(&mut self) {
        super::reset_session(&mut self.session);
    }

    fn warmup(&mut self) -> Result<()> {
        // The shared session warmup (throwaway generate + reset so the first real prompt prefills
        // clean slots from row 0), wrapped in the INFR_PROF_OPS suppression the Vulkan recorders need.
        crate::with_profiling_suppressed(|| self.warmup_session())
    }

    fn supports_logprobs(&self) -> bool {
        true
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
        self.session
            .as_ref()
            .map(crate::seam::model::DenseVulkanSession::device_name)
            .or_else(|| self.mtp_vk.as_ref().map(|vk| vk.capabilities().name))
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
        self.model.generate_vulkan_session_constrained(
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
        self.model.embed_vulkan_session_ids(
            self.session.as_mut().expect("ensure_session opened it"),
            tokens,
            req,
        )
    }
}
