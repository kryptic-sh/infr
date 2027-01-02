//! Vulkan-backed [`ChatModel`]: [`DenseSeamChat`] (dense/MoE and qwen35 on the Vulkan agnostic seam
//! with a persistent KV session).

use super::ChatModel;
use crate::{GenStats, SeamModel};
use anyhow::Result;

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
    mtp: crate::mtp::MtpGate,
    /// Cached MTP head weights and 1-layer KV buffers bound on `session.be`. Declared BEFORE
    /// `session` so Rust always drops these Vulkan buffers before `session.be`'s `VkDevice` is
    /// destroyed. Reused across turns so `BdaWeightArena` stays flat.
    mtp_head: Option<crate::mtp::MtpHeadCache>,
    /// Set once when MTP head allocation is refused (e.g. VRAM guard / OOM) so subsequent turns
    /// stay on plain decode without retrying the failed allocation.
    mtp_degraded: bool,
    session: Option<crate::seam::model::DenseVulkanSession>,
    /// Physical device this chat's session pins: `Some(idx)` = `VulkanN` (the multi-device path,
    /// `new_on`), `None` = the default device (`new`). Threaded into
    /// [`ensure_session`](Self::ensure_session) so the whole model — weights, KV, and MTP head —
    /// lands on the one chosen GPU.
    dev: Option<usize>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl DenseSeamChat {
    pub fn new(model: SeamModel) -> Self {
        Self {
            model,
            mtp: Default::default(),
            mtp_head: None,
            mtp_degraded: false,
            session: None,
            dev: None,
        }
    }

    /// [`new`](Self::new) pinned to physical device `idx` (`VulkanN`) — the multi-device `infr run`
    /// / serialised-serve path. Everything this chat allocates lands on that GPU. `new` (the default
    /// device) is unchanged.
    pub fn new_on(model: SeamModel, idx: usize) -> Self {
        Self {
            model,
            mtp: Default::default(),
            mtp_head: None,
            mtp_degraded: false,
            session: None,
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

    fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        self.ensure_session()?;
        if !self.mtp_degraded && self.mtp.wants(&self.model)? {
            let head = self.mtp.head().expect("the gate loaded it");
            let session = self.session.as_mut().expect("ensure_session opened it");
            match crate::mtp::ensure_mtp_head_cache(
                &session.be,
                &mut self.mtp_head,
                &self.model,
                head,
                session.max_ctx,
            ) {
                Ok(()) => {
                    return crate::mtp::generate_mtp_spec_vulkan_session_tokens(
                        session,
                        self.mtp_head
                            .as_mut()
                            .expect("ensure_mtp_head_cache populated it"),
                        &self.model,
                        prompt_tokens,
                        max_new,
                        req,
                        |p| on_piece(p),
                    )
                    .map(|(stats, _)| stats);
                }
                Err(e) => {
                    tracing::warn!(
                        "[infr] MTP head allocation refused ({e}); falling back to plain decode \
                         on the persistent session."
                    );
                    self.mtp_degraded = true;
                }
            }
        }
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
            self.model.generate_vulkan_session_tokens(
                self.session.as_mut().expect("ensure_session opened it"),
                prompt_tokens,
                max_new,
                Some(constraint),
                req,
                |p| on_piece(p),
            )
        })())
    }

    fn bench_device(&self) -> Option<crate::BenchDevice> {
        self.session
            .as_ref()
            .map(|s| crate::BenchDevice::vulkan(&s.be))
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
