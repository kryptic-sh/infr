//! Backend-generic speculative [`ChatModel`] ([`SpecChat`]) across CPU, Vulkan, and Metal.

use super::ChatModel;
use crate::seam::model::{CpuSession, DenseVulkanSession, SpecStats};
use crate::{GenStats, SeamModel};
use anyhow::{Result, anyhow};
#[cfg(target_os = "macos")]
use infr_core::backend::Backend;

enum SpecBackend {
    Cpu {
        target_session: CpuSession,
        draft_session: CpuSession,
    },
    Vulkan {
        dev: Option<usize>,
        target_session: Option<Box<DenseVulkanSession>>,
        draft_session: Option<Box<DenseVulkanSession>>,
    },
    #[cfg(target_os = "macos")]
    Metal {
        target_session: Option<Box<crate::seam::model::DenseMetalSession>>,
        draft_session: Option<Box<crate::seam::model::DenseMetalSession>>,
    },
}

/// Backend-generic speculative chat (`--draft <gguf>` / `INFR_SPEC_DRAFT=<gguf>`): target model
/// verified decode with a small same-vocab draft model proposing up to `k` tokens per round across
/// CPU, Vulkan, and Metal. Supports both greedy (`temp == 0`) and stochastic (`temp > 0`)
/// speculative rejection sampling.
pub struct SpecChat {
    target: SeamModel,
    draft: SeamModel,
    k: usize,
    backend: SpecBackend,
    owner: super::CacheOwner,
    last_stats: Option<SpecStats>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SpecChat {
    /// Speculative chat on the CPU reference backend.
    pub fn new_cpu(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        Self {
            target,
            draft,
            k,
            backend: SpecBackend::Cpu {
                target_session: CpuSession::default(),
                draft_session: CpuSession::default(),
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Speculative chat on the default Vulkan device.
    pub fn new_vulkan(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        Self::new_vulkan_on(target, draft, k, None)
    }

    /// Speculative chat on a pinned Vulkan device (`Some(idx)` = `VulkanN`, `None` = default).
    pub fn new_vulkan_on(
        target: SeamModel,
        draft: SeamModel,
        k: usize,
        dev: Option<usize>,
    ) -> Self {
        Self {
            target,
            draft,
            k,
            backend: SpecBackend::Vulkan {
                dev,
                target_session: None,
                draft_session: None,
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Speculative chat on the Metal backend (macOS only).
    #[cfg(target_os = "macos")]
    pub fn new_metal(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        Self {
            target,
            draft,
            k,
            backend: SpecBackend::Metal {
                target_session: None,
                draft_session: None,
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Acceptance statistics from the most recent generation, if any.
    pub fn last_spec_stats(&self) -> Option<SpecStats> {
        self.last_stats
    }

    fn ensure_sessions(&mut self) -> Result<()> {
        if self.target.config().vocab != self.draft.config().vocab {
            return Err(anyhow!(
                "speculative decoding: target vocab ({}) != draft vocab ({})",
                self.target.config().vocab,
                self.draft.config().vocab
            ));
        }
        match &mut self.backend {
            SpecBackend::Cpu { .. } => Ok(()),
            SpecBackend::Vulkan {
                dev,
                target_session,
                draft_session,
            } => {
                if target_session.is_none() {
                    let user_ctx = super::cfg_ctx_spec(self.target.engine_cfg());
                    let ts = match user_ctx {
                        Some(infr_core::SizeSpec::Bytes(ctx)) => {
                            self.target.vulkan_session_on(*dev, ctx as usize)?
                        }
                        Some(infr_core::SizeSpec::Percent(f)) => {
                            self.target.vulkan_session_frac_on(*dev, f)?
                        }
                        None => {
                            let train = self.target.config().n_ctx_train;
                            let cap = train.min(8192);
                            self.target.vulkan_session_on(*dev, cap)?
                        }
                    };
                    let draft_ctx = ts.max_ctx.min(self.draft.config().n_ctx_train);
                    let ds = self.draft.vulkan_session_on(*dev, draft_ctx)?;
                    *target_session = Some(Box::new(ts));
                    *draft_session = Some(Box::new(ds));
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            SpecBackend::Metal {
                target_session,
                draft_session,
            } => {
                if target_session.is_none() {
                    let train = self.target.config().n_ctx_train;
                    let max_ctx = super::cfg_ctx(self.target.engine_cfg(), train)
                        .unwrap_or_else(|| train.min(8192));
                    let ts = self.target.metal_session(max_ctx)?;
                    let draft_ctx = ts.max_ctx.min(self.draft.config().n_ctx_train);
                    let ds = self.draft.metal_session(draft_ctx)?;
                    *target_session = Some(Box::new(ts));
                    *draft_session = Some(Box::new(ds));
                }
                Ok(())
            }
        }
    }

    fn reset_sessions(&mut self) {
        match &mut self.backend {
            SpecBackend::Cpu {
                target_session,
                draft_session,
            } => {
                target_session.reset_cache();
                draft_session.reset_cache();
            }
            SpecBackend::Vulkan {
                target_session,
                draft_session,
                ..
            } => {
                if let Some(s) = target_session {
                    s.reset_cache();
                }
                if let Some(s) = draft_session {
                    s.reset_cache();
                }
            }
            #[cfg(target_os = "macos")]
            SpecBackend::Metal {
                target_session,
                draft_session,
            } => {
                if let Some(s) = target_session {
                    s.reset_cache();
                }
                if let Some(s) = draft_session {
                    s.reset_cache();
                }
            }
        }
    }

    fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        if let Some(r) = req {
            r.sampling().refuse_seam_only_fields("speculative")?;
        }
        if self
            .owner
            .hand_to(req.and_then(crate::sampling::RequestCtx::tenant))
        {
            self.reset_sessions();
        }
        self.ensure_sessions()?;
        let (stats, spec_stats) = match &mut self.backend {
            SpecBackend::Cpu {
                target_session,
                draft_session,
            } => self.target.generate_spec_cpu_tokens(
                target_session,
                &self.draft,
                draft_session,
                prompt_tokens,
                max_new,
                self.k,
                req,
                |p| on_piece(p),
            )?,
            SpecBackend::Vulkan {
                target_session,
                draft_session,
                ..
            } => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let ds = draft_session.as_mut().expect("ensure_sessions opened it");
                self.target.generate_spec_vulkan_tokens(
                    ts,
                    &self.draft,
                    ds,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            #[cfg(target_os = "macos")]
            SpecBackend::Metal {
                target_session,
                draft_session,
            } => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let ds = draft_session.as_mut().expect("ensure_sessions opened it");
                self.target.generate_spec_metal_tokens(
                    ts,
                    &self.draft,
                    ds,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
        };
        self.last_stats = Some(spec_stats);
        Ok(stats)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for SpecChat {
    fn render_model(&self) -> &SeamModel {
        &self.target
    }

    fn supports_constraint(&self) -> bool {
        false
    }

    fn reset_kv(&mut self) {
        self.reset_sessions();
        self.last_stats = None;
    }

    fn device_name(&self) -> Option<String> {
        match &self.backend {
            SpecBackend::Cpu { .. } => Some("cpu".into()),
            SpecBackend::Vulkan { target_session, .. } => target_session
                .as_deref()
                .map(DenseVulkanSession::device_name),
            #[cfg(target_os = "macos")]
            SpecBackend::Metal { target_session, .. } => {
                target_session.as_ref().map(|s| s.be.capabilities().name)
            }
        }
    }

    fn ctx_len(&self) -> Option<usize> {
        match &self.backend {
            SpecBackend::Cpu { .. } => Some(crate::seam::one_shot_ctx(
                self.target.config(),
                self.target.engine_cfg(),
            )),
            SpecBackend::Vulkan { target_session, .. } => {
                target_session.as_ref().map(|s| s.max_ctx)
            }
            #[cfg(target_os = "macos")]
            SpecBackend::Metal { target_session, .. } => target_session.as_ref().map(|s| s.max_ctx),
        }
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        self.ctx_len().map(|c| c.saturating_sub(1))
    }

    fn warmup(&mut self) -> Result<()> {
        match &self.backend {
            SpecBackend::Cpu { .. } => Ok(()),
            SpecBackend::Vulkan { .. } => {
                crate::with_profiling_suppressed(|| self.warmup_session())
            }
            #[cfg(target_os = "macos")]
            SpecBackend::Metal { .. } => self.warmup_session(),
        }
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
