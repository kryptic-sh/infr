//! Backend-generic speculative [`ChatModel`] ([`SpecChat`]) across CPU, Vulkan, and Metal.

use super::ChatModel;
#[cfg(not(target_os = "macos"))]
use crate::seam::model::DenseVulkanSession;
use crate::seam::model::{
    CpuSession, PromptLookupDrafter, SpecDrafter, SpecStats, SpecializedDrafter,
    validate_specialized_draft,
};
use crate::{GenStats, SeamModel};
use anyhow::{Result, anyhow};
#[cfg(target_os = "macos")]
use infr_core::backend::Backend;

enum SpecDraftMode {
    Model(Box<SeamModel>),
    Specialized(Box<SeamModel>),
    Ngram { min: usize, max: usize },
}

enum SpecBackend {
    Cpu {
        target_session: Box<CpuSession>,
        draft_session: Option<Box<CpuSession>>,
        specialized_drafter: Option<Box<SpecializedDrafter>>,
    },
    #[cfg(not(target_os = "macos"))]
    Vulkan {
        dev: Option<usize>,
        target_session: Option<Box<DenseVulkanSession>>,
        draft_session: Option<Box<DenseVulkanSession>>,
        specialized_drafter: Option<Box<SpecializedDrafter>>,
    },
    #[cfg(target_os = "macos")]
    Metal {
        target_session: Option<Box<crate::seam::model::DenseMetalSession>>,
        draft_session: Option<Box<crate::seam::model::DenseMetalSession>>,
        specialized_drafter: Option<Box<SpecializedDrafter>>,
    },
}

/// Backend-generic speculative chat (`--draft <gguf>` / `INFR_SPEC_DRAFT=<gguf>` or
/// `--spec-ngram` / `INFR_SPEC_NGRAM=1`): target model verified decode with either a small
/// same-vocab draft model or a draft-free prompt-lookup n-gram drafter proposing up to `k` tokens
/// per round across CPU, Vulkan, and Metal. Supports both greedy (`temp == 0`) and stochastic
/// (`temp > 0`) speculative rejection sampling.
pub struct SpecChat {
    target: SeamModel,
    mode: SpecDraftMode,
    k: usize,
    backend: SpecBackend,
    owner: super::CacheOwner,
    last_stats: Option<SpecStats>,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl SpecChat {
    /// Speculative chat on the CPU reference backend (auto-dispatches `eagle3`, `dflash`,
    /// `gemma4-assistant`, or standard LM draft models).
    pub fn new_cpu(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        let is_specialized = draft.config().is_speculative_drafter();
        Self {
            target,
            mode: if is_specialized {
                SpecDraftMode::Specialized(Box::new(draft))
            } else {
                SpecDraftMode::Model(Box::new(draft))
            },
            k,
            backend: SpecBackend::Cpu {
                target_session: Box::new(CpuSession::default()),
                draft_session: (!is_specialized).then(|| Box::new(CpuSession::default())),
                specialized_drafter: None,
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Draft-free prompt-lookup n-gram speculative chat on the CPU reference backend.
    pub fn new_ngram_cpu(target: SeamModel, k: usize, ngram_min: usize, ngram_max: usize) -> Self {
        Self {
            target,
            mode: SpecDraftMode::Ngram {
                min: ngram_min,
                max: ngram_max,
            },
            k,
            backend: SpecBackend::Cpu {
                target_session: Box::new(CpuSession::default()),
                draft_session: None,
                specialized_drafter: None,
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Speculative chat on the default Vulkan device.
    #[cfg(not(target_os = "macos"))]
    pub fn new_vulkan(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        Self::new_vulkan_on(target, draft, k, None)
    }

    /// Draft-free prompt-lookup n-gram speculative chat on the default Vulkan device.
    #[cfg(not(target_os = "macos"))]
    pub fn new_ngram_vulkan(
        target: SeamModel,
        k: usize,
        ngram_min: usize,
        ngram_max: usize,
    ) -> Self {
        Self::new_ngram_vulkan_on(target, k, ngram_min, ngram_max, None)
    }

    /// Speculative chat on a pinned Vulkan device (`Some(idx)` = `VulkanN`, `None` = default).
    #[cfg(not(target_os = "macos"))]
    pub fn new_vulkan_on(
        target: SeamModel,
        draft: SeamModel,
        k: usize,
        dev: Option<usize>,
    ) -> Self {
        let is_specialized = draft.config().is_speculative_drafter();
        Self {
            target,
            mode: if is_specialized {
                SpecDraftMode::Specialized(Box::new(draft))
            } else {
                SpecDraftMode::Model(Box::new(draft))
            },
            k,
            backend: SpecBackend::Vulkan {
                dev,
                target_session: None,
                draft_session: None,
                specialized_drafter: None,
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Draft-free prompt-lookup n-gram speculative chat on a pinned Vulkan device (`Some(idx)` =
    /// `VulkanN`, `None` = default).
    #[cfg(not(target_os = "macos"))]
    pub fn new_ngram_vulkan_on(
        target: SeamModel,
        k: usize,
        ngram_min: usize,
        ngram_max: usize,
        dev: Option<usize>,
    ) -> Self {
        Self {
            target,
            mode: SpecDraftMode::Ngram {
                min: ngram_min,
                max: ngram_max,
            },
            k,
            backend: SpecBackend::Vulkan {
                dev,
                target_session: None,
                draft_session: None,
                specialized_drafter: None,
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Speculative chat on the Metal backend (macOS only).
    #[cfg(target_os = "macos")]
    pub fn new_metal(target: SeamModel, draft: SeamModel, k: usize) -> Self {
        let is_specialized = draft.config().is_speculative_drafter();
        Self {
            target,
            mode: if is_specialized {
                SpecDraftMode::Specialized(Box::new(draft))
            } else {
                SpecDraftMode::Model(Box::new(draft))
            },
            k,
            backend: SpecBackend::Metal {
                target_session: None,
                draft_session: None,
                specialized_drafter: None,
            },
            owner: Default::default(),
            last_stats: None,
        }
    }

    /// Draft-free prompt-lookup n-gram speculative chat on the Metal backend (macOS only).
    #[cfg(target_os = "macos")]
    pub fn new_ngram_metal(
        target: SeamModel,
        k: usize,
        ngram_min: usize,
        ngram_max: usize,
    ) -> Self {
        Self {
            target,
            mode: SpecDraftMode::Ngram {
                min: ngram_min,
                max: ngram_max,
            },
            k,
            backend: SpecBackend::Metal {
                target_session: None,
                draft_session: None,
                specialized_drafter: None,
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
        match &self.mode {
            SpecDraftMode::Model(draft) => {
                if self.target.config().vocab != draft.config().vocab {
                    return Err(anyhow!(
                        "speculative decoding: target vocab ({}) != draft vocab ({})",
                        self.target.config().vocab,
                        draft.config().vocab
                    ));
                }
            }
            SpecDraftMode::Specialized(draft) => {
                validate_specialized_draft(&self.target, draft)?;
            }
            SpecDraftMode::Ngram { .. } => {}
        }
        match &mut self.backend {
            SpecBackend::Cpu {
                specialized_drafter,
                ..
            } => {
                if let SpecDraftMode::Specialized(draft) = &self.mode
                    && specialized_drafter.is_none()
                {
                    let target_ctx =
                        crate::seam::one_shot_ctx(self.target.config(), self.target.engine_cfg());
                    let draft_ctx = target_ctx.min(draft.config().n_ctx_train);
                    *specialized_drafter = Some(Box::new(SpecializedDrafter::open_cpu(
                        &self.target,
                        draft,
                        draft_ctx,
                    )?));
                }
                Ok(())
            }
            #[cfg(not(target_os = "macos"))]
            SpecBackend::Vulkan {
                dev,
                target_session,
                draft_session,
                specialized_drafter,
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
                    match &self.mode {
                        SpecDraftMode::Model(draft) => {
                            let draft_ctx = ts.max_ctx.min(draft.config().n_ctx_train);
                            let ds = draft.vulkan_session_on(*dev, draft_ctx)?;
                            *draft_session = Some(Box::new(ds));
                        }
                        SpecDraftMode::Specialized(draft) => {
                            let draft_ctx = ts.max_ctx.min(draft.config().n_ctx_train);
                            *specialized_drafter = Some(Box::new(SpecializedDrafter::open_vulkan(
                                &self.target,
                                draft,
                                draft_ctx,
                            )?));
                        }
                        SpecDraftMode::Ngram { .. } => {}
                    }
                    *target_session = Some(Box::new(ts));
                }
                Ok(())
            }
            #[cfg(target_os = "macos")]
            SpecBackend::Metal {
                target_session,
                draft_session,
                specialized_drafter,
            } => {
                if target_session.is_none() {
                    let train = self.target.config().n_ctx_train;
                    let max_ctx = super::cfg_ctx(self.target.engine_cfg(), train)
                        .unwrap_or_else(|| train.min(8192));
                    let ts = self.target.metal_session(max_ctx)?;
                    match &self.mode {
                        SpecDraftMode::Model(draft) => {
                            let draft_ctx = ts.max_ctx.min(draft.config().n_ctx_train);
                            let ds = draft.metal_session(draft_ctx)?;
                            *draft_session = Some(Box::new(ds));
                        }
                        SpecDraftMode::Specialized(draft) => {
                            let draft_ctx = ts.max_ctx.min(draft.config().n_ctx_train);
                            *specialized_drafter = Some(Box::new(SpecializedDrafter::open_metal(
                                &self.target,
                                draft,
                                draft_ctx,
                            )?));
                        }
                        SpecDraftMode::Ngram { .. } => {}
                    }
                    *target_session = Some(Box::new(ts));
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
                specialized_drafter,
            } => {
                target_session.reset_cache();
                if let Some(s) = draft_session {
                    s.reset_cache();
                }
                if let Some(d) = specialized_drafter {
                    d.reset();
                }
            }
            #[cfg(not(target_os = "macos"))]
            SpecBackend::Vulkan {
                target_session,
                draft_session,
                specialized_drafter,
                ..
            } => {
                if let Some(s) = target_session {
                    s.reset_cache();
                }
                if let Some(s) = draft_session {
                    s.reset_cache();
                }
                if let Some(d) = specialized_drafter {
                    d.reset();
                }
            }
            #[cfg(target_os = "macos")]
            SpecBackend::Metal {
                target_session,
                draft_session,
                specialized_drafter,
            } => {
                if let Some(s) = target_session {
                    s.reset_cache();
                }
                if let Some(s) = draft_session {
                    s.reset_cache();
                }
                if let Some(d) = specialized_drafter {
                    d.reset();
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
        let (stats, spec_stats) = match (&mut self.backend, &self.mode) {
            (
                SpecBackend::Cpu {
                    target_session,
                    draft_session,
                    ..
                },
                SpecDraftMode::Model(draft),
            ) => self.target.generate_spec_cpu_tokens(
                target_session,
                draft,
                draft_session
                    .as_deref_mut()
                    .expect("cpu draft session opened"),
                prompt_tokens,
                max_new,
                self.k,
                req,
                |p| on_piece(p),
            )?,
            (
                SpecBackend::Cpu {
                    target_session,
                    specialized_drafter,
                    ..
                },
                SpecDraftMode::Specialized(_),
            ) => {
                let drafter = specialized_drafter
                    .as_deref_mut()
                    .expect("ensure_sessions opened specialized drafter");
                self.target.generate_spec_with_cpu_tokens(
                    target_session,
                    drafter,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            (SpecBackend::Cpu { target_session, .. }, SpecDraftMode::Ngram { min, max }) => {
                let mut drafter = PromptLookupDrafter::new(*min, *max);
                self.target.generate_spec_with_cpu_tokens(
                    target_session,
                    &mut drafter,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            #[cfg(not(target_os = "macos"))]
            (
                SpecBackend::Vulkan {
                    target_session,
                    draft_session,
                    ..
                },
                SpecDraftMode::Model(draft),
            ) => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let ds = draft_session.as_mut().expect("ensure_sessions opened it");
                self.target.generate_spec_vulkan_tokens(
                    ts,
                    draft,
                    ds,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            #[cfg(not(target_os = "macos"))]
            (
                SpecBackend::Vulkan {
                    target_session,
                    specialized_drafter,
                    ..
                },
                SpecDraftMode::Specialized(_),
            ) => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let drafter = specialized_drafter
                    .as_deref_mut()
                    .expect("ensure_sessions opened specialized drafter");
                self.target.generate_spec_with_vulkan_tokens(
                    ts,
                    drafter,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            #[cfg(not(target_os = "macos"))]
            (SpecBackend::Vulkan { target_session, .. }, SpecDraftMode::Ngram { min, max }) => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let mut drafter = PromptLookupDrafter::new(*min, *max);
                self.target.generate_spec_with_vulkan_tokens(
                    ts,
                    &mut drafter,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            #[cfg(target_os = "macos")]
            (
                SpecBackend::Metal {
                    target_session,
                    draft_session,
                    ..
                },
                SpecDraftMode::Model(draft),
            ) => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let ds = draft_session.as_mut().expect("ensure_sessions opened it");
                self.target.generate_spec_metal_tokens(
                    ts,
                    draft,
                    ds,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            #[cfg(target_os = "macos")]
            (
                SpecBackend::Metal {
                    target_session,
                    specialized_drafter,
                    ..
                },
                SpecDraftMode::Specialized(_),
            ) => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let drafter = specialized_drafter
                    .as_deref_mut()
                    .expect("ensure_sessions opened specialized drafter");
                self.target.generate_spec_with_metal_tokens(
                    ts,
                    drafter,
                    prompt_tokens,
                    max_new,
                    self.k,
                    req,
                    |p| on_piece(p),
                )?
            }
            #[cfg(target_os = "macos")]
            (SpecBackend::Metal { target_session, .. }, SpecDraftMode::Ngram { min, max }) => {
                let ts = target_session.as_mut().expect("ensure_sessions opened it");
                let mut drafter = PromptLookupDrafter::new(*min, *max);
                self.target.generate_spec_with_metal_tokens(
                    ts,
                    &mut drafter,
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
            #[cfg(not(target_os = "macos"))]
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
            #[cfg(not(target_os = "macos"))]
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
            #[cfg(not(target_os = "macos"))]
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
