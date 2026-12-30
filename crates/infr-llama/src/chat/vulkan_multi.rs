//! Multi-GPU Vulkan [`ChatModel`]: [`MultiGpuVulkanChat`] (`pipeline`, `tensor_parallel`, and
//! `expert_parallel` with a persistent multi-GPU backend and KV session).

use super::ChatModel;
use crate::{BenchMulti, GenStats, SeamModel};
use anyhow::Result;

/// Multi-GPU Vulkan [`ChatModel`] (`pipeline`, `tensor_parallel`, or `expert_parallel`) with a
/// persistent multi-GPU backend and KV session: weights upload once on the first turn/warmup,
/// subsequent turns reuse both the bound weights and the KV cache prefix, and tenant switches
/// clear the single KV cache via [`super::CacheOwner`].
pub struct MultiGpuVulkanChat {
    model: SeamModel,
    multi: BenchMulti,
    session: Option<crate::seam::model::MultiGpuVulkanSession>,
    owner: super::CacheOwner,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl MultiGpuVulkanChat {
    /// Construct a lazy multi-GPU Vulkan chat for `model` using `multi`. Validates `multi`'s
    /// device list up front before any device is opened.
    pub fn new(model: SeamModel, multi: BenchMulti) -> Result<Self> {
        multi.validate()?;
        Ok(Self {
            model,
            multi,
            session: None,
            owner: Default::default(),
        })
    }

    /// The resolved multi-GPU split configuration (`pipeline`, `tensor_parallel`, or
    /// `expert_parallel`).
    pub fn multi(&self) -> &BenchMulti {
        &self.multi
    }

    fn ensure_session(&mut self) -> Result<()> {
        if self.session.is_none() {
            let max_ctx = crate::seam::one_shot_ctx(self.model.config(), self.model.engine_cfg());
            self.session = Some(self.model.vulkan_multi_session(&self.multi, max_ctx)?);
        }
        Ok(())
    }

    fn generate_tokens(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        self.ensure_session()?;
        let session = self.session.as_mut().expect("ensure_session opened it");
        if self.owner.hand_to(req.and_then(|r| r.tenant())) {
            session.reset_cache();
        }
        self.model.generate_vulkan_multi_session_tokens(
            session,
            prompt_tokens,
            max_new,
            constraint,
            req,
            |p| on_piece(p),
        )
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ChatModel for MultiGpuVulkanChat {
    fn render_model(&self) -> &SeamModel {
        &self.model
    }

    fn reset_kv(&mut self) {
        if let Some(session) = &mut self.session {
            session.reset_cache();
        }
    }

    fn warmup(&mut self) -> Result<()> {
        crate::with_profiling_suppressed(|| self.warmup_session())
    }

    fn supports_logprobs(&self) -> bool {
        true
    }

    fn supports_constraint(&self) -> bool {
        true
    }

    fn max_prompt_tokens(&self) -> Option<usize> {
        self.session.as_ref().map(|s| s.max_ctx().saturating_sub(1))
    }

    fn device_name(&self) -> Option<String> {
        self.session.as_ref().map(|s| s.device_name().to_string())
    }

    fn ctx_len(&self) -> Option<usize> {
        self.session
            .as_ref()
            .map(crate::seam::model::MultiGpuVulkanSession::max_ctx)
    }

    fn generate(
        &mut self,
        prompt: &str,
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        let prompt_tokens = self.model.encode(prompt)?;
        self.generate_tokens(&prompt_tokens, max_new, None, req, on_piece)
    }

    fn generate_ids(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        Some(self.generate_tokens(prompt_tokens, max_new, None, req, on_piece))
    }

    fn generate_constrained(
        &mut self,
        prompt: &str,
        max_new: usize,
        constraint: &mut crate::grammar::Constraint,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Result<GenStats> {
        let prompt_tokens = self.model.encode(prompt)?;
        self.generate_tokens(&prompt_tokens, max_new, Some(constraint), req, on_piece)
    }

    fn generate_ids_constrained(
        &mut self,
        prompt_tokens: &[u32],
        max_new: usize,
        constraint: &mut crate::grammar::Constraint,
        req: Option<&crate::sampling::RequestCtx>,
        on_piece: &mut dyn FnMut(&str),
    ) -> Option<Result<GenStats>> {
        Some(self.generate_tokens(prompt_tokens, max_new, Some(constraint), req, on_piece))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BenchMultiMode;

    fn tiny_model() -> (infr_testkit::gguf::TempGguf, SeamModel) {
        let gguf = crate::seam::model::bench_placement_tests::tiny_llama_gguf("multi-chat");
        let model =
            SeamModel::load_with(gguf.path(), None, std::sync::Arc::new(Default::default()))
                .expect("load tiny gguf");
        (gguf, model)
    }

    #[test]
    fn multi_gpu_chat_rejects_too_few_devices_at_construction() {
        let (_gguf, model) = tiny_model();
        let err = MultiGpuVulkanChat::new(
            model,
            BenchMulti {
                mode: BenchMultiMode::Pipeline,
                devices: vec![0],
                p2p: true,
            },
        )
        .err()
        .expect("single device pipeline must be rejected");
        assert!(err.to_string().contains("at least 2 devices"), "{err:#}");

        let (_gguf, model) = tiny_model();
        let err = MultiGpuVulkanChat::new(
            model,
            BenchMulti {
                mode: BenchMultiMode::TensorParallel,
                devices: vec![0],
                p2p: true,
            },
        )
        .err()
        .expect("single device tp must be rejected");
        assert!(err.to_string().contains("at least 2 devices"), "{err:#}");

        let (_gguf, model) = tiny_model();
        let err = MultiGpuVulkanChat::new(
            model,
            BenchMulti {
                mode: BenchMultiMode::ExpertParallel,
                devices: vec![],
                p2p: true,
            },
        )
        .err()
        .expect("empty ep must be rejected");
        assert!(err.to_string().contains("at least 1 device"), "{err:#}");
    }

    #[test]
    fn multi_gpu_chat_constructs_lazily_and_exposes_capabilities() {
        for (mode, devices) in [
            (BenchMultiMode::Pipeline, vec![0, 1]),
            (BenchMultiMode::TensorParallel, vec![0, 1]),
            (BenchMultiMode::ExpertParallel, vec![0]),
        ] {
            let (_gguf, model) = tiny_model();
            let multi = BenchMulti {
                mode,
                devices: devices.clone(),
                p2p: true,
            };
            let mut chat = MultiGpuVulkanChat::new(model, multi.clone()).expect("construct");
            assert_eq!(chat.multi(), &multi);
            assert!(chat.supports_logprobs());
            assert!(chat.supports_constraint());
            assert_eq!(chat.max_prompt_tokens(), None);
            assert_eq!(chat.ctx_len(), None);
            assert_eq!(chat.device_name(), None);
            // Resetting before the session opens is a no-op.
            chat.reset_kv();
        }
    }
}
