//! [`SeamModel`] CPU, Vulkan, and Metal entry points for speculative drafter architectures
//! (`eagle3`, `dflash`, `gemma4-assistant`).

use super::*;

pub use crate::seam::runner::{
    DflashCpuSession, DflashDraftOutput, DflashSession, Eagle3CpuSession, Eagle3Session,
    Eagle3StepOutput, Gemma4AssistantCpuSession, Gemma4AssistantSession, Gemma4AssistantStepOutput,
};

impl SeamModel {
    /// Open a stateful CPU reference session for `arch = "eagle3"`.
    pub fn eagle3_cpu_session(&self, max_ctx: usize) -> Result<Eagle3Session> {
        let token_embd = self
            .cfg
            .eagle3
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        Eagle3Session::open_cpu(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful Vulkan GPU session for `arch = "eagle3"`.
    #[cfg(not(target_os = "macos"))]
    pub fn eagle3_vulkan_session(&self, max_ctx: usize) -> Result<Eagle3Session> {
        let token_embd = self
            .cfg
            .eagle3
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        Eagle3Session::open_vulkan(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful Metal GPU session for `arch = "eagle3"` (macOS only).
    #[cfg(target_os = "macos")]
    pub fn eagle3_metal_session(&self, max_ctx: usize) -> Result<Eagle3Session> {
        let token_embd = self
            .cfg
            .eagle3
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        Eagle3Session::open_metal(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful CPU reference session for base `arch = "dflash"`.
    pub fn dflash_cpu_session(&self, max_ctx: usize) -> Result<DflashSession> {
        let token_embd = self
            .cfg
            .dflash
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        DflashSession::open_cpu(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful Vulkan GPU session for base `arch = "dflash"`.
    #[cfg(not(target_os = "macos"))]
    pub fn dflash_vulkan_session(&self, max_ctx: usize) -> Result<DflashSession> {
        let token_embd = self
            .cfg
            .dflash
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        DflashSession::open_vulkan(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful Metal GPU session for base `arch = "dflash"` (macOS only).
    #[cfg(target_os = "macos")]
    pub fn dflash_metal_session(&self, max_ctx: usize) -> Result<DflashSession> {
        let token_embd = self
            .cfg
            .dflash
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        DflashSession::open_metal(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful CPU reference session for `arch = "gemma4-assistant"`.
    pub fn gemma4_assistant_cpu_session(&self, max_ctx: usize) -> Result<Gemma4AssistantSession> {
        let token_embd = self.embd().get().ok();
        Gemma4AssistantSession::open_cpu(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful Vulkan GPU session for `arch = "gemma4-assistant"`.
    #[cfg(not(target_os = "macos"))]
    pub fn gemma4_assistant_vulkan_session(
        &self,
        max_ctx: usize,
    ) -> Result<Gemma4AssistantSession> {
        let token_embd = self.embd().get().ok();
        Gemma4AssistantSession::open_vulkan(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful Metal GPU session for `arch = "gemma4-assistant"` (macOS only).
    #[cfg(target_os = "macos")]
    pub fn gemma4_assistant_metal_session(&self, max_ctx: usize) -> Result<Gemma4AssistantSession> {
        let token_embd = self.embd().get().ok();
        Gemma4AssistantSession::open_metal(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }
}
