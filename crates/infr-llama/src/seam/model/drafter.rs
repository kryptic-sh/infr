//! [`SeamModel`] CPU reference entry points for speculative drafter architectures
//! (`eagle3`, `dflash`, `gemma4-assistant`).

use super::*;

pub use crate::seam::runner::{
    DflashCpuSession, DflashDraftOutput, Eagle3CpuSession, Eagle3StepOutput,
    Gemma4AssistantCpuSession, Gemma4AssistantStepOutput,
};

impl SeamModel {
    /// Open a stateful CPU reference session for `arch = "eagle3"`.
    pub fn eagle3_cpu_session(&self, max_ctx: usize) -> Result<Eagle3CpuSession> {
        let token_embd = self
            .cfg
            .eagle3
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        Eagle3CpuSession::open(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful CPU reference session for base `arch = "dflash"`.
    pub fn dflash_cpu_session(&self, max_ctx: usize) -> Result<DflashCpuSession> {
        let token_embd = self
            .cfg
            .dflash
            .then(|| self.token_embd.get().map(Vec::as_slice))
            .flatten();
        DflashCpuSession::open(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }

    /// Open a stateful CPU reference session for `arch = "gemma4-assistant"`.
    pub fn gemma4_assistant_cpu_session(
        &self,
        max_ctx: usize,
    ) -> Result<Gemma4AssistantCpuSession> {
        let token_embd = self.embd().get().ok();
        Gemma4AssistantCpuSession::open(&self.gguf, &self.cfg, &self.ecfg, token_embd, max_ctx)
    }
}
