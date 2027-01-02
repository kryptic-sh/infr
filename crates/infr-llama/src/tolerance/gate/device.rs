//! The device's side of the gate: what an evaluation, the greedy check and a deep case ask of the
//! backend under test ([`Device`]), apart from what scores it, so that the two need not run
//! together.

use super::{GpuConfig, forced_along_with_denoise_and_residency};
use crate::SeamModel;
use crate::residency::Residency;
use crate::seam::{DenoiseStep, ForcedLogits, ForcedOn, GreedyTail, PrefillHead};
use anyhow::Result;

/// A teacher-forced run along a CPU reference's run: its tokens, and on a routed-expert model
/// its expert selections.
#[derive(Clone, Copy)]
pub struct ForcedCall<'a> {
    pub config: &'static GpuConfig,
    /// The prefill rows to score.
    pub head: PrefillHead,
    /// The reference's run to follow.
    pub along: &'a ForcedLogits,
    /// Canvas denoise steps to run after the frontier step (empty for autoregressive models).
    pub denoise: &'a [DenoiseStep],
}

/// A teacher-forced run that feeds its own argmax and scores no prefill row: the per-token path
/// the greedy check holds the production generations to.
#[derive(Clone, Copy)]
pub struct DriverCall<'a> {
    pub config: &'static GpuConfig,
    pub prompt: &'a [u32],
    /// The decode steps to run.
    pub steps: usize,
}

/// One production greedy generation.
#[derive(Clone, Copy)]
pub struct TailCall<'a> {
    pub config: &'static GpuConfig,
    pub prompt: &'a [u32],
    /// The tokens to ask for.
    pub steps: usize,
    /// `spec.decode_chain` in place of the configuration's, when given.
    pub chain: Option<usize>,
    /// Generate past end tokens.
    pub ignore_eos: bool,
}

/// A deep case's question before its reference is computed: the KV context a run gets.
#[derive(Clone, Copy)]
pub struct CtxCall {
    pub config: &'static GpuConfig,
    /// The first token of the prompt.
    pub first: u32,
    /// The context the run asks for.
    pub want: usize,
}

/// Where the answers of the backend under test come from. Every run an evaluation or a greedy
/// check scores is asked of this and of nothing else, as is the KV context a deep case is sized
/// by; the CPU reference's runs are not.
///
/// Whether the backend has room to run a case at all is not asked here: whoever makes the runs
/// checks that first.
pub trait Device {
    /// The KV context a session for `call` is granted.
    fn granted_ctx(&self, call: &CtxCall) -> Result<usize>;
    fn forced(&self, call: &ForcedCall) -> Result<ForcedLogits>;
    fn driver(&self, call: &DriverCall) -> Result<ForcedLogits>;
    fn tail(&self, call: &TailCall) -> Result<GreedyTail>;
}

/// The answers given now, by `model` on `on`. The KV context and the greedy generations are
/// Vulkan's whatever `on` names: no other backend has those calls.
#[derive(Clone, Copy)]
pub struct Live<'a> {
    pub model: &'a SeamModel,
    pub on: ForcedOn,
    pub residency: Option<&'a Residency>,
}

impl Device for Live<'_> {
    fn granted_ctx(&self, call: &CtxCall) -> Result<usize> {
        self.model
            .forced_ctx_vulkan(call.config.edit, call.first, call.want)
    }

    fn forced(&self, call: &ForcedCall) -> Result<ForcedLogits> {
        forced_along_with_denoise_and_residency(
            self.model,
            self.on,
            call.config.edit,
            call.head,
            call.along,
            call.along.routing.as_ref(),
            call.denoise,
            self.residency,
        )
    }

    fn driver(&self, call: &DriverCall) -> Result<ForcedLogits> {
        self.model.forced_logits_with_residency(
            self.on,
            call.config.edit,
            call.prompt,
            call.steps,
            PrefillHead::Off,
            None,
            self.residency,
            |_, row| super::argmax(row),
        )
    }

    fn tail(&self, call: &TailCall) -> Result<GreedyTail> {
        self.model.greedy_tail_vulkan_with_residency(
            |c| {
                (call.config.edit)(c);
                if let Some(n) = call.chain {
                    c.spec.decode_chain = n;
                }
                c.sampling.ignore_eos |= call.ignore_eos;
            },
            call.prompt,
            call.steps,
            self.residency,
        )
    }
}
