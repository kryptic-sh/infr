//! The gate's evaluation: the CPU reference's greedy run on the gate's prompts, the same tokens
//! forced through another backend in each named configuration, the two scored row by row, and
//! every limit of the model's tolerance rows that a run crossed.
//!
//! This is the one evaluation: the `gpu_seam_tolerance_*` tests and `infr tune check` both call
//! [`evaluate_with`] (and [`super::greedy::greedy`]), so a model is held to its rows the same way
//! by the test suite and by the command. Nothing here prints: every measured value and timing
//! goes to the caller's [`Log`] as an [`Event`], and what was measured, what failed and what was
//! not exercised come back in an [`Evaluation`]. The runs under test come from a [`Device`],
//! which makes them as they are scored ([`Live`]) unless a caller hands another to
//! [`check_on`].

mod configs;
mod device;
mod evaluate;
mod reference;
mod runs;
mod verdict;

pub use configs::{
    GPU_CONFIGS, GpuConfig, Overridden, gpu_config, kv_types, overridden, vulkan_float,
    vulkan_float_nocoopmat,
};
pub use device::{CtxCall, Device, DriverCall, ForcedCall, Live, TailCall};
use evaluate::evaluate_on;
pub use evaluate::{
    Comparison, EmulatedOutcome, Evaluation, GateMode, RunOutcome, Scored, evaluate_with,
    evaluate_with_emulation, evaluate_with_residency, score_routing, try_score, try_score_phases,
};
pub use reference::{
    Reference, forced, forced_along, forced_along_with_denoise,
    forced_along_with_denoise_and_residency, forced_reference, forced_with,
};
pub(super) use runs::entry;
pub use runs::{
    FileIdentity, RopeRuns, capacity_verdict, check_file, deep_runs_for, runs_for, runs_under_rope,
};
pub use verdict::{Verdict, ask_on, check, check_cached, check_on, check_with_residency};

use super::table::DEEP_TABLE;
use super::{Entry, TABLE};
use crate::SeamModel;
use crate::seam::{DenoiseStep, PrefillHead};
use anyhow::{Context, Result};

/// One thing an evaluation reports while it runs.
#[derive(Clone, Copy, Debug)]
pub enum Event<'a> {
    /// The values one run measured on one prompt and phase: a block of lines.
    Values(&'a str),
    /// How long a part of the evaluation of the case labelled `key` took.
    Time {
        key: &'a str,
        what: &'a str,
        seconds: f64,
    },
}

impl std::fmt::Display for Event<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Values(lines) => f.write_str(lines),
            Self::Time { key, what, seconds } => write!(f, "time {key}: {what} {seconds:.1}s"),
        }
    }
}

/// Where an evaluation's [`Event`]s go: the tests print them, the command sends them to its
/// diagnostics by kind.
pub type Log<'a> = &'a mut dyn FnMut(Event<'_>);

/// Decode steps forced after each prompt.
pub const N_DECODE: usize = 32;

/// The prefill chunk height of the second prefill run: small enough that the longest prompt
/// spans several chunks and that every prompt's chunks take the small-`m` GEMM tiers.
pub const SMALL_UBATCH: usize = 32;

/// The three prompts every model is scored on: short, medium, and long enough to span several
/// [`SMALL_UBATCH`] chunks.
pub const PROMPTS: [&str; 3] = [
    "The capital of France is Paris. The capital of Japan is",
    "Write a short story about a lighthouse keeper who finds a message in a bottle. \
     The keeper had lived alone on the island for eleven years, and in all that time",
    "Explain how a CPU instruction pipeline works. A classic five-stage pipeline \
     divides the execution of each instruction into fetch, decode, execute, memory access \
     and write-back. While one instruction is being decoded, the next one is already being \
     fetched, so in the ideal case one instruction completes every cycle. Hazards break \
     this ideal. A structural hazard occurs when two instructions need the same hardware \
     resource in the same cycle. A data hazard occurs when an instruction depends on the \
     result of an earlier instruction that has not yet written it back; forwarding paths \
     and pipeline stalls are the usual remedies. A control hazard occurs at a branch, \
     because the processor does not know which instruction to fetch next until the branch \
     is resolved. Branch prediction guesses the outcome and, if the guess was wrong, the \
     speculatively fetched instructions are flushed. List the hazards again, and for each \
     one give a concrete example from a real processor:",
];

/// How deep into its prompt a deep case's tail starts: the KV depth the deep rows
/// ([`DEEP_TABLE`]) were measured at.
pub const DEEP_DEPTH: usize = 16384;

/// The prefill rows a deep case scores, at the end of its prompt ([`Case::tail`]).
pub const DEEP_TAIL: usize = 128;

/// SHA-256 of `tests/fixtures/deep_context.txt` as committed: shared between the frozen-fixture
/// test (`the_deep_text_is_the_frozen_one`) and the offset report's recorded input digest
/// ([`super::offsets::prompts_digest`]).
pub const DEEP_TEXT_SHA256: &str =
    "65254c1eaae79ce8b9a2fc929fc78d35c21c6eccf1aaa50897da9b70ab790763";

/// The prompt length, in tokens, that makes a deep case's batched prefill run half a
/// [`DEEP_TAIL`] past `depth`: the scored tail then reaches back across the chunk boundary at
/// `depth` for every chunk height that divides it, and the decode reads a cache that deep. A run
/// whose chunk height puts no boundary inside the tail is reported as not exercising one
/// ([`evaluate_with`]).
pub fn deep_prompt_len(depth: usize) -> usize {
    depth + DEEP_TAIL / 2 + 1
}

/// The tokens of a deep case's prompt kept as its canary ([`Reference::cached`]): a prompt as
/// short as the gate's own, of the same model and code, so that a gap in the reference cache's
/// key shows without recomputing a reference that takes minutes.
const DEEP_CANARY_TOKENS: usize = 64;

/// A model to score and the token ids of its prompts.
pub struct Case {
    pub model: SeamModel,
    pub prompts: Vec<Vec<u32>>,
    /// Whether the model's prompt goes through the batched prefill. `false` only for a model
    /// known to have none (the synthetic MoE: float expert banks have no batched kernel), whose
    /// prompt positions are then not scored on logits ([`Reference::check_prefill`]).
    pub batched_prefill: bool,
    /// Whether the model's greedy decode chains several steps into one submit on a device that
    /// allows it. `false` for the synthetic models, whose token embedding is gathered on the
    /// host, so every step has host work between it and the next.
    pub chains: bool,
    /// The reason the backend is expected to give for refusing to replay the model's decode
    /// ([`GreedyTail::decode_refusal`](crate::seam::GreedyTail::decode_refusal)), for a model it
    /// does not replay yet. The greedy check then expects no recording and no chain, and fails
    /// once the decode replays, so that the expectation goes. `None`: the decode replays.
    pub decode_refusal: Option<&'static str>,
    /// The prompt the greedy check also generates from: a chat-templated one
    /// ([`super::greedy::chat_prompt`]), for a model with a chat template. `None` for the
    /// synthetic models, whose vocabulary spells nothing.
    pub chat_prompt: Option<Vec<u32>>,
    /// `Some(n)` for a deep case: each prompt is scored on its last `n` prefill rows
    /// ([`PrefillHead::From`]) and its decode rows, against the deep rows ([`DEEP_TABLE`]), and
    /// no greedy check runs. `None`: every prefill row, against [`TABLE`].
    pub tail: Option<usize>,
    /// Whether a deep case (`tail.is_some()`) also runs its emulated CPU reference and shadow gate
    /// (`false` by default: each configuration's emulated runs cost as much as the deep reference
    /// itself). Ignored when `tail` is `None`.
    pub deep_emulate: bool,
    /// Which prompts are also scored against the emulated CPU reference. Every prompt is scored
    /// against the rows, and generated from by the greedy check, whichever this names.
    pub emulated_prompts: EmulatedPrompts,
    /// Canvas denoise steps run after each prompt's prefill and frontier step (block-diffusion
    /// models only; empty for autoregressive models).
    pub denoise: Vec<DenoiseStep>,
    /// Gate on the emulated reference's computed bounds ([`GateMode::Emulated`]) alone, without
    /// requiring a measured row in [`TABLE`].
    pub emulated_only: bool,
}

/// Which of a case's [`prompts`](Case::prompts) are scored against the emulated CPU reference.
/// A prompt left out gets no shadow verdict, neither a pass nor a refusal, and the evaluation
/// says so in its [`Evaluation::not_exercised`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EmulatedPrompts {
    #[default]
    All,
    /// The prompts at these indices alone; `why` says why the others are left out and what
    /// covers them, for the log. A list naming no prompt, or one the case does not have, is
    /// refused by [`Reference::new`].
    Only {
        indices: &'static [usize],
        why: &'static str,
    },
}

impl EmulatedPrompts {
    /// Why prompt `pi` is left out, or `None` where it is emulated.
    pub fn left_out(&self, pi: usize) -> Option<&'static str> {
        match *self {
            Self::All => None,
            Self::Only { indices, why } => (!indices.contains(&pi)).then_some(why),
        }
    }

    /// Refuse a list that names no prompt, or one past a case's `prompts`.
    fn check(&self, prompts: usize) -> Result<()> {
        let Self::Only { indices, .. } = *self else {
            return Ok(());
        };
        anyhow::ensure!(
            !indices.is_empty(),
            "the case names no prompt to emulate, so its emulated gate would hold nothing"
        );
        if let Some(pi) = indices.iter().find(|&&pi| pi >= prompts) {
            anyhow::bail!("the case names prompt {pi} to emulate, and has {prompts} prompts");
        }
        Ok(())
    }
}

impl Case {
    /// The case of a real model, as the table's rows were measured: [`PROMPTS`] tokenized, the
    /// chat prompt rendered through the model's own template, a batched prefill and a chained
    /// decode expected.
    pub fn of_model(model: SeamModel) -> Result<Self> {
        Ok(Self {
            prompts: real_prompts(&model)?,
            chat_prompt: Some(super::greedy::chat_prompt(&model)?),
            model,
            batched_prefill: true,
            chains: true,
            decode_refusal: None,
            tail: None,
            deep_emulate: false,
            emulated_prompts: EmulatedPrompts::All,
            denoise: Vec::new(),
            emulated_only: false,
        })
    }

    /// The prefill rows a run of `prompt` scores: every one, or a deep case's tail.
    pub fn head(&self, prompt: &[u32]) -> PrefillHead {
        match self.tail {
            None => PrefillHead::All,
            Some(n) => PrefillHead::From(prompt.len().saturating_sub(n + 1)),
        }
    }

    /// The table this case is held to: [`DEEP_TABLE`] for a deep case, else [`TABLE`].
    pub fn rows(&self) -> &'static [Entry] {
        if self.tail.is_some() {
            DEEP_TABLE
        } else {
            TABLE
        }
    }
}

/// [`PROMPTS`], tokenized by `model`.
pub fn real_prompts(model: &SeamModel) -> Result<Vec<Vec<u32>>> {
    PROMPTS
        .iter()
        .map(|t| model.encode(t).context("encode a gate prompt"))
        .collect()
}

/// The argmax of a logit row, the lowest index on an exact tie.
pub fn argmax(row: &[f32]) -> u32 {
    (0..row.len()).fold(0, |b, i| if row[i] > row[b] { i } else { b }) as u32
}

#[cfg(test)]
#[path = "gate/gate_tests.rs"]
mod tests;
