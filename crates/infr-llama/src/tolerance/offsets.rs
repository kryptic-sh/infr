//! Plan 23 S6: generated offset report per model, prompt (short and 16K), phase and data type,
//! with its inputs recorded and checked against per-data-type budgets.
//!
//! Each canonical [`DataTypeProfile`] runs through the emulated CPU reference
//! ([`infr_cpu::CpuBackend::reference_emulating`]) along the f32 CPU reference's greedy tokens
//! (and expert selections on MoE models) and is scored against the f32 CPU reference itself. The
//! distance — the **offset** — is the inherent accuracy cost of that data type on that model and
//! prompt, independent of any GPU device or driver.
//!
//! # Budgets
//!
//! Budgets ([`BUDGETS`]) are keyed solely by `(DataTypeProfile, OffsetPhase)` — never by model,
//! device, or depth. Both short prompts and 16K deep prompts are held to the exact same budget,
//! so error that grows past budget at depth fails. Metrics budgeted follow Plan 23's design:
//! `kl_max`, `kl_mean` (split at [`FIRST_ROWS`](super::table::FIRST_ROWS) into `first`,
//! `prefill`, `decode`), top-1 agreement past a fixed per-profile near-tie exemption, and MoE
//! routing flips past a fixed multiple of the uniform expert share (`1 / n_experts`). Logit
//! deviation, top-k cosine, and rank are intentionally not budgeted here.

use super::gate::{Case, FileIdentity};
pub use infr_cpu::emulation::DataTypeProfile;

mod budgets;
mod inputs;
mod measure;
mod toml;
mod verify;

pub use budgets::{budget, OffsetBudget, BUDGETS};
pub use inputs::{live_inputs, live_profile_inputs, profile_fingerprint, prompts_digest};
pub use measure::{build_report, measure_case};

// What only the tests take from here, through `use super::*`.
#[cfg(test)]
use std::collections::BTreeSet;

/// Checked-in generated offset report (`crates/infr-llama/src/tolerance/offsets.toml`).
pub const CHECKED_IN_OFFSETS_TOML: &str = include_str!("offsets.toml");

/// Current schema version of `offsets.toml`.
pub const SCHEMA_VERSION: u32 = 1;

/// Which prompt suite an offset entry was measured on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OffsetPrompt {
    /// The three short gate prompts ([`PROMPTS`](super::gate::PROMPTS)), merged across prompts
    /// per phase.
    Short,
    /// The frozen 16K deep-context prompt ([`DEEP_DEPTH`](super::gate::DEEP_DEPTH) +
    /// [`DEEP_TAIL`](super::gate::DEEP_TAIL) / 2 + 1 tokens, scored on its
    /// [`DEEP_TAIL`](super::gate::DEEP_TAIL) prefill tail and
    /// [`N_DECODE`](super::gate::N_DECODE) decode steps).
    Deep16k,
}

impl OffsetPrompt {
    /// Stable TOML name.
    pub const fn name(self) -> &'static str {
        match self {
            OffsetPrompt::Short => "short",
            OffsetPrompt::Deep16k => "deep-16k",
        }
    }

    /// Parse from [`Self::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "short" => Some(OffsetPrompt::Short),
            "deep-16k" => Some(OffsetPrompt::Deep16k),
            _ => None,
        }
    }

    /// The phases expected to carry scored positions for this prompt kind and `batched_prefill`.
    pub fn expected_phases(self, batched_prefill: bool) -> &'static [OffsetPhase] {
        match (self, batched_prefill) {
            (_, false) => &[OffsetPhase::Decode],
            (OffsetPrompt::Short, true) => &[
                OffsetPhase::First,
                OffsetPhase::Prefill,
                OffsetPhase::Decode,
            ],
            (OffsetPrompt::Deep16k, true) => &[OffsetPhase::Prefill, OffsetPhase::Decode],
        }
    }
}

impl std::fmt::Display for OffsetPrompt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Which position band an offset entry aggregates over.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OffsetPhase {
    /// Positions `0..FIRST_ROWS`, where activation outliers peak.
    First,
    /// Batched prefill positions from `FIRST_ROWS` onward (or the deep tail).
    Prefill,
    /// Teacher-forced per-token decode positions.
    Decode,
}

impl OffsetPhase {
    /// Every phase, in canonical order.
    pub const ALL: [OffsetPhase; 3] = [
        OffsetPhase::First,
        OffsetPhase::Prefill,
        OffsetPhase::Decode,
    ];

    /// Stable TOML name.
    pub const fn name(self) -> &'static str {
        match self {
            OffsetPhase::First => "first",
            OffsetPhase::Prefill => "prefill",
            OffsetPhase::Decode => "decode",
        }
    }

    /// Parse from [`Self::name`].
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "first" => Some(OffsetPhase::First),
            "prefill" => Some(OffsetPhase::Prefill),
            "decode" => Some(OffsetPhase::Decode),
            _ => None,
        }
    }
}

impl std::fmt::Display for OffsetPhase {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Recorded specification and digest of one [`DataTypeProfile`] in `[inputs]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileInput {
    pub name: String,
    pub fingerprint: String,
    pub spec: Vec<String>,
}

/// Recorded identity and coverage of one model in `[inputs]`. Never records local host paths.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInput {
    pub name: String,
    pub prompts: Vec<OffsetPrompt>,
    pub batched_prefill: bool,
    pub architecture: Option<String>,
    pub model_name: Option<String>,
    pub quantized: bool,
    pub tensors: usize,
    pub tensor_bytes: u64,
}

impl ModelInput {
    /// Build a [`ModelInput`] from a loaded [`Case`]'s [`FileIdentity`].
    pub fn of(name: &str, prompts: Vec<OffsetPrompt>, case: &Case) -> Self {
        let id = FileIdentity::of(&case.model);
        let mut prompts = prompts;
        prompts.sort();
        prompts.dedup();
        ModelInput {
            name: name.to_string(),
            prompts,
            batched_prefill: case.batched_prefill,
            architecture: id.architecture,
            model_name: id.name,
            quantized: id.quantized,
            tensors: id.tensors,
            tensor_bytes: id.tensor_bytes,
        }
    }
}

/// All live inputs recorded in `[inputs]` so staleness is caught deterministically.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReportInputs {
    pub schema_version: u32,
    pub first_rows: usize,
    pub n_decode: usize,
    pub deep_depth: usize,
    pub deep_tail: usize,
    pub prompts_digest: String,
    pub profiles: Vec<ProfileInput>,
    pub models: Vec<ModelInput>,
}

/// One measured offset row in `offsets.toml`: `(model, prompt, profile, phase)`.
#[derive(Clone, Debug, PartialEq)]
pub struct OffsetEntry {
    pub model: String,
    pub prompt: OffsetPrompt,
    pub profile: DataTypeProfile,
    pub phase: OffsetPhase,
    /// Number of positions aggregated in this entry.
    pub positions: usize,
    /// Worst `KL(f32_ref || emulated)` across positions in this phase.
    pub kl_max: f64,
    /// Mean `KL(f32_ref || emulated)` across positions in this phase.
    pub kl_mean: f64,
    /// Scored non-near-tie positions where top-1 agreed with the f32 reference.
    pub top1_agree: usize,
    /// Positions whose f32 reference top-2 margin cleared `near_tie_margin`.
    pub top1_scored: usize,
    /// Fixed near-tie exemption (in nats) used when counting `top1_agree` / `top1_scored`.
    pub near_tie_margin: f64,
    /// Largest reference top-2 margin (in nats) at which top-1 disagreed, counted or not.
    pub widest_miss: f64,
    /// MoE only (attached to the `decode` phase, covering the whole forced run): routing flips
    /// past `route_near_tie_share / n_experts`.
    pub route_flips: Option<usize>,
    /// MoE only: `(position, layer)` routing calls clearing `route_near_tie_share / n_experts`.
    pub route_scored: Option<usize>,
    /// MoE only: routing near-tie threshold in multiples of the uniform share `1 / n_experts`.
    pub route_near_tie_share: Option<f64>,
}

impl OffsetEntry {
    fn sort_key(&self) -> (&str, OffsetPrompt, DataTypeProfile, OffsetPhase) {
        (&self.model, self.prompt, self.profile, self.phase)
    }
}

/// The complete generated offset report: recorded inputs + sorted measurement rows.
#[derive(Clone, Debug, PartialEq)]
pub struct OffsetReport {
    pub inputs: ReportInputs,
    pub entries: Vec<OffsetEntry>,
}

fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_cover_every_profile_and_phase_uniquely() {
        let mut seen = BTreeSet::new();
        for row in BUDGETS {
            assert!(
                seen.insert((row.profile, row.phase)),
                "duplicate budget for ({}, {})",
                row.profile,
                row.phase
            );
            assert!(row.kl_max.is_finite() && row.kl_max >= 0.0);
            assert!(row.kl_mean.is_finite() && row.kl_mean >= 0.0);
            assert!(row.kl_mean <= row.kl_max);
            assert!(row.near_tie.is_finite() && row.near_tie >= 0.0);
            assert!(row.route_near_tie_share.is_finite() && row.route_near_tie_share >= 0.0);
        }
        assert_eq!(
            seen.len(),
            DataTypeProfile::ALL.len() * OffsetPhase::ALL.len()
        );
        for profile in DataTypeProfile::ALL {
            for phase in OffsetPhase::ALL {
                let row = budget(profile, phase);
                if profile == DataTypeProfile::F32 {
                    assert_eq!(
                        (
                            row.kl_max,
                            row.kl_mean,
                            row.near_tie,
                            row.route_near_tie_share
                        ),
                        (0.0, 0.0, 0.0, 0.0)
                    );
                }
            }
        }
    }
}
