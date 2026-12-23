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
//! `kl_max`, `kl_mean` (split at [`FIRST_ROWS`] into `first`, `prefill`, `decode`), top-1
//! agreement past a fixed per-profile near-tie exemption, and MoE routing flips past a fixed
//! multiple of the uniform expert share (`1 / n_experts`). Logit deviation, top-k cosine, and
//! rank are intentionally not budgeted here.

use super::gate::{
    score_routing, Case, Event, FileIdentity, Log, Reference, DEEP_DEPTH, DEEP_TAIL,
    DEEP_TEXT_SHA256, N_DECODE, PROMPTS,
};
use super::metrics::{RouteScore, RunScore};
use super::oracle::{Emulated, Query, RefCache};
use super::table::{FIRST_ROWS, MIN_TOP1_SCORED};
use crate::seam::ForcedLogits;
use anyhow::{anyhow, ensure, Context, Result};
pub use infr_cpu::emulation::DataTypeProfile;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

mod toml;

/// Checked-in generated offset report (`crates/infr-llama/src/tolerance/offsets.toml`).
pub const CHECKED_IN_OFFSETS_TOML: &str = include_str!("offsets.toml");

/// Current schema version of `offsets.toml`.
pub const SCHEMA_VERSION: u32 = 1;

/// Which prompt suite an offset entry was measured on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum OffsetPrompt {
    /// The three short gate prompts ([`PROMPTS`]), merged across prompts per phase.
    Short,
    /// The frozen 16K deep-context prompt ([`DEEP_DEPTH`] + [`DEEP_TAIL`] / 2 + 1 tokens,
    /// scored on its [`DEEP_TAIL`] prefill tail and [`N_DECODE`] decode steps).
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

/// Depth-invariant accuracy budget for one `(DataTypeProfile, OffsetPhase)` pair, anchored on the
/// f32 CPU reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetBudget {
    pub profile: DataTypeProfile,
    pub phase: OffsetPhase,
    /// Maximum allowed `KL(f32_ref || emulated)` at any position in this phase.
    pub kl_max: f64,
    /// Maximum allowed mean KL across scored positions in this phase.
    pub kl_mean: f64,
    /// Fixed near-tie exemption (reference top-2 logit margin, in nats) above which top-1 must
    /// agree at every scored position (`top1_agree == top1_scored`).
    pub near_tie: f64,
    /// Fixed MoE routing near-tie threshold, in multiples of the uniform expert share
    /// (`1 / n_experts`), above which zero routing flips are allowed.
    pub route_near_tie_share: f64,
}

const fn b(
    profile: DataTypeProfile,
    phase: OffsetPhase,
    kl_max: f64,
    kl_mean: f64,
    near_tie: f64,
    route_near_tie_share: f64,
) -> OffsetBudget {
    OffsetBudget {
        profile,
        phase,
        kl_max,
        kl_mean,
        near_tie,
        route_near_tie_share,
    }
}

use DataTypeProfile::{Bf16Operand, F16Operand, Int8, Kv8, F32};
use OffsetPhase::{Decode, First, Prefill};

/// Per-data-type, depth-invariant offset budgets (one row per `(DataTypeProfile, OffsetPhase)`).
///
/// The same budget applies to both short prompts (`PROMPTS`) and 16K deep prompts (`DEEP_DEPTH`).
/// Budgets are anchored on the f32 CPU reference:
/// - `f32`: exact `0.0` anchor across every metric and phase.
/// - `f16-operand`: cooperative-matrix float tier (f16 GEMM operands + f16 attention Q/P);
///   tighter than `bf16-operand` (10-bit vs 7-bit mantissa) and `int8`.
/// - `bf16-operand`: bfloat16 GEMM operands + f16 attention Q; looser than `f16-operand` because
///   bf16 carries 3 fewer mantissa bits.
/// - `int8`: 32-element block plain int8 activations (`Q8_PLAIN`) + f16 attention Q; `first`
///   positions carry the largest activation outliers and take a wider budget than `prefill` and
///   `decode`.
/// - `kv8`: `q8_0` KV cache quantized from f16-rounded K/V over f32 compute.
pub const BUDGETS: &[OffsetBudget] = &[
    // f32: reference sanity anchor — must be exact zero.
    b(F32, First, 0.0, 0.0, 0.0, 0.0),
    b(F32, Prefill, 0.0, 0.0, 0.0, 0.0),
    b(F32, Decode, 0.0, 0.0, 0.0, 0.0),
    // f16-operand: cooperative-matrix float tier (worst measured short: gemma-3-1b
    // kl_max 6.50e-3, kl_mean 1.75e-4, Qwen3-0.6B widest_miss 0.009 nats).
    b(F16Operand, First, 2.5e-3, 5.0e-4, 0.25, 0.25),
    b(F16Operand, Prefill, 1.5e-2, 5.0e-4, 0.25, 0.25),
    b(F16Operand, Decode, 1.5e-2, 5.0e-4, 0.25, 0.25),
    // bf16-operand: bfloat16 operand tier (worst measured short: gemma-3-1b
    // kl_max 1.23e-1, kl_mean 6.15e-3, widest_miss 0.441 nats).
    b(Bf16Operand, First, 5.0e-2, 1.5e-2, 1.00, 0.50),
    b(Bf16Operand, Prefill, 3.0e-1, 2.0e-2, 1.00, 0.50),
    b(Bf16Operand, Decode, 3.0e-1, 2.0e-2, 1.00, 0.50),
    // int8: 32-element block plain int8 activations (worst measured short: gemma-3-1b
    // kl_max 7.53e-1, kl_mean 7.12e-2, widest_miss 2.026 nats).
    b(Int8, First, 1.5, 2.5e-1, 2.50, 0.50),
    b(Int8, Prefill, 1.5, 1.5e-1, 2.50, 0.50),
    b(Int8, Decode, 1.0, 1.0e-1, 2.50, 0.50),
    // kv8: q8_0 KV cache quantized from f16 K/V over f32 compute (worst measured short:
    // Qwen3-1.7B prefill kl_max 1.14e0, gemma-3-1b decode kl_mean 3.52e-2,
    // Qwen3-0.6B widest_miss 1.627 nats).
    b(Kv8, First, 1.5e-1, 5.0e-2, 2.50, 0.25),
    b(Kv8, Prefill, 2.5, 1.0e-1, 2.50, 0.25),
    b(Kv8, Decode, 2.0, 1.0e-1, 2.50, 0.25),
];

/// Look up the live [`OffsetBudget`] for `(profile, phase)`.
///
/// # Panics
///
/// Panics if [`BUDGETS`] is missing `(profile, phase)` (held by unit tests).
pub fn budget(profile: DataTypeProfile, phase: OffsetPhase) -> &'static OffsetBudget {
    BUDGETS
        .iter()
        .find(|row| row.profile == profile && row.phase == phase)
        .unwrap_or_else(|| panic!("no offset budget for ({profile}, {phase})"))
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

// ─── deterministic input digests ────────────────────────────────────────────────────────────

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn hash_field(h: &mut Sha256, tag: &str, bytes: &[u8]) {
    for part in [tag.as_bytes(), bytes] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
}

/// Deterministic SHA-256 hex digest of the live prompt constants (`PROMPTS`, `DEEP_TEXT_SHA256`,
/// `FIRST_ROWS`, `N_DECODE`, `DEEP_DEPTH`, `DEEP_TAIL`) and per-profile near-tie exemptions.
///
/// Any edit to a prompt, the deep context fixture, the row/step counts, or a near-tie margin
/// changes this digest and trips [`OffsetReport::verify_inputs`].
pub fn prompts_digest() -> String {
    let mut h = Sha256::new();
    hash_field(&mut h, "schema_version", &SCHEMA_VERSION.to_le_bytes());
    hash_field(&mut h, "first_rows", &(FIRST_ROWS as u64).to_le_bytes());
    hash_field(&mut h, "n_decode", &(N_DECODE as u64).to_le_bytes());
    hash_field(&mut h, "deep_depth", &(DEEP_DEPTH as u64).to_le_bytes());
    hash_field(&mut h, "deep_tail", &(DEEP_TAIL as u64).to_le_bytes());
    hash_field(&mut h, "deep_text_sha256", DEEP_TEXT_SHA256.as_bytes());
    hash_field(
        &mut h,
        "prompt_count",
        &(PROMPTS.len() as u64).to_le_bytes(),
    );
    for (i, p) in PROMPTS.iter().enumerate() {
        hash_field(&mut h, &format!("prompt_{i}"), p.as_bytes());
    }
    for profile in DataTypeProfile::ALL {
        for phase in OffsetPhase::ALL {
            let row = budget(profile, phase);
            hash_field(
                &mut h,
                &format!("near_tie/{}/{}", profile.name(), phase.name()),
                &normalize_zero(row.near_tie).to_bits().to_le_bytes(),
            );
            hash_field(
                &mut h,
                &format!("route_share/{}/{}", profile.name(), phase.name()),
                &normalize_zero(row.route_near_tie_share)
                    .to_bits()
                    .to_le_bytes(),
            );
        }
    }
    hex(&h.finalize())
}

/// Deterministic SHA-256 hex digest of `profile`'s canonical emulation and KV specification.
pub fn profile_fingerprint(profile: DataTypeProfile) -> String {
    let mut h = Sha256::new();
    hash_field(&mut h, "profile_name", profile.name().as_bytes());
    hash_field(
        &mut h,
        "profile_spec",
        profile.spec_fingerprint().as_bytes(),
    );
    hex(&h.finalize())
}

/// Live [`ProfileInput`] table for every profile in [`DataTypeProfile::ALL`].
pub fn live_profile_inputs() -> Vec<ProfileInput> {
    DataTypeProfile::ALL
        .into_iter()
        .map(|p| ProfileInput {
            name: p.name().to_string(),
            fingerprint: profile_fingerprint(p),
            spec: p.spec_lines(),
        })
        .collect()
}

/// Build the live [`ReportInputs`] header for `models` (sorted by model name).
pub fn live_inputs(mut models: Vec<ModelInput>) -> ReportInputs {
    models.sort_by(|a, b| a.name.cmp(&b.name));
    ReportInputs {
        schema_version: SCHEMA_VERSION,
        first_rows: FIRST_ROWS,
        n_decode: N_DECODE,
        deep_depth: DEEP_DEPTH,
        deep_tail: DEEP_TAIL,
        prompts_digest: prompts_digest(),
        profiles: live_profile_inputs(),
        models,
    }
}

// ─── measurement & report generation ────────────────────────────────────────────────────────

/// Score `test` against `reference` with independent near-tie thresholds for `first`, `prefill`,
/// and `decode`.
fn score_phases(
    reference: &ForcedLogits,
    test: &ForcedLogits,
    near_first: f64,
    near_prefill: f64,
    near_decode: f64,
) -> Result<(RunScore, RunScore, RunScore)> {
    let v = reference.vocab;
    let decode_pos =
        |run: &ForcedLogits| run.positions.get(run.prefill_rows..).map(<[usize]>::to_vec);
    ensure!(
        decode_pos(test).is_some() && decode_pos(test) == decode_pos(reference),
        "the two runs' decode positions differ"
    );
    let whole = |run: &ForcedLogits| run.logits.len() == run.positions.len() * v;
    ensure!(
        test.vocab == v && whole(test) && whole(reference),
        "the two runs' logit rows are of different shapes"
    );
    let mut first = RunScore::new(near_first);
    let mut prefill = RunScore::new(near_prefill);
    let mut decode = RunScore::new(near_decode);
    for (r, &pos) in test.positions.iter().enumerate() {
        let k = reference
            .positions
            .iter()
            .position(|&q| q == pos)
            .ok_or_else(|| anyhow!("the reference has no row at position {pos}"))?;
        let slot = if pos < FIRST_ROWS {
            &mut first
        } else if r < test.prefill_rows {
            &mut prefill
        } else {
            &mut decode
        };
        slot.add_rows(
            &reference.logits[k * v..(k + 1) * v],
            &test.logits[r * v..(r + 1) * v],
            v,
            &[pos],
        )
        .map_err(|e| anyhow!("{e}"))?;
    }
    Ok((first, prefill, decode))
}

/// Build the f32 CPU reference of `case`, from `cache` when provided, and log the time it took.
fn timed_reference<'a>(
    model_name: &str,
    prompt_kind: OffsetPrompt,
    case: &'a Case,
    cache: Option<&'a RefCache>,
    log: Log,
) -> Result<Reference<'a>> {
    let t_ref = std::time::Instant::now();
    let reference = match cache {
        Some(c) => Reference::cached(case, c)?,
        None => Reference::new(case)?,
    };
    log(Event::Time {
        key: model_name,
        what: if prompt_kind == OffsetPrompt::Short {
            "short f32 reference"
        } else {
            "deep-16k f32 reference"
        },
        seconds: t_ref.elapsed().as_secs_f64(),
    });
    Ok(reference)
}

/// One profile's scores over every prompt of a case, merged per phase.
struct ProfileScores {
    first: RunScore,
    prefill: RunScore,
    decode: RunScore,
    /// `None` when no reference run carries expert selections.
    routing: Option<RouteScore>,
}

/// One `(model_name, prompt_kind)` case with its f32 reference, measured profile by profile.
struct CaseMeasurement<'a> {
    model_name: &'a str,
    prompt_kind: OffsetPrompt,
    reference: Reference<'a>,
}

impl CaseMeasurement<'_> {
    /// Run `profile` over every prompt along the reference and merge the scores.
    fn profile_scores(&self, profile: DataTypeProfile) -> Result<ProfileScores> {
        let &Self {
            model_name,
            prompt_kind,
            ref reference,
        } = self;
        let case = reference.case;
        let emu_table = Arc::new(profile.emulation());
        let b_first = budget(profile, OffsetPhase::First);
        let b_prefill = budget(profile, OffsetPhase::Prefill);
        let b_decode = budget(profile, OffsetPhase::Decode);
        let mut m_first = RunScore::new(b_first.near_tie);
        let mut m_prefill = RunScore::new(b_prefill.near_tie);
        let mut m_decode = RunScore::new(b_decode.near_tie);
        let mut m_routing: Option<RouteScore> = None;

        for (pi, (ids, r)) in case.prompts.iter().zip(&reference.runs).enumerate() {
            let emulated = Emulated {
                emulation: emu_table.clone(),
                shape: r.shape,
            };
            let q = Query::along(r, case.head(ids), r.routing.as_ref(), profile.kv_names());
            let got = reference
                .oracle()
                .run_emulated(&q, &emulated)
                .with_context(|| {
                    format!("{model_name} {prompt_kind} profile {profile} prompt {pi}")
                })?;
            ensure!(
                got.seq == r.seq,
                "{model_name} {prompt_kind} profile {profile} prompt {pi}: emulated run was not \
                 fed the reference's tokens"
            );
            ensure!(
                got.positions == r.positions,
                "{model_name} {prompt_kind} profile {profile} prompt {pi}: emulated run scored \
                 positions {:?} instead of reference {:?}",
                got.positions,
                r.positions
            );
            let (sf, sp, sd) = score_phases(
                r,
                &got,
                b_first.near_tie,
                b_prefill.near_tie,
                b_decode.near_tie,
            )
            .with_context(|| {
                format!("score {model_name} {prompt_kind} profile {profile} prompt {pi}")
            })?;
            m_first.merge(&sf);
            m_prefill.merge(&sp);
            m_decode.merge(&sd);

            if let Some(ref_routing) = &r.routing {
                ensure!(
                    ref_routing.n_expert > 0,
                    "{model_name}: routing reported 0 experts"
                );
                let near_route = b_decode.route_near_tie_share / ref_routing.n_expert as f64;
                let rs = score_routing(r, &got, near_route)
                    .map_err(|e| anyhow!("{model_name} {prompt_kind} {profile} routing: {e}"))?
                    .ok_or_else(|| {
                        anyhow!(
                            "{model_name} {prompt_kind} {profile}: emulated run dropped routing"
                        )
                    })?;
                match &mut m_routing {
                    Some(acc) => acc.merge(&rs),
                    slot => *slot = Some(rs),
                }
            }
        }
        Ok(ProfileScores {
            first: m_first,
            prefill: m_prefill,
            decode: m_decode,
            routing: m_routing,
        })
    }

    /// The report row of one phase's merged `score`; `routing` lands on the decode row only.
    fn offset_entry(
        &self,
        profile: DataTypeProfile,
        phase: OffsetPhase,
        score: &RunScore,
        routing: Option<&RouteScore>,
    ) -> OffsetEntry {
        let bud = budget(profile, phase);
        let (route_flips, route_scored, route_near_tie_share) = if phase == OffsetPhase::Decode {
            match routing {
                Some(rs) => (
                    Some(rs.misses.len()),
                    Some(rs.scored),
                    Some(normalize_zero(bud.route_near_tie_share)),
                ),
                None => (None, None, None),
            }
        } else {
            (None, None, None)
        };
        OffsetEntry {
            model: self.model_name.to_string(),
            prompt: self.prompt_kind,
            profile,
            phase,
            positions: score.positions,
            kl_max: normalize_zero(score.kl.worst.value),
            kl_mean: normalize_zero(score.kl.mean()),
            top1_agree: score.top1_scored - score.top1_misses.len(),
            top1_scored: score.top1_scored,
            near_tie_margin: normalize_zero(bud.near_tie),
            widest_miss: normalize_zero(score.widest_miss),
            route_flips,
            route_scored,
            route_near_tie_share,
        }
    }
}

/// Log the values of one measured entry.
fn log_entry(entry: &OffsetEntry, log: Log) {
    let &OffsetEntry {
        model: ref model_name,
        prompt: prompt_kind,
        profile,
        phase,
        ..
    } = entry;
    log(Event::Values(&format!(
        "offset {model_name} {prompt_kind} {profile} {phase}: \
         pos={} kl_max={:.4e} kl_mean={:.4e} top1={}/{} (near_tie={:.2}, widest_miss={:.3}){}\n",
        entry.positions,
        entry.kl_max,
        entry.kl_mean,
        entry.top1_agree,
        entry.top1_scored,
        entry.near_tie_margin,
        entry.widest_miss,
        match (entry.route_flips, entry.route_scored) {
            (Some(f), Some(s)) => format!(" route_flips={f}/{s}"),
            _ => String::new(),
        },
    )));
}

/// Measure every [`DataTypeProfile`] on one `(model_name, prompt_kind, case)` against its f32 CPU
/// reference, using `cache` when provided.
pub fn measure_case(
    model_name: &str,
    prompt_kind: OffsetPrompt,
    case: &Case,
    cache: Option<&RefCache>,
    log: Log,
) -> Result<(ModelInput, Vec<OffsetEntry>)> {
    let reference = timed_reference(model_name, prompt_kind, case, cache, &mut *log)?;
    let expected = prompt_kind.expected_phases(case.batched_prefill);
    let mut entries = Vec::with_capacity(DataTypeProfile::ALL.len() * expected.len());
    let measurement = CaseMeasurement {
        model_name,
        prompt_kind,
        reference,
    };
    for profile in DataTypeProfile::ALL {
        let t_prof = std::time::Instant::now();
        let scores = measurement.profile_scores(profile)?;

        let phase_scores = [
            (OffsetPhase::First, &scores.first),
            (OffsetPhase::Prefill, &scores.prefill),
            (OffsetPhase::Decode, &scores.decode),
        ];
        for (phase, score) in phase_scores {
            let present = score.positions > 0;
            let want = expected.contains(&phase);
            ensure!(
                present == want,
                "{model_name} {prompt_kind} {profile} {phase}: expected positions={want}, got {}",
                score.positions
            );
            if !present {
                continue;
            }
            let entry = measurement.offset_entry(profile, phase, score, scores.routing.as_ref());
            log_entry(&entry, &mut *log);
            entries.push(entry);
        }
        log(Event::Time {
            key: model_name,
            what: profile.name(),
            seconds: t_prof.elapsed().as_secs_f64(),
        });
    }
    let model_input = ModelInput::of(model_name, vec![prompt_kind], case);
    Ok((model_input, entries))
}

/// Measure all `(model_name, prompt_kind, case)` triples and assemble a deterministically sorted
/// [`OffsetReport`]. A model appearing under both [`OffsetPrompt::Short`] and
/// [`OffsetPrompt::Deep16k`] is merged into one [`ModelInput`] entry after verifying its
/// [`FileIdentity`] matches across both cases.
pub fn build_report(
    cases: &[(&str, OffsetPrompt, &Case)],
    cache: Option<&RefCache>,
    log: Log,
) -> Result<OffsetReport> {
    ensure!(
        !cases.is_empty(),
        "offset report requires at least one case"
    );
    let mut models: BTreeMap<String, ModelInput> = BTreeMap::new();
    let mut entries: Vec<OffsetEntry> = Vec::new();
    for &(name, prompt_kind, case) in cases {
        let (mi, mut rows) = measure_case(name, prompt_kind, case, cache, &mut *log)?;
        match models.get_mut(&mi.name) {
            Some(existing) => {
                ensure!(
                    !existing.prompts.contains(&prompt_kind),
                    "duplicate ({}, {prompt_kind}) case",
                    mi.name
                );
                ensure!(
                    (
                        existing.batched_prefill,
                        &existing.architecture,
                        &existing.model_name,
                        existing.quantized,
                        existing.tensors,
                        existing.tensor_bytes,
                    ) == (
                        mi.batched_prefill,
                        &mi.architecture,
                        &mi.model_name,
                        mi.quantized,
                        mi.tensors,
                        mi.tensor_bytes,
                    ),
                    "model `{}` file identity differed between prompt suites",
                    mi.name
                );
                existing.prompts.push(prompt_kind);
                existing.prompts.sort();
            }
            None => {
                models.insert(mi.name.clone(), mi);
            }
        }
        entries.append(&mut rows);
    }
    entries.sort_by(|a, b| a.sort_key().cmp(&b.sort_key()));
    Ok(OffsetReport {
        inputs: live_inputs(models.into_values().collect()),
        entries,
    })
}

// ─── verification: inputs & budgets ─────────────────────────────────────────────────────────

impl OffsetReport {
    /// Parse [`CHECKED_IN_OFFSETS_TOML`].
    pub fn checked_in() -> Result<Self> {
        Self::from_toml(CHECKED_IN_OFFSETS_TOML)
            .context("parse checked-in tolerance offset report (offsets.toml)")
    }

    /// Check that `[inputs]` and the `(model, prompt, profile, phase)` matrix match the live code
    /// exactly. Returns a list of mismatches (empty when fresh and complete).
    pub fn verify_inputs(&self) -> Vec<String> {
        let mut errs = Vec::new();
        let inp = &self.inputs;
        if inp.schema_version != SCHEMA_VERSION {
            errs.push(format!(
                "schema_version is {}, expected {SCHEMA_VERSION}",
                inp.schema_version
            ));
        }
        if inp.first_rows != FIRST_ROWS {
            errs.push(format!(
                "first_rows is {}, live FIRST_ROWS is {FIRST_ROWS}",
                inp.first_rows
            ));
        }
        if inp.n_decode != N_DECODE {
            errs.push(format!(
                "n_decode is {}, live N_DECODE is {N_DECODE}",
                inp.n_decode
            ));
        }
        if inp.deep_depth != DEEP_DEPTH {
            errs.push(format!(
                "deep_depth is {}, live DEEP_DEPTH is {DEEP_DEPTH}",
                inp.deep_depth
            ));
        }
        if inp.deep_tail != DEEP_TAIL {
            errs.push(format!(
                "deep_tail is {}, live DEEP_TAIL is {DEEP_TAIL}",
                inp.deep_tail
            ));
        }
        let want_digest = prompts_digest();
        if inp.prompts_digest != want_digest {
            errs.push(format!(
                "prompts_digest is {}, live digest is {want_digest} (prompts, deep fixture, or \
                 near-tie margins changed; regenerate offsets.toml)",
                inp.prompts_digest
            ));
        }
        let want_profiles = live_profile_inputs();
        if inp.profiles.len() != want_profiles.len() {
            errs.push(format!(
                "recorded {} profiles, live code defines {}",
                inp.profiles.len(),
                want_profiles.len()
            ));
        } else {
            for (got, want) in inp.profiles.iter().zip(&want_profiles) {
                if got.name != want.name {
                    errs.push(format!(
                        "profile order/name mismatch: recorded {:?}, live {:?}",
                        got.name, want.name
                    ));
                }
                if got.fingerprint != want.fingerprint {
                    errs.push(format!(
                        "profile `{}` fingerprint mismatch: recorded {}, live {}",
                        want.name, got.fingerprint, want.fingerprint
                    ));
                }
                if got.spec != want.spec {
                    errs.push(format!(
                        "profile `{}` spec mismatch:\n  recorded: {:?}\n  live:     {:?}",
                        want.name, got.spec, want.spec
                    ));
                }
            }
        }
        if inp.models.is_empty() {
            errs.push("inputs.model is empty".to_string());
        }
        let mut seen_models = BTreeSet::new();
        for (i, m) in inp.models.iter().enumerate() {
            if !seen_models.insert(m.name.as_str()) {
                errs.push(format!("duplicate inputs.model entry for `{}`", m.name));
            }
            if i > 0 && inp.models[i - 1].name > m.name {
                errs.push(format!(
                    "inputs.model is not sorted (`{}` after `{}`)",
                    m.name,
                    inp.models[i - 1].name
                ));
            }
            if m.prompts.is_empty() {
                errs.push(format!("inputs.model `{}` lists no prompt suites", m.name));
            }
            let mut seen_p = BTreeSet::new();
            for (pi, &p) in m.prompts.iter().enumerate() {
                if !seen_p.insert(p) {
                    errs.push(format!(
                        "inputs.model `{}` lists prompt `{p}` twice",
                        m.name
                    ));
                }
                if pi > 0 && m.prompts[pi - 1] > p {
                    errs.push(format!("inputs.model `{}` prompts are not sorted", m.name));
                }
            }
        }

        // Expected complete `(model, prompt, profile, phase)` matrix.
        let mut expected_keys = BTreeSet::new();
        for m in &inp.models {
            for &prompt in &m.prompts {
                for profile in DataTypeProfile::ALL {
                    for &phase in prompt.expected_phases(m.batched_prefill) {
                        expected_keys.insert((m.name.clone(), prompt, profile, phase));
                    }
                }
            }
        }
        let mut got_keys = BTreeSet::new();
        for (i, e) in self.entries.iter().enumerate() {
            if i > 0 && self.entries[i - 1].sort_key() > e.sort_key() {
                errs.push(format!(
                    "entries are not sorted canonically at index {i} ({} {} {} {})",
                    e.model, e.prompt, e.profile, e.phase
                ));
            }
            let key = (e.model.clone(), e.prompt, e.profile, e.phase);
            if !got_keys.insert(key.clone()) {
                errs.push(format!(
                    "duplicate entry for ({}, {}, {}, {})",
                    key.0, key.1, key.2, key.3
                ));
            }
            if !expected_keys.contains(&key) {
                errs.push(format!(
                    "unexpected entry ({}, {}, {}, {}) not declared in inputs.model",
                    key.0, key.1, key.2, key.3
                ));
            }
        }
        for missing in expected_keys.difference(&got_keys) {
            errs.push(format!(
                "missing entry for ({}, {}, {}, {})",
                missing.0, missing.1, missing.2, missing.3
            ));
        }
        errs
    }

    /// Check every [`OffsetEntry`] against the live depth-invariant per-data-type [`BUDGETS`].
    /// Returns a list of budget violations (empty when every entry passes).
    pub fn verify_budgets(&self) -> Vec<String> {
        let mut errs = Vec::new();
        for e in &self.entries {
            let label = format!("{} {} {} {}", e.model, e.prompt, e.profile, e.phase);
            let bud = budget(e.profile, e.phase);
            if e.positions == 0 {
                errs.push(format!("{label}: positions is 0"));
            }
            if !e.kl_max.is_finite() || e.kl_max < 0.0 || e.kl_max > bud.kl_max {
                errs.push(format!(
                    "{label}: kl_max {:.4e} exceeds budget {:.4e}",
                    e.kl_max, bud.kl_max
                ));
            }
            if !e.kl_mean.is_finite() || e.kl_mean < 0.0 || e.kl_mean > bud.kl_mean {
                errs.push(format!(
                    "{label}: kl_mean {:.4e} exceeds budget {:.4e}",
                    e.kl_mean, bud.kl_mean
                ));
            }
            if !e.near_tie_margin.is_finite() || e.near_tie_margin != bud.near_tie {
                errs.push(format!(
                    "{label}: near_tie_margin {} does not match live budget {}",
                    e.near_tie_margin, bud.near_tie
                ));
            }
            if !e.widest_miss.is_finite() || e.widest_miss < 0.0 {
                errs.push(format!("{label}: invalid widest_miss {}", e.widest_miss));
            }
            if e.top1_scored > e.positions {
                errs.push(format!(
                    "{label}: top1_scored ({}) exceeds positions ({})",
                    e.top1_scored, e.positions
                ));
            }
            if matches!(e.phase, OffsetPhase::Prefill | OffsetPhase::Decode)
                && e.top1_scored < MIN_TOP1_SCORED
            {
                errs.push(format!(
                    "{label}: only {} of {} positions clear the {:.3}-nat near-tie margin (at \
                     least {MIN_TOP1_SCORED} needed, or the top-1 check is vacuous)",
                    e.top1_scored, e.positions, e.near_tie_margin
                ));
            }
            if e.top1_agree > e.top1_scored {
                errs.push(format!(
                    "{label}: top1_agree ({}) exceeds top1_scored ({})",
                    e.top1_agree, e.top1_scored
                ));
            } else if e.top1_agree != e.top1_scored {
                errs.push(format!(
                    "{label}: top1 disagreement ({}/{} agree above {:.3}-nat near-tie; widest \
                     miss {:.3} nats)",
                    e.top1_agree, e.top1_scored, e.near_tie_margin, e.widest_miss
                ));
            } else if e.widest_miss.is_finite()
                && e.near_tie_margin.is_finite()
                && e.widest_miss > e.near_tie_margin
            {
                errs.push(format!(
                    "{label}: contradictory entry: top1_agree == top1_scored ({}) but widest_miss \
                     ({:.3} nats) exceeds near_tie_margin ({:.3} nats)",
                    e.top1_scored, e.widest_miss, e.near_tie_margin
                ));
            }
            if e.profile == DataTypeProfile::F32
                && (e.kl_max != 0.0 || e.kl_mean != 0.0 || e.widest_miss != 0.0)
            {
                errs.push(format!(
                    "{label}: f32 reference anchor must be exact 0.0 (got kl_max={:.4e}, \
                     kl_mean={:.4e}, widest_miss={:.4e})",
                    e.kl_max, e.kl_mean, e.widest_miss
                ));
            }
            match (e.route_flips, e.route_scored, e.route_near_tie_share) {
                (None, None, None) => {}
                (Some(flips), Some(scored), Some(share)) => {
                    if e.phase != OffsetPhase::Decode {
                        errs.push(format!(
                            "{label}: MoE routing fields are only allowed on decode entries"
                        ));
                    }
                    if !share.is_finite() || share != bud.route_near_tie_share {
                        errs.push(format!(
                            "{label}: route_near_tie_share {share} does not match live budget {}",
                            bud.route_near_tie_share
                        ));
                    }
                    if scored < MIN_TOP1_SCORED {
                        errs.push(format!(
                            "{label}: only {scored} MoE routing calls clear {share}x uniform share \
                             (at least {MIN_TOP1_SCORED} needed, or the routing check is vacuous)"
                        ));
                    }
                    if flips > scored {
                        errs.push(format!(
                            "{label}: route_flips ({flips}) exceeds route_scored ({scored})"
                        ));
                    } else if flips > 0 {
                        errs.push(format!(
                            "{label}: {flips} MoE routing flips out of {scored} scored calls \
                             above {share}x uniform share"
                        ));
                    }
                }
                _ => {
                    errs.push(format!(
                        "{label}: partial MoE routing fields (route_flips, route_scored, \
                         route_near_tie_share must all be set together)"
                    ));
                }
            }
        }
        errs
    }

    /// Run both [`Self::verify_inputs`] and [`Self::verify_budgets`].
    pub fn verify(&self) -> Vec<String> {
        let mut errs = self.verify_inputs();
        errs.extend(self.verify_budgets());
        errs
    }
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
