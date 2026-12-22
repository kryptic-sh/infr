//! The gate's evaluation: the CPU reference's greedy run on the gate's prompts, the same tokens
//! forced through another backend in each named configuration, the two scored row by row, and
//! every limit of the model's tolerance rows that a run crossed. On a switched device
//! ([`super::switch_over::SWITCHED_DEVICES`]) the shadow gate's bounds take the rows' place.
//!
//! This is the one evaluation: the `gpu_seam_tolerance_*` tests and `infr tune check` both call
//! [`evaluate_with`] (and [`super::greedy::greedy`]), so a model is held to its rows the same way
//! by the test suite and by the command. Nothing here prints: every measured value and timing
//! goes to the caller's [`Log`] as an [`Event`], and what was measured, what failed and what was
//! not exercised come back in an [`Evaluation`].

use super::greedy::{greedy, GreedyOutcome};
use super::known_defects::{KnownDefect, RunEnv, KNOWN_DEFECTS};
use super::offsets::OffsetPhase;
use super::oracle::{Emulated, Oracle, Query, RefCache};
use super::order_floor::OrderFloor;
use super::shadow::{self, ShadowClass, ShadowRunOutcome, ShadowVerdict};
use super::switch_over;
use super::table::{lookup_in, DEEP_TABLE};
use super::{
    lookup, Check, Entry, PathClass, RouteScore, RunScore, FIRST_ROWS, MIN_TOP1_SCORED, TABLE,
};
use crate::seam::{EmulationRefused, ForcedLogits, ForcedOn, PrefillHead, Routing};
use crate::{EngineConfig, SeamModel};
use anyhow::{anyhow, Context, Result};
use infr_core::config::tune::split_key;
use infr_core::precision::{MathClass, PrecisionReport};
use infr_cpu::emulation::{Emulation, Refusal, SumOrder};
use std::sync::Arc;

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
            Event::Values(lines) => f.write_str(lines),
            Event::Time { key, what, seconds } => write!(f, "time {key}: {what} {seconds:.1}s"),
        }
    }
}

/// Where an evaluation's [`Event`]s go: the tests print them, the command sends them to its
/// diagnostics by kind.
pub type Log<'a> = &'a mut dyn FnMut(Event<'_>);

/// The entry of `rows` (a case's table, [`Case::rows`]) for `table` and `class`, or the error a
/// caller-supplied pair with no row gets.
pub(super) fn entry(
    rows: &'static [Entry],
    table: &str,
    class: PathClass,
) -> Result<&'static Entry> {
    lookup_in(rows, table, class)
        .ok_or_else(|| anyhow!("the tolerance table has no {class:?} row for {table}"))
}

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
    /// The prompt the greedy check also generates from: a chat-templated one
    /// ([`super::greedy::chat_prompt`]), for a model with a chat template. `None` for the
    /// synthetic models, whose vocabulary spells nothing.
    pub chat_prompt: Option<Vec<u32>>,
    /// `Some(n)` for a deep case: each prompt is scored on its last `n` prefill rows
    /// ([`PrefillHead::From`]) and its decode rows, against the deep rows ([`DEEP_TABLE`]), and
    /// no greedy check runs. `None`: every prefill row, against [`TABLE`].
    pub tail: Option<usize>,
    /// Whether a deep case (`tail.is_some()`) also runs its emulated CPU reference and S7/S9
    /// shadow gate (`false` by default: each configuration's emulated runs cost as much as the
    /// deep reference itself). A switched device
    /// ([`switch_over::SWITCHED_DEVICES`]) makes them whatever this says. Ignored when `tail` is
    /// `None`.
    pub deep_emulate: bool,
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
            tail: None,
            deep_emulate: false,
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

/// The CPU reference's greedy run on `prompt`: `n` tokens, the logits at every position. Never
/// through the reference cache.
pub fn forced_reference(model: &SeamModel, prompt: &[u32], n: usize) -> Result<ForcedLogits> {
    Query::greedy(prompt, n)
        .compute(model)
        .context("cpu reference run")
}

/// `reference`'s tokens, and on a routed-expert model its expert selections, forced through
/// `on`, its engine configuration adjusted by `edit`.
pub fn forced(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    reference: &ForcedLogits,
) -> Result<ForcedLogits> {
    forced_with(model, on, edit, PrefillHead::All, reference)
}

/// [`forced`] scoring the prefill rows `head` names.
pub fn forced_with(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    head: PrefillHead,
    reference: &ForcedLogits,
) -> Result<ForcedLogits> {
    forced_along(model, on, edit, head, reference, reference.routing.as_ref())
}

/// [`forced_with`] along `reference`'s tokens and the expert selections `route` holds (`None`:
/// every router's own). An error when the run could not be made, or when it did not score the
/// reference's positions (a model or configuration that batches its prompt differently).
pub fn forced_along(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    head: PrefillHead,
    reference: &ForcedLogits,
    route: Option<&Routing>,
) -> Result<ForcedLogits> {
    let steps = reference.positions.len() - reference.prefill_rows;
    let p = reference.seq.len() - steps;
    let got = model
        .forced_logits(on, edit, &reference.seq[..p], steps, head, route, |s, _| {
            reference.seq[p + s]
        })
        .with_context(|| format!("forced run on {on:?}"))?;
    check_along(on, head, reference, got)
}

/// `got`, a run on `on` forced along `reference`'s tokens scoring the prefill rows `head` names,
/// or the error [`forced_along`] gives when it did not score the reference's positions.
fn check_along(
    on: ForcedOn,
    head: PrefillHead,
    reference: &ForcedLogits,
    got: ForcedLogits,
) -> Result<ForcedLogits> {
    // The two runs may be of models loaded apart (another configuration, a planted bug), so
    // these are answers about the caller's pair, not invariants.
    if !matches!(head, PrefillHead::All | PrefillHead::From(_)) {
        anyhow::ensure!(
            got.positions
                .iter()
                .all(|q| reference.positions.contains(q)),
            "{on:?} scored positions the reference has no row for"
        );
        return Ok(got);
    }
    anyhow::ensure!(
        got.seq == reference.seq,
        "{on:?} was not fed the reference's tokens"
    );
    anyhow::ensure!(
        got.positions == reference.positions,
        "{on:?} scored other positions than the reference ({:?} against {:?})",
        got.positions,
        reference.positions
    );
    Ok(got)
}

/// One comparison, split by where the rows came from: the first [`FIRST_ROWS`] positions (whose
/// hidden states carry a model's largest activations, and which every quantized path misses by
/// the most), the rest of the batched prefill's rows, and the decode steps' rows.
#[derive(Clone, Debug)]
pub struct Scored {
    pub first: RunScore,
    pub prefill: RunScore,
    pub decode: RunScore,
}

impl Scored {
    /// The three phases with their names, first rows first.
    pub fn phases(&self) -> [(&'static str, &RunScore); 3] {
        [
            ("first", &self.first),
            ("prefill", &self.prefill),
            ("decode", &self.decode),
        ]
    }
}

/// Score every row of `test` against the reference's row at the same position: the first rows at
/// the `near_first` near-tie margin, the rest at `near_steady`. `test` may score a subset of the
/// reference's prefill positions ([`PrefillHead::LastOfChunk`]); its decode rows are the
/// reference's. The error is a row that cannot be scored (a NaN or infinite logit, named with
/// its position), or a pair of runs that are not of the same positions.
pub fn try_score(
    reference: &ForcedLogits,
    test: &ForcedLogits,
    near_steady: f64,
    near_first: f64,
) -> Result<Scored, String> {
    try_score_phases(reference, test, near_first, near_steady, near_steady)
}

/// [`try_score`] with independent near-tie thresholds for `first`, `prefill`, and `decode`:
/// needed by the shadow gate (plan 23 S7), where a run's prefill and decode phases may compute in
/// different data types with different near-tie exemptions.
pub fn try_score_phases(
    reference: &ForcedLogits,
    test: &ForcedLogits,
    near_first: f64,
    near_prefill: f64,
    near_decode: f64,
) -> Result<Scored, String> {
    let v = reference.vocab;
    let decode = |run: &ForcedLogits| run.positions.get(run.prefill_rows..).map(<[usize]>::to_vec);
    if decode(test).is_none() || decode(test) != decode(reference) {
        return Err("the two runs' decode positions differ".to_string());
    }
    let whole = |run: &ForcedLogits| run.logits.len() == run.positions.len() * v;
    if test.vocab != v || !whole(test) || !whole(reference) {
        return Err("the two runs' logit rows are of different shapes".to_string());
    }
    let mut s = Scored {
        first: RunScore::new(near_first),
        prefill: RunScore::new(near_prefill),
        decode: RunScore::new(near_decode),
    };
    for (r, &pos) in test.positions.iter().enumerate() {
        let k = reference
            .positions
            .iter()
            .position(|&q| q == pos)
            .ok_or_else(|| format!("the reference has no row at position {pos}"))?;
        let phase = if pos < FIRST_ROWS {
            &mut s.first
        } else if r < test.prefill_rows {
            &mut s.prefill
        } else {
            &mut s.decode
        };
        phase.add_rows(
            &reference.logits[k * v..(k + 1) * v],
            &test.logits[r * v..(r + 1) * v],
            v,
            &[pos],
        )?;
    }
    Ok(s)
}

/// `test`'s own expert selections against `reference`'s at the near tie `near_tie`
/// ([`RouteScore`]); `None` for a model with no router-selected layer. An error when only one of
/// the two runs carries a routing, or the two cannot be compared.
pub fn score_routing(
    reference: &ForcedLogits,
    test: &ForcedLogits,
    near_tie: f64,
) -> Result<Option<RouteScore>, String> {
    match (&reference.routing, &test.routing) {
        (None, None) => Ok(None),
        (Some(want), Some(got)) => {
            let mut s = RouteScore::new(near_tie);
            s.add(want, got)?;
            Ok(Some(s))
        }
        _ => Err("one run of a pair read its routing back and the other did not".to_string()),
    }
}

/// Turn every int8-activation Vulkan kernel off: the int8 coopmat and dp4a K-quant prefill GEMMs,
/// the dp4a `mmq` GEMMs (the coopmat tier's and the non-coopmat tier's, which wave64 and devices
/// without coopmat take), the int8 multi-row and decode GEMVs: `i8_dot` gates every packed-int8
/// dot kernel, the dp4a K-quant GEMM with them (it runs only inside the non-coopmat tier's int8
/// arm); the rest name the tiers it does not. `mmv_mw.decode_int8` is pinned off unqualified, so
/// every format leaves the int8 decode set, whatever a table row sets for one.
pub fn vulkan_float(c: &mut EngineConfig) {
    let v = &mut c.kernels.vulkan;
    v.tune.pin("gemm_i8cm_kq.enabled", "false");
    v.tune.pin("mmv_mw.decode_int8", "false");
    v.mrow = false;
    v.i8_dot = false;
}

/// [`vulkan_float`] with the whole cooperative-matrix tier off as well (`kernels.vulkan.coopmat`,
/// what `INFR_NO_COOPMAT` sets): the prefill GEMMs then take f32 operands, on every device.
pub fn vulkan_float_nocoopmat(c: &mut EngineConfig) {
    vulkan_float(c);
    c.kernels.vulkan.coopmat = false;
}

/// A KV-format pair as a config edit — the `INFR_KV_TYPE_K`/`_V` pair, typed.
pub fn kv_types(c: &mut EngineConfig, k: &str, v: &str) {
    c.kv.type_k = infr_core::budget::parse_kv_dtype(k);
    c.kv.type_k_specified = true;
    c.kv.type_v = infr_core::budget::parse_kv_dtype(v);
    c.kv.type_v_specified = true;
}

/// A named Vulkan configuration of the gate.
#[derive(Clone, Copy)]
pub struct GpuConfig {
    pub name: &'static str,
    /// The edit it makes to the engine configuration the model under test was loaded with.
    pub edit: fn(&mut EngineConfig),
    /// The KV format (K, V) of the CPU reference it is scored against; `None`: the reference's
    /// own default.
    pub reference_kv: Option<(&'static str, &'static str)>,
}

const fn config(name: &'static str, edit: fn(&mut EngineConfig)) -> GpuConfig {
    GpuConfig {
        name,
        edit,
        reference_kv: None,
    }
}

const fn kv_config(
    name: &'static str,
    edit: fn(&mut EngineConfig),
    kv: (&'static str, &'static str),
) -> GpuConfig {
    GpuConfig {
        name,
        edit,
        reference_kv: Some(kv),
    }
}

/// Every configuration a gate run can name. Each is an edit on top of the engine configuration
/// the model was loaded with, so a tuning override in that configuration is in effect in every
/// one of them; a setting the edit itself writes is not ([`overridden`] says which).
pub const GPU_CONFIGS: &[GpuConfig] = &[
    config("gpu", |_| {}),
    config("gpu-ub32", |c| c.device.ubatch = Some(SMALL_UBATCH)),
    config("gpu-float", vulkan_float),
    config("gpu-float-ub32", |c| {
        vulkan_float(c);
        c.device.ubatch = Some(SMALL_UBATCH);
    }),
    config("gpu-float-static", |c| {
        vulkan_float(c);
        c.kernels.vulkan.no_replay = true;
    }),
    config("gpu-float-nocoopmat", vulkan_float_nocoopmat),
    config("gpu-float-nocoopmat-ub32", |c| {
        vulkan_float_nocoopmat(c);
        c.device.ubatch = Some(SMALL_UBATCH);
    }),
    config("gpu-float-nocoopmat-static", |c| {
        vulkan_float_nocoopmat(c);
        c.kernels.vulkan.no_replay = true;
    }),
    kv_config(
        "gpu-kv-q8",
        |c| kv_types(c, "q8_0", "q8_0"),
        ("q8_0", "q8_0"),
    ),
    kv_config(
        "gpu-kv-q4v",
        |c| kv_types(c, "f16", "q4_0"),
        ("f16", "q4_0"),
    ),
    kv_config(
        "gpu-kv-turbo3v",
        |c| kv_types(c, "f16", "turbo3"),
        ("f16", "turbo3"),
    ),
    kv_config(
        "gpu-kv-q8-float",
        |c| {
            kv_types(c, "q8_0", "q8_0");
            vulkan_float(c);
        },
        ("q8_0", "q8_0"),
    ),
];

/// The [`GPU_CONFIGS`] entry named `name`, or the error a run naming no configuration gets.
pub fn gpu_config(name: &str) -> Result<&'static GpuConfig> {
    GPU_CONFIGS
        .iter()
        .find(|c| c.name == name)
        .ok_or_else(|| anyhow!("no gate configuration is named {name:?}"))
}

/// A setting of the configuration under test that a gate configuration's edit wrote over.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Overridden {
    /// The setting's config path, as `--set` spells it.
    pub path: String,
    /// What the configuration under test had it at.
    pub set: String,
    /// What the run ran with.
    pub ran: String,
}

/// The settings of `user` that `config`'s edit wrote over: every config path whose value in
/// `user` is not the shipped default and is not what the run ran with. Read by walking every
/// path of the configuration before and after the edit, so it follows the edits as they change.
/// A setting given at its default value is not listed: nothing distinguishes it from one not
/// given. The tuning map is compared per key (`kernels.vulkan.tune.<key>`), so an edit that pins
/// one parameter overrides only a user setting of that parameter, not every other one.
pub fn overridden(config: &GpuConfig, user: &EngineConfig) -> Vec<Overridden> {
    let default = EngineConfig::default();
    let mut ran = user.clone();
    (config.edit)(&mut ran);
    let mut out: Vec<Overridden> = EngineConfig::all_paths()
        .into_iter()
        .filter(|path| path != TUNE_PATH)
        .filter_map(|path| {
            let set = user.get_path(&path)?;
            let after = ran.get_path(&path)?;
            (Some(&set) != default.get_path(&path).as_ref() && after != set).then_some(Overridden {
                path,
                set,
                ran: after,
            })
        })
        .collect();
    let (set_tune, ran_tune) = (&user.kernels.vulkan.tune, &ran.kernels.vulkan.tune);
    for slot in tune_slots(set_tune, ran_tune) {
        let Some(set) = set_tune.value_for(&slot).map(str::to_string) else {
            continue;
        };
        // The edit only adds entries, so the run always holds a value where the user did; were
        // it ever not to, the user's setting was still overridden.
        let after = ran_tune
            .value_for(&slot)
            .map_or_else(|| "(not set)".to_string(), str::to_string);
        if after != set {
            out.push(Overridden {
                path: format!("{TUNE_PATH}.{slot}"),
                set,
                ran: after,
            });
        }
    }
    out
}

/// The config path of the tuning map, which [`overridden`] compares slot by slot.
const TUNE_PATH: &str = "kernels.vulkan.tune";

/// The tuning slots [`overridden`] compares: every key the user set, and every qualified key the
/// edit set on a parameter the user set, which overrides the user's setting for that qualifier.
/// In first-set order.
fn tune_slots(user: &infr_core::config::TuneMap, ran: &infr_core::config::TuneMap) -> Vec<String> {
    let named: Vec<&str> = user.entries.iter().map(|e| split_key(&e.key).0).collect();
    let mut slots: Vec<String> = Vec::new();
    let qualified_by_edit = ran
        .entries
        .iter()
        .filter(|e| split_key(&e.key).1.is_some() && named.contains(&split_key(&e.key).0));
    for e in user.entries.iter().chain(qualified_by_edit) {
        if !slots.contains(&e.key) {
            slots.push(e.key.clone());
        }
    }
    slots
}

use PathClass::{Float, FloatNoCoopmat, Int8, KvQ8};

/// A quantized model: the production kernels at both prefill chunk heights, and the same with
/// every int8-activation kernel off, once more on the static per-token decode path.
const QUANT_RUNS: &[(&str, PathClass)] = &[
    ("gpu", Int8),
    ("gpu-ub32", Int8),
    ("gpu-float", Float),
    ("gpu-float-ub32", Float),
    ("gpu-float-static", Float),
];

/// The int8-free runs once more with the cooperative-matrix tier off, for a model whose Float row
/// cannot be tight on the f16 operands of the cooperative-matrix prefill GEMMs (gemma-3): the
/// prefill GEMMs then take f32 operands on every device, at both chunk heights and on the static
/// per-token decode path.
const NOCOOPMAT_RUNS: &[(&str, PathClass)] = &[
    ("gpu-float-nocoopmat", FloatNoCoopmat),
    ("gpu-float-nocoopmat-ub32", FloatNoCoopmat),
    ("gpu-float-nocoopmat-static", FloatNoCoopmat),
];

/// A float-weight model: the production kernels at both prefill chunk heights, and the static
/// per-token decode path.
const FLOAT_RUNS: &[(&str, PathClass)] = &[
    ("gpu", Float),
    ("gpu-ub32", Float),
    ("gpu-float-static", Float),
];

/// A routed-expert model with float expert banks: the production kernels on the replayed
/// per-token decode, and on the static one.
const MOE_RUNS: &[(&str, PathClass)] = &[("gpu", Float), ("gpu-float-static", Float)];

/// The runs the gate holds the model named `table` to, each a [`GPU_CONFIGS`] name with the
/// class whose row it is scored against; `None` for a model with no row. Read off the rows the
/// table has for the model, so that every row is scored by some run and no run lacks a row
/// (`every_row_is_scored_by_its_models_runs`):
///
/// - an Int8 row marks a quantized model: its shipped kernels are the int8-activation ones, held
///   to that row, and the same model with them off is held to its Float row;
/// - otherwise the shipped kernels are float ones, held to the Float row, on the two decode
///   paths only when the row is a routed-expert model's (which takes no batched prefill);
/// - a FloatNoCoopmat row adds the runs with the cooperative-matrix tier off, and a KvQ8 row the
///   int8-free run on the q8 KV cache.
pub fn runs_for(table: &str) -> Option<Vec<(&'static str, PathClass)>> {
    let float = lookup(table, Float)?;
    let mut runs = if lookup(table, Int8).is_some() {
        QUANT_RUNS.to_vec()
    } else if float.route_near_tie.is_some() {
        MOE_RUNS.to_vec()
    } else {
        FLOAT_RUNS.to_vec()
    };
    if lookup(table, FloatNoCoopmat).is_some() {
        runs.extend_from_slice(NOCOOPMAT_RUNS);
    }
    if lookup(table, KvQ8).is_some() {
        runs.push(("gpu-kv-q8-float", KvQ8));
    }
    Some(runs)
}

/// The classes that still run under an opt-in YaRN: float compute on a float KV cache. YaRN's
/// attention gain amplifies the error of the quantized paths (int8 activations in
/// [`PathClass::Int8`], the q8 KV cache in [`PathClass::KvQ8`]) past rows calibrated without it,
/// so running those would score a calibration mismatch, not a defect. A class added later is left
/// out until someone decides it belongs here. The classes that do run are gated against the
/// emulated CPU reference via plan 23 S7's data-type bounds ([`GateMode::Emulated`]).
const KEPT_UNDER_YARN: [PathClass; 2] = [Float, FloatNoCoopmat];

/// Which of a model's runs the gate makes under a rope.
#[derive(Clone, Debug, PartialEq)]
pub struct RopeRuns<'a> {
    /// The runs to make.
    pub runs: Vec<(&'a str, PathClass)>,
    /// The names of the runs left out, each to be reported as skipped.
    pub skipped: Vec<&'a str>,
}

/// The runs of `runs` the gate makes under `rope`. With the file's own rope every run stays and
/// is held to its rows (with S7 running in shadow beside them). Under an opt-in YaRN only the
/// classes of `KEPT_UNDER_YARN` stay, the rest are named in [`RopeRuns::skipped`], and the ones
/// that stay are gated against the emulated CPU reference ([`GateMode::Emulated`]).
pub fn runs_under_rope<'a>(
    runs: &[(&'a str, PathClass)],
    rope: &infr_core::config::RopeCfg,
) -> RopeRuns<'a> {
    if rope.scaling == infr_core::config::RopeScaling::File {
        return RopeRuns {
            runs: runs.to_vec(),
            skipped: Vec::new(),
        };
    }
    let (kept, left): (Vec<_>, Vec<_>) = runs.iter().partition(|r| KEPT_UNDER_YARN.contains(&r.1));
    RopeRuns {
        runs: kept,
        skipped: left.into_iter().map(|r| r.0).collect(),
    }
}

/// Whether the run named `run` got the KV context it asks for: `granted`, what
/// [`SeamModel::forced_ctx_vulkan`] reads, against `need`, [`crate::seam::forced_want_ctx`].
/// `Err` says which run, what it asks for and what it got. A deep case skips with it before
/// computing a reference rather than run a session that the device's room or the model's own
/// context limit shrank.
pub fn capacity_verdict(run: &str, granted: usize, need: usize) -> Result<(), String> {
    if granted < need {
        Err(format!(
            "the {run} run asks for a KV context of {need} tokens and its session on this device \
             holds {granted}"
        ))
    } else {
        Ok(())
    }
}

/// The runs of a deep case of the model named `table`, read off its [`DEEP_TABLE`] rows as
/// [`runs_for`] reads the short prompts' rows, but fewer: the attention and decode kernels at
/// depth are the same on the static and the replayed decode, and the same at either chunk height
/// of the int8 prefill, and every run at depth costs a long prefill.
///
/// - the Int8 and Float rows every deep model has: the shipped kernels (`gpu`), and the
///   int8-free ones at both chunk heights;
/// - a FloatNoCoopmat row adds the int8-free run with the cooperative-matrix tier off, and a KvQ8
///   row the int8-free run on the q8 KV cache.
///
/// `None` for a model without both an Int8 and a Float deep row: no float-weight model has deep
/// rows yet, and its runs are decided when one does.
pub fn deep_runs_for(table: &str) -> Option<Vec<(&'static str, PathClass)>> {
    let deep = |class| lookup_in(DEEP_TABLE, table, class);
    deep(Float)?;
    deep(Int8)?;
    let mut runs = vec![
        ("gpu", Int8),
        ("gpu-float", Float),
        ("gpu-float-ub32", Float),
    ];
    if deep(FloatNoCoopmat).is_some() {
        runs.push(("gpu-float-nocoopmat", FloatNoCoopmat));
    }
    if deep(KvQ8).is_some() {
        runs.push(("gpu-kv-q8-float", KvQ8));
    }
    Some(runs)
}

/// What a model file says of itself, beside the name its rows were found by.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileIdentity {
    /// `general.architecture`.
    pub architecture: Option<String>,
    /// `general.name`.
    pub name: Option<String>,
    /// Whether any tensor of the file is in a quantized format.
    pub quantized: bool,
    /// How many tensors the file holds, and their bytes.
    pub tensors: usize,
    pub tensor_bytes: u64,
}

impl FileIdentity {
    /// Read off a loaded model's file.
    pub fn of(model: &SeamModel) -> Self {
        use infr_core::WeightSource;
        let g = model.gguf();
        let text = |key: &str| g.metadata().str(key).map(str::to_string);
        FileIdentity {
            architecture: text("general.architecture"),
            name: text("general.name"),
            quantized: g.tensors().iter().any(|t| t.dtype.is_quant()),
            tensors: g.tensors().len(),
            tensor_bytes: g.tensors().iter().map(|t| t.nbytes as u64).sum(),
        }
    }
}

/// Hold a file to the one thing the rows of `table` say about the file they were measured on:
/// a model with an Int8 row has quantized weights, and one without has float weights. The rows
/// are keyed by file name alone, so this is all that stands between a renamed or re-made file
/// and another file's rows; it refuses the mismatch it can see and nothing else. `Ok` also for
/// a model with no row, which [`runs_for`] refuses.
pub fn check_file(table: &str, file: &FileIdentity) -> Result<(), String> {
    if lookup(table, Float).is_none() {
        return Ok(());
    }
    let expected = lookup(table, Int8).is_some();
    if expected == file.quantized {
        return Ok(());
    }
    let kind = |quantized| {
        if quantized {
            "quantized weights"
        } else {
            "float weights"
        }
    };
    Err(format!(
        "the rows of `{table}` were measured on a file with {}, and this file has {}: it is \
         another file under that name",
        kind(expected),
        kind(file.quantized)
    ))
}

/// A case with its CPU reference's greedy run on each prompt, computed once for every
/// [`evaluate_with`] that scores against it, and every other reference run of the case's model
/// an evaluation asks for ([`Reference::oracle`]).
pub struct Reference<'a> {
    pub case: &'a Case,
    pub runs: Vec<ForcedLogits>,
    oracle: Oracle<'a>,
}

impl<'a> Reference<'a> {
    /// The reference of `case`, computed, never through the reference cache.
    pub fn new(case: &'a Case) -> Result<Self> {
        Self::with_cache(case, None)
    }

    /// The reference of `case` through `cache`: the greedy runs, and every reference run an
    /// evaluation asks of it later, are served from the cache where stored. Under
    /// [`super::oracle::Mode::On`] the shortest prompt's run among those served is recomputed
    /// and compared bit for bit, and a difference is the error.
    pub fn cached(case: &'a Case, cache: &'a RefCache) -> Result<Self> {
        Self::with_cache(case, Some(cache))
    }

    fn with_cache(case: &'a Case, cache: Option<&'a RefCache>) -> Result<Self> {
        let oracle = Oracle::new(&case.model, cache)?;
        let mut runs = Vec::with_capacity(case.prompts.len());
        let mut served = Vec::new();
        // A deep prompt's reference takes minutes, so its canary is a prefix as short as the gate's
        // prompts, which asks the same question of the key and the code, when the cache serves
        // that prefix. When it does not (stored now, or no cache), a served deep entry is
        // canaried below instead.
        let mut canaried = false;
        if let (Some(_), Some(_), Some(ids)) = (case.tail, cache, case.prompts.first()) {
            let q = Query::greedy(&ids[..DEEP_CANARY_TOKENS.min(ids.len())], N_DECODE);
            let (run, hit) = oracle.lookup(&q)?;
            if hit {
                oracle.canary(&q, &run)?;
                canaried = true;
            }
        }
        for (pi, ids) in case.prompts.iter().enumerate() {
            let q = Query {
                head: case.head(ids),
                ..Query::greedy(ids, N_DECODE)
            };
            let (run, hit) = oracle.lookup(&q)?;
            if hit {
                served.push(pi);
            }
            runs.push(run);
        }
        let shortest = served
            .iter()
            .filter(|_| !canaried)
            .min_by_key(|&&pi| case.prompts[pi].len());
        if let Some(&pi) = shortest {
            let ids = &case.prompts[pi];
            let q = Query {
                head: case.head(ids),
                ..Query::greedy(ids, N_DECODE)
            };
            oracle.canary(&q, &runs[pi])?;
        }
        Ok(Self { case, runs, oracle })
    }

    /// Where every other reference run of the case's model goes: through the cache when the
    /// reference was made with one ([`Reference::cached`]).
    pub fn oracle(&self) -> &Oracle<'a> {
        &self.oracle
    }

    /// `run`'s tokens, and on a routed-expert model its expert selections, forced through the
    /// reference with the KV format pair `kv`: [`forced`] on the CPU reference, through the
    /// oracle.
    pub fn along_kv(&self, run: &ForcedLogits, kv: (&str, &str)) -> Result<ForcedLogits> {
        let on = ForcedOn::CpuReference;
        let steps = run.positions.len() - run.prefill_rows;
        let head = self.case.head(&run.seq[..run.seq.len() - steps]);
        let got = self
            .oracle
            .run(&Query::along(run, head, run.routing.as_ref(), Some(kv)))
            .with_context(|| format!("forced run on {on:?}"))?;
        check_along(on, head, run, got)
    }

    /// The emulated reference of the GPU run `g`, which was forced along `r`, scored against
    /// `g`: how far the GPU is from a CPU run that rounds as `g`'s precision report says its
    /// kernels did, alongside `reference_run` vs the emulated reference (the emulated offset) and
    /// any MoE routing comparison. A run the emulation cannot reproduce (no report, a report
    /// [`Emulation::from_report`] refuses, a deep case without [`Case::deep_emulate`], an op the
    /// table refuses when the CPU reaches it) is [`EmulatedOutcome::NotEmulated`], with the
    /// reason. Any other failure is an error: a cache that fails or disagrees with a
    /// recomputation, a defect in the emulated run, a run that cannot be scored.
    pub fn emulated_outcome(
        &self,
        r: &ForcedLogits,
        reference_run: &ForcedLogits,
        g: &ForcedLogits,
        kv: Option<(&str, &str)>,
    ) -> Result<EmulatedOutcome> {
        self.emulated_outcome_with(r, reference_run, g, kv, Emulation::from_report)
    }

    /// [`emulated_outcome`](Self::emulated_outcome) with the table made from `g`'s report by
    /// `table` instead of [`Emulation::from_report`]: for a test that stands a run with a report
    /// in for a GPU's, whose report no CPU run can make.
    pub fn emulated_outcome_with(
        &self,
        r: &ForcedLogits,
        reference_run: &ForcedLogits,
        g: &ForcedLogits,
        kv: Option<(&str, &str)>,
        table: impl FnOnce(&PrecisionReport) -> Result<Emulation, Refusal>,
    ) -> Result<EmulatedOutcome> {
        self.outcome_with(self.case.deep_emulate, r, reference_run, g, kv, table)
    }

    /// [`emulated_outcome_with`](Self::emulated_outcome_with), a deep case's emulated run made
    /// when `deep`: whether it is made is the caller's to say, what it computes is not.
    fn outcome_with(
        &self,
        deep: bool,
        r: &ForcedLogits,
        reference_run: &ForcedLogits,
        g: &ForcedLogits,
        kv: Option<(&str, &str)>,
        table: impl FnOnce(&PrecisionReport) -> Result<Emulation, Refusal>,
    ) -> Result<EmulatedOutcome> {
        if self.case.tail.is_some() && !deep {
            return Ok(EmulatedOutcome::NotEmulated(
                "a deep case's emulated run is not made: it costs as much as the deep reference \
                 itself, per configuration (set INFR_TOL_DEEP_EMULATE=1 to opt in)"
                    .into(),
            ));
        }
        let Some(report) = &g.precision else {
            return Ok(EmulatedOutcome::NotEmulated(
                "the run reported no precision (a backend that files none, as Metal does), so \
                 there is no table to emulate"
                    .into(),
            ));
        };
        let near = (
            ShadowClass::near_tie_for_phase(report, OffsetPhase::First),
            ShadowClass::near_tie_for_phase(report, OffsetPhase::Prefill),
            ShadowClass::near_tie_for_phase(report, OffsetPhase::Decode),
        );
        let route_share = ShadowClass::route_near_tie_share(report);
        match table(report) {
            Ok(e) => self.emulated_scored(r, reference_run, g, e, kv, near, route_share),
            Err(refusal) => Ok(EmulatedOutcome::NotEmulated(format!(
                "the report is refused: {refusal}"
            ))),
        }
    }

    /// [`emulated_outcome_with`](Self::emulated_outcome_with), its outcome and plan 23 S7 shadow
    /// gate verdict logged under `label` beside `f32_scored`, the f32 reference's score of the
    /// same run: what [`evaluate_with`] does for each run under [`Comparison::emulated`] or
    /// [`GateMode::Emulated`].
    #[allow(clippy::too_many_arguments)]
    pub fn emulate_and_log(
        &self,
        label: &str,
        r: &ForcedLogits,
        reference_run: &ForcedLogits,
        g: &ForcedLogits,
        kv: Option<(&str, &str)>,
        f32_scored: &Scored,
        table: impl FnOnce(&PrecisionReport) -> Result<Emulation, Refusal>,
        log: Log,
    ) -> Result<(EmulatedOutcome, ShadowVerdict)> {
        let deep = self.case.deep_emulate;
        self.emulate_logged(deep, label, r, reference_run, g, kv, f32_scored, table, log)
    }

    /// [`emulate_and_log`](Self::emulate_and_log), a deep case's emulated run made when `deep`
    /// rather than as [`Case::deep_emulate`] says.
    #[allow(clippy::too_many_arguments)]
    fn emulate_logged(
        &self,
        deep: bool,
        label: &str,
        r: &ForcedLogits,
        reference_run: &ForcedLogits,
        g: &ForcedLogits,
        kv: Option<(&str, &str)>,
        f32_scored: &Scored,
        table: impl FnOnce(&PrecisionReport) -> Result<Emulation, Refusal>,
        log: Log,
    ) -> Result<(EmulatedOutcome, ShadowVerdict)> {
        let outcome = self.outcome_with(deep, r, reference_run, g, kv, table)?;
        let shadow_verdict = match (&outcome, &g.precision) {
            (
                EmulatedOutcome::Scored {
                    scored,
                    offset,
                    floor,
                    routing,
                },
                Some(report),
            ) => shadow::evaluate_prompt(report, scored, offset, routing.clone(), Some(floor)),
            (EmulatedOutcome::NotEmulated(why), _) => ShadowVerdict::NotEmulated(why.clone()),
            (EmulatedOutcome::Scored { .. }, None) => {
                ShadowVerdict::NotEmulated("the run reported no precision".into())
            }
        };
        let switched = switch_over::is_switched(&RunEnv::from_forced(g));
        log(Event::Values(&emulated_lines(
            label, switched, f32_scored, &outcome,
        )));
        log(Event::Values(&shadow_verdict.format_lines(label)));
        Ok((outcome, shadow_verdict))
    }

    /// [`emulated_outcome`](Self::emulated_outcome) for the table `emulation`, run at `g`'s graph
    /// shape through the oracle (so through the cache, keyed by the table). `near` is
    /// `(near_first, near_prefill, near_decode)` and `route_share` is the MoE routing near-tie
    /// multiple of `1 / n_experts`.
    ///
    /// `emulation` is run in every [`SumOrder`] (each cached under its own key; `emulation`'s own
    /// order is replaced). The [`Forward`](SumOrder::Forward) run is the one the GPU run is
    /// scored against. Every pair of orders is scored against each other, and the largest KL of
    /// any pair at each row is the outcome's `floor`: how far one valid summation order and product
    /// contraction sits from another there, which the shadow gate allows a GPU row
    /// ([`OrderFloor`]). It costs an emulated reference run per order and prompt on a cold cache,
    /// and holds every order's logits until the pairs are scored.
    ///
    /// The floor applies to the float classes and to `Int8` on a float KV cache; an `Int8` phase on
    /// a quantized KV cache takes none, as the quantized-KV class does
    /// ([`ShadowClass::phase_takes_order_floor`]). A GPU run none of whose phases takes it runs
    /// [`SumOrder::Forward`] alone and has an empty floor.
    #[allow(clippy::too_many_arguments)]
    pub fn emulated_scored(
        &self,
        r: &ForcedLogits,
        reference_run: &ForcedLogits,
        g: &ForcedLogits,
        emulation: Emulation,
        kv: Option<(&str, &str)>,
        (near_first, near_prefill, near_decode): (f64, f64, f64),
        route_share: f64,
    ) -> Result<EmulatedOutcome> {
        let steps = r.positions.len() - r.prefill_rows;
        let head = self.case.head(&r.seq[..r.seq.len() - steps]);
        let q = Query::along(r, head, r.routing.as_ref(), kv);
        // The other orders only feed the floor, which only some classes take: a run with no such
        // phase computes the `Forward` reference alone, and its floor is empty.
        let orders: &[SumOrder] = match &g.precision {
            Some(report) if !ShadowClass::report_takes_order_floor(report) => &SumOrder::ALL[..1],
            _ => &SumOrder::ALL,
        };
        let mut runs = Vec::with_capacity(orders.len());
        for &order in orders {
            let emulated = Emulated {
                emulation: Arc::new(emulation.clone().with_sum_order(order)),
                shape: g.shape,
            };
            match self.oracle.run_emulated(&q, &emulated) {
                Ok(run) => runs.push(run),
                Err(e) => return classify_emulated_error(e),
            }
        }
        let mut pairs = Vec::with_capacity(runs.len() * (runs.len() - 1) / 2);
        for (i, a) in runs.iter().enumerate() {
            for (j, b) in runs.iter().enumerate().skip(i + 1) {
                let scored = try_score_phases(a, b, near_first, near_prefill, near_decode)
                    .map_err(|e| anyhow!("the emulated summation orders cannot be scored: {e}"))?;
                pairs.push(((orders[i], orders[j]), scored));
            }
        }
        let floor = OrderFloor::from_pairs(pairs.iter().map(|(pair, s)| (*pair, s)));
        let run = &runs[0];
        let scored = try_score_phases(run, g, near_first, near_prefill, near_decode)
            .map_err(|e| anyhow!("the emulated run cannot be scored: {e}"))?;
        let offset = try_score_phases(reference_run, run, near_first, near_prefill, near_decode)
            .map_err(|e| anyhow!("the emulated reference offset cannot be scored: {e}"))?;
        let routing = match (&run.routing, &g.routing) {
            (Some(emu_r), Some(_)) => {
                anyhow::ensure!(emu_r.n_expert > 0, "emulated routing reported 0 experts");
                let near_route = route_share / emu_r.n_expert as f64;
                score_routing(run, g, near_route)
                    .map_err(|e| anyhow!("the emulated routing cannot be scored: {e}"))?
            }
            (None, None) => None,
            (Some(_), None) => {
                anyhow::bail!("the emulated run reported routing but the GPU run did not")
            }
            (None, Some(_)) => {
                anyhow::bail!("the GPU run reported routing but the emulated run did not")
            }
        };
        Ok(EmulatedOutcome::Scored {
            scored: Box::new(scored),
            offset: Box::new(offset),
            floor: Box::new(floor),
            routing,
        })
    }

    /// Hold the reference's prefill rows to what the case says of its model, adding to
    /// `failures`. A case marked as having no batched prefill ([`Case::batched_prefill`]) must
    /// have produced no prefill row on any prompt; [`evaluate_with`]'s count of scored prefill
    /// rows then reports zero of zero, which says nothing about the run, and that one failure is
    /// dropped, with a line added to `not_exercised` (the decode rows are scored, and a routed
    /// model's routing at every position). Any other case must have prefill rows on every
    /// prompt: a model that lost its batched prefill fails here by name.
    pub fn check_prefill(
        &self,
        label: &str,
        failures: &mut Vec<String>,
        not_exercised: &mut Vec<String>,
    ) {
        let without: Vec<usize> = (0..self.runs.len())
            .filter(|&pi| self.runs[pi].prefill_rows == 0)
            .collect();
        if self.case.batched_prefill {
            if !without.is_empty() {
                failures.push(format!(
                    "{label}: the reference took no batched prefill on prompts {without:?}, and \
                     the case is not one marked as having none"
                ));
            }
            return;
        }
        if without.len() != self.runs.len() {
            failures.push(format!(
                "{label}: the case is marked as having no batched prefill, and the reference \
                 took one on {} of its {} prompts",
                self.runs.len() - without.len(),
                self.runs.len()
            ));
            return;
        }
        not_exercised.push(format!(
            "{label}: the model takes no batched prefill, so no prefill row is scored; its \
             decode rows are, and a routed model's routing at every position"
        ));
        failures.retain(|f| !f.contains(" prefill: only 0 of 0 positions"));
    }
}

/// What the emulated reference of one GPU run came to ([`Reference::emulated_outcome`]).
#[derive(Clone, Debug)]
pub enum EmulatedOutcome {
    /// The GPU run scored against the emulated reference (at the shadow data-type near-tie
    /// margins), beside the emulated reference's own offset from the f32 reference and any MoE
    /// routing comparison.
    Scored {
        scored: Box<Scored>,
        offset: Box<Scored>,
        /// Each row's largest KL between any two of the emulated summation orders and product
        /// contractions: the shadow gate's `kl_max` floor.
        floor: Box<OrderFloor>,
        routing: Option<RouteScore>,
    },
    /// No emulated reference was made, and why: only the f32 reference's rows were taken.
    NotEmulated(String),
}

/// Which gate holds the forced runs' verdict in [`evaluate_with`] and [`check_cached`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GateMode {
    /// Hold each run to its `TABLE` / `DEEP_TABLE` row; when [`Comparison::emulated`] is set,
    /// evaluate and log plan 23 S7's shadow whole-model gate beside the rows, whose failures are
    /// only logged.
    ///
    /// On a device switched over ([`switch_over::SWITCHED_DEVICES`], plan 23 S9) the shadow gate
    /// replaces the rows, whatever [`Comparison::emulated`] says: each run is emulated, deep cases
    /// included, no limit of its row fails it, and what the shadow gate finds wrong or cannot score
    /// fails it unless a known-defect entry accounts for it. Also, a run with no prompt emulated
    /// and scored fails whatever the entries say. Deep cases check no known defects.
    #[default]
    TableWithShadow,
    /// Gate each run against its emulated CPU reference using plan 23 S7's data-type bounds
    /// (used under opt-in YaRN, whose attention gain is not in `TABLE`). Non-YaRN `TABLE` row
    /// bounds do not fail the verdict; S7 shadow failures, mixed phases, vacuous emulated checks,
    /// and missing emulation when a precision report is present do. On a switched device
    /// ([`switch_over::SWITCHED_DEVICES`]) every prompt that is not emulated fails, with or
    /// without a report, unless a known-defect entry accounts for it and another prompt of the run
    /// was emulated and scored.
    Emulated,
}

/// What one run of an evaluation measured.
#[derive(Clone, Debug)]
pub struct RunOutcome {
    /// The [`GPU_CONFIGS`] name and the class whose row the run was held to.
    pub name: String,
    pub class: PathClass,
    /// That row.
    pub entry: &'static Entry,
    /// Whether the row's limits can fail the run: `false` under [`GateMode::Emulated`], and on a
    /// device switched over ([`switch_over::SWITCHED_DEVICES`]); the shadow gate replaces them
    /// in both.
    pub row_binds: bool,
    /// The settings of the configuration under test that the run's own edit wrote over, so that
    /// what ran is not what was set ([`overridden`]).
    pub overridden: Vec<Overridden>,
    /// Each prompt's score, in prompt order; `None` where a row could not be scored (a failure
    /// then names it).
    pub prompts: Vec<Option<Scored>>,
    /// The batched prefill's rows past the first, and the decode rows, each merged over every
    /// prompt: what the count of positions above the near-tie margin is taken over. `None`
    /// where no prompt's run scored.
    pub prefill: Option<RunScore>,
    pub decode: Option<RunScore>,
    /// A routed-expert model's routing comparison, merged over every prompt.
    pub routing: Option<RouteScore>,
    /// What the run's dispatches computed in, per phase, merged over every prompt
    /// (`docs/testing/gpu-tolerance.md`, "The precision report"); `None` for a run on the CPU.
    pub precision: Option<PrecisionReport>,
    /// With [`Comparison::emulated`] (or [`GateMode::Emulated`], or on a switched device), each
    /// scored prompt's index and what the emulated reference came to beside the f32 reference's
    /// rows.
    pub emulated: Vec<(usize, EmulatedOutcome)>,
    /// With [`Comparison::emulated`] (or [`GateMode::Emulated`], or on a switched device), the
    /// plan 23 S7 shadow whole-model gate outcome across the run's prompts.
    pub shadow: Option<ShadowRunOutcome>,
}

impl RunOutcome {
    /// Every limit the run was held to under its row, as `(phase, check)`, each
    /// with the worst value over the prompts: per phase (`first`, `prefill`, `decode`) the
    /// row's [`super::Tolerance::checks`], then for the two steady phases the count of positions
    /// above the near-tie margin (where the phase scored any), then a routed-expert model's
    /// routing. Each carries [`RunOutcome::row_binds`] as [`Check::binding`]. A
    /// binding check here fails exactly when [`evaluate_with`] recorded a failure for it; a check
    /// that does not bind is a measurement, and no failure is recorded for it. A row that
    /// could not be scored is a failure with no line here.
    ///
    /// # Panics
    ///
    /// If a score in `prompts` was not made at the row's near-tie margins, which
    /// [`evaluate_with`] makes them at.
    pub fn checks(&self) -> Vec<(&'static str, Check)> {
        let entry = self.entry;
        let mut out = Vec::new();
        for phase in ["first", "prefill", "decode"] {
            let tol = if phase == "first" {
                &entry.first
            } else {
                &entry.steady
            };
            let mut worst: Option<[Check; 6]> = None;
            for scored in self.prompts.iter().flatten() {
                let ps = match phase {
                    "first" => &scored.first,
                    "prefill" => &scored.prefill,
                    _ => &scored.decode,
                };
                if ps.positions == 0 {
                    continue;
                }
                let checks = tol.checks(ps);
                worst = Some(match worst {
                    Some(w) => std::array::from_fn(|i| w[i].worse(checks[i])),
                    None => checks,
                });
            }
            out.extend(worst.into_iter().flatten().map(|c| (phase, c)));
            let merged = match phase {
                "prefill" => &self.prefill,
                "decode" => &self.decode,
                _ => &None,
            };
            if let Some(m) = merged.as_ref().filter(|m| m.positions > 0) {
                out.push((
                    phase,
                    Check::at_least("top1_scored", m.top1_scored as f64, MIN_TOP1_SCORED as f64),
                ));
            }
        }
        if let Some(r) = &self.routing {
            out.push((
                "routing",
                Check::at_most("route_misses", r.misses.len() as f64, 0.0),
            ));
            out.push((
                "routing",
                Check::at_least("route_scored", r.scored as f64, MIN_TOP1_SCORED as f64),
            ));
        }
        for (_, c) in &mut out {
            c.binding = self.row_binds;
        }
        out
    }
}

/// What [`evaluate_with`] found: per run what was measured, and everything that failed,
/// described. The evaluation passes when `failures` is empty.
#[derive(Clone, Debug, Default)]
pub struct Evaluation {
    pub runs: Vec<RunOutcome>,
    /// Everything that failed: the crossed limits of [`Evaluation::bound_failures`] and the
    /// harness faults (a row that could not be scored, a non-finite logit, a check that would be
    /// vacuous, a table row that does not fit the run).
    pub failures: Vec<String>,
    /// The part of `failures` that is a model's row compared with a bound: a metric past its
    /// limit, or an expert selection off the reference's; and, where the shadow gate binds
    /// ([`GateMode`]), a shadow bound, mixed-phase or routing failure, which on a switched
    /// device replaces the row's. Nothing else is in it.
    pub bound_failures: Vec<String>,
    /// What the evaluation could not exercise on this model or device, described: a pass says
    /// nothing about these.
    pub not_exercised: Vec<String>,
}

/// What an evaluation compares: a case's CPU reference and the case driven on a backend, both
/// of the model whose rows are `table`'s. `key` labels the logged values. The two cases differ
/// where the reference is loaded apart from the configuration under test, and in the red-path
/// tests, where `test` carries a planted bug.
#[derive(Clone, Copy)]
pub struct Comparison<'a> {
    pub key: &'a str,
    pub table: &'a str,
    pub reference: &'a Reference<'a>,
    pub test: &'a Case,
    pub on: ForcedOn,
    /// Score each run against the CPU reference emulating the run's own precision report and
    /// evaluate plan 23 S7's shadow gate ([`RunOutcome::emulated`], [`RunOutcome::shadow`]).
    /// Forced on whenever `gate_mode` is [`GateMode::Emulated`], and on a switched device
    /// ([`switch_over::SWITCHED_DEVICES`]).
    pub emulated: bool,
    /// Whether `TABLE` / `DEEP_TABLE` rows or S7's emulated gate decides the verdict.
    pub gate_mode: GateMode,
}

/// Score each run of `cmp.test` (driven on `cmp.on`) against the CPU reference's runs, along
/// the reference's own greedy tokens, against the table's entry for `cmp.table` and each run's
/// class. `runs` names [`GPU_CONFIGS`] entries. `seen(prompt, run name, run, score)` is called
/// after each run: the score is `None` when a row could not be scored, which is then a failure
/// naming it.
///
/// Where the row binds ([`RunOutcome::row_binds`]; on a switched device the shadow gate decides
/// instead, [`GateMode`]), per prompt, the first [`FIRST_ROWS`] positions must be within the
/// entry's `first` bound, and
/// the batched prefill's other rows and the decode rows each within its `steady` bound; over a
/// case, each of those two phases must score at least [`MIN_TOP1_SCORED`] positions above the
/// near-tie margin.
///
/// A routed-expert model is forced along the reference's expert selections too, and its own
/// selections are held to the entry's `route_near_tie` at every position and layer; over a case,
/// at least [`MIN_TOP1_SCORED`] of the reference's selections must clear that margin. A row
/// with a routing near tie and a run without a routing, or the reverse, is a failure.
///
/// An error is a run that could not be made (the device, the model), a run naming no
/// configuration, or a class the table has no row of for the model; never a crossed limit.
pub fn evaluate_with(
    cmp: &Comparison,
    runs: &[(&str, PathClass)],
    seen: impl FnMut(usize, &str, &ForcedLogits, Option<&Scored>),
    log: Log,
) -> Result<Evaluation> {
    evaluate_with_emulation(cmp, runs, seen, |_, _, _| {}, Emulation::from_report, log)
}

/// [`evaluate_with`] with hooks to adjust each forced run (e.g., attaching a synthetic
/// [`PrecisionReport`] in CPU-only tests) and supply a custom `table` builder in place of
/// [`Emulation::from_report`].
#[doc(hidden)]
pub fn evaluate_with_emulation(
    cmp: &Comparison,
    runs: &[(&str, PathClass)],
    seen: impl FnMut(usize, &str, &ForcedLogits, Option<&Scored>),
    adjust_run: impl FnMut(usize, &str, &mut ForcedLogits),
    table_builder: impl FnMut(&PrecisionReport) -> Result<Emulation, Refusal>,
    log: Log,
) -> Result<Evaluation> {
    evaluate_against(
        KNOWN_DEFECTS,
        cmp,
        runs,
        seen,
        adjust_run,
        table_builder,
        log,
    )
}

/// [`evaluate_with_emulation`] with `defects` in place of the known-defect table, so that a test
/// can plant its own entries.
#[doc(hidden)]
pub fn evaluate_against(
    defects: &[KnownDefect],
    cmp: &Comparison,
    runs: &[(&str, PathClass)],
    mut seen: impl FnMut(usize, &str, &ForcedLogits, Option<&Scored>),
    mut adjust_run: impl FnMut(usize, &str, &mut ForcedLogits),
    mut table_builder: impl FnMut(&PrecisionReport) -> Result<Emulation, Refusal>,
    log: Log,
) -> Result<Evaluation> {
    let Comparison {
        key,
        table,
        reference,
        test,
        on,
        emulated,
        gate_mode,
    } = *cmp;
    let run_emulated = emulated || gate_mode == GateMode::Emulated;
    let mut failures = Vec::new();
    let mut bound_failures = Vec::new();
    let mut not_exercised = Vec::new();
    let mut outcomes = Vec::with_capacity(runs.len());
    // Per run: an Int8-class run that scored no int8-activation kernel.
    let mut int8_off = vec![false; runs.len()];
    // Per run: shadow verdicts per prompt, whether any prompt reported precision, and the
    // backend's device/capability environment for plan 23 S8 known-defect scoping.
    let mut shadow_prompts: Vec<Vec<(usize, ShadowVerdict)>> = vec![Vec::new(); runs.len()];
    let mut saw_precision = vec![false; runs.len()];
    // Whether the run is on a switched device.
    let mut switched_run = vec![false; runs.len()];
    let mut run_env: Vec<Option<RunEnv>> = vec![None; runs.len()];
    let mut last_not_emulated: Vec<Option<String>> = vec![None; runs.len()];
    for &(name, class) in runs {
        outcomes.push(RunOutcome {
            name: name.to_string(),
            class,
            entry: entry(reference.case.rows(), table, class)?,
            row_binds: gate_mode == GateMode::TableWithShadow,
            overridden: overridden(gpu_config(name)?, test.model.engine_config()),
            prompts: Vec::new(),
            prefill: None,
            decode: None,
            routing: None,
            precision: None,
            emulated: Vec::new(),
            shadow: None,
        });
    }
    for (pi, (ids, r)) in reference
        .case
        .prompts
        .iter()
        .zip(&reference.runs)
        .enumerate()
    {
        for (ri, &(name, class)) in runs.iter().enumerate() {
            let &GpuConfig {
                edit, reference_kv, ..
            } = gpu_config(name)?;
            let entry = outcomes[ri].entry;
            let reference_run = match reference_kv {
                None => r.clone(),
                Some(kv) => reference.along_kv(r, kv)?,
            };
            let mut g = forced_with(&test.model, on, edit, reference.case.head(ids), r)?;
            adjust_run(pi, name, &mut g);
            // Read off the run's device facts, which a run without a precision report has too.
            switched_run[ri] |= switch_over::is_switched(&RunEnv::from_forced(&g));
            let switched = switched_run[ri];
            outcomes[ri].row_binds &= !switched;
            if let Some(line) = tail_without_boundary(name, pi, &g) {
                not_exercised.push(line);
            }
            int8_off[ri] |= without_int8_kernels(on, class, &g);
            if let Some(om) = &g.precision {
                saw_precision[ri] = true;
                run_env[ri] = Some(RunEnv::from_forced(&g));
                log(Event::Values(&format!(
                    "{key} {name} ({class:?}) prompt {pi} ({} tokens), precision:\n{om}",
                    ids.len()
                )));
                match &mut outcomes[ri].precision {
                    Some(m) => m.merge(om),
                    slot => *slot = Some(om.clone()),
                }
            }
            match (entry.route_near_tie, g.routing.is_some()) {
                (Some(near), true) => {
                    let rs = score_routing(r, &g, near)
                        .map_err(|e| anyhow!("{name} prompt {pi} routing: {e}"))?
                        .ok_or_else(|| {
                            anyhow!("{name} prompt {pi} routing: the reference read back none")
                        })?;
                    log(Event::Values(&format!(
                        "{key} {name} ({class:?}) prompt {pi} ({} tokens):\n{}{}",
                        ids.len(),
                        rs.report(),
                        switch_over::row_note(switched, &rs.violations())
                    )));
                    if gate_mode == GateMode::TableWithShadow && !switched {
                        for v in rs.violations() {
                            let f = format!("{name} prompt {pi} routing: {v}");
                            bound_failures.push(f.clone());
                            failures.push(f);
                        }
                    }
                    match &mut outcomes[ri].routing {
                        Some(m) => m.merge(&rs),
                        slot => *slot = Some(rs),
                    }
                }
                (None, false) => {}
                (near, _) => failures.push(format!(
                    "{name} prompt {pi} routing: the {table} {class:?} row has {} routing near \
                     tie and the run has {} routing",
                    if near.is_some() { "a" } else { "no" },
                    if near.is_some() { "no" } else { "a" },
                )),
            }
            let s = match try_score(
                &reference_run,
                &g,
                entry.steady.near_tie,
                entry.first.near_tie,
            ) {
                Ok(s) => s,
                Err(e) => {
                    seen(pi, name, &g, None);
                    failures.push(format!("{name} prompt {pi}: {e}"));
                    outcomes[ri].prompts.push(None);
                    continue;
                }
            };
            seen(pi, name, &g, Some(&s));
            for (phase, ps) in s.phases() {
                if ps.positions == 0 {
                    continue;
                }
                let tol = if phase == "first" {
                    &entry.first
                } else {
                    &entry.steady
                };
                log(Event::Values(&format!(
                    "{key} {name} ({class:?}) prompt {pi} ({} tokens), {phase}:\n{}{}",
                    ids.len(),
                    ps.report(),
                    switch_over::row_note(switched, &tol.violations(ps))
                )));
                if gate_mode == GateMode::TableWithShadow && !switched {
                    for v in tol.violations(ps) {
                        let f = format!("{name} prompt {pi} {phase}: {v}");
                        bound_failures.push(f.clone());
                        failures.push(f);
                    }
                }
            }
            if run_emulated || switched {
                let label = format!(
                    "{key} {name} ({class:?}) prompt {pi} ({} tokens)",
                    ids.len()
                );
                let (outcome, shadow_verdict) = reference.emulate_logged(
                    reference.case.deep_emulate || switched,
                    &label,
                    r,
                    &reference_run,
                    &g,
                    reference_kv,
                    &s,
                    &mut table_builder,
                    &mut *log,
                )?;
                // A switched device's refusals are bound after the prompts, with the known
                // defects that may account for them.
                if gate_mode == GateMode::Emulated && !switched {
                    if let EmulatedOutcome::NotEmulated(why) = &outcome {
                        last_not_emulated[ri] = Some(why.clone());
                        if let Some(report) = &g.precision {
                            if report.inconsistent().next().is_some()
                                || report.untagged().next().is_some()
                            {
                                failures.push(format!(
                                    "{name} prompt {pi}: emulation refused on broken precision \
                                     report ({why})"
                                ));
                            } else {
                                not_exercised.push(format!(
                                    "{name} prompt {pi}: not emulated under emulated gating \
                                     ({why})"
                                ));
                            }
                        } else {
                            not_exercised.push(format!(
                                "{name} prompt {pi}: backend reported no precision, so emulated \
                                 gating was not exercised"
                            ));
                        }
                    }
                }
                outcomes[ri].emulated.push((pi, outcome));
                shadow_prompts[ri].push((pi, shadow_verdict));
            }
            let o = &mut outcomes[ri];
            for (slot, ps) in [(&mut o.prefill, &s.prefill), (&mut o.decode, &s.decode)] {
                match slot {
                    Some(m) => m.merge(ps),
                    None => *slot = Some(ps.clone()),
                }
            }
            o.prompts.push(Some(s));
        }
    }
    for (ri, o) in outcomes.iter_mut().enumerate() {
        let switched = switched_run[ri];
        if !run_emulated && !switched {
            continue;
        }
        // Known-defect matching and staleness apply only when the run reported precision (so
        // Metal `precision: None` skips Vulkan defects cleanly) and is not a deep case
        // (`KNOWN_DEFECTS` entries are calibrated and staleness-checked on the short-prompt
        // suite, so deep cases keep it off even when their emulated runs are made).
        let check_known = saw_precision[ri] && reference.case.tail.is_none();
        let shadow = ShadowRunOutcome::finalize_against(
            defects,
            table,
            &o.name,
            run_env[ri].as_ref(),
            std::mem::take(&mut shadow_prompts[ri]),
            reference.case.batched_prefill,
            check_known,
        );
        if let Some(lines) = shadow.format_known_defect_lines(&format!("{key} {}", o.name)) {
            log(Event::Values(&lines));
        }
        if switched {
            switch_over::bind(
                &o.name,
                &shadow,
                check_known,
                &mut failures,
                &mut bound_failures,
                &mut not_exercised,
            );
        } else if gate_mode == GateMode::Emulated {
            let deep_skipped = reference.case.tail.is_some() && !reference.case.deep_emulate;
            if shadow.emulated_prompts == 0 {
                if saw_precision[ri]
                    && !deep_skipped
                    && (!shadow.known_defects.unexpected_not_emulated.is_empty()
                        || shadow.known_defects.matched_known.is_empty())
                {
                    let why = last_not_emulated[ri]
                        .as_deref()
                        .unwrap_or("no emulated score produced");
                    failures.push(format!(
                        "{}: no prompt could be emulated under emulated gating ({why})",
                        o.name
                    ));
                }
            } else {
                let bound = if check_known {
                    &shadow.known_defects.unexpected_bound_failures
                } else {
                    &shadow.bound_failures
                };
                for f in bound {
                    bound_failures.push(f.clone());
                    failures.push(f.clone());
                }
                for f in &shadow.vacuity_failures {
                    failures.push(f.clone());
                }
            }
        }
        if gate_mode == GateMode::Emulated {
            for s in &shadow.known_defects.stale_defects {
                failures.push(s.summary());
            }
        }
        o.shadow = Some(shadow);
    }
    if gate_mode == GateMode::TableWithShadow {
        for o in &outcomes {
            if let Some(rs) = o.routing.as_ref().filter(|rs| rs.scored < MIN_TOP1_SCORED) {
                let f = format!(
                    "{} routing: only {} of {} selections clear the {:.3e} near tie (at least \
                     {MIN_TOP1_SCORED} needed, or the routing check is vacuous)",
                    o.name, rs.scored, rs.calls, rs.near_tie
                );
                if o.row_binds {
                    failures.push(f);
                } else {
                    log(Event::Values(&format!(
                        "{key} {}",
                        switch_over::not_binding(&f)
                    )));
                }
            }
        }
        for o in &outcomes {
            for (phase, ps) in [("prefill", &o.prefill), ("decode", &o.decode)] {
                // No score: every prompt's row of this run failed to score, each a failure above.
                let Some(ps) = ps else { continue };
                if ps.top1_scored < MIN_TOP1_SCORED {
                    let f = format!(
                        "{} {phase}: only {} of {} positions clear the {}-nat near-tie margin \
                         (at least {MIN_TOP1_SCORED} needed, or the top-1 check is vacuous)",
                        o.name, ps.top1_scored, ps.positions, ps.near_tie
                    );
                    if o.row_binds {
                        failures.push(f);
                    } else {
                        log(Event::Values(&format!(
                            "{key} {}",
                            switch_over::not_binding(&f)
                        )));
                    }
                }
            }
        }
    }
    // A device or a setting that leaves a run without one int8-activation kernel scores such a
    // configuration on the float kernels, so its Int8 row is met without one int8 kernel being
    // scored.
    for (o, _) in outcomes.iter().zip(&int8_off).filter(|&(_, &off)| off) {
        not_exercised.push(format!(
            "{}: ran without an int8-activation kernel (the dispatch report it records, where it \
             records one, names none: `caps.i8_dot` off — `kernels.vulkan.i8_dot`, or a device \
             without the dot — or every int8 route off by tuning, `gemm.mmq` and \
             `mmv_mrow.enabled` and `moe.int8_experts` and `mmv_decode.enabled` and \
             `mmv_mw.decode_int8@dtype`), so its \
             Int8 row scored the float kernels, not the int8 ones",
            o.name
        ));
    }
    Ok(Evaluation {
        runs: outcomes,
        failures,
        bound_failures,
        not_exercised,
    })
}

/// What a failed emulated run is: [`EmulatedOutcome::NotEmulated`] when the table refused it
/// ([`EmulationRefused`], however many contexts wrap it), and otherwise an error, since a cache
/// that fails or disagrees, or a defect in the run, is not something the report may skip.
fn classify_emulated_error(e: anyhow::Error) -> Result<EmulatedOutcome> {
    match e.downcast_ref::<EmulationRefused>() {
        Some(refused) => Ok(EmulatedOutcome::NotEmulated(format!(
            "the table refuses the run: {refused}"
        ))),
        None => Err(e.context("the emulated reference run")),
    }
}

/// The lines logging `outcome`, the emulated reference's distance from the GPU run, beside
/// `f32_scored`, the f32 reference's, under `label`: per phase the worst and the mean of the KL
/// divergence and of the logit deviation, both references' side by side.
fn emulated_lines(
    label: &str,
    switched: bool,
    f32_scored: &Scored,
    outcome: &EmulatedOutcome,
) -> String {
    let scored = match outcome {
        EmulatedOutcome::Scored { scored, .. } => scored,
        EmulatedOutcome::NotEmulated(why) => {
            let rows = if switched {
                "and the f32 reference's rows above do not bind on this card"
            } else {
                "the f32 reference's rows above stand alone"
            };
            return format!("{label}: no emulated reference, {rows}: {why}\n");
        }
    };
    let mut out = String::new();
    for ((phase, f32_ps), (_, emu_ps)) in f32_scored.phases().into_iter().zip(scored.phases()) {
        if f32_ps.positions == 0 {
            continue;
        }
        out.push_str(&format!(
            "{label}, {phase}: distance from the GPU, f32 reference against emulated reference:\n"
        ));
        for (name, f, e) in [
            ("KL", &f32_ps.kl, &emu_ps.kl),
            ("logit dev", &f32_ps.logit_dev, &emu_ps.logit_dev),
        ] {
            out.push_str(&format!(
                "  {name:<10} worst f32 {:>12.6e} emulated {:>12.6e}  mean f32 {:>12.6e} \
                 emulated {:>12.6e}\n",
                f.worst.value,
                e.worst.value,
                f.mean(),
                e.mean()
            ));
        }
    }
    out
}

/// For a run `g` that scored a tail of its prompt ([`PrefillHead::From`]), the line saying it did
/// not score a chunk's first row appended onto the cache before it, when its chunk height put no
/// chunk boundary inside the tail; `None` when one did, or when the run scored no tail.
fn tail_without_boundary(name: &str, pi: usize, g: &ForcedLogits) -> Option<String> {
    let tail = &g.positions[..g.prefill_rows];
    let (&first, &last) = (tail.first()?, tail.last()?);
    if first == 0 || g.chunk_starts.iter().any(|&s| first <= s && s <= last) {
        return None;
    }
    Some(format!(
        "{name} prompt {pi}: no prefill chunk starts inside the scored tail (positions {first} \
         to {last}; the last chunks start at {:?}), so no scored row is a chunk's first \
         appended onto the cache before it",
        g.chunk_starts
            .iter()
            .rev()
            .take(3)
            .rev()
            .collect::<Vec<_>>()
    ))
}

/// Whether run `g` of `class` on `on` scored no int8-activation kernel, so that its Int8 row was
/// met on the float kernels. The dispatch report a Vulkan forced run records says directly what its
/// Linear dispatches computed in, so every way of losing the int8 kernels is reported: the config
/// mask (`caps.i8_dot`, and a device without the dot) and each per-route tuning switch
/// (`gemm.mmq`, `mmv_mrow.enabled`, `moe.int8_experts`, `mmv_decode.enabled`,
/// `mmv_mw.decode_int8@dtype`). A run with no report falls back on the capability, which is the
/// only evidence there is. The test is per RUN, not per phase: any Int8 Linear in either the
/// prefill or the decode phase keeps the run from being reported, so a run whose prefill is int8
/// and whose decode is float (a device whose fp32 decode GEMV outranks the int8 one) is not
/// named here.
fn without_int8_kernels(on: ForcedOn, class: PathClass, g: &ForcedLogits) -> bool {
    let has_int8 = match &g.precision {
        Some(p) => [&p.prefill, &p.decode]
            .iter()
            .any(|ph| ph.linear.iter().any(|m| m.class() == MathClass::Int8)),
        None => g.i8_dot,
    };
    on == ForcedOn::Vulkan && class == Int8 && !has_int8
}

/// What [`check`] found: the teacher-forced evaluation and the greedy check.
#[derive(Clone, Debug, Default)]
pub struct Verdict {
    pub forced: Evaluation,
    pub greedy: GreedyOutcome,
}

impl Verdict {
    /// Everything that failed, described: the forced runs' crossed limits, then the greedy
    /// check's. Empty when the device is within the model's rows.
    pub fn failures(&self) -> Vec<String> {
        let mut f = self.forced.failures.clone();
        f.extend(self.greedy.failures.iter().cloned());
        f
    }

    /// The part of [`Verdict::failures`] that is a comparison with a bound: a metric of a run
    /// past its row's limit (or past plan 23 S7's emulated shadow bound where the shadow gate
    /// binds, [`GateMode`], which on a switched device replaces the row's), a mixed phase where
    /// it binds, an expert selection off the reference's, or a greedy token off the reference's.
    /// The greedy token rule binds on every device: it is a rule on chosen tokens with no
    /// counterpart in the shadow gate, and it takes its margin from the `TABLE` row.
    pub fn bound_failures(&self) -> Vec<String> {
        let mut f = self.forced.bound_failures.clone();
        f.extend(self.greedy.bound_failures.iter().cloned());
        f
    }

    /// The rest of [`Verdict::failures`]: faults of the harness or of the run, which fail
    /// whatever rows apply. A row that could not be scored (a NaN or infinite logit in the run or
    /// in the reference, shapes that differ), a reference with no batched prefill, a check that
    /// would be vacuous, a table row that does not fit the run, and the greedy check's own
    /// consistency (recordings, chained against replayed decode).
    pub fn harness_failures(&self) -> Vec<String> {
        let mut rest = self.failures();
        for b in self.bound_failures() {
            if let Some(at) = rest.iter().position(|f| *f == b) {
                rest.remove(at);
            }
        }
        rest
    }

    /// What neither half could exercise on this model and device, described. A pass says
    /// nothing about these, so whoever shows the verdict shows them with it.
    pub fn not_exercised(&self) -> Vec<String> {
        let mut n = self.forced.not_exercised.clone();
        n.extend(self.greedy.not_exercised.iter().cloned());
        n
    }

    /// Stale plan 23 S8 known-defect entries across every run of this verdict (entries applicable
    /// to `(model, config, env)` whose run no longer mixed or no longer failed).
    pub fn stale_known_defects(&self) -> Vec<String> {
        self.forced
            .runs
            .iter()
            .filter_map(|r| r.shadow.as_ref())
            .flat_map(|s| s.known_defects.stale_defects.iter().map(|d| d.summary()))
            .collect()
    }

    /// Unexpected plan 23 S7/S8 shadow failures across every run of this verdict (failures and
    /// `NotEmulated` refusals not accounted for by any applicable entry in `KNOWN_DEFECTS`).
    /// [`Verdict::failures`] holds them only where the shadow gate binds ([`GateMode`]).
    pub fn unexpected_shadow_failures(&self) -> Vec<String> {
        self.forced
            .runs
            .iter()
            .filter_map(|r| r.shadow.as_ref())
            .flat_map(|s| s.known_defects.unexpected_failures.iter().cloned())
            .collect()
    }
}

/// The gate: on every prompt, each of `runs` on the Vulkan device of `test`'s engine
/// configuration must (on a device not switched over, [`switch_over::SWITCHED_DEVICES`]) be
/// within the tolerance table's entry for (`table`, its class) of the CPU
/// reference of `reference` ([`evaluate_with`]), the reference's prefill rows must be what the
/// case says of its model ([`Reference::check_prefill`]), and the greedy check ([`greedy`]) must
/// hold the chained and the replayed decode, which no forced run exercises, to the per-token
/// path, and the greedy tokens to the reference. `key` labels the logged events: every measured
/// value, and the time each half took. What a pass does not cover on this model and device (a
/// device that does not chain, a model with no batched prefill) is in the verdict's
/// [`not_exercised`](Verdict::not_exercised).
///
/// `reference` and `test` are cases of the same model file. They are two so that the reference
/// can be loaded apart from the configuration under test: the CPU reference runs under the
/// engine configuration its case's model was loaded with, and a setting that changes its
/// arithmetic (a KV format) would otherwise move the reference along with the device. The tests
/// pass one case for both; their configuration differs from the default only in Vulkan knobs.
///
/// The `gpu_seam_tolerance_*` tests and `infr tune check` both call this, with
/// [`runs_for`]`(table)` as `runs`. An error is a run that could not be made, or `runs` naming
/// a configuration or a class the table has no row of; never a failed check.
pub fn check(
    key: &str,
    table: &str,
    reference: &Case,
    test: &Case,
    runs: &[(&str, PathClass)],
    log: Log,
) -> Result<Verdict> {
    check_cached(key, table, reference, test, runs, None, log)
}

/// [`check`] with the CPU reference served through `cache` when one is given
/// ([`Reference::cached`]), else computed. Either way the seconds the reference spent hashing the
/// model's weights for the key, computing and reading from the cache are logged as three
/// [`Event::Time`]s once the greedy check is done.
pub fn check_cached(
    key: &str,
    table: &str,
    reference: &Case,
    test: &Case,
    runs: &[(&str, PathClass)],
    cache: Option<&RefCache>,
    log: Log,
) -> Result<Verdict> {
    let t0 = std::time::Instant::now();
    let reference = Reference::with_cache(reference, cache)?;
    let gate_mode =
        if test.model.engine_config().rope.scaling == infr_core::config::RopeScaling::File {
            GateMode::TableWithShadow
        } else {
            GateMode::Emulated
        };
    let cmp = Comparison {
        key,
        table,
        reference: &reference,
        test,
        on: ForcedOn::Vulkan,
        emulated: true,
        gate_mode,
    };
    let mut forced = evaluate_with(&cmp, runs, |_, _, _, _| {}, &mut *log)?;
    let Evaluation {
        failures,
        not_exercised,
        ..
    } = &mut forced;
    reference.check_prefill(key, failures, not_exercised);
    log(Event::Time {
        key,
        what: "the teacher-forced runs",
        seconds: t0.elapsed().as_secs_f64(),
    });
    let t0 = std::time::Instant::now();
    let greedy = if test.tail.is_some() {
        GreedyOutcome {
            not_exercised: vec![format!(
                "{key}: a deep case runs no greedy check, so its chained and replayed decode at \
                 depth are not held to the per-token path"
            )],
            ..GreedyOutcome::default()
        }
    } else {
        greedy(key, table, &reference, test, runs, &mut *log)?
    };
    log(Event::Time {
        key,
        what: "the greedy check",
        seconds: t0.elapsed().as_secs_f64(),
    });
    let spent = reference.oracle().seconds();
    for (what, seconds) in [
        ("the CPU reference's weights hashed", spent.hashed),
        ("the CPU reference computed", spent.computed),
        ("the CPU reference read from the cache", spent.read),
    ] {
        log(Event::Time { key, what, seconds });
    }
    Ok(Verdict { forced, greedy })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tolerance::TABLE;

    /// A failed emulated run is a refusal only when the table refused it: another error, with or
    /// without a refusal on record beside it, stays an error.
    #[test]
    fn an_emulated_run_failure_that_is_not_a_refusal_stays_an_error() {
        use crate::seam::{relabel_refusal, EmulationRefused};
        let refusal = || anyhow!(EmulationRefused("op 3 filed no Router".into()));
        assert!(matches!(
            classify_emulated_error(refusal().context("cpu reference run")),
            Ok(EmulatedOutcome::NotEmulated(why)) if why.contains("filed no Router")
        ));
        let disk = anyhow!("write the entry: no space left on device");
        let err = classify_emulated_error(disk).expect_err("an I/O error is not a refusal");
        assert!(format!("{err:#}").contains("no space left"), "{err:#}");
        let verify = anyhow!("reference cache verify: the entry differs");
        assert!(classify_emulated_error(verify).is_err());

        // The runner's stringified backend error is relabelled when it is the recorded
        // refusal, and left alone when it is anything else.
        let why = "cpu backend: the emulated GPU run filed no Router".to_string();
        let same = relabel_refusal(anyhow!("{why}"), Some(why.clone()));
        assert!(same.downcast_ref::<EmulationRefused>().is_some());
        let other = relabel_refusal(
            anyhow!("cpu backend: a slice past the end of a buffer"),
            Some(why),
        );
        assert!(other.downcast_ref::<EmulationRefused>().is_none());
        assert!(classify_emulated_error(other).is_err());
        let none = relabel_refusal(anyhow!("anything"), None);
        assert!(none.downcast_ref::<EmulationRefused>().is_none());
    }

    /// The run lists are read off the table's rows: every row of a model is the row of one of
    /// its runs, and every run names a configuration and has a row.
    #[test]
    fn every_row_is_scored_by_its_models_runs() {
        for e in TABLE {
            let runs = runs_for(e.model).expect("a model with a row has runs");
            assert!(
                runs.iter().any(|r| r.1 == e.class),
                "no run of {} is scored against its {:?} row: {runs:?}",
                e.model,
                e.class
            );
            for (name, class) in runs {
                assert!(gpu_config(name).is_ok(), "{name} names no configuration");
                assert!(
                    lookup(e.model, class).is_some(),
                    "{}: the run {name} has no {class:?} row",
                    e.model
                );
            }
        }
        assert_eq!(runs_for("not-in-the-table.gguf"), None);
    }

    /// Under an opt-in YaRN the float runs are kept (and gated via [`GateMode::Emulated`]) and
    /// the quantized runs are named as skipped; with the file's own rope every run is kept, for
    /// every model's list, short prompts and deep.
    #[test]
    fn under_yarn_the_float_runs_are_kept_and_the_rest_skipped() {
        use infr_core::config::{RopeCfg, RopeScaling};
        let yarn = RopeCfg {
            scaling: RopeScaling::Yarn,
            scale: Some(4.0),
            ..RopeCfg::default()
        };
        let mut seen = Vec::new();
        let lists = TABLE
            .iter()
            .map(|e| (e.model, runs_for(e.model)))
            .chain(DEEP_TABLE.iter().map(|e| (e.model, deep_runs_for(e.model))))
            .filter_map(|(model, runs)| runs.map(|r| (model, r)));
        let mut n_lists = 0;
        for (model, runs) in lists {
            n_lists += 1;
            let plain = runs_under_rope(&runs, &RopeCfg::default());
            assert_eq!(plain.runs, runs, "{model}: the file's rope keeps every run");
            assert!(plain.skipped.is_empty());
            let RopeRuns {
                runs: kept,
                skipped: left,
            } = runs_under_rope(&runs, &yarn);
            assert!(!kept.is_empty(), "{model}: YaRN leaves no run: {runs:?}");
            assert!(
                kept.iter()
                    .all(|r| matches!(r.1, PathClass::Float | PathClass::FloatNoCoopmat)),
                "{model}: YaRN keeps float compute on a float KV cache only: {kept:?}"
            );
            assert_eq!(kept.len() + left.len(), runs.len());
            for (name, class) in &runs {
                let dropped = matches!(class, PathClass::Int8 | PathClass::KvQ8);
                assert_eq!(left.contains(name), dropped, "{model}: {name} ({class:?})");
                seen.push(*class);
            }
        }
        assert!(n_lists > 0, "no run list was checked");
        for class in [
            PathClass::Float,
            PathClass::FloatNoCoopmat,
            PathClass::Int8,
            PathClass::KvQ8,
        ] {
            assert!(seen.contains(&class), "no model has a {class:?} run");
        }
    }

    /// A run fits a granted context at least as long as the one it asks for, and is refused,
    /// by name and with both figures, below it.
    #[test]
    fn capacity_verdict_refuses_a_context_short_of_the_run() {
        let need = crate::seam::forced_want_ctx(16449, 32);
        assert_eq!(capacity_verdict("gpu", need, need), Ok(()));
        assert_eq!(capacity_verdict("gpu", need + 1, need), Ok(()));
        let why = capacity_verdict("gpu-kv-q8-float", 5120, need).unwrap_err();
        assert!(
            why.contains("gpu-kv-q8-float")
                && why.contains("5120")
                && why.contains(&need.to_string()),
            "{why}"
        );
        assert!(capacity_verdict("gpu", need - 1, need).is_err());
    }

    /// The lists themselves, name and class of every run, for every model the gate scores: the
    /// ones its tests were written against by hand before the lists were derived, and the
    /// models added since (Llama-3.2-1B, Qwen3-1.7B, Ternary-Bonsai-2-2B).
    #[test]
    fn run_lists_of_the_gated_models() {
        let quant = vec![
            ("gpu", Int8),
            ("gpu-ub32", Int8),
            ("gpu-float", Float),
            ("gpu-float-ub32", Float),
            ("gpu-float-static", Float),
        ];
        let float = vec![
            ("gpu", Float),
            ("gpu-ub32", Float),
            ("gpu-float-static", Float),
        ];
        let mut quant_kv = quant.clone();
        quant_kv.push(("gpu-kv-q8-float", KvQ8));
        let mut gemma = quant.clone();
        gemma.extend([
            ("gpu-float-nocoopmat", FloatNoCoopmat),
            ("gpu-float-nocoopmat-ub32", FloatNoCoopmat),
            ("gpu-float-nocoopmat-static", FloatNoCoopmat),
        ]);
        let moe = vec![("gpu", Float), ("gpu-float-static", Float)];
        let expected = [
            ("Qwen3-0.6B-Q4_K_M.gguf", &quant_kv),
            ("Qwen3-1.7B-Q4_K_M.gguf", &quant_kv),
            ("Llama-3.2-1B-Instruct-Q4_K_M.gguf", &quant_kv),
            ("Ternary-Bonsai-2-2B-Q2_0.gguf", &quant_kv),
            ("gemma-3-1b-it-Q4_K_M.gguf", &gemma),
            ("Qwen3.5-0.8B-Q4_K_M.gguf", &quant),
            ("LFM3-1.7B-Q4_K_M.gguf", &quant),
            ("ERNIE-4.5-0.3B-PT-Q4_K_M.gguf", &quant),
            ("LFM3-1.7B-F16.gguf", &float),
            ("ERNIE-4.5-0.3B-PT-F16.gguf", &float),
            ("exl3-qwen3-0.6b-3.0bpw", &float),
            ("Ternary-Bonsai-2-2B-PQ2_0.gguf", &quant_kv),
            ("Ternary-Bonsai-2-2B-PTQ1_0.gguf", &float),
            ("Bonsai-1.7B-Q1_0.gguf", &float),
            ("synthetic-f32", &float),
            ("synthetic-f16", &float),
            ("synthetic-moe", &moe),
        ];
        for (model, runs) in expected {
            assert_eq!(runs_for(model).as_ref(), Some(runs), "{model}");
        }
        // Every model of the table is one of the above: a new row's runs get pinned here too.
        for e in TABLE {
            assert!(
                expected.iter().any(|(m, _)| *m == e.model),
                "{} has rows and no pinned run list",
                e.model
            );
        }
    }

    /// The deep runs are read off the deep rows as the short ones are off theirs: every deep row
    /// is scored by a run, every run names a configuration and has a deep row, and the lists of
    /// the models with deep rows are the ones written here.
    #[test]
    fn every_deep_row_is_scored_by_its_models_deep_runs() {
        for e in DEEP_TABLE {
            let runs = deep_runs_for(e.model).expect("a model with a deep row has deep runs");
            assert!(
                runs.iter().any(|r| r.1 == e.class),
                "no deep run of {} is scored against its {:?} row: {runs:?}",
                e.model,
                e.class
            );
            for (name, class) in runs {
                assert!(gpu_config(name).is_ok(), "{name} names no configuration");
                assert!(
                    lookup_in(DEEP_TABLE, e.model, class).is_some(),
                    "{}: the deep run {name} has no {class:?} row",
                    e.model
                );
            }
        }
        let quant = [
            ("gpu", Int8),
            ("gpu-float", Float),
            ("gpu-float-ub32", Float),
        ];
        let with = |extra: (&'static str, PathClass)| {
            let mut v = quant.to_vec();
            v.push(extra);
            v
        };
        let expected = [
            ("Qwen3-0.6B-Q4_K_M.gguf", with(("gpu-kv-q8-float", KvQ8))),
            (
                "gemma-3-1b-it-Q4_K_M.gguf",
                with(("gpu-float-nocoopmat", FloatNoCoopmat)),
            ),
            ("Qwen3.5-0.8B-Q4_K_M.gguf", quant.to_vec()),
        ];
        for (model, runs) in &expected {
            assert_eq!(deep_runs_for(model).as_ref(), Some(runs), "{model}");
        }
        for e in DEEP_TABLE {
            assert!(
                expected.iter().any(|(m, _)| *m == e.model),
                "{} has deep rows and no pinned run list",
                e.model
            );
        }
        assert_eq!(deep_runs_for("synthetic-f32"), None);
    }

    /// An Int8-class run that scored no int8-activation kernel is reported as not exercising its
    /// row: the config mask off, and every int8 route turned off by tuning while the dot stays on
    /// (what the run's dispatch report says). A run that did score int8 kernels, another class and
    /// another backend are not that report.
    #[test]
    fn an_int8_run_without_an_int8_kernel_is_reported() {
        use infr_core::precision::{Int8Act, Math, PhaseMath};
        let run = |precision: Option<PrecisionReport>, i8_dot: bool| ForcedLogits {
            positions: Vec::new(),
            logits: Vec::new(),
            vocab: 0,
            prefill_rows: 0,
            seq: Vec::new(),
            kernels: Vec::new(),
            i8_dot,
            f16_coopmat: false,
            float_coopmat: false,
            quant_coopmat: false,
            coopmat_fresh_acc: false,
            device_arch: None,
            device_driver: None,
            device_id: None,
            device_integrated: None,
            routing: None,
            chunk_starts: Vec::new(),
            precision,
            shape: crate::seam::GraphShape::default(),
        };
        // What a run with an int8 route on reports: an int8 Linear in its prefill phase.
        let int8 = {
            let mut prefill = PhaseMath::default();
            prefill.linear.push(Math::Int8(Int8Act::Block32));
            PrecisionReport {
                prefill,
                decode: Default::default(),
            }
        };
        assert!(!without_int8_kernels(
            ForcedOn::Vulkan,
            Int8,
            &run(Some(int8), true)
        ));
        // The dot on and the report float-only: every int8 route was tuned off.
        assert!(without_int8_kernels(
            ForcedOn::Vulkan,
            Int8,
            &run(Some(Default::default()), true)
        ));
        // The mask off, with and without a report to read.
        assert!(without_int8_kernels(
            ForcedOn::Vulkan,
            Int8,
            &run(Some(Default::default()), false)
        ));
        assert!(without_int8_kernels(
            ForcedOn::Vulkan,
            Int8,
            &run(None, false)
        ));
        assert!(!without_int8_kernels(
            ForcedOn::Vulkan,
            Int8,
            &run(None, true)
        ));
        // A float run and a CPU run are scored against other rows, or on no int8 kernel at all.
        assert!(!without_int8_kernels(
            ForcedOn::Vulkan,
            Float,
            &run(None, false)
        ));
        assert!(!without_int8_kernels(
            ForcedOn::Cpu,
            Int8,
            &run(None, false)
        ));
    }

    /// A tail with a chunk boundary inside it is exercised, one without is reported, and a run that
    /// scored its whole prompt is never reported.
    #[test]
    fn a_tail_without_a_chunk_boundary_is_reported() {
        let run = |positions: std::ops::Range<usize>, chunk_starts: Vec<usize>| ForcedLogits {
            prefill_rows: positions.len(),
            positions: positions.collect(),
            logits: Vec::new(),
            vocab: 0,
            seq: Vec::new(),
            kernels: Vec::new(),
            i8_dot: false,
            f16_coopmat: false,
            float_coopmat: false,
            quant_coopmat: false,
            coopmat_fresh_acc: false,
            device_arch: None,
            device_driver: None,
            device_id: None,
            device_integrated: None,
            routing: None,
            chunk_starts,
            precision: None,
            shape: crate::seam::GraphShape::default(),
        };
        let line = tail_without_boundary("gpu", 0, &run(100..120, vec![0, 64]));
        assert!(line.is_some_and(|l| l.contains("100") && l.contains("119")));
        assert_eq!(
            tail_without_boundary("gpu", 0, &run(100..120, vec![0, 64, 110])),
            None
        );
        // A chunk that starts at the tail's first row has its first row scored too.
        assert_eq!(
            tail_without_boundary("gpu", 0, &run(100..120, vec![0, 100])),
            None
        );
        assert!(tail_without_boundary("gpu", 0, &run(100..120, vec![0, 120])).is_some());
        assert_eq!(
            tail_without_boundary("gpu", 0, &run(0..120, vec![0, 64])),
            None
        );
    }

    /// A file is held to what its name's rows say of the weights: quantized for a model with an
    /// Int8 row, float for one without.
    #[test]
    fn a_file_of_the_other_kind_is_refused() {
        let file = |quantized| FileIdentity {
            architecture: None,
            name: None,
            quantized,
            tensors: 0,
            tensor_bytes: 0,
        };
        assert!(check_file("Qwen3-0.6B-Q4_K_M.gguf", &file(true)).is_ok());
        let e = check_file("Qwen3-0.6B-Q4_K_M.gguf", &file(false)).expect_err("a float file");
        assert!(e.contains("another file under that name"), "{e}");
        assert!(check_file("LFM3-1.7B-F16.gguf", &file(false)).is_ok());
        assert!(check_file("LFM3-1.7B-F16.gguf", &file(true)).is_err());
        assert!(check_file("not-in-the-table.gguf", &file(true)).is_ok());
    }

    /// A run that names no configuration, and a class the model has no row of, are errors, not
    /// panics.
    #[test]
    fn unknown_names_are_errors() {
        assert!(gpu_config("gpu").is_ok());
        assert!(gpu_config("gpu-nope").is_err());
        assert!(entry(TABLE, "synthetic-f32", Float).is_ok());
        assert!(entry(TABLE, "synthetic-f32", Int8).is_err());
        assert!(entry(TABLE, "not-in-the-table.gguf", Float).is_err());
    }

    /// The float runs keep the int8 coopmat K-quant GEMM off whatever a user layer set: their pin
    /// is what the resolver's order (level, then given order) picks over `INFR_TUNE` and `--set`
    /// turning it on. `tuning::tests::precedence::a_code_pin_wins_over_every_user_level` holds
    /// the resolver to the same order.
    #[test]
    fn the_float_runs_pin_the_int8_coopmat_gemm_off_over_the_user() {
        let user = EngineConfig::load_from_layers(&[
            infr_core::config::env::parse(&|k| {
                (k == "INFR_TUNE").then(|| "gemm_i8cm_kq.enabled=true".to_string())
            })
            .expect("environment layer"),
            infr_core::config::cli::parse_reporting(&infr_core::config::ConfigOverrides {
                sets: vec!["kernels.vulkan.tune.gemm_i8cm_kq.enabled=true".to_string()],
                ..Default::default()
            })
            .expect("command-line layer")
            .0,
        ]);
        for name in ["gpu-float", "gpu-float-nocoopmat"] {
            let mut ran = user.clone();
            (gpu_config(name).expect("a configuration").edit)(&mut ran);
            assert_eq!(
                ran.kernels.vulkan.tune.value_for("gemm_i8cm_kq.enabled"),
                Some("false"),
                "{name}"
            );
        }
    }

    /// A tuning pin overrides a user setting slot by slot, by the resolver's qualifier rule: an
    /// unqualified pin covers the user's qualified setting, a qualified pin covers only its own
    /// qualifier of the user's unqualified one, and a pin on another qualifier leaves the user's
    /// qualified setting alone.
    #[test]
    fn a_tuning_pin_overrides_by_qualifier_slot() {
        let user = |raw: &str| {
            EngineConfig::load_from_layers(&[infr_core::config::env::parse(&|k| {
                (k == "INFR_TUNE").then(|| raw.to_string())
            })
            .expect("environment layer")])
        };
        let over = |edit: fn(&mut EngineConfig), user: &EngineConfig| {
            overridden(&config("test", edit), user)
                .into_iter()
                .map(|o| (o.path, o.set, o.ran))
                .collect::<Vec<_>>()
        };
        let row = |slot: &str, set: &str, ran: &str| {
            (
                format!("kernels.vulkan.tune.{slot}"),
                set.to_string(),
                ran.to_string(),
            )
        };
        let unqualified: fn(&mut EngineConfig) =
            |c| c.kernels.vulkan.tune.pin("mmv_mw.decode_int8", "false");
        let on_q6k: fn(&mut EngineConfig) = |c| {
            c.kernels
                .vulkan
                .tune
                .pin("mmv_mw.decode_int8@q6_k", "false")
        };
        assert_eq!(
            over(unqualified, &user("mmv_mw.decode_int8@q6_k=true")),
            [row("mmv_mw.decode_int8@q6_k", "true", "false")]
        );
        assert_eq!(
            over(on_q6k, &user("mmv_mw.decode_int8=true")),
            [row("mmv_mw.decode_int8@q6_k", "true", "false")]
        );
        assert_eq!(over(on_q6k, &user("mmv_mw.decode_int8@q4_k=true")), []);
        assert_eq!(
            over(unqualified, &user("mmv_mw.decode_int8=true")),
            [row("mmv_mw.decode_int8", "true", "false")]
        );
    }

    /// What a configuration's edit writes over a setting is reported, with both values; a
    /// setting the edit leaves alone, one at its default, and one the edit sets to the same
    /// value are not.
    #[test]
    fn overridden_settings_are_the_ones_the_edit_wrote_over() {
        let over = |name: &str, user: &EngineConfig| -> Vec<(String, String, String)> {
            overridden(gpu_config(name).expect("a configuration"), user)
                .into_iter()
                .map(|o| (o.path, o.set, o.ran))
                .collect()
        };
        let default = EngineConfig::default();
        for c in GPU_CONFIGS {
            assert_eq!(overridden(c, &default), [], "{}", c.name);
        }
        let mut user = EngineConfig::default();
        user.device.ubatch = Some(77);
        kv_types(&mut user, "f16", "q4_0");
        user.kernels.vulkan.no_replay = true;
        assert_eq!(over("gpu", &user), []);
        assert_eq!(
            over("gpu-ub32", &user),
            [(
                "device.ubatch".to_string(),
                "77".to_string(),
                SMALL_UBATCH.to_string()
            )]
        );
        // The static run sets `no_replay` to what the user already has.
        assert_eq!(over("gpu-float-static", &user), []);
        // Both halves of the KV pair the user gave are replaced by the q8 pair.
        let kv = over("gpu-kv-q8-float", &user);
        let paths: Vec<&str> = kv.iter().map(|o| o.0.as_str()).collect();
        assert_eq!(paths, ["kv.type_k", "kv.type_v"], "{kv:?}");
        assert!(kv.iter().all(|o| o.1 != o.2), "{kv:?}");
        // An int8 route mask the user turned off is left as set by the int8-free runs, which turn
        // it off too.
        let mut user = EngineConfig::default();
        user.kernels.vulkan.mrow = false;
        assert_eq!(over("gpu-float", &user), []);
        // A user's tuning value is overridden only where the edit pins that same parameter: the
        // float runs pin `gemm_i8cm_kq.enabled` and leave `attn_flash.splits` in effect.
        let tuned = |raw: &str| {
            EngineConfig::load_from_layers(&[infr_core::config::env::parse(&|k| {
                (k == "INFR_TUNE").then(|| raw.to_string())
            })
            .expect("environment layer")])
        };
        let user = tuned("attn_flash.splits=2");
        assert_eq!(over("gpu-float", &user), []);
        let user = tuned("attn_flash.splits=2,gemm_i8cm_kq.enabled=true");
        assert_eq!(
            over("gpu-float", &user),
            [(
                "kernels.vulkan.tune.gemm_i8cm_kq.enabled".to_string(),
                "true".to_string(),
                "false".to_string()
            )]
        );
    }
}
