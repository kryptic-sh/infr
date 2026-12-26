//! The evaluation itself: the forced runs scored row by row against the CPU reference
//! ([`evaluate_with`]), what was measured per run, and what failed.

use super::{
    Case, Device, EmulatedPrompts, Event, ForcedCall, GpuConfig, Live, Log, Overridden, Reference,
    entry, gpu_config, overridden,
};
use crate::seam::{EmulationRefused, ForcedLogits, ForcedOn};
use crate::tolerance::known_defects::{DeviceScope, KNOWN_DEFECTS, KnownDefect, RunEnv};
use crate::tolerance::order_floor::OrderFloor;
use crate::tolerance::shadow::{ShadowRunOutcome, ShadowVerdict};
use crate::tolerance::switch_over;
use crate::tolerance::{
    Check, Entry, FIRST_ROWS, MIN_TOP1_SCORED, PathClass, RouteScore, RunScore,
};
use PathClass::Int8;
use anyhow::{Result, anyhow};
use infr_core::precision::{MathClass, PrecisionReport};
use infr_cpu::emulation::{Emulation, Refusal};
use std::fmt::Write as _;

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
///
/// [`PrefillHead::LastOfChunk`]: crate::seam::PrefillHead::LastOfChunk
pub fn try_score(
    reference: &ForcedLogits,
    test: &ForcedLogits,
    near_steady: f64,
    near_first: f64,
) -> Result<Scored, String> {
    try_score_phases(reference, test, near_first, near_steady, near_steady)
}

/// [`try_score`] with independent near-tie thresholds for `first`, `prefill`, and `decode`: needed
/// by the shadow gate, where a run's prefill and decode phases may compute in different data types
/// with different near-tie exemptions.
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

/// What the emulated reference of one GPU run came to ([`Reference::emulated_outcome`]).
#[derive(Clone, Debug)]
pub enum EmulatedOutcome {
    /// The GPU run scored against the emulated reference (at the shadow data-type near-tie
    /// margins), beside the emulated reference's own offset from the f32 reference and any MoE
    /// routing comparison.
    Scored {
        scored: Box<Scored>,
        offset: Box<Scored>,
        /// Where the scored reference computes in an order the GPU declared, the offset to the
        /// f32 [`Forward`](infr_cpu::emulation::SumOrder::Forward) run too: what
        /// [`offset`](Self::Scored::offset) would be with no order declared, for the log.
        f32_offset: Option<Box<Scored>>,
        /// Each row's largest KL between any two of the emulated summation orders and product
        /// contractions: the shadow gate's `kl_max` floor.
        floor: Box<OrderFloor>,
        routing: Option<RouteScore>,
    },
    /// No emulated reference was made, and why: only the f32 reference's rows were taken.
    NotEmulated(String),
}

/// Which gate holds the forced runs' verdict in [`evaluate_with`] and [`check_cached`].
///
/// [`check_cached`]: super::check_cached
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GateMode {
    /// Hold each run to its `TABLE` / `DEEP_TABLE` row; when [`Comparison::emulated`] is set,
    /// evaluate and log the shadow whole-model gate beside the rows, whose failures are only
    /// logged.
    ///
    /// On a device switched over ([`switch_over::SWITCHED_DEVICES`]) the shadow gate replaces the
    /// rows, whatever [`Comparison::emulated`] says: each run is emulated, deep cases included,
    /// no limit of its row fails it, and what the shadow gate finds wrong or cannot score fails
    /// it unless a known-defect entry accounts for it. Also, a run with no prompt emulated and
    /// scored fails whatever the entries say. Deep cases check no known defects.
    #[default]
    TableWithShadow,
    /// Gate each run against its emulated CPU reference using the shadow gate's data-type bounds
    /// (used under opt-in YaRN, whose attention gain is not in `TABLE`). Non-YaRN `TABLE` row
    /// bounds do not fail the verdict; shadow failures, vacuous emulated checks, and
    /// missing emulation when a precision report is present do. On a switched device
    /// ([`switch_over::SWITCHED_DEVICES`]) every prompt that is not emulated fails, with or
    /// without a report, unless a known-defect entry accounts for it and another prompt of the
    /// run was emulated and scored.
    Emulated,
}

/// What one run of an evaluation measured.
#[derive(Clone, Debug)]
pub struct RunOutcome {
    /// The [`GPU_CONFIGS`] name and the class whose row the run was held to.
    ///
    /// [`GPU_CONFIGS`]: super::GPU_CONFIGS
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
    /// shadow whole-model gate outcome across the run's prompts.
    pub shadow: Option<ShadowRunOutcome>,
}

impl RunOutcome {
    /// Every limit the run was held to under its row, as `(phase, check)`, each
    /// with the worst value over the prompts: per phase (`first`, `prefill`, `decode`) the
    /// row's [`super::Tolerance::checks`], then for the two steady phases the count of positions
    /// above the near-tie margin (where the phase scored any), then a routed-expert model's
    /// routing. Each carries [`RunOutcome::row_binds`] as [`Check::binding`]. A binding check
    /// here fails exactly when [`evaluate_with`] recorded a failure for it; a check that does not
    /// bind is a measurement, and no failure is recorded for it. A row that could not be scored
    /// is a failure with no line here.
    ///
    /// # Panics
    ///
    /// If a score in `prompts` was not made at the row's near-tie margins, which
    /// [`evaluate_with`] makes them at.
    ///
    /// [`super::Tolerance::checks`]: crate::tolerance::Tolerance::checks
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
    /// ([`GateMode`]), a shadow bound or routing failure, which on a switched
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
    /// evaluate the shadow gate ([`RunOutcome::emulated`], [`RunOutcome::shadow`]). Forced on
    /// whenever `gate_mode` is [`GateMode::Emulated`], and on a switched device
    /// ([`switched`](Self::switched)).
    pub emulated: bool,
    /// The devices switched over, on which the shadow gate replaces the rows:
    /// [`switch_over::SWITCHED_DEVICES`] wherever a real device is judged. A test that stands a
    /// run in for a card's injects the list it means to test.
    pub switched: &'a [DeviceScope],
    /// Whether `TABLE` / `DEEP_TABLE` rows or the emulated gate decides the verdict.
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
/// entry's `first` bound, and the batched prefill's other rows and the decode rows each within
/// its `steady` bound; over a case, each of those two phases must score at least
/// [`MIN_TOP1_SCORED`] positions above the near-tie margin.
///
/// A routed-expert model is forced along the reference's expert selections too, and its own
/// selections are held to the entry's `route_near_tie` at every position and layer; over a case,
/// at least [`MIN_TOP1_SCORED`] of the reference's selections must clear that margin. A row
/// with a routing near tie and a run without a routing, or the reverse, is a failure.
///
/// An error is a run that could not be made (the device, the model), a run naming no
/// configuration, or a class the table has no row of for the model; never a crossed limit.
///
/// [`GPU_CONFIGS`]: super::GPU_CONFIGS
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
    seen: impl FnMut(usize, &str, &ForcedLogits, Option<&Scored>),
    adjust_run: impl FnMut(usize, &str, &mut ForcedLogits),
    table_builder: impl FnMut(&PrecisionReport) -> Result<Emulation, Refusal>,
    log: Log,
) -> Result<Evaluation> {
    let live = Live {
        model: &cmp.test.model,
        on: cmp.on,
    };
    evaluate_on(
        defects,
        cmp,
        &live,
        runs,
        seen,
        adjust_run,
        table_builder,
        log,
    )
}

/// [`evaluate_against`] with the runs under test taken from `device`.
#[expect(
    clippy::too_many_arguments,
    reason = "one evaluation's inputs, its table and its device"
)]
pub(super) fn evaluate_on(
    defects: &[KnownDefect],
    cmp: &Comparison,
    device: &dyn Device,
    runs: &[(&str, PathClass)],
    mut seen: impl FnMut(usize, &str, &ForcedLogits, Option<&Scored>),
    mut adjust_run: impl FnMut(usize, &str, &mut ForcedLogits),
    mut table_builder: impl FnMut(&PrecisionReport) -> Result<Emulation, Refusal>,
    log: Log,
) -> Result<Evaluation> {
    refuse_left_out(cmp.gate_mode, cmp.key, cmp.reference.case)?;
    let mut outcomes = start_outcomes(cmp, runs)?;
    let mut states: Vec<RunState> = runs.iter().map(|_| RunState::default()).collect();
    let mut evaluator = Evaluator {
        cmp: *cmp,
        device,
        defects,
        findings: Findings::default(),
        seen: &mut seen,
        adjust_run: &mut adjust_run,
        table_builder: &mut table_builder,
        log,
    };
    for (pi, (ids, r)) in cmp
        .reference
        .case
        .prompts
        .iter()
        .zip(&cmp.reference.runs)
        .enumerate()
    {
        for ((&(name, class), outcome), state) in runs.iter().zip(&mut outcomes).zip(&mut states) {
            let label = format!(
                "{} {name} ({class:?}) prompt {pi} ({} tokens)",
                cmp.key,
                ids.len()
            );
            let at = PromptRun {
                pi,
                ids,
                r,
                name,
                class,
                label,
            };
            evaluator.run_prompt(&at, outcome, state)?;
        }
    }
    for (o, state) in outcomes.iter_mut().zip(&mut states) {
        if !evaluator.run_emulated() && !state.switched {
            continue;
        }
        let (shadow, check_known) = evaluator.finish_shadow(&o.name, state);
        if state.switched {
            switch_over::bind(
                &o.name,
                &shadow,
                check_known,
                &mut evaluator.findings.failures,
                &mut evaluator.findings.bound_failures,
                &mut evaluator.findings.not_exercised,
            );
        } else if evaluator.gates_on_emulation() {
            evaluator.bind_shadow(&o.name, state, &shadow, check_known);
        }
        if evaluator.gates_on_emulation() {
            for s in &shadow.known_defects.stale_defects {
                evaluator.findings.failures.push(s.summary());
            }
        }
        o.shadow = Some(shadow);
    }
    if evaluator.table_binds() {
        evaluator.check_routing_vacuity(&outcomes);
        evaluator.check_phase_vacuity(&outcomes);
    }
    evaluator.note_int8_off(&outcomes, &states);
    let Findings {
        failures,
        bound_failures,
        not_exercised,
    } = evaluator.findings;
    Ok(Evaluation {
        runs: outcomes,
        failures,
        bound_failures,
        not_exercised,
    })
}

/// Refuse a case that leaves prompts out of its emulation where [`GateMode::Emulated`] gates:
/// no table row binds there, so those prompts would be held to nothing.
pub(super) fn refuse_left_out(gate_mode: GateMode, key: &str, case: &Case) -> Result<()> {
    let EmulatedPrompts::Only { indices, why } = case.emulated_prompts else {
        return Ok(());
    };
    let all = (0..case.prompts.len()).all(|pi| case.emulated_prompts.left_out(pi).is_none());
    anyhow::ensure!(
        gate_mode != GateMode::Emulated || all,
        "{key}: the case emulates only prompts {indices:?} ({why}), and under the emulated gate \
         (an opt-in YaRN rope) no table row binds, so its other prompts would be held to \
         nothing. Run it without the INFR_ROPE_* variables, or set the case's emulated_prompts \
         to EmulatedPrompts::All and allow for the time"
    );
    Ok(())
}

/// Refuse, on a switched device, a run the shadow gate would hold only a part of: no table row
/// binds there, so the prompts a case leaves out of its emulation and a canvas step, which the
/// gate scores no phase of, would be held to nothing.
fn refuse_unheld(key: &str, case: &Case, g: &ForcedLogits) -> Result<()> {
    if let EmulatedPrompts::Only { indices, why } = case.emulated_prompts {
        anyhow::ensure!(
            (0..case.prompts.len()).all(|pi| case.emulated_prompts.left_out(pi).is_none()),
            "{key}: the case emulates only prompts {indices:?} ({why}), and on a switched card \
             no table row binds, so its other prompts would be held to nothing. Run it on \
             another card, or set the case's emulated_prompts to EmulatedPrompts::All and allow \
             for the time"
        );
    }
    anyhow::ensure!(
        g.precision.as_ref().is_none_or(|p| p.denoise.is_empty()),
        "{key}: the run took canvas denoise steps, which the shadow gate does not score, and on \
         a switched card no table row binds"
    );
    Ok(())
}

/// What one run of an evaluation keeps across the prompts, beside its [`RunOutcome`].
#[derive(Default)]
struct RunState {
    /// An Int8-class run that scored no int8-activation kernel.
    int8_off: bool,
    /// Whether the run is on a switched device.
    switched: bool,
    /// The shadow verdict of every scored prompt while runs are emulated, `NotEmulated` ones
    /// included, under the prompt's index.
    shadow_prompts: Vec<(usize, ShadowVerdict)>,
    /// Whether any prompt reported precision.
    saw_precision: bool,
    /// The backend's device and capability environment, for known-defect scoping.
    run_env: Option<RunEnv>,
    /// Under emulated gating, why the latest prompt that was not emulated was not.
    last_not_emulated: Option<String>,
}

/// The lists of an [`Evaluation`] that say what failed and what was not exercised.
#[derive(Default)]
struct Findings {
    failures: Vec<String>,
    bound_failures: Vec<String>,
    not_exercised: Vec<String>,
}

impl Findings {
    /// Record a crossed bound, which is a failure too.
    fn bound_failure(&mut self, f: String) {
        self.bound_failures.push(f.clone());
        self.failures.push(f);
    }
}

/// One prompt of one run.
struct PromptRun<'a> {
    pi: usize,
    ids: &'a [u32],
    /// The CPU reference's run of the prompt.
    r: &'a ForcedLogits,
    name: &'a str,
    class: PathClass,
    /// What the logged values of this prompt and run are headed with.
    label: String,
}

/// [`evaluate_with_emulation`]'s `seen` hook.
type Seen<'a> = &'a mut dyn FnMut(usize, &str, &ForcedLogits, Option<&Scored>);
/// [`evaluate_with_emulation`]'s `adjust_run` hook.
type AdjustRun<'a> = &'a mut dyn FnMut(usize, &str, &mut ForcedLogits);
/// [`evaluate_with_emulation`]'s `table_builder` hook.
type TableBuilder<'a> = &'a mut dyn FnMut(&PrecisionReport) -> Result<Emulation, Refusal>;

/// What the steps of one evaluation read and write.
struct Evaluator<'a> {
    cmp: Comparison<'a>,
    device: &'a dyn Device,
    /// The known-defect table the runs' shadow outcomes are classified against.
    defects: &'a [KnownDefect],
    findings: Findings,
    seen: Seen<'a>,
    adjust_run: AdjustRun<'a>,
    table_builder: TableBuilder<'a>,
    log: Log<'a>,
}

impl Evaluator<'_> {
    /// Whether the table's rows decide the verdict, on a device not switched over.
    fn table_binds(&self) -> bool {
        self.cmp.gate_mode == GateMode::TableWithShadow
    }

    /// Whether the emulated reference's gate decides the verdict.
    fn gates_on_emulation(&self) -> bool {
        self.cmp.gate_mode == GateMode::Emulated
    }

    /// Whether runs are scored against their emulated reference too.
    fn run_emulated(&self) -> bool {
        self.cmp.emulated || self.gates_on_emulation()
    }

    /// Force one prompt through one run's configuration, then score, log and judge it.
    fn run_prompt(
        &mut self,
        at: &PromptRun,
        outcome: &mut RunOutcome,
        state: &mut RunState,
    ) -> Result<()> {
        let PromptRun {
            pi,
            ids,
            r,
            name,
            class,
            ..
        } = *at;
        let config = gpu_config(name)?;
        let &GpuConfig { reference_kv, .. } = config;
        let entry = outcome.entry;
        let reference = self.cmp.reference;
        let reference_run = match reference_kv {
            None => r.clone(),
            Some(kv) => reference.along_kv(r, kv)?,
        };
        let mut g = self.device.forced(&ForcedCall {
            config,
            head: reference.case.head(ids),
            along: r,
        })?;
        (self.adjust_run)(pi, name, &mut g);
        // Read off the run's device facts, which a run without a precision report has too.
        state.switched |= switch_over::is_switched(&RunEnv::from_forced(&g), self.cmp.switched);
        let switched = state.switched;
        outcome.row_binds &= !switched;
        if switched {
            refuse_unheld(self.cmp.key, reference.case, &g)?;
        }
        if let Some(line) = tail_without_boundary(name, pi, &g) {
            self.findings.not_exercised.push(line);
        }
        state.int8_off |= without_int8_kernels(self.cmp.on, class, &g);
        self.report_precision(at, &g, outcome, state);
        self.judge_routing(at, &g, switched, outcome)?;
        let s = match try_score(
            &reference_run,
            &g,
            entry.steady.near_tie,
            entry.first.near_tie,
        ) {
            Ok(s) => s,
            Err(e) => {
                (self.seen)(pi, name, &g, None);
                self.findings
                    .failures
                    .push(format!("{name} prompt {pi}: {e}"));
                outcome.prompts.push(None);
                return Ok(());
            }
        };
        (self.seen)(pi, name, &g, Some(&s));
        self.judge_phases(at, &s, switched, outcome.row_binds, entry);
        let emulates = self.run_emulated() || switched;
        let left_out = reference.case.emulated_prompts.left_out(pi);
        if let Some(why) = left_out.filter(|_| emulates) {
            self.note_left_out(at, why);
        } else if emulates {
            let (emulated, shadow_verdict) = reference.emulate_logged(
                reference.case.deep_emulate || switched,
                switched,
                &at.label,
                r,
                &reference_run,
                &g,
                reference_kv,
                &s,
                &mut self.table_builder,
                &mut *self.log,
            )?;
            // A switched device's refusals are bound after the prompts, with the known defects
            // that may account for them.
            if self.gates_on_emulation() && !switched {
                self.note_not_emulated(at, &emulated, &g, state);
            }
            outcome.emulated.push((pi, emulated));
            state.shadow_prompts.push((pi, shadow_verdict));
        }
        merge_steady(outcome, &s);
        outcome.prompts.push(Some(s));
        Ok(())
    }

    /// Say that a prompt the case leaves out of its emulation has no shadow verdict: in the log
    /// for each run, and once among what was not exercised.
    fn note_left_out(&mut self, at: &PromptRun, why: &str) {
        (self.log)(Event::Values(&format!(
            "{}, shadow: LEFT_OUT ({why})\n",
            at.label
        )));
        let line = format!(
            "{} prompt {} ({} tokens): not emulated, so no run has a shadow verdict for it: {why}",
            self.cmp.key,
            at.pi,
            at.ids.len()
        );
        if !self.findings.not_exercised.contains(&line) {
            self.findings.not_exercised.push(line);
        }
    }

    /// Log what the run's dispatches computed in and merge it into the run's report.
    fn report_precision(
        &mut self,
        at: &PromptRun,
        g: &ForcedLogits,
        outcome: &mut RunOutcome,
        state: &mut RunState,
    ) {
        let Some(om) = &g.precision else { return };
        state.saw_precision = true;
        state.run_env = Some(RunEnv::from_forced(g));
        (self.log)(Event::Values(&format!("{}, precision:\n{om}", at.label)));
        match &mut outcome.precision {
            Some(m) => m.merge(om),
            slot => *slot = Some(om.clone()),
        }
    }

    /// Score, log and judge a routed-expert model's own selections, merged into the run's.
    fn judge_routing(
        &mut self,
        at: &PromptRun,
        g: &ForcedLogits,
        switched: bool,
        outcome: &mut RunOutcome,
    ) -> Result<()> {
        let PromptRun {
            pi, r, name, class, ..
        } = *at;
        let table = self.cmp.table;
        match (outcome.entry.route_near_tie, g.routing.is_some()) {
            (Some(near), true) => {
                let rs = score_routing(r, g, near)
                    .map_err(|e| anyhow!("{name} prompt {pi} routing: {e}"))?
                    .ok_or_else(|| {
                        anyhow!("{name} prompt {pi} routing: the reference read back none")
                    })?;
                (self.log)(Event::Values(&format!(
                    "{}:\n{}{}",
                    at.label,
                    rs.report(),
                    switch_over::row_note(switched, &rs.violations())
                )));
                if outcome.row_binds {
                    for v in rs.violations() {
                        self.findings
                            .bound_failure(format!("{name} prompt {pi} routing: {v}"));
                    }
                }
                match &mut outcome.routing {
                    Some(m) => m.merge(&rs),
                    slot => *slot = Some(rs),
                }
            }
            (None, false) => {}
            (near, _) => self.findings.failures.push(format!(
                "{name} prompt {pi} routing: the {table} {class:?} row has {} routing near \
                 tie and the run has {} routing",
                if near.is_some() { "a" } else { "no" },
                if near.is_some() { "no" } else { "a" },
            )),
        }
        Ok(())
    }

    /// Log each scored phase and, where the row binds, judge it against the row.
    fn judge_phases(
        &mut self,
        at: &PromptRun,
        s: &Scored,
        switched: bool,
        row_binds: bool,
        entry: &Entry,
    ) {
        let PromptRun { pi, name, .. } = *at;
        for (phase, ps) in s.phases() {
            if ps.positions == 0 {
                continue;
            }
            let tol = if phase == "first" {
                &entry.first
            } else {
                &entry.steady
            };
            (self.log)(Event::Values(&format!(
                "{}, {phase}:\n{}{}",
                at.label,
                ps.report(),
                switch_over::row_note(switched, &tol.violations(ps))
            )));
            if row_binds {
                for v in tol.violations(ps) {
                    self.findings
                        .bound_failure(format!("{name} prompt {pi} {phase}: {v}"));
                }
            }
        }
    }

    /// Under emulated gating, record a prompt that was not emulated: broken precision reports
    /// fail, anything else was not exercised.
    fn note_not_emulated(
        &mut self,
        at: &PromptRun,
        emulated: &EmulatedOutcome,
        g: &ForcedLogits,
        state: &mut RunState,
    ) {
        let PromptRun { pi, name, .. } = *at;
        let EmulatedOutcome::NotEmulated(why) = emulated else {
            return;
        };
        state.last_not_emulated = Some(why.clone());
        if let Some(report) = &g.precision {
            if report.inconsistent().next().is_some() || report.untagged().next().is_some() {
                self.findings.failures.push(format!(
                    "{name} prompt {pi}: emulation refused on broken precision \
                     report ({why})"
                ));
            } else {
                self.findings.not_exercised.push(format!(
                    "{name} prompt {pi}: not emulated under emulated gating \
                     ({why})"
                ));
            }
        } else {
            self.findings.not_exercised.push(format!(
                "{name} prompt {pi}: backend reported no precision, so emulated \
                 gating was not exercised"
            ));
        }
    }

    /// The run's shadow outcome over its prompts, its known-defect lines logged, and whether
    /// known defects were checked.
    fn finish_shadow(&mut self, name: &str, state: &mut RunState) -> (ShadowRunOutcome, bool) {
        let case = self.cmp.reference.case;
        // Known-defect matching and staleness apply only when the run reported precision (so
        // Metal `precision: None` skips Vulkan defects cleanly) and is not a deep case
        // (`KNOWN_DEFECTS` entries are calibrated and staleness-checked on the short-prompt
        // suite, so deep cases keep it off even when `Case::deep_emulate` is enabled).
        let check_known = state.saw_precision && case.tail.is_none();
        let shadow = ShadowRunOutcome::finalize_against(
            self.defects,
            self.cmp.table,
            name,
            state.run_env.as_ref(),
            std::mem::take(&mut state.shadow_prompts),
            case.batched_prefill,
            check_known,
        );
        if let Some(lines) = shadow.format_known_defect_lines(&format!("{} {name}", self.cmp.key)) {
            (self.log)(Event::Values(&lines));
        }
        (shadow, check_known)
    }

    /// Hold the run to its shadow outcome, as [`GateMode::Emulated`] does.
    fn bind_shadow(
        &mut self,
        name: &str,
        state: &RunState,
        shadow: &ShadowRunOutcome,
        check_known: bool,
    ) {
        let case = self.cmp.reference.case;
        let deep_skipped = case.tail.is_some() && !case.deep_emulate;
        if shadow.emulated_prompts == 0 {
            if state.saw_precision
                && !deep_skipped
                && (!shadow.known_defects.unexpected_not_emulated.is_empty()
                    || shadow.known_defects.matched_known.is_empty())
            {
                let why = state
                    .last_not_emulated
                    .as_deref()
                    .unwrap_or("no emulated score produced");
                self.findings.failures.push(format!(
                    "{name}: no prompt could be emulated under emulated gating ({why})"
                ));
            }
        } else {
            let bound = if check_known {
                &shadow.known_defects.unexpected_bound_failures
            } else {
                &shadow.bound_failures
            };
            for f in bound {
                self.findings.bound_failure(f.clone());
            }
            for f in &shadow.vacuity_failures {
                self.findings.failures.push(f.clone());
            }
        }
    }

    /// Fail each run whose routing check scored too few selections to mean anything.
    fn check_routing_vacuity(&mut self, outcomes: &[RunOutcome]) {
        for o in outcomes {
            if let Some(rs) = o.routing.as_ref().filter(|rs| rs.scored < MIN_TOP1_SCORED) {
                let f = format!(
                    "{} routing: only {} of {} selections clear the {:.3e} near tie (at least \
                     {MIN_TOP1_SCORED} needed, or the routing check is vacuous)",
                    o.name, rs.scored, rs.calls, rs.near_tie
                );
                self.vacuous(o.row_binds, f);
            }
        }
    }

    /// Fail each steady phase whose top-1 check scored too few positions to mean anything.
    fn check_phase_vacuity(&mut self, outcomes: &[RunOutcome]) {
        for o in outcomes {
            for (phase, ps) in [("prefill", &o.prefill), ("decode", &o.decode)] {
                // No score: every prompt's row of this run failed to score, each a failure above.
                let Some(ps) = ps else { continue };
                if ps.top1_scored < MIN_TOP1_SCORED {
                    let f = format!(
                        "{} {phase}: only {} of {} positions clear the {}-nat near-tie margin \
                         (at least {MIN_TOP1_SCORED} needed, or the top-1 check is vacuous)",
                        o.name, ps.top1_scored, ps.positions, ps.near_tie
                    );
                    self.vacuous(o.row_binds, f);
                }
            }
        }
    }

    /// A row's check that scored too few positions, `f`: a failure where the row binds, else
    /// only logged.
    fn vacuous(&mut self, row_binds: bool, f: String) {
        if row_binds {
            self.findings.failures.push(f);
        } else {
            (self.log)(Event::Values(&format!(
                "{} {}",
                self.cmp.key,
                switch_over::not_binding(&f)
            )));
        }
    }

    /// Note each run that scored no int8-activation kernel.
    fn note_int8_off(&mut self, outcomes: &[RunOutcome], states: &[RunState]) {
        // A device or a setting that leaves a run without one int8-activation kernel scores such
        // a configuration on the float kernels, so its Int8 row is met without one int8 kernel
        // being scored.
        for (o, _) in outcomes.iter().zip(states).filter(|&(_, s)| s.int8_off) {
            self.findings.not_exercised.push(format!(
                "{}: ran without an int8-activation kernel (the dispatch report it records, \
                 where it records one, names none: `caps.i8_dot` off — `kernels.vulkan.i8_dot`, \
                 or a device without the dot — or every int8 route off by tuning, `gemm.mmq` and \
                 `mmv_mrow.enabled` and `moe.int8_experts` and `mmv_decode.enabled` and \
                 `mmv_mw.decode_int8@dtype`), so its Int8 row scored the float kernels, not the \
                 int8 ones",
                o.name
            ));
        }
    }
}

/// An empty [`RunOutcome`] per run, holding the row it is held to.
fn start_outcomes(cmp: &Comparison, runs: &[(&str, PathClass)]) -> Result<Vec<RunOutcome>> {
    let mut outcomes = Vec::with_capacity(runs.len());
    for &(name, class) in runs {
        outcomes.push(RunOutcome {
            name: name.to_string(),
            class,
            entry: entry(cmp.reference.case.rows(), cmp.table, class)?,
            row_binds: cmp.gate_mode == GateMode::TableWithShadow,
            overridden: overridden(gpu_config(name)?, cmp.test.model.engine_config()),
            prompts: Vec::new(),
            prefill: None,
            decode: None,
            routing: None,
            precision: None,
            emulated: Vec::new(),
            shadow: None,
        });
    }
    Ok(outcomes)
}

/// Merge one prompt's batched prefill and decode scores into the run's.
fn merge_steady(o: &mut RunOutcome, s: &Scored) {
    for (slot, ps) in [(&mut o.prefill, &s.prefill), (&mut o.decode, &s.decode)] {
        match slot {
            Some(m) => m.merge(ps),
            None => *slot = Some(ps.clone()),
        }
    }
}

/// What a failed emulated run is: [`EmulatedOutcome::NotEmulated`] when the table refused it
/// ([`EmulationRefused`], however many contexts wrap it), and otherwise an error, since a cache
/// that fails or disagrees, or a defect in the run, is not something the report may skip.
pub(super) fn classify_emulated_error(e: anyhow::Error) -> Result<EmulatedOutcome> {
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
pub(super) fn emulated_lines(
    label: &str,
    switched: bool,
    f32_scored: &Scored,
    outcome: &EmulatedOutcome,
) -> String {
    let (scored, offsets) = match outcome {
        EmulatedOutcome::Scored {
            scored,
            offset,
            f32_offset,
            ..
        } => (scored, f32_offset.as_ref().map(|plain| (offset, plain))),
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
        let _ = writeln!(
            out,
            "{label}, {phase}: distance from the GPU, f32 reference against emulated reference:"
        );
        for (name, f, e) in [
            ("KL", &f32_ps.kl, &emu_ps.kl),
            ("logit dev", &f32_ps.logit_dev, &emu_ps.logit_dev),
        ] {
            let _ = writeln!(
                out,
                "  {name:<10} worst f32 {:>12.6e} emulated {:>12.6e}  mean f32 {:>12.6e} \
                 emulated {:>12.6e}",
                f.worst.value,
                e.worst.value,
                f.mean(),
                e.mean()
            );
        }
    }
    if let Some((computed, plain)) = offsets {
        out.push_str(&offset_lines(label, computed, plain));
    }
    out
}

/// For an emulated reference computing in a declared order, its offset from the f32 reference
/// beside the offset the f32 `Forward` run has: the shadow bounds are a multiple of the first.
fn offset_lines(label: &str, computed: &Scored, plain: &Scored) -> String {
    let mut out = String::new();
    for ((phase, computed), (_, plain)) in computed.phases().into_iter().zip(plain.phases()) {
        if computed.positions == 0 {
            continue;
        }
        let _ = writeln!(
            out,
            "{label}, {phase}: offset from the f32 reference, computed in the declared order \
             against f32 Forward:"
        );
        for (name, c, p) in [
            ("KL", &computed.kl, &plain.kl),
            ("logit dev", &computed.logit_dev, &plain.logit_dev),
        ] {
            let _ = writeln!(
                out,
                "  {name:<10} worst declared {:>12.6e} f32 {:>12.6e}  mean declared {:>12.6e} \
                 f32 {:>12.6e}",
                c.worst.value,
                p.worst.value,
                c.mean(),
                p.mean()
            );
        }
    }
    out
}

/// For a run `g` that scored a tail of its prompt ([`PrefillHead::From`]), the line saying it did
/// not score a chunk's first row appended onto the cache before it, when its chunk height put no
/// chunk boundary inside the tail; `None` when one did, or when the run scored no tail.
///
/// [`PrefillHead::From`]: crate::seam::PrefillHead::From
pub(super) fn tail_without_boundary(name: &str, pi: usize, g: &ForcedLogits) -> Option<String> {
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
pub(super) fn without_int8_kernels(on: ForcedOn, class: PathClass, g: &ForcedLogits) -> bool {
    let has_int8 = match &g.precision {
        Some(p) => [&p.prefill, &p.decode]
            .iter()
            .any(|ph| ph.linear.iter().any(|m| m.class() == MathClass::Int8)),
        None => g.i8_dot,
    };
    on == ForcedOn::Vulkan && class == Int8 && !has_int8
}
