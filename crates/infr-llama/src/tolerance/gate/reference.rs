//! The CPU reference's side of the gate: its greedy runs on a case's prompts ([`Reference`]),
//! another backend forced along them, and the emulated reference of each forced run.

use super::evaluate::{classify_emulated_error, emulated_lines};
use super::{
    Case, DEEP_CANARY_TOKENS, EmulatedOutcome, Event, Log, N_DECODE, Scored, score_routing,
    try_score_phases,
};
use crate::seam::{DenoiseStep, ForcedLogits, ForcedOn, PrefillHead, Routing};
use crate::tolerance::emulated_runs;
use crate::tolerance::offsets::OffsetPhase;
use crate::tolerance::oracle::{Oracle, Query, RefCache};
use crate::tolerance::order_floor::OrderFloor;
use crate::tolerance::shadow::{self, ShadowClass, ShadowVerdict};
use crate::{EngineConfig, SeamModel};
use anyhow::{Context, Result, anyhow};
use infr_core::precision::PrecisionReport;
use infr_cpu::emulation::{Emulation, Refusal};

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
    forced_along_with_denoise(model, on, edit, head, reference, route, &[])
}

/// [`forced_along`] followed by canvas `denoise` steps, each conditioned on `reference`'s previous
/// step logits via `ScLogits::Supplied`.
pub fn forced_along_with_denoise(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    head: PrefillHead,
    reference: &ForcedLogits,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
) -> Result<ForcedLogits> {
    forced_along_with_denoise_and_residency(model, on, edit, head, reference, route, denoise, None)
}

/// [`forced_along_with_denoise`] reusing a resident backend from `residency` when provided.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the run"
)]
pub fn forced_along_with_denoise_and_residency(
    model: &SeamModel,
    on: ForcedOn,
    edit: impl FnOnce(&mut EngineConfig),
    head: PrefillHead,
    reference: &ForcedLogits,
    route: Option<&Routing>,
    denoise: &[DenoiseStep],
    residency: Option<&crate::residency::Residency>,
) -> Result<ForcedLogits> {
    let steps = reference.decode_rows();
    let p = reference.seq.len() - steps;
    let got = model
        .forced_logits_with_denoise_and_residency(
            on,
            edit,
            &reference.seq[..p],
            steps,
            head,
            route,
            denoise,
            reference.denoise_logits(),
            residency,
            |s, _| reference.seq[p + s],
        )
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

/// A case with its CPU reference's greedy run on each prompt, computed once for every
/// [`evaluate_with`] that scores against it, and every other reference run of the case's model
/// an evaluation asks for ([`Reference::oracle`]).
///
/// [`evaluate_with`]: super::evaluate_with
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
    ///
    /// [`super::oracle::Mode::On`]: crate::tolerance::oracle::Mode::On
    pub fn cached(case: &'a Case, cache: &'a RefCache) -> Result<Self> {
        Self::with_cache(case, Some(cache))
    }

    pub(super) fn with_cache(case: &'a Case, cache: Option<&'a RefCache>) -> Result<Self> {
        case.emulated_prompts.check(case.prompts.len())?;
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
        let n_steps = if case.denoise.is_empty() { N_DECODE } else { 1 };
        for (pi, ids) in case.prompts.iter().enumerate() {
            let q = Query {
                head: case.head(ids),
                ..Query::greedy(ids, n_steps)
            }
            .with_denoise(&case.denoise, None);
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
                ..Query::greedy(ids, n_steps)
            }
            .with_denoise(&case.denoise, None);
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
        let steps = run.decode_rows();
        let head = self.case.head(&run.seq[..run.seq.len() - steps]);
        let got = self
            .oracle
            .run(
                &Query::along(run, head, run.routing.as_ref(), Some(kv))
                    .with_denoise(&self.case.denoise, run.denoise_logits()),
            )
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
        if self.case.tail.is_some() && !self.case.deep_emulate {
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
            ShadowClass::near_tie_for_phase(report, OffsetPhase::Denoise),
        );
        let route_share = ShadowClass::route_near_tie_share(report);
        match table(report) {
            Ok(e) => self.emulated_scored(r, reference_run, g, e, kv, near, route_share),
            Err(refusal) => Ok(EmulatedOutcome::NotEmulated(format!(
                "the report is refused: {refusal}"
            ))),
        }
    }

    /// [`emulated_outcome_with`](Self::emulated_outcome_with), its outcome and shadow gate verdict
    /// logged under `label` beside `f32_scored`, the f32 reference's score of the same run: what
    /// [`evaluate_with`] does for each run under [`Comparison::emulated`] or
    /// [`GateMode::Emulated`].
    ///
    /// [`evaluate_with`]: super::evaluate_with
    /// [`Comparison::emulated`]: super::Comparison::emulated
    /// [`GateMode::Emulated`]: super::GateMode::Emulated
    #[expect(
        clippy::too_many_arguments,
        reason = "one GPU run and what it is scored with"
    )]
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
        let outcome = self.emulated_outcome_with(r, reference_run, g, kv, table)?;
        let shadow_verdict = match (&outcome, &g.precision) {
            (
                EmulatedOutcome::Scored {
                    scored,
                    offset,
                    f32_offset: _,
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
        log(Event::Values(&emulated_lines(label, f32_scored, &outcome)));
        log(Event::Values(&shadow_verdict.format_lines(label)));
        Ok((outcome, shadow_verdict))
    }

    /// [`emulated_outcome`](Self::emulated_outcome) for the table `emulation`, run at `g`'s graph
    /// shape through the oracle (so through the cache, keyed by the table). `near` is
    /// `(near_first, near_prefill, near_decode)` and `route_share` is the MoE routing near-tie
    /// multiple of `1 / n_experts`.
    ///
    /// `emulation` is run in every [`SumOrder`](infr_cpu::emulation::SumOrder) without its
    /// declared orders (each cached under its own key; `emulation`'s own sum order is replaced).
    /// The `Forward` run is the one the GPU run is scored against, unless `emulation` computes in
    /// a declared order ([`Emulation::computes_declared_orders`]): then that run, made besides
    /// these, is. Every pair of orders is scored against each other, and the largest KL of
    /// any pair at each row is the outcome's `floor`: how far one valid summation order and product
    /// contraction sits from another there, which the shadow gate allows a GPU row
    /// ([`OrderFloor`]). It costs an emulated reference run per order and prompt on a cold cache,
    /// and holds every order's logits until the pairs are scored.
    ///
    /// The floor applies to the float classes and to `Int8` on a float KV cache; an `Int8` phase on
    /// a quantized KV cache takes none, as the quantized-KV class does
    /// ([`ShadowClass::phase_takes_order_floor`]). A GPU run none of whose phases takes it has an
    /// empty floor and runs the scored reference alone, or, where that computes in a declared
    /// order, it and the f32 `Forward` run the log's second offset is taken from.
    #[expect(
        clippy::too_many_arguments,
        reason = "one GPU run, its emulation and the thresholds it is scored at"
    )]
    pub fn emulated_scored(
        &self,
        r: &ForcedLogits,
        reference_run: &ForcedLogits,
        g: &ForcedLogits,
        emulation: Emulation,
        kv: Option<(&str, &str)>,
        (near_first, near_prefill, near_decode, near_denoise): (f64, f64, f64, f64),
        route_share: f64,
    ) -> Result<EmulatedOutcome> {
        let steps = r.decode_rows();
        let head = self.case.head(&r.seq[..r.seq.len() - steps]);
        let q = Query::along(r, head, r.routing.as_ref(), kv)
            .with_denoise(&self.case.denoise, r.denoise_logits());
        // The floor's orders only feed the floor, which only some classes take.
        let floored = g
            .precision
            .as_ref()
            .is_none_or(ShadowClass::report_takes_order_floor);
        let runs = match emulated_runs::run(&self.oracle, &q, g.shape, emulation, floored) {
            Ok(runs) => runs,
            Err(e) => return classify_emulated_error(e),
        };
        let mut pairs = Vec::new();
        for (i, (a_order, a)) in runs.floor.iter().enumerate() {
            for (b_order, b) in &runs.floor[i + 1..] {
                let scored =
                    try_score_phases(a, b, near_first, near_prefill, near_decode, near_denoise)
                        .map_err(|e| {
                            anyhow!("the emulated summation orders cannot be scored: {e}")
                        })?;
                pairs.push(((*a_order, *b_order), scored));
            }
        }
        let floor = OrderFloor::from_pairs(pairs.iter().map(|(pair, s)| (*pair, s)));
        let run = runs.reference();
        let scored = try_score_phases(run, g, near_first, near_prefill, near_decode, near_denoise)
            .map_err(|e| anyhow!("the emulated run cannot be scored: {e}"))?;
        let offset = try_score_phases(
            reference_run,
            run,
            near_first,
            near_prefill,
            near_decode,
            near_denoise,
        )
        .map_err(|e| anyhow!("the emulated reference offset cannot be scored: {e}"))?;
        let f32_offset = runs
            .f32_forward_beside_computed()
            .map(|forward| {
                try_score_phases(
                    reference_run,
                    forward,
                    near_first,
                    near_prefill,
                    near_decode,
                    near_denoise,
                )
                .map(Box::new)
            })
            .transpose()
            .map_err(|e| anyhow!("the f32 emulated reference offset cannot be scored: {e}"))?;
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
            f32_offset,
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
    ///
    /// [`evaluate_with`]: super::evaluate_with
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
