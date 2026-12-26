//! The gate's two halves put together ([`check`], [`check_cached`], [`check_on`]): the forced
//! runs and the greedy check, and the [`Verdict`] they come to.

use super::evaluate::refuse_left_out;
use super::{
    Case, Comparison, Device, Evaluation, Event, ForcedCall, GateMode, Live, Log, Reference,
    evaluate_on, gpu_config,
};
use crate::seam::ForcedOn;
use crate::tolerance::PathClass;
use crate::tolerance::greedy::{GreedyOutcome, ask_greedy, greedy_on};
use crate::tolerance::known_defects::KNOWN_DEFECTS;
use crate::tolerance::oracle::RefCache;
use crate::tolerance::switch_over;
use anyhow::{Context, Result};
use infr_cpu::emulation::Emulation;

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

    /// The part of [`Verdict::failures`] that is a comparison with a bound: a metric of a run past
    /// its row's limit (or past the emulated shadow bound where the shadow gate binds,
    /// [`GateMode`], which on a switched device replaces the row's), an expert selection
    /// off the reference's, or a greedy token off the reference's.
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

    /// Stale known-defect entries across every run of this verdict (entries applicable to `(model,
    /// config, env)` whose run no longer failed).
    pub fn stale_known_defects(&self) -> Vec<String> {
        self.forced
            .runs
            .iter()
            .filter_map(|r| r.shadow.as_ref())
            .flat_map(|s| s.known_defects.stale_defects.iter().map(|d| d.summary()))
            .collect()
    }

    /// Unexpected shadow failures across every run of this verdict (failures and `NotEmulated`
    /// refusals not accounted for by any applicable entry in `KNOWN_DEFECTS`).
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

/// The gate: on every prompt, each of `runs` on the Vulkan device of `test`'s engine configuration
/// must (on a device not switched over,
/// [`switch_over::SWITCHED_DEVICES`](crate::tolerance::switch_over::SWITCHED_DEVICES)) be within
/// the tolerance table's entry for (`table`, its class) of the CPU reference of `reference`
/// ([`evaluate_with`](super::evaluate_with)), the reference's prefill rows must be what the case
/// says of its model ([`Reference::check_prefill`]), and the greedy check
/// ([`greedy`](crate::tolerance::greedy::greedy)) must hold the chained and the replayed decode,
/// which no forced run exercises, to the per-token path, and the greedy tokens to the reference.
/// `key` labels the logged events: every measured value, and the time each half took. What a pass
/// does not cover on this model and device (a device that does not chain, a model with no batched
/// prefill) is in the verdict's [`not_exercised`](Verdict::not_exercised).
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
///
/// [`runs_for`]: super::runs_for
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
    let live = Live {
        model: &test.model,
        on: ForcedOn::Vulkan,
    };
    check_on(&live, key, table, reference, test, runs, cache, log)
}

/// [`check_cached`] with the runs under test taken from `device`, which stands for the Vulkan
/// device of `test`'s engine configuration.
#[expect(
    clippy::too_many_arguments,
    reason = "what [`check_cached`] is given, and the device"
)]
pub fn check_on(
    device: &dyn Device,
    key: &str,
    table: &str,
    reference: &Case,
    test: &Case,
    runs: &[(&str, PathClass)],
    cache: Option<&RefCache>,
    log: Log,
) -> Result<Verdict> {
    let t0 = std::time::Instant::now();
    let gate_mode = gate_mode_of(test);
    // Ahead of the reference, whose runs take far longer than the refusal.
    refuse_left_out(gate_mode, key, reference)?;
    let reference = Reference::with_cache(reference, cache)?;
    let cmp = Comparison {
        key,
        table,
        reference: &reference,
        test,
        on: ForcedOn::Vulkan,
        emulated: true,
        gate_mode,
        switched: switch_over::SWITCHED_DEVICES,
    };
    let mut forced = evaluate_on(
        KNOWN_DEFECTS,
        &cmp,
        device,
        runs,
        |_, _, _, _| {},
        |_, _, _| {},
        Emulation::from_report,
        &mut *log,
    )?;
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
        greedy_on(device, key, table, &reference, test, runs, &mut *log)?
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

/// The gate that holds `test`'s runs: the table's rows, or the emulated reference's bounds under
/// an opt-in rope, which the rows were not measured with.
fn gate_mode_of(test: &Case) -> GateMode {
    if test.model.engine_config().rope.scaling == infr_core::config::RopeScaling::File {
        GateMode::TableWithShadow
    } else {
        GateMode::Emulated
    }
}

/// Ask `device` every run [`check_on`] may ask of it for `reference`, `test` and `runs`, and
/// judge none: what a device has to have saved for a check made of it later. The KV context a
/// deep case is sized by is not among them; its caller asks it. A case that [`check_on`] refuses
/// for the prompts it leaves out of its emulation is refused here too, before the device is used.
pub fn ask_on(
    device: &dyn Device,
    key: &str,
    reference: &Reference,
    test: &Case,
    runs: &[(&str, PathClass)],
) -> Result<()> {
    refuse_left_out(gate_mode_of(test), key, reference.case)?;
    for (pi, (ids, along)) in reference
        .case
        .prompts
        .iter()
        .zip(&reference.runs)
        .enumerate()
    {
        for &(name, _) in runs {
            device
                .forced(&ForcedCall {
                    config: gpu_config(name)?,
                    head: reference.case.head(ids),
                    along,
                })
                .with_context(|| format!("{name} prompt {pi}"))?;
        }
    }
    // A deep case runs no greedy check.
    if test.tail.is_none() {
        ask_greedy(device, test, runs)?;
    }
    Ok(())
}
