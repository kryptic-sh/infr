//! The devices on which the shadow gate replaces the tolerance rows.
//!
//! On a listed device no limit of `TABLE` or `DEEP_TABLE` fails a run: they are measured, logged
//! and marked as not binding. The shadow gate alone holds the run, under either
//! [`super::gate::GateMode`], and what it cannot score fails unless a
//! [`super::known_defects::KNOWN_DEFECTS`] entry accounts for it (the owner's decision of
//! 2026-12-22). No entry makes a run pass that had no prompt emulated and scored. Harness faults
//! and the greedy check bind as everywhere. Every other device is held to its rows, its shadow
//! failures only logged.
//!
//! The cooperative-matrix class is part of a device's key, beside architecture and driver: the
//! sweeps of the [`CANDIDATE_DEVICES`] ran without the matrices, and a run with them takes other
//! float kernels, so their evidence does not carry over. The rest of the key narrows each entry:
//! the Xe1 one takes every integrated Xe1 under ANV, of which one was swept, and so not Arc
//! Alchemist, which shares the bucket; the NVIDIA one takes the MX550's device id, not another
//! pre-Turing card. Every other card stays advisory until it is swept.

use super::known_defects::{DeviceScope, MX550_ID, RunEnv};
use super::shadow::{ShadowRunOutcome, ShadowVerdict};

/// The devices switched over, each keyed as a known-defect scope is. None is yet:
/// [`CANDIDATE_DEVICES`] are the ones prepared for it.
///
/// Being listed means that `gate::evaluate_with`, given this list as its
/// [`Comparison::switched`](super::gate::Comparison::switched), holds a run on the device to the
/// shadow gate instead of its row, so the `gpu_seam_tolerance_*` and `gpu_deep_tolerance_*` tests
/// and `infr tune check` all do.
///
/// A run on a listed device with no prompt emulated and scored fails, even when `KNOWN_DEFECTS`
/// entries account for every refusal.
///
/// A device is added only once a sweep of it at default tuning leaves no unexpected cell: each
/// one fixed, or entered in `KNOWN_DEFECTS`. An entry covers every card of its key, not only the
/// card swept.
pub const SWITCHED_DEVICES: &[DeviceScope] = &[];

/// The keys of the cards prepared for the switch: what [`SWITCHED_DEVICES`] lists once they are
/// switched. The tests of a switched card's gate inject this list.
pub const CANDIDATE_DEVICES: &[DeviceScope] = &[
    // An integrated Xe1 under Mesa ANV.
    device("IntelXe1", "INTEL_OPEN_SOURCE_MESA", None, Some(true)),
    // The MX550 under the proprietary driver.
    device(
        "NvidiaPreTuring",
        "NVIDIA_PROPRIETARY",
        Some(MX550_ID),
        None,
    ),
];

// `i8_dot` is open, unlike in the two cards' known-defect scopes: `gpu-float*` turns it off.
const fn device(
    arch: &'static str,
    driver: &'static str,
    device_id: Option<u32>,
    integrated: Option<bool>,
) -> DeviceScope {
    DeviceScope::Targeted {
        coopmat: Some(false),
        i8_dot: None,
        float_coopmat: None,
        quant_coopmat: None,
        coopmat_fresh_acc: None,
        arch: Some(arch),
        driver: Some(driver),
        device_id,
        integrated,
    }
}

/// Whether the shadow gate replaces the tolerance rows on a run executed in `env`, with `devices`
/// switched over.
pub fn is_switched(env: &RunEnv, devices: &[DeviceScope]) -> bool {
    devices.iter().any(|d| d.matches(env))
}

/// The line marking `what`, a limit of a tolerance row, as not binding on a switched device.
pub(super) fn not_binding(what: &str) -> String {
    format!("not binding on this card (tolerance row): {what}\n")
}

/// What follows a logged block of values on a `switched` device: that the row's limits do not
/// bind, and each limit in `over` that the values are past. Empty on every other device.
pub(super) fn row_note(switched: bool, over: &[String]) -> String {
    if !switched {
        return String::new();
    }
    let mut out = "  the tolerance row's limits do not bind on this card\n".to_string();
    for v in over {
        out.push_str("  ");
        out.push_str(&not_binding(v));
    }
    out
}

/// Carry what the shadow gate made of the run `run` of a switched device into an evaluation's
/// lists, each message once: bound and routing failures into both, `NotEmulated`
/// prompts and vacuity failures into `failures` alone, since they compare nothing with a bound.
/// With `known_checked` a failure that a known-defect entry accounts for is in neither, and a
/// prompt left unemulated by one is `not_exercised`; without it every failure binds. A run with
/// no prompt emulated and scored fails all the same: when the entries account for every refusal
/// one more message in `failures` says so, and a run the gate gave no verdict on at any prompt
/// gets its own.
pub(super) fn bind(
    run: &str,
    shadow: &ShadowRunOutcome,
    known_checked: bool,
    failures: &mut Vec<String>,
    bound_failures: &mut Vec<String>,
    not_exercised: &mut Vec<String>,
) {
    let refused: Vec<(usize, &str, String)> = shadow
        .prompts
        .iter()
        .filter_map(|(pi, v)| match v {
            ShadowVerdict::NotEmulated(why) => Some((
                *pi,
                why.as_str(),
                format!("{run} prompt {pi} shadow: not emulated ({why})"),
            )),
            _ => None,
        })
        .collect();
    let (unexpected, bounds) = if known_checked {
        let known = &shadow.known_defects;
        (
            known.unexpected_failures.clone(),
            &known.unexpected_bound_failures,
        )
    } else {
        let mut all: Vec<String> = refused.iter().map(|(_, _, msg)| msg.clone()).collect();
        all.extend(shadow.failures.iter().cloned());
        (all, &shadow.bound_failures)
    };
    for f in &unexpected {
        if failures.contains(f) {
            continue;
        }
        if bounds.contains(f) {
            bound_failures.push(f.clone());
        }
        failures.push(f.clone());
    }
    for (pi, why, msg) in &refused {
        if !unexpected.contains(msg) {
            not_exercised.push(format!(
                "{run} prompt {pi}: not emulated, accounted for by a known defect ({why})"
            ));
        }
    }
    if shadow.prompts.is_empty() {
        failures.push(format!(
            "{run}: the emulated gate reached no prompt, so nothing holds this run"
        ));
    } else if unexpected.is_empty() && shadow.prompts.iter().all(|(_, v)| v.is_not_emulated()) {
        failures.push(format!(
            "{run}: known defects account for every refusal, but no prompt was emulated and \
             scored, so nothing scored the run"
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::super::known_defects::KnownDefectReport;
    use super::*;

    fn env(arch: &'static str, driver: &str, device_id: u32, integrated: bool) -> RunEnv {
        RunEnv {
            arch: Some(arch),
            driver: Some(driver.to_string()),
            device_id: Some(device_id),
            integrated: Some(integrated),
            ..RunEnv::no_coopmat()
        }
    }

    /// A run's outcome with `prompts` and no failure of its own.
    fn outcome(prompts: Vec<(usize, ShadowVerdict)>) -> ShadowRunOutcome {
        let mut shadow = ShadowRunOutcome::finalize("gpu", Vec::new(), false);
        shadow.prompts = prompts;
        shadow
    }

    #[test]
    fn bind_holds_bounds_in_both_lists_and_each_message_once() {
        let bound = "gpu prompt 0 shadow: prefill over its bound".to_string();
        let refusal = "gpu prompt 1 shadow: not emulated (refused)".to_string();
        let vacuity = "gpu shadow decode: vacuous".to_string();
        let fresh = "gpu shadow prefill: vacuous".to_string();
        let mut shadow = outcome(vec![(1, ShadowVerdict::NotEmulated("refused".into()))]);
        shadow.known_defects = KnownDefectReport {
            unexpected_bound_failures: vec![bound.clone()],
            unexpected_not_emulated: vec![refusal.clone()],
            unexpected_failures: vec![
                bound.clone(),
                refusal.clone(),
                vacuity.clone(),
                fresh.clone(),
            ],
            ..KnownDefectReport::default()
        };
        // One vacuity message is already in the evaluation's list.
        let mut failures = vec![vacuity.clone()];
        let mut bound_failures = Vec::new();
        let mut not_exercised = Vec::new();
        bind(
            "gpu",
            &shadow,
            true,
            &mut failures,
            &mut bound_failures,
            &mut not_exercised,
        );
        assert_eq!(failures, [vacuity, bound.clone(), refusal, fresh]);
        assert_eq!(bound_failures, [bound]);
        assert!(not_exercised.is_empty(), "{not_exercised:?}");
    }

    #[test]
    fn bind_fails_every_unscored_prompt_no_known_defect_accounts_for() {
        let refused = || vec![(2, ShadowVerdict::NotEmulated("refused".into()))];
        let run = |shadow: &ShadowRunOutcome, known_checked: bool| {
            let (mut failures, mut bounds, mut skipped) = (Vec::new(), Vec::new(), Vec::new());
            bind(
                "gpu",
                shadow,
                known_checked,
                &mut failures,
                &mut bounds,
                &mut skipped,
            );
            assert!(bounds.is_empty(), "{bounds:?}");
            (failures, skipped)
        };
        // Unchecked (no report, or a deep case): the refusal itself fails.
        let (failures, skipped) = run(&outcome(refused()), false);
        assert_eq!(failures, ["gpu prompt 2 shadow: not emulated (refused)"]);
        assert!(skipped.is_empty(), "{skipped:?}");
        // Accounted for, but the run's only prompt: nothing scored it.
        let (failures, skipped) = run(&outcome(refused()), true);
        assert_eq!(
            failures,
            [
                "gpu: known defects account for every refusal, but no prompt was emulated and \
              scored, so nothing scored the run"
            ]
        );
        assert_eq!(skipped.len(), 1, "{skipped:?}");
        // Accounted for beside a scored prompt.
        let mut scored = refused();
        scored.push((
            3,
            ShadowVerdict::Pass {
                phases: Vec::new(),
                routing: None,
            },
        ));
        let (failures, skipped) = run(&outcome(scored), true);
        assert!(failures.is_empty(), "{failures:?}");
        assert_eq!(skipped.len(), 1, "{skipped:?}");
        // No verdict at any prompt.
        for known_checked in [false, true] {
            let (failures, _) = run(&outcome(Vec::new()), known_checked);
            assert_eq!(
                failures,
                ["gpu: the emulated gate reached no prompt, so nothing holds this run"]
            );
        }
    }

    #[test]
    fn the_candidate_list_matches_exactly_the_xe1_anv_and_mx550_devices() {
        assert_eq!(CANDIDATE_DEVICES.len(), 2);
        for scope in CANDIDATE_DEVICES {
            assert!(
                matches!(
                    scope,
                    DeviceScope::Targeted {
                        coopmat: Some(false),
                        i8_dot: None,
                        float_coopmat: None,
                        quant_coopmat: None,
                        coopmat_fresh_acc: None,
                        arch: Some(_),
                        driver: Some(_),
                        ..
                    }
                ),
                "a switched device is keyed by coopmat class, architecture and driver: {scope:?}"
            );
        }
        let xe1 = env("IntelXe1", "INTEL_OPEN_SOURCE_MESA", 0xa721, true);
        let mx550 = env("NvidiaPreTuring", "NVIDIA_PROPRIETARY", 0x1f9f, false);
        for card in [&xe1, &mx550] {
            // The `gpu-float*` configurations turn the int8 dot off.
            for has_i8_dot in [true, false] {
                let run = RunEnv {
                    has_i8_dot,
                    ..card.clone()
                };
                assert!(is_switched(&run, CANDIDATE_DEVICES), "{run:?}");
            }
            for (arch, driver) in [
                ("IntelXe1", "INTEL_PROPRIETARY_WINDOWS"),
                ("IntelXe2", "INTEL_OPEN_SOURCE_MESA"),
                ("NvidiaPreTuring", "MESA_NVK"),
                ("NvidiaAmpere", "NVIDIA_PROPRIETARY"),
                ("AmdRdna3", "MESA_RADV"),
                ("AmdRdna4", "AMD_PROPRIETARY"),
            ] {
                let other = RunEnv {
                    arch: Some(arch),
                    driver: Some(driver.to_string()),
                    ..card.clone()
                };
                assert!(!is_switched(&other, CANDIDATE_DEVICES), "{other:?}");
            }
            // A swept card with the cooperative matrices the sweeps lacked.
            let matrices = RunEnv {
                has_f16_coopmat: true,
                ..card.clone()
            };
            assert!(!is_switched(&matrices, CANDIDATE_DEVICES), "{matrices:?}");
        }
        // Other cards of the two buckets: Arc Alchemist and a GTX 1650.
        let arc = env("IntelXe1", "INTEL_OPEN_SOURCE_MESA", 0x56a0, false);
        let gtx = env("NvidiaPreTuring", "NVIDIA_PROPRIETARY", 0x1f82, false);
        let unknown_kind = RunEnv {
            integrated: None,
            ..xe1
        };
        let unknown_id = RunEnv {
            device_id: None,
            ..mx550
        };
        // A run that names no device (Metal, the CPU reference).
        let none = RunEnv::no_coopmat();
        for other in [arc, gtx, unknown_kind, unknown_id, none] {
            assert!(!is_switched(&other, CANDIDATE_DEVICES), "{other:?}");
        }
    }
}
