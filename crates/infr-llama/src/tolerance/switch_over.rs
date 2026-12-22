//! Plan 23 S9, per device: the devices on which the shadow gate binds under
//! [`super::gate::GateMode::TableWithShadow`].
//!
//! On a listed device a shadow failure that no [`super::known_defects::KNOWN_DEFECTS`] entry
//! explains fails the evaluation, beside the `TABLE` row. Everywhere else it is only logged.
//!
//! The cooperative-matrix class is part of a device's key, beside architecture and driver: the
//! sweeps that switched these devices ran without the matrices, and a run with them takes other
//! float kernels, so their evidence does not carry over. The rest of the key narrows each entry:
//! the Xe1 one takes every integrated Xe1 under ANV, of which one was swept, and so not Arc
//! Alchemist, which shares the bucket; the NVIDIA one takes the MX550's device id, not another
//! pre-Turing card. Every other card stays advisory until it is swept.

use super::known_defects::{DeviceScope, KnownDefectReport, RunEnv, MX550_DEVICE_ID};

/// The devices switched over, each keyed as a known-defect scope is.
///
/// Being listed means that `gate::evaluate_with` fails a run on the device for every unexpected
/// shadow failure, so the `gpu_seam_tolerance_*` tests and `infr tune check` both do. Deep cases,
/// which check no known defects, stay advisory.
///
/// A device is added only once a sweep of it at default tuning leaves no unexpected cell: each
/// one fixed, or entered in `KNOWN_DEFECTS`. An entry covers every card of its key, not only the
/// card swept.
pub const SWITCHED_DEVICES: &[DeviceScope] = &[
    // An integrated Xe1 under Mesa ANV.
    device("IntelXe1", "INTEL_OPEN_SOURCE_MESA", None, Some(true)),
    // The MX550 under the proprietary driver.
    device(
        "NvidiaPreTuring",
        "NVIDIA_PROPRIETARY",
        Some(MX550_DEVICE_ID),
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

/// Whether the shadow gate binds on a run executed in `env`.
pub fn is_switched(env: &RunEnv) -> bool {
    SWITCHED_DEVICES.iter().any(|d| d.matches(env))
}

/// Carry `report`'s unexpected shadow failures into an evaluation's lists, each message once:
/// the bound, mixed-phase and routing ones into both, and the rest (unexpected `NotEmulated`
/// refusals and vacuity failures) into `failures` alone, since they compare nothing with a bound.
pub(super) fn bind(
    report: &KnownDefectReport,
    failures: &mut Vec<String>,
    bound_failures: &mut Vec<String>,
) {
    for f in &report.unexpected_failures {
        if failures.contains(f) {
            continue;
        }
        if report.unexpected_bound_failures.contains(f) {
            bound_failures.push(f.clone());
        }
        failures.push(f.clone());
    }
}

#[cfg(test)]
mod tests {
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

    #[test]
    fn bind_holds_bounds_in_both_lists_and_each_message_once() {
        let bound = "gpu prompt 0 shadow: prefill over its bound".to_string();
        let refusal = "gpu prompt 1 shadow: not emulated".to_string();
        let vacuity = "gpu shadow decode: vacuous".to_string();
        let fresh = "gpu shadow prefill: vacuous".to_string();
        let report = KnownDefectReport {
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
        bind(&report, &mut failures, &mut bound_failures);
        assert_eq!(failures, [vacuity, bound.clone(), refusal, fresh]);
        assert_eq!(bound_failures, [bound]);
    }

    #[test]
    fn the_switched_list_matches_exactly_the_xe1_anv_and_mx550_devices() {
        assert_eq!(SWITCHED_DEVICES.len(), 2);
        for scope in SWITCHED_DEVICES {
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
                assert!(is_switched(&run), "{run:?}");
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
                assert!(!is_switched(&other), "{other:?}");
            }
            // A swept card with the cooperative matrices the sweeps lacked.
            let matrices = RunEnv {
                has_f16_coopmat: true,
                ..card.clone()
            };
            assert!(!is_switched(&matrices), "{matrices:?}");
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
            assert!(!is_switched(&other), "{other:?}");
        }
    }
}
