//! Shadow whole-model gate holding a GPU run to its emulated CPU reference by the data type the
//! run actually computed in (from its [`PrecisionReport`]), never by configuration or model name.
//!
//! # Bounds
//!
//! For each phase (`first`, `prefill`, `decode`) of an emulated GPU run, the gate classifies the
//! run into a [`ShadowClass`] from its [`PrecisionReport`] alone (`F32`, `F16-operand`,
//! `BF16-operand`, `KV8`, `Int8`, `FP8`). The per-phase KL bounds follow one rule —
//! **emulated noise floor times a fixed multiple**, clamped below by a device- and
//! model-independent per-class floor ([`SHADOW_FLOORS`]):
//!
//! - `kl_max_bound = (offset_kl_max * SHADOW_KL_MULTIPLE).max(floor.kl_max)`
//! - `kl_mean_bound = (offset_kl_mean * SHADOW_KL_MULTIPLE).max(floor.kl_mean)`
//!
//! A row's `kl_max` limit is `max(kl_max_bound, floor_r)`, where `floor_r` is the largest KL
//! between any two of the emulated reference's valid summation orders and product contractions
//! ([`infr_cpu::emulation::SumOrder::ALL`]) at that row ([`OrderFloor`]): a GPU is one more valid
//! choice of both, so a row may sit as far from the emulation as the farthest pair of valid
//! emulated choices, and no further. It applies to the float classes and to `Int8`
//! ([`ShadowClass::takes_order_floor`]); the quantized-KV and `FP8` classes, and `Int8` on a
//! quantized KV cache, keep the bound alone.
//! The floor takes no multiple, reads only the emulated runs (a GPU defect cannot raise its own
//! limit) and never lowers the bound.
//!
//! where `offset` is the emulated CPU reference's own distance from the f32 reference on the same
//! model, prompt, and KV configuration. A quiet model keeps a tight bound near the class floor
//! while a sensitive model (such as `gemma-3-1b`'s activation outliers) automatically scales with
//! its natural rounding noise; under opt-in YaRN the offset automatically absorbs YaRN's
//! attention gain.
//!
//! Metrics judged are those the offset budgets ([`super::offsets`]) hold, plus unmixed phases:
//! - `kl_max` and `kl_mean` per phase (`first`, `prefill`, `decode`),
//! - zero top-1 disagreements above a fixed per-class near-tie exemption (in nats), with
//!   [`MIN_TOP1_SCORED`] anti-vacuity across the run's emulated prompts on `prefill` and `decode`,
//! - on routed-expert (MoE) models, zero routing flips past a fixed multiple of the uniform
//!   expert share (`1 / n_experts`), with [`MIN_TOP1_SCORED`] anti-vacuity, and
//! - unmixed phases (`PhaseMath::mixed()` must be `false`, honoring the declared f32-router
//!   exemption).

use super::gate::Scored;
use super::known_defects::{self, KnownDefectReport, RunEnv};
use super::metrics::RouteScore;
use super::offsets::OffsetPhase;
use super::order_floor::{OrderFloor, judge_kl_max};
use super::table::{Check, Limit, MIN_TOP1_SCORED};
use infr_core::precision::PrecisionReport;
use std::fmt::Write as _;

mod bounds;
mod class;
mod verdict;

pub use bounds::{SHADOW_FLOORS, SHADOW_KL_MULTIPLE, ShadowBound, ShadowFloor, floor};
pub use class::ShadowClass;
pub use verdict::{ShadowFailure, ShadowPhaseResult, ShadowVerdict};

/// Evaluate one emulated prompt against the shadow gate.
///
/// `gpu_vs_emu` must have been scored with the per-phase near-tie thresholds returned by
/// [`ShadowClass::near_tie_for_phase`] for `report`, and `routing` (when present on MoE models)
/// with `ShadowClass::route_near_tie_share(report) / n_experts`.
///
/// `floor`, when given, is the per-row spread of the emulated reference's summation orders and
/// product contractions ([`OrderFloor`]); it raises each row's `kl_max` limit to the floor there
/// when that is above the bound, in the phases that [take
/// it](ShadowClass::phase_takes_order_floor). `None`, and any other phase, leaves every row at
/// the bound.
///
/// # Panics
///
/// Panics if `gpu_vs_emu`'s near-tie threshold for any non-empty phase disagrees with `report`'s
/// [`ShadowBound::near_tie`].
pub fn evaluate_prompt(
    report: &PrecisionReport,
    gpu_vs_emu: &Scored,
    ref_vs_emu: &Scored,
    routing: Option<RouteScore>,
    floor: Option<&OrderFloor>,
) -> ShadowVerdict {
    let mut phases = Vec::with_capacity(4);
    let mut reasons = Vec::new();
    let mut structured_failures = Vec::new();
    let mut reported_prefill_mixed = false;

    for (phase, gpu_s, off_s) in [
        (OffsetPhase::First, &gpu_vs_emu.first, &ref_vs_emu.first),
        (
            OffsetPhase::Prefill,
            &gpu_vs_emu.prefill,
            &ref_vs_emu.prefill,
        ),
        (OffsetPhase::Decode, &gpu_vs_emu.decode, &ref_vs_emu.decode),
        (
            OffsetPhase::Denoise,
            &gpu_vs_emu.denoise,
            &ref_vs_emu.denoise,
        ),
    ] {
        if gpu_s.positions == 0 {
            continue;
        }
        let class = ShadowClass::for_phase(report, phase);
        let bound = ShadowBound::from_offset(class, phase, Some(off_s));
        assert_eq!(
            gpu_s.near_tie, bound.near_tie,
            "shadow phase {phase} ({class}) scored at near_tie {} instead of {}",
            gpu_s.near_tie, bound.near_tie
        );
        let phase_math = match phase {
            OffsetPhase::First | OffsetPhase::Prefill => &report.prefill,
            OffsetPhase::Decode => &report.decode,
            OffsetPhase::Denoise => &report.denoise,
        };
        let mixed = phase_math.mixed();

        let finite_at_most = |metric: &'static str, measured: f64, limit: f64| Check {
            metric,
            measured,
            limit: Limit::AtMost(limit),
            pass: measured.is_finite() && measured <= limit,
        };
        // Only the classes that take the floor get it; the others are held to the bound alone.
        let row = judge_kl_max(
            gpu_s,
            bound.kl_max,
            floor
                .filter(|_| ShadowClass::phase_takes_order_floor(report, phase))
                .map(|f| f.phase(phase)),
        );
        let checks = vec![
            finite_at_most("kl_max", row.kl, row.limit),
            finite_at_most("kl_mean", gpu_s.kl.mean(), bound.kl_mean),
            Check::at_most("top1_misses", gpu_s.top1_misses.len() as f64, 0.0),
        ];

        let mut phase_failures = Vec::new();
        if !bound.offset_kl_max.is_finite() || bound.offset_kl_max < 0.0 {
            let msg = format!(
                "{phase} [{class}]: invalid emulated offset kl_max {:.4e} \
                 (must be finite and non-negative)",
                bound.offset_kl_max
            );
            phase_failures.push(msg.clone());
            structured_failures.push(ShadowFailure::InvalidOffset {
                phase,
                metric: "kl_max",
                value: bound.offset_kl_max,
                message: msg,
            });
        }
        if !bound.offset_kl_mean.is_finite() || bound.offset_kl_mean < 0.0 {
            let msg = format!(
                "{phase} [{class}]: invalid emulated offset kl_mean {:.4e} \
                 (must be finite and non-negative)",
                bound.offset_kl_mean
            );
            phase_failures.push(msg.clone());
            structured_failures.push(ShadowFailure::InvalidOffset {
                phase,
                metric: "kl_mean",
                value: bound.offset_kl_mean,
                message: msg,
            });
        }
        if !checks[0].pass {
            let msg = format!(
                "{phase} [{class}]: kl_max {:.4e} at pos {} over its row limit {:.4e} \
                 (shadow bound {:.4e}, emulated offset {:.4e})",
                row.kl, row.pos, row.limit, bound.kl_max, bound.offset_kl_max
            );
            phase_failures.push(msg.clone());
            structured_failures.push(ShadowFailure::Numeric {
                phase: phase.name(),
                metric: "kl_max",
                measured: row.kl,
                message: msg,
            });
        }
        if !checks[1].pass {
            let msg = format!(
                "{phase} [{class}]: kl_mean {:.4e} over shadow bound {:.4e} \
                 (emulated offset {:.4e})",
                gpu_s.kl.mean(),
                bound.kl_mean,
                bound.offset_kl_mean
            );
            phase_failures.push(msg.clone());
            structured_failures.push(ShadowFailure::Numeric {
                phase: phase.name(),
                metric: "kl_mean",
                measured: gpu_s.kl.mean(),
                message: msg,
            });
        }
        if !checks[2].pass {
            let msg = format!(
                "{phase} [{class}]: {} top-1 disagreement(s) at positions {:?} over {:.2}-nat \
                 near-tie margin (widest miss {:.3} nats)",
                gpu_s.top1_misses.len(),
                gpu_s.top1_misses,
                bound.near_tie,
                gpu_s.widest_miss
            );
            phase_failures.push(msg.clone());
            structured_failures.push(ShadowFailure::Numeric {
                phase: phase.name(),
                metric: "top1",
                measured: gpu_s.widest_miss,
                message: msg,
            });
        }
        if mixed {
            // `first` and `prefill` both read `report.prefill`; report the prefill mixed failure
            // once per prompt rather than duplicating it under both `first` and `prefill`.
            let emit = match phase {
                OffsetPhase::First | OffsetPhase::Prefill => {
                    let first_time = !reported_prefill_mixed;
                    reported_prefill_mixed = true;
                    first_time
                }
                OffsetPhase::Decode | OffsetPhase::Denoise => true,
            };
            if emit {
                let phase_label = match phase {
                    OffsetPhase::First | OffsetPhase::Prefill => "prefill",
                    OffsetPhase::Decode => "decode",
                    OffsetPhase::Denoise => "denoise",
                };
                let dtypes: Vec<String> =
                    phase_math.linear.iter().map(ToString::to_string).collect();
                let kernels: Vec<String> = phase_math
                    .linear_kernels()
                    .into_iter()
                    .map(|(m, k)| format!("{k}={m}"))
                    .collect();
                let msg = format!(
                    "{phase_label} [{class}]: mixed Linear data types ({}; kernels: {})",
                    dtypes.join(" "),
                    kernels.join(", ")
                );
                phase_failures.push(msg.clone());
                structured_failures.push(ShadowFailure::MixedPhase {
                    phase: phase_label,
                    linear_math: phase_math.linear.clone(),
                    message: msg,
                });
            }
        }

        reasons.extend(phase_failures.iter().cloned());
        phases.push(ShadowPhaseResult {
            phase,
            bound,
            positions: gpu_s.positions,
            kl_max: gpu_s.kl.worst.value,
            kl_max_pos: gpu_s.kl.worst.pos,
            floor: row.floor,
            kl_mean: gpu_s.kl.mean(),
            top1_agree: gpu_s.top1_scored - gpu_s.top1_misses.len(),
            top1_scored: gpu_s.top1_scored,
            top1_misses: gpu_s.top1_misses.clone(),
            widest_miss: gpu_s.widest_miss,
            mixed,
            linear_math: phase_math.linear.clone(),
            checks,
            failures: phase_failures,
        });
    }

    if let Some(rs) = &routing {
        for v in rs.violations() {
            let msg = format!("routing: {v}");
            reasons.push(msg.clone());
            structured_failures.push(ShadowFailure::Numeric {
                phase: "routing",
                metric: "route_flips",
                measured: rs.widest_flip(),
                message: msg,
            });
        }
    }

    if reasons.is_empty() {
        ShadowVerdict::Pass { phases, routing }
    } else {
        ShadowVerdict::Fail {
            phases,
            routing,
            reasons,
            structured_failures,
        }
    }
}

/// Aggregated top-1 counts across all emulated prompts of one run for a single phase.
///
/// Summed directly rather than via [`RunScore::merge`](super::metrics::RunScore::merge) because
/// short and long prompts of one run may legitimately execute in different [`ShadowClass`]es with
/// different `near_tie` margins.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowPhaseTotals {
    pub positions: usize,
    pub top1_scored: usize,
    pub top1_misses: usize,
}

/// Aggregated MoE routing counts across all emulated prompts of one run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShadowRouteTotals {
    pub calls: usize,
    pub scored: usize,
    pub misses: usize,
}

/// Overall run-level status of the shadow gate across all prompts of a configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowRunStatus {
    /// At least one prompt was emulated, every emulated prompt and anti-vacuity check passed, and
    /// no applicable known defect went stale.
    Pass,
    /// Every shadow failure and/or `NotEmulated` refusal in this run matched an applicable entry
    /// in [`super::known_defects::KNOWN_DEFECTS`] (`known, <item>`), with zero unexpected failures
    /// and zero stale defects.
    KnownDefect,
    /// At least one unexpected shadow failure, run-level anti-vacuity failure, or stale known
    /// defect occurred.
    Fail,
    /// No prompt of this run was emulated and known-defect classification was not applied (e.g.
    /// Metal `precision: None`, deep cases, or [`ShadowRunOutcome::finalize`] without
    /// known-defect checking).
    NotEmulated,
}

/// Structured run-level shadow gate outcome attached to [`super::gate::RunOutcome::shadow`].
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowRunOutcome {
    /// Per-prompt shadow verdicts, in prompt order.
    pub prompts: Vec<(usize, ShadowVerdict)>,
    /// Number of prompts that were emulated and scored (either `Pass` or `Fail`).
    pub emulated_prompts: usize,
    /// Merged `prefill` counts across emulated prompts (used for [`MIN_TOP1_SCORED`]).
    pub prefill: ShadowPhaseTotals,
    /// Merged `decode` counts across emulated prompts (used for [`MIN_TOP1_SCORED`]).
    pub decode: ShadowPhaseTotals,
    /// Merged `denoise` counts across emulated prompts (used for [`MIN_TOP1_SCORED`] on
    /// block-diffusion models).
    pub denoise: ShadowPhaseTotals,
    /// Merged MoE routing counts across emulated prompts, when routing is present.
    pub routing: Option<ShadowRouteTotals>,
    /// Per-prompt bound/mixed/routing failures (raw, before known-defect classification).
    pub bound_failures: Vec<String>,
    /// Run-level vacuity failures (`top1_scored < MIN_TOP1_SCORED`,
    /// `route_scored < MIN_TOP1_SCORED`).
    pub vacuity_failures: Vec<String>,
    /// All raw shadow failures (`bound_failures` + `vacuity_failures`).
    pub failures: Vec<String>,
    /// Known-defect classification (`matched_known`, `unexpected_failures`, `stale_defects`).
    /// Empty when known-defect evaluation was skipped (e.g., Metal `precision: None` or deep
    /// cases).
    pub known_defects: KnownDefectReport,
    /// Overall run-level status.
    pub status: ShadowRunStatus,
}

impl ShadowRunOutcome {
    /// Fold per-prompt [`ShadowVerdict`]s into a run-level [`ShadowRunOutcome`] without
    /// known-defect classification (for callers/tests without a model/environment context).
    pub fn finalize(
        run_name: &str,
        prompts: Vec<(usize, ShadowVerdict)>,
        batched_prefill: bool,
    ) -> Self {
        Self::finalize_for("", run_name, None, prompts, batched_prefill, false)
    }

    /// Fold per-prompt [`ShadowVerdict`]s into a run-level [`ShadowRunOutcome`], applying
    /// [`MIN_TOP1_SCORED`] anti-vacuity checks and — when `check_known_defects` is `true` —
    /// classifying every shadow failure and `NotEmulated` prompt against
    /// [`super::known_defects::KNOWN_DEFECTS`] (including staleness checks for `env`).
    pub fn finalize_for(
        model: &str,
        run_name: &str,
        env: Option<&RunEnv>,
        prompts: Vec<(usize, ShadowVerdict)>,
        batched_prefill: bool,
        check_known_defects: bool,
    ) -> Self {
        let mut emulated_prompts = 0usize;
        let mut prefill = ShadowPhaseTotals::default();
        let mut decode = ShadowPhaseTotals::default();
        let mut denoise = ShadowPhaseTotals::default();
        let mut routing: Option<ShadowRouteTotals> = None;
        let mut bound_failures = Vec::new();
        let mut vacuity_failures = Vec::new();

        for (pi, v) in &prompts {
            if v.is_not_emulated() {
                continue;
            }
            emulated_prompts += 1;
            for p in v.phases() {
                match p.phase {
                    OffsetPhase::Prefill => {
                        prefill.positions += p.positions;
                        prefill.top1_scored += p.top1_scored;
                        prefill.top1_misses += p.top1_misses.len();
                    }
                    OffsetPhase::Decode => {
                        decode.positions += p.positions;
                        decode.top1_scored += p.top1_scored;
                        decode.top1_misses += p.top1_misses.len();
                    }
                    OffsetPhase::Denoise => {
                        denoise.positions += p.positions;
                        denoise.top1_scored += p.top1_scored;
                        denoise.top1_misses += p.top1_misses.len();
                    }
                    OffsetPhase::First => {}
                }
            }
            if let Some(rs) = v.routing() {
                let rt = routing.get_or_insert_with(ShadowRouteTotals::default);
                rt.calls += rs.calls;
                rt.scored += rs.scored;
                rt.misses += rs.misses.len();
            }
            for reason in v.reasons() {
                bound_failures.push(format!("{run_name} prompt {pi} shadow: {reason}"));
            }
        }

        if emulated_prompts > 0 {
            if batched_prefill && prefill.top1_scored < MIN_TOP1_SCORED {
                vacuity_failures.push(format!(
                    "{run_name} shadow prefill: only {} of {} emulated positions clear the \
                     near-tie margin (at least {MIN_TOP1_SCORED} needed, or the top-1 check is \
                     vacuous)",
                    prefill.top1_scored, prefill.positions
                ));
            }
            if denoise.positions > 0 {
                if denoise.top1_scored < MIN_TOP1_SCORED {
                    vacuity_failures.push(format!(
                        "{run_name} shadow denoise: only {} of {} emulated positions clear the \
                         near-tie margin (at least {MIN_TOP1_SCORED} needed, or the top-1 check \
                         is vacuous)",
                        denoise.top1_scored, denoise.positions
                    ));
                }
            } else if decode.top1_scored < MIN_TOP1_SCORED {
                vacuity_failures.push(format!(
                    "{run_name} shadow decode: only {} of {} emulated positions clear the \
                     near-tie margin (at least {MIN_TOP1_SCORED} needed, or the top-1 check is \
                     vacuous)",
                    decode.top1_scored, decode.positions
                ));
            }
            if let Some(rt) = routing
                && rt.scored < MIN_TOP1_SCORED
            {
                vacuity_failures.push(format!(
                    "{run_name} shadow routing: only {} of {} emulated selections clear the \
                         uniform-share near tie (at least {MIN_TOP1_SCORED} needed, or the \
                         routing check is vacuous)",
                    rt.scored, rt.calls
                ));
            }
        }

        let mut failures = bound_failures.clone();
        failures.extend(vacuity_failures.iter().cloned());

        let known_defects = if check_known_defects {
            let default_env = RunEnv::default();
            known_defects::evaluate_default_run(
                model,
                run_name,
                env.unwrap_or(&default_env),
                &prompts,
                &vacuity_failures,
            )
        } else {
            KnownDefectReport::default()
        };

        let status = if check_known_defects {
            if !known_defects.stale_defects.is_empty()
                || !known_defects.unexpected_failures.is_empty()
            {
                ShadowRunStatus::Fail
            } else if !known_defects.matched_known.is_empty() {
                ShadowRunStatus::KnownDefect
            } else if emulated_prompts == 0 {
                ShadowRunStatus::NotEmulated
            } else {
                ShadowRunStatus::Pass
            }
        } else if emulated_prompts == 0 {
            ShadowRunStatus::NotEmulated
        } else if failures.is_empty() {
            ShadowRunStatus::Pass
        } else {
            ShadowRunStatus::Fail
        };

        Self {
            prompts,
            emulated_prompts,
            prefill,
            decode,
            denoise,
            routing,
            bound_failures,
            vacuity_failures,
            failures,
            known_defects,
            status,
        }
    }

    /// Format the known-defect matches, unexpected shadow failures, stale known defects, and
    /// entries not exercised for structured run logs (`None` when all four lists are empty).
    pub fn format_known_defect_lines(&self, label: &str) -> Option<String> {
        let kd = &self.known_defects;
        if kd.matched_known.is_empty()
            && kd.unexpected_failures.is_empty()
            && kd.stale_defects.is_empty()
            && kd.not_exercised.is_empty()
        {
            return None;
        }
        let mut out = String::new();
        for m in &kd.matched_known {
            let _ = writeln!(out, "{label} shadow: {}", m.summary());
        }
        for u in &kd.unexpected_failures {
            let _ = writeln!(out, "{label} shadow: UNEXPECTED: {u}");
        }
        for s in &kd.stale_defects {
            let _ = writeln!(out, "{label} shadow: STALE: {}", s.summary());
        }
        for m in &kd.wrong_route {
            let _ = writeln!(
                out,
                "{label} shadow: WRONG_ROUTE: {} [prompt {}] matched a failure in a run that \
                 dispatched no int8-activation kernel for it: its route is not Int8",
                m.id, m.prompt
            );
        }
        for n in &kd.not_exercised {
            let _ = writeln!(out, "{label} shadow: NOT_EXERCISED: {}", n.summary());
        }
        Some(out)
    }
}

#[cfg(test)]
#[path = "shadow/shadow_tests.rs"]
mod tests;
