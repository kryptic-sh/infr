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
//! Metrics judged are those the offset budgets ([`super::offsets`]) hold:
//! - `kl_max` and `kl_mean` per phase (`first`, `prefill`, `decode`),
//! - zero top-1 disagreements above a fixed per-class near-tie exemption (in nats), with
//!   [`MIN_TOP1_SCORED`] anti-vacuity across the run's emulated prompts on `prefill` and `decode`,
//! - on routed-expert (MoE) models, zero routing flips past a fixed multiple of the uniform
//!   expert share (`1 / n_experts`), with [`MIN_TOP1_SCORED`] anti-vacuity.
//!
//! A phase whose Linears mix data types (`PhaseMath::mixed()`, honoring the declared f32-router
//! exemption and the F32-stored-weight exemption) is scored like any other, and its fixed limits
//! (KL floors, top-1 margin, routing share) are the strictest among the types those Linears
//! computed in, each combined with the phase's KV cache as above ([`ShadowClass::for_phase`],
//! which says where the computed part comes from); routers, F32-stored weights and attention are
//! not among them. The mix is printed with its types and kernels, as information.
//!
//! Routing is judged per phase too: a position's near tie is its phase's share
//! ([`ShadowClass::route_near_tie_shares`]), and only a phase that mixes moves off the share the
//! coarsest class over the whole run has.

use super::gate::Scored;
use super::known_defects::{self, KNOWN_DEFECTS, KnownDefect, KnownDefectReport, RunEnv};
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
use class::own_math;
pub use verdict::{ShadowFailure, ShadowPhaseResult, ShadowVerdict};

/// The empty [`RouteScore`] the emulated gate scores a run's routing into, at the shares
/// [`ShadowClass::route_near_tie_shares`] gives `report` over `n_expert` experts. `positions` and
/// `prefill_rows` are the run's: its decode starts where its logit rows do, at
/// `positions[prefill_rows]`, the boundary the KL and top-1 phases are split at. A run with no
/// prefill row fed its whole prompt through per-token forwards, which report as decode.
pub fn route_score(
    report: &PrecisionReport,
    n_expert: usize,
    positions: &[usize],
    prefill_rows: usize,
) -> RouteScore {
    let (prefill, decode) = ShadowClass::route_near_tie_shares(report);
    let (prefill, decode) = (prefill / n_expert as f64, decode / n_expert as f64);
    let decode_from = match prefill_rows {
        0 => Some(0),
        n => positions.get(n).copied(),
    };
    match decode_from {
        Some(0) => RouteScore::new(decode),
        // No decode row, or one share for both phases: one margin, and no position to name.
        None => RouteScore::new(prefill),
        Some(_) if prefill == decode => RouteScore::new(prefill),
        Some(from) => RouteScore {
            later: Some((from, decode)),
            ..RouteScore::new(prefill)
        },
    }
}

/// Evaluate one emulated prompt against the shadow gate.
///
/// `gpu_vs_emu` must have been scored with the per-phase near-tie thresholds returned by
/// [`ShadowClass::near_tie_for_phase`] for `report`, and `routing` (when present on MoE models)
/// into a [`route_score`] of `report`.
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
    let mut phases = Vec::with_capacity(3);
    let mut reasons = Vec::new();
    let mut structured_failures = Vec::new();
    let mut reported_prefill_mix = false;

    for (phase, gpu_s, off_s) in [
        (OffsetPhase::First, &gpu_vs_emu.first, &ref_vs_emu.first),
        (
            OffsetPhase::Prefill,
            &gpu_vs_emu.prefill,
            &ref_vs_emu.prefill,
        ),
        (OffsetPhase::Decode, &gpu_vs_emu.decode, &ref_vs_emu.decode),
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
        let phase_math = own_math(report, phase);
        let mixed = phase_math.mixed();

        let finite_at_most = |metric: &'static str, measured: f64, limit: f64| Check {
            metric,
            measured,
            limit: Limit::AtMost(limit),
            pass: measured.is_finite() && measured <= limit,
            binding: true,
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
        // `first` and `prefill` both read `report.prefill`: its mix is logged once per prompt.
        let logs_mix = mixed
            && match phase {
                OffsetPhase::First | OffsetPhase::Prefill => {
                    !std::mem::replace(&mut reported_prefill_mix, true)
                }
                OffsetPhase::Decode => true,
            };
        let mix = logs_mix.then(|| {
            let phase_label = match phase {
                OffsetPhase::First | OffsetPhase::Prefill => "prefill",
                OffsetPhase::Decode => "decode",
            };
            let dtypes: Vec<String> = phase_math.linear.iter().map(ToString::to_string).collect();
            let kernels: Vec<String> = phase_math
                .linear_kernels()
                .into_iter()
                .map(|(m, k)| format!("{k}={m}"))
                .collect();
            format!(
                "{phase_label} [{class}]: mixed Linear data types ({}; kernels: {}), held to \
                 the {class} fixed limits",
                dtypes.join(" "),
                kernels.join(", ")
            )
        });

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
            mix,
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
                measured: rs.widest_miss(),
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
    /// Merged MoE routing counts across emulated prompts, when routing is present.
    pub routing: Option<ShadowRouteTotals>,
    /// Per-prompt bound/routing failures (raw, before known-defect classification).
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
        Self::finalize_against(
            KNOWN_DEFECTS,
            model,
            run_name,
            env,
            prompts,
            batched_prefill,
            check_known_defects,
        )
    }

    /// [`Self::finalize_for`] with `defects` in place of the known-defect table, so that a test
    /// can plant its own entries.
    pub(crate) fn finalize_against(
        defects: &[KnownDefect],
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
            if decode.top1_scored < MIN_TOP1_SCORED {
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
            known_defects::evaluate_run(
                defects,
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
            routing,
            bound_failures,
            vacuity_failures,
            failures,
            known_defects,
            status,
        }
    }

    /// Format the known-defect matches, unexpected shadow failures, and stale known defects for
    /// structured run logs (`None` when all three lists are empty).
    pub fn format_known_defect_lines(&self, label: &str) -> Option<String> {
        let kd = &self.known_defects;
        if kd.matched_known.is_empty()
            && kd.unexpected_failures.is_empty()
            && kd.stale_defects.is_empty()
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
        Some(out)
    }
}

#[cfg(test)]
#[path = "shadow/shadow_tests.rs"]
mod tests;
