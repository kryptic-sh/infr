//! The verdict of one prompt: its phases, its failures and the log lines that report them.
use super::ShadowBound;
use crate::tolerance::metrics::RouteScore;
use crate::tolerance::offsets::OffsetPhase;
use crate::tolerance::order_floor::FloorUse;
use crate::tolerance::table::Check;
use infr_core::precision::Math;
use std::fmt::Write as _;

/// Structured failure atom emitted by [`evaluate_prompt`](super::evaluate_prompt) so
/// [`known_defects`](crate::tolerance::known_defects) matches
/// exact mixing signatures and bounded numeric failures without parsing log strings.
#[derive(Clone, Debug, PartialEq)]
pub enum ShadowFailure {
    /// Emulated offset itself was non-finite or negative (never excused by a known defect).
    InvalidOffset {
        phase: OffsetPhase,
        metric: &'static str,
        value: f64,
        message: String,
    },
    /// A numeric shadow bound (`kl_max`, `kl_mean`, `top1`, or `route_flips`) was exceeded.
    Numeric {
        phase: &'static str,
        metric: &'static str,
        measured: f64,
        message: String,
    },
    /// A phase's non-exempt Linear dispatches mixed data types.
    MixedPhase {
        phase: &'static str,
        linear_math: Vec<Math>,
        message: String,
    },
}

impl ShadowFailure {
    /// Human-readable description of this failure (matching [`ShadowVerdict::reasons`]).
    pub fn message(&self) -> &str {
        match self {
            ShadowFailure::InvalidOffset { message, .. }
            | ShadowFailure::Numeric { message, .. }
            | ShadowFailure::MixedPhase { message, .. } => message,
        }
    }
}

/// Shadow gate evaluation of one phase (`first`, `prefill`, or `decode`) on one prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct ShadowPhaseResult {
    pub phase: OffsetPhase,
    pub bound: ShadowBound,
    pub positions: usize,
    pub kl_max: f64,
    pub kl_max_pos: usize,
    /// What the per-row floor did to this phase's `kl_max` check ([`FloorUse`]).
    pub floor: FloorUse,
    pub kl_mean: f64,
    pub top1_agree: usize,
    pub top1_scored: usize,
    pub top1_misses: Vec<usize>,
    pub widest_miss: f64,
    pub mixed: bool,
    /// Sorted canonical `PhaseMath::linear` data types recorded for this phase.
    pub linear_math: Vec<Math>,
    pub checks: Vec<Check>,
    pub failures: Vec<String>,
}

/// Shadow verdict for one prompt of one run.
#[derive(Clone, Debug, PartialEq)]
pub enum ShadowVerdict {
    /// Every evaluated phase, routing check (if MoE), and unmixed-phase check passed.
    Pass {
        phases: Vec<ShadowPhaseResult>,
        routing: Option<RouteScore>,
    },
    /// At least one shadow check failed (metric over bound, mixed phase, or routing flip).
    Fail {
        phases: Vec<ShadowPhaseResult>,
        routing: Option<RouteScore>,
        reasons: Vec<String>,
        structured_failures: Vec<ShadowFailure>,
    },
    /// No emulated reference was produced for this prompt, and why.
    NotEmulated(String),
}

impl ShadowVerdict {
    pub fn is_pass(&self) -> bool {
        matches!(self, ShadowVerdict::Pass { .. })
    }

    pub fn is_fail(&self) -> bool {
        matches!(self, ShadowVerdict::Fail { .. })
    }

    pub fn is_not_emulated(&self) -> bool {
        matches!(self, ShadowVerdict::NotEmulated(_))
    }

    pub fn reasons(&self) -> &[String] {
        match self {
            ShadowVerdict::Fail { reasons, .. } => reasons,
            _ => &[],
        }
    }

    pub fn structured_failures(&self) -> &[ShadowFailure] {
        match self {
            ShadowVerdict::Fail {
                structured_failures,
                ..
            } => structured_failures,
            _ => &[],
        }
    }

    pub fn phases(&self) -> &[ShadowPhaseResult] {
        match self {
            ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => phases,
            ShadowVerdict::NotEmulated(_) => &[],
        }
    }

    pub fn routing(&self) -> Option<&RouteScore> {
        match self {
            ShadowVerdict::Pass { routing, .. } | ShadowVerdict::Fail { routing, .. } => {
                routing.as_ref()
            }
            ShadowVerdict::NotEmulated(_) => None,
        }
    }

    /// Format this prompt's shadow verdict as structured log lines under `label`.
    pub fn format_lines(&self, label: &str) -> String {
        match self {
            ShadowVerdict::NotEmulated(why) => {
                format!("{label}, shadow: NOT_EMULATED ({why})\n")
            }
            ShadowVerdict::Pass { phases, routing } => {
                let mut out = format!("{label}, shadow: PASS\n");
                write_phase_lines(&mut out, phases, routing.as_ref());
                out
            }
            ShadowVerdict::Fail {
                phases,
                routing,
                reasons,
                ..
            } => {
                let mut out = format!("{label}, shadow: FAIL\n");
                write_phase_lines(&mut out, phases, routing.as_ref());
                for r in reasons {
                    let _ = writeln!(out, "  FAIL: {r}");
                }
                out
            }
        }
    }
}

fn write_phase_lines(out: &mut String, phases: &[ShadowPhaseResult], routing: Option<&RouteScore>) {
    for p in phases {
        // `n/a`: the phase takes no floor (its class takes none, it is Int8 on a quantized KV
        // cache, or the run had none), so the bound alone held.
        let floor = if p.floor.active {
            format!(
                "floor={:.4e}) floor_rows: lifted={}/{} saved={} max_floor/bound={:.2}{}",
                p.floor.at_worst,
                p.floor.lifted,
                p.floor.rows,
                p.floor.saved,
                p.floor.max_ratio,
                match p.floor.worst_lifted {
                    Some((pos, f)) => format!(
                        " worst_lifted=pos {pos} floor={:.4e} set_by={:?}/{:?}",
                        f.kl, f.pair.0, f.pair.1
                    ),
                    None => String::new(),
                },
            )
        } else {
            "floor=n/a)".to_string()
        };
        let _ = writeln!(
            out,
            "  {:<8} [{}] kl_max={:.4e} (pos {}, offset={:.4e}, bound={:.4e}, {} \
             kl_mean={:.4e} (offset={:.4e}, bound={:.4e}) top1={}/{} (near={:.2}, \
             widest={:.3}) mixed={}",
            p.phase.name(),
            p.bound.class,
            p.kl_max,
            p.kl_max_pos,
            p.bound.offset_kl_max,
            p.bound.kl_max,
            floor,
            p.kl_mean,
            p.bound.offset_kl_mean,
            p.bound.kl_mean,
            p.top1_agree,
            p.top1_scored,
            p.bound.near_tie,
            p.widest_miss,
            p.mixed,
        );
    }
    if let Some(rs) = routing {
        let _ = writeln!(
            out,
            "  routing  flips={} misses={}/{} (near={:.4e}, widest={:.4e})",
            rs.flips.len(),
            rs.misses.len(),
            rs.scored,
            rs.near_tie,
            rs.widest_flip(),
        );
    }
}
