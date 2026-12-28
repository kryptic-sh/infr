//! The verdict of one prompt: its phases, its failures and the log lines that report them.
use super::ShadowBound;
use crate::tolerance::metrics::RouteScore;
use crate::tolerance::offsets::OffsetPhase;
use crate::tolerance::order_floor::FloorUse;
use crate::tolerance::table::Check;
use infr_core::precision::Math;
use std::fmt::Write as _;

/// Structured failure atom emitted by [`evaluate_prompt`](super::evaluate_prompt) so
/// [`known_defects`](crate::tolerance::known_defects) matches bounded numeric failures without
/// parsing log strings.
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
}

impl ShadowFailure {
    /// Human-readable description of this failure (matching [`ShadowVerdict::reasons`]).
    pub fn message(&self) -> &str {
        match self {
            Self::InvalidOffset { message, .. } | Self::Numeric { message, .. } => message,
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
    /// The log line of a mix: its data types and kernels, and the class whose bounds held it.
    /// Information, not a failure. `first` and `prefill` read one report, so the first of them
    /// to be scored carries the prefill's.
    pub mix: Option<String>,
    pub checks: Vec<Check>,
    pub failures: Vec<String>,
}

/// Shadow verdict for one prompt of one run.
#[derive(Clone, Debug, PartialEq)]
pub enum ShadowVerdict {
    /// Every evaluated phase, and routing check (if MoE) passed.
    Pass {
        phases: Vec<ShadowPhaseResult>,
        routing: Option<RouteScore>,
    },
    /// At least one shadow check failed (metric over bound, or routing flip).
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
        matches!(self, Self::Pass { .. })
    }

    pub fn is_fail(&self) -> bool {
        matches!(self, Self::Fail { .. })
    }

    pub fn is_not_emulated(&self) -> bool {
        matches!(self, Self::NotEmulated(_))
    }

    pub fn reasons(&self) -> &[String] {
        match self {
            Self::Fail { reasons, .. } => reasons,
            _ => &[],
        }
    }

    pub fn structured_failures(&self) -> &[ShadowFailure] {
        match self {
            Self::Fail {
                structured_failures,
                ..
            } => structured_failures,
            _ => &[],
        }
    }

    pub fn phases(&self) -> &[ShadowPhaseResult] {
        match self {
            Self::Pass { phases, .. } | Self::Fail { phases, .. } => phases,
            Self::NotEmulated(_) => &[],
        }
    }

    pub fn routing(&self) -> Option<&RouteScore> {
        match self {
            Self::Pass { routing, .. } | Self::Fail { routing, .. } => routing.as_ref(),
            Self::NotEmulated(_) => None,
        }
    }

    /// Format this prompt's shadow verdict as structured log lines under `label`.
    pub fn format_lines(&self, label: &str) -> String {
        match self {
            Self::NotEmulated(why) => {
                format!("{label}, shadow: NOT_EMULATED ({why})\n")
            }
            Self::Pass { phases, routing } => {
                let mut out = format!("{label}, shadow: PASS\n");
                write_phase_lines(&mut out, phases, routing.as_ref());
                out
            }
            Self::Fail {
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
        if let Some(mix) = &p.mix {
            let _ = writeln!(out, "  {mix}");
        }
    }
    if let Some(rs) = routing {
        let _ = writeln!(
            out,
            "  routing  flips={} misses={}/{} (near={}, widest={:.4e})",
            rs.flips.len(),
            rs.misses.len(),
            rs.scored,
            rs.margins(),
            rs.widest_flip(),
        );
    }
}
