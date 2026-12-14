//! Plan 23 S7: shadow whole-model gate holding a GPU run to its emulated CPU reference by the
//! data type the run actually computed in (from its [`PrecisionReport`]), never by configuration
//! or model name.
//!
//! # Bounds
//!
//! For each phase (`first`, `prefill`, `decode`) of an emulated GPU run, the gate classifies the
//! run into a [`ShadowClass`] from its [`PrecisionReport`] alone (`F32`, `F16-operand`,
//! `BF16-operand`, `KV8`, `Int8`, `FP8`). The per-phase KL bounds follow Plan 23's rule —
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
//! Metrics judged match Plan 23's design and S6:
//! - `kl_max` and `kl_mean` per phase (`first`, `prefill`, `decode`),
//! - zero top-1 disagreements above a fixed per-class near-tie exemption (in nats), with
//!   [`MIN_TOP1_SCORED`] anti-vacuity across the run's emulated prompts on `prefill` and `decode`,
//! - on routed-expert (MoE) models, zero routing flips past a fixed multiple of the uniform
//!   expert share (`1 / n_experts`), with [`MIN_TOP1_SCORED`] anti-vacuity, and
//! - unmixed phases (`PhaseMath::mixed()` must be `false`, honoring plan 23 S5i's declared
//!   f32-router exemption).

use super::gate::Scored;
use super::known_defects::{self, KnownDefectReport, RunEnv};
use super::metrics::{RouteScore, RunScore};
use super::offsets::OffsetPhase;
use super::order_floor::{judge_kl_max, FloorUse, OrderFloor};
use super::table::{Check, Limit, MIN_TOP1_SCORED};
use infr_core::precision::{Math, MathClass, PhaseMath, PrecisionReport};
use infr_core::DType;
use std::fmt::Write as _;

/// Fixed multiplier applied to the emulated reference's own offset (`ref` vs `emulated`) to form
/// the whole-model GPU-vs-emulated KL bound.
///
/// Grounded in RX 7900 XTX (`Vulkan0`, RADV) and Raphael iGPU (`Vulkan1`, RADV) measurements:
/// healthy GPU-vs-emulated runs land at 0.06×–1.39× of the emulated offset across `F32`,
/// `F16-operand`, `KV8`, and `Int8`, giving ~1.8×–2.5× headroom above real code-flip fluctuation
/// while keeping fine bugs red.
pub const SHADOW_KL_MULTIPLE: f64 = 2.5;

/// Effective arithmetic data type of a phase, derived solely from a [`PrecisionReport`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ShadowClass {
    /// f32 arithmetic on a float KV cache (`F32` / `F16` / `Bf16`).
    F32,
    /// f16-operand (cooperative-matrix) arithmetic on a float KV cache.
    F16Operand,
    /// bf16-operand arithmetic on a float KV cache.
    Bf16Operand,
    /// Float arithmetic (`F32`, `F16-operand`, or `BF16-operand`) on a quantized (`q8_0`) KV cache.
    Kv8,
    /// Int8 activation quantization (with or without a quantized KV cache).
    Int8,
    /// FP8 operands (reserved; currently refused by `Emulation::from_report`).
    Fp8,
}

impl ShadowClass {
    /// Every class, in increasing coarseness order.
    pub const ALL: [ShadowClass; 6] = [
        ShadowClass::F32,
        ShadowClass::F16Operand,
        ShadowClass::Bf16Operand,
        ShadowClass::Kv8,
        ShadowClass::Int8,
        ShadowClass::Fp8,
    ];

    /// Stable human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            ShadowClass::F32 => "F32",
            ShadowClass::F16Operand => "F16-operand",
            ShadowClass::Bf16Operand => "BF16-operand",
            ShadowClass::Kv8 => "KV8",
            ShadowClass::Int8 => "Int8",
            ShadowClass::Fp8 => "FP8",
        }
    }

    /// Derive the effective [`ShadowClass`] for `phase` from `report` alone.
    ///
    /// `first` and `prefill` read `report.prefill`. `decode` takes the coarsest compute class
    /// across `report.prefill` and `report.decode` (and whether either phase used a quantized KV
    /// cache), because decode attends over the KV cache produced during prefill and inherits its
    /// upstream precision noise (for example, `F16-operand` coopmat prefill feeding `F32` decode).
    /// Mixing is still checked strictly per phase ([`PhaseMath::mixed`]), never across phases.
    pub fn for_phase(report: &PrecisionReport, phase: OffsetPhase) -> Self {
        let (compute, kv_quant) = Self::compute_and_kv(report, phase);
        Self::from_math_and_kv(compute, kv_quant)
    }

    /// The coarsest compute class `phase` ran in and whether it touched a quantized KV cache: what
    /// [`for_phase`](Self::for_phase) classifies.
    fn compute_and_kv(report: &PrecisionReport, phase: OffsetPhase) -> (MathClass, bool) {
        match phase {
            OffsetPhase::First | OffsetPhase::Prefill => (
                report.prefill.effective().unwrap_or(MathClass::F32),
                phase_kv_quant(&report.prefill),
            ),
            OffsetPhase::Decode => {
                let compute = match (report.prefill.effective(), report.decode.effective()) {
                    (Some(p), Some(d)) => p.max(d),
                    (Some(p), None) => p,
                    (None, Some(d)) => d,
                    (None, None) => MathClass::F32,
                };
                let kv_quant = phase_kv_quant(&report.prefill) || phase_kv_quant(&report.decode);
                (compute, kv_quant)
            }
        }
    }

    /// Whether the per-row `kl_max` floor from the emulated summation orders ([`OrderFloor`])
    /// applies to a phase of this class, `kv_quant` saying whether the phase touched a quantized
    /// KV cache.
    ///
    /// The float classes take it (the no-coopmat and other kernel variants of them included), and
    /// so does `Int8` on a float KV cache: the emulated reference's own choice of order moves an
    /// Int8 row by more than the bound, so the limit has to include that spread as the float
    /// classes' does. The class mapping is not changed (`Int8` stays `Int8` on a quantized KV
    /// cache, with its own bounds), but such a phase takes no floor: a quantized KV cache's codes
    /// flip on rounding boundaries, which is why `Kv8` takes none. `FP8` is reserved and has no
    /// emulation to take the orders of. Plan 23 S9 and `docs/testing/gpu-tolerance.md` have the
    /// evidence and the measurements.
    pub const fn takes_order_floor(self, kv_quant: bool) -> bool {
        match self {
            ShadowClass::F32 | ShadowClass::F16Operand | ShadowClass::Bf16Operand => true,
            ShadowClass::Int8 => !kv_quant,
            ShadowClass::Kv8 | ShadowClass::Fp8 => false,
        }
    }

    /// [`takes_order_floor`](Self::takes_order_floor) for `phase` of `report`.
    pub fn phase_takes_order_floor(report: &PrecisionReport, phase: OffsetPhase) -> bool {
        let (compute, kv_quant) = Self::compute_and_kv(report, phase);
        Self::from_math_and_kv(compute, kv_quant).takes_order_floor(kv_quant)
    }

    /// Whether any phase of `report` [takes the order floor](Self::phase_takes_order_floor): when
    /// none does, the emulated orders are not worth computing.
    pub fn report_takes_order_floor(report: &PrecisionReport) -> bool {
        OffsetPhase::ALL
            .iter()
            .any(|&p| Self::phase_takes_order_floor(report, p))
    }

    /// Combine a phase's coarsest [`MathClass`] with whether its KV cache is quantized.
    pub const fn from_math_and_kv(compute: MathClass, kv_quant: bool) -> Self {
        match (compute, kv_quant) {
            (MathClass::Fp8, _) => ShadowClass::Fp8,
            (MathClass::Int8, _) => ShadowClass::Int8,
            (MathClass::F32 | MathClass::F16Operand | MathClass::Bf16Operand, true) => {
                ShadowClass::Kv8
            }
            (MathClass::Bf16Operand, false) => ShadowClass::Bf16Operand,
            (MathClass::F16Operand, false) => ShadowClass::F16Operand,
            (MathClass::F32, false) => ShadowClass::F32,
        }
    }

    /// Fixed top-1 near-tie exemption (nats) for `phase` under `report`.
    pub fn near_tie_for_phase(report: &PrecisionReport, phase: OffsetPhase) -> f64 {
        floor(Self::for_phase(report, phase), phase).near_tie
    }

    /// Fixed MoE routing near-tie threshold (in multiples of `1 / n_experts`) for `report`.
    pub fn route_near_tie_share(report: &PrecisionReport) -> f64 {
        floor(
            Self::for_phase(report, OffsetPhase::Decode),
            OffsetPhase::Decode,
        )
        .route_near_tie_share
    }
}

impl std::fmt::Display for ShadowClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// True when `phase` touched any quantized KV cache dtype (anything narrower/other than float
/// `F32`, `F16`, or `Bf16`).
fn phase_kv_quant(phase: &PhaseMath) -> bool {
    phase
        .kv
        .iter()
        .any(|d| !matches!(d, DType::F32 | DType::F16 | DType::Bf16))
}

/// Device- and model-independent noise floor and fixed near-tie margins for one
/// `(ShadowClass, OffsetPhase)` pair.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowFloor {
    pub class: ShadowClass,
    pub phase: OffsetPhase,
    /// Minimum allowed `kl_max` bound when the emulated offset is zero or very small.
    pub kl_max: f64,
    /// Minimum allowed `kl_mean` bound when the emulated offset is zero or very small.
    pub kl_mean: f64,
    /// Fixed top-1 near-tie exemption (emulated reference top-2 logit margin, in nats).
    pub near_tie: f64,
    /// Fixed MoE routing near-tie threshold, in multiples of the uniform share `1 / n_experts`.
    pub route_near_tie_share: f64,
}

const fn f(
    class: ShadowClass,
    phase: OffsetPhase,
    kl_max: f64,
    kl_mean: f64,
    near_tie: f64,
    route_near_tie_share: f64,
) -> ShadowFloor {
    ShadowFloor {
        class,
        phase,
        kl_max,
        kl_mean,
        near_tie,
        route_near_tie_share,
    }
}

use OffsetPhase::{Decode, First, Prefill};
use ShadowClass::{Bf16Operand, F16Operand, Fp8, Int8, Kv8, F32};

/// Per-`(ShadowClass, OffsetPhase)` noise floors and fixed near-tie thresholds.
///
/// The floor absorbs what no op-level emulation models — reduction order, FMA contraction,
/// driver transcendentals, and RDNA3 WMMA accumulate rounding — when the emulated offset itself is
/// zero (as on pure `F32` paths) or tiny on a short prompt. Above the floor, the dynamic bound
/// `offset * SHADOW_KL_MULTIPLE` governs.
pub const SHADOW_FLOORS: &[ShadowFloor] = &[
    // F32: absorbs summation-order and transcendental spread on quiet models while keeping fine
    // planted bugs (~3e-4–1e-3 KL on Qwen3) red; sensitive models (gemma-3-1b) scale via offset.
    f(F32, First, 5.0e-5, 1.0e-5, 0.25, 0.10),
    f(F32, Prefill, 5.0e-5, 1.0e-5, 0.25, 0.10),
    f(F32, Decode, 5.0e-5, 1.0e-5, 0.25, 0.10),
    // F16-operand: cooperative-matrix float tier (absorbs WMMA accumulate noise on quiet models;
    // sensitive models scale via their f16-operand offset).
    f(F16Operand, First, 1.0e-4, 2.0e-5, 0.25, 0.25),
    f(F16Operand, Prefill, 1.0e-4, 2.0e-5, 0.25, 0.25),
    f(F16Operand, Decode, 1.0e-4, 2.0e-5, 0.25, 0.25),
    // BF16-operand: 7-bit mantissa tier (scaled from S6's bf16-operand budgets).
    f(Bf16Operand, First, 1.0e-3, 2.0e-4, 1.00, 0.50),
    f(Bf16Operand, Prefill, 1.0e-3, 2.0e-4, 1.00, 0.50),
    f(Bf16Operand, Decode, 1.0e-3, 2.0e-4, 1.00, 0.50),
    // KV8: float compute on a q8_0 KV cache (code-flip noise on q8_0 KV quantizer boundaries;
    // route_near_tie_share stays monotonic with BF16-operand when combined with quantized KV).
    f(Kv8, First, 1.0e-3, 5.0e-4, 1.00, 0.50),
    f(Kv8, Prefill, 5.0e-3, 1.0e-3, 1.00, 0.50),
    f(Kv8, Decode, 5.0e-3, 1.0e-3, 1.00, 0.50),
    // Int8: 32-element block int8 activations (quantizer code flips; sensitive models like
    // gemma-3-1b scale via their int8 offset).
    f(Int8, First, 1.0e-2, 5.0e-3, 1.50, 0.50),
    f(Int8, Prefill, 1.0e-2, 2.0e-3, 1.50, 0.50),
    f(Int8, Decode, 1.0e-2, 2.0e-3, 1.50, 0.50),
    // FP8: reserved until `infr_core::emulate` emulates FP8 operands.
    f(Fp8, First, 1.0e-2, 5.0e-3, 1.50, 0.50),
    f(Fp8, Prefill, 1.0e-2, 2.0e-3, 1.50, 0.50),
    f(Fp8, Decode, 1.0e-2, 2.0e-3, 1.50, 0.50),
];

/// Look up the [`ShadowFloor`] for `(class, phase)`.
///
/// # Panics
///
/// Panics if [`SHADOW_FLOORS`] is missing `(class, phase)` (held exhaustive by unit tests).
pub fn floor(class: ShadowClass, phase: OffsetPhase) -> &'static ShadowFloor {
    SHADOW_FLOORS
        .iter()
        .find(|row| row.class == class && row.phase == phase)
        .unwrap_or_else(|| panic!("no shadow floor for ({class}, {phase})"))
}

/// Resolved shadow gate bound for one `(ShadowClass, OffsetPhase)` on a specific prompt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowBound {
    pub class: ShadowClass,
    pub phase: OffsetPhase,
    pub kl_max: f64,
    pub kl_mean: f64,
    pub near_tie: f64,
    pub route_near_tie_share: f64,
    /// Measured `kl_max` of the emulated reference against the f32 reference (`0.0` if absent).
    pub offset_kl_max: f64,
    /// Measured `kl_mean` of the emulated reference against the f32 reference (`0.0` if absent).
    pub offset_kl_mean: f64,
}

impl ShadowBound {
    /// Compute the effective shadow bound for `(class, phase)` from the emulated reference's own
    /// `offset` score (`reference_run` vs `emulated_run`).
    ///
    /// Only finite, non-negative offsets scale the bound (`offset * SHADOW_KL_MULTIPLE`); any
    /// non-finite or negative offset falls back to the class floor so `kl_max` and `kl_mean`
    /// remain finite positive bounds (and [`evaluate_prompt`] separately fails the phase on
    /// invalid offsets).
    pub fn from_offset(class: ShadowClass, phase: OffsetPhase, offset: Option<&RunScore>) -> Self {
        let fl = floor(class, phase);
        let (offset_kl_max, offset_kl_mean) = match offset.filter(|s| s.positions > 0) {
            Some(s) => (s.kl.worst.value, s.kl.mean()),
            None => (0.0, 0.0),
        };
        let scale_bound = |v: f64, fl_v: f64| {
            if v.is_finite() && v >= 0.0 {
                (v * SHADOW_KL_MULTIPLE).max(fl_v)
            } else {
                fl_v
            }
        };
        ShadowBound {
            class,
            phase,
            kl_max: scale_bound(offset_kl_max, fl.kl_max),
            kl_mean: scale_bound(offset_kl_mean, fl.kl_mean),
            near_tie: fl.near_tie,
            route_near_tie_share: fl.route_near_tie_share,
            offset_kl_max,
            offset_kl_mean,
        }
    }
}

/// Structured failure atom emitted by [`evaluate_prompt`] so [`super::known_defects`] matches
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
    let mut phases = Vec::with_capacity(3);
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
                OffsetPhase::Decode => true,
            };
            if emit {
                let phase_label = match phase {
                    OffsetPhase::First | OffsetPhase::Prefill => "prefill",
                    OffsetPhase::Decode => "decode",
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
/// Summed directly rather than via [`RunScore::merge`] because short and long prompts of one run
/// may legitimately execute in different [`ShadowClass`]es with different `near_tie` margins.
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
    /// in [`super::known_defects::KNOWN_DEFECTS`] (`known, B-...`), with zero unexpected failures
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
    /// Per-prompt bound/mixed/routing failures (raw, before known-defect classification).
    pub bound_failures: Vec<String>,
    /// Run-level vacuity failures (`top1_scored < MIN_TOP1_SCORED`,
    /// `route_scored < MIN_TOP1_SCORED`).
    pub vacuity_failures: Vec<String>,
    /// All raw shadow failures (`bound_failures` + `vacuity_failures`).
    pub failures: Vec<String>,
    /// Plan 23 S8 known-defect classification (`matched_known`, `unexpected_failures`,
    /// `stale_defects`). Empty when known-defect evaluation was skipped (e.g., Metal
    /// `precision: None` or deep cases).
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
            if let Some(rt) = routing {
                if rt.scored < MIN_TOP1_SCORED {
                    vacuity_failures.push(format!(
                        "{run_name} shadow routing: only {} of {} emulated selections clear the \
                         uniform-share near tie (at least {MIN_TOP1_SCORED} needed, or the \
                         routing check is vacuous)",
                        rt.scored, rt.calls
                    ));
                }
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

        ShadowRunOutcome {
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

    /// Format plan 23 S8 known-defect matches, unexpected shadow failures, and stale known
    /// defects for structured run logs (`None` when all three lists are empty).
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
mod tests {
    use super::*;
    use crate::seam::Routing;
    use crate::tolerance::metrics::RowScore;
    use infr_core::precision::{
        Acc, Act, DispatchTag, Int8Block, Int8Quant, Int8Variant, MinSum, OpRole, Part, Phase,
        Precision, QRound, ScaleType, Weight,
    };
    use infr_cpu::emulation::SumOrder;

    fn linear_tag(phase: Phase, index: u32, act: Act, kernel: &'static str) -> DispatchTag {
        DispatchTag {
            phase,
            role: OpRole::Linear,
            op: "Linear",
            graph: 1,
            index,
            part: Part::Whole,
            prec: Some(Precision::Linear {
                act,
                weight: match act {
                    Act::Int8 { .. } => Weight::Int8Codes {
                        min: MinSum::Stored,
                    },
                    Act::F16 => Weight::F16 { exact: false },
                    _ => Weight::Widened,
                },
                acc: match act {
                    Act::Int8 { .. } => Acc::I32,
                    _ => Acc::F32,
                },
            }),
            rounds: None,
            kv: None,
            kernel,
            router_row: false,
        }
    }

    fn kv_tag(phase: Phase, dt: DType) -> DispatchTag {
        DispatchTag {
            phase,
            role: OpRole::KvWrite,
            op: "WriteKv",
            graph: 1,
            index: 99,
            part: Part::Whole,
            prec: None,
            rounds: None,
            kv: Some(dt),
            kernel: "write_kv",
            router_row: false,
        }
    }

    fn int8_act() -> Act {
        Act::Int8 {
            quant: Int8Quant {
                block: Int8Block::B32,
                variant: Int8Variant::Plain,
                scale: ScaleType::F16,
                rounding: QRound::TiesEven,
            },
            fused: false,
        }
    }

    fn make_phase_score(near_tie: f64, n: usize, kl: f64, margin: f64, agree: bool) -> RunScore {
        let mut rs = RunScore::new(near_tie);
        for i in 0..n {
            rs.add(
                i,
                &RowScore {
                    kl,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    margin,
                    top1_agrees: agree,
                    ref_top1_rank: usize::from(!agree),
                },
            );
        }
        rs
    }

    fn make_scored(near_p: f64, near_d: f64, kl: f64, agree: bool) -> Scored {
        Scored {
            first: make_phase_score(near_p, 2, kl, 1.0, agree),
            prefill: make_phase_score(near_p, 20, kl, 1.0, agree),
            decode: make_phase_score(near_d, 20, kl, 1.0, agree),
        }
    }

    #[test]
    fn shadow_floors_cover_every_class_and_phase() {
        assert_eq!(
            SHADOW_FLOORS.len(),
            ShadowClass::ALL.len() * OffsetPhase::ALL.len()
        );
        for phase in OffsetPhase::ALL {
            let mut prev: Option<&ShadowFloor> = None;
            for class in ShadowClass::ALL {
                let fl = floor(class, phase);
                assert_eq!((fl.class, fl.phase), (class, phase));
                assert!(fl.kl_max > 0.0 && fl.kl_mean > 0.0);
                assert!(fl.kl_max >= fl.kl_mean);
                assert!(fl.near_tie > 0.0);
                assert!(fl.route_near_tie_share > 0.0);
                if let Some(p) = prev {
                    assert!(
                        fl.kl_max >= p.kl_max
                            && fl.kl_mean >= p.kl_mean
                            && fl.near_tie >= p.near_tie
                            && fl.route_near_tie_share >= p.route_near_tie_share,
                        "shadow floor must be non-decreasing across ShadowClass::ALL: \
                         {p:?} vs {fl:?}"
                    );
                }
                prev = Some(fl);
            }
        }
    }

    #[test]
    fn shadow_class_follows_precision_report_not_config_name() {
        // Pure F32 prefill + F32 decode + F16 KV.
        let f32_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
                kv_tag(Phase::Prefill, DType::F16),
                kv_tag(Phase::Decode, DType::F16),
            ],
            &[],
            &[],
        );
        assert_eq!(ShadowClass::for_phase(&f32_rep, First), F32);
        assert_eq!(ShadowClass::for_phase(&f32_rep, Prefill), F32);
        assert_eq!(ShadowClass::for_phase(&f32_rep, Decode), F32);

        // F16-operand prefill + F32 decode: decode inherits F16-operand upstream KV noise, while
        // neither phase is mixed.
        let coop_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_warp_q4k"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
                kv_tag(Phase::Prefill, DType::F16),
                kv_tag(Phase::Decode, DType::F16),
            ],
            &[],
            &[],
        );
        assert!(!coop_rep.prefill.mixed());
        assert!(!coop_rep.decode.mixed());
        assert_eq!(ShadowClass::for_phase(&coop_rep, Prefill), F16Operand);
        assert_eq!(ShadowClass::for_phase(&coop_rep, Decode), F16Operand);

        // Float compute on q8_0 KV cache -> Kv8.
        let kv8_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F16, "native_gemm_warp_q4k"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
                kv_tag(Phase::Prefill, DType::Q8_0),
                kv_tag(Phase::Decode, DType::Q8_0),
            ],
            &[],
            &[],
        );
        assert_eq!(ShadowClass::for_phase(&kv8_rep, Prefill), Kv8);
        assert_eq!(ShadowClass::for_phase(&kv8_rep, Decode), Kv8);

        // Int8 prefill + F32 exempt router (plan 23 S5i): Int8 and NOT mixed.
        let router_tag = DispatchTag {
            phase: Phase::Prefill,
            role: OpRole::Router,
            op: "MoeFfn",
            graph: 1,
            index: 1,
            part: Part::Router,
            prec: Some(Precision::Linear {
                act: Act::F32,
                weight: Weight::F32,
                acc: Acc::F32,
            }),
            rounds: None,
            kv: None,
            kernel: "linear_f32r_mrow8_v4",
            router_row: true,
        };
        let moe_int8 = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, int8_act(), "native_gemm_mmq_q4k_xp"),
                router_tag,
            ],
            &[],
            &[],
        );
        assert!(!moe_int8.prefill.mixed());
        assert_eq!(ShadowClass::for_phase(&moe_int8, Prefill), Int8);
    }

    #[test]
    fn shadow_gate_passes_in_bound_and_fails_every_violation() {
        let f32_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        );
        let near = floor(F32, Prefill).near_tie;
        let zero_off = make_scored(near, near, 0.0, true);

        // 1. Clean in-bound pass (within F32 floor 5e-5 / 1e-5).
        let ok = evaluate_prompt(
            &f32_rep,
            &make_scored(near, near, 5.0e-6, true),
            &zero_off,
            None,
            None,
        );
        assert!(ok.is_pass(), "{ok:?}");

        // 2. Dynamic bound: a sensitive model with emulated offset 2e-4 gets bound 2e-4 * 2.5 =
        //    5e-4, so a GPU distance of 3e-4 passes, while 6e-4 fails.
        let sensitive_off = make_scored(near, near, 2.0e-4, true);
        let ok_sens = evaluate_prompt(
            &f32_rep,
            &make_scored(near, near, 3.0e-4, true),
            &sensitive_off,
            None,
            None,
        );
        assert!(ok_sens.is_pass(), "{ok_sens:?}");
        let fail_sens = evaluate_prompt(
            &f32_rep,
            &make_scored(near, near, 6.0e-4, true),
            &sensitive_off,
            None,
            None,
        );
        assert!(fail_sens.is_fail());
        assert!(fail_sens.reasons().iter().any(|r| r.contains("kl_max")));
        assert!(fail_sens.reasons().iter().any(|r| r.contains("kl_mean")));

        // 3. kl_max over bound while kl_mean is under bound.
        let mut spike = make_scored(near, near, 1.0e-6, true);
        spike.prefill.add(
            99,
            &RowScore {
                kl: 9.0e-5,
                topk_cos: 1.0,
                logit_dev: 0.0,
                margin: 1.0,
                top1_agrees: true,
                ref_top1_rank: 0,
            },
        );
        let fail_max = evaluate_prompt(&f32_rep, &spike, &zero_off, None, None);
        assert!(fail_max.is_fail());
        assert!(fail_max.reasons().iter().any(|r| r.contains("kl_max")));
        assert!(!fail_max.reasons().iter().any(|r| r.contains("kl_mean")));

        // 4. Top-1 disagreement above near-tie fails.
        let fail_top1 = evaluate_prompt(
            &f32_rep,
            &make_scored(near, near, 1.0e-6, false),
            &zero_off,
            None,
            None,
        );
        assert!(fail_top1.is_fail());
        assert!(fail_top1.reasons().iter().any(|r| r.contains("top-1")));

        // 5. Mixed Linear data types inside one phase fails (even at zero KL).
        let mixed_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_q4k"),
                linear_tag(Phase::Prefill, 1, Act::F16, "native_gemm_warp_q4k"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        );
        let fail_mixed = evaluate_prompt(
            &mixed_rep,
            &make_scored(near, near, 0.0, true),
            &zero_off,
            None,
            None,
        );
        assert!(fail_mixed.is_fail());
        assert!(
            fail_mixed
                .reasons()
                .iter()
                .any(|r| r.contains("mixed Linear data types") && r.contains("prefill")),
            "{:?}",
            fail_mixed.reasons()
        );
        // Prefill mixed failure is emitted once (not duplicated for both `first` and `prefill`).
        assert_eq!(
            fail_mixed
                .reasons()
                .iter()
                .filter(|r| r.contains("mixed Linear"))
                .count(),
            1
        );

        // 6. MoE routing flip above uniform-share margin fails.
        let n_expert = 4usize;
        let near_route = floor(F32, Decode).route_near_tie_share / n_expert as f64;
        let r_ref = Routing {
            layers: vec![0],
            n_used: 1,
            n_expert,
            ids: vec![0; 20],
            scores: (0..20).flat_map(|_| [0.5f32, 0.2, 0.2, 0.1]).collect(),
        };
        let mut r_bad = r_ref.clone();
        r_bad.ids[5] = 1; // margin 0.3 > 0.10 / 4 = 0.025
        let mut rs = RouteScore::new(near_route);
        rs.add(&r_ref, &r_bad).unwrap();
        let fail_route = evaluate_prompt(
            &f32_rep,
            &make_scored(near, near, 1.0e-6, true),
            &zero_off,
            Some(rs),
            None,
        );
        assert!(fail_route.is_fail());
        assert!(fail_route.reasons().iter().any(|r| r.contains("routing:")));
    }

    /// A prefill-only [`Scored`] whose row `i` has KL `kls[i]`, every top-1 in agreement.
    fn prefill_rows(near: f64, kls: &[f64]) -> Scored {
        let mut prefill = RunScore::new(near);
        for (i, &kl) in kls.iter().enumerate() {
            prefill.add(
                i,
                &RowScore {
                    kl,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    margin: 1.0,
                    top1_agrees: true,
                    ref_top1_rank: 0,
                },
            );
        }
        Scored {
            first: RunScore::new(near),
            prefill,
            decode: RunScore::new(near),
        }
    }

    /// The rows of a floor test's prefill phase: enough that one row over the bound still leaves
    /// kl_mean, which the floor never changes, inside its bound.
    const ROWS: usize = 64;

    fn f32_prefill_report() -> PrecisionReport {
        PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        )
    }

    /// The prefill rows of a run with KL `at[i].1` at row `at[i].0` and zero elsewhere: a GPU run,
    /// or one pair of emulated orders scored against each other.
    fn gpu_rows(near: f64, at: &[(usize, f64)]) -> Scored {
        let mut kls = [0.0; ROWS];
        for &(row, kl) in at {
            kls[row] = kl;
        }
        prefill_rows(near, &kls)
    }

    /// The floor of `pairs`, the `i`th scored as `Forward` against the `i + 1`th order.
    fn floor_of(pairs: &[Scored]) -> OrderFloor {
        OrderFloor::from_pairs(
            pairs
                .iter()
                .enumerate()
                .map(|(i, s)| ((SumOrder::Forward, SumOrder::ALL[i + 1]), s)),
        )
    }

    fn prefill_phase(v: &ShadowVerdict) -> ShadowPhaseResult {
        match v {
            ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => {
                phases[0].clone()
            }
            ShadowVerdict::NotEmulated(why) => panic!("{why}"),
        }
    }

    #[test]
    fn the_floor_is_the_largest_pairwise_spread_per_row_and_sets_that_rows_limit_exactly() {
        let report = f32_prefill_report();
        let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
        let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
        let zero_off = prefill_rows(near, &[0.0; ROWS]);
        // Three order pairs: row 3's largest KL is 4 bounds (the middle pair's); row 7 moves a
        // thousandth of a bound in every pair.
        let pairs = [
            gpu_rows(near, &[(3, bound), (7, bound * 1.0e-3)]),
            gpu_rows(near, &[(3, bound * 4.0), (7, bound * 1.0e-4)]),
            gpu_rows(near, &[(3, bound * 2.0), (7, bound * 5.0e-4)]),
        ];
        let order_floor = floor_of(&pairs);
        let row_3 = order_floor.phase(OffsetPhase::Prefill)[&3];
        assert_eq!(row_3.kl, bound * 4.0);
        // The middle pair set it.
        assert_eq!(row_3.pair, (SumOrder::Forward, SumOrder::Pairwise));
        let verdict = |at: &[(usize, f64)]| {
            evaluate_prompt(
                &report,
                &gpu_rows(near, at),
                &zero_off,
                None,
                Some(&order_floor),
            )
        };

        // Over the bound, under the floor: the floor passes the row, and the phase says so.
        let saved = verdict(&[(3, bound * 3.0)]);
        assert!(saved.is_pass(), "{:?}", saved.reasons());
        let used = prefill_phase(&saved).floor;
        assert_eq!((used.lifted, used.saved, used.max_ratio), (1, 1, 4.0));
        // The same row with no floor is over the bound: the floor is what passed it.
        assert!(evaluate_prompt(
            &report,
            &gpu_rows(near, &[(3, bound * 3.0)]),
            &zero_off,
            None,
            None
        )
        .is_fail());
        // Exactly at the floor passes; just over it fails.
        assert!(verdict(&[(3, bound * 4.0)]).is_pass());
        assert!(verdict(&[(3, bound * 4.0 * 1.001)]).is_fail());
        // The raise is that row's alone: row 5 has no floor, so over the bound it fails.
        assert!(verdict(&[(5, bound * 3.0)]).is_fail());
        // A planted error far past the spread fails with the floor present.
        assert!(verdict(&[(3, bound * 40.0)]).is_fail());
        assert!(verdict(&[(3, 1.0e-2)]).is_fail());
        // A row with a small spread is held to the bound, not to the spread: it passes under the
        // bound and fails over it.
        let held = verdict(&[(7, bound * 0.9)]);
        assert!(held.is_pass());
        assert_eq!(prefill_phase(&held).floor.saved, 0);
        assert!(verdict(&[(7, bound * 1.1)]).is_fail());
        // A non-finite GPU row fails whatever the floor.
        assert!(verdict(&[(3, f64::NAN)]).is_fail());
    }

    #[test]
    fn only_the_float_and_int8_classes_take_the_floor_and_the_others_are_held_to_the_bound() {
        use Phase::{Decode, Prefill};
        let int8 = PrecisionReport::from_tags(
            &[
                linear_tag(Prefill, 0, int8_act(), "native_mmq"),
                linear_tag(Decode, 0, int8_act(), "native_mmv"),
            ],
            &[],
            &[],
        );
        let q8_kv = PrecisionReport::from_tags(
            &[
                linear_tag(Prefill, 0, Act::F32, "k"),
                kv_tag(Prefill, DType::Q8_0),
                linear_tag(Decode, 0, Act::F32, "k"),
            ],
            &[],
            &[],
        );
        // Int8 compute with a q8_0 KV cache written in the prefill: still the `Int8` class, whose
        // bounds are its own, but a quantized KV cache's codes flip, so it takes no floor.
        let int8_q8_kv = PrecisionReport::from_tags(
            &[
                linear_tag(Prefill, 0, int8_act(), "native_mmq"),
                kv_tag(Prefill, DType::Q8_0),
                linear_tag(Decode, 0, int8_act(), "native_mmv"),
            ],
            &[],
            &[],
        );
        for (name, report, class, applies) in [
            ("f32", f32_prefill_report(), ShadowClass::F32, true),
            ("int8", int8, ShadowClass::Int8, true),
            ("kv8", q8_kv, ShadowClass::Kv8, false),
            (
                "int8 on a q8 kv cache",
                int8_q8_kv,
                ShadowClass::Int8,
                false,
            ),
        ] {
            assert_eq!(
                ShadowClass::for_phase(&report, OffsetPhase::Prefill),
                class,
                "{name}"
            );
            assert_eq!(
                ShadowClass::phase_takes_order_floor(&report, OffsetPhase::Prefill),
                applies,
                "{name}"
            );
            assert_eq!(
                ShadowClass::report_takes_order_floor(&report),
                applies,
                "{name}"
            );
            let near = floor(class, OffsetPhase::Prefill).near_tie;
            let bound = floor(class, OffsetPhase::Prefill).kl_max;
            let zero_off = prefill_rows(near, &[0.0; ROWS]);
            // Row 3 moves four bounds between two emulated orders; the GPU is three bounds off.
            let order_floor = floor_of(&[gpu_rows(near, &[(3, bound * 4.0)])]);
            let gpu = gpu_rows(near, &[(3, bound * 3.0)]);
            let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
            let phase = prefill_phase(&v);
            assert_eq!(v.is_pass(), applies, "{name}: {:?}", v.reasons());
            assert_eq!(phase.floor.active, applies, "{name}");
            assert_eq!(phase.floor.lifted, usize::from(applies), "{name}");
            let line = v.format_lines("run");
            assert_eq!(line.contains("floor=n/a"), !applies, "{name}: {line}");
            if !applies {
                assert!(v.reasons().iter().any(|r| r.contains("kl_max")), "{name}");
            }
        }
    }

    /// Decode takes the class of the coarser of the prefill and decode math, and of a quantized KV
    /// cache in either, so the floor follows the class of each phase, not of its own tags alone.
    #[test]
    fn a_mixed_report_gives_each_phase_the_floor_of_its_own_class() {
        use Phase::{Decode, Prefill};
        let linears = |prefill: Act, decode: Act| {
            PrecisionReport::from_tags(
                &[
                    linear_tag(Prefill, 0, prefill, "k"),
                    linear_tag(Decode, 0, decode, "k"),
                ],
                &[],
                &[],
            )
        };
        let q8_kv_prefill = PrecisionReport::from_tags(
            &[
                linear_tag(Prefill, 0, Act::F32, "k"),
                kv_tag(Prefill, DType::Q8_0),
                linear_tag(Decode, 0, Act::F32, "k"),
            ],
            &[],
            &[],
        );
        // A q8_0 KV cache written only in decode: the prefill phase never touched it, the decode
        // phase did, so the two phases differ in whether they take the floor.
        let q8_kv_decode = |act: Act| {
            PrecisionReport::from_tags(
                &[
                    linear_tag(Prefill, 0, act, "k"),
                    linear_tag(Decode, 0, act, "k"),
                    kv_tag(Decode, DType::Q8_0),
                ],
                &[],
                &[],
            )
        };
        // (name, report, prefill class, decode class, prefill takes the floor, decode takes it)
        let cases = [
            (
                "float, q8 kv in decode only",
                q8_kv_decode(Act::F32),
                ShadowClass::F32,
                ShadowClass::Kv8,
                true,
                false,
            ),
            (
                "int8, q8 kv in decode only",
                q8_kv_decode(int8_act()),
                ShadowClass::Int8,
                ShadowClass::Int8,
                true,
                false,
            ),
            (
                "float prefill, int8 decode",
                linears(Act::F32, int8_act()),
                ShadowClass::F32,
                ShadowClass::Int8,
                true,
                true,
            ),
            (
                "int8 prefill, float decode",
                linears(int8_act(), Act::F32),
                ShadowClass::Int8,
                ShadowClass::Int8,
                true,
                true,
            ),
            (
                "q8 kv prefill, float decode",
                q8_kv_prefill,
                ShadowClass::Kv8,
                ShadowClass::Kv8,
                false,
                false,
            ),
        ];
        for (name, report, prefill_class, decode_class, prefill_floor, decode_floor) in cases {
            assert_eq!(
                ShadowClass::for_phase(&report, OffsetPhase::Prefill),
                prefill_class,
                "{name}"
            );
            assert_eq!(
                ShadowClass::for_phase(&report, OffsetPhase::Decode),
                decode_class,
                "{name}"
            );
            // Each phase: row 3 moves four of its own bounds between two emulated orders, and the
            // GPU is three bounds off, so only a floor can pass it.
            let phase_rows =
                |phase: OffsetPhase, class: ShadowClass, kl_of: &dyn Fn(f64) -> f64| {
                    let f = floor(class, phase);
                    (f.near_tie, gpu_rows(f.near_tie, &[(3, kl_of(f.kl_max))]))
                };
            let (near_p, gpu_p) = phase_rows(OffsetPhase::Prefill, prefill_class, &|b| b * 3.0);
            let (near_d, gpu_d) = phase_rows(OffsetPhase::Decode, decode_class, &|b| b * 3.0);
            let (_, spread_p) = phase_rows(OffsetPhase::Prefill, prefill_class, &|b| b * 4.0);
            let (_, spread_d) = phase_rows(OffsetPhase::Decode, decode_class, &|b| b * 4.0);
            let two = |p: &Scored, d: &Scored, near_p, near_d| Scored {
                first: RunScore::new(near_p),
                prefill: p.prefill.clone(),
                decode: RunScore {
                    near_tie: near_d,
                    ..d.prefill.clone()
                },
            };
            let gpu = two(&gpu_p, &gpu_d, near_p, near_d);
            let zero = two(
                &prefill_rows(near_p, &[0.0; ROWS]),
                &prefill_rows(near_d, &[0.0; ROWS]),
                near_p,
                near_d,
            );
            let order_floor = floor_of(&[two(&spread_p, &spread_d, near_p, near_d)]);
            let v = evaluate_prompt(&report, &gpu, &zero, None, Some(&order_floor));
            let phases = match &v {
                ShadowVerdict::Pass { phases, .. } | ShadowVerdict::Fail { phases, .. } => phases,
                ShadowVerdict::NotEmulated(why) => panic!("{why}"),
            };
            for (phase, takes) in [
                (OffsetPhase::Prefill, prefill_floor),
                (OffsetPhase::Decode, decode_floor),
            ] {
                let p = phases
                    .iter()
                    .find(|p| p.phase == phase)
                    .unwrap_or_else(|| panic!("{name}: no {phase:?} phase"));
                assert_eq!(p.floor.active, takes, "{name} {phase:?}");
                assert_eq!(
                    p.checks[0].pass, takes,
                    "{name} {phase:?}: the kl_max check"
                );
            }
            let line = v.format_lines("run");
            let n_a = line.matches("floor=n/a").count();
            let want = usize::from(!prefill_floor) + usize::from(!decode_floor);
            assert_eq!(n_a, want, "{name}: {line}");
        }
    }

    #[test]
    fn a_non_finite_floor_lifts_nothing() {
        let report = f32_prefill_report();
        let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
        let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
        let zero_off = prefill_rows(near, &[0.0; ROWS]);
        let order_floor = floor_of(&[
            gpu_rows(near, &[(3, f64::INFINITY)]),
            gpu_rows(near, &[(3, f64::NAN)]),
        ]);
        let gpu = gpu_rows(near, &[(3, bound * 3.0)]);
        let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
        assert!(v.is_fail());
        let used = prefill_phase(&v).floor;
        assert_eq!((used.lifted, used.saved), (0, 0));
    }

    #[test]
    fn the_phase_counts_what_the_floor_lifted_and_what_it_saved_and_logs_them() {
        let report = f32_prefill_report();
        let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
        let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
        let zero_off = prefill_rows(near, &[0.0; ROWS]);
        // Three rows lifted (floors 2, 3 and 6 bounds), one below the bound (never lifted).
        let order_floor = floor_of(&[gpu_rows(
            near,
            &[
                (2, bound * 2.0),
                (4, bound * 3.0),
                (9, bound * 6.0),
                (6, bound * 0.5),
            ],
        )]);
        // Row 2 passes only on its floor; row 4 is lifted and passes on the bound anyway; row 6
        // is under the bound. Row 9 is lifted and unmeasured by the GPU (zero).
        let gpu = gpu_rows(
            near,
            &[(2, bound * 1.5), (4, bound * 0.5), (6, bound * 0.9)],
        );
        let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
        assert!(v.is_pass(), "{:?}", v.reasons());
        let used = prefill_phase(&v).floor;
        assert_eq!(used.rows, ROWS);
        assert_eq!(used.lifted, 3);
        assert_eq!(used.saved, 1);
        assert_eq!(used.max_ratio, 6.0);
        // Row 2 is the worst GPU row, with a floor of 2 bounds.
        assert_eq!(used.at_worst, bound * 2.0);
        let line = v.format_lines("run");
        assert!(line.contains("lifted=3/64 saved=1"), "{line}");
        assert!(line.contains("max_floor/bound=6.00"), "{line}");
        // The worst lifted row is row 9, and the log names the pair that set its floor.
        assert_eq!(used.worst_lifted.map(|(pos, _)| pos), Some(9));
        assert!(line.contains("worst_lifted=pos 9"), "{line}");
        assert!(line.contains("set_by=Forward/Reversed"), "{line}");
    }

    #[test]
    fn two_failing_rows_report_the_largest_failing_kl_not_the_largest_ratio() {
        let report = f32_prefill_report();
        let near = floor(ShadowClass::F32, OffsetPhase::Prefill).near_tie;
        let bound = floor(ShadowClass::F32, OffsetPhase::Prefill).kl_max;
        let zero_off = prefill_rows(near, &[0.0; ROWS]);
        // Row 5 has no floor and fails at 3 bounds (ratio 3); row 8 has a floor of 5 bounds and
        // fails at 6 (ratio 1.2) with the larger KL.
        let order_floor = floor_of(&[gpu_rows(near, &[(8, bound * 5.0)])]);
        let gpu = gpu_rows(near, &[(5, bound * 3.0), (8, bound * 6.0)]);
        let v = evaluate_prompt(&report, &gpu, &zero_off, None, Some(&order_floor));
        let ShadowVerdict::Fail {
            structured_failures,
            ..
        } = &v
        else {
            panic!("{v:?}");
        };
        let measured: Vec<f64> = structured_failures
            .iter()
            .filter_map(|f| match f {
                ShadowFailure::Numeric {
                    metric: "kl_max",
                    measured,
                    ..
                } => Some(*measured),
                _ => None,
            })
            .collect();
        assert_eq!(measured, vec![bound * 6.0]);
    }

    #[test]
    fn shadow_run_outcome_enforces_min_top1_scored_and_not_emulated() {
        let f32_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        );
        let near = floor(F32, Prefill).near_tie;
        let zero_off = make_scored(near, near, 0.0, true);

        // Vacuous top1_scored (< MIN_TOP1_SCORED = 16) fails at run finalization.
        let vacuous_scores = Scored {
            first: make_phase_score(near, 2, 0.0, 1.0, true),
            prefill: make_phase_score(near, 5, 0.0, 1.0, true),
            decode: make_phase_score(near, 5, 0.0, 1.0, true),
        };
        let v = evaluate_prompt(&f32_rep, &vacuous_scores, &zero_off, None, None);
        assert!(v.is_pass());
        let run = ShadowRunOutcome::finalize("gpu-float", vec![(0, v)], true);
        assert_eq!(run.status, ShadowRunStatus::Fail);
        assert!(
            run.vacuity_failures
                .iter()
                .any(|f| f.contains("shadow prefill")),
            "{:?}",
            run.vacuity_failures
        );
        assert!(
            run.vacuity_failures
                .iter()
                .any(|f| f.contains("shadow decode")),
            "{:?}",
            run.vacuity_failures
        );

        // All prompts NotEmulated -> ShadowRunStatus::NotEmulated with zero failures.
        let ne = ShadowRunOutcome::finalize(
            "gpu-float",
            vec![(0, ShadowVerdict::NotEmulated("no precision".into()))],
            true,
        );
        assert_eq!(ne.status, ShadowRunStatus::NotEmulated);
        assert_eq!(ne.emulated_prompts, 0);
        assert!(ne.failures.is_empty());

        // `batched_prefill = false` exempts prefill from MIN_TOP1_SCORED while still enforcing
        // decode anti-vacuity.
        let no_prefill_scores = Scored {
            first: RunScore::new(near),
            prefill: RunScore::new(near),
            decode: make_phase_score(near, MIN_TOP1_SCORED, 1.0e-6, 1.0, true),
        };
        let v_no_pf = evaluate_prompt(&f32_rep, &no_prefill_scores, &zero_off, None, None);
        assert!(v_no_pf.is_pass());
        let run_no_pf = ShadowRunOutcome::finalize("gpu-float", vec![(0, v_no_pf)], false);
        assert_eq!(run_no_pf.status, ShadowRunStatus::Pass, "{run_no_pf:?}");
        assert!(run_no_pf.vacuity_failures.is_empty());

        // MoE routing vacuity (`rt.scored < MIN_TOP1_SCORED`) fails finalization even when logits
        // clear MIN_TOP1_SCORED and there are zero routing flips.
        let n_expert = 4usize;
        let near_route = floor(F32, Decode).route_near_tie_share / n_expert as f64;
        let r_small = Routing {
            layers: vec![0],
            n_used: 1,
            n_expert,
            ids: vec![0; 4],
            scores: (0..4).flat_map(|_| [0.5f32, 0.2, 0.2, 0.1]).collect(),
        };
        let mut rs_small = RouteScore::new(near_route);
        rs_small.add(&r_small, &r_small).unwrap();
        let v_route_vac = evaluate_prompt(
            &f32_rep,
            &make_scored(near, near, 1.0e-6, true),
            &zero_off,
            Some(rs_small),
            None,
        );
        assert!(v_route_vac.is_pass());
        let run_route_vac = ShadowRunOutcome::finalize("gpu-float", vec![(0, v_route_vac)], true);
        assert_eq!(run_route_vac.status, ShadowRunStatus::Fail);
        assert!(
            run_route_vac
                .vacuity_failures
                .iter()
                .any(|f| f.contains("shadow routing")),
            "{:?}",
            run_route_vac.vacuity_failures
        );
    }

    #[test]
    fn shadow_gate_rejects_non_finite_or_negative_offset_and_non_finite_gpu_kl() {
        let f32_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        );
        let near = floor(F32, Prefill).near_tie;
        let clean_gpu = make_scored(near, near, 1.0e-6, true);
        let zero_off = make_scored(near, near, 0.0, true);
        let fl_max = floor(F32, Prefill).kl_max;
        let fl_mean = floor(F32, Prefill).kl_mean;

        // +inf, NaN, and negative offsets must clamp bounds to finite class floors AND fail the
        // phase explicitly.
        for bad_offset in [f64::INFINITY, f64::NAN, -1.0e-3] {
            let off_phase = make_phase_score(near, 20, bad_offset, 1.0, true);
            let b = ShadowBound::from_offset(F32, Prefill, Some(&off_phase));
            assert!(
                b.kl_max.is_finite() && b.kl_max == fl_max,
                "bad offset {bad_offset:?} produced bound kl_max {}",
                b.kl_max
            );
            assert!(
                b.kl_mean.is_finite() && b.kl_mean == fl_mean,
                "bad offset {bad_offset:?} produced bound kl_mean {}",
                b.kl_mean
            );
            let bad_off = make_scored(near, near, bad_offset, true);
            let verdict = evaluate_prompt(&f32_rep, &clean_gpu, &bad_off, None, None);
            assert!(
                verdict.is_fail(),
                "bad offset {bad_offset:?} must fail shadow gate: {verdict:?}"
            );
            assert!(
                verdict
                    .reasons()
                    .iter()
                    .any(|r| r.contains("invalid emulated offset")),
                "{:?}",
                verdict.reasons()
            );
        }

        // NaN and +inf GPU KL must fail both kl_max and kl_mean checks (never silently pass via
        // `Check::at_most`'s NaN-lenient comparison).
        for bad_gpu_kl in [f64::NAN, f64::INFINITY] {
            let mut bad_gpu = make_scored(near, near, 1.0e-6, true);
            bad_gpu.prefill.add(
                99,
                &RowScore {
                    kl: bad_gpu_kl,
                    topk_cos: 1.0,
                    logit_dev: 0.0,
                    margin: 1.0,
                    top1_agrees: true,
                    ref_top1_rank: 0,
                },
            );
            let verdict = evaluate_prompt(&f32_rep, &bad_gpu, &zero_off, None, None);
            assert!(
                verdict.is_fail(),
                "non-finite GPU KL {bad_gpu_kl:?} must fail shadow gate: {verdict:?}"
            );
            assert!(
                verdict.reasons().iter().any(|r| r.contains("kl_max"))
                    || verdict.reasons().iter().any(|r| r.contains("kl_mean")),
                "{:?}",
                verdict.reasons()
            );
            // When kl_mean is NaN/+inf it must fail kl_mean; when kl_max is NaN/+inf it must fail
            // kl_max as well.
            let prefill_res = verdict
                .phases()
                .iter()
                .find(|p| p.phase == Prefill)
                .expect("prefill phase");
            assert!(
                !prefill_res.checks[1].pass,
                "kl_mean check must fail for {bad_gpu_kl:?}"
            );
            if bad_gpu_kl.is_infinite() {
                assert!(
                    !prefill_res.checks[0].pass,
                    "kl_max check must fail for +inf"
                );
            }
        }
        // Directly test NaN in `kl.worst.value` (which `RunScore::add` doesn't overwrite if finite
        // rows were added first): a phase whose `kl_max` itself is NaN must also fail `kl_max`.
        let mut nan_max_gpu = make_scored(near, near, 1.0e-6, true);
        nan_max_gpu.prefill.kl.worst.value = f64::NAN;
        let v_nan_max = evaluate_prompt(&f32_rep, &nan_max_gpu, &zero_off, None, None);
        assert!(v_nan_max.is_fail());
        let prefill_res = v_nan_max
            .phases()
            .iter()
            .find(|p| p.phase == Prefill)
            .expect("prefill phase");
        assert!(!prefill_res.checks[0].pass, "NaN kl_max must fail");
        assert!(v_nan_max.reasons().iter().any(|r| r.contains("kl_max")));
    }

    #[test]
    fn unmatched_not_emulated_prompt_sets_shadow_run_status_to_fail() {
        let f32_rep = PrecisionReport::from_tags(
            &[
                linear_tag(Phase::Prefill, 0, Act::F32, "native_gemm_fma"),
                linear_tag(Phase::Decode, 0, Act::F32, "native_q4k"),
            ],
            &[],
            &[],
        );
        let near = floor(F32, Prefill).near_tie;
        let zero_off = make_scored(near, near, 0.0, true);
        let pass_gpu = make_scored(near, near, 1.0e-6, true);
        let pass = evaluate_prompt(&f32_rep, &pass_gpu, &zero_off, None, None);
        assert!(pass.is_pass());

        // 1. Unmatched NotEmulated alongside a passing prompt -> Fail.
        let with_pass = ShadowRunOutcome::finalize_for(
            "synthetic-f32",
            "gpu",
            Some(&RunEnv::coopmat()),
            vec![
                (0, pass),
                (
                    1,
                    ShadowVerdict::NotEmulated("unexpected refusal reason".into()),
                ),
            ],
            true,
            true,
        );
        assert_eq!(with_pass.status, ShadowRunStatus::Fail);
        assert_eq!(with_pass.known_defects.unexpected_not_emulated.len(), 1);
        assert_eq!(with_pass.known_defects.unexpected_failures.len(), 1);

        // 2. Unmatched NotEmulated alongside a matched-known NotEmulated prompt -> Fail.
        let with_known = ShadowRunOutcome::finalize_for(
            "synthetic-f16",
            "gpu-ub32",
            Some(&RunEnv::coopmat()),
            vec![
                (
                    1,
                    ShadowVerdict::NotEmulated("the report is refused: 13 conflicted ops".into()),
                ),
                (
                    2,
                    ShadowVerdict::NotEmulated("unexpected refusal reason".into()),
                ),
            ],
            true,
            true,
        );
        assert_eq!(with_known.status, ShadowRunStatus::Fail);
        assert_eq!(with_known.known_defects.matched_known.len(), 1);
        assert_eq!(with_known.known_defects.unexpected_not_emulated.len(), 1);
        assert!(with_known.known_defects.stale_defects.is_empty());
    }
}
