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
//!   expert share (`1 / n_experts`), with [`MIN_TOP1_SCORED`] anti-vacuity.
//!
//! A phase whose Linears mix data types (`PhaseMath::mixed()`, honoring plan 23 S5i's declared
//! f32-router exemption and the F32-stored-weight exemption) is scored like any other, and every
//! metric is held to the strictest bound among the types those Linears computed in, each
//! combined with the phase's KV cache as above ([`ShadowClass::for_phase`]); routers,
//! F32-stored weights and attention are not among them. The mix is printed with its types and
//! kernels, as information.
//!
//! Routing is judged per phase too: a position's near tie is its phase's share
//! ([`ShadowClass::route_near_tie_shares`]), and only a phase that mixes moves off the share the
//! coarsest class over the whole run has.

use super::gate::Scored;
use super::known_defects::{self, KnownDefect, KnownDefectReport, RunEnv, KNOWN_DEFECTS};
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
    ///
    /// A phase that mixes ([`PhaseMath::mixed`], judged per phase, never across phases) takes
    /// instead the finest class among its own Linears, which has the strictest bound on every
    /// metric: [`SHADOW_FLOORS`] never decreases from one class to a coarser one (held by unit
    /// tests). A mixed decode therefore inherits no compute class from the prefill.
    pub fn for_phase(report: &PrecisionReport, phase: OffsetPhase) -> Self {
        let (compute, kv_quant) = Self::compute_and_kv(report, phase);
        Self::from_math_and_kv(compute, kv_quant)
    }

    /// The compute class `phase` is judged in and whether it touched a quantized KV cache: what
    /// [`for_phase`](Self::for_phase) classifies.
    fn compute_and_kv(report: &PrecisionReport, phase: OffsetPhase) -> (MathClass, bool) {
        let own = own_math(report, phase);
        let (_, run_kv_quant) = Self::run_compute_and_kv(report);
        let kv_quant = match phase {
            OffsetPhase::First | OffsetPhase::Prefill => phase_kv_quant(own),
            OffsetPhase::Decode => run_kv_quant,
        };
        let compute = if own.mixed() {
            own.linear.iter().map(|m| m.class()).min()
        } else {
            Some(Self::unmixed_compute(report, phase))
        };
        (compute.unwrap_or(MathClass::F32), kv_quant)
    }

    /// The compute class an unmixed `phase` is judged in: its own coarsest, and for a decode the
    /// coarsest over the prefill's too.
    fn unmixed_compute(report: &PrecisionReport, phase: OffsetPhase) -> MathClass {
        match phase {
            OffsetPhase::First | OffsetPhase::Prefill => {
                report.prefill.effective().unwrap_or(MathClass::F32)
            }
            OffsetPhase::Decode => Self::run_compute_and_kv(report).0,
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
    ///
    /// The floor raises a row's limit, so a mix must not win one. A phase that mixes takes it
    /// only when the class of every type of its own Linears does and so does the class it would
    /// be judged in unmixed: a decode's own types say nothing of an `FP8` or quantized-KV class
    /// it inherits from the prefill, nor a prefill's Linears of its attention's.
    pub fn phase_takes_order_floor(report: &PrecisionReport, phase: OffsetPhase) -> bool {
        let (_, kv_quant) = Self::compute_and_kv(report, phase);
        let takes = |compute| Self::from_math_and_kv(compute, kv_quant).takes_order_floor(kv_quant);
        let own = own_math(report, phase);
        takes(Self::unmixed_compute(report, phase))
            && (!own.mixed() || own.linear.iter().all(|m| takes(m.class())))
    }

    /// Whether any phase of `report` [takes the order floor](Self::phase_takes_order_floor): when
    /// none does, the emulated orders are not worth computing.
    pub fn report_takes_order_floor(report: &PrecisionReport) -> bool {
        OffsetPhase::ALL
            .iter()
            .any(|&p| Self::phase_takes_order_floor(report, p))
    }

    /// Combine a [`MathClass`] of a phase with whether its KV cache is quantized.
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

    /// Fixed MoE routing near-tie thresholds (in multiples of `1 / n_experts`) for the
    /// positions of `report`'s prefill and of its decode.
    ///
    /// A phase that mixes takes the share of its class ([`for_phase`](Self::for_phase)), the
    /// strictest among its own types. One that does not takes the share of the coarsest class
    /// over prefill and decode together, quantized KV cache included, whatever the other does:
    /// routing is one selection made on hidden states that both phases feed.
    pub fn route_near_tie_shares(report: &PrecisionReport) -> (f64, f64) {
        let (compute, kv_quant) = Self::run_compute_and_kv(report);
        let run = floor(
            Self::from_math_and_kv(compute, kv_quant),
            OffsetPhase::Decode,
        );
        let share = |phase| {
            if own_math(report, phase).mixed() {
                floor(Self::for_phase(report, phase), phase).route_near_tie_share
            } else {
                run.route_near_tie_share
            }
        };
        (share(OffsetPhase::Prefill), share(OffsetPhase::Decode))
    }

    /// The coarsest compute class over prefill and decode, and whether either touched a
    /// quantized KV cache.
    fn run_compute_and_kv(report: &PrecisionReport) -> (MathClass, bool) {
        let compute = report.prefill.effective().max(report.decode.effective());
        let kv_quant = phase_kv_quant(&report.prefill) || phase_kv_quant(&report.decode);
        (compute.unwrap_or(MathClass::F32), kv_quant)
    }
}

impl std::fmt::Display for ShadowClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// The half of `report` that `phase`'s own dispatches are in: `first` is scored within the
/// prefill.
fn own_math(report: &PrecisionReport, phase: OffsetPhase) -> &PhaseMath {
    match phase {
        OffsetPhase::First | OffsetPhase::Prefill => &report.prefill,
        OffsetPhase::Decode => &report.decode,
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
            offset_kl_max,
            offset_kl_mean,
        }
    }
}

/// Structured failure atom emitted by [`evaluate_prompt`] so [`super::known_defects`] matches
/// bounded numeric failures without parsing log strings.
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
            ShadowFailure::InvalidOffset { message, .. }
            | ShadowFailure::Numeric { message, .. } => message,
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
    /// Every evaluated phase and routing check (if MoE) passed.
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
                 the {class} bounds",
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
    /// Per-prompt bound/routing failures (raw, before known-defect classification).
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
#[path = "shadow/shadow_tests.rs"]
mod tests;
