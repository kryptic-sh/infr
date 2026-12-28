//! The data type a phase of a run computed in, read from its precision report.
use super::floor;
use crate::tolerance::offsets::OffsetPhase;
use infr_core::DType;
use infr_core::precision::{MathClass, PhaseMath, PrecisionReport};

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
    pub const ALL: [Self; 6] = [
        Self::F32,
        Self::F16Operand,
        Self::Bf16Operand,
        Self::Kv8,
        Self::Int8,
        Self::Fp8,
    ];

    /// Stable human-readable name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16Operand => "F16-operand",
            Self::Bf16Operand => "BF16-operand",
            Self::Kv8 => "KV8",
            Self::Int8 => "Int8",
            Self::Fp8 => "FP8",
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
    /// instead the finest class among its own Linears, which has the strictest fixed limits on
    /// every metric: [`SHADOW_FLOORS`](super::SHADOW_FLOORS) never decreases from one class to a
    /// coarser one (held by unit tests). A mixed decode therefore inherits no compute class from
    /// the prefill.
    ///
    /// The class decides only the fixed limits of a mix: the floors, the top-1 margin and the
    /// routing share. The computed part of a KL limit
    /// ([`ShadowBound::from_offset`](super::ShadowBound::from_offset)) is
    /// [`SHADOW_KL_MULTIPLE`](super::SHADOW_KL_MULTIPLE) times the offset of the run's own
    /// emulation, mix and all, so where that exceeds the coarsest type's floor the limit is what
    /// that type alone would get. The cost: a small error in the more precise half can hide
    /// behind int8's rounding, and the per-kernel cases have to catch it.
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

    /// Whether the per-row `kl_max` floor from the emulated summation orders
    /// ([`OrderFloor`](super::OrderFloor)) applies to a phase of this class, `kv_quant` saying
    /// whether the phase touched a quantized KV cache.
    ///
    /// The float classes take it (the no-coopmat and other kernel variants of them included), and
    /// so does `Int8` on a float KV cache: the emulated reference's own choice of order moves an
    /// Int8 row by more than the bound, so the limit has to include that spread as the float
    /// classes' does. The class mapping is not changed (`Int8` stays `Int8` on a quantized KV
    /// cache, with its own bounds), but such a phase takes no floor: a quantized KV cache's codes
    /// flip on rounding boundaries, which is why `Kv8` takes none. `FP8` is reserved and has no
    /// emulation to take the orders of. `docs/testing/gpu-tolerance.md` has the evidence and the
    /// measurements.
    pub const fn takes_order_floor(self, kv_quant: bool) -> bool {
        match self {
            Self::F32 | Self::F16Operand | Self::Bf16Operand => true,
            Self::Int8 => !kv_quant,
            Self::Kv8 | Self::Fp8 => false,
        }
    }

    /// [`takes_order_floor`](Self::takes_order_floor) for `phase` of `report`.
    ///
    /// The floor raises a row's limit, so a mix must not win one: a phase that mixes takes it
    /// exactly when it would unmixed, by the class it would be judged in then. No type of the mix
    /// refuses it in that case, since each is that class or a finer one and every class finer
    /// than one that takes the floor takes it too.
    pub fn phase_takes_order_floor(report: &PrecisionReport, phase: OffsetPhase) -> bool {
        let (_, kv_quant) = Self::compute_and_kv(report, phase);
        Self::from_math_and_kv(Self::unmixed_compute(report, phase), kv_quant)
            .takes_order_floor(kv_quant)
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
            (MathClass::Fp8, _) => Self::Fp8,
            (MathClass::Int8, _) => Self::Int8,
            (MathClass::F32 | MathClass::F16Operand | MathClass::Bf16Operand, true) => Self::Kv8,
            (MathClass::Bf16Operand, false) => Self::Bf16Operand,
            (MathClass::F16Operand, false) => Self::F16Operand,
            (MathClass::F32, false) => Self::F32,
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
pub(super) fn own_math(report: &PrecisionReport, phase: OffsetPhase) -> &PhaseMath {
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
