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
            OffsetPhase::Denoise => {
                let compute = match (report.prefill.effective(), report.denoise.effective()) {
                    (Some(p), Some(d)) => p.max(d),
                    (Some(p), None) => p,
                    (None, Some(d)) => d,
                    (None, None) => MathClass::F32,
                };
                let kv_quant = phase_kv_quant(&report.prefill) || phase_kv_quant(&report.denoise);
                (compute, kv_quant)
            }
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

    /// Fixed MoE routing near-tie threshold (in multiples of `1 / n_experts`) for `report`.
    pub fn route_near_tie_share(report: &PrecisionReport) -> f64 {
        let decode = Self::for_phase(report, OffsetPhase::Decode);
        let cls = if report.denoise.is_empty() {
            decode
        } else {
            decode.max(Self::for_phase(report, OffsetPhase::Denoise))
        };
        floor(cls, OffsetPhase::Decode).route_near_tie_share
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
