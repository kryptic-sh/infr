//! The noise floor and near-tie margins per class and phase, and the bound a prompt is held to.
use super::ShadowClass;
use crate::tolerance::metrics::RunScore;
use crate::tolerance::offsets::OffsetPhase;

/// Fixed multiplier applied to the emulated reference's own offset (`ref` vs `emulated`) to form
/// the whole-model GPU-vs-emulated KL bound.
///
/// Grounded in RX 7900 XTX (`Vulkan0`, RADV) and Raphael iGPU (`Vulkan1`, RADV) measurements:
/// healthy GPU-vs-emulated runs land at 0.06×–1.39× of the emulated offset across `F32`,
/// `F16-operand`, `KV8`, and `Int8`, giving ~1.8×–2.5× headroom above real code-flip fluctuation
/// while keeping fine bugs red.
pub const SHADOW_KL_MULTIPLE: f64 = 2.5;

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

use OffsetPhase::{Decode, Denoise, First, Prefill};
use ShadowClass::{Bf16Operand, F16Operand, F32, Fp8, Int8, Kv8};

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
    f(F32, Denoise, 5.0e-5, 1.0e-5, 0.25, 0.10),
    // F16-operand: cooperative-matrix float tier (absorbs WMMA accumulate noise on quiet models;
    // sensitive models scale via their f16-operand offset).
    f(F16Operand, First, 1.0e-4, 2.0e-5, 0.25, 0.25),
    f(F16Operand, Prefill, 1.0e-4, 2.0e-5, 0.25, 0.25),
    f(F16Operand, Decode, 1.0e-4, 2.0e-5, 0.25, 0.25),
    f(F16Operand, Denoise, 1.0e-4, 2.0e-5, 0.25, 0.25),
    // BF16-operand: 7-bit mantissa tier (scaled from the bf16-operand offset budgets).
    f(Bf16Operand, First, 1.0e-3, 2.0e-4, 1.00, 0.50),
    f(Bf16Operand, Prefill, 1.0e-3, 2.0e-4, 1.00, 0.50),
    f(Bf16Operand, Decode, 1.0e-3, 2.0e-4, 1.00, 0.50),
    f(Bf16Operand, Denoise, 1.0e-3, 2.0e-4, 1.00, 0.50),
    // KV8: float compute on a q8_0 KV cache (code-flip noise on q8_0 KV quantizer boundaries;
    // route_near_tie_share stays monotonic with BF16-operand when combined with quantized KV).
    f(Kv8, First, 1.0e-3, 5.0e-4, 1.00, 0.50),
    f(Kv8, Prefill, 5.0e-3, 1.0e-3, 1.00, 0.50),
    f(Kv8, Decode, 5.0e-3, 1.0e-3, 1.00, 0.50),
    f(Kv8, Denoise, 5.0e-3, 1.0e-3, 1.00, 0.50),
    // Int8: 32-element block int8 activations (quantizer code flips; sensitive models like
    // gemma-3-1b scale via their int8 offset).
    f(Int8, First, 1.0e-2, 5.0e-3, 1.50, 0.50),
    f(Int8, Prefill, 1.0e-2, 2.0e-3, 1.50, 0.50),
    f(Int8, Decode, 1.0e-2, 2.0e-3, 1.50, 0.50),
    f(Int8, Denoise, 1.0e-2, 2.0e-3, 1.50, 0.50),
    // FP8: reserved until `infr_core::emulate` emulates FP8 operands.
    f(Fp8, First, 1.0e-2, 5.0e-3, 1.50, 0.50),
    f(Fp8, Prefill, 1.0e-2, 2.0e-3, 1.50, 0.50),
    f(Fp8, Decode, 1.0e-2, 2.0e-3, 1.50, 0.50),
    f(Fp8, Denoise, 1.0e-2, 2.0e-3, 1.50, 0.50),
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
    /// remain finite positive bounds (and [`evaluate_prompt`](super::evaluate_prompt) separately
    /// fails the phase on invalid offsets).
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
        Self {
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
