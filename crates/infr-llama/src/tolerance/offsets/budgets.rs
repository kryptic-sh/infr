//! The accuracy budget of each data type and phase.
use super::{DataTypeProfile, OffsetPhase};

/// Depth-invariant accuracy budget for one `(DataTypeProfile, OffsetPhase)` pair, anchored on the
/// f32 CPU reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OffsetBudget {
    pub profile: DataTypeProfile,
    pub phase: OffsetPhase,
    /// Maximum allowed `KL(f32_ref || emulated)` at any position in this phase.
    pub kl_max: f64,
    /// Maximum allowed mean KL across scored positions in this phase.
    pub kl_mean: f64,
    /// Fixed near-tie exemption (reference top-2 logit margin, in nats) above which top-1 must
    /// agree at every scored position (`top1_agree == top1_scored`).
    pub near_tie: f64,
    /// Fixed MoE routing near-tie threshold, in multiples of the uniform expert share
    /// (`1 / n_experts`), above which zero routing flips are allowed.
    pub route_near_tie_share: f64,
}

const fn b(
    profile: DataTypeProfile,
    phase: OffsetPhase,
    kl_max: f64,
    kl_mean: f64,
    near_tie: f64,
    route_near_tie_share: f64,
) -> OffsetBudget {
    OffsetBudget {
        profile,
        phase,
        kl_max,
        kl_mean,
        near_tie,
        route_near_tie_share,
    }
}

use DataTypeProfile::{Bf16Operand, F16Operand, F32, Int8, Kv8};
use OffsetPhase::{Decode, Denoise, First, Prefill};

/// Per-data-type, depth-invariant offset budgets (one row per `(DataTypeProfile, OffsetPhase)`).
///
/// The same budget applies to both short prompts (`PROMPTS`) and 16K deep prompts (`DEEP_DEPTH`).
/// Budgets are anchored on the f32 CPU reference:
/// - `f32`: exact `0.0` anchor across every metric and phase.
/// - `f16-operand`: cooperative-matrix float tier (f16 GEMM operands + f16 attention Q/P);
///   tighter than `bf16-operand` (10-bit vs 7-bit mantissa) and `int8`.
/// - `bf16-operand`: bfloat16 GEMM operands + f16 attention Q; looser than `f16-operand` because
///   bf16 carries 3 fewer mantissa bits.
/// - `int8`: 32-element block plain int8 activations (`Q8_PLAIN`) + f16 attention Q; `first`
///   positions carry the largest activation outliers and take a wider budget than `prefill` and
///   `decode`.
/// - `kv8`: `q8_0` KV cache quantized from f16-rounded K/V over f32 compute.
pub const BUDGETS: &[OffsetBudget] = &[
    // f32: reference sanity anchor — must be exact zero.
    b(F32, First, 0.0, 0.0, 0.0, 0.0),
    b(F32, Prefill, 0.0, 0.0, 0.0, 0.0),
    b(F32, Decode, 0.0, 0.0, 0.0, 0.0),
    b(F32, Denoise, 0.0, 0.0, 0.0, 0.0),
    // f16-operand: cooperative-matrix float tier (worst measured short: gemma-3-1b
    // kl_max 6.50e-3, kl_mean 1.75e-4, Qwen3-0.6B widest_miss 0.009 nats).
    b(F16Operand, First, 2.5e-3, 5.0e-4, 0.25, 0.25),
    b(F16Operand, Prefill, 1.5e-2, 5.0e-4, 0.25, 0.25),
    b(F16Operand, Decode, 1.5e-2, 5.0e-4, 0.25, 0.25),
    b(F16Operand, Denoise, 1.5e-2, 5.0e-4, 0.25, 0.25),
    // bf16-operand: bfloat16 operand tier (worst measured short: gemma-3-1b
    // kl_max 1.23e-1, kl_mean 6.15e-3, widest_miss 0.441 nats).
    b(Bf16Operand, First, 5.0e-2, 1.5e-2, 1.00, 0.50),
    b(Bf16Operand, Prefill, 3.0e-1, 2.0e-2, 1.00, 0.50),
    b(Bf16Operand, Decode, 3.0e-1, 2.0e-2, 1.00, 0.50),
    b(Bf16Operand, Denoise, 3.0e-1, 2.0e-2, 1.00, 0.50),
    // int8: 32-element block plain int8 activations (worst measured short: gemma-3-1b
    // kl_max 7.53e-1, kl_mean 7.12e-2, widest_miss 2.026 nats).
    b(Int8, First, 1.5, 2.5e-1, 2.50, 0.50),
    b(Int8, Prefill, 1.5, 1.5e-1, 2.50, 0.50),
    b(Int8, Decode, 1.0, 1.0e-1, 2.50, 0.50),
    b(Int8, Denoise, 1.5, 1.5e-1, 2.50, 0.50),
    // kv8: q8_0 KV cache quantized from f16 K/V over f32 compute (worst measured short:
    // Qwen3-1.7B prefill kl_max 1.14e0, gemma-3-1b decode kl_mean 3.52e-2,
    // Qwen3-0.6B widest_miss 1.627 nats).
    b(Kv8, First, 1.5e-1, 5.0e-2, 2.50, 0.25),
    b(Kv8, Prefill, 2.5, 1.0e-1, 2.50, 0.25),
    b(Kv8, Decode, 2.0, 1.0e-1, 2.50, 0.25),
    b(Kv8, Denoise, 2.5, 1.0e-1, 2.50, 0.25),
];

/// Look up the live [`OffsetBudget`] for `(profile, phase)`.
///
/// # Panics
///
/// Panics if [`BUDGETS`] is missing `(profile, phase)` (held by unit tests).
pub fn budget(profile: DataTypeProfile, phase: OffsetPhase) -> &'static OffsetBudget {
    BUDGETS
        .iter()
        .find(|row| row.profile == profile && row.phase == phase)
        .unwrap_or_else(|| panic!("no offset budget for ({profile}, {phase})"))
}
