//! One row of the table, and the kinds of stem, compute unit and narrow store it names.

use super::*;

/// One family of build output stems.
#[derive(Clone, Copy, Debug)]
pub enum Stem {
    /// This stem alone.
    Exact(&'static str),
    /// Every stem that starts with this text.
    Prefix(&'static str),
}

impl Stem {
    pub(super) fn matches(self, stem: &str) -> bool {
        match self {
            Self::Exact(name) => stem == name,
            Self::Prefix(prefix) => stem.starts_with(prefix),
        }
    }
}

/// What a kernel's multiplies run on. Kernels that do no matrix or attention arithmetic of their
/// own (a norm, an activation, a quantizer, a reduce) are [`ComputeUnit::Scalar`]; a kernel that
/// only moves or indexes data has no unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComputeUnit {
    /// Floating-point cooperative matrices (`coopMatMulAdd` over f16 or bf16).
    Coopmat,
    /// Integer cooperative matrices (int8 operands, int32 accumulators).
    Int8Coopmat,
    /// FP8 (E4M3) cooperative matrices.
    Fp8Coopmat,
    /// Cooperative-vector matrix-vector multiplies.
    CoopVec,
    /// Native bf16 dot products.
    Bf16Dot,
    /// Packed int8 dot products (`dotPacked4x8`).
    Dp4a,
    /// Plain float multiply-adds: the GEMV, the non-cooperative-matrix GEMM and attention.
    Fma,
    /// Other arithmetic that is not a matrix product.
    Scalar,
}

/// A narrower-than-f32 type a kernel writes: the stores whose rounding is part of its precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    F16,
    Bf16,
    /// int8 codes, with the f16 scales they carry where the format has them.
    Int8,
    Fp8,
}

/// One kernel family and what is claimed about it.
#[derive(Debug)]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "what a row claims is read by the tests that hold the table to it"
    )
)]
pub struct Row {
    /// The build output stems this row covers.
    pub stems: &'static [Stem],
    /// What its multiplies run on, or `None` for a kernel that only moves or indexes data.
    pub unit: Option<ComputeUnit>,
    /// The descriptors a dispatch of these kernels may declare; empty for a kernel that declares
    /// none (everything that is not matrix or attention arithmetic).
    pub allowed: &'static [Precision],
    /// The narrow types these kernels write.
    pub narrow: &'static [Store],
    /// Whether this row marks a router kernel family: a router dispatch using a
    /// stem of this row is exempt from [`infr_core::precision::PhaseMath::mixed`] only when this
    /// is `true`, the row allows only f32 activations with f32 weights, and the dispatch's
    /// [`infr_core::precision::OpRole`] is [`infr_core::precision::OpRole::Router`].
    pub router: bool,
    /// The order each of these kernels sums in, read from its shader, with the stems that sum in
    /// it; a stem in no list states none. It is the kernel's own part, whatever the device: a
    /// backend declares it only where the driver's part is measured, so a dispatch may declare
    /// no order, but never one its stem does not state.
    pub orders: &'static [(Int8Order, &'static [&'static str])],
    /// The harness case that holds these kernels near their emulation.
    pub case: Option<&'static str>,
    /// Why there is no case: what is missing, and the backlog entry that tracks it where a case is
    /// owed.
    pub reason: Option<&'static str>,
}

impl Row {
    pub(super) fn matches(&self, stem: &str) -> bool {
        self.stems.iter().any(|s| s.matches(stem))
    }

    /// The order [`Row::orders`] states for the kernel `stem`.
    #[cfg(test)]
    pub(crate) fn order_of(&self, stem: &str) -> Option<Int8Order> {
        self.orders
            .iter()
            .find(|(_, stems)| stems.contains(&stem))
            .map(|&(order, _)| order)
    }

    /// `true` when this row marks a router kernel and allows strictly f32 activations with f32
    /// weights (`Precision::is_f32_linear`).
    pub(crate) fn is_f32_router(&self) -> bool {
        self.router && !self.allowed.is_empty() && self.allowed.iter().all(|p| p.is_f32_linear())
    }

    /// The row as a failure message names it: its position and first matcher.
    #[cfg(test)]
    pub(super) fn name(&self, index: usize) -> String {
        match self.stems.first() {
            Some(first) => format!("row {index} ({first:?}, ..)"),
            None => format!("row {index} (no stems)"),
        }
    }
}
