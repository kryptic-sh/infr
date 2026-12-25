//! The non-coopmat tier: the device facts its choice reads, and which tiled GEMM takes a `Linear`.

use super::f32_prefill::kq_f32_prefill;
use super::kq_fma::{fma_wide_plan_for, kq_fma_covers, kq_fma_plan_for};
use super::*;

/// The arms of the non-coopmat tiled prefill GEMM tier (see the NON-COOPMAT comment in
/// `quant_linear`): dp4a mmq for integer-coded weights, the fma warptile for float, and the fp32
/// K-quant tile for the K-quants on a device whose int8 dot is emulated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::adapter) enum NcGemm {
    Mmq,
    Fma,
    /// The wide float FMA prefill tile (`native_gemm_fma.comp` `-DWIDE`): F16/BF16/F32 weights
    /// in a `128 x bn` bank-conflict-free LDS tile with double-buffered register prefetch and
    /// optional split-K, chosen for `m > 64` when the weight offset is 8-element aligned and the
    /// device's shared memory and grid limits admit the plan.
    FmaWide {
        bn: usize,
        splits: usize,
    },
    /// The fp32 K-quant tile (`native_gemm_kq_fma.comp`): the formats of
    /// [`native_gemm_kq_fma_block`](crate::kernels::native_gemm_kq_fma_block) dequantized
    /// in-shader, for parts without fast int8 dot (GCN) where the dp4a mmq emulation is slow. It
    /// carries the plan [`kq_fma_plan`] checked against the device: tile width and k slices.
    ///
    /// [`kq_fma_plan`]: super::kq_fma::kq_fma_plan
    KqFma {
        bn: usize,
        splits: usize,
    },
}

/// The device facts a non-coopmat prefill choice reads: the capability bits, the kernel switches,
/// the resolved tuning, and the widest grid a dispatch may name. Borrowed from a backend in
/// production, and built from plain values in tests so the choice runs without a device.
#[derive(Clone, Copy)]
pub(in crate::adapter) struct NcTier<'a> {
    pub(in crate::adapter) caps: &'a infr_core::backend::Capabilities,
    pub(in crate::adapter) vk: &'a infr_core::config::VulkanCfg,
    pub(in crate::adapter) tuning: &'a crate::tuning::Tuning,
    /// `maxComputeWorkGroupCount[0]`, the fp32 K-quant tile's grid cap.
    pub(in crate::adapter) max_x: u32,
    /// Whether [`mrow_arm`] gives up the int8 multi-row GEMV ([`NcTier::demoting_int8_mrow`]).
    ///
    /// [`mrow_arm`]: super::mrow::mrow_arm
    pub(in crate::adapter) demote_int8_mrow: bool,
}

impl<'a> NcTier<'a> {
    pub(in crate::adapter) fn of(be_: &'a VulkanBackend) -> Self {
        let max_x = be_.kernel_limits().workgroup_count[0];
        #[cfg(test)]
        let max_x = crate::TEST_PLAN_MAX_X
            .with(std::cell::Cell::get)
            .unwrap_or(max_x);
        Self {
            caps: be_.caps(),
            vk: &be_.cfg().kernels.vulkan,
            tuning: be_.tuning(),
            max_x,
            demote_int8_mrow: false,
        }
    }

    /// This tier with [`mrow_arm`] never choosing the int8 multi-row GEMV: its rows take the f32
    /// dequantising one where their band has it and the tiled GEMMs where it does not.
    ///
    /// [`mrow_arm`]: super::mrow::mrow_arm
    pub(in crate::adapter) fn demoting_int8_mrow(self) -> Self {
        Self {
            demote_int8_mrow: true,
            ..self
        }
    }

    /// `of(be_)`, seeing `caps` instead of the device's own where a route changed them
    /// (`gemm_route_caps`).
    pub(in crate::adapter) fn with_caps(
        be_: &'a VulkanBackend,
        caps: &'a Option<infr_core::backend::Capabilities>,
    ) -> Self {
        match caps {
            Some(caps) => Self {
                caps,
                ..Self::of(be_)
            },
            None => Self::of(be_),
        }
    }
}

/// The capabilities a `dt` Linear's route choice sees, or `None` where the device's own apply: the
/// device without f16 coopmat, when the caller turned the coopmat tier off (`coopmat`), when
/// `gemm.float_coopmat` is off and the weight is F16 or BF16, or when `gemm.quant_coopmat` is off
/// and the weight is any other native format. A device seen that way sends the Linear to the
/// non-coopmat tier (`nc_gemm_choice`): the fma GEMM for a float weight, the dp4a mmq GEMM (or the
/// fp32 K-quant tile) for a quantized one. F32 weights have no coopmat GEMM to switch and only
/// follow `coopmat`.
pub(in crate::adapter) fn gemm_route_caps(
    caps: &infr_core::backend::Capabilities,
    dt: infr_core::DType,
    float_coopmat: bool,
    quant_coopmat: bool,
    coopmat: bool,
) -> Option<infr_core::backend::Capabilities> {
    use infr_core::DType::{Bf16, F16, F32};
    let switched_off = match dt {
        F16 | Bf16 => !float_coopmat,
        F32 => false,
        _ => !quant_coopmat,
    };
    (!coopmat || switched_off).then(|| infr_core::backend::Capabilities {
        coopmat_f16: None,
        ..caps.clone()
    })
}

/// Whether the non-coopmat dp4a (`mmq`) tile has a dense build for a `dt` weight: the MoE mmq
/// dtype set plus the Q1 formats whose dense builds carry no MoE mmq (`Q1_0`, `PQ1_0`, `TQ1_0`,
/// `PTQ1_0`). Shared by [`nc_gemm_choice`] and
/// [`prefill_is_f32_only`](super::f32_prefill::prefill_is_f32_only), which must agree or a
/// mixed-quant graph could pick `NcGemm::Mmq` beside `NcGemm::KqFma`.
pub(in crate::adapter) fn nc_mmq_dtype_ok(dt: infr_core::DType) -> bool {
    infr_core::tensor::moe_mmq_ok(dt)
        || crate::kernels::native_gemm_mmq_dense_spv(dt, false).is_some()
}

/// Which non-coopmat tiled GEMM serves a `dt` Linear of `m` rows whose shape passed `gemm_ok`, or
/// `None` when the device has f16 coopmat (the coopmat tier owns it), `INFR_MMQ_FALLBACK=0`
/// disabled the tier, or no build covers `dt`. Shared by `quant_linear` and `float_linear`. With
/// `gemm.mmq` off the tier keeps `NcGemm::KqFma` and `NcGemm::Fma` but never offers
/// `NcGemm::Mmq`, so a quantised weight falls to the fp32 K-quant tile where it covers the shape
/// and to the scalar GEMV where it does not.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of this routing decision"
)]
pub(in crate::adapter) fn nc_gemm_choice(
    t: NcTier<'_>,
    graph: &Graph,
    dt: infr_core::DType,
    gemm_ok: bool,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
) -> Option<NcGemm> {
    if !gemm_ok || t.caps.f16_coopmat() || !t.vk.mmq_fallback {
        return None;
    }
    // The fp32 tile needs whole weight blocks of its format along k and a weight base aligned to
    // them, and a plan this device can build and dispatch; anything else falls through to the arms
    // below. A weight past the BDA addressing cap is declined too: the tiled GEMMs cannot read it,
    // and the caller's kernel choice for it must be the one it makes with the parameter off. The
    // whole prefill must be f32 first: an int8-activation Linear beside an f32 one is a mixed
    // phase, and the tile is not chosen into one (see `prefill_is_f32_only`). The int8 multi-row
    // GEMV does not count against it, because `kq_f32_prefill` has `quant_linear` take it off every
    // Linear of such a graph.
    let kq_fma = if kq_fma_covers(t, dt, m, in_f, out_f, w_off) && kq_f32_prefill(t, graph) {
        kq_fma_plan_for(t, dt, m, in_f, out_f)
    } else {
        None
    };
    if let Some((bn, splits)) = kq_fma {
        // One slice always fits where the plan's did: the grid only narrows.
        let splits = if t.tuning.gemm_kq_fma_split_k {
            splits
        } else {
            1
        };
        Some(NcGemm::KqFma { bn, splits })
    } else if t.caps.i8_dot && t.tuning.gemm_mmq && nc_mmq_dtype_ok(dt) {
        Some(NcGemm::Mmq)
    } else if crate::kernels::native_gemm_fma_kernel_name(dt).is_some() {
        if m > 64
            && w_off.is_multiple_of(8)
            && let Some((bn, splits)) = fma_wide_plan_for(t, m, in_f, out_f)
        {
            let splits = if t.tuning.gemm_kq_fma_split_k {
                splits
            } else {
                1
            };
            Some(NcGemm::FmaWide { bn, splits })
        } else {
            Some(NcGemm::Fma)
        }
    } else {
        None
    }
}
