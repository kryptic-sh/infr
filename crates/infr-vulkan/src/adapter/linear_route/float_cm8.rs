//! When a float `Linear` takes the 8x8x16 cooperative-matrix prefill GEMM.

use infr_core::DType;
use infr_core::backend::Capabilities;
use infr_core::graph::Graph;

use super::mrow::moe_verify_keep_float;

/// Whether a `dt` `Linear` of `m` rows, `in_f` inputs and `out_f` outputs takes
/// `Recorder::matmul_float_cm8_at` (`gemm.float_cm8`, Intel DG2/Alchemist XMX): an F16 or BF16
/// weight on a device whose tile for that type is 8x8x16, with the parameter on. Device init has
/// already turned the parameter off where the device cannot pin the subgroup of 8 its kernels
/// need. `route_caps` is `gemm_route_caps`' answer: a caller without coopmat, or
/// `gemm.float_coopmat` off, keeps the Linear on the non-coopmat tier.
///
/// The kernel pads every dimension and reads the weight by address, so any shape fits and a
/// streamed weight does too. The routes ask only for a Linear the multi-row GEMV band (up to 16
/// rows) does not take. This declines a grid of fewer than `gemm.float_cm8_min_grid` 64x64 tiles,
/// where the fma GEMM is faster, and a weight past the u32 addressing cap, which its 64-row tile
/// cannot split into chunks. It also declines the verify batch [`moe_verify_keep_float`] keeps on
/// f32 activations: this kernel rounds them to the weight's type, and one-row decode does not. A
/// declined Linear takes the route it has with the parameter off: with `gemm.cm8` off, the fma GEMM
/// for `out_f % 64 == 0` and `in_f % 32 == 0`, else the GEMV.
///
/// Shared by the two routes that dispatch the kernel (`float_linear` for F16, `quant_linear` for
/// BF16) and by everything that has to agree with them: their scratch plans, the activation-layout
/// prediction (`linear_q8_consumer_for`), the fused Linear-and-add, which stays unfused here
/// (`fused_prefill_gemm`), and the fused self-conditioning softmax, which is then not planned
/// (`sc_softmax_linear_plan`).
pub(in crate::adapter) fn float_cm8_ok(
    caps: &Capabilities,
    vk: &infr_core::config::VulkanCfg,
    tuning: &crate::tuning::Tuning,
    graph: &Graph,
    route_caps: Option<&Capabilities>,
    dt: DType,
    (m, in_f, out_f): (usize, usize, usize),
) -> bool {
    let tile = match dt {
        DType::F16 => caps.f16_coopmat_8x8(),
        DType::Bf16 => caps.bf16_coopmat_8x8(),
        _ => false,
    };
    tile && m > 1
        && route_caps.is_none()
        && tuning.gemm_float_cm8
        && !moe_verify_keep_float(tuning, graph, m)
        && m.div_ceil(64) * out_f.div_ceil(64) >= tuning.gemm_float_cm8_min_grid
        && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, vk)
}
