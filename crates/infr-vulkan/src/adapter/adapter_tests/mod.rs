//! The adapter's tests: kernel and route choice, GPU parity with host references, mixture of
//! experts, replay and refusals, one child module per concern.

use super::*;
use infr_core::graph::Graph;
use infr_core::tensor::TensorDesc;
use infr_core::DType;

mod attn_choice;
mod gemm_choice;
mod gemm_dispatch;
mod gemv_choice;
mod host_parity;
mod linear_route;
mod moe;
mod moe_paged_ep;
mod op_tap;
mod quant_blocks;
mod refusals;
mod replay;
mod shader_bounds;

/// A device without cooperative matrices (the only kind that takes the non-coopmat tier), with
/// the packed int8 dot on or off.
fn nc_caps(i8_dot: bool) -> infr_core::backend::Capabilities {
    infr_core::backend::Capabilities {
        i8_dot,
        compute_units: 16,
        max_shared_memory_bytes: 64 * 1024,
        ..Default::default()
    }
}
