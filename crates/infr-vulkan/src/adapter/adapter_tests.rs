//! The adapter's tests: kernel and route choice, GPU parity with host references, mixture of
//! experts, replay and refusals, one child module per concern.

use super::*;
use infr_core::DType;
use infr_core::graph::Graph;
use infr_core::tensor::TensorDesc;

// A file a `#[path]` loads looks for its modules beside itself, so each names its own.
#[path = "adapter_tests/act_arena.rs"]
mod act_arena;
#[path = "adapter_tests/attn_choice.rs"]
mod attn_choice;
#[path = "adapter_tests/attn_cm8.rs"]
mod attn_cm8;
#[path = "adapter_tests/exl3_fold.rs"]
mod exl3_fold;
#[path = "adapter_tests/float_cm8.rs"]
mod float_cm8;
#[path = "adapter_tests/fusion.rs"]
mod fusion;
#[path = "adapter_tests/gemm_choice.rs"]
mod gemm_choice;
#[path = "adapter_tests/gemm_dispatch.rs"]
mod gemm_dispatch;
#[path = "adapter_tests/gemv_choice.rs"]
mod gemv_choice;
#[path = "adapter_tests/host_parity.rs"]
mod host_parity;
#[path = "adapter_tests/kv_write_fusion.rs"]
mod kv_write_fusion;
#[path = "adapter_tests/linear_route.rs"]
mod linear_route;
#[path = "adapter_tests/moe_act_fusion.rs"]
mod moe_act_fusion;
#[path = "adapter_tests/moe_batched.rs"]
mod moe_batched;
#[path = "adapter_tests/moe_choice.rs"]
mod moe_choice;
#[path = "adapter_tests/moe_paged_ab.rs"]
mod moe_paged_ab;
#[path = "adapter_tests/moe_paged_ep.rs"]
mod moe_paged_ep;
#[path = "adapter_tests/moe_paged_handoff.rs"]
mod moe_paged_handoff;
#[path = "adapter_tests/moe_precision.rs"]
mod moe_precision;
#[path = "adapter_tests/moe_small_m.rs"]
mod moe_small_m;
#[path = "adapter_tests/moe_switches.rs"]
mod moe_switches;
#[path = "adapter_tests/op_tap.rs"]
mod op_tap;
#[path = "adapter_tests/precision_filing.rs"]
mod precision_filing;
#[path = "adapter_tests/quant_blocks.rs"]
mod quant_blocks;
#[path = "adapter_tests/refusals.rs"]
mod refusals;
#[path = "adapter_tests/replay.rs"]
mod replay;
#[path = "adapter_tests/replay_cap.rs"]
mod replay_cap;
#[path = "adapter_tests/shader_bounds.rs"]
mod shader_bounds;
#[path = "adapter_tests/tap_units.rs"]
mod tap_units;
#[path = "adapter_tests/tile8_routes.rs"]
mod tile8_routes;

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
