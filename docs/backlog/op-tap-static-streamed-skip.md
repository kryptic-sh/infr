# No test sees the static streamed path report its untapped ops

2026-12-26.

**Tag:** tests · **Blocked on:** nothing

A streamed `Linear` is not tapped: its bound weight is a placeholder. Both
lowerings report the whole fused unit through `TapFusions::skip_unit`
(`crates/infr-vulkan/src/adapter/tap_fusions.rs`), so an `Add` folded into the
`Linear` is listed too.
`a_replayed_linear_over_a_streamed_weight_is_reported_untapped` covers the
replay's call site (`replay.rs`) and a CPU test covers `skip_unit`. No test
reaches the static one, `StaticLowering::record_op` (`exec.rs`).

It takes a GPU test like the replay's, on a graph or configuration that
`execute_static` runs (`kernels.vulkan.replay = false`), with a fused
`Linear + Add` over a streamed weight.
