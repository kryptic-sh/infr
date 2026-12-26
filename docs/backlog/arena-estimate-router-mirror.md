# The arena-estimate test mirrors the attention router instead of calling it

2026-12-25.

**Tag:** tests · **Blocked on:** nothing

`act_arena_reserve_covers_router_split_scratch_without_score_tile`
(`crates/infr-llama/src/seam/runner/runner_tests/arena_estimate.rs`) predicts
the no-score-tile split-K scratch with a copy of the Vulkan adapter's routing
ladder: `route.rs`'s `static_route_with` gates, `choose.rs`'s chunk policies,
`infr_core::tier`'s adaptive chunk and four shipped floor sets
(`NO_TILE_FLOORS`). The copy exists because `static_route_with` is private to
`infr-vulkan` and `infr-llama` cannot call it, and a later change to the router
would leave the test green while the copy drifts.

The same file also carries the older hand-written op-scratch model
(`analyze_op_scratch`): it knows Linear activation-quant pools, the attention
tiers' Flash/Nonfa/Split-K ranges and the MoE pools, but not the planners added
in `4ce92a17`'s ancestors (`Add`/`RmsNorm`/`GatedRmsNorm`/`GatedAct`/`Hadamard`
`-DQ8` producers, `HeadGate` and `ShortConv` quant pools, DeltaNet split-scan
scratch, fused `Add+RmsNorm`, and the MoE residual/batched additions). Those
buffers are real in the planned arena, so the coverage tests can pass while the
arena needs more; the live `activation_peak` measurement is the check until the
model shares the adapter's collector. It does hold each scratch through the ops
`plan_fusions` absorbs, every fold on, as the adapter's planner does.

`collect_extra_scratch_with` (`crates/infr-vulkan/src/adapter/arena_scratch.rs`)
already routes a graph on CPU without a device. Expose it, or a narrow wrapper
over it, to the test crate and replace both mirrors with a call. Until then, any
change to the attention route, the split-K chunk policy or the adapter's scratch
planners must update this test in the same commit.

The router copy also drifts from the adapter in three details: it reads `kv_q8`
where `route.rs`'s `kv_sides` hands the gates `k_q8_eff`/`v_q8_eff` (a quantized
side the prepass dequantizes is not native Q8 to them); it leaves out the KV
prepass scratch (`kvdeq_k`/`kvdeq_v` in `arena_scratch.rs`); and it pins
`attn_split.decode_min_chunk` to 64 where the slow classes (the GCN and unknown
fixtures) run 16.
