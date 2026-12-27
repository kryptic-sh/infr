# The activation arena is planned again on every forward

2026-12-27.

**Tag:** vulkan · performance

On the RX 7900 XTX under RADV, Qwen3-1.7B `pp4@d0` stays behind v0.10.0 after
the two host fixes (byte-range barrier tracking, cached `KernelLimits::admits`),
and `memory.act_arena=false` closes the gap. Fusion, scratch and arena planning
take about 0.25 ms of a 3.8 ms forward (host profile).

`infr bench <model> -p 4 -n 0 -r 30`, `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`, tree
`dbc3dd9a1`, under `gatr perf`, mean of a forward and a reversed pass. The arms
with the fixes are **scratch builds**, not the commits that land:

| Arm                                  | t/s    | of v0.10.0 |
| ------------------------------------ | ------ | ---------- |
| v0.10.0                              | 1150.8 |            |
| both fixes                           | 1024.7 | 0.89       |
| both fixes, `rmsnorm.fuse_q8=false`  | 1076.2 | 0.94       |
| both fixes, `memory.act_arena=false` | 1146.1 | 1.00       |

A second run read 0.88 with both fixes and 0.90 with `fuse_q8=false` as well.

**Open:** reuse the arena plan (`plan_arena_with_fallback`) between identical
forwards. A scratch build that only kept the arena's buffer gained 1% or less,
so the planning is the cost to remove, not the allocation. Part of the gap is
also [`multi-row-fused-q8-wide`](multi-row-fused-q8-wide.md).
