# The activation arena is planned again on every forward

2026-12-27.

**Tag:** vulkan · performance

On the RX 7900 XTX under RADV, short prompts stay behind v0.10.0 after the
byte-range barriers, the cached kernel admissions and the row limit of the fused
norm. For Qwen3-1.7B, `memory.act_arena=false` closed the gap on a scratch build
with the first two (1146.1 t/s against v0.10.0's 1150.8). Fusion, scratch and
arena planning take about 0.25 ms of its 3.8 ms forward (host profile). On
Qwen3-8B the same switch changed nothing, and its gap is unexplained.

`infr bench unsloth/<model>-GGUF:Q4_K_M -p 4 -n 0` under `gatr perf`, t/s, the
mean of a forward and a reversed pass, with the code of all three commits before
their last review fixes (1-minute load 0.8 to 5.6):

| Model      | v0.10.0 | with the three commits | of v0.10.0 |
| ---------- | ------- | ---------------------- | ---------- |
| Qwen3-1.7B | 1143.8  | 1067.4                 | 0.933      |
| Qwen3-8B   | 484.7   | 458.6                  | 0.946      |

**Open:**

- Reuse the arena plan (`plan_arena_with_fallback`) between identical forwards.
  A scratch build that only kept the arena's buffer gained 1% or less, so the
  planning is the cost to remove, not the allocation.
- Find the rest of the Qwen3-8B gap. Without the prefill Linear+Add fusion
  (`INFR_FUSE_ADD=0`) it was about 2% faster on a scratch build.
- gemma-3-1b has a gap of its own at depth, not yet traced to the arena
  ([`gemma3-deep-short-prefill-v010-gap`](gemma3-deep-short-prefill-v010-gap.md)).
