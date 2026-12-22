# 46 — One planned arena for a pass's working buffers

**Status:** approved by the owner 2026-12-22. S0, the estimate, is next
(windows-9060xt). Nothing past S0 is built before the decision below.

## Why

Place the transient (`Activations`) buffers once, by when each is needed, and
reuse the arena on every forward: no allocation in steady state, and possibly a
smaller activation reserve, which leaves more room for cached experts when a MoE
model does not fit the card.

What happens today (`alloc_scratch` and `ScratchPool` in
`crates/infr-vulkan/src/adapter.rs`):

- Every `Internal` graph tensor gets a buffer of its own, held for the whole
  `execute` and then dropped: about 70 of them. The runner already reuses one
  set across layers, so what is left to share is inside a layer.
- Op-internal scratch is pooled by (tag, bytes), so layers already share it.
- The recycler (`recycle.rs`) catches both as they are dropped: by exact size,
  up to `kernels.vulkan.act_recycle_mb` in all, and never an activation of
  `memory.act_pool_max_mib` or more.
- The expert cache gets what is left after the weights, the KV cache, the
  staging, `dense_act_reserve_at` and the post-KV reserve (`moe_expert_budget`).
  The recycler is not in that sum, so only a smaller reserve makes the cache
  larger.

## S0 — The estimate

No GPU, and no change to how infr runs. A CPU-only tool or ignored test builds
the real prefill and decode graphs, finds each `Internal` tensor's first and
last use from `Op::io`, and reports per model:

- the bytes of separate buffers (today), at `alloc_scratch`'s padded sizes;
- the lower bound: the largest sum of live bytes at any op;
- what a simple greedy placement reaches, with the device's buffer alignment;
- the op-internal scratch as well, or a list of what is left out;
- `dense_act_reserve_at` beside them, and the saving as extra cached experts on
  the 30B;
- every `Internal` tensor read before it is fully written, since a new buffer is
  zero-filled today and arena space would not be.

Models: Qwen3-8B, Qwen3-30B-A3B, and one each of gemma, qwen35 and LFM3, at the
default prefill chunk, at depth 0, 16384 and 32768. S0 does not edit
`adapter.rs` or `adapter/`, which linux-9060xt owns until plan 43's M3t lands.

**Decision after S0.** Build it if either holds:

- it frees at least 100 MiB, or 20% of the reserve, on the 8B or the 30B;
- the Windows measurement (`B-ACT-RETAIN-WDDM`) shows prefill at least 1% faster
  from fewer allocations.

Otherwise record the figures in `docs/plan/36-heapr.md`'s S4d, delete this plan
and keep the recycler. The orchestrator brings the figures to the owner.

## If it is built

After plan 43's M3, M4 (adapter part) and M3t.

- **S1 — the planner** in `infr-core`: lifetimes and placement, pure, with CPU
  tests that no two tensors live at once overlap. It lists every holder of a
  scratch buffer outside one `execute` (the decode replay, the multi-GPU
  wrappers, the tolerance taps); each keeps its own buffers until handled.
- **S2 — `Internal` tensors** on Vulkan, behind a tuning parameter, off by
  default.
- **S3 — op-internal scratch** in the same arena.
- **S4 — the reserve:** lower `dense_act_reserve_at` to the planned size, so the
  expert cache grows, with nothing refused at 32k.
- **S5 — defaults:** on where it wins; the recycler is removed once nothing
  needs it (`Breaking`).

## Risks and how each is checked

- **Two live tensors sharing space is silently wrong output.** Output is
  bit-identical with the arena on and off on every model family, and a debug
  mode fills space with junk when a tensor's life ends. Both are shown to fail
  on a planted overlap.
- **Zero-fill.** The tensors S0 lists are cleared explicitly or kept out.
- **Shared space adds barriers**, so ops that overlap on the GPU today may have
  to wait. S2 measures prefill and decode at depth 0, 16384 and 32768.

## Not in this plan

- CPU and Metal: S0's figures say whether they are worth a follow-up.
- Weights, the KV cache, and the expert cache's own slots.
