# 46 — One planned arena for a pass's working buffers

**Status:** **Done** (S0–S5 complete on 2026-12-25; ready to retire, with
removing `recycle.rs` tracked as a follow-up once `DecodeReplay`, `fallback`,
and un-arena'd transients no longer need it).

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
  up to `kernels.vulkan.act_recycle_mib` in all, and never an activation of
  `memory.act_pool_max_mib` or more.
- The expert cache gets what is left after the weights, the KV cache, the
  staging, `dense_act_reserve_at` and the post-KV reserve (`moe_expert_budget`).
  The recycler is not in that sum, so only a smaller reserve makes the cache
  larger.

## S0 — The estimate (done)

CPU-only report in
`crates/infr-llama/src/seam/runner/runner_tests/arena_estimate.rs` over real
prefill (chunk 1024) and decode graphs at depth 0, 16384 and 32768 (256 B
alignment):

- **Qwen3-8B:** 503.1 MiB separate → 154.0 MiB planned arena; **-830.0 MiB
  (84.3%)** vs `dense_act_reserve_at`.
- **Qwen3-30B-A3B:** 520.8 MiB separate → 178.0 MiB planned arena; **-647.0 MiB
  (78.4%)** vs `dense_act_reserve_at` (**+221 extra cached experts** vs reserve,
  **+117** vs separate buffers).
- **gemma-3-12b @ 32k:** **-1906 MiB** vs `dense_act_reserve_at`.
- **Qwen3.5-4B @ 32k:** **-1826 MiB** vs `dense_act_reserve_at`.
- **LFM3-1.7B:** **-515–523 MiB** vs `dense_act_reserve_at`.
- **Greedy fragmentation:** 0 MiB (size-descending first-fit matched the
  simultaneously-live lower bound on every tested graph).
- **Zero-fill list:** none — every used `Internal` tensor across all tested
  models is cleanly written in full before its first read.

**Decision after S0:** **GO** (2026-12-25). Both Qwen3-8B (-830.0 MiB / 84.3%)
and Qwen3-30B-A3B (-647.0 MiB / 78.4%) far exceed the 100 MiB / 20% threshold.

## Scratch holders outside one `execute`

Each of these holds scratch buffers across `execute` calls or across segments,
and keeps its own buffers until handled explicitly:

- **`DecodeReplay`** (`crates/infr-vulkan/src/adapter.rs`, inside
  `VkDecodePlan::replay`): owns persistent
  `scratch: Vec<Option<Box<dyn Buffer>>>`, `params`, optional `ring`, and
  `_transient: Vec<Box<dyn Buffer>>` for the lifetime of the recorded decode
  command buffer because the recorded descriptor sets bind those buffers
  directly.
- **Multi-GPU wrappers** (`TensorParallelBackend` / `TpPlan` in
  `crates/infr-vulkan/src/tp.rs`, `ExpertParallelBackend` / `EpPlan` in
  `crates/infr-vulkan/src/ep.rs`, `PipelineBackend` / `PipelinePlan` in
  `crates/infr-vulkan/src/pipeline.rs`): lower the graph into per-segment plans
  (`multi::segment`, `no_decode_replay = true`, checked by
  `multi::refuse_scratch_across_cuts`) and hold persistent boundary/handoff
  `Activations` (or host staging) buffers in `Prepared` across segments and
  `execute` calls. Each rank's inner `execute` still allocates its own
  per-segment `Internal` scratch.
- **Op tap (`ForwardTap`)** (`crates/infr-vulkan/src/op_tap.rs`): records
  device-to-host copies from `Internal` buffers into host `Staging` buffers
  inside the forward's command buffer (`op_tap::before`/`after`). On
  `DecodeReplay`, `DecodeReplay::tap` retains those staging buffers for the
  lifetime of the tape; on the static path they live for one `execute` and only
  need `(buffer, offset, bytes)` resolution once `Internal` tensors share an
  arena.
- **EXL3 `W_hat` scratch** (`VulkanBackend::exl3_scratch` in
  `crates/infr-vulkan/src/lib.rs`, provisioned by
  `crates/infr-vulkan/src/adapter/exl3_linear.rs::provision_scratch`): one
  backend-owned BDA `Arc<dyn Buffer>` sized to the largest multi-row trellis
  linear across compiled graphs and reused across forwards.

## Build slices

- **S1 — the planner (done)** in `infr-core`
  (`crates/infr-core/src/graph/arena.rs`): pure, backend-neutral lifetimes,
  zero-fill detection, simultaneously-live lower bound, and aligned greedy
  placement for `Internal` tensors plus op-scoped `ExtraScratch` intervals, with
  `ArenaPlan::verify_no_overlaps` and CPU unit/property tests.
- **S2 — `Internal` tensors (done)** on Vulkan, behind `memory.act_arena`
  (default `false`), using `Backing::ActSub` sub-views with bounded descriptor
  ranges (`vkb`, `vkb_off`, `vkb_bytes`), explicit zero-fill for
  `needs_zero_fill` slots, `maxStorageBufferRange` fallback, and GPU
  bit-identity + debug NaN junk-fill + planted-overlap verification.
- **S3 — op-internal scratch (done)** in the same arena, behind
  `memory.act_arena` (default `false`): `ScratchPool` serves pre-planned
  `ActSub` views keyed by `(op_idx, tag, aligned_bytes)` with automatic fallback
  (and staging scratch kept in `fallback`), `adapter/arena_scratch.rs` predicts
  op-internal scratch and `mmv_memo` chains across `AddBias`,
  `alloc_arena_scratch` falls back to `Internal`-only on `maxStorageBufferRange`
  overflow, and CPU + Vulkan GPU tests verify bit-identity, arena hits,
  fallback, and planted scratch overlap + NaN junk-fill.
- **S4 — the reserve (done):** added `Backend::act_arena` (wired on
  `VulkanBackend` from `memory.act_arena`), propagated `act_arena` through
  `PlacementPins` across all session and one-shot scopes, and added
  `dense_act_reserve_for` to compute the analytical planned-arena peak plus
  outside-arena transients (`1.15x`) and unpadded `nonfa_s` score tiles when
  `act_arena` is active, verified across all 5 model families and 32k MoE/KV fit
  budgets.
- **S5 — defaults (done):** validated on RX 7900 XTX (`Vulkan0`, RADV) across
  all 5 cached model families (`Qwen3-8B`, `Qwen3-30B-A3B`, `gemma-3-12b`,
  `Qwen3.5-4B-MTP`, `LFM3-1.7B`): 100% bit-identical output vs
  `memory.act_arena=false`, `pp2048` slightly faster (`Qwen3-8B` 3843.7 vs
  3838.6 t/s; `Qwen3-30B-A3B` 4521.5 vs 4512.5 t/s), `tg128` at `d0` and
  `d16384` within 0.2%, and zero `ScratchPool` fallback misses. Diagnosed the
  `activation reserve too low` warning on `pp2048`: because the runner reuses
  one set of `Internal` `TensorId`s across layers, `plan_arena_with_scratch`
  assigns whole-graph lifetimes to `Internal` tensors (which therefore stack
  under op-scoped `ExtraScratch` rather than overlapping with each other), and
  the runner's `x` input/output buffer (`rows * n_embd * 4`) lives outside the
  arena. Updated `dense_act_reserve_for(..., true)` to model whole-graph
  `Internal`s + `x` + op-scoped `ExtraScratch` peak + un-arena'd transients
  (zero reserve warnings across all 5 models while still cutting the reserve by
  ~55% on `Qwen3-8B` and ~64% on `Qwen3-30B-A3B`), flipped `memory.act_arena`
  default to `true`, and regenerated all 12 tuning snapshots. `recycle.rs` stays
  for now because `DecodeReplay`, `fallback`, and un-arena'd transients still
  use it.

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
