# Per-layer `Internal` SSA `TensorId`s for the activation arena

2026-12-25.

**What is open.** `infr-llama` reuses one set of `Internal` `TensorId`s across
all layers. Because `plan_arena_with_scratch`
(`crates/infr-core/src/graph/arena.rs`) tracks one lifetime per `TensorId`,
every `Internal` tensor gets a whole-graph lifetime and stacks under op-scoped
`ExtraScratch` instead of reusing space across non-overlapping phases.

**What it would take.**

- Emit distinct per-layer `Internal` `TensorId`s in `infr-llama`, or split
  lifetimes per def inside `plan_arena` / `plan_arena_with_scratch`
  (`crates/infr-core/src/graph/arena.rs`).
- Update `dense_act_reserve_for` to account for the tighter non-overlapping
  lifetimes.

**Evidence.** On `Qwen3-8B`, `ArenaPlan` is 356 MiB with reused `Internal` IDs
versus a 154 MiB lower bound when phases do not overlap (~200 MiB of remaining
arena savings).
