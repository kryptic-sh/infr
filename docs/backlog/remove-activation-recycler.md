# Remove the activation recycler (`recycle.rs`)

2026-12-25.

**What is open.** With `memory.act_arena` enabled by default, the activation
recycler (`crates/infr-vulkan/src/recycle.rs`) and its two config keys
(`memory.act_pool_max_mib`, `kernels.vulkan.act_recycle_mib`) remain in the tree
because a few paths still allocate or retain scratch outside the planned arena.

**What it would take.**

- Remove `recycle.rs`'s remaining dependencies: `DecodeReplay`
  (`VkDecodePlan::replay` in `crates/infr-vulkan/src/adapter.rs`), outside-arena
  transients (MoE routing, DeltaNet split-scan), and `ScratchPool::fallback`.
- Delete `crates/infr-vulkan/src/recycle.rs`, remove `memory.act_pool_max_mib`
  and `kernels.vulkan.act_recycle_mib`, and add a `Breaking` entry to
  `CHANGELOG.md`.

**Evidence.** Under `memory.act_arena = true`, `pp2048` and `tg128` across all
five cached model families (`Qwen3-8B`, `Qwen3-30B-A3B`, `gemma-3-12b`,
`Qwen3.5-4B-MTP`, `LFM3-1.7B`) recorded zero `ScratchPool` fallback misses.
