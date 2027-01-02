# The MoE outlier quantizer: builds without an op test, and a cost measured before its rewrite

2026-11-26, updated 2027-01-02.

- **Builds no op-level test dispatches:** `native_gemm_mmq_q4k_xpg` (the paged
  64-row tile). The dense resident and `_streamed` builds are held to the host
  at a loose bound, and to each other bit for bit, on shared staging code.
  `moe_ffn_batched_experts_hi_switch` reaches one `_hi` tile at one superblock.
- **To re-measure:** the cost of `quant_q8.experts_hi` (changelog and
  `docs/internals/int8-activations.md`, "Speed") was measured before PR #111,
  which adds prefetch registers to the `_hi` builds.
