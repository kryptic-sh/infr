# The tolerance gates are owed on both AMD Windows cards

2026-12-26.

**Tag:** vulkan · accuracy · amd

On `25e1b4a2e` only `gpu_deep_tolerance_qwen35` has run on the RX 9060 XT and
the Raphael iGPU under Windows; it passed on both. Every other
`gpu_seam_tolerance_*` gate and the deep gates for gemma3 and qwen3 are owed on
both cards, on the tree to be released. The machine has the small models again.

- Run with `INFR_TEST_REQUIRE_MODELS=all`, short gates first. On an earlier tree
  the set took about 5 hours on the RX 9060 XT; the Raphael needs about 6.
- Collect every known defect a gate reports as stale. Ten entries of these two
  cards are expected to be stale, none confirmed; those that are stale go in one
  change that only deletes them.
- The two big models have [an item of their own](amdwin-big-moe-gates.md).
