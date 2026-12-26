# The tolerance gates are owed on both AMD Windows cards

2026-12-26.

**Tag:** vulkan · accuracy · amd

On `25e1b4a2e` only `gpu_deep_tolerance_qwen35` has run on the RX 9060 XT and
the Raphael iGPU under Windows; it passed on both. Every other
`gpu_seam_tolerance_*` gate and the deep gates for gemma3 and qwen3 are owed on
both cards, on the tree to be released. The machine has the small models again.

- Run with `INFR_TEST_REQUIRE_MODELS=all`, short gates first. On an earlier tree
  the set took about 5 hours on the RX 9060 XT; the Raphael needs about 6.
- Collect every known defect a gate reports as stale; those go in one change
  that only deletes them. Eight of the RX 9060 XT's are removed, on the seam
  gates of Qwen3-0.6B, Gemma-3 and LFM3 Q4 at `66c3a807c`
  (`docs/testing/gpu-tolerance.md`, "The RX 9060 XT's stale AMD Windows
  entries"). No run on the pruned tree has confirmed the removal yet. Its two
  ERNIE Q4 decode-mix entries were reported stale on 2026-12-24 and not rerun
  since. The seam gates of Qwen3.5-0.8B and Qwen3-1.7B passed at `66c3a807c`.
- The two big models have [an item of their own](amdwin-big-moe-gates.md).
