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
  that only deletes them. Removed so far (`docs/testing/gpu-tolerance.md`, "The
  stale AMD Windows entries"): the RX 9060 XT's on the seam gates of Qwen3-0.6B,
  Gemma-3, LFM3 Q4 and ERNIE Q4, and the Raphael's on those of ERNIE Q4,
  Qwen3-0.6B, Gemma-3 and LFM3 Q4. A rerun of those gates on `dbc3dd9a1` with
  the entries removed confirms the removals, and Gemma-3's on the Raphael ran
  once more with the short-prompt fixes, which also confirms
  `gemma3-1b-gpu-ub32-prefill-top1-rdna2-win`. The RX 9060 XT's seam gates of
  Qwen3.5-0.8B and Qwen3-1.7B passed on a build of `66c3a807c` from before its
  rebase (the same `infr-vulkan` and `infr-core`).
- Open: the Raphael's Gemma-3 gate is red on table rows of prompt 1 (`gpu` and
  `gpu-ub32`) and prompt 2 (`gpu`).
- Open: the same run logs `UNEXPECTED` on prompt 2's prefill of `gpu-float-ub32`
  and `gpu-float-nocoopmat-ub32`, `kl_max` `1.2064e-4` at pos 115 over its row
  limit `1.0666e-4` (shadow bound `6.3913e-5`); a run on a build of `2d58193c3`
  had `7.5218e-5`. Not part of the test failure; cause not looked for yet. The
  RX 9060 XT misses the same cell, `gpu-float-nocoopmat-ub32` prompt 2 prefill
  (`1.2070e-4` at pos 115 on `dbc3dd9a1`), and has an entry for it,
  `gemma3-1b-gpu-float-nocoopmat-ub32-prefill-kl-max-rdna4-win`. RADV's miss
  there is in [`float-prefill-tile-formats`](float-prefill-tile-formats.md).
- The two big models have [an item of their own](amdwin-big-moe-gates.md).
