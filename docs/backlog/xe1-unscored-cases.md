# Gate cases the integrated Xe1 (ANV) has not scored

2026-12-22.

**Kind:** coverage gap on a card to be switched. **Blocked on:** a full sweep of
both candidate cards, which is due and prunes this list; some cases also need
more host memory than that laptop has free. A skipped case leaves its test green
and is named on a `NOT SCORED: ` line (`docs/testing/gpu-tolerance.md`, "Running
it").

- `lfm3-f16` (`gpu_seam_tolerance_lfm3_f16`): skipped, needing about 11.0 GB of
  host memory with 5.6 GB available.
- `exl3_qwen3` (`gpu_seam_tolerance_exl3_qwen3`): passed its rows; the emulated
  verdict is owed, the emulation having refused every prompt before its fix.
- `ernie-21b-moe`
  (`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`, which then
  scores `qwen3-0.6b` neither) and `qwen3-30b-moe`
  (`gpu_seam_tolerance_precision_router_is_not_mixed`): not downloaded, and
  neither can fit in the laptop's 15 GiB of host memory.
- Deep cases, as last recorded 2026-12-14: `gpu_deep_tolerance_gemma3`,
  `gpu_deep_tolerance_qwen3` and `gpu_deep_tolerance_qwen35` all skipped for
  host memory (`docs/testing/gpu-tolerance.md`, "At depth").
