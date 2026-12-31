# The DiffusionGemma LM-head softcap is still its own dispatch

2026-12-31.

**Tag:** vulkan · perf

The second half of S4 in
[`docs/plan/diffusion-gemma-beyond-vulkan.md`](../plan/diffusion-gemma-beyond-vulkan.md):
the LM-head `softcap` (`cap · tanh(x / cap)`, `cap = 30` on DiffusionGemma)
still runs as a separate `softcap` dispatch after the LM-head GEMM — 53
dispatches, 26.6 ms over the bench run
(`infr bench --dev Vulkan0 unsloth/diffusiongemma-26B-A4B-it-GGUF -p 0 -n 128 -r 1`),
0.55 ms/step over the 48 denoise steps (the other five are prefill rows).

Open:

- Fold the softcap into the LM-head GEMM epilogue. The graph pattern is
  `Linear(dst = logits)` immediately followed by
  `Softcap(x = logits, dst = logits)`. The project's place for that is a
  fusion-plan pattern in `crates/infr-core/src/fusion.rs` (like `linear_add`),
  with the Vulkan adapter folding it into the routes that carry a `-DSOFTCAP`
  build and recording the standalone `softcap` where they do not, so a device or
  dtype without the epilogue stays correct rather than refused.
- The m = 256 LM head runs the `_ag` warp tiles (`native_gemm_warp_q6k_n128_ag`
  on the Q6_K file), whose stems multiply through `native_gemm_routed_name`
  (`_fa`) and `gemm_res_name` (`_res`, `_srow`). Pick which of those builds get
  `-DSOFTCAP` (the measured RADV shape is the plain `_n128_ag`,
  `gemm.coopmat_fresh_acc` off) and add their precision-token snapshot stems.
- The emulated op-by-op comparison (`Feed` in
  `crates/infr-llama/src/seam/runner/runner_tests/denoise_feed.rs`) attributes a
  fused unit's output to the first op of the unit that writes the tensor and
  bounds it by that op's rounding. An in-place fused epilogue needs the last
  writer and the unit's largest bound, or the emulated and fused outputs are
  never compared. The synthetic DG fixture sets no `final_logit_softcapping`, so
  add a case for the fold.
- Metal: `linear_f16_cmm_ks` would take the same epilogue later (the plan's
  portability note); the split op stays correct there until it does.

Measured state and the rest of S4 are in the plan's S4 entry.
