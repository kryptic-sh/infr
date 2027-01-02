# Three CPU-vs-Vulkan tests still pass or fail on a whole-vocab logit cosine

2026-08-11.

**Tag:** CR-2026-08-11 · **Blocked on:** the models (none is ≤1B, so none runs
on this box under the iGPU rule)

`cpu_prefill_matches_llama_debug_dump` showed a whole-vocab logit cosine cannot
separate a match from a mismatch: a **correct** V2-Lite row (both engines pick "
Paris", probability cosine 0.9969) scored **0.774**, while two **unrelated**
Qwen3-0.6B rows scored **0.851** (probability cosine 0.0164). The bias every row
of a model shares dominates it.

Swept 2026-10-28: the docs no longer quote an infr-vs-llama.cpp logit cosine as
evidence (`docs/models/deepseek.md`'s YaRN entry carries the correction). The
CPU-vs-Vulkan figures in `docs/models/deepseek.md` and the synthetic tests in
`tests/synthetic_deepseek2/` also assert the two backends' argmax is equal, so
the cosine there is a report, not the gate. What still gates on it, all in
`crates/infr-llama/tests/cpu_backend/`:

- `gpu_seam_matches_cpu_qwen35moe`: top-5 overlap plus `cos > 0.5`.
- `gpu_seam_matches_cpu_diffusion_gemma`: `overlap || cos > 0.78`, then
  `cos > 0.7`. By the figures above an unrelated row clears both.
- `gpu_seam_matches_cpu_diffusion_gemma_denoise`: per row
  `overlap || mask_tie || cos > 0.8`, and a min-row floor of `0.75`.

Their thresholds were calibrated against measured healthy runs (the comments
record 0.74–0.89), which is exactly the range an unrelated pair also reaches.
Replace each with a cosine over softmax probabilities, re-measured on the model
it guards, and show a broken backend fails it. Needs Qwen3.5-MoE and
DiffusionGemma-26B, plus a GPU the user allows them on.

Step 5 of [computed-limits](../plan/computed-limits.md) gives both models cases
on the emulated gate. They replace these tests, and this item closes with them;
the fix above is for a test that is needed sooner.
