# Mistral Large 4: real-file metadata, tokenizer and oracle checks

2026-12-29.

`mistral-large4` runs on CPU and Vulkan against synthetic `llama.cpp` parity
fixtures (`crates/infr-llama/tests/synthetic_mistral_large4.rs`), covering
`Op::Ssmax`, `attention.rope_pattern`, `attention.kv_source_map`,
`attention.indexer.types`, `rope_freqs.weight` + YaRN, and
`final_logit_softcapping`. No real Mistral Large 4 GGUF has been dumped.

Still open (`Op::Ssmax` is implemented in `crates/infr-metal` and `refusals.rs`
allows Metal; macOS CI / real-file verification stays in
[`metal-new-models`](../plan/metal-new-models.md)):

- Dump a real `mistral-large4` GGUF and confirm its dimensions, actual
  `rope_pattern` / `kv_source_map` / `indexer.types` usage, and whether its MLA
  width fits the Vulkan MLA kernel's cache-row cap.
- Verify `tekken` tokenizer IDs and EOG markers against `llama.cpp` on a real
  Mistral Large 4 vocabulary (only Ministral 3's vocabulary has been checked).
- On a real file: GPU placement and streaming (checking whether the model fits
  resident on a 24 GB card), CPU logit comparison against `llama.cpp` (or a
  reference logit dump if too large to run locally), a CPU golden, a real-file
  Vulkan seam test, computed-limit `gpu_tolerance`, and an `infr compare` spot
  check.
