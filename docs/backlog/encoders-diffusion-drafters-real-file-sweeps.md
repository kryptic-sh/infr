# Encoders, diffusion and drafters: real-file tolerance rows and throughput checks

2026-12-29.

All 14 architectures — 8 embedding encoders (`nomic-bert`, `nomic-bert-moe`,
`modern-bert`, `jina-bert-v2`, `jina-bert-v3`, `gemma-embedding`,
`gemma-embedding2`, `llama-embed`), 3 text-diffusion models (`dream`, `llada`,
`llada-moe`), and 3 speculative drafters (`eagle3`, `dflash`,
`gemma4-assistant`) — pass synthetic CPU and Vulkan parity
(`crates/infr-llama/tests/`). Metal parity stays in
[`metal-parity-through-ci`](../plan/metal-parity-through-ci.md).

Still open where real GGUFs exist:

- Dump real GGUFs and verify metadata, pooling defaults, tokenizer pre-types,
  and EOG markers against `llama.cpp`.
- Capture CPU goldens (`cpu_backend`) and run real-file Vulkan seam and
  computed-limit `gpu_tolerance` rows (including `dream` / `llada` / `llada-moe`
  diffusion tolerance cases).
- Run `infr compare` / throughput checks against `llama.cpp` / `llama-embedding`
  on real embedding, diffusion, and drafter GGUFs (end-to-end
  target-plus-drafter `SpecChat` wiring for `eagle3`, `dflash`, and
  `gemma4-assistant` is landed in [`models/mtp.md`](../models/mtp.md); real-file
  checks remain open).
