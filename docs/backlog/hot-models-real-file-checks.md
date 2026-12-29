# Hot model families: remaining real-GGUF, tolerance and iGPU checks

2026-12-29.

`mistral3`, `kimi-k2`, `minimax-m2`, `glm-dsa`, `minimax-m3`, and `kimi-linear`
have all landed on CPU and Vulkan (`mistral4` real-file checks are tracked in
[`mistral4-real-file-check`](mistral4-real-file-check.md); Metal
`Op::MsaIndexer`, `Op::MsaAttention`, `Op::Kda`, and unroped `Op::Mla` stay in
[`39-metal-parity-through-ci.md`](../plan/39-metal-parity-through-ci.md)).

Still open:

- **`mistral3`:** computed-limit `gpu_tolerance` row, `infr serve` on GPU, iGPU
  run, centred `Q4_K` synthetic test, CPU golden, and real-file metadata /
  `tekken` / EOG checks on Mistral Small 3.x and Devstral Small files (only
  `Ministral-3-3B-Instruct-2512` `Q4_K_M` has run).
- **`kimi-k2`:** verify `kimi-k2` token IDs, metadata, and EOG markers on a real
  Kimi-K2 / Kimi-K2.5 GGUF (none in the local cache).
- **`minimax-m2`, `glm-dsa`, `minimax-m3`, `kimi-linear`:** dump real GGUFs to
  verify metadata/tokenizer/EOG against `llama.cpp`, add CPU goldens, run
  real-file Vulkan seam and computed-limit `gpu_tolerance` checks, and run
  `infr compare` ABBA spot checks across discrete and iGPU tiers where files
  fit.
