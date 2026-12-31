# Hot model families: remaining real-GGUF, tolerance and iGPU checks

2026-12-29, updated 2026-12-30.

`mistral3`, `kimi-k2`, `minimax-m2`, `glm-dsa`, `minimax-m3`, `kimi-linear`,
`seed_oss`, `gpt-oss`, `mimo2`, `step35`, `qwen3next`, `nemotron_h`,
`nemotron_h_moe`, `kimi-k3`, `kimi-k31`, `glm5-next`, `deepseek41`,
`hunyuan-dense`, `hunyuan-moe`, `hy_v3`, `hy_v4`, `hy_v4_flash`, and
`hunyuan_vl` (text decoder) have landed on CPU and Vulkan (`mistral4` real-file
checks are tracked in [`mistral4-real-file-check`](mistral4-real-file-check.md);
`mistral-large4` in
[`mistral-large4-real-file-check`](mistral-large4-real-file-check.md);
`hy_v4_flash` NextN/`DFlash2` draft decision in
[`hy-v4-flash-nextn-draft`](hy-v4-flash-nextn-draft.md)).

On Metal, `Op::MsaIndexer`, `Op::MsaAttention`, `Op::Kda`, unroped `Op::Mla`,
`Op::PleGate`, `Op::LightningIndexerCand`, `Op::IndexPool`/`IndexPoolSelect`,
`Op::Mamba2`, `Op::AttnRes`, `Activation::Situ`, `SwigluClamp::PostAct`,
`grouped_heads` DeltaNet, and Hyper-Connections are implemented in
`crates/infr-metal` and `refusals.rs` allows Metal; only `macos-15` CI /
real-file verification ([`metal-new-models`](../plan/metal-new-models.md))
remains for those families.

Still open:

- **`gpt-oss`:** S2c Metal MXFP4 MoE parity case
  (`moe_ffn_gpt_oss_mxfp4_biased_swiglu_oai_device_parity` in
  `crates/infr-metal/tests/parity/moe.rs`; macOS CI run pending); S2g real-file
  `20b`/`120b` checks (CPU and GPU logits vs `llama.cpp` on identical token ids
  at several prompt lengths including past the sliding window, computed-limit
  `gpu_tolerance` row, tokenizer parity, and `infr compare`).
- **`mistral3`:** computed-limit `gpu_tolerance` row, `infr serve` on GPU, iGPU
  run, centred `Q4_K` synthetic test, CPU golden, and real-file metadata /
  `tekken` / EOG checks on Mistral Small 3.x and Devstral Small files (only
  `Ministral-3-3B-Instruct-2512` `Q4_K_M` has run).
- **`kimi-k2`:** verify `kimi-k2` token IDs, metadata, and EOG markers on a real
  Kimi-K2 / Kimi-K2.5 GGUF (none in the local cache).
- **`minimax-m2`, `glm-dsa`, `minimax-m3`, `kimi-linear`:** dump real GGUFs to
  verify metadata/tokenizer/EOG against `llama.cpp`, add CPU goldens, run
  real-file Vulkan seam and computed-limit `gpu_tolerance` checks, run
  `infr compare` ABBA spot checks across discrete and iGPU tiers where files
  fit, and complete macOS CI verification.
- **`seed_oss`, `mimo2`, `step35`, `qwen3next`, `nemotron_h` / `nemotron_h_moe`,
  `kimi-k3` / `kimi-k31`, `glm5-next`, `deepseek41`:** dump real GGUFs to verify
  `tokenizer.ggml.pre` and EOG markers (`seed_oss`, `mimo2`, `step35` custom
  pre-tokenizer if any, `qwen3next`, `nemotron_h*`, `kimi-k3*` `"kimi-k2"`,
  `glm5-next` `"glm5"`, `deepseek41`), add CPU goldens, run real-file Vulkan
  seam / `gpu_tolerance` / `infr compare` sweeps where files fit, verify
  `deepseek41` `expert_parallel`, and run macOS CI parity.
- **`hunyuan-dense`, `hunyuan-moe`, `hy_v3`, `hy_v4`, `hy_v4_flash`,
  `hunyuan_vl` (text):** dump real GGUFs to verify keys/tensors,
  `tokenizer.ggml.pre` (`hunyuan-dense`, `hunyuan-moe`, `hy_v3`, `hy_v4`,
  `hy_v4_flash`, `hunyuan_vl`), chat templates, and EOG markers; add CPU
  goldens; run CPU/GPU logit parity against `llama.cpp` and `infr compare` spot
  checks; test `hy_v4_flash` ~118 GiB Engram table disk-paged streaming and
  multi-sequence `IndexPool` pools; and complete macOS CI verification (vision
  projectors live in [`image-input`](../plan/image-input.md)).
