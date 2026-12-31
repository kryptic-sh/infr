# Metal's DiffusionGemma session start still builds `sc_embT` and gathers the canvas on the host

2026-12-31.

**Tag:** perf · metal · DiffusionGemma

Vulkan's DiffusionGemma session start runs on the card since S1 of
[diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md#s1--session-start-on-the-gpu-sc_embt-and-the-canvas-embedding):
`Backend::embed_transpose` (a dequant-and-transpose kernel from the resident
`token_embd` table into the f16 `sc_embT` `[n_embd, n_vocab]` weight) and
`sc::device_session_start`, which also has the denoise graph gather the canvas
rows (`Op::EmbedGather`). Neither the host f32 `token_embd` table (2.95 GB for
the 26B model) nor the host f16 build buffer (1.48 GB) is materialized on that
path, and the 26B's session `setup` drops 1.27 → 0.35 s on the RX 7900 XTX.

Metal answers `Backend::embed_transpose` false (the trait default), so it keeps
the host transpose (`build_sc_embt`, 0.99–1.01 s on the 26B — the same 0.9–1.0 s
[#224](https://github.com/kryptic-sh/infr/issues/224) reports) and the host
canvas gather in `canvas_inputs`. That is correct and slow, not wrong; no MSL
kernel exists and none has run on an Apple GPU
([metal-diffusion-gemma-unvalidated](metal-diffusion-gemma-unvalidated.md)).

Open:

- **Metal kernel:** an `embed_transpose` MSL kernel over the MSL native decode
  (`DEC16_*`, which `embed_gather.metal` already uses) writing `float16_t` with
  round-to-nearest-even (Metal's default for the conversion, but check the
  device before claiming bit-identity), wired through `MetalBackend`'s
  `embed_transpose`/`build_sc_embt` and its failure-path test; the canvas gather
  follows for free (`Op::EmbedGather` already runs on Metal).
- **No test yet:** Metal's emulated/reference path cannot exercise the kernel
  without a Mac, and the parity suite has no `embed_transpose` case.
