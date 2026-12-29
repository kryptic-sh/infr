# Multimodal and audio architectures from llama.cpp

**Status:** not started (planned 2026-12-29; Stage 1 depends on
[Plan 29](29-image-input.md) for the shared `clip` / `mmproj` image pipeline and
executes after current in-flight CPU plans; Stage 2 executes after
[Plan 61](61-gpu-shaders-for-new-models.md) and
[Plan 62](62-hardware-shader-gaps.md)).

Scoped from `llama.cpp` upstream commit `89a6a4704` (2026-12-02) against
`crates/infr-llama/src/arch.rs`. Covers **10 active** architectures (Track 1A: 5
VLM/OCR backbones, Track 1B: 5 modern local TTS/speech models) plus **1 already
planned in Plan 57 Track 3** (`hunyuan_vl`). The shared `mmproj` / `clip` vision
projector loader, image preprocessing, and `infr serve` `image_url` splicing
live in [Plan 29](29-image-input.md) (`clip` is owned there and is not
double-counted here). Every architecture follows
[the architecture recipe](../models/adding-an-architecture.md) in two stages:
Stage 1 (CPU reference + synthetic `llama.cpp` parity + explicit non-CPU backend
load refusals) before Stage 2 (performant Vulkan GPU shaders + refusal lifts +
computed-limit tolerance gates).

**Related plans & docs:**

- Sibling plans: [2025–2026 decoders](llama-cpp-2025-2026-decoders.md),
  [encoders, diffusion, and drafters](llama-cpp-encoders-diffusion-drafters.md)
- Vision & Hunyuan dependencies:
  [Image input: one pipeline, a family per projector](29-image-input.md)
  (`mmproj` / `clip`, `qwen3vl_merger`, M-RoPE/IMROPE, `image_url`),
  [Tencent Hunyuan and Hy4-Flash](57-tencent-hunyuan-and-hy4-flash.md) (Track 3
  S8–S9 `hy_v4_flash` vision & `hunyuan_vl`)
- GPU & numerics plans:
  [Performant Vulkan GPU shaders for new models](61-gpu-shaders-for-new-models.md),
  [Hardware-aware GPU shader & dispatch gap closure](62-hardware-shader-gaps.md),
  [computed limits](computed-limits.md),
  [Metal parity through CI](39-metal-parity-through-ci.md),
  [shader guidelines](../internals/shader-guidelines.md)

## Out of scope

Older and niche VLM/audio families in `llama.cpp` `89a6a4704` (`cogvlm`,
`chameleon`, `sensenova_u1`, `wavtokenizer-dec`, `tiny-voca`) are intentionally
excluded.

## Stage 1 — CPU Reference, Synthetic `llama.cpp` Parity & Non-CPU Refusals

### Mandatory Stage 1 Engineering Rules

1. **Reuse [Plan 29](29-image-input.md) — no per-family image pipeline:** all
   Track 1A vision-language and OCR decoders plug into Plan 29's `mmproj` /
   `clip` loader, `crcbl-image` decode/preprocess table, placeholder splicing,
   and `non_causal_type` attention span policy rather than duplicating image
   loading per arch.
2. **Recipe order (`steps 0–7`):** read `src/llama-arch.cpp`,
   `src/models/<arch>.cpp`, and `tools/mtmd/` at `89a6a4704`; register in
   `crates/infr-llama/src/arch.rs`, parse metadata in
   `crates/infr-llama/src/config/parse.rs`, load weights in
   `crates/infr-llama/src/seam/weights.rs` + `seam/runner/weight_order.rs`, and
   build the graph in `crates/infr-llama/src/seam/runner/build.rs`.
3. **Explicit non-CPU refusals:** M-RoPE/IMROPE multimodal splices, deepstack
   vision taps, conv1d/transposed-conv vocoders, iSTFT, and RVQ/audio codec ops
   must explicitly refuse `vulkan` and `metal` in `refuse_unimplemented_arch_on`
   (`crates/infr-llama/src/seam/runner/refusals.rs`) until Stage 2 lands.
4. **Stage 1 verification gate:**
   - Synthetic `llama.cpp` CPU parity on text-only prompts (bit-identical to
     existing text paths), image+text spliced prompts (`llama-mtmd-cli` /
     `mtmd_encode` dumps), and audio waveform/codec reference outputs;
   - `seam_op_parity` CPU reference tests for M-RoPE/IMROPE, 1D/transposed
     convolutions, Snake/AdaIN activations, and iSTFT/codec ops;
   - Non-CPU refusal tests and `cpu_backend` goldens where real GGUFs exist.

### Track 1A — Active VLM / OCR Backbones (5 + `hunyuan_vl` in Plan 57)

Already planned elsewhere: **`hunyuan_vl`** (`src/models/hunyuan-vl.cpp`, 158L,
HunyuanOCR + XD-RoPE + `hunyuanvl` perceiver projector) is tracked in
[Plan 57](57-tencent-hunyuan-and-hy4-flash.md) Track 3 (S9) and is not re-sliced
here.

| Slice | Arch string     | Upstream builder (`src/models/`) | Core delta over [Plan 29](29-image-input.md) + infr text runners                                                          |
| ----- | --------------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------- |
| 1A.1  | `qwen2vl`       | `qwen2vl.cpp` (129L)             | Qwen2 decoder + 3D/2D M-RoPE (`rope.dimension_sections`) + Plan 29 `qwen2vl` projector (`mmproj`)                         |
| 1A.2  | `qwen3vl`       | `qwen3vl.cpp` (192L)             | Qwen3 decoder + IMROPE + deepstack multi-layer vision feature injection (`n_deepstack_layers`) + Plan 29 `qwen3vl_merger` |
| 1A.3  | `qwen3vlmoe`    | `qwen3vlmoe.cpp` (181L)          | Qwen3-MoE decoder + IMROPE + deepstack vision taps + Plan 29 `qwen3vl_merger`                                             |
| 1A.4  | `paddleocr`     | `paddleocr.cpp` (93L)            | PaddleOCR-VL decoder (Qwen2/3-style + M-RoPE sections) paired with its Plan 29 projector row                              |
| 1A.5  | `deepseek2-ocr` | `deepseek2ocr.cpp` (97L)         | DeepSeek2 / MLA OCR decoder + Plan 29 projector splicing and OCR prompt markers                                           |

### Track 1B — Modern Local TTS / Speech (5)

Audio input pipelines share Plan 29's chunk-splicing abstraction from the chunk
stage onward; TTS/vocoder/speech-codec outputs add audio emission and streaming
PCM/codec buffers:

| Slice | Arch string | Upstream builder (`src/models/`) | Core delta & new CPU ops                                                                                |
| ----- | ----------- | -------------------------------- | ------------------------------------------------------------------------------------------------------- |
| 1B.1  | `kokoro`    | `kokoro.cpp` (145L)              | StyleTTS2/ISTFTNet TTS graph (`Op::Conv1d`, AdaIN/style norm, Snake/GELU, iSTFT waveform synthesis)     |
| 1B.2  | `qwen3tts`  | `qwen3tts.cpp` (3L)              | Shares `qwen3vl` text/multimodal backbone (`qwen3vl.cpp` lineage) + RVQ audio-token codec head          |
| 1B.3  | `moshi`     | `moshi.cpp` (132L)               | Dual-stream / RQ-Transformer full-duplex speech model (`SiLU` SwiGLU + multi-codebook depformer)        |
| 1B.4  | `zonos3`    | `zonos3.cpp` (351L)              | Hybrid transformer + `ssm_conv` (`Op::Conv1dSilu`) backbone + speaker/emotion conditioning + codec head |
| 1B.5  | `pockettts` | `pockettts.cpp` (135L)           | Lightweight streaming TTS transformer + GELU FFN + audio codec / Mimi-style decoder                     |

## Stage 2 — Performant Vulkan GPU Shaders, Refusal Lifts & Tolerance Gates

### Mandatory Stage 2 Shader & Verification Rules

1. **Follow [`shader-guidelines.md`](../internals/shader-guidelines.md):**
   single-body `#ifdef` shader variants, `.glsl` helpers, coalesced
   `vec4`/`uvec4` loads, `wave64.glsl` subgroup reductions, scalar-base BDA
   (`saddr`), sub-32 KB LDS safety, `precise` `a * b + c` ordering,
   `-DUSE_PARAMS` decode-replay eligibility where applicable, and synced
   `precision_table.rs` / `precision_tokens/*.snap`.
2. **Stage 2 shader slices:**
   - **2.1 — Sectioned M-RoPE / IMROPE & deepstack injection:** add `-DMROPE` /
     `-DIMROPE` into `rope.comp` / `qk_norm_rope.comp` (bit-identical to plain
     NEOX on text-only prompts), and fused token-mask scatter-add for `qwen3vl`
     / `qwen3vlmoe` deepstack vision features.
   - **2.2 — Conv1D / Transposed Conv1D & Vocoder kernels:** coalesced
     shared-memory tiled `conv1d_ph.comp` (standard + `-DDEPTHWISE`,
     `-DTRANSPOSE`), `adain` / `snake` activations, and subgroup-FFT
     `istft.comp` for `kokoro` and `pockettts`.
   - **2.3 — Multi-codebook & full-duplex audio decode:** `moshi` / `qwen3tts` /
     `zonos3` depformer & codebook-head kernels wired for `-DUSE_PARAMS` decode
     replay so real-time audio frame generation avoids per-frame host
     re-recording.
3. **Refusal lifts & Metal boundary:** lift Vulkan refusals in
   `crates/infr-llama/src/seam/runner/refusals.rs` per verified slice; keep
   `metal` refused until ported under [Plan 39](39-metal-parity-through-ci.md).
4. **Verification & computed-limit gates:**
   - `seam_op_parity` for M-RoPE/IMROPE, Conv1D/iSTFT, deepstack scatter, and
     codebook heads;
   - `INFR_PROF_OPS=1` dispatch verification confirming coalesced/tiled kernels;
   - Computed-limit tolerance gates under
     [`computed-limits.md`](computed-limits.md) plus end-to-end multimodal/audio
     parity and `infr compare` throughput checks.
