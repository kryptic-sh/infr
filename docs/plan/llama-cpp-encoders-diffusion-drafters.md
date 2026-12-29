# Encoders, diffusion, and speculative drafters from llama.cpp

**Status:** in progress (2026-12-29): Track 1A (8/8 modern embeddings) + Stage
2.1 (embeddings Vulkan) and Track 1C (3/3 text diffusion) + Stage 2.3 (text
diffusion Vulkan) are complete; Track 1B / Stage 2.2 (speculative drafters
`eagle3`, `dflash`, `gemma4-assistant`) is in progress, and real-file
tolerance/perf sweeps + Metal parity ([Plan 39](39-metal-parity-through-ci.md))
remain open.

Scoped from `llama.cpp` upstream commit `89a6a4704` (2026-12-02) against
`crates/infr-llama/src/arch.rs`. Covers **14 active** non-causal embedding,
speculative drafter, and text diffusion architectures (Track 1A: 8, Track 1B: 3,
Track 1C: 3). Every architecture follows
[the architecture recipe](../models/adding-an-architecture.md) in two stages:
Stage 1 (CPU reference + synthetic `llama.cpp` parity + explicit non-CPU backend
load refusals) before Stage 2 (performant Vulkan GPU shaders + refusal lifts +
computed-limit tolerance gates).

**Related plans & docs:**

- Sibling plans: [2025–2026 decoders](llama-cpp-2025-2026-decoders.md),
  [multimodal and audio](llama-cpp-multimodal-audio.md)
- Diffusion, MTP, and serving plans:
  [`../models/diffusion-gemma.md`](../models/diffusion-gemma.md),
  [DiffusionGemma in the tolerance gate](diffusion-gemma-tolerance.md),
  [Image generation](30-image-generation.md),
  [`../models/mtp.md`](../models/mtp.md), [Serve API](59-serve-api.md)
  (`/v1/embeddings`),
  [Tencent Hunyuan and Hy4-Flash](57-tencent-hunyuan-and-hy4-flash.md) (Track 3
  `dflash` context)
- GPU & numerics plans:
  [Performant Vulkan GPU shaders for new models](61-gpu-shaders-for-new-models.md),
  [Hardware-aware GPU shader & dispatch gap closure](62-hardware-shader-gaps.md),
  [computed limits](computed-limits.md),
  [Metal parity through CI](39-metal-parity-through-ci.md),
  [shader guidelines](../internals/shader-guidelines.md)

## Out of scope

Legacy `bert`, encoder-decoder `t5` / `t5encoder`, `rnd1`, and span-scoring /
decision heads (`clef`, `clef-omni`, `vllm-decision2`) in `llama.cpp`
`89a6a4704` are intentionally excluded.

## Stage 1 — CPU Reference, Synthetic `llama.cpp` Parity & Non-CPU Refusals

### Mandatory Stage 1 Engineering Rules

1. **Recipe order (`steps 0–7`):** read `src/llama-arch.cpp` and
   `src/models/<arch>.cpp` at `89a6a4704`; register in
   `crates/infr-llama/src/arch.rs`, parse in
   `crates/infr-llama/src/config/parse.rs`, load weights in
   `crates/infr-llama/src/seam/weights.rs` + `seam/runner/weight_order.rs`, and
   assemble the graph in `crates/infr-llama/src/seam/runner/build.rs`.
2. **Explicit non-CPU refusals:** bidirectional attention, pooling heads,
   diffusion unmasking, and drafter tree masks must explicitly refuse `vulkan`
   and `metal` in `refuse_unimplemented_arch_on`
   (`crates/infr-llama/src/seam/runner/refusals.rs`) until Stage 2 lands.
3. **Host discipline:** keep host work `O(N)` and allocation-free
   (`Op::visit_io`), and reuse `AttnMask::Canvas` (from `diffusion-gemma`) /
   KV-free attention where non-causal masks apply.
4. **Stage 1 verification gate:**
   - Synthetic `llama.cpp` CPU parity on embeddings (`/v1/embeddings`), drafter
     acceptance/log probabilities, and diffusion step logits;
   - `seam_op_parity` CPU reference tests for every new `Op` (bidirectional
     attention without KV cache, GELU-erf, pooling heads, tree-mask attention);
   - Config, pooling-type, and non-CPU refusal unit tests, plus `cpu_backend`
     goldens when real GGUFs are available.

### Track 1A — Modern Embeddings (8)

Wired to `infr serve`'s `/v1/embeddings` endpoint ([Plan 59](59-serve-api.md)),
supporting mean / CLS / last-token pooling and L2 normalization per GGUF
metadata:

| Slice | Architectures (8 total)                                                 | Upstream builder (`src/models/`)                                 | Core delta over infr today                                                                                                                                                                                                                                                                                                                    |
| ----- | ----------------------------------------------------------------------- | ---------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1A.1  | `nomic-bert` (51L), `nomic-bert-moe` (56L)                              | `nomic-bert.cpp`, `nomic-bert-moe.cpp`                           | **CPU Stage 1 & Vulkan Stage 2.1 done (2026-12-29; Metal refused):** Bidirectional non-causal attention (`AttnMask::Canvas { lo: 0 }`), `token_embd_norm.{weight,bias}` + optional row-0 `token_types.weight`, post-norm `Op::LayerNorm`, NEOX RoPE, `Op::Gelu` + interleaved ungated MoE (`nomic-bert-moe`), mean/CLS/last pooling + L2 norm |
| 1A.2  | `modern-bert` (298L), `jina-bert-v2` (66L), `jina-bert-v3` (49L)        | `modern-bert.cpp`, `jina-bert-v2.cpp`, `jina-bert-v3.cpp`        | **CPU Stage 1 & Vulkan Stage 2.1 done (2026-12-29; Metal refused):** Alternating local/global bidirectional SWA + `ggml_gelu_erf` (`modern-bert`), ALiBi bidirectional attention (`jina-bert-v2/v3`), task LoRA/embedding adapters                                                                                                            |
| 1A.3  | `gemma-embedding` (168L), `gemma-embedding2` (225L), `llama-embed` (6L) | `gemma-embedding.cpp`, `gemma-embedding2.cpp`, `llama-embed.cpp` | **CPU Stage 1 & Vulkan Stage 2.1 done (2026-12-29; Metal refused):** Bidirectional `gemma3` / `gemma4` / `llama` attention (`causal = false`), `dense` projection heads, mean/L2 pooling wired to `/v1/embeddings`                                                                                                                            |

### Track 1B — Speculative Drafters (3)

Coordinates with the parked MTP design in [`../models/mtp.md`](../models/mtp.md)
and [Plan 57](57-tencent-hunyuan-and-hy4-flash.md) S7 before unparking
multi-token speculative draft execution:

| Slice | Architectures (3 total)                                     | Upstream builder (`src/models/`)                   | Core delta over infr today                                                                                                                                                    |
| ----- | ----------------------------------------------------------- | -------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1B.1  | `eagle3` (325L), `dflash` (637L), `gemma4-assistant` (197L) | `eagle3.cpp`, `dflash.cpp`, `gemma4-assistant.cpp` | Target hidden-state `fc` fusion + tree-mask draft attention (`eagle3`), DFlash local-conv + candidate-selection (`dflash`), Gemma 4 assistant draft head (`gemma4-assistant`) |

### Track 1C — Text Diffusion (3)

Builds directly on infr's [`diffusion-gemma`](../models/diffusion-gemma.md)
unmasking loop and `AttnMask::Canvas` infrastructure:

| Slice | Architectures (3 total)                            | Upstream builder (`src/models/`)          | Core delta over `diffusion-gemma`                                                                                                                                                                                 |
| ----- | -------------------------------------------------- | ----------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1C.1  | `dream` (133L), `llada` (156L), `llada-moe` (152L) | `dream.cpp`, `llada.cpp`, `llada-moe.cpp` | **CPU Stage 1 & Vulkan Stage 2.3 done (2026-12-29; Metal refused):** Bidirectional (`causal = false`) Qwen2 / Llama / MoE backbones, shifted-logit (`dream`) vs standard unmasking/remasking schedule integration |

## Stage 2 — Performant Vulkan GPU Shaders, Refusal Lifts & Tolerance Gates

### Mandatory Stage 2 Shader & Verification Rules

1. **Follow [`shader-guidelines.md`](../internals/shader-guidelines.md):**
   single-body `#ifdef` shader variants, `.glsl` helpers, coalesced
   `vec4`/`uvec4` loads, `wave64.glsl` subgroup reductions, scalar-base BDA
   (`saddr`), sub-32 KB LDS safety, `precise` `a * b + c` ordering,
   `-DUSE_PARAMS` decode-replay eligibility where applicable, and synced
   `precision_table.rs` / `precision_tokens/*.snap`.
2. **Stage 2 shader slices:**
   - **2.1 — Bidirectional flash attention & pooling:** add `-DBIDIRECTIONAL`
     (and `-DALIBI` for `jina-bert-v2/v3`) into `attn_flash_own.comp` /
     `attn_nc_fa.comp` so embeddings and diffusion models run at full
     FlashAttention speed without KV allocation; add `pool_embed.comp`
     (mean/CLS/last-token + L2 norm) and `gelu_erf` variant in `silu_mul.comp`.
   - **2.2 — Speculative drafter tree-attention & verify kernels:** generalize
     causal tree-mask attention in `attn_flash_own.comp` / `attn_decode.comp`
     (`-DTREE_MASK`) for `eagle3`, `dflash`, and `gemma4-assistant`.
   - **2.3 — Diffusion unmasking & remasking kernels:** extend
     `diffusion-gemma`'s confidence/entropy/remask GPU kernels for `dream`
     (shifted logits), `llada`, and `llada-moe`.
3. **Refusal lifts & Metal boundary:** lift Vulkan refusals in
   `crates/infr-llama/src/seam/runner/refusals.rs` per verified slice; keep
   `metal` refused until ported under [Plan 39](39-metal-parity-through-ci.md).
4. **Verification & computed-limit gates:**
   - `seam_op_parity` for every bidirectional, pooling, diffusion, and tree-mask
     kernel;
   - `INFR_PROF_OPS=1` dispatch verification confirming fast flash/pooling
     routes;
   - Computed-limit tolerance gates under
     [`computed-limits.md`](computed-limits.md) and
     [DiffusionGemma tolerance](diffusion-gemma-tolerance.md) for diffusion
     models, plus `infr compare` throughput checks.
