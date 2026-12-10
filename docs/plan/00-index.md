# Plans

One line per phase, in build order within each track. A phase file says what the
phase builds and how it is verified; what was raised and not done lives in
[`../backlog.md`](../backlog.md). The whole-system description is
[`../architecture.md`](../architecture.md); the recipe for adding an
architecture is
[`../models/adding-an-architecture.md`](../models/adding-an-architecture.md).

## Model families

**What gets a phase:** recent families people will actually run, and older ones
only when they are genuinely little work. Each is taken through the full recipe:
CPU reference first, a logit comparison with llama.cpp, a CPU golden, then the
GPU seam test.

| Phase | What                                                                                                                     | Status                                                                                                                                                                                     |
| ----- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 01    | SmolLM3 (`smollm3`): near config-only                                                                                    | done                                                                                                                                                                                       |
| 02    | ERNIE 4.5 (`ernie4_5`, then `ernie4_5-moe`)                                                                              | done 2026-11-14; plan closed 2026-12-08 (the Metal parity cases pass in CI's macOS job)                                                                                                    |
| 03    | LFM3 (`lfm3`): recent, 1.7B                                                                                              | done 2026-11-14; plan closed 2026-12-08 (the Metal parity cases pass in CI's macOS job)                                                                                                    |
| 04    | [The MLA + indexer families](04-mla-indexer-families.md), Mistral Large 4 first                                          | not started                                                                                                                                                                                |
| 07    | [Mistral Large 4](07-mistral-large4.md) (`mistral-large4`): scoped, staged                                               | scoped                                                                                                                                                                                     |
| 09    | [DeepSeek V4: the real file and the GPU backends](09-deepseek-v4-compressed.md) (`deepseek4`), then DeepSeek performance | S0-S7 done (CPU, synthetic oracle); S8 to S10 and the performance list not started                                                                                                         |
| 28    | [Bonsai: everything the Prism fork runs](28-bonsai-support.md) (formats, `prism.hadamard`)                               | in progress: S1, S2a, S2b, S3, S4 and S5 done                                                                                                                                              |
| 29    | [Image input: one pipeline, a family per projector](29-image-input.md) (Gemma 4 first, then the Qwen line)               | not started                                                                                                                                                                                |
| 30    | [Image generation: diffusion pipelines and models that emit images](30-image-generation.md) (Bonsai Image first)         | not started                                                                                                                                                                                |
| 31    | [Model formats beyond GGUF](31-model-formats.md) (safetensors, FP8, MLX, EXL3)                                           | S1 (safetensors, `qwen3`), S2a (`qwen2`, pull), S2b (transforms, `lfm3`), S7a (EXL3 oracle), S7b (reading the format, CPU dequant), S7c (CPU end to end) done; S7d (Vulkan) next, queue #6 |
| 33    | [Qwen 3.8 support](33-qwen38-support.md) (dense 27B on `qwen35`, 2.4T on `qwen35moe`, Flash-Next `qwen4exp`)             | not started: Stage A verification not run; Stage B blocked on hardware; Stage C after plan 09                                                                                              |

## Streaming and paging

The standing goal: any model size on any hardware, disk to DRAM to VRAM.

| Phase | What                                                                                  | Status                                           |
| ----- | ------------------------------------------------------------------------------------- | ------------------------------------------------ |
| 05    | [Streaming for any model on any hardware](05-streaming-any-size.md)                   | not started (its file-change check shipped, B35) |
| 06    | [Pager eviction: cost and policy](06-pager-eviction.md)                               | steps 1–2 done                                   |
| 08    | [A streamed model that fits runs at resident speed](08-streamed-at-resident-speed.md) | steps 0–4 done                                   |
| 18    | [A model manager for serve and tests](18-serve-model-manager.md)                      | not started                                      |

## Numerics

Priority: phase 11 goes ahead of the rest of phase 10, which needs the fixed CPU
reference to judge tuned values against.

| Phase | What                                                                                               | Status                                                                                                                                                                                    |
| ----- | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 11    | [CPU output bit-identical on every platform, GPUs within tolerance of it](11-cpu-bit-identical.md) | S0-S4 and S6 done (S5 in S2), G1-G3 done; G4 partly done (the Qwen3 golden retired, `infr tune check` done); **the tests of G4 that need a row first are next**                           |
| 17    | [Cache the CPU reference](17-reference-cache.md)                                                   | in progress: slice 1 done (the cache, the gate wiring, the timing line); slices 2 and 3 not started                                                                                       |
| 21    | CPU prefill cache blocking on every CPU                                                            | done 2026-12-01; per-CPU and per-format settings left in `docs/backlog.md` B235 and B-CPU-TUNING-TABLE                                                                                    |
| 22    | [The right precision per op, format and model](22-precision-by-model.md)                           | parked until the current GPU kernel work is done (plan 21 is done)                                                                                                                        |
| 23    | [GPU tolerance bounds by data type, generated from the CPU](23-tolerance-by-data-type.md)          | in progress: S1, S2, S3a to S3d and S4 done, S5a to S5h done, S5i next; extended 2026-12-06 with per-op precision and an emulated reference; queue #2, before any tolerance-measured work |
| 24    | [GPU math on every driver](24-gpu-math-on-every-driver.md)                                         | done 2026-12-08: custom math library removed for the built-ins; kept as the design record                                                                                                 |

## Vulkan backend

| Phase | What                                                                                                    | Status                                                                                                                                                                                                                                                                                                                                 |
| ----- | ------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 19    | Intel integrated GPUs: correct first, then tuned                                                        | done, plan closed 2026-12-08 (rows `gemm.mmq_lo` and `gemm.dp4a_kq` for the class, the core count stays unknown); what is left is `docs/backlog.md` B-INTEL-IGPU-PERF                                                                                                                                                                  |
| 10    | [Kernels with per-device tunable parameters](10-tunable-kernels.md), one tuning table                   | S1 done; S13a and S13b done; S13c+ (every kernel switch through `INFR_TUNE`, no aliases) planned                                                                                                                                                                                                                                       |
| 12    | [Vulkan devices without matrix units or fast int8 dot (GCN class)](12-low-capability-vulkan.md)         | S0 answered by the reporter; S1 and S2 done; the fork's PRs 105 to 107 (the subjects of S5, S3 and S7) merged, their review pending; S4's kernel merged as PR 112, off by default for accuracy; S6 done (PR 121); S4 (rest) open; the full float lineup is plan 16                                                                     |
| 16    | [A full float kernel lineup for GPUs without native int8](16-float-lineup.md)                           | not started                                                                                                                                                                                                                                                                                                                            |
| 20    | [Reference kernels: the most accurate path is the default for an untested GPU](20-reference-kernels.md) | S0 done; S1 done, the `rx7900xtx-radv` fixture dumped from this box on 2026-12-02                                                                                                                                                                                                                                                      |
| 25    | [Memory paths: placement and upload mode, chosen per device](25-memory-paths.md)                        | S0 (the probe) measured on the AMD Windows driver, RADV, ANV and NVIDIA; S1 (correctness: host barriers, the staging ring, coherence, `Readback`) done                                                                                                                                                                                 |
| 26    | [GPU work sized by the last-level cache](26-cache-aware-gpu-sizing.md)                                  | S1 (`device.llc_bytes`) done (Xe1 ANV and MX550 swept; RX 9060 XT sweep runs owed); S2 (`auto` decode ladder) done, with `attn_split.decode_gqa_heads` promoted to default `2` (`82100dd7`), built-in ladders on RX 9060 XT RADV (`2@0;4@4`), Intel Xe1 ANV (`1@0;2@1`), and NVIDIA MX550 (`1@0;2@1`), and the Raphael d32768 run owed |
| 27    | [Attention at depth: the coopmat prefill and the small-m suffix](27-attention-at-depth.md)              | S1 (`attn_flash_own`), S2 (Q in A fragments), S4 (`attn_flash_sg`), and S5 (`attn_flash.gqa_fold`, plus `317f208c` `Ps` reuse / CU-aligned `fold_count`) done on `main`; S3, S6, and S7 not built                                                                                                                                      |
| 32    | [A shader language that catches memory bugs](32-shader-language.md)                                     | S0 (sanitizer run, debug bounds checks, host lifetimes in types) not started, after the priority queue; the language question (S1 to S4) deferred, kernels stay GLSL                                                                                                                                                                   |
| 35    | [One dispatch seam for GPU benchmarks and production](35-dispatch-seam.md)                              | decided 2026-12-09: (d) on (a), shared core; S1-S6 and S8 done, S7 waits on a Mac                                                                                                                                                                                                                                                      |
| 36    | [heapr, a GPU memory allocator crate](36-heapr.md)                                                      | proposed, awaiting approval                                                                                                                                                                                                                                                                                                            |

## Caps, refusals and open decisions

| Phase | What                                                                                                    | Status                                                                                                                                                                                                       |
| ----- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 13    | [Replace the caps, refusals and open decisions with implementations](13-caps-refusals-and-decisions.md) | S1 to S5 and S9 done; S11 mostly done (B35, B30, B103, B115, B110, B112, B1, B88, B152 Q5_0, and `tokenizers` trainer C++ dropped; B-HWDET-VENDOR-RULES and `onig` remain); S6 to S8 and S10 not started     |
| 14    | Expert placement that recovers                                                                          | done 2026-12-02, plan closed 2026-12-08: a paged run promotes layers back into VRAM and drops the pager when all are resident, so decode replay returns; what it left is in `docs/backlog.md` B-PP-SLOW-RUNS |
| 15    | [KV cache tiers: our own disk store](15-kv-disk-store.md)                                               | R0 done; the rest not started                                                                                                                                                                                |

## Other

| Phase | What                       | Status      |
| ----- | -------------------------- | ----------- |
| 34    | [Training](34-training.md) | not started |

## Notes on the model phases

Every phase was scoped on 2026-11-13 from the llama.cpp checkout at
`~/Projects/mxaddict/llama.cpp` (commit `5676dfbe0`). Phase 02 was diffed
against `src/models/llama.cpp`; 03 and 04 were scoped from the keys and tensors
their files name; 07 from a full read of its builder. Each phase file states
which. Phase 02's dense GGUF and its 21B-A3B MoE GGUF, and phase 03's LFM3 1.7B,
have been dumped and run; no GGUF of any other open phase's family has been yet:
step 0 of the recipe comes first in each phase and may change its estimate.

Considered and declined, with the reason, so they are not re-proposed:

- **`gemma2`, `phi3` (Phi-3 / Phi-4-mini), `glm4`:** older lines, and none is
  cheap. Gemma 2 needs a soft-cap inside the attention kernels on three
  backends; Phi-3 and GLM-4 need a fused SwiGLU FFN that nothing else here uses.
  Gemma 3 and 4 are already supported. Scoped on 2026-11-13 and dropped the same
  day on the rule above; the scoping is in `git log` for
  `docs/plan/03-gemma2.md` and `docs/plan/04-phi3-glm4.md`.
- **`exaone4`, `olmo2`:** post-norm blocks with QK-norm, each with its own RoPE
  override; not recent, not requested.
- **`granite`** (Granite 3.x / 4.0): llama-shaped plus four scale factors and a
  deepstack embedding mapping that was not read through. Revisit only if it
  turns out to be config-only once dumped.
- **`glm4-moe`** (GLM-4.7-Flash, a ~30B MoE): superseded as a target by
  `glm5-next`, which is in phase 04's table. Scoped as mostly a standard MoE FFN
  (infr's batched-expert path) with minor quirks (post-norm, partial RoPE); some
  GLM variants ship native MTP heads, which infr parks
  ([`../models/mtp.md`](../models/mtp.md)).

## Candidates with no phase yet

Not declined, not planned:

- **Nemotron-Nano / Nemotron-H** (Mamba2-Transformer hybrid MoE): adds a Mamba2
  SSM, extending the existing `Conv1dSilu` and `DeltaNet` linear-attention
  machinery. Medium-high effort and a weaker oracle (llama.cpp's Mamba-hybrid
  GGUF path is weak), which is the reason to do it after the MLA families (phase
  04). Step 0 of the recipe (dump the file, diff it) comes before believing any
  estimate.
