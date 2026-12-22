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

| Phase | What                                                                                                                     | Status                                                                                                                                                                                                      |
| ----- | ------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 01    | SmolLM3 (`smollm3`): near config-only                                                                                    | done                                                                                                                                                                                                        |
| 02    | ERNIE 4.5 (`ernie4_5`, then `ernie4_5-moe`)                                                                              | done 2026-11-14; plan closed 2026-12-08 (the Metal parity cases pass in CI's macOS job)                                                                                                                     |
| 03    | LFM3 (`lfm3`): recent, 1.7B                                                                                              | done 2026-11-14; plan closed 2026-12-08 (the Metal parity cases pass in CI's macOS job)                                                                                                                     |
| 04    | The MLA + indexer families, Mistral Large 4 first                                                                        | closed 2026-12-15 into "Candidates with no phase yet" below: its first two steps are plans 09 and 07, the hyper-connection note is `docs/backlog.md` B-DSV4-HC                                              |
| 07    | [Mistral Large 4](07-mistral-large4.md) (`mistral-large4`): scoped, staged                                               | scoped                                                                                                                                                                                                      |
| 09    | [DeepSeek V4: the real file and the GPU backends](09-deepseek-v4-compressed.md) (`deepseek4`), then DeepSeek performance | S0-S7 done (CPU, synthetic oracle); S8 to S10 and the performance list not started                                                                                                                          |
| 28    | Bonsai: everything the Prism fork runs (formats, `prism.hadamard`)                                                       | done 2026-12-07 (S1 to S5), plan closed 2026-12-15: the record is `docs/models/bonsai.md`; the `PQ2_0M` KV cache is plan 38; the rest is in `docs/backlog.md` B-BONSAI-FULL-SUPPORT and its owner decisions |
| 29    | [Image input: one pipeline, a family per projector](29-image-input.md) (Gemma 4 first, then the Qwen line)               | not started                                                                                                                                                                                                 |
| 30    | [Image generation: diffusion pipelines and models that emit images](30-image-generation.md) (Bonsai Image first)         | not started                                                                                                                                                                                                 |
| 31    | [Model formats beyond GGUF](31-model-formats.md) (safetensors, FP8, MLX, EXL3)                                           | S1, S2a, S2b and S7a to S7d-3 done (EXL3 runs on CPU and Vulkan); S7d-4 and S7e not started                                                                                                                 |
| 33    | [Qwen 3.8 support](33-qwen38-support.md) (dense 27B on `qwen35`, 2.4T on `qwen35moe`, Flash-Next `qwen4exp`)             | not started: Stage A verification not run; Stage B blocked on hardware; Stage C after plan 09                                                                                                               |

## Streaming and paging

The standing goal: any model size on any hardware, disk to DRAM to VRAM.

| Phase | What                                                                | Status                                                                                                                                                                                 |
| ----- | ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 05    | [Streaming for any model on any hardware](05-streaming-any-size.md) | not started (its file-change check shipped, B35)                                                                                                                                       |
| 06    | [Pager eviction: cost and policy](06-pager-eviction.md)             | steps 1–2 done; of step 5, `paging.early_submit` and the background fill for pools that hold the model done                                                                            |
| 08    | A streamed model that fits runs at resident speed                   | done 2026-11-15 (steps 0 to 4 and 6), plan closed 2026-12-15: the record is `docs/internals/disk-streaming.md` §9; step 5 (and step 7 if a gap remains) left in `docs/backlog.md` B193 |
| 18    | [A model manager for serve and tests](18-serve-model-manager.md)    | not started                                                                                                                                                                            |

## Numerics

Priority: phase 11 (done) went ahead of the rest of phase 10, which needs the
fixed CPU reference to judge tuned values against.

| Phase | What                                                                                                  | Status                                                                                                                                                                                                                                  |
| ----- | ----------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 11    | CPU output bit-identical on every platform, GPUs within tolerance of it                               | done (S0 to S6, G1 to G3, G4 in part), plan closed 2026-12-15: the record is `docs/internals/math.md` and `docs/testing/gpu-tolerance.md`; what G4 left is in `docs/backlog.md` B207 (converted through plan 23 S9's registry) and B234 |
| 17    | Cache the CPU reference                                                                               | slice 1 done 2026-11-26, plan closed 2026-12-15: the cache is in `docs/testing/gpu-tolerance.md`, "The reference cache"; slice 2's measurement is in `docs/backlog.md` B-REFERENCE-CACHE; one backend across runs is plan 18 T1         |
| 21    | CPU prefill cache blocking on every CPU                                                               | done 2026-12-01; per-CPU and per-format settings left in `docs/backlog.md` B235 and B-CPU-TUNING-TABLE                                                                                                                                  |
| 22    | [The right precision per op, format and model](22-precision-by-model.md)                              | parked until the current GPU kernel work is done (plan 21 is done)                                                                                                                                                                      |
| 23    | [GPU tolerance bounds by data type, generated from the CPU](23-tolerance-by-data-type.md)             | in progress: S1 to S6 and S8 done; S7 partly done (other-device runs owed); S9's per-row `kl_max` floor landed, the switch-over next; S10 in progress (rows 1 and 2 removed)                                                            |
| 24    | GPU math on every driver                                                                              | done 2026-12-08: custom math library removed for the built-ins; the design record is `docs/internals/math.md`, "On the GPU"                                                                                                             |
| 41    | [GPU-order emulation: the emulated reference sums in the GPU's own orders](41-gpu-order-emulation.md) | in progress; D1 to D3 decided 2026-12-21 (the recommendations); S0a and S0b done, S0c's sweep on Raphael owed, S1's kernel side and int8 arm in the tree                                                                                |

## Vulkan backend

| Phase | What                                                                                                    | Status                                                                                                                                                                                                                                                                 |
| ----- | ------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 19    | Intel integrated GPUs: correct first, then tuned                                                        | done, plan closed 2026-12-08 (rows `gemm.mmq_lo` and `gemm.dp4a_kq` for the class, the core count stays unknown); what is left is `docs/backlog.md` B-INTEL-IGPU-PERF                                                                                                  |
| 10    | [Kernels with per-device tunable parameters](10-tunable-kernels.md), one tuning table                   | S1, S13a, S13b, S13d, S13h and S13k done; S2, S4 (checks on other hardware), S5 to S9, S11, S12 and the rest of S13 (every kernel switch through `INFR_TUNE`, no aliases) planned or partly done; S10 moved to plan 20; every subgroup width added, S3 done            |
| 12    | Vulkan devices without matrix units or fast int8 dot (GCN class)                                        | done 2026-11-28 (S0 to S3, S5 to S7; S4's kernel landed off by default, PR 112), plan closed 2026-12-15: the records are `docs/internals/dispatch.md` and `docs/kernel-tuning.md`; S4's default is left to plan 16 and `docs/backlog.md` B-KQ-FMA-GEMM-UNVERIFIED      |
| 16    | [A full float kernel lineup for GPUs without native int8](16-float-lineup.md)                           | next: S1                                                                                                                                                                                                                                                               |
| 20    | [Reference kernels: the most accurate path is the default for an untested GPU](20-reference-kernels.md) | S0 done; S1 done, the `rx7900xtx-radv` fixture dumped from this box on 2026-12-02                                                                                                                                                                                      |
| 25    | [Memory paths: placement and upload mode, chosen per device](25-memory-paths.md)                        | S0 (the probe) measured on the AMD Windows driver, RADV, ANV and NVIDIA; S1 (correctness: host barriers, the staging ring, coherence, `Readback`) done                                                                                                                 |
| 26    | [GPU work sized by the last-level cache](26-cache-aware-gpu-sizing.md)                                  | S1 and S2 done                                                                                                                                                                                                                                                         |
| 27    | [Attention at depth: the coopmat prefill and the small-m suffix](27-attention-at-depth.md)              | S1, S2, S4, S5 and S6 done; S3 and S7 not built                                                                                                                                                                                                                        |
| 32    | [A shader language that catches memory bugs](32-shader-language.md)                                     | S0 (sanitizer run, debug bounds checks, host lifetimes in types) not started, behind the accuracy and perf fixes in `B-HANDOFF`; the language question (S1 to S4) deferred, kernels stay GLSL                                                                          |
| 35    | One dispatch seam for GPU benchmarks and production                                                     | done 2026-12-09: (d) on (a), `docs/perf/benchmarking.md`; the Metal driver left in `docs/backlog.md` B-METAL-BENCH-DRIVER                                                                                                                                              |
| 36    | [heapr, a GPU memory allocator crate](36-heapr.md)                                                      | approved 2026-12-13, reviewed; S1 done in kryptic-sh/heapr (heapr 0.2.2 and heapr-vulkan 0.2.0 on crates.io); S2, S3, S5, S4a to S4d Part 1, and gpu-allocator's removal on `main`; S4d's recycler stays on (2026-12-22); S2's Raphael re-check under AMD Windows open |

## Caps, refusals and open decisions

| Phase | What                                                                                                    | Status                                                                                                                                                                                                       |
| ----- | ------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| 13    | [Replace the caps, refusals and open decisions with implementations](13-caps-refusals-and-decisions.md) | S1 to S5 and S9 done; S11 mostly done (B35, B30, B103, B115, B110, B112, B1, B88, B152 Q5_0, and `tokenizers` trainer C++ dropped; B-HWDET-VENDOR-RULES and `onig` remain); S6 to S8 and S10 not started     |
| 14    | Expert placement that recovers                                                                          | done 2026-12-02, plan closed 2026-12-08: a paged run promotes layers back into VRAM and drops the pager when all are resident, so decode replay returns; what it left is in `docs/backlog.md` B-PP-SLOW-RUNS |
| 15    | [KV cache tiers: our own disk store](15-kv-disk-store.md)                                               | R0 done; the rest not started                                                                                                                                                                                |
| 38    | [The `PQ2_0M` KV cache](38-pq2_0m-kv-cache.md)                                                          | planned; code waits on the accuracy fixes (owner, 2026-12-13)                                                                                                                                                |
| 39    | [Metal parity through CI](39-metal-parity-through-ci.md)                                                | approved 2026-12-13; S0 done; S1 onward after the queued CPU-only work                                                                                                                                       |

## Other

| Phase | What                                                                     | Status                                                                                                                                                                                              |
| ----- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 34    | [Training](34-training.md)                                               | not started                                                                                                                                                                                         |
| 37    | [Docs reorganization](37-docs-reorganization.md)                         | in progress: S0 (backlog prune) running; S1 to S4, S10, S11 done; S14 partly done                                                                                                                   |
| 40    | [One benchmark standard for every device page](40-benchmark-standard.md) | approved 2026-12-14; S1 landed (`80b9b612`), S2 next                                                                                                                                                |
| 42    | [Seams the unified runner outgrew](42-seam-refactors.md)                 | R1 to R5 on main                                                                                                                                                                                    |
| 43    | [Large files into modules](43-large-file-splits.md)                      | M0 (2026-12-22), M0b (2026-12-22), M15 (2026-12-21), M1 (2026-12-22), M2 (2026-12-22), M3 (2026-12-22), M4's adapter part (2026-12-22), M3t (2026-12-22) done; M2b next, then M2t; the rest planned |
| 44    | [Self-describing benchmark runs](44-self-describing-runs.md)             | planned 2026-12-21; lands after plan 40's S2, before its S3 and S4                                                                                                                                  |
| 46    | [One planned arena for a pass's working buffers](46-activation-arena.md) | approved 2026-12-22; S0 (the estimate) next, on windows-9060xt; the rest waits for its decision                                                                                                     |

## Notes on the model phases

Every phase was scoped on 2026-11-13 from llama.cpp at commit `5676dfbe0`
(`ref/llama.cpp` now holds a later pin). Phase 02 was diffed against
`src/models/llama.cpp`; 03 and 04 were scoped from the keys and tensors their
files name; 07 from a full read of its builder. Each phase file states which.
Phase 02's dense GGUF and its 21B-A3B MoE GGUF, and phase 03's LFM3 1.7B, have
been dumped and run; no GGUF of any other open phase's family has been yet: step
0 of the recipe comes first in each phase and may change its estimate.

Families considered and declined are recorded in
[`../models/adding-an-architecture.md`](../models/adding-an-architecture.md#families-considered-and-declined).

## Candidates with no phase yet

Not declined, not planned:

- **Nemotron-Nano / Nemotron-H** (Mamba2-Transformer hybrid MoE): adds a Mamba2
  SSM, extending the existing `Conv1dSilu` and `DeltaNet` linear-attention
  machinery. Medium-high effort and a weaker oracle (llama.cpp's Mamba-hybrid
  GGUF path is weak), which is the reason to do it after the MLA families
  (below). Step 0 of the recipe (dump the file, diff it) comes before believing
  any estimate.

**The MLA + indexer families** (from phase 04, closed 2026-12-15). **Why:** the
newest large models in the reference share one skeleton, and infr already has
most of it from the DeepSeek line: multi-head latent attention (`deepseek2`),
the lightning indexer (`deepseek32`) and MoE with shared experts. Listing each
file's metadata keys and tensors (llama.cpp `5676dfbe0`) shows:

| Arch (`src/models/`)       | Added      | Lines | On top of MLA + indexer + shared-expert MoE                                                                          |
| -------------------------- | ---------- | ----- | -------------------------------------------------------------------------------------------------------------------- |
| `mistral-large4`           | 2026-10-29 | 508   | per-head attention scale and bias tensors (`attn_ssmax`, `indexer_ssmax`), a per-layer RoPE pattern, a KV source map |
| `glm5-next`                | 2026-09-30 | 1087  | hyper-connections, a pooled-key indexer (`kpool`), a KDA attention variant, SwiGLU clamps                            |
| `kimi-k31` (and `kimi-k3`) | 2026-11-06 | 701   | KDA, residual score tensors, a latent expert length, a custom activation (`situ`), recurrent memory                  |
| `deepseek41`               | 2026-10-25 | 933   | follows `deepseek4`: KV compressor, hyper-connections, n-gram embedding heads (`ple`, `engram`), attention sinks     |
| `qwen4exp`                 | 2026-08-27 | 1505  | recurrent (SSM) layers, hyper-connections, per-layer embeddings, compress ratios                                     |

**Only the key and tensor names were read**, not one forward pass. The right
column is what those names imply and nothing more.

Where each stands: `deepseek4` is plan 09; `mistral-large4` was read in full on
2026-11-13 and is plan 07 (the guess in the table held for the tensors it named
and missed the removals: no query LoRA, no router bias, no YaRN boost on the
score). `deepseek4` already has the hyper-connection ops that `glm5-next`,
`deepseek41` and `qwen4exp` need; generalising them first is in
`docs/backlog.md` B-DSV4-HC. Then one of `glm5-next`, `kimi-k31`, `deepseek41`
and `qwen4exp`, chosen by which has a file that can be run here and which the
user wants most; each gets its own phase file then, and none is scoped yet.
