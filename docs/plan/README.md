# Plans

One line per phase, in build order within each track. A phase file says what the
phase builds and how it is verified; what was raised and not done lives in the
[backlog](../backlog/README.md). The whole-system description is
[`../architecture.md`](../architecture.md); the recipe for adding an
architecture is
[`../models/adding-an-architecture.md`](../models/adding-an-architecture.md).

## Model families

**What gets a phase:** recent families people will actually run, and older ones
only when they are genuinely little work. Each is taken through the full recipe:
CPU reference first, a logit comparison with llama.cpp, a CPU golden, then the
GPU seam test.

| Phase | What                                                                                                                                                 | Status                                                                                                                                                                                      |
| ----- | ---------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 01    | SmolLM3 (`smollm3`): near config-only                                                                                                                | done                                                                                                                                                                                        |
| 02    | ERNIE 4.5 (`ernie4_5`, then `ernie4_5-moe`)                                                                                                          | done 2026-11-14; plan closed 2026-12-08 (the Metal parity cases pass in CI's macOS job)                                                                                                     |
| 03    | LFM3 (`lfm3`): recent, 1.7B                                                                                                                          | done 2026-11-14; plan closed 2026-12-08 (the Metal parity cases pass in CI's macOS job)                                                                                                     |
| 04    | The MLA + indexer families, Mistral Large 4 first                                                                                                    | closed 2026-12-15: its first two steps are plans 09 and 07; the families with no phase are in [adding-an-architecture.md](../models/adding-an-architecture.md#candidates-with-no-phase-yet) |
| 07    | [Mistral Large 4](07-mistral-large4.md) (`mistral-large4`): scoped, staged                                                                           | scoped                                                                                                                                                                                      |
| 09    | [DeepSeek V4: the real file and the GPU backends](09-deepseek-v4-compressed.md) (`deepseek4`), then DeepSeek performance                             | S0-S7 done (CPU, synthetic oracle); S8 to S10 and the performance list not started                                                                                                          |
| 28    | Bonsai: everything the Prism fork runs (formats, `prism.hadamard`)                                                                                   | done 2026-12-07 (S1 to S5), plan closed 2026-12-15: `docs/models/bonsai.md`; the `PQ2_0M` KV cache is plan 38, the rest is in the backlog                                                   |
| 29    | [Image input: one pipeline, a family per projector](29-image-input.md) (Gemma 4 first, then the Qwen line)                                           | not started                                                                                                                                                                                 |
| 30    | [Image generation: diffusion pipelines and models that emit images](30-image-generation.md) (Bonsai Image first)                                     | not started                                                                                                                                                                                 |
| 31    | [Model formats beyond GGUF](31-model-formats.md) (safetensors, FP8, MLX, EXL3)                                                                       | safetensors for `qwen2`, `qwen3`, `lfm3` and EXL3 on CPU and Vulkan built (`docs/internals/model-formats.md`); left: S0, S2c to S6, S7d-4, S7e                                              |
| 33    | [Qwen 3.8 support](33-qwen38-support.md) (dense 27B on `qwen35`, 2.4T on `qwen35moe`, Flash-Next `qwen4exp`)                                         | not started: Stage A verification not run; Stage B blocked on hardware; Stage C unblocked on the CPU (plan 09 S7)                                                                           |
| 52    | [Hot open-weight model families](52-hot-model-families.md) (`mistral4`, `mistral3`, `kimi-k2`, `minimax-m2`, `glm-dsa`, `minimax-m3`, `kimi-linear`) | not started (2026-12-25); waits on kernel perf wave (plans 48, 49, 51)                                                                                                                      |

## Streaming and paging

The standing goal: any model size on any hardware, disk to DRAM to VRAM.

| Phase | What                                                             | Status                                                                                                                                                         |
| ----- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 05    | Streaming for any model on any hardware                          | done in part, plan closed 2026-12-24: `docs/internals/disk-streaming.md`; what is open is in the backlog                                                       |
| 06    | Pager eviction: cost and policy                                  | done (steps 1, 2 and most of 5), plan closed 2026-12-24: `docs/internals/disk-streaming.md` §1.5 and §9; the policy and the per-layer drain are in the backlog |
| 08    | A streamed model that fits runs at resident speed                | done 2026-11-15 (steps 0 to 4 and 6), plan closed 2026-12-15: `docs/internals/disk-streaming.md` §9; steps 5 and 7 are in the backlog                          |
| 18    | [A model manager for serve and tests](18-serve-model-manager.md) | not started                                                                                                                                                    |

## Numerics

Priority: phase 11 (done) went ahead of the rest of phase 10, which needs the
fixed CPU reference to judge tuned values against.

| Phase | What                                                                                                  | Status                                                                                                                                                      |
| ----- | ----------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 11    | CPU output bit-identical on every platform, GPUs within tolerance of it                               | done (S0 to S6, G1 to G3, G4 in part), plan closed 2026-12-15: `docs/internals/math.md` and `docs/testing/gpu-tolerance.md`; what G4 left is in the backlog |
| 17    | Cache the CPU reference                                                                               | done 2026-11-26, plan closed 2026-12-15: `docs/testing/gpu-tolerance.md`, "The reference cache"                                                             |
| 21    | CPU prefill cache blocking on every CPU                                                               | done 2026-12-01; per-CPU and per-format settings are in the backlog                                                                                         |
| 22    | [The right precision per op, format and model](22-precision-by-model.md)                              | parked by the owner (2026-11-30) until the GPU kernel work is done                                                                                          |
| 23    | [GPU tolerance bounds by data type, generated from the CPU](23-tolerance-by-data-type.md)             | S1 to S6 and S8 built; the switch-over (S9) is under way card by card; S10 in progress                                                                      |
| 24    | GPU math on every driver                                                                              | done 2026-12-08: custom math library removed for the built-ins; the design record is `docs/internals/math.md`, "On the GPU"                                 |
| 41    | [GPU-order emulation: the emulated reference sums in the GPU's own orders](41-gpu-order-emulation.md) | S0 done; S1 built, its verification left; then S2a                                                                                                          |
| 51    | [CPU kernel speed and format coverage (Bonsai, AVX-512/VNNI, aarch64 NEON)](51-cpu-kernel-speed.md)   | not started (2026-12-25)                                                                                                                                    |

## Vulkan backend

| Phase | What                                                                                                             | Status                                                                                                                       |
| ----- | ---------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| 19    | Intel integrated GPUs: correct first, then tuned                                                                 | done, plan closed 2026-12-08; what is left is in the backlog                                                                 |
| 10    | [Kernels with per-device tunable parameters](10-tunable-kernels.md), one tuning table                            | in progress: the table, the mechanism and half of S13 built; next the kernel conversions (S6 on) and the widths (S14 to S17) |
| 12    | Vulkan devices without matrix units or fast int8 dot (GCN class)                                                 | done 2026-11-28, plan closed 2026-12-15: `docs/internals/dispatch.md` and `docs/kernel-tuning.md`                            |
| 16    | [A full float kernel lineup for GPUs without native int8](16-float-lineup.md)                                    | S1 next; S3 is written and parked on a branch                                                                                |
| 20    | [Reference kernels: the most accurate path is the default for an untested GPU](20-reference-kernels.md)          | the fixtures built; next S2, the ranking                                                                                     |
| 25    | [Memory paths: placement and upload mode, chosen per device](25-memory-paths.md)                                 | the probe (S0) and the correctness fixes (S1) built; next S2                                                                 |
| 26    | GPU work sized by the last-level cache                                                                           | done in part (S1, S2), plan closed 2026-12-24: `docs/kernel-tuning.md`; the rest is in the backlog                           |
| 27    | Attention at depth: the coopmat prefill and the small-m suffix                                                   | done (S1, S2, S4 to S6), plan closed 2026-12-24: `docs/perf/vulkan-long-context.md`; S3 and S7 are in the backlog            |
| 32    | A shader language that catches memory bugs                                                                       | plan closed 2026-12-24, not built: the safety net and the deferred language question are in the backlog                      |
| 35    | One dispatch seam for GPU benchmarks and production                                                              | done 2026-12-09: `docs/perf/benchmarking.md`; the Metal driver is in the backlog                                             |
| 36    | heapr, a GPU memory allocator crate                                                                              | done, plan closed 2026-12-24: `docs/internals/vulkan-memory.md`; checks left are in the backlog                              |
| 48    | [Shader guidelines rollout across all models and formats](48-shader-guidelines-rollout.md)                       | in progress: S1, S2 pinning, S3, S4 (silu/attn), S5, S6 (rope, attn_kv), S7 (a-c), S9a done; next: S7 NVFP4, S6, S2 wave64   |
| 49    | [Vulkan kernel completeness (BitNet, sampling, MoE tails, RDNA4 matrix units)](49-vulkan-kernel-completeness.md) | not started (2026-12-25)                                                                                                     |

## Caps, refusals and open decisions

| Phase | What                                                                                | Status                                                                                                                              |
| ----- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| 13    | Replace the caps, refusals and open decisions with implementations                  | done in part (S1 to S5, S9), plan closed 2026-12-24; chunked attention, scale tensors and the bounded all-reduce are in the backlog |
| 14    | Expert placement that recovers                                                      | done 2026-12-02, plan closed 2026-12-08; what it left is in the backlog                                                             |
| 15    | [KV cache tiers: our own disk store](15-kv-disk-store.md)                           | R0 done; the rest not started                                                                                                       |
| 38    | [The `PQ2_0M` KV cache](38-pq2_0m-kv-cache.md)                                      | planned; code waits on the accuracy fixes (owner, 2026-12-13)                                                                       |
| 39    | [Metal parity through CI](39-metal-parity-through-ci.md)                            | approved 2026-12-13; S0 and S1 done, S4 done but for its test; S2 and S3 next                                                       |
| 50    | [Metal kernel speed, KV parity, and segmented benchmarks](50-metal-kernel-speed.md) | not started (2026-12-25): S0 can land via CI without a Mac; S1–S5 wait on real Apple Silicon hardware                               |

## Other

| Phase | What                                                                     | Status                                                                                                                                                                                                          |
| ----- | ------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 34    | [Training](34-training.md)                                               | not started                                                                                                                                                                                                     |
| 37    | Docs reorganization                                                      | done in part, plan closed 2026-12-24; the rest is in the backlog                                                                                                                                                |
| 40    | [One benchmark standard for every device page](40-benchmark-standard.md) | S1 done, S2 half; then plan 44, S3 and S4                                                                                                                                                                       |
| 42    | Seams the unified runner outgrew                                         | done, plan closed 2026-12-23: what it declined is in `docs/architecture.md`, "The backend seam"                                                                                                                 |
| 43    | Large files into modules                                                 | done, plan closed 2026-12-24; the two longest functions were cut in phase 47                                                                                                                                    |
| 44    | [Self-describing benchmark runs](44-self-describing-runs.md)             | planned 2026-12-21; lands after plan 40's S2, before its S3 and S4                                                                                                                                              |
| 46    | [One planned arena for a pass's working buffers](46-activation-arena.md) | approved 2026-12-22; S0 (the estimate) next, on windows-9060xt; the rest waits for its decision                                                                                                                 |
| 47    | All of infr under the shared rules                                       | done 2026-12-25 (S1–S11): all crates on workspace lints, edition 2024, `SAFETY` docs, and long functions/large files audited; open recorder buffer-lifetime design in `docs/backlog/recorder-buffer-borrows.md` |
