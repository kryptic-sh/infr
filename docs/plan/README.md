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

### Post-perf model priority order

The owner-approved order (2026-12-26; Qwen moved up on 2026-12-28), now that the
perf wave has landed:

1. Qwen3.8-27B (`qwen35` — Plan 33 Stage A): unsloth's file loaded as it was and
   ggml-org's needed the loader to split merged tensors; left are Q4_K_M's
   logits at every position and streamed, the golden, tolerance rows and a
   benchmark
2. Mistral 3 / Ministral 3 / Devstral (`mistral3` — Plan 52 S2): CPU part and
   Vulkan seam checks landed, tolerance gate and speed open; `mistral4` (S1) has
   landed, its check from a real file is in the backlog
3. Qwen4-35B-A3B and Qwen3.8-Flash-Next (`qwen4exp` — Plan 33 Stage C)
4. The rest of OpenAI gpt-oss: experts split between card and host, and the 120b
   (`gpt-oss` — Plan 58 S2); gpt-oss-20b's tolerance case counts as accuracy
   work and does not wait for this place
5. DeepSeek-V4.1 / V4.1-Flash (+ remaining `deepseek4` — Plan 58 / Plan 09)
6. Tencent Hunyuan-Dense, Hunyuan-MoE & `hy_v3` (`hunyuan-dense`, `hunyuan-moe`,
   `hy_v3` — Plan 57 Track 1)
7. Tencent Hy4 / Hy4-Flash / Hy4.1-Flash (+ `hunyuan_vl` — Plan 57 Track 2–3)
8. Kimi-K2/K2.5 tokenizer & MiniMax M2 (`deepseek2` `kimi-k2`, `minimax-m2` —
   Plan 52 S3–S4)
9. Z.ai GLM-5 / GLM-5.2 / GLM-5.3-Flash / GLM-5.4 & Mistral Large 4 (`glm-dsa`,
   `glm5-next`, `mistral-large4` — Plan 52 S5, Plan 58, Plan 07)
10. Kimi-Linear-48B-A3B -> Kimi K3 / K3.1 Pro (`kimi-linear`, `kimi-k3`,
    `kimi-k31` — Plan 52 S6b, Plan 58)
11. MiniMax M3 (`minimax-m3` — Plan 52 S6a)
12. Step-3.5-Flash, Xiaomi MiMo-V2-Flash, ByteDance Seed-OSS-36B,
    Qwen3-Next-80B-A3B (`step35`, `mimo2`, `seed_oss`, `qwen3next` — Plan 58)
13. NVIDIA Nemotron-H / Nemotron-3 (`nemotron_h`, `nemotron_h_moe` — Plan 58)

| 58 |
[Frontier and emerging model families](58-frontier-and-emerging-models.md)
(`seed_oss`, `gpt-oss`, `mimo2`, `step35`, `qwen3next`, `nemotron_h`,
`nemotron_h_moe`, `kimi-k3`, `kimi-k31`, `glm5-next`, `deepseek41`) | in
progress (2026-12-29): S1 (`seed_oss`), S4 (`mimo2`), S5 (`step35`), S6
(`qwen3next`), S7 (`nemotron_h`, `nemotron_h_moe`), and S10 (`deepseek41`) CPU +
synthetic parity done (real GGUFs and GPU checks open); `gpt-oss` runs with
resident experts on one device (S2a, S2d, S2b in part); the rest of S2 and S8 to
S9 not started |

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

| Phase | What                                                                                                                          | Status                                                                                                                                                      |
| ----- | ----------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 11    | CPU output bit-identical on every platform, GPUs within tolerance of it                                                       | done (S0 to S6, G1 to G3, G4 in part), plan closed 2026-12-15: `docs/internals/math.md` and `docs/testing/gpu-tolerance.md`; what G4 left is in the backlog |
| 17    | Cache the CPU reference                                                                                                       | done 2026-11-26, plan closed 2026-12-15: `docs/testing/gpu-tolerance/reference-cache.md`, "The reference cache"                                             |
| 21    | CPU prefill cache blocking on every CPU                                                                                       | done 2026-12-01; per-CPU and per-format settings are in the backlog                                                                                         |
| 22    | [The right precision per op, format and model](22-precision-by-model.md)                                                      | parked by the owner (2026-11-30) until the GPU kernel work is done                                                                                          |
| 23    | [GPU tolerance bounds by data type, generated from the CPU](23-tolerance-by-data-type.md)                                     | S1 to S6 and S8 built; the switch-over (S9) is under way card by card; S10 in progress                                                                      |
| -     | [Every GPU accuracy test on computed limits](computed-limits.md): orders the open parts of plans 23 and 60                    | started 2026-12-28: step 1 (landing the finished branches) under way                                                                                        |
| -     | [Scale loud activation rows in the cooperative-matrix GEMMs](coopmat-activation-scale.md): no NaN from an activation past f16 | designed 2026-12-28; T0 (how loud real models get) decides its priority                                                                                     |
| 24    | GPU math on every driver                                                                                                      | done 2026-12-08: custom math library removed for the built-ins; the design record is `docs/internals/math.md`, "On the GPU"                                 |
| 41    | [GPU-order emulation: the emulated reference sums in the GPU's own orders](41-gpu-order-emulation.md)                         | S0 done; S1 built, its verification left; then S2a                                                                                                          |
| 51    | [CPU kernel speed and format coverage (Bonsai, AVX-512/VNNI, aarch64 NEON)](51-cpu-kernel-speed.md)                           | in progress (2026-12-25): x86_64 S1–S5 done; aarch64 S6–S8 open                                                                                             |

## Vulkan backend

| Phase | What                                                                                                    | Status                                                                                                                                                                                                                                                                                                                                                |
| ----- | ------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 19    | Intel integrated GPUs: correct first, then tuned                                                        | done, plan closed 2026-12-08; what is left is in the backlog                                                                                                                                                                                                                                                                                          |
| 10    | [Kernels with per-device tunable parameters](10-tunable-kernels.md), one tuning table                   | in progress: the table, the mechanism and half of S13 built; next the kernel conversions (S6 on) and the widths (S14 to S17)                                                                                                                                                                                                                          |
| 12    | Vulkan devices without matrix units or fast int8 dot (GCN class)                                        | done 2026-11-28, plan closed 2026-12-15: `docs/internals/dispatch.md` and `docs/kernel-tuning.md`                                                                                                                                                                                                                                                     |
| 16    | [A full float kernel lineup for GPUs without native int8](16-float-lineup.md)                           | S3 landed, off behind `gemm.kq_fma` (a gate miss and the order A/B are left); S1 next                                                                                                                                                                                                                                                                 |
| 20    | [Reference kernels: the most accurate path is the default for an untested GPU](20-reference-kernels.md) | the fixtures built; next S2, the ranking                                                                                                                                                                                                                                                                                                              |
| 25    | Memory paths: placement and upload mode, chosen per device                                              | done 2026-12-25 (S0–S6): `docs/internals/vulkan-memory.md` and `docs/perf/vulkan-uma-memory.md`                                                                                                                                                                                                                                                       |
| 26    | GPU work sized by the last-level cache                                                                  | done in part (S1, S2), plan closed 2026-12-24: `docs/kernel-tuning.md`; the rest is in the backlog                                                                                                                                                                                                                                                    |
| 27    | Attention at depth: the coopmat prefill and the small-m suffix                                          | done (S1, S2, S4 to S6), plan closed 2026-12-24: `docs/perf/vulkan-long-context.md`; S3 and S7 are in the backlog                                                                                                                                                                                                                                     |
| 32    | A shader language that catches memory bugs                                                              | plan closed 2026-12-24, not built: the safety net and the deferred language question are in the backlog                                                                                                                                                                                                                                               |
| 35    | One dispatch seam for GPU benchmarks and production                                                     | done 2026-12-09: `docs/perf/benchmarking.md`; the Metal driver is in the backlog                                                                                                                                                                                                                                                                      |
| 36    | heapr, a GPU memory allocator crate                                                                     | done, plan closed 2026-12-24: `docs/internals/vulkan-memory.md`; checks left are in the backlog                                                                                                                                                                                                                                                       |
| 48    | [Shader guidelines rollout across all models and formats](48-shader-guidelines-rollout.md)              | S1–S3, S5–S6, S8–S9, S12 Vulkan done; S4/S7/S10 partly done                                                                                                                                                                                                                                                                                           |
| 49    | Vulkan kernel completeness (BitNet, sampling, MoE tails, RDNA4 matrix units)                            | done 2026-12-25 (S1–S4): BitNet activation rounding, sampler order, GPU full-vocab sampling, and MoE small-m work-splitter done; tail-tile guards declined (`docs/kernel-tuning.md`); RDNA4 matrix-unit items are in `docs/backlog/rdna4-matrix-units.md` and `docs/backlog/rdna4-unmeasured.md`                                                      |
| 53    | RDNA3 RADV attention, MoE, and F16 prefill perf wave                                                    | done 2026-12-25 (S1–S5): radv-rdna3-flash-few-rows (245568165), flash_fold_plan step-down + radv-rdna3-mrows-gqa4 + radv-rx7900xtx-decode-gqa-ladder (46703b240), multi-row native_gemv_id_multi_sg (45d356503), native_mmv_id_multi int8 MoE id-GEMV (237c11211), and FmaWide F16 proof keeping radv-rdna3-float-coopmat-off (docs/kernel-tuning.md) |
| 54    | Vulkan kernel fusions, hd256 FlashAttention, and paged-MoE streaming                                    | done 2026-12-26; plan closed (S1–S5 landed)                                                                                                                                                                                                                                                                                                           |
| 55    | Remaining kernel op fusions across Vulkan and Metal                                                     | done 2026-12-26; plan closed (S1–S5 landed)                                                                                                                                                                                                                                                                                                           |
| 56    | Host hot-path complexity and remaining kernel fusions                                                   | done 2026-12-26; plan closed (S1–S7 landed: `439e64e62`, `21129a9c8`, `d59f2ac46`, `1a62b739c`, `86fcc55ec`, `d6c3b6963`, `e8f690e5c`)                                                                                                                                                                                                                |
| –     | [Latent attention's prefill, tiled](latent-attention-prefill.md) (GLM-4.7-Flash)                        | accepted; S0 done, S1 next                                                                                                                                                                                                                                                                                                                            |
| –     | [DiffusionGemma in the tolerance gate](diffusion-gemma-tolerance.md) (computed bounds only)             | in progress (2026-12-27): S1, S2 written                                                                                                                                                                                                                                                                                                              |

## Caps, refusals and open decisions

| Phase | What                                                                                   | Status                                                                                                                                                        |
| ----- | -------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 13    | Replace the caps, refusals and open decisions with implementations                     | done in part (S1 to S5, S9), plan closed 2026-12-24; chunked attention, scale tensors and the bounded all-reduce are in the backlog                           |
| 14    | Expert placement that recovers                                                         | done 2026-12-02, plan closed 2026-12-08; what it left is in the backlog                                                                                       |
| 15    | [KV cache tiers: our own disk store](15-kv-disk-store.md)                              | R0 done; the rest not started                                                                                                                                 |
| 38    | [The `PQ2_0M` KV cache](38-pq2_0m-kv-cache.md)                                         | planned; code waits on the accuracy fixes (owner, 2026-12-13)                                                                                                 |
| 39    | [Metal and macOS: parity, op fusions, and kernel speed](39-metal-parity-through-ci.md) | unified Mac/Metal plan (2026-12-26; folds in former plan 50 and Metal op fusions): Part 1 S0–S1 done, S4 done but for test, S2–S3 next; Parts 2–3 not started |
| 50    | Metal kernel speed, KV parity, and segmented benchmarks                                | folded into [plan 39](39-metal-parity-through-ci.md) (2026-12-26)                                                                                             |

## Other

| Phase | What                                                                                                                                                      | Status                                                                                                                                                                                                          |
| ----- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 34    | [Training](34-training.md)                                                                                                                                | not started                                                                                                                                                                                                     |
| 37    | Docs reorganization                                                                                                                                       | done in part, plan closed 2026-12-24; the rest is in the backlog                                                                                                                                                |
| 40    | [One benchmark standard for every device page](40-benchmark-standard.md)                                                                                  | S1 done, S2 half; then plan 44, S3 and S4                                                                                                                                                                       |
| 42    | Seams the unified runner outgrew                                                                                                                          | done, plan closed 2026-12-23: what it declined is in `docs/architecture.md`, "The backend seam"                                                                                                                 |
| 43    | Large files into modules                                                                                                                                  | done, plan closed 2026-12-24; the two longest functions were cut in phase 47                                                                                                                                    |
| 44    | [Self-describing benchmark runs](44-self-describing-runs.md)                                                                                              | planned 2026-12-21; lands after plan 40's S2, before its S3 and S4                                                                                                                                              |
| 59    | [The OpenAI and Anthropic APIs in `infr serve`](59-serve-api.md) (Messages, Responses, embeddings; Claude Code and Codex)                                 | done (2026-12-29): all 16 slices landed (Codex recorded fixtures open)                                                                                                                                          |
| 60    | [Retire bit-for-bit GPU tests](60-retire-exact-tests.md) (1 of 346 may go now, 8 after a small addition, 116 need a case; residual `Linear` builds first) | planned 2026-12-27: S3's case is written; the rest of S1 to S10 after v0.11.0                                                                                                                                   |
| 46    | One planned arena for a pass's working buffers                                                                                                            | done 2026-12-25 (S0–S5): `memory.act_arena` is on by default; per-layer `Internal` SSA IDs are in the backlog                                                                                                   |
| 47    | All of infr under the shared rules                                                                                                                        | done 2026-12-25 (S1–S11): all crates on workspace lints, edition 2024, `SAFETY` docs, and long functions/large files audited; open recorder buffer-lifetime design in `docs/backlog/recorder-buffer-borrows.md` |
