# 2025–2026 decoder architectures from llama.cpp

**Status:** Stage 1 and Stage 2 Vulkan GPU support complete (2026-12-29): Stage
1 CPU reference, synthetic `llama.cpp` parity, and Stage 2 Vulkan GPU support
(including `Op::Xielu` / `xielu_q8` for `apertus`, `Op::GaussianTopk` /
`Op::MatchMagnitude` / `Op::AltupPredict` for `gemma3n`, `plamo2` NEOX->NORM
permutation, NoPE + QK-norm dtype fix, and refusal lifts + synthetic
Vulkan-vs-CPU parity) are done for all 16 slices across Track 1A (`1A.1` `lfm2`,
`1A.2` `lfm2moe`, `1A.3` `falcon-h1`, `1A.4` `granitehybrid`, `1A.5` `plamo2`),
Track 1B (`1B.1` `cohere2`, `1B.2` `cohere2moe`, `1B.3` `bailingmoe2`, `1B.4`
`bailingmoe3`, `1B.5` `dots1`, `1B.6` `dots3note`, `1B.7` `minicpm5_moe`, `1B.8`
`mellum`, `1B.9` `afmoe`), and Track 1C (`1C.1` `gemma3n`, `1C.2` `apertus`).
Real-file computed-limit tolerance rows and ABBA perf sweeps remain where real
GGUFs are available; Metal remains explicitly refused until
[Plan 39](39-metal-parity-through-ci.md).

Scoped from `llama.cpp` upstream commit `89a6a4704` (2026-12-02) against
`crates/infr-llama/src/arch.rs`. Covers **16 active** modern decoder
architectures (Track 1A: 5, Track 1B: 9, Track 1C: 2). Every architecture
follows [the architecture recipe](../models/adding-an-architecture.md) strictly
in two stages: Stage 1 (CPU reference + synthetic `llama.cpp` parity + explicit
non-CPU backend load refusals) before Stage 2 (performant Vulkan GPU shaders +
refusal lifts + computed-limit tolerance gates).

**Related plans & docs:**

- Sibling plans:
  [encoders, diffusion, and drafters](llama-cpp-encoders-diffusion-drafters.md),
  [multimodal and audio](llama-cpp-multimodal-audio.md)
- Existing in-flight MLA / hybrid / GPU plans:
  [Mistral Large 4](07-mistral-large4.md),
  [Hot open-weight model families](52-hot-model-families.md),
  [Tencent Hunyuan and Hy4-Flash](57-tencent-hunyuan-and-hy4-flash.md),
  [Frontier and emerging model families](58-frontier-and-emerging-models.md),
  [Performant Vulkan GPU shaders for new models](61-gpu-shaders-for-new-models.md),
  [Hardware-aware GPU shader & dispatch gap closure](62-hardware-shader-gaps.md)
- Cross-cutting specs:
  [adding an architecture](../models/adding-an-architecture.md),
  [shader guidelines](../internals/shader-guidelines.md),
  [computed limits](computed-limits.md),
  [Metal parity through CI](39-metal-parity-through-ci.md)

## Out of scope

Legacy 2020–2024 decoders, previously declined families
([`adding-an-architecture.md`](../models/adding-an-architecture.md#families-considered-and-declined):
`glm4moe`, `exaone4`, `olmo2`, `phi3`, `gemma2`, `glm4`, `granite`), and
niche/one-off 2025–2026 architectures in `llama.cpp` `89a6a4704` are
intentionally excluded so work stays focused on high-value modern models.

## Stage 1 — CPU Reference, Synthetic `llama.cpp` Parity & Non-CPU Refusals

### Mandatory Stage 1 Engineering Rules

1. **Recipe order (`steps 0–7`):** start every slice by checking the upstream
   `src/llama-arch.cpp` tensor table and `src/models/<arch>.cpp` forward pass at
   `89a6a4704` (and dumping a real GGUF where available). Register the arch
   constant in `crates/infr-llama/src/arch.rs`, parse metadata in
   `crates/infr-llama/src/config/parse.rs`, load weights in
   `crates/infr-llama/src/seam/weights.rs` + `seam/runner/weight_order.rs`, and
   assemble the graph in `crates/infr-llama/src/seam/runner/build.rs`.
2. **Explicit non-CPU refusals from day 1:** every architecture that requires an
   unported GPU op or unverified GPU path must fail loudly on `vulkan` and
   `metal` inside `refuse_unimplemented_arch_on`
   (`crates/infr-llama/src/seam/runner/refusals.rs`). Keep macOS CI green
   (`policy.rs`, `exec.rs`, `static_walk_live_positions`).
3. **Host discipline & fused ops:** keep host work `O(N)` and allocation-free
   per forward (`Op::visit_io`), emit fused CPU ops from day 1 (`RmsNormAdd`,
   `GatedAct` / `GatedActFused`, `QkNormRope`, `WriteKv`), and reuse existing
   ops (`Op::Mla`, `Op::LightningIndexer`, `Op::TopkMask`, `Op::Kda`,
   `Op::ShortConv`, `Op::Mamba2`, `Op::MoeFfn`, `Op::HeadGate`) before adding a
   new `Op` variant.
4. **Stage 1 verification gate:**
   - Synthetic `llama.cpp` CPU logit parity (prompt lengths 1 and multi-token,
     chunked prefill vs token-by-token bit-identity, and ablation tests for each
     new op/config knob);
   - Unit tests for config parsing, tensor shape validation, and non-CPU
     refusals;
   - `seam_op_parity` CPU reference cases for every new `Op`;
   - Tokenizer pre-regex and EOG marker checks plus `cpu_backend` goldens when
     real GGUFs exist locally.

### Track 1A — Near-Free Hybrids & Edge (5)

Grouped around `Op::ShortConv` (`lfm3` lineage) and `Op::Mamba2` (`nemotron_h`
lineage):

| Slice | Arch string     | Upstream builder (`src/models/`) | Shared ops reused                             | New CPU delta / op                                                                                                                                                                                                                      |
| ----- | --------------- | -------------------------------- | --------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1A.1  | `lfm2`          | `lfm2.cpp` (492L)                | `Op::ShortConv` (`lfm3` lineage), GQA, SwiGLU | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `lfm2` short-conv + SWA/full pattern without `lfm3`'s `attn_gate`                                                                                                              |
| 1A.2  | `lfm2moe`       | `lfm2moe.cpp` (85L)              | `lfm2` attention/short-conv + batched MoE     | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** MoE FFN wiring on top of `lfm2`                                                                                                                                                |
| 1A.3  | `falcon-h1`     | `falcon-h1.cpp` (212L)           | `Op::Mamba2`, GQA, SwiGLU                     | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `falcon-h1` parallel Mamba-2 + NEOX GQA, bare `ffn_norm`, optional biases/norms                                                                                                |
| 1A.4  | `granitehybrid` | `granite-hybrid.cpp` (294L)      | `Op::Mamba2`, GQA, MoE                        | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `granitehybrid` Mamba-2 + GQA + dense/MoE with Granite embedding/residual/attention/logit scales                                                                               |
| 1A.5  | `plamo2`        | `plamo2.cpp` (418L)              | `Op::Mamba2`, GQA, SwiGLU                     | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `plamo2` Mamba-2 + attention hybrid schedule, `ssm.group_count == 0` / RMS-normed `B`/`C`/`dt`, per-head QK-norm + NEOX RoPE, sandwich norms, and fused `ffn_up.weight` SwiGLU |

### Track 1B — Active SWA / MLA / MoE Frontier Decoders (9)

| Slice | Arch string    | Upstream builder (`src/models/`) | Core delta over infr today                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                |
| ----- | -------------- | -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1B.1  | `cohere2`      | `cohere2.cpp` (151L)             | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** parallel attention + SwiGLU FFN, mean-centered `Op::LayerNorm`, SWA + NoPE (`dense_first = false`), `logit_scale` multiplier, tied `output`                                                                                                                                                                                                                                                                                                                                      |
| 1B.2  | `cohere2moe`   | `cohere2moe.cpp` (413L)          | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `cohere2` parallel block (`dense_first = true`, RoPE on dense prefix), RMSNorm/LayerNorm selector, dense lead + routed MoE + `0.5 * (moe + shexp)` shared expert, `logit_scale` multiplier, skipped NextN                                                                                                                                                                                                                                                                        |
| 1B.3  | `bailingmoe2`  | `bailingmoe2.cpp` (207L)         | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** fused on-disk `attn_qkv.weight`, per-head pre-RoPE QK-norm + NEOX RoPE, leading dense + routed MoE (`exp_probs_b.bias`, `expert_gating_func`, `expert_weights_norm`/`scale`) + ungated shared expert, skipped NextN blocks, and `bailingmoe`/`bailingmoe2`/`llada-moe` tokenizer pre-type                                                                                                                                                                                        |
| 1B.4  | `bailingmoe3`  | `bailingmoe3.cpp` (512L)         | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `Op::Kda` (full-rank `ssm_f_a`/`ssm_g_a` without `ssm_f_b`/`ssm_g_b`, positive `exp(A_log)` in `ssm_a`, `kda.safe_gate`, negative `kda.gate_lower_bound`) + NORM-RoPE absorbed MLA (optional `q_lora_rank`, head-wise `Op::HeadGate` `attn_gate`), optional `rope.dimension_sections` M-RoPE, dense lead + routed MoE (`exp_probs_b.bias`, `expert_gating_func`, `expert_weights_norm`/`scale`) + ungated shared expert, optional tied `output.weight`, and skipped NextN blocks |
| 1B.5  | `dots1`        | `dots1.cpp` (189L)               | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** MHA (`head_count_kv == head_count`), fused/split QKV with optional QKV biases, per-head pre-RoPE QK-norm + full-head NEOX RoPE, leading dense + routed MoE (`exp_probs_b.bias`) + ungated shared expert                                                                                                                                                                                                                                                                          |
| 1B.6  | `dots3note`    | `dots3note.cpp` (438L)           | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** absorbed MLA + per-layer SWA MLA geometry (`*_swa`, `rope.freq_base_swa`), per-layer `head_count`, pre-RoPE `attn_k_norm`, DSA indexer (`indexer.types`), `Op::HeadGate` (`attn_gate`), dense lead + shared-expert MoE, optional tied `output.weight`, and skipped NextN blocks                                                                                                                                                                                                  |
| 1B.7  | `minicpm5_moe` | `minicpm5-moe.cpp` (221L)        | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** elementwise sigmoid `attn_gate` (`[n_embd, n_head * head_dim]`), NEOX RoPE, leading dense + routed MoE (`exp_probs_b.bias`, default-sigmoid gating, required `expert_weights_norm`/`scale`) + ungated shared expert, optional tied `output.weight`, and `minicpm5` tokenizer pre-type                                                                                                                                                                                            |
| 1B.8  | `mellum`       | `mellum.cpp` (373L)              | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** GQA with per-head pre-RoPE QK RMSNorm, full-head NEOX RoPE, optional SWA (`dense_first = false`, default period 4, `rope.freq_base_swa`), fused/split QKV with optional Q/K/V biases, routed MoE without `exp_probs_b.bias` or shared expert (`expert_weights_norm` default `true`, softmax default), required `output.weight`, skipped NextN blocks, and `mellum`/`mellum2` tokenizer pre-types                                                                                 |
| 1B.9  | `afmoe`        | `afmoe.cpp` (271L)               | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `sqrt(n_embd)` embedding scale, SWA + NoPE (`no_rope_step = 4`) + per-head pre-RoPE QK-norm, sandwich norms, elementwise sigmoid `attn_gate`, optional dense lead + routed MoE (`exp_probs_b.bias`, default-sigmoid gating) + ungated shared expert, optional tied `output.weight`, and `afmoe` tokenizer pre-type                                                                                                                                                               |

### Track 1C — Notable New-Block Decoders (2)

| Slice | Arch string | Upstream builder (`src/models/`) | Novel block / new CPU op                                                                                                                                                                                                                                                                                                                                                                                                  |
| ----- | ----------- | -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1C.1  | `gemma3n`   | `gemma3n.cpp` (459L)             | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** AltUp (`altup_proj`, `altup_predict_coef`, `altup_correct_*`, `altup_router`, `altup_unembd_proj`, `Op::AltupPredict`, `Op::MatchMagnitude`), LAUREL low-rank residual, PLE (`per_layer_token_embd`), `Op::GaussianTopk` FFN sparsity on leading 10 layers, SWA pattern 5 + dual-RoPE, weightless per-head V-norm, and KV sharing (`n_layer_kv_from_start = 20`) |
| 1C.2  | `apertus`   | `apertus.cpp` (181L)             | **CPU Stage 1 done (2026-12-29; Vulkan/Metal refused):** `Op::Xielu` (`ggml_xielu` with per-layer `alpha_n`, `alpha_p`, `beta`, `eps`), QK-norm + NEOX RoPE, optional `rope_freqs.weight`, fused/split QKV + optional Q/K/V and `attn_output` biases                                                                                                                                                                      |

## Stage 2 — Performant Vulkan GPU Shaders, Refusal Lifts & Tolerance Gates

**Completed (2026-12-29):** Vulkan GPU shaders, refusal lifts, and synthetic
Vulkan-vs-CPU parity are complete for all 16 architectures (`Op::Xielu` /
`xielu_q8` for `apertus`, `Op::GaussianTopk` / `Op::MatchMagnitude` /
`Op::AltupPredict` for `gemma3n`, `plamo2` NEOX->NORM permutation, and NoPE +
QK-norm dtype fix). Real-file computed-limit tolerance rows and `infr compare`
ABBA perf sweeps remain open where real GGUFs are available; `metal` remains
explicitly refused until [Plan 39](39-metal-parity-through-ci.md).

### Mandatory Stage 2 Shader & Verification Rules

1. **Follow [`shader-guidelines.md`](../internals/shader-guidelines.md) from day
   1:** single-body `#ifdef` shader variants (never copied `.comp` files),
   shared `.glsl` includes, coalesced `vec4`/`uvec4` loads, `wave64.glsl`
   subgroup-first reductions, scalar-base BDA (`saddr`) addressing, sub-32 KB
   LDS safety, `precise` `a * b + c` accumulation, `-DUSE_PARAMS` decode-replay
   eligibility (`eligibility.rs`, `params.glsl`), and synced
   `crates/infr-vulkan/src/precision_table.rs` + `precision_tokens/*.snap`.
2. **Existing-kernel fast path (`lfm2`, `lfm2moe`, `falcon-h1`, `granitehybrid`,
   `plamo2`, `cohere2`, `cohere2moe`, Track 1B):** once Plan 61 / Plan 62 land
   `Op::Mamba2` and `Op::Kda`, Track 1A and most of Track 1B reuse existing
   Vulkan `ShortConv`, `Mamba2`, `Kda` (adding `-DLOWER_BOUND` to `kda*.comp`
   for `bailingmoe3`), `Mla` / `LightningIndexer` (per-layer SWA MLA geometry
   for `dots3note`), and MoE kernels — lift their Vulkan refusals alongside GPU
   seam and tolerance tests.
3. **Track 1C shader slices:**
   - **2.1 — `Op::Xielu` (`apertus`):** vectorized `vec4` `xielu.comp` with
     `-DQ8` fusion and decode-replay eligibility.
   - **2.2 — `gemma3n` AltUp / LAUREL / PLE kernels:** fused AltUp
     predict/correct and LAUREL low-rank residual kernels + host/GPU PLE gather
     reuse from `gemma4` E2B.
4. **Refusal lifts & Metal boundary:** lift each architecture's `vulkan` refusal
   in `crates/infr-llama/src/seam/runner/refusals.rs` only after its Stage 2
   checks pass; keep `metal` explicitly refused until ported under
   [Plan 39](39-metal-parity-through-ci.md).
5. **Verification & computed-limit gates:**
   - `seam_op_parity` against CPU / `f64` reference for every new/modified
     shader build;
   - `INFR_PROF_OPS=1` dispatch check confirming zero unintended scalar
     fallbacks or standalone `quant_q8` regressions;
   - Record-once decode replay bit-identity for every decode-eligible kernel;
   - Computed-limit tolerance rows under
     [`computed-limits.md`](computed-limits.md) (no hand-tuned per-model
     tolerance bounds) and `infr compare` ABBA speed audit against `llama.cpp`.
