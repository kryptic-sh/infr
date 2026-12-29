# 58 — Frontier and emerging model families

**Status:** in progress (2026-12-29): S1 (`seed_oss`), S4 (`mimo2`), S5
(`step35`), S6 (`qwen3next`), S7 (`nemotron_h`, `nemotron_h_moe`), S8
(`kimi-k3`, `kimi-k31`), S9 (`glm5-next`), and S10 (`deepseek41`) CPU, Vulkan,
and synthetic parity done (Metal/real-file open); S2 (`gpt-oss`) runs with
resident experts on one device (S2a, S2d, S2b in part).

## Goal

Bring the hottest open-weight model families on the market in late 2026 that no
open plan covers onto infr's unified runner, following
[the architecture recipe](../models/adding-an-architecture.md): CPU reference
first, logit parity against upstream llama.cpp, CPU golden, then GPU seam
parity.

Scoped on 2026-12-26 from upstream llama.cpp's `src/models/` for each family
listed below, comparing each builder against infr's `crates/infr-llama/src/` and
`crates/infr-core/src/graph/op.rs` today. No GGUF of any of these families has
been dumped locally yet; recipe step 0 (dump the file and diff its header
against the keys listed here) comes first in each slice and may refine the
estimate or change a tokenizer pre-type.

**Already tracked elsewhere:** `mistral4`, `mistral3`, `minimax-m2`
(Alias/GQA+QK-norm), `glm-dsa` (GLM-5 / GLM-5.2), `minimax-m3` and `kimi-linear`
are [Plan 52](52-hot-model-families.md); `deepseek4` is
[Plan 09](09-deepseek-v4-compressed.md); `mistral-large4` is
[Plan 07](07-mistral-large4.md); Qwen3.8 (`qwen35`, `qwen35moe`, `qwen4exp`) is
[Plan 33](33-qwen38-support.md). The GLM-4.5-family (`glm4moe`) is already
listed as considered and declined in
[adding-an-architecture.md](../models/adding-an-architecture.md#families-considered-and-declined)
(superseded by `glm-dsa` and `glm5-next`), so S3 does not re-open it: the shared
post-norm MoE skeleton lands with `glm5-next` in S9.

## Slice overview

Ordered from lowest-effort and most locally runnable to the largest
architectures:

| Slice | Family / models                        | upstream arch (`src/models/`)                                                                                       | Lines | Core delta over infr today                                                                                                      |
| ----- | -------------------------------------- | ------------------------------------------------------------------------------------------------------------------- | ----- | ------------------------------------------------------------------------------------------------------------------------------- |
| S1    | ByteDance Seed-OSS-36B                 | `seed_oss` (`seed-oss.cpp`)                                                                                         | 140   | Dense GQA + `llama` skeleton + post-attention RMSNorm and SiLU FFN                                                              |
| S2    | OpenAI gpt-oss-20b / 120b              | `gpt-oss` (`openai-moe.cpp`)                                                                                        | 161   | Alternating SWA (every 2 layers), attention sinks, `swiglu_oai` routed MoE with router and expert biases, harmony format        |
| S3    | — (`glm4moe` declined; folded into S9) | — (declined, see [adding-an-architecture.md](../models/adding-an-architecture.md#families-considered-and-declined)) | —     | Post-norm MoE skeleton shared with `glm5-next` (S9); no standalone `glm4moe` slice                                              |
| S4    | Xiaomi MiMo-V2-Flash                   | `mimo2` (`mimo2.cpp`)                                                                                               | 375   | Per-layer SWA pattern + SWA rope base, optional attention sinks, attention value scale, sigmoid MoE + weights norm              |
| S5    | StepFun Step-3.5-Flash                 | `step35` (`step35.cpp`)                                                                                             | 532   | SWA pattern, per-layer partial RoPE, head-wise attention gate, SwiGLU clamps, sigmoid MoE + shared expert                       |
| S6    | Qwen3-Next-80B-A3B                     | `qwen3next` (`qwen3next.cpp`)                                                                                       | 792   | Gated-DeltaNet hybrid with Qwen3-Next's broadcast layout, Q-gate on full attention, gated shared expert                         |
| S7    | NVIDIA Nemotron-H / Nemotron-3         | `nemotron_h` (`nemotron-h.cpp`), `nemotron_h_moe` (153)                                                             | 492   | Mamba2 SSM layers interleaved with attention and ReLU² FFN/MoE; latent MoE and shared expert                                    |
| S8    | Moonshot Kimi-K3 / Kimi-K3.1 Pro       | `kimi-k3` (`kimi-k3.cpp`), `kimi-k31` (691)                                                                         | 1263  | KDA + no-RoPE MLA hybrid, cross-layer residual attention, latent MoE, `situ` activation, MLA output gate; K3.1 adds DSA indexer |
| S9    | Z.ai GLM-5.3-Flash / GLM-5.4           | `glm5-next` (`glm5-next.cpp`)                                                                                       | 1075  | KDA + MLA hybrid, hyper-connections, pooled-key indexer (`kpool`), SwiGLU clamps, shared expert                                 |
| S10   | DeepSeek-V4.1 / V4.1-Flash             | `deepseek41` (`deepseek41.cpp`)                                                                                     | 932   | Delta over `deepseek4`: source-layer KV/indexer sharing, candidate block selection, Engram PLE n-gram heads, single-pass mHC    |

## Shared preconditions

- **Attention sinks** already exist in `Op::Attention` (`sinks`; `Op::Mla` has
  none), proven by `deepseek4`; S2, S4 and S10 wire `attn_sinks` weights and
  config. S2 also needs them in the fast kernels (S2f), which `deepseek4` never
  did.
- **SwiGLU clamps** already exist on `Op::GatedAct`, `Op::GatedActFused` and
  `Op::MoeFfn` (`SwigluClamp::PreAct` for DeepSeek V4; `SwigluClamp::PostAct`
  added in S5 for `step35` matching llama.cpp's post-SiLU clamp in
  `build_ffn`/`build_moe_ffn`); S9 and S10 select whichever clamp variant their
  builders use.
- **Hyper-connections** exist (`Op::HyperConnectMix`, `Op::HyperConnectPre`,
  `Op::HyperConnectPost`) from `deepseek4`; S9 and S10 reuse them (the backlog
  item `dsv4-hyperconnect-ops` covers their generalisation).
- **DSA lightning indexer and top-k mask** exist (`Op::LightningIndexer`,
  `Op::TopkMask`) from `deepseek32` / Plan 52's `glm-dsa`; S8b and S9 reuse
  them.
- **KDA (Kimi Delta Attention)** comes from Plan 52 S6b (`kimi-linear`); S8 and
  S9 build on it rather than introducing a second linear-attention path.
- **MTP/NextN tensors** appear in several builders (S4–S9). They load and are
  ignored at inference while MTP is parked ([`mtp.md`](../models/mtp.md)), as
  Plan 52 already states; only the standard trunk is verified.

## Ordered slices

### S1 — `seed_oss` (ByteDance Seed-OSS-36B) — CPU, Vulkan, and synthetic parity done 2026-12-29, Metal/real-file open

Smallest delta in this plan: a standard dense `llama`-style GQA transformer in
upstream llama.cpp's `seed-oss.cpp` (140 lines), mapped to
`LLAMA_ROPE_TYPE_NEOX` in `src/llama-model.cpp` with `SeedOssModel(TextModel)`
in `conversion/olmo.py` keeping HF Q/K order.

- **GGUF keys:** `{arch}.attention.layer_norm_rms_epsilon` is required;
  `output.weight` is optional and falls back to `token_embd.weight`;
  `attn_q/k/v.bias` are optional (all-or-none). `attention.causal = false`,
  `attention.value_length != head_dim`, `rope.dimension_count != head_dim`, and
  `expert_count > 0` are refused.
- **Landed (2026-12-29):**
  - `SEED_OSS` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation` → `Activation::Silu`).
  - Parsed in `crates/infr-llama/src/config/{parse,refusals,seed_oss}.rs`
    (`permute_qk_neox = true`, `qkv_projection_biases`, `applied_weight_scales`,
    required RMS epsilon, and `seed-oss.cpp` hparam/assert checks).
  - `crates/infr-llama/src/seam/runner/weight_order.rs` loads
    `post_attention_norm.weight` into `lw.ffn_norm`, applying RMSNorm after the
    attention residual add and before the SiLU SwiGLU FFN; EOG markers checked
    against `llama-vocab.cpp` (standard `eos_token_id` + `special_eog_ids`).
  - Unit tests in `crates/infr-llama/src/config/config_tests/seed_oss.rs` and
    synthetic harness in `crates/infr-llama/tests/synthetic_seed_oss.rs`: CPU
    logits match llama.cpp at prompt lengths 1 and 7, tied and untied
    `output.weight` and optional Q/K/V biases match an analytical reference,
    post-attention RMSNorm, and `Q8_0` chunked prefill matches token-by-token;
    `synthetic_seed_oss_vulkan_matches_cpu` passes on `Vulkan0` with
    `INFR_PROF_OPS=1` across `f32` (1-tok `4.17e-7`, 7-tok `4.53e-4`,
    prefill+4-decode `8.23e-4`, `rel 3.35e-4`) and `Q8_0` (`f32-act` vs
    `CpuReference` `6.61e-3`, `rel 2.11e-3`), exercising `rope_f16`,
    `rope_f16_bda`, `rope_f16_strided`, `rope_f16_strided_bda`,
    `silu_mul_fused`, and `attn_kv_bda` with record-once decode replay.
- **Open:** real GGUF header/tokenizer check (`tokenizer.ggml.pre`), CPU golden,
  real-file Vulkan seam, Metal seam parity, and `infr compare` on a local quant.

### S2 — `gpt-oss` (OpenAI gpt-oss-20b / gpt-oss-120b)

Upstream llama.cpp's `openai-moe.cpp`: a routed MoE with GQA attention, 24
layers (20b) or 36 (120b). The 120b has 128 experts
(`tests/snapshots/gpt-oss-120b.schema`: 64 heads, 8 KV heads). Read from
`src/models/openai-moe.cpp`, `conversion/gpt_oss.py`,
`common/parsers/gpt-oss.cpp` and `models/templates/openai-gpt-oss-120b.jinja` at
`89a6a470`, and from the header of `ggml-org/gpt-oss-20b-GGUF`
(`gpt-oss-20b-MXFP4.gguf`).

- **GGUF keys:** `{arch}.attention.layer_norm_rms_epsilon`,
  `{arch}.expert_feed_forward_length` (the converter writes a scalar; the loader
  also takes an array), `{arch}.attention.sliding_window`, the expert count and
  used count, and the usual rope, attention and context keys. The 20b's file has
  `block_count` 24, `embedding_length` and `feed_forward_length` 2880, 64 heads
  over 8 KV heads of 64, a window of 128, 4 of 32 experts of width 2880,
  `rope.freq_base` 150000 and `yarn` with factor 32 over 4096 positions.
  `expert_gating_func` and `expert_weights_scale` are not read: the gating is
  hardcoded to softmax over the selected logits.
- **Absent keys are normal.** The converter writes neither
  `attention.sliding_window_pattern` nor `rope.freq_base_swa`. llama.cpp then
  takes a pattern of 2 (layers 0, 2, 4, ... slide, the others are full) and
  `rope.freq_base` for the sliding layers. infr's `gemma` path defaults to 6 and
  10000, and reads the window only for the archs it names, so `gpt-oss` needs
  its own defaults.
- **YaRN applies** through the generic rope scaling keys, with no log
  multiplier. `yarn.rs` gates it by arch, so `gpt-oss` must be added.
- **Expert weights:** MXFP4, as the converter repacks them. The CPU and Vulkan
  have MXFP4 expert kernels; Metal has MXFP4 dense kernels but no MXFP4 expert
  kernel (its on-device MoE takes Q4_K and Q6_K, the rest goes through the host
  path).
- **Norms:** `post_attention_norm` is the norm before the FFN. There is no
  `ffn_norm`.
- **Rope:** the rows of the q and k projections, and of their biases, are
  permuted at load (llama.cpp's NEOX rope).
- **Biases:** `attn_q.bias`, `attn_k.bias` and `attn_v.bias` (F32 in the 20b's
  file) are optional, as in llama.cpp. `attn_output.bias` and the router and
  expert biases (`ffn_gate_inp`, `ffn_gate_exps`, `ffn_up_exps`,
  `ffn_down_exps`) are required tensors. The router bias is added to the logits
  **before** top-k, so it moves both the selection and the weights (softmax over
  the selected biased logits). `Op::MoeFfn::exp_probs_b` biases the selection
  only and cannot carry it, so `router_b` does. The gate, up and down biases are
  per expert (`gate_exps_b`, `up_exps_b`, `down_exps_b`).
- **Weights:** llama.cpp passes `norm_w = false` and softmax-weight gating,
  which in `Op::MoeFfn` is `MoeGating::Softmax` with `norm_w = true`: the same
  weights mathematically, rounded from the full-row softmax.
- **Activation (`swiglu_oai`):** `x = min(gate, 7)`, `y = clamp(up, -7, 7)`,
  output `x / (1 + exp(-1.702 x)) * (y + 1)` (`Activation::SwigluOai`). Plan
  52's `minimax-m3` uses the same function.
- **Attention sinks** (`attn_sinks`, one per head, every layer). `Op::Attention`
  has them, but the only caller (`deepseek4`) has one KV head and slides on
  every layer. gpt-oss has 8 KV heads and alternates. On Vulkan only the scalar
  `attn_kv` builds take sinks (f16 KV), on Metal only the sinks/bias kernels,
  and a sinks graph is never replayed on decode.
- **Harmony format:** done in S2e, and described in
  [server.md](../server.md#harmony-format).
- **End of generation:** `<|return|>` and `<|call|>`, not `<|end|>`, which only
  closes a message. `eog.rs` already has this rule.
- **Tokenizer:** `gpt2` model with the pre-type `gpt-4o`. The output head is not
  tied to the embedding. llama.cpp renders `<|start|>`, `<|channel|>`,
  `<|message|>` and `<|constrain|>` rather than hiding them as control tokens,
  since the parser needs them.

#### Slices

S2a comes first. S2b and S2c follow it and are independent of each other. S2d
needs S2a, and S2b or S2c for its GPU runs. S2f follows S2d, and S2g comes last.

- **S2a — op contract and CPU** (done). `Activation::SwigluOai`, `router_b` on
  `Op::MoeFfn` and `Op::MoeRoute`, and `gate_exps_b`, `up_exps_b` and
  `down_exps_b` on `Op::MoeFfn`, on the CPU. Every other backend refused them at
  compile (`check_unimplemented_gated_fields`), and S2b and S2c lift that for
  what they build.
- **Before S2b — split `adapter_tests/moe.rs`** (done). The Vulkan MoE tests are
  in the `adapter_tests/moe_*.rs` modules, one per feature area, so that S2b's
  tests have a module to go in.
- **S2b — Vulkan MoE.** The same on the expert routes, the biases bound as
  resident weights (`[n_expert, n_ff]` or `[n_expert, ne]`, indexed by the
  global expert id); a route that lacks them refuses. Done for experts resident
  on one device: the batched and the small-batch routes, decode replay included
  (the `swiglu_oai_mul*`, `moe_topk_router_bias`, `moe_accumulate_bias*`,
  `moe_scatter_reduce_bias*` and `moe_bucket_scatter_ids` builds). Left:
  - paged and streamed experts: the biases stay resident and are indexed by the
    global id, so the paged routes need those builds, and the paged bucket path
    needs each packed row's id as `moe_bucket_scatter_ids` writes it;
  - expert-parallel: map a band's local ids back to global ones, or bind each
    band's rows of the biases;
  - tensor-parallel and pipeline: pass the fields through and test them.

  Tests: `seam_op_parity` with S2a's kinds of input, on every expert route the
  graph can take, with MXFP4 experts among the inputs, asserting the dispatched
  kernel. The expert tests hold each output to an f64 reference and a bound
  computed from the operands; the route test compares with the CPU.

- **S2c — Metal MoE.** The same parity cases, MXFP4 experts included, run by
  CI's macOS job.
- **S2d — config, weights, graph** (done; what runs, what refuses and the
  comparison with llama.cpp are in [gpt-oss.md](../models/gpt-oss.md)). Register
  `gpt-oss`, parse the keys and defaults above, load the sinks and biases, emit
  the graph. Step 0 of the recipe (dump the header) comes first here. Tests: a
  synthetic GGUF without the pattern and SWA rope base keys, compared with
  llama.cpp's logits past the sliding window, with non-zero biases and sinks and
  more than one KV head; a missing bias tensor is refused.
- **S2e — harmony parser and server** (done; see
  [server.md](../server.md#harmony-format)).
- **S2f — sinks in the fast attention kernels** (Vulkan and Metal tiers, and
  decode replay). Tests: several KV heads with a window shorter than the
  context, full and sliding layers, distinct sinks large enough to matter,
  against the CPU and the scalar path, asserting that the fast kernel ran; a
  replayed decode matches a re-recorded one.
- **S2g — real file: logits and speed.** A gpt-oss-20b GGUF: CPU and GPU logits
  against llama.cpp's on the same token ids at several prompt lengths, one past
  the sliding window; a tolerance row; tokenizer parity; `infr compare`.

### S3 — `glm4moe`: declined, folded into `glm5-next` (S9)

`glm4moe` (GLM-4.5 / 4.6 / 4.7 MoE) was previously noted in
[adding-an-architecture.md](../models/adding-an-architecture.md#families-considered-and-declined)
as superseded by `glm-dsa` and `glm5-next`, and that decision stands: this slice
is not built. The post-attention norm, dense lead, sigmoid-routed MoE with
router bias and plain summed shared expert that GLM-4.5 uses are carried by the
`glm5-next` slice (S9) as the shared post-norm MoE skeleton; no `glm4moe` arch
is registered. Do not start S3 without an owner decision reversing the decline.

### S4 — `mimo2` (Xiaomi MiMo-V2-Flash) — CPU, Vulkan, and synthetic parity done 2026-12-29, real-file open

Upstream llama.cpp's `mimo2.cpp` (375 lines): a 48-layer MoE with alternating
SWA/full attention, optional fused QKV, and an MTP head.

- **GGUF keys:** `{arch}.attention.layer_norm_rms_epsilon`,
  `{arch}.expert_feed_forward_length` (scalar or array),
  `{arch}.attention.head_count_kv` (scalar or array for SWA/full KV heads),
  `{arch}.attention.sliding_window`, `{arch}.rope.freq_base_swa` (optional,
  defaults to `10000.0`), `{arch}.attention.sliding_window_pattern` (bool or
  u32/i32 array), `{arch}.attention.value_scale` (optional), plus standard
  rope/attention keys (partial NEOX RoPE supported). Heterogeneous
  `attention.value_length`, `attention.key_length_swa`,
  `attention.value_length_swa`, and `rope.dimension_count_swa` are refused.
- **Landed (2026-12-29):**
  - `MIMO2` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`, `ALL`,
    `ffn_activation` → `Activation::Silu`).
  - Parsed in `crates/infr-llama/src/config/{mimo2,parse,moe,refusals,gemma}.rs`
    (per-layer `swa_layers` and KV head counts, `swa_rope_theta`, partial NEOX
    RoPE via `permute_qk_neox = true`, `attn_value_scale`, dense-vs-MoE
    per-layer detection via `ffn_gate_inp.weight`, sigmoid-routed MoE with
    renormalized weights and optional `exp_probs_b.bias`, `nextn_predict_layers`
    block skipping, and tensor-role/refusal checks).
  - `crates/infr-llama/src/seam/wshape.rs`, `session_state.rs`, and
    `seam/runner/` support per-layer fused `attn_qkv.weight` (permuting Q by
    `n_head` and K by `layer_n_kv(l)` while keeping V intact) alongside split
    `attn_q/k/v.weight`, optional per-layer `attn_sinks.weight`, and `Op::Scale`
    for `attn_value_scale`.
  - Unit tests in `crates/infr-llama/src/config/config_tests/mimo2.rs` and
    `seam/wshape.rs`; synthetic harness in
    `crates/infr-llama/tests/synthetic_mimo2.rs`: CPU logits match llama.cpp
    (`max |logit diff| 9.536743e-7` at 1 token and `1.5497208e-6` at 11 tokens)
    across mixed SWA/full KV heads, dual RoPE bases, partial NEOX RoPE, fused
    and split QKV, optional `attn_sinks`, dense+MoE layers, and optional
    `exp_probs_b.bias`; analytical forward matches with NextN blocks skipped;
    ablations prove SWA, `attn_sinks`, `exp_probs_b.bias`, `value_scale`, and
    `rope.freq_base_swa` move logits; Q8_0 chunked prefill `[5, 3, 2, 1]`
    matches token-by-token.
  - Fixed `cap_short` SWA split-K chunk routing in
    `crates/infr-vulkan/src/adapter/lower/attention/route.rs` (`split_chunk`:
    only take `split_k_fixed_chunk` when `nonfa_too_big || span > 512` so
    shallow `64 < span <= 512` SWA prefill falls through to `adaptive_chunk`
    instead of scalar `attn_kv`; regression unit test
    `cap_short_shallow_swa_prefill_takes_split_k_not_scalar` in
    `attn_choice.rs`).
  - Synthetic Vulkan-vs-CPU parity (`synthetic_mimo2_vulkan_matches_cpu` on
    `Vulkan0` with `INFR_PROF_OPS=1`) passes across `f32` (1-tok `8.05e-4`,
    11-tok & 4-decode `1.85e-3`, `rel 6.85e-4`), `Q8_0` (`f32-act` vs
    `CpuReference` `1.29e-2`, `rel 4.93e-3`), and an `HD=128`, `WINDOW=192`,
    256-token prefill + 4-decode fast `attn_sinks` suite across both `kv=f16`
    (`1.48e-2`, `rel 3.79e-3`) and `kv=q8_0` (`1.23e-1`, `rel 3.11e-2`) with
    bit-identical decode replay (`0.0`) and **zero** scalar `attn_kv*` fallback
    (`attn_flash_sg`, `attn_flash_combine_sinks`, `attn_qk_warp`,
    `attn_softmax_sinks`, `attn_pv_warp`, `attn_partial_bda`,
    `attn_combine_sinks`, `attn_decode`, `attn_decode_swa`,
    `attn_partial_dynac_q8_bda`, and `attn_combine_live_sinks`).
- **Open:** real GGUF header/tokenizer check (`tokenizer.ggml.pre`, EOG), CPU
  golden, real-file GPU seam, and `infr compare` on a local quant.

### S5 — `step35` (StepFun Step-3.5-Flash) — CPU, Vulkan, and synthetic parity done 2026-12-29, Metal/real-file open

Upstream llama.cpp's `step35.cpp` (532 lines): 45-layer MoE with SWA/full
interleaving, per-layer partial RoPE, head-wise attention gates and SwiGLU
clamps.

- **GGUF keys:** `{arch}.attention.layer_norm_rms_epsilon` (required),
  `{arch}.attention.head_count` / `attention.head_count_kv` (per-layer arrays
  with `attention.sliding_window` and
  `{arch}.attention.sliding_window_pattern`), `{arch}.rope.dimension_count`
  (halved on full layers; `{arch}.rope.dimension_count_swa` else
  `rope.dimension_count` unhalved on SWA layers), `{arch}.rope.freq_base_swa`,
  `{arch}.expert_feed_forward_length`,
  `{arch}.expert_shared_feed_forward_length`, `{arch}.expert_gating_func`
  (defaults to sigmoid when absent/0), `{arch}.expert_weights_scale`,
  `{arch}.expert_weights_norm`, `{arch}.swiglu_clamp_exp`,
  `{arch}.swiglu_clamp_shexp`, and optional `{arch}.nextn_predict_layers`.
- **Landed (2026-12-29):**
  - `STEP35` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation` → `Activation::Silu`).
  - Parsed and validated in
    `crates/infr-llama/src/config/{parse,moe,refusals,step35}.rs`: per-layer SWA
    pattern, full/SWA query and KV head counts, halved full-layer `rope_dim` vs
    unhalved SWA `rope_dim`, `rope_freqs.weight` applied on full layers only,
    dense vs MoE layer detection from `ffn_gate_inp` tensor presence,
    sigmoid-default MoE with optional `exp_probs_b.bias` and ungated shared
    expert, optional `swiglu_clamp_exp`/`swiglu_clamp_shexp`, and inline NextN
    blocks skipped at inference.
  - Wired into `crates/infr-llama/src/seam/` on CPU and Vulkan: per-layer
    `n_head`, per-layer NEOX-to-NORM Q/K row permutation only for layers lacking
    `attn_q_norm` / `attn_k_norm`, head-wise sigmoid `attn_gate.weight`
    (`Op::HeadGate`), `SwigluClamp::PostAct` in `infr-core`/`infr-cpu` and
    `infr-vulkan` (`-DPOST_ACT_CLAMP` in `silu_mul.comp` and
    `silu_mul_fused.comp` with `-DQ8` fusion and decode replay preserved;
    refused cleanly on Metal for now), plain-summed shared expert, and
    CPU/Vulkan prefill/decode parity. Metal refuses `step35` at model load.
  - Unit tests in `crates/infr-llama/src/config/config_tests/step35.rs` and
    synthetic harness in `crates/infr-llama/tests/synthetic_step35.rs`: CPU
    logits match llama.cpp within `1.2e-5` (`< 1e-4`) at prompt lengths 1 and 7,
    ablations (`attn_gate`, SwiGLU clamps, shared expert, `exp_probs_b.bias`)
    move logits, chunked Q8_0 prefill matches token-by-token bit-for-bit,
    no-QK-norm variants load and match CPU on Vulkan, and synthetic Vulkan
    prefill + record-once decode replay match CPU / static decode.
- **Open:** real GGUF header/tokenizer check (`tokenizer.ggml.pre` — add to
  `BPE_PRE_TYPES` if upstream uses a custom one), CPU golden, Metal seam parity
  (`SwigluClamp::PostAct` + partial RoPE + head gate on Metal), and
  `infr compare` on a local quant.

### S6 — `qwen3next` (Qwen3-Next-80B-A3B) — CPU, Vulkan, and synthetic parity done 2026-12-29, Metal/real-file open

Upstream llama.cpp's `qwen3next.cpp` (792 lines).

- **GGUF keys:** `{arch}.expert_feed_forward_length` (scalar or array, falling
  back to `n_ff / n_used`), `{arch}.expert_shared_feed_forward_length` (falling
  back to `n_ff`), `{arch}.attention.layer_norm_rms_epsilon`,
  `{arch}.ssm.conv_kernel`, `{arch}.ssm.inner_size`, `{arch}.ssm.state_size`,
  `{arch}.ssm.time_step_rank`, `{arch}.ssm.group_count`,
  `{arch}.attention.recurrent_layers` (or `{arch}.full_attention_interval`),
  optional `{arch}.nextn_predict_layers`.
- **Landed (CPU + synthetic `llama.cpp` parity):**
  - `QWEN3NEXT` registered in `arch.rs` (`Activation::Silu`, sampling defaults)
    and parsed/validated cleanly in `config/qwen3next.rs` without setting the
    `qwen35` gate or requiring `rope.dimension_sections`.
  - Extended `Op::DeltaNet` with `grouped_heads: bool`
    (`h / (n_vhead / n_khead)` grouped broadcast for `qwen3next` vs
    `h % n_khead` tiled for `qwen35` / `qwen4exp`) in `infr-cpu` and
    `infr-vulkan` (`-DGROUPED_HEADS` across `deltanet_decode`, `deltanet_seq`,
    `deltanet_chunked`, `deltanet_scan`, `deltanet`, `deltanet_strided`, and
    their `-DSTRIDED` twins); Metal explicitly refuses `grouped_heads: true`
    (and `refuse_unimplemented_arch_on` allows CPU + Vulkan while refusing Metal
    and `expert_parallel`).
  - `seam` weight loading handles `ssm_ba.weight` (`[beta_g | alpha_g]` grouped
    de-interleave), `attn_qkv.weight` + `attn_gate.weight` as well as legacy
    `ssm_in.weight` (`[q_g | k_g | v_g | z_g]` row split),
    `post_attention_norm`, Q-gated full attention with partial NEOX RoPE,
    softmax-gated MoE (split or fused `ffn_gate_up_exps`), sigmoid-gated shared
    expert (`Op::MoeSharedExpertAdd`), tied `output.weight` fallback, and
    skipped inline NextN/MTP blocks.
  - Synthetic `llama.cpp` CPU logit parity (`max |diff| < 1e-4`), chunked ==
    token-by-token `Q8_0` parity, modern vs legacy `ssm_in` + fused expert
    parity, planted ablations, and Vulkan-vs-CPU parity + decode-replay
    bit-identity across `deltanet_seq_grouped*`, `deltanet_decode_grouped*`,
    `deltanet_scan_grouped*`, and `deltanet_chunked_grouped*`
    (`synthetic_qwen3next.rs`).
- **Remaining open:** real-file check (`tokenizer.ggml.pre` + EOG verification,
  `infr compare`) and `infr-metal` `grouped_heads` DeltaNet kernel support.

### S7 — `nemotron_h` and `nemotron_h_moe` (NVIDIA Nemotron-H / Nemotron-3) — CPU, Vulkan, and synthetic parity done 2026-12-29, Metal/real-file open

Two upstream llama.cpp builders: `nemotron-h.cpp` (339 lines) and
`nemotron-h-moe.cpp` (153 lines). Hybrid Mamba2 SSM + Transformer attention,
with per-layer dense or MoE FFNs and an appended MTP block in the MoE variant.

- **GGUF keys:** `{arch}.ssm.conv_kernel`, `{arch}.ssm.inner_size`,
  `{arch}.ssm.state_size`, `{arch}.ssm.time_step_rank`,
  `{arch}.ssm.group_count`, `{arch}.attention.layer_norm_epsilon` and
  `{arch}.attention.layer_norm_rms_epsilon`, `{arch}.expert_feed_forward_length`
  (scalar or array, falling back to `n_ff / n_used`),
  `{arch}.expert_shared_feed_forward_length`, `{arch}.expert_shared_count`,
  `{arch}.expert_weights_norm`, `{arch}.expert_weights_scale`,
  `{arch}.moe_latent_size`, plus standard block/embedding/head/FFN keys.
- **Landed (2026-12-29, CPU + synthetic `llama.cpp` parity):**
  - Registered `NEMOTRON_H` (`"nemotron_h"`) and `NEMOTRON_H_MOE`
    (`"nemotron_h_moe"`) in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation` → `Activation::ReluSquared`).
  - Parsed and validated in
    `crates/infr-llama/src/config/{parse,moe,refusals,dimensions,nemotron_h}.rs`:
    per-layer role decoding (`Ffn` when `feed_forward_length > 0`, `Mamba2` when
    `head_count_kv == 0`, `Attention` otherwise), NoPE GQA,
    `layer_norm_rms_epsilon` fallback to `layer_norm_epsilon`, optional
    per-layer `attn_output.bias` / `ssm_conv1d.bias` / `ffn_{up,down}.bias`,
    sigmoid-gated MoE with `exp_probs_b.bias`, `moe_latent_size` + paired
    `ffn_latent_down`/`ffn_latent_up`, ungated ReLU² shared expert
    (`ffn_{up,down}_shexp`), and inline NextN/MTP block skipping.
  - Added `Op::Mamba2`, `Op::ReluSquared`, `bias: Option<TensorId>` on
    `Op::Conv1dSilu`, and `ungated: bool` / `router_ne: u32` on `Op::MoeFfn` in
    `infr-core` + `infr-cpu`, with `op_hashes.rs` (`Scalar`, `Avx2`, `Avx512`,
    `Avx512Vnni`) and CPU `Op::Mamba2` serial vs chunked state equivalence and
    ablation unit tests (`recurrent_tests.rs`). Explicitly refused the new ops
    and architectures on `infr-vulkan`, `infr-metal`, and
    `refuse_unimplemented_arch_on` (CPU-only for now).
  - Wired single-sublayer blocks, Mamba-2 graph emission (`mamba2.rs`:
    `ssm_in` + `Conv1dSilu` + `Op::Mamba2` + SiLU `z`-gate + grouped RMSNorm via
    `Op::QkNorm { weight: None }` + `Op::MulVec` + `ssm_out`), ReLU² dense FFN,
    and latent/shared MoE into `crates/infr-llama/src/seam/`.
  - Synthetic `llama.cpp` parity
    (`crates/infr-llama/tests/synthetic_nemotron_h.rs`): CPU logits match
    `llama.cpp` (`max |logit diff| 1.37e-6` at 1 token and `2.15e-6` at 7 tokens
    for `nemotron_h`; `7.75e-7` at 1 token and `1.37e-6` at 7 tokens for
    `nemotron_h_moe`), 11 planted ablations (`ssm_a`, `ssm_d`, `ssm_dt.bias`,
    `ssm_conv1d.bias`, `ssm_norm.weight`, `attn_output.bias`, `ffn_up.bias`,
    `ffn_down.bias`, `ffn_latent_up`, `ffn_down_shexp`, `exp_probs_b.bias`) move
    logits, `Q8_0` chunked prefill `[5, 3, 2, 1]` matches token-by-token
    bit-for-bit, and Metal/EP loads are refused.
  - **Vulkan GPU support (2026-12-29,
    [Plan 61](61-gpu-shaders-for-new-models.md) S7):** added `-DBIAS` to
    `conv1d_silu.comp` / `conv1d_silu_par.comp`, strided-gate `silu_mul`
    lowering, `relu_squared.comp` (+ `-DQ8`), ungated ReLU² / LatentMoE
    `Op::MoeFfn` across small-M, batched, and paged routes, and `mamba2.comp`
    (`mamba2` + `mamba2_d128`); lifted the Vulkan refusal for `nemotron_h` /
    `nemotron_h_moe` and verified synthetic Vulkan-vs-CPU prefill + decode
    parity and decode-replay bit-identity.
- **Remaining open:** real GGUF header/tokenizer check (`tokenizer.ggml.pre` +
  EOG markers, `infr compare`), CPU golden, and GPU (`infr-vulkan` /
  `infr-metal`) `Op::Mamba2`, `Op::ReluSquared`, conv bias, and latent/ungated
  MoE kernel + seam parity.

### S8 — `kimi-k3` and `kimi-k31` (Moonshot Kimi-K3 / Kimi-K3.1 Pro) — CPU, Vulkan, and synthetic parity done 2026-12-29, Metal/real-file open

Two upstream llama.cpp builders: `kimi-k3.cpp` (572 lines) and `kimi-k31.cpp`
(691 lines). Both are 93-layer hybrids of KDA linear layers and no-RoPE MLA
full-attention layers, with cross-layer residual attention, latent MoE and the
`situ` activation. K3.1 adds an unroped DSA lightning indexer on full-attention
layers.

- **GGUF keys:** `{arch}.attention.layer_norm_rms_epsilon`,
  `{arch}.attention.key_length_mla`, `{arch}.attention.value_length_mla`,
  `{arch}.attention.q_lora_rank` (optional), `{arch}.attention.kv_lora_rank`,
  `{arch}.ssm.conv_kernel`, `{arch}.kda.head_dim`,
  `{arch}.kda.gate_lower_bound`, `{arch}.expert_feed_forward_length`,
  `{arch}.expert_shared_count`, `{arch}.leading_dense_block_count`,
  `{arch}.expert_weights_scale`, `{arch}.expert_weights_norm`,
  `{arch}.expert_gating_func`, `{arch}.expert_latent_length`,
  `{arch}.attn_res.block_size`, `{arch}.activation.situ_beta`,
  `{arch}.activation.situ_linear_beta`; K3.1 adds
  `{arch}.attention.layer_norm_epsilon`, `{arch}.attention.indexer.head_count`,
  `{arch}.attention.indexer.key_length`, `{arch}.attention.indexer.top_k`,
  `{arch}.attention.indexer.types` (per-layer full/shared).
- **Landed (2026-12-29, CPU + synthetic `llama.cpp` parity):**
  - Registered `KIMI_K3` (`"kimi-k3"`) and `KIMI_K31` (`"kimi-k31"`) in
    `crates/infr-llama/src/arch.rs` (`TRANSFORMER`, `ALL`, `ffn_activation` →
    `Activation::Situ { beta: 1.0, linear_beta: 0.0 }` refined by metadata).
  - Parsed and validated in
    `crates/infr-llama/src/config/{parse,deepseek,moe,dimensions,refusals,kimi_k3}.rs`:
    optional `q_lora_rank`, NoPE (`rope.dimension_count = 0` permitted),
    `kda.gate_lower_bound`, `attn_res.block_size`, `expert_latent_length`,
    `activation.situ_beta` / `activation.situ_linear_beta`, and K3.1 unroped DSA
    indexer (`attention.indexer.*`, `attention.indexer.types` parsed with
    `parse_per_layer_bools` and first MLA layer enforced full).
  - Added `Activation::Situ { beta, linear_beta }` and `Op::AttnRes` in
    `infr-core` + `infr-cpu` (`kernels.rs`, `exec/arithmetic.rs`,
    `exec/moe/ffn.rs`, `exec/norm_rope.rs`, `op_hashes.rs`, unit tests).
    Explicitly refused the new activation/op and both architectures on
    `infr-vulkan`, `infr-metal`, and `refuse_unimplemented_arch_on` (CPU-only
    for now).
  - Wired into `crates/infr-llama/src/seam/`: KDA plain 1-D `ssm_a` + single
    full-rank `ssm_g` + `kda.gate_lower_bound` decay, NoPE MLA with optional
    `attn_gate`, cross-layer residual attention checkpoints (`attn_res_score`,
    `ffn_res_score`, `output_res_score`), LatentMoE
    (`ffn_routed_down`/`ffn_routed_norm`/`ffn_routed_up` + `situ` routed and
    shared experts), and K3.1 unroped DSA indexer with shared mask reuse across
    MLA layers (`kv_size.rs` + `seam_helper_tests/kv_size.rs`).
  - Unit tests in `crates/infr-llama/src/config/config_tests/kimi_k3.rs` and
    `seam/runner/refusals.rs`; synthetic `llama.cpp` parity in
    `crates/infr-llama/tests/synthetic_kimi_k3.rs`: CPU logits match `llama.cpp`
    at prompt length 1 (`7.90e-7` for both arches) and prompt length 7
    (`2.00e-5` for `kimi-k3`; `5.96e-7` for `kimi-k31` past `top_k = 3`), fused
    `attn_qkv` matches split Q/K/V bit-for-bit, 13 planted ablations (`ssm_g`,
    `ssm_a`, `attn_gate`, `attn_res_score`, `output_res_score`, `ffn_routed_up`,
    `ffn_routed_norm`, `ffn_down_shexp`, `indexer_proj`, `kda.gate_lower_bound`,
    `situ_beta`, `situ_linear_beta`, `indexer.types`) move logits, `Q8_0`
    chunked prefill `[7, 3, 2, 1]` matches token-by-token bit-for-bit, and
    non-CPU loads are refused.
  - **Vulkan GPU support (2026-12-29,
    [Plan 61](61-gpu-shaders-for-new-models.md) S9c):** added `-DSITU` to
    `silu_mul.comp` / `silu_mul_fused.comp` (`situ_mul`, `situ_mul_q8`,
    `situ_mul_fused`, `situ_mul_fused_q8`) across `GatedAct`, `GatedActFused`,
    and all MoE routes (small-M, batched `-DQ8`, paged, LatentMoE), and
    implemented `attn_res.comp` (coalesced `vec4` + subgroup-reduction RMSNorm
    scoring, softmax, and weighted residual mix, decode-replay eligible); lifted
    the Vulkan refusal for `kimi-k3` and `kimi-k31` (Metal and `expert_parallel`
    remain refused) and verified `seam_op_parity`, decode-replay bit-identity,
    `INFR_PROF_OPS=1`, and synthetic Vulkan-vs-CPU prefill + decode parity for
    both `kimi-k3` and `kimi-k31` (F32 and Q8_0).
- **Remaining open:** real GGUF header/tokenizer check (`tokenizer.ggml.pre` =
  `"kimi-k2"` + EOG markers, `infr compare`), CPU golden, and `infr-metal`
  `Activation::Situ`, `Op::AttnRes`, `Op::Kda`, LatentMoE, and K3.1 unroped
  indexer parity.

### S9 — `glm5-next` (Z.ai GLM-5.3-Flash / GLM-5.4) — CPU, Vulkan, and synthetic parity done 2026-12-29, Metal/real-file open

Upstream llama.cpp's `glm5-next.cpp` (1075 lines): 45-layer hybrid of KDA
recurrent layers and MLA full-attention layers, hyper-connections, a pooled-key
DSA indexer (`kpool`), clamped SwiGLU and shared-expert MoE.

- **GGUF keys:** `{arch}.attention.layer_norm_rms_epsilon`,
  `{arch}.attention.layer_norm_epsilon`, `{arch}.attention.key_length_mla`,
  `{arch}.attention.value_length_mla`, `{arch}.attention.q_lora_rank`,
  `{arch}.attention.kv_lora_rank`, `{arch}.ssm.conv_kernel`,
  `{arch}.kda.head_dim`, `{arch}.kda.gate_lower_bound`,
  `{arch}.expert_feed_forward_length`, `{arch}.expert_shared_count`,
  `{arch}.leading_dense_block_count`, `{arch}.expert_weights_scale`,
  `{arch}.expert_weights_norm`, `{arch}.expert_gating_func`,
  `{arch}.swiglu_clamp_exp` / `{arch}.swiglu_clamp_shexp`,
  `{arch}.attention.indexer.head_count/key_length/top_k/kpool/kpool_select_tail/types`,
  `{arch}.hyper_connection.count/sinkhorn_iterations/epsilon`, plus NextN keys.
- **Landed (2026-12-29):**
  - `GLM5_NEXT` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation` → `Activation::Silu`).
  - Parsed and validated in
    `crates/infr-llama/src/config/{glm5_next,parse,deepseek,moe,dimensions,refusals}.rs`:
    hybrid KDA / nope-only MLA layer layout, optional `kda.gate_lower_bound`,
    `kpool` / `kpool_select_tail` / `indexer.types` checks, `hc_mult == 4`
    Sinkhorn hyper-connection parameters, leading dense blocks, default-sigmoid
    MoE with `exp_probs_b.bias` and ungated shared expert, per-layer
    `swiglu_clamp_exp` / `swiglu_clamp_shexp`, and skipped inline NextN blocks.
    Non-CPU backends refuse `glm5-next` at model load
    (`refuse_unimplemented_arch_on`).
  - Extended `Op::TopkMask` with `select_tail: bool` across `infr-core` and
    `infr-cpu` (explicitly refused on Vulkan and Metal for `select_tail: true`
    or `block_ratio != 1`), and guarded all-masked attention rows in CPU
    `Op::Mla`.
  - Wired into `crates/infr-llama/src/seam/` (`wshape.rs`, `kv_size.rs`,
    `weights.rs`, and
    `runner/{kpool,mla,deltanet,prologue,tail,layer,build,prefill,weight_order}.rs`):
    KDA (`eps = 1e-6` + `kda.gate_lower_bound`), nope-only absorbed MLA,
    Sinkhorn mHC wraps + `build_hc_mean` head collapse, `kpool` raw key/gate
    tail rings + `Op::AddBias` APE + `Op::CompressPool` + `Op::LightningIndexer`
    \+ `Op::TopkMask { select_tail }`, `SwigluClamp::PreAct`, and plain-summed
    shared expert.
  - Unit tests in `crates/infr-llama/src/config/config_tests/glm5_next.rs`,
    `crates/infr-llama/src/seam/seam_helper_tests/kv_size.rs`,
    `crates/infr-llama/src/seam/runner/refusals.rs`, and
    `crates/infr-cpu/src/exec/key_reduction.rs`; synthetic harness in
    `crates/infr-llama/tests/synthetic_glm5_next.rs`: CPU logits match llama.cpp
    (`max |logit diff| 1.2218952e-6` at 1 token and `2.3245811e-6` at 13 tokens
    with `kpool_select_tail=true`, and `6.813109e-4` with
    `kpool_select_tail=false` against `--flash-attn on`), NextN skip and fused
    `attn_qkv` match split (`0.0`), 12 planted ablations (`ssm_f_a`, `ssm_g_a`,
    `hc_attn_fn`, `hc_ffn_scale`, `kpool_gate`, `kpool_ape`, `ffn_down_shexp`,
    `exp_probs_b.bias`, `kda.gate_lower_bound`, `kpool_select_tail`,
    `swiglu_clamp_exp`, `swiglu_clamp_shexp`) move logits, chunked `Q8_0`
    prefill `[7, 3, 2, 1]` matches token-by-token bit-for-bit, Metal and EP
    loads refuse cleanly, and Vulkan-vs-CPU parity passes across `kd=128`
    (`select_tail=true`, `f32` and fused-QKV `Q8_0`) and `kd=16`
    (`select_tail=false`, `f32`) prefill and decode (with `INFR_PROF_OPS=1`
    confirming `kda_seq`, `kda_decode`, `mla_sg_norope`, `mla_sg_norope_bias`,
    `compress_pool`, `lightning_indexer_mask`, and `hyper_*`).
- **Open:** real GGUF header/tokenizer check (`tokenizer.ggml.pre` = `"glm5"`
  already in `BPE_PRE_TYPES`, verify EOG), CPU golden, Metal seam parity
  (`Op::Kda`, `Op::TopkMask { select_tail }`, `HyperConnect*`), and real-file
  verification.

### S10 — `deepseek41` (DeepSeek-V4.1 / V4.1-Flash) — CPU, Vulkan, and synthetic parity done 2026-12-29, Metal/real-file open

Upstream llama.cpp's `deepseek41.cpp` (932 lines): a delta over `deepseek4`
(Plan 09) rather than a new skeleton.

- **GGUF keys:** the `deepseek4` keys, plus `{arch}.attention.kv_source_layers`,
  `{arch}.attention.indexer.source_layers`,
  `{arch}.attention.indexer.candidate_source_layer`,
  `{arch}.attention.indexer.candidate_top_k_blocks`,
  `{arch}.attention.indexer.candidate_block_size`, `{arch}.ple.ngram_size`,
  `{arch}.ple.heads_per_ngram`, `{arch}.ple.layers`,
  `{arch}.ple.layer_multipliers`, `{arch}.ple.head_offsets`,
  `{arch}.ple.head_vocab_sizes`, `{arch}.engram.pad_token_id`,
  `{arch}.engram.token_map`, `{arch}.embedding_length_per_layer_input`, and
  `{arch}.attention.layer_norm_epsilon`.
- **Landed (2026-12-29):**
  - `DEEPSEEK41` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation` → `Activation::Silu`) and parsed in
    `crates/infr-llama/src/config/{deepseek41,deepseek,moe,parse,dimensions}.rs`
    plus `crates/infr-llama/src/per_layer_embd.rs` (source-layer maps,
    `compress_ratios` in `{0, 1, 2}`, candidate-block selection, Engram PLE
    metadata, optional `attention.layer_norm_epsilon`, and uniform-or-scalar
    `expert_feed_forward_length`). Metal and `expert_parallel` refuse
    `deepseek41` at model load while Vulkan runs (`refusals.rs`,
    `refuse_dsv4_compressed_on_gpu` scoped to `deepseek4 && !deepseek41`), with
    `engram_{gate,kv_b,lookup_norm,hc_scale}.weight` widened to `F32` on load,
    batched prefill enabled on Vulkan for `Q8_0` MoE banks, and strided
    `block_pos` supported in `rope.comp` / `qk_norm_rope.comp`.
  - Core/CPU ops in `crates/infr-core/src/graph/op.rs` and
    `crates/infr-cpu/src/exec/{norm_rope,key_reduction}.rs`: `copysign` mode on
    `Op::PleGate` (`sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`) and
    `Op::LightningIndexerCand` (two-stage block-max candidate selection +
    consumer top-k mask); both run on Vulkan (`ple_gate.comp`,
    `lightning_indexer.comp -DCAND_DST/-DCAND_SRC`) and remain refused on Metal.
  - Wired into `crates/infr-llama/src/seam/` (`dsv41_emit.rs`, `dsv4.rs`,
    `kv_size.rs`, `wshape.rs`, `weights.rs`, `seam.rs`, and `runner/`):
    single-pass mHC collapsing with the final FFN pre-mix (`output_hc_*`
    omitted), shared compressed KV/indexer caches (`ratio == 1` direct commit
    and `ratio == 2` compressed pool/ring), two-stage candidate-block indexer
    selection, and host-side Engram n-gram rolling hashing + lazy
    `per_layer_token_embd` gather + `engram_kv` / `engram_gate` residual
    injection.
  - Unit tests in `crates/infr-llama/src/config/deepseek41.rs`,
    `seam/wshape.rs`, `seam/e2b_ipl_rows_tests.rs`, `seam/runner/refusals.rs`,
    `crates/infr-cpu`, `crates/infr-core`, and `crates/infr-vulkan`; synthetic
    harness in `crates/infr-llama/tests/synthetic_deepseek41.rs`: CPU logits
    match llama.cpp (`max |logit diff|` `3.4570694e-6` at 1 token, `5.364418e-6`
    at 4 tokens, `6.3180923e-6` at 15 tokens), Vulkan matches CPU across F32 and
    Q8_0 prefill/forced decode (`synthetic_deepseek41_vulkan_matches_cpu` with
    `INFR_PROF_OPS=1` confirming `ple_gate`, `hyper_pre`, `hyper_post`,
    `hyper_mix_gates`, `lightning_indexer_cand_dst`/`src`, and
    `attn_kv_comp_sinks_bias`), ablations (Engram, shared indexer, single-pass
    mHC, candidate-block selection) move logits (`> 1e-1`), Q8_0 chunked prefill
    `[5, 3, 2, 1]` matches token-by-token bit-for-bit, and Metal refuses
    cleanly.
- **Open:** real GGUF header/tokenizer check (`tokenizer.ggml.pre`, EOG), CPU
  golden, Metal support for `Op::PleGate { copysign: true }` and
  `Op::LightningIndexerCand`, `expert_parallel`, and real-file verification.
