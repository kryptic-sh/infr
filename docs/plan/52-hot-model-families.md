# 52 — Hot open-weight model families

**Status:** in progress (2026-12-29): S1 (`mistral4`) code written, checked on
synthetic files only; S2 (`mistral3`) checked on the CPU, its GPU checks open;
S3 (`kimi-k2`) tokenizer and EOG done (synthetic + `llama.cpp` probe; real GGUF
unchecked); S4 (`minimax-m2`) and S5 (`glm-dsa`) CPU + Vulkan synthetic parity
done (real GGUFs, CPU goldens, and Metal checks open); S6a (`minimax-m3`) and
S6b (`kimi-linear`) CPU + Vulkan synthetic parity done (real GGUFs and Metal
checks open).

## Goal

Bring the most active open-weight model families not yet covered by an open plan
onto infr's unified runner, following
[the architecture recipe](../models/adding-an-architecture.md): CPU reference
first, logit parity against `llama.cpp`, CPU golden, then GPU seam parity.

Scoped on 2026-12-25 from `ref/llama.cpp` (`89a6a470`). No GGUF of these
families has been dumped locally yet; recipe step 0 (dump and diff a real file)
comes first in each slice and may refine the estimate.

## Slice overview

Ordered from lowest-effort and most locally runnable to larger or newer
architectures:

| Slice | Family / models                                                  | `ref/llama.cpp` arch (`src/models/`)    | Lines | Core delta over infr today                                                     |
| ----- | ---------------------------------------------------------------- | --------------------------------------- | ----- | ------------------------------------------------------------------------------ |
| S1    | Mistral Small 4                                                  | `mistral4` (`mistral4.cpp`)             | 6     | Alias onto `deepseek2`                                                         |
| S2    | Mistral Small 3.1/3.2, Ministral 3 (3B/8B/14B), Devstral Small/2 | `mistral3` (`mistral3.cpp`)             | 275   | `llama` + YaRN + `Op::AttnTemp` (`llama_4_scaling`) + `tekken` check           |
| S3    | Kimi-K2 / Kimi-K2.5                                              | `deepseek2` (tokenizer `kimi-k2`)       | —     | `kimi-k2` pre-tokenizer regex + EOG verification (graph already exists)        |
| S4    | MiniMax M2                                                       | `minimax-m2` (`minimax-m2.cpp`)         | 157   | GQA + full-projection QK-norm + partial RoPE + routed MoE (`minimax-m2` regex) |
| S5    | GLM-5 / GLM-5.2                                                  | `glm-dsa` (`glm-dsa.cpp`)               | 710   | MLA + DSA lightning indexer (`indexer.types`) + shared-expert MoE              |
| S6    | MiniMax M3 & Kimi-Linear-48B-A3B                                 | `minimax-m3` (617), `kimi-linear` (558) | 1175  | MiniMax Sparse Attention (MSA) + `swigluoai`; KDA linear-attention hybrid      |

**Already tracked elsewhere:**

- Open plans: `mistral-large4` ([Plan 07](07-mistral-large4.md)), `deepseek4`
  ([Plan 09](09-deepseek-v4-compressed.md)), and Qwen3.8 (`qwen35`, `qwen35moe`,
  `qwen4exp`, [Plan 33](33-qwen38-support.md)).
- Candidates with no phase yet in
  [`adding-an-architecture.md`](../models/adding-an-architecture.md#candidates-with-no-phase-yet):
  `deepseek41`, `glm5-next`, `kimi-k3`/`kimi-k31`, and `nemotron_h`.

## Ordered slices

### S1 — `mistral4` (Mistral Small 4) — code landed 2026-12-26, checks open

Near-zero-code alias onto `deepseek2`. In `ref/llama.cpp`
(`src/models/mistral4.cpp`, 6 lines, and `src/models/models.h`),
`llama_model_mistral4` subclasses `llama_model_deepseek2` directly and reuses
its hparams loader, tensor loader, and graph builder unchanged.

- **Landed:**
  - `MISTRAL4` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation`) and wired through `deepseek2` parsing/refusals and
    sampling defaults; `mistral4` uses `mistral4.*` metadata keys with the same
    `blk.*` tensors.
  - `Config::deepseek2` covers `mistral4`; the one arch-string rule in
    `llama_model_deepseek2::get_yarn_attn_factor` (`mscale = mscale_all_dim`
    only when `arch == LLM_ARCH_DEEPSEEK2`) is mirrored by a private
    `deepseek2_arch` flag, so a non-unit multiplier gives `mistral4` the generic
    ratio like `deepseek32`.
  - The fused `ffn_gate_up_exps` expert bank of llama.cpp's Mistral Small 4
    converter, and the file's `yarn_beta_fast` / `yarn_beta_slow` /
    `yarn_ext_factor` / `yarn_attn_factor`.
  - Synthetic cases in
    `crates/infr-llama/tests/synthetic_deepseek2/mistral4.rs`, comparing on the
    CPU with infr's own `deepseek2` path, and with llama.cpp's logits in
    `mistral4_llama_cpp.rs`.
- **Still owed:** a real file's metadata, tokenizer, logits, GPU run and speed,
  tracked in [the backlog](../backlog/mistral4-real-file-check.md).

### S2 — `mistral3` (Mistral Small 3.1/3.2, Ministral 3 3B/8B/14B, Devstral Small/2) — CPU part done, GPU part open

**Done on the CPU:** the arch is registered and parsed (`config/mistral3.rs`
holds its temperature and refusals) and checked against llama.cpp on synthetic
files and on a real one, with its tokenizer ids and EOG token. Optional
`attn_output.bias` is applied when every layer carries it; FFN biases and
Voxtral realtime conditioning are refused. A tool call and its result round-trip
through `infr serve` on Ministral 3 3B
(`a_tool_call_round_trips_on_a_real_model`).

**Done on Vulkan:** the synthetic `gpu_synthetic_mistral3_*` cases (llama.cpp
logits, a chunk straddling the temperature's floor, decode steps, a rewound
session and record-once refusal) and the real file's seam test
(`gpu_seam_matches_cpu_mistral3`) pass on `Vulkan0`, an AMD Radeon RX 7900 XTX
(RADV NAVI31).

The real-file check: `unsloth/Ministral-3-3B-Instruct-2512-GGUF`, `Q4_K_M`,
llama.cpp `89a6a470` on the CPU
(`llama-debug -m <gguf> -f <prompt> --no-escape -c 20000 -b 20000 -ub 512 -ngl 0 --device none --save-logits`)
against infr's `cpu_prefill_matches_llama_debug_dump` (the `cpu_backend` test,
release build, `INFR_LLAMA_DUMP` and `INFR_LLAMA_DUMP_MODEL`), last-row logits
on llama.cpp's own token ids:

| Prompt tokens | max \|diff\| | top-1 | top-5 shared |
| ------------- | ------------ | ----- | ------------ |
| 6             | 0.306        | same  | 5/5          |
| 579           | 0.405        | same  | 5/5          |
| 17697         | 0.292        | same  | 5/5          |

Two controls, llama.cpp against itself: with `--no-repack` its logits move by up
to 0.346 at 579 tokens, the size of infr's differences; with
`--override-kv mistral3.attention.temperature_scale=float:0` they move by up to
0.549 at 17697 tokens, past the temperature's floor of 16384, and the top-1
changes, while infr's top-5 values stay within 0.07 of the unchanged run.

**Open:**

- The GPU against the CPU: the tolerance gate's case, `infr serve` on a GPU and
  `infr compare`, and the integrated GPU's run. The synthetic GPU tests
  (`gpu_synthetic_mistral3_*`, in
  `crates/infr-llama/tests/synthetic_deepseek2/mistral3_vulkan.rs`) and the real
  file's seam test (`gpu_seam_matches_cpu_mistral3`) pass on the RX 7900 XTX.
  Prefill chunks and decode steps across the floor run on an f32 and a Q8_0
  file; the llama.cpp comparison and the rewound session on f32 files only; the
  decode replay check on the Q8_0 file only.
- No synthetic Q4_K case, though real Ministral 3 files are `Q4_K_M`: with the
  testkit's Q4_K fill the temperature does not move the logits. The likely
  cause, not checked, is that the fill's unsigned codes give every weight a
  large positive mean, which leaves attention hardly any say; a case would need
  a centred fill.
- Decode replay: an attention temperature keeps decode off the record-once
  replay ([backlog](../backlog/attention-temperature-mla-left.md)).
- `tekken` ids and EOG on a Mistral Small 3.x vocabulary.
- No Mistral Small 3.x or Devstral file has had its metadata keys and tensor set
  checked, nor been run.
- The CPU golden.

Widely used local dense models (3B to 24B, all fitting comfortably on a 24 GB
card). In `ref/llama.cpp` (`src/models/mistral3.cpp`, 275 lines), `mistral3` is
the standard `llama` transformer block plus:

- YaRN scaling (`rope.scaling.yarn_log_multiplier`, optional `rope_freqs`;
  LongRoPE factors are refused);
- `llama_4_scaling` floored-log query temperature scaling
  (`attention.temperature_scale`), which maps directly onto infr's existing
  `Op::AttnTemp`;
- `tekken` pre-tokenizer (`crates/infr-llama/src/tokenizer.rs` already maps
  `tekken` to `TEKKEN_PRE_RE` with `ignore_merges = true`; its ids match
  llama.cpp's on Ministral 3's vocabulary, not yet checked on a Mistral Small
  3.x one).

### S3 — `kimi-k2` / `Kimi-K2.5` tokenizer and EOG — done 2026-12-29

Kimi-K2 and Kimi-K2.5 use the `deepseek2` graph that infr already runs, so no
new model builder is needed.

- **Landed:**
  - `KIMI_K2_PRE_RE` in `crates/infr-llama/src/tokenizer/pre_patterns.rs` and
    `("kimi-k2", PreSplit::One(KIMI_K2_PRE_RE), false)` in
    `crates/infr-llama/src/tokenizer.rs` (`BPE_PRE_TYPES`). Mirrors
    `unicode_regex_split_custom_kimi_k2` (`ref/llama.cpp/src/unicode.cpp`),
    including Han-block exclusion (`unicode_cpt_is_han`), non-case-split non-Han
    letter runs, leading non-letter/non-number prefixing, trailing contraction
    suffixes, and 3-digit grouping; `tokenizer_from_metadata` also allows an
    absent `tokenizer.ggml.merges` key for `kimi-k2`, matching
    `llama-vocab.cpp`.
  - EOG verification against `ref/llama.cpp/src/llama-vocab.cpp`,
    `src/llama-chat.cpp` (`LLM_CHAT_TEMPLATE_KIMI_K2`),
    `common/parsers/kimi-k2.cpp`, and `models/templates/Kimi-K2*.jinja`:
    `EOG_TOKEN_TEXTS` in `crates/infr-llama/src/eog.rs` already covers
    `<|im_end|>`, `[EOT]`, and `[EOS]`, while role/header markers
    (`<|im_system|>`, `<|im_user|>`, `<|im_assistant|>`, `<|im_middle|>`) and
    `[PAD]` are not EOG markers.
  - Unit tests `kimi_k2_splits_as_llama_cpp_without_fallback_warning`,
    `kimi_k2_patterns_split_the_same_for_the_grammar_engine` (verifying `onig`
    and `fancy-regex` agree), the `pre_types_split_and_merge_like_the_reference`
    row in `crates/infr-llama/src/tokenizer/tokenizer_tests.rs`, and
    `kimi_k2_eog_markers_stop_without_matching_turn_headers` in
    `crates/infr-llama/src/eog.rs`.
  - Trimmed `kimi-k2` and the Kimi EOG note from
    [`tokenizer-llama-cpp-differences.md`](../backlog/tokenizer-llama-cpp-differences.md).
- **Still unchecked:** token IDs and metadata on a real Kimi-K2 / Kimi-K2.5 GGUF
  (none in the local cache).

### S4 — `minimax-m2` (MiniMax M2) — CPU, Vulkan, and synthetic parity done 2026-12-29, real-file open

Compact builder in `ref/llama.cpp` (`src/models/minimax-m2.cpp`, 157 lines): GQA
with full-projection QK-norm (applied across flat Q `[n_head * head_dim]` and
flat K `[n_kv * head_dim]` via `Op::RmsNorm` before reshaping to heads), partial
NEOX RoPE (`rope.dimension_count < head_dim`), and a routed-only MoE FFN
(`ffn_gate_inp`, `ffn_gate/up/down_exps`, required `exp_probs_b.bias`,
`expert_gating_func` gating with top-k weight normalization, unscaled).

- **Landed:**
  - `MINIMAX_M2` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation`) and wired through `config/parse.rs`,
    `config/moe.rs`, `config/refusals.rs`, `config/minimax_m2.rs`,
    `seam/wshape.rs`, `seam/runner/weight_order.rs` (including `permute_qk_neox`
    for `attn_q`/`attn_k` weights/biases and `attn_q_norm`/`attn_k_norm` gains),
    and `seam/runner/attention.rs` (in-place `Op::RmsNorm` over flat Q/K before
    `Op::Rope { neox: false }` + `WriteKv`).
  - EOG verification against `ref/llama.cpp/src/llama-vocab.cpp` and
    `models/templates/MiniMax-M2.jinja`: `[e~[` is already in `EOG_TOKEN_TEXTS`
    (`crates/infr-llama/src/eog.rs`); added
    `minimax_m2_eog_markers_stop_without_matching_turn_headers` verifying `[e~[`
    stops while turn/role headers (`]~!b[`, `]~b]system`, `]~b]user`, `]~b]ai`,
    `]~b]tool`) do not (`tokenizer.rs` already maps `minimax-m2` to
    `LLAMA4_PRE_RE`).
  - Config parse & refusal unit tests in
    `crates/infr-llama/src/config/config_tests/minimax_m2.rs` and synthetic
    harness in `crates/infr-llama/tests/synthetic_minimax_m2.rs`: CPU logits
    match `llama.cpp` `7b923e60af`
    (`tests/fixtures/synthetic_minimax_m2_llama_cpp.txt`, max |diff| `8.94e-7`)
    and an analytical unpermuted f32 reference (`2.15e-6`, plus QKV-bias parity
    and chunked prefill row identity).
  - Synthetic Vulkan-vs-CPU parity (`synthetic_minimax_m2_vulkan_matches_cpu` on
    `Vulkan0` with `INFR_PROF_OPS=1`) passes across prefill and 4-step forced
    decode for `f32` (prefill `3.95e-4`, prefill+4-decode `5.21e-4`,
    `rel 1.26e-4`) and `Q8_0` (prefill+4-decode `1.24e-3`, `rel 2.73e-4`),
    dispatching `moe_topk`, `native_idm_q8_0`, `rope_f16`, `rope_f16_bda`,
    `attn_kv_bda`, `moe_accumulate_res`, and `store_f16_bda` (with record-once
    decode replay active).
- **Still open:** real MiniMax M2 GGUF metadata/logits verification (none in
  local cache), CPU golden, real-file GPU seam, and `infr compare` spot-check.

### S5 — `glm-dsa` (GLM-5 / GLM-5.2) — CPU, Vulkan, and synthetic parity done 2026-12-29, real-file open

MLA + DeepSeek Sparse Attention (DSA) lightning indexer + shared-expert MoE
(`ref/llama.cpp/src/models/glm-dsa.cpp`, 710 lines). Shares core machinery with
infr's existing `deepseek32` and with [Plan 07](07-mistral-large4.md)
(`mistral-large4`), notably `attention.indexer.types` (full vs shared indexer
layers in GLM-5.2, whereas GLM-5 / GLM-5.1 use full indexers on every layer) and
optional MTP tensors (ignored while MTP is parked).

- **Landed:**
  - `GLM_DSA` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
    `ALL`, `ffn_activation` -> `Silu`) and wired through `config/parse.rs`,
    `config/deepseek.rs`, `config/moe.rs`, `config/refusals.rs`, and
    `config/glm_dsa.rs` (reusable `parse_indexer_types`, GLM-5 vs GLM-5.2
    defaults, mandatory MLA + `q_lora_rank`, `f_norm_eps = 0.0`, default-sigmoid
    MoE gating, `yarn_log_multiplier` left unread,
    `indexer_head_size >= rope_dim`, and trailing NextN block skipping).
  - Wired into `seam/kv_size.rs` (`v_row` only on full indexer layers),
    `seam/wshape.rs`, `seam/runner/scratch.rs`,
    `seam/runner/weight_order/{mod,mixers,model_wide}.rs`,
    `seam/runner/prefill.rs` (`!c.has_shared_indexer()` in
    `layer_stack_spannable`), and `seam/runner/mla.rs` (`Op::Rope` with
    `neox: false` for `glm-dsa` indexers and `ix_mask` reuse on shared indexer
    layers).
  - Config parse & refusal unit tests in
    `crates/infr-llama/src/config/config_tests/glm_dsa.rs` and synthetic harness
    in `crates/infr-llama/tests/synthetic_glm_dsa.rs`: CPU logits match
    `llama.cpp` `89a6a470` across both full-indexer (GLM-5) and shared-indexer
    (GLM-5.2) configs with prompt length > `indexer_top_k`
    (`tests/fixtures/synthetic_glm_dsa_{full,shared}{,_short}_llama_cpp.txt`,
    max |diff| `<= 1.49e-6`), analytical f32 forward (`<= 1.55e-6`), chunked
    prefill row identity, NextN skipping, and planted indexer/shared-expert
    ablations.
  - Synthetic Vulkan-vs-CPU parity (`glm_dsa_vulkan_matches_cpu` on `Vulkan0`
    with `INFR_PROF_OPS=1`) passes across prefill (1 and 7 tokens) and 4-step
    forced decode for full-indexer and shared-indexer configs in both `f32` and
    `Q8_0` (`<= 1.37e-6` `full-f32`, `<= 1.19e-6` `shared-f32`, `<= 1.33e-6`
    `full-q8`, `<= 3.52e-6` `shared-q8`), exercising `mla_sg_ff_bias`,
    `mla_kv_norm_rope_write_ff`, `lightning_indexer`, `lightning_indexer_mask`,
    `topk_mask`, `layernorm`, `rope_ff`, `moe_shared_expert_add`, and
    `moe_accumulate`.
- **Still open:** real GLM-5 / GLM-5.2 GGUF metadata/logits verification (none
  in local cache), CPU golden, real-file Vulkan seam, Metal CI build/parity, and
  `infr compare` spot-check.

### S6 — `minimax-m3` (MiniMax M3) and `kimi-linear` (Kimi-Linear-48B-A3B)

Two larger architectures that each introduce a new attention/recurrent
primitive:

- **S6a — `minimax-m3` (MiniMax M3) — CPU, Vulkan, and synthetic parity done
  2026-12-29, Metal/real-file open:** `ref/llama.cpp/src/models/minimax-m3.cpp`
  (617 lines). GQA with per-head pre-RoPE QK-norm, partial NEOX RoPE, MiniMax
  Sparse Attention (MSA: dedicated indexer K cache + block max-pool +
  local-force bias + per-KV-head top-k block selection on `is_msa_layer(il)`
  layers vs dense GQA otherwise), and `swigluoai` activation on leading dense +
  routed and ungated shared-expert MoE (`exp_probs_b.bias`,
  `expert_gating_func`, optional `expert_weights_norm`/`expert_weights_scale`).
  - **Landed (CPU + synthetic parity):**
    - `MINIMAX_M3` registered in `crates/infr-llama/src/arch.rs` (`TRANSFORMER`,
      `ALL`, `ffn_activation` -> `SwigluOai`) and wired through
      `config/parse.rs`, `config/moe.rs`, `config/refusals.rs`, and
      `config/minimax_m3.rs` (`minimax_m3_indexer_keys`,
      `minimax_m3_indexer_types` defaulting to `il >= n_layer_dense_lead`, and
      `minimax_m3_checks`).
    - `Op::MsaIndexer` and `Op::MsaAttention` in `infr-core` (`graph/op.rs`,
      `graph.rs`, `graph/check.rs`, `graph/graph_tests.rs`) and `infr-cpu`
      (`exec/key_reduction.rs`, `exec/attention.rs`, `exec/attention_tests.rs`,
      `exec/bindings_tests.rs`, `tests/op_hashes.rs`), with explicit
      load/compile refusals in `infr-vulkan` (`adapter.rs`,
      `adapter/eligibility.rs`), `infr-metal` (`exec.rs`, `policy.rs`), and
      `seam/runner/refusals.rs`.
    - Seam wiring in `seam/kv_size.rs` (non-ring indexer K cache for
      `is_msa_layer(il)`), `seam/wshape.rs`, `seam/runner/msa.rs`,
      `seam/runner/{mod,build,layer,attention,weight_order.rs}`, and decode
      replay bypass in `seam/runner/decode/replay.rs`.
    - Config parse & refusal unit tests in
      `crates/infr-llama/src/config/config_tests/minimax_m3.rs` and synthetic
      harness in `crates/infr-llama/tests/synthetic_minimax_m3.rs`: CPU logits
      match `llama.cpp` `7b923e60af` (`f16` KV cache so dense `build_attn` and
      MSA `build_attn_msa_fa` share `F16` precision under `--flash-attn on`;
      `tests/fixtures/synthetic_minimax_m3{,_short}_llama_cpp.txt`, max |diff|
      `1.19e-6` at 1 token and `3.81e-6` at 13 tokens), analytical `f32` forward
      (`<= 3.34e-6`, plain and QKV-bias), planted ablations (MSA, QK-norm,
      shared expert, routed MoE), chunked prefill row identity, and non-CPU
      backend refusal.
  - **Landed (Vulkan):** `msa_indexer.comp` (`msa_indexer` / `msa_indexer_q16`)
    and `msa_attention.comp` in `crates/infr-vulkan/shaders/`, wired through
    `recorder/msa.rs`, `adapter/lower/msa.rs`, `adapter/lower/gated_act.rs`
    (dense `SwigluOai`), `precision_table/table.rs`, and
    `precision_tokens/{attn,sample}.snap`; lifted the `minimax-m3` Vulkan
    refusal in `crates/infr-llama/src/seam/runner/refusals.rs`. Verified with
    `seam_op_parity::indexer::msa_indexer_and_attention_parity`,
    `synthetic_minimax_m3::minimax_m3_vulkan_matches_cpu` (prefill `<= 4.38e-4`
    and 4-token session decode parity on plain and QKV-bias), and
    `INFR_PROF_OPS=1` confirming `msa_indexer_q16`, `msa_attention`,
    `qk_norm_rope_bda`, and `swiglu_oai_mul*`.
  - **Still open:** real MiniMax M3 GGUF metadata/logits verification (none in
    local cache), CPU golden, Metal `Op::MsaIndexer` / `Op::MsaAttention`
    implementations, and `infr compare` spot-check.
- **S6b — `kimi-linear` (Kimi-Linear-48B-A3B):** CPU, Vulkan, and synthetic
  parity done 2026-12-29 (`ref/llama.cpp/src/models/kimi-linear.cpp`, 558
  lines). Hybrid Kimi Delta Attention (KDA) recurrent layers interleaved with
  unroped absorbed MLA attention layers, leading dense SiLU blocks, and
  sigmoid-routed MoE + ungated shared-expert FFN (`ffn_*_shexp`). Designed
  around a reusable `Op::Kda` scan for `kimi-k3`, `kimi-k31`, and `glm5-next`.
  - **Landed (CPU + Vulkan synthetic parity):**
    - `KIMI_LINEAR` registered in `crates/infr-llama/src/arch.rs`
      (`TRANSFORMER`, `ALL`, `ffn_activation` -> `Silu`) and wired through
      `config/parse.rs`, `config/deepseek.rs`, `config/moe.rs`,
      `config/refusals.rs`, and `config/kimi_linear.rs` (`head_count_kv == 0`
      KDA vs MLA layer mapping, `kda.head_dim`, `ssm.conv_kernel`, leading
      dense + shared-expert MoE).
    - Added `Op::Kda` (`gate_lower_bound: Option<f32>`, `src_stride: u32`) in
      `infr-core` and unified `delta_rule_scan` in
      `crates/infr-cpu/src/exec/recurrent.rs` (alongside unroped `Op::Mla` when
      `theta == 0.0` in `crates/infr-cpu/src/exec/mla.rs`), with explicit
      unsupported refusals in `infr-metal` (Vulkan `Op::Kda` shaders and unroped
      `Op::Mla` landed in [Plan 61](61-gpu-shaders-for-new-models.md) S4/S8).
    - Wired `seam/kv_size.rs` (fixed recurrent K/V state on KDA layers vs
      compressed MLA row on attention layers), `seam/wshape.rs`,
      `seam/runner/{setup,scratch,deltanet,mla,layer}.rs`,
      `seam/runner/weight_order/{mod,mixers,bytes}.rs`,
      `seam/runner/refusals.rs` (allows CPU and Vulkan; refuses Metal and EP),
      and `seam/runner/decode/replay.rs`.
    - Added CPU unit tests in `crates/infr-cpu/src/exec/recurrent_tests.rs` and
      `bindings_tests.rs`, `config_tests/kimi_linear.rs`, `kv_size.rs`, and
      `crates/infr-llama/tests/synthetic_kimi_linear.rs`: CPU logits match
      `llama.cpp` `1.2.0-dev` (`7b923e60af`) across prompt lengths 1 and 7
      (`tests/fixtures/synthetic_kimi_linear{,_short}_llama_cpp.txt`, max |diff|
      `1.67e-6` and `4.05e-6`), fused `attn_qkv` matches split `attn_q`/`k`/`v`
      (`max |diff| 0.0`), chunked prefill `[7, 3, 2, 1]` vs token-by-token
      decode is bit-identical across 448 tensors, planted KDA/MLA/MoE ablations
      move logits (`>= 1.01`), and Vulkan-vs-CPU parity passes across `kd=128`
      (`f32` and fused-QKV `Q8_0`, exercising `kda_seq`, `kda_decode`, and
      `mla_sg_norope`) and `kd=16` (`f32`) prefill and decode.
  - **Still open:** real Kimi-Linear GGUF metadata/tokenizer/logits verification
    (none in local cache), CPU golden, Metal KDA & unroped MLA kernels and seam
    parity, and `infr compare` spot-check.

- **Remaining GPU/backend parity:**
  - Implement `Op::MsaIndexer`, `Op::MsaAttention`, and `Op::Kda` on Metal
    (`Op::io()` completeness and `seam_op_parity` cases for each), so `kimi-k3`
    / `kimi-k31` can reuse them directly when promoted from candidate status.
  - **Verification:** Per-op CPU/Vulkan/Metal parity tests, synthetic and
    real-model CPU logit parity vs `llama.cpp`, CPU golden, and GPU seam tests.
