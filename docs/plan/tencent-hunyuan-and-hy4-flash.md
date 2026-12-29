# Tencent Hunyuan and Hy4-Flash

Created 2026-12-26 from a read of the upstream llama.cpp tree
(`src/llama-arch.cpp`,
`src/models/{hunyuan-dense,hunyuan-moe,hunyuan-vl,hy-v3,hy-v4,hy-v4-flash,dflash2}.cpp`,
`src/llama-kv-cache-dsa.cpp`, `tools/mtmd/models/{hunyuanvl,hy-v4,siglip}.cpp`,
and the converters under `conversion/`). Metadata keys and tensor names below
are read from those files; the forward pass was read for each family, not run.
Step 0 of [adding an architecture](../models/adding-an-architecture.md) (dump a
real GGUF per family and diff it against upstream) still comes first in every
track and may refine an estimate.

## Goal

Run Tencent's Hunyuan family (`hunyuan-dense`, `hunyuan-moe`, `hy_v3`, and
`hunyuan_vl` / HunyuanOCR) and the Hy4 line (`hy_v4`, `hy_v4_flash`) on the
unified runner, CPU first and then Vulkan and Metal, with tokenizer, chat
templates and EOG verified against real files.

## What infr already has, and what is genuinely new

Infr already runs the DeepSeek line that Hy4 extends:

- absorbed MLA (`deepseek2`), per-layer lightning indexer and top-k mask
  (`deepseek32`), compressed KV tiers (`Op::CompressPool` and compressors,
  `deepseek4`), attention sinks, hyper-connections with a Sinkhorn comb
  (`Op::HyperConnectPre/Post/Mix`), hash-routed MoE with the SwiGLU clamp
  (`Op::GatedAct`, `Op::MoeFfn`), and the per-head sigmoid output gate
  (`Op::HeadGate`, from `qwen35`);
- hybrid sliding-window stacks (`Config::is_swa_layer` from `gemma` / `lfm3`
  patterns) and a SWA KV cache;
- a lazy, quantized host gather of a large `per_layer_token_embd.weight` table
  (`crates/infr-llama/src/per_layer_embd.rs`, gemma4 E2B) and the disk paging
  and mmap streaming stack;
- tokenizer rows for `hunyuan-dense` and `hy_v4` on the DeepSeek V3 split list,
  and the old `hunyuan` row on the QWEN2 regex (no real Hunyuan file has been
  checked against either);
- single-head MTP machinery for `qwen35`, currently parked
  (`docs/models/mtp.md`, `mtp_enabled()` is false).

What is genuinely new:

1. **Hunyuan text families**: post-rope Q/K RMSNorm on GQA attention
   (`hunyuan-dense`, `hunyuan-moe`, `hunyuan_vl`), pre-rope Q/K RMSNorm and a
   sigmoid router with an expert-selection bias plus fused `ffn_gate_up_exps`
   and NextN (`hy_v3`), an always-active ungated shared FFN summed with the
   routed MoE, and XD-RoPE's frequency-base scaling plus `hunyuan_vl` M-RoPE
   positions.
2. **iHC (independent Hyper-Connections)**: the Hy4 variant keeps V4's parallel
   `hc` residual streams and 2·hc pre/post mixes but has **no** comb/Sinkhorn
   term — pre is a sigmoid-weighted stream reduction and post is a per-stream
   `residual + gate·x`. The V4 hyper-connection ops need a comb-free form.
3. **Gated MLA and sinks on Hy4**: `wqkv_gate` applies an elementwise sigmoid
   gate to the decompressed attention output before `o_proj`; `attn_sinks` are
   present on every layer. The MLA weights are the absorbed form
   (`wq_a`/`q_a_norm`/`wq_b`, `wkv_a_mqa`/`kv_a_norm`/`wk_b`/`wv_b`), with
   interleaved-pair (NORM) RoPE rather than NeoX.
4. **Cross-layer DSA selection on `hy_v4`**: `attention.indexer.types` marks a
   layer `full` (owns an indexer) or `shared` (reuses the top-k selected by the
   preceding full layer). The indexer has its own `attn_q_b`/`attn_k`/ `k_norm`
   (LayerNorm with bias) and `proj` tensors, and the cache is per-token (no
   compressor).
5. **Hy4-Flash's hybrid stack and LatentMoE**: a mix of sliding-window MLA
   layers and sparse DSA MLA layers over one MLA geometry, sandwich norms
   (`post_attention_norm`, `post_ffw_norm`), and routed experts operating at
   `expert_latent_length` through `ffn_routed_down`/`ffn_routed_up` around the
   expert bank while the router and shared expert stay full width.
6. **Pooled sparse indexer (`IndexPool`)**: `hy_v4_flash`'s sparse layers cache
   a per-token packed `[value | gate]` indexer key (`2·head_size` wide) and
   attend to a top-k of **pools** of `kpool` cache cells, not individual tokens.
   Each pool is rebuilt from the cache every ubatch: a per-channel softmax over
   the pool members' gates (plus a learned `kpool_ape` bias) weights the
   members' values; the weighted sum is RMS-normed and roped at the pool's
   first-member position; the token's own pool is always kept and
   `kpool_select_tail` reserves a tail group of recent cells. This is new
   machinery over `Op::LightningIndexer` / `Op::TopkMask` (gather, pool
   reduction, pool-to-cell expansion).
7. **Engram n-gram lookup tables**: `hy_v4_flash` carries a shared quantized
   `per_layer_token_embd.weight` table of up to ~118 GiB at full size and
   per-Engram-layer projections. **Infr has no Engram implementation today** —
   `deepseek4` is the compressed MLA + HC + hash-routed-MoE model; the Engram
   n-gram heads come from `deepseek41`, which was never ported
   ([deepseek-v4-compressed](deepseek-v4-compressed.md) notes that only
   `build_attention41` was skimmed). The nearest existing pieces to reuse are
   the gemma4 E2B lazy table gather in `per_layer_embd.rs` and the weight
   pager/mmap streaming stack; hashing, validity, the fused key/value
   projection, the gate, and disk-backed row streaming are all new.
8. **MTP/DFly drafters**: `hy_v4_flash` GGUFs carry a NextN draft block
   (`blk.%d.nextn.*`) exported as an extra sparse layer; upstream loads its
   tensors but its graph throws "the MTP block is not supported yet". Upstream's
   converter drops the checkpoint's `model.dfly_layers.` and `vit.` prefixes.
   Upstream's supported draft path is the separate `dflash` arch (variant
   `DFLASH2`), a DFlash backbone with local convolutions and a candidate
   selector, driven from target hidden states with its own cache. The Hy4-Flash
   draft path therefore needs a scoped decision before code.
9. **Vision projectors**: `hy_v4_flash` (`hy_v4_flash` projector) and
   `hunyuan_vl` / HunyuanOCR (`hunyuanvl` projector) need the image-input
   pipeline from [image-input](image-input.md), which is not started, plus
   `conv2d`-style patch merging and the two position rules (M-RoPE / XD-RoPE).

Already tracked elsewhere:

- Shared compressed-attention, indexer, hyper-connection and performance work:
  [deepseek-v4-compressed](deepseek-v4-compressed.md),
  `docs/models/deepseek-v4.md`, and the backlog items `dsv4-hyperconnect-ops`,
  `dsv4-compress-pool-op`, `dsv4-attention-primitives`.
- The shared MLA + indexer family (`mistral-large4` — CPU + Vulkan landed;
  real-file checks in
  [`mistral-large4-real-file-check.md`](../backlog/mistral-large4-real-file-check.md)).
- Vision pipeline and projector table: [image-input](image-input.md).
- Tokenizer checks for `hunyuan-dense` and `hy_v4`:
  [`docs/backlog/deepseek-tokenizer-checks.md`](../backlog/deepseek-tokenizer-checks.md).
- MTP design and parked state: [`docs/models/mtp.md`](../models/mtp.md).

## Slice overview

| Track | Slice | Arch / models                                          | Upstream builder                                               | Core delta over infr today                                                                                                                                                                  |
| ----- | ----- | ------------------------------------------------------ | -------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1     | S1    | `hunyuan-dense` (0.5B/1.8B/4B/7B, Hy-MT1.5/2/3-7B)     | `src/models/hunyuan-dense.cpp` + `hunyuan-vl.cpp`              | Post-rope Q/K RMSNorm on GQA + SwiGLU; tokenizer/EOG verification (**CPU + Vulkan synthetic parity done; real GGUF & Metal open**)                                                          |
| 1     | S1    | `hunyuan-moe` (Hunyuan-A13B)                           | `src/models/hunyuan-moe.cpp`                                   | Same attention; routed MoE + ungated always-active shared FFN summed in parallel (**CPU + Vulkan synthetic parity done; real GGUF open**)                                                   |
| 1     | S2    | `hy_v3` (Hy3 / Hy-MT3 30B-A3B cohort)                  | `src/models/hy-v3.cpp`                                         | Pre-rope Q/K RMSNorm, sigmoid router + selection bias, fused gate/up experts, dense lead blocks, NextN (**CPU + Vulkan synthetic parity done; real GGUF open**)                             |
| 2     | S3    | `hy_v4` (Hy4 / Hy4-preview)                            | `src/models/hy-v4.cpp`                                         | iHC (no comb), gated MLA + sinks, NORM RoPE, optional DSA indexer with full/shared layers, shared-expert MoE + clamp (**CPU + Vulkan synthetic parity done; real GGUF & Metal open**)       |
| 2     | S4    | `hy_v4_flash` text core (Hy4-Flash / Hy4.1-Flash)      | `src/models/hy-v4-flash.cpp`                                   | Hybrid SWA + sparse MLA, sandwich norms, LatentMoE, M-RoPE/IMROPE reorder (**CPU + Vulkan synthetic parity done; real GGUF & Metal open**)                                                  |
| 2     | S5    | `hy_v4_flash` pooled sparse indexer                    | `src/models/hy-v4-flash.cpp`, `llama-kv-cache-dsa.cpp`         | `IndexPool`: packed value/gate cache, pool softmax/APE, pooled-key norm+rope, top-k over pools + own pool + tail cells (**CPU + Vulkan synthetic parity done; real GGUF & Metal open**)     |
| 2     | S6    | `hy_v4_flash` Engram n-gram lookup                     | `src/models/hy-v4-flash.cpp`                                   | Host n-gram hashing, shared giant table gather, valid mask, fused KV gate, disk-backed row streaming (**CPU + Vulkan synthetic parity done; real GGUF, large disk-paged run & Metal open**) |
| 3     | S7    | `hy_v4_flash` MTP/NextN and DFly2/DFlash2 drafter      | `src/models/hy-v4-flash.cpp`, `dflash2.cpp`                    | Draft-block tensors today; scoped decision on implementing the draft path vs refusing it like upstream                                                                                      |
| 3     | S8    | `hy_v4_flash` vision projector (`hy_v4_flash`)         | `tools/mtmd/models/hy-v4.cpp`                                  | SigLIP-style ViT + conv2d merge projector, 2D position table, M-RoPE image layout, image markers                                                                                            |
| 3     | S9    | `hunyuan_vl` text + `hunyuanvl` projector (HunyuanOCR) | `src/models/hunyuan-vl.cpp`, `tools/mtmd/models/hunyuanvl.cpp` | `hunyuan_vl` text graph + XD-RoPE alpha base scaling (**CPU + Vulkan synthetic parity done**); ViT + perceiver projector, BOI/EOI/newline layout, OCR task, real GGUF & Metal open          |

## Track 1 — Hunyuan-Dense, Hunyuan-MoE and Hy3

### S1 — `hunyuan-dense` and `hunyuan-moe`

**Upstream facts read from the tree.** `src/models/hunyuan-dense.cpp` is a thin
subclass of `llama_model_hunyuan_vl`: it reuses `hunyuan_vl`'s
`load_arch_hparams`, `load_arch_tensors` and graph, and only overrides
`get_rope_params` to pass the layer's `attn_k_norm`.
`src/models/hunyuan-moe.cpp` is a separate builder with the same attention shape
plus a MoE FFN.

- **Metadata keys** (namespaced by the arch string):
  - `{arch}.attention.layer_norm_rms_epsilon` (required).
  - Standard keys: `embedding_length`, `block_count`, `head_count`,
    `head_count_kv`, `feed_forward_length`, `context_length`, `vocab_size`,
    `rope.dimension_count`, `rope.freq_base`, and optional
    `rope.scaling.{type,factor,original_context_length}`. Hunyuan converters
    bake NTK-aware dynamic RoPE into `rope.freq_base`; verify the dumped value
    rather than re-applying alpha.
  - `hunyuan-moe` additionally: `expert_feed_forward_length` (scalar or
    per-layer array, read with `get_key_or_arr`), optional
    `expert_shared_feed_forward_length`, and the standard
    `expert_count`/`expert_used_count`.
  - `hunyuan-dense` also reads optional `rope.dimension_sections` (4 ints,
    present for VL variants) and `rope.scaling.alpha` (see S9).
- **Tensors** (per layer `i`):
  - Attention: `blk.%d.attn_norm`, `blk.%d.attn_q`, `blk.%d.attn_k`,
    `blk.%d.attn_v` (through `create_tensor_qkv`), `blk.%d.attn_output`,
    `blk.%d.attn_q_norm` `[head_dim]`, `blk.%d.attn_k_norm` `[head_dim]`.
  - FFN (`hunyuan-dense`): `blk.%d.ffn_norm`, `blk.%d.ffn_gate`,
    `blk.%d.ffn_up`, `blk.%d.ffn_down` (SwiGLU).
  - FFN (`hunyuan-moe`): `blk.%d.ffn_norm`, `blk.%d.ffn_gate_inp`,
    `blk.%d.ffn_gate_exps`, `blk.%d.ffn_up_exps`, `blk.%d.ffn_down_exps`,
    `blk.%d.ffn_gate_shexp`, `blk.%d.ffn_up_shexp`, `blk.%d.ffn_down_shexp`.
  - Global: `token_embd.weight`, `output_norm.weight`, `output.weight`
    (optional; falls back to `token_embd.weight`).
- **Math difference from `llama`/`qwen3`**: both Q and K are RMS-normed
  **after** RoPE (the only order in `hunyuan-moe.cpp`; `hunyuan-dense` inherits
  the same explicit order in `hunyuan-vl.cpp`), per head over `head_dim`. No
  biases. `hunyuan-moe` computes an always-active, ungated shared FFN
  (`ffn_*_shexp`) in parallel with the routed MoE and sums them
  (`ffn_out = moe + shared`) before the residual; it is not a gated shared
  expert like `qwen35moe`. SwiGLU (`LLM_FFN_SILU`), no SwiGLU clamp. Gating is
  softmax (`expert_gating_func` is not read by `hunyuan-moe`).
- **Work:**
  - Dump real GGUFs for at least one `hunyuan-dense` (Hunyuan-4B-Instruct or
    Hy-MT3-7B) and Hunyuan-A13B, and diff keys/tensors against upstream and
    against `qwen3`/`qwen3moe`.
  - Add `hunyuan-dense` and `hunyuan-moe` to `crates/infr-llama/src/arch.rs` and
    the `Config` parser; reuse the shared `llama`-style dense graph and
    `Op::RmsNorm` / `Op::Rope` / batched MoE ops, adding a post-rope Q/K norm
    emission and the shared-FFN parallel sum.
  - Verify the tokenizer rows: `hunyuan-dense` currently maps to the DeepSeek V3
    split list; confirm against the real vocabulary and settle the `hunyuan-moe`
    pre-tokenizer name on a dumped file (add its row if it is not one of the
    existing names). Check `tokenizer.chat_template` and the EOG sets (`eog.rs`,
    `add_chat_eos`) against the GGUF's `eos`/`eot`/ `eos_token_id`; Hunyuan chat
    templates use their own special end tokens.
- **Verification:** CPU logit parity against upstream llama.cpp on a fixed
  prompt, CPU golden (capture, read the text, then lock), strict token-identical
  GPU seam test for `hunyuan-dense` and loose top-k/cosine seam test for
  `hunyuan-moe` on Vulkan, and Metal CI parity.
- **Status (2026-12-29):** CPU and Vulkan synthetic parity done for
  `hunyuan-dense` and `hunyuan-moe` (config/tensor validation in
  `crates/infr-llama/src/config/hunyuan.rs`, post-RoPE per-head Q/K RMSNorm and
  ungated shared FFN parallel sum in `seam/runner/`, EOG marker checks in
  `eog.rs`, `synthetic_hunyuan.rs` CPU parity at prompt lengths 1 and 7 with
  post-RoPE QK-norm and shared-expert ablations and chunked/token-by-token bit
  identity, plus `synthetic_hunyuan_dense_vulkan_matches_cpu` and
  `synthetic_hunyuan_moe_vulkan_matches_cpu` on `Vulkan0` with
  `INFR_PROF_OPS=1`: `hunyuan-dense` 1-tok `7.15e-7`, 7-tok & 4-decode `1.49e-3`
  (`rel 3.39e-4`); `hunyuan-moe` `f32` `1.05e-3` (`rel 2.75e-4`) and `Q8_0`
  `3.00e-3` (`rel 6.82e-4`), exercising `rope_f16_l2norm_bda`, `rmsnorm_f16`,
  `moe_topk`, `native_idm_q8_0`, and `moe_shared_expert_add`); real-GGUF
  dumps/goldens and Metal checks (`hunyuan-dense`) remain open.

### S2 — `hy_v3` (Hy3 / Hy-MT3 30B-A3B cohort)

The user-facing `hunyuan-moe` cohort includes a 30B-A3B model whose converter
classifies it as `hy_v3` (`src/models/hy-v3.cpp`, 48-layer type switch), not
`hunyuan-moe`. Treat `hy_v3` as its own arch and confirm the real file's
`general.architecture` first.

- **Metadata keys**: `{arch}.attention.layer_norm_rms_epsilon`,
  `{arch}.expert_feed_forward_length` (per-layer array),
  `{arch}.expert_shared_feed_forward_length`, optional
  `{arch}.expert_gating_func` (defaults to sigmoid when absent),
  `{arch}.expert_weights_scale`, `{arch}.expert_weights_norm`, plus standard
  GQA/block/rope keys. `{arch}.nextn_predict_layers` selects the trunk/MTP
  split.
- **Tensors per layer**:
  - Attention: `attn_norm`, `attn_q/k/v` (from `create_tensor_qkv`),
    `attn_output`, `attn_q_norm`, `attn_k_norm`.
  - Dense lead blocks (`ffn_gate_inp` absent): `ffn_norm`, `ffn_gate`, `ffn_up`,
    `ffn_down`.
  - MoE blocks: `ffn_norm`, `ffn_gate_inp`, `ffn_exp_probs_b`
    (`blk.%d.exp_probs_b`, selection bias), `ffn_down_exps`, the fused
    `ffn_gate_up_exps` (`blk.%d.ffn_gate_up_exps`), and
    `ffn_gate_shexp`/`ffn_up_shexp`/`ffn_down_shexp`.
  - NextN blocks (indices past the trunk): a full decoder block plus
    `nextn.eh_proj`, `nextn.enorm`, `nextn.hnorm`, optional
    `nextn.embed_tokens`, `nextn.shared_head_head`, `nextn.shared_head_norm`.
- **Math differences**: Q and K are RMS-normed **before** RoPE here (the
  opposite order of `hunyuan-moe`); the router is sigmoid with an expert
  selection bias (`exp_probs_b`), experts remain unnormalised or normalised per
  `expert_weights_norm`, shared expert is ungated and summed in parallel;
  leading dense FFN layers use `ffn_up`/`ffn_gate`/`ffn_down`. The NextN block
  mirrors vLLM's `HYV3MultiTokenPredictorLayer`: `embed` → separate
  `enorm`/`hnorm` → `eh_proj` → one full decoder layer → shared-head norm → LM
  head, with `h_nextn` taken post-`output_norm` of the target for chaining.
- **Work:**
  - Dump a real `hy_v3` file and confirm the arch string and tokenizer pre name;
    verify chat template/EOG.
  - Register `hy_v3` in `arch.rs` / `config/parse.rs`; reuse `hunyuan-moe`'s
    shared-expert MoE path and the existing sigmoid router + bias path from
    `deepseek2`/`deepseek32` and add the fused gate/up expert loader
    (`Op::MoeFfn` already handles fused gate/up for `qwen3moe`/`deepseek2`
    shapes).
  - Land trunk generation first. The NextN/MTP block is loaded but skipped
    (upstream splits trunk and head; infr's MTP is parked) — refuse a
    `n_layer_nextn > 0` run with `INFR_MTP=1` unless/until S7 unparkes the
    driver; single-token logits must be identical to upstream's trunk.
- **Status (2026-12-29):** CPU trunk execution + Vulkan synthetic parity landed
  (`hy_v3.rs` config/tensor parser, `Op::QkNormRope`, leading dense blocks,
  sigmoid MoE + `exp_probs_b` bias, fused `ffn_gate_up_exps` and split expert
  banks, ungated shared expert, NextN block skip; synthetic CPU logits match
  `llama.cpp` within `2.4e-6` and chunked prefill matches token-by-token
  bit-for-bit; `synthetic_hy_v3_vulkan_matches_cpu` passes on `Vulkan0` with
  `INFR_PROF_OPS=1` across `f32-fused` (`8.45e-4`, `rel 1.90e-4`), `f32-split`
  (`8.45e-4`, `rel 1.90e-4`), and `Q8_0-fused` (`2.96e-3`, `rel 6.63e-4`),
  exercising `qk_norm_rope`, `qk_norm_rope_bda`, `moe_topk`, `native_idm_q8_0`,
  `moe_shared_expert_add`, and decode replay). Real `hy_v3` GGUF dump,
  tokenizer/EOG verification, CPU golden, and real-file GPU seam remain open.
- **Verification:** CPU logit parity vs upstream (synthetic done, real GGUF
  open), CPU golden (open), synthetic GPU parity on Vulkan (done; real-file
  open).

## Track 2 — Hy4 and Hy4-Flash text core

### S3 — `hy_v4` (Hy4 / Hy4-preview)

**Upstream `src/models/hy-v4.cpp`.**

- **Metadata keys** (required unless noted):
  - `{arch}.attention.layer_norm_rms_epsilon`,
    `{arch}.leading_dense_block_count` (optional, default 0),
    `{arch}.attention.q_lora_rank`, `{arch}.attention.kv_lora_rank`,
    `{arch}.attention.key_length_mla`, `{arch}.attention.value_length_mla`,
    `{arch}.expert_feed_forward_length` (scalar or array),
    `{arch}.expert_shared_count`, optional `{arch}.expert_weights_scale`,
    `{arch}.expert_weights_norm`, `{arch}.expert_gating_func`,
    `{arch}.swiglu_clamp_exp` (per-layer array, routed experts only),
    `{arch}.hyper_connection.count`, `{arch}.hyper_connection.epsilon`,
    `{arch}.hyper_connection.magnitude`.
  - Optional DSA: `{arch}.attention.indexer.head_count`,
    `{arch}.attention.indexer.key_length`, `{arch}.attention.indexer.top_k`,
    `{arch}.attention.indexer.types` (per-layer array or scalar; `full` vs
    `shared`). `top_k == 0` / absent means no indexer (all-full attention
    checkpoints). Layer 0 must be `full`.
  - RoPE: standard `rope.dimension_count` / `rope.freq_base` etc. RoPE type is
    **NORM** (consecutive pairs), not NeoX; weights are exported without the
    NeoX permute.
- **Tensors**:
  - Global: `token_embd`, `output_norm`, `output`, and iHC head `output_hc_fn`
    `[hc·n_embd, hc]`, `output_hc_base` `[hc]`, `output_hc_scale` `[1]`
    (`LLM_TENSOR_HC_HEAD_*`).
  - Per layer: `blk.%d.attn_norm`, `blk.%d.attn_sinks` `[n_head]`,
    `blk.%d.attn_q_a` `[n_embd, q_lora_rank]` (+ `attn_q_a_norm`),
    `blk.%d.attn_q_b` `[q_lora_rank, n_head·head_k_mla]`, `blk.%d.attn_kv_a_mqa`
    `[n_embd, kv_lora_rank + rope_dim]` (+ `attn_kv_a_norm` `[kv_lora_rank]`),
    `blk.%d.attn_k_b` `[head_k_mla - rope_dim, kv_lora_rank, n_head]`,
    `blk.%d.attn_v_b` `[kv_lora_rank, head_v_mla, n_head]`,
    `blk.%d.attn_output`, `blk.%d.attn_gate` `[n_embd, n_head·head_v_mla]`.
  - iHC per layer: `blk.%d.hc_attn_fn`, `hc_attn_base`, `hc_attn_scale`,
    `hc_ffn_fn`, `hc_ffn_base`, `hc_ffn_scale` (2·hc coefficients: pre + post,
    no comb).
  - Dense lead layers (if `i < leading_dense_block_count`): `ffn_gate`,
    `ffn_up`, `ffn_down` plus `blk.%d.ffn_norm`.
  - MoE layers: `blk.%d.ffn_norm`, `ffn_gate_inp`, optional `ffn_exp_probs_b`,
    `ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` at full width, and
    `ffn_gate_shexp`/`ffn_up_shexp`/`ffn_down_shexp` with width
    `n_ff_exp · n_expert_shared`.
  - Full indexer layers (`attention.indexer.types[i] == full`):
    `blk.%d.indexer.attn_q_b` `[q_lora_rank, n_indexer_head·indexer_head_size]`,
    `blk.%d.indexer.attn_k` `[n_embd, indexer_head_size]`,
    `blk.%d.indexer.k_norm` weight and bias (LayerNorm, mean-centred) of
    `[indexer_head_size]`, `blk.%d.indexer.proj` `[n_embd, n_indexer_head]`.
    Shared layers carry no indexer tensors and reuse the last full layer's
    top-k.
- **Math**:
  - **iHC**: flatten `[n_embd, hc, nt]` to `[hc·n_embd, nt]`, RMSNorm with
    `f_norm_rms_eps`, linear `hc_*_fn` → `2·hc` mixes; pre =
    `sigmoid(mix[:hc]·scale_pre + base_pre) + eps`; stream-reduce
    `sum_h x[h, :] · pre[h, :]` in f32; post =
    `magnitude·sigmoid(mix[hc:]·scale_post + base_post) + eps`; post write
    `residual[h] + post[h]·x` per stream, cast back to the residual dtype. The
    head reduces the final streams the same way with `output_hc_*`, before
    `output_norm`. There is no comb matrix, so the V4 hyper-connection op needs
    a comb-free mode (or an iHC op) on all three backends.
  - **Gated MLA**: q/kv projections and norms are V3.2-style absorbed MLA;
    q_nope is absorbed through `wk_b` into the compressed space, concat with
    q_pe; `attn` runs with sinks and `wv_b`; apply
    `gate = sigmoid(wqkv_gate · cur)` elementwise to `attn` before `wo`.
    `kq_scale = 1/sqrt(key_length_mla)`.
  - **DSA indexer (optional)**: q from the q-LoRA residual `qr`,
    `indexer.attn_q_b` → reshape to `[indexer_head_size, n_indexer_head, nt]`,
    rotate only the trailing `rope_dim` of each head; k from `cur` through
    `indexer.attn_k`, LayerNorm (weight+bias), reshape
    `[indexer_head_size, 1, nt]`, rotate the same trailing `rope_dim`; weights
    from `indexer.proj` on `cur`, scaled by
    `1/sqrt(indexer_head_size·n_indexer_head)`; top-k keys via the existing
    lightning indexer + mask. The indexer cache is per-token (no compressor);
    shared layers reuse the previous full layer's `last_top_k`.
  - **MoE**: shared expert always summed; routed experts use softmax/sigmoid per
    `expert_gating_func` with the V4 `swiglu_clamp_exp` clamp (routed only;
    dense/shared not clamped).
- **Work:**
  - Dump a real `hy_v4` GGUF (Hy4-preview) and diff keys/tensors.
  - Register `hy_v4`; extend the hyper-connection ops (or add an iHC variant)
    for comb-free pre/post with the flattened RMSNorm; add the gated MLA output
    gate (reuse `Op::HeadGate` if its semantics match — per-head elementwise
    sigmoid gate over the decompressed attention output; verify the exact
    squeeze/expand dimensions before reusing).
  - Reuse the `deepseek32`/`deepseek4` lightning indexer + top-k mask path, but
    wire the hy_v4 indexer tensors (`attn_q_b`, `attn_k`, LayerNorm `k_norm`
    weight+bias) and the full/shared `types` rule (shared layers skip their own
    indexer and reuse the last full layer's selection). Confirm the indexer key
    cache row width and key head count (MQA, one key head).
  - Use NORM rope (interleaved pairs) end-to-end; the long-context rope
    magnitude is plain `1/sqrt(head_dim)` — no DeepSeek mscale.
- **Status (2026-12-29):** CPU + Vulkan synthetic parity landed
  (`config/hy_v4.rs` config/tensor parser, `Op::HyperConnectMixIndep` and
  `Op::HyperConnectPostIndep`, `Op::Mla { sinks }`, elementwise `attn_gate` via
  `Op::GatedAct { act: Activation::Sigmoid }`, NORM-RoPE absorbed MLA + trailing
  NORM-RoPE DSA indexer with LayerNorm `k_norm` and `full`/`shared` top-k mask
  reuse, leading dense blocks + shared-expert MoE with pre-SiLU
  `swiglu_clamp_exp`, and explicit Metal/EP load refusals; Vulkan shaders landed
  in [gpu-shaders-for-new-models](gpu-shaders-for-new-models.md) S4/S5/S6;
  `synthetic_hy_v4.rs` verifies CPU logits match `llama-debug` within `2.4e-6`
  on DSA (lengths 1 and 7) and no-DSA (length 7) fixtures, chunked prefill
  bit-identity, planted ablations, Metal/EP refusal, and Vulkan-vs-CPU parity
  across DSA (`f32` and `Q8_0`) and no-DSA (`f32`) prefill and decode, with
  `INFR_PROF_OPS=1` confirming `mla_sg_bias_sinks`, `mla_sg_sinks`,
  `hyper_mix_indep`, `hyper_post_indep`, and `lightning_indexer_mask`). Real
  `hy_v4` GGUF dump, tokenizer/EOG verification, CPU golden, and Metal CI parity
  remain open.
- **Verification:** CPU logit parity vs upstream on a synthetic/reduced fixture
  and a real Hy4 file (disk-streamed CPU run if the file does not fit VRAM), CPU
  golden, GPU seam parity on Vulkan and Metal. DSA and no-DSA checkpoints both
  exercised (indexer present vs absent).

### S4 — `hy_v4_flash` text core (attention, norms, LatentMoE)

**Upstream `src/models/hy-v4-flash.cpp`.** Builds on S3; this slice covers
everything except the pooled indexer (S5) and Engram (S6).

- **Metadata keys** in addition to S3:
  - `{arch}.attention.sliding_window`, `{arch}.attention.sliding_window_pattern`
    (per-layer array of bools read as a pattern; standard SWA type),
    `{arch}.rope.freq_base_swa` (and optional
    `{arch}.rope.dimension_count_swa`), optional
    `{arch}.rope.dimension_sections` (4 ints, VL M-RoPE; sum check
    `2·sum(sections) == n_rot`), optional `{arch}.attention.key_length_mla_swa`
    / `value_length_mla_swa` (must equal the full MLA geometry when present).
  - `{arch}.attention.indexer.{top_k,head_count,key_length,kpool,kpool_select_tail,types}`
    (required when any layer owns an indexer; `top_k` must be a multiple of
    `kpool`, `kpool >= 2`; `kpool_select_tail` requires `top_k / kpool >= 2`; an
    SWA layer cannot own an indexer; layer 0 must be full;
    `indexer.key_length > rope.dim`).
  - `{arch}.expert_latent_length` (`n_expert_latent`; 0/absent means full width)
    and the `ple.*` / `engram.*` keys (S6).
  - Layer types come from `attention.sliding_window_pattern`; the arch requires
    at least one SWA layer and at least one indexer-owning layer, and every
    layer must have `head_count_kv == 1` (MLA as MQA).
- **Tensors**:
  - Same global and iHC tensors as `hy_v4` (`output_hc_fn/base/scale`,
    `blk.%d.hc_attn_fn/base/scale`, `hc_ffn_fn/base/scale`).
  - Per-layer attention: same MLA and `attn_sinks`/`attn_gate` tensors as
    `hy_v4`, plus sandwich norm `blk.%d.post_attention_norm` after `wo` and
    `blk.%d.post_ffw_norm` after the FFN (both `[n_embd]` RMSNorm).
  - Per-layer FFN: dense lead layers as before; MoE layers add (when
    `expert_latent_length > 0`) `blk.%d.ffn_routed_down`
    `[n_embd, n_embd_latent]` and `blk.%d.ffn_routed_up`
    `[n_embd_latent, n_embd]`, with expert bank `ffn_gate_exps`/
    `ffn_up_exps`/`ffn_down_exps` shaped
    `[... , n_embd_latent, n_ff_exp, n_expert]` (gate/up take latent width, down
    returns latent width); router `ffn_gate_inp` stays full width, shared expert
    `ffn_*_shexp` stays full width.
  - Sparse-indexer layers use the pooled indexer tensors in S5.
- **Math**:
  - **Hybrid stack**: SWA layers use their own SWA KV cache and plain attention
    with `head_count(il)` heads (more heads than the sparse layers, same MLA
    geometry); sparse layers use the DSA cache with a selected key set (S5).
    Both types keep `attn_sinks` and the gated output.
  - **LatentMoE**: compute router logits on the full-width `cur`; project
    `routed_in = ffn_routed_down · cur` `[n_latent, nt]`; run the expert MoE on
    `routed_in` with the router logits (no router matrix inside the MoE call);
    project the result back with `ffn_routed_up`; add the shared expert built
    from full-width `cur`; no clamp on dense/shared (`swiglu_clamp_exp` applies
    only to routed experts).
  - **RoPE**: text-only runs NORM; with `rope_sections` (VL) the layer's rope
    weights keep interleaved pairs but the graph reorders them to NeoX halves
    before M-RoPE/IMROPE (both Q/K and pooled indexer keys), and the 4th
    position is a copy of the temporal position (`hy_v4_flash_pos`). Text-only
    output must stay identical when no sections are set.
  - Sandwich norms: `out = post_attention_norm(wo · gated_attn)`; after the FFN
    `out = post_ffw_norm(ffn_out)`; both enter the iHC post write.
- **Work:**
  - Dump a real `hy_v4_flash` GGUF if one is available; otherwise build a
    synthetic fixture mirroring the keys (`leading_dense_block_count`, SWA
    pattern, indexer types, latent length, even/odd layer counts).
  - Register `hy_v4_flash`; reuse `Config::is_swa_layer` with the array pattern;
    wire the SWA + DSA hybrid KV caches (a two-child hybrid cache, as in
    upstream's `llama-kv-cache-dsa-iswa`); add sandwich norms, LatentMoE
    emission around the existing MoE op, and the GRoPE/IMROPE reorder.
- **Verification:** CPU logit parity vs upstream, CPU golden, strict/loose GPU
  seam parity on Vulkan and Metal, and a depth sweep including a VL-shaped
  synthetic prompt once S8 lands. Confirm text-only identity with and without
  `rope_sections` (a test, not a comment).
- **Status (2026-12-29):** CPU + Vulkan synthetic parity landed
  (`config/hy_v4_flash.rs` config/tensor parser, hybrid SWA + sparse MLA caches
  with per-layer `head_count`, `rope.freq_base_swa`, sandwich norms
  `post_attention_norm`/`post_ffw_norm`, LatentMoE `ffn_routed_down`/`up` with
  full-width `router_x` in `Op::MoeFfn`, `rope.dimension_sections` validation
  and text-only identity check, and explicit Metal/EP backend refusals; Vulkan
  refusal lifted in [gpu-shaders-for-new-models](gpu-shaders-for-new-models.md)
  S4/S5/S7/S9b; `synthetic_hy_v4_flash.rs` verifies CPU logits match
  `llama-debug` within `2.62e-6` with IMROPE sections and `0.0` text-only vs
  IMROPE delta, chunked prefill bit-identity, planted SWA / sandwich-norm /
  LatentMoE ablations, Metal/EP refusals, and Vulkan-vs-CPU parity on `Vulkan0`
  across short (`2.25e-6`), tail (`2.38e-6` prefill, `2.55e-4` prefill+decode),
  non-tail (`2.26e-6` prefill, `2.38e-6` prefill+decode), IMROPE (`2.38e-6`
  prefill, `2.55e-4` prefill+decode), and `Q8_0` (`7.02e-5` prefill+decode, rel
  `1.12e-5`)). Real GGUF verification, NextN skipping check, Metal backend, and
  VL multimodal positions (S8) remain open.

### S5 — `hy_v4_flash` pooled sparse indexer (`IndexPool`)

**Upstream `src/models/hy-v4-flash.cpp` (`build_pool_select`, `build_inp_pool`,
`llm_graph_input_pool`) and `src/llama-kv-cache-dsa.cpp` (`set_input_kpool`).**

- **Cache layout**: each sparse-indexer layer's DSA key cache stores **one
  packed row of `2·indexer_head_size` per token**: the value projection
  `indexer_compressor_value · indexer_k` and the gate projection
  `indexer_compressor_gate · indexer_k` (both linear in the normalized
  `indexer.attn_k` output). The cache is rebuilt/evaluated per ubatch from these
  cells.
- **Tensors**: sparse layers carry:
  - `blk.%d.indexer.attn_k` `[n_embd, n_idx]` (token key projection, shared with
    the non-pooled path),
  - `blk.%d.indexer.k_norm` `[n_idx]` (RMSNorm, weight only),
  - `blk.%d.indexer.attn_q_b` `[q_lora_rank, n_idx·n_indexer_head]`,
  - `blk.%d.indexer.proj` `[n_embd, n_indexer_head]`,
  - `blk.%d.indexer_compressor_value` `[n_idx, n_idx]` (`indexer.kpool_value`),
  - `blk.%d.indexer_compressor_gate` `[n_idx, n_idx]` (`indexer.kpool_gate`),
  - `blk.%d.indexer_compressor_ape` `[n_idx, kpool]` (`indexer.kpool_ape`),
  - `blk.%d.indexer_compressor_norm` `[n_idx]` (RMSNorm on the pooled row). (The
    upstream tensor table maps `LLM_TENSOR_INDEXER_KPOOL_VALUE` to the
    `blk.%d.indexer_compressor_value` string; `kpool_gate`/`kpool_ape` share the
    compressor names in the same map. Verify the exact string set on a dumped
    file before hard-coding.)
- **Math (per ubatch, per sparse layer):**
  - Query `iq = attn_q_b · qr`, reshape `[n_idx, n_idx_head, nt]`, apply the
    layer rope to the **trailing `n_rot`** of each head (front `n_idx - n_rot`
    left unrotated), using the same base/type as the layer's attention.
  - Key `ik = attn_k · cur`, RMSNorm `k_norm`, then both projections:
    `iv = kpool_value · ik`, `ig = kpool_gate · ik`; write packed
    `concat(iv, ig)` through the layer's DSA cache at the current positions.
  - Pool construction from the cache: `n_pool = n_kv/kpool + n_seq_max` (every
    aligned `kpool` block plus one misaligned pool per sequence);
    `pool_idxs [kpool, n_pool]`, `pool_pos [n_pool·n_pos_per_embd]`,
    `pool_mask [n_pool, nt]`, `tail_idxs [kpool, nt]` are host-side inputs.
    Gather the `kpool` member rows of every pool, add `kpool_ape` to the gate
    logits per member/channel, softmax over the `kpool` axis **per channel**,
    weight the values, sum members → pooled row `[n_idx, n_pool]`. RMSNorm
    `indexer_compressor_norm`, then rope the pooled key at the pool's
    first-member position (`pool_pos`).
  - Select: score query vs pooled key with the existing lightning indexer
    (weights `indexer.proj · cur` scaled by `1/sqrt(n_idx·n_indexer_head)`),
    top-k over **pools**:
    `n_top_pool = min(n_pool, top_k/kpool - (select_tail ? 1 : 0))` history
    pools; the token's own pool is always retained (not scored); when
    `kpool_select_tail` is on, the tail `kpool` cells are appended. Expand picks
    to member cells (`kpool` cells per picked pool) plus tail cells and mask
    with the usual causal/sequence mask (`TopkMask`-like) so attention sees at
    most `top_k` cells (history pools + tail + own pool).
  - Attention then runs over the MLA cache (`kv_lora_rank` K/V rows) with the
    selected cell mask, sinks and `wv_b`, followed by the gated output gate and
    sandwich norm.
- **New ops / work:**
  - Extend or add CPU/Vulkan/Metal ops for: the packed value/gate cache row
    write (can reuse `Op::WriteKv` with a wider row), pool gather + per-channel
    masked softmax + weighted sum (a single `Op::IndexPool` or a small op chain
    — prefer one fused op on the hot path if it maps cleanly across all three
    backends), pool-selection top-k mask expansion to cells (extends
    `TopkMask`), and host-side pool table construction in the session/runner
    (mirror `set_input_kpool`).
  - The cache length and masks must be exercised across prefill and decode:
    partial pools at the ubatch boundary, multi-sequence misaligned pools,
    `select_tail` on/off, and `top_k`/`kpool` ratio validation refusals.
- **Verification:** unit tests for pool assembly (including misaligned sequences
  and partial pools), CPU logit parity against upstream on a synthetic fixture
  with the pooled indexer, CPU golden, Vulkan/Metal seam parity, and a
  `INFR_PROF_OPS=1` dispatch check that the pool ops run per sparse layer.
- **Status (2026-12-29):** CPU + Vulkan synthetic parity landed
  (`Op::IndexPool` + `Op::IndexPoolSelect` in `infr-core` / `infr-cpu` /
  `infr-vulkan` with explicit Metal/EP refusals, packed `[value | gate]`
  `2 * indexer_head_size` DSA key cache in `kv_size.rs`, per-ubatch host-built
  `pool_idxs` / `pool_pos` (trailing unused pool slot kept on the `kpool` stride
  for Vulkan uniform-step `Op::Rope`) / `pool_mask` / `tail_idxs` inputs in
  `HyV4FlashKpool`, weight-only `indexer.k_norm` RMSNorm, trailing-RoPE pooled
  keys, `Op::LightningIndexer` scoring over pools, and `kpool_select_tail` cell
  expansion; `synthetic_hy_v4_flash.rs` verifies CPU logits match `llama-debug`
  within `5.01e-6` at length 1 and `2.38e-6` at length 11, chunked prefill
  bit-identity, planted `IndexPool` ablation, and Vulkan-vs-CPU parity with
  `INFR_PROF_OPS=1` confirming `index_pool`, `index_pool_select_tail`, and
  `index_pool_select`). Note: `infr` supports `kpool_select_tail = false`
  cleanly on both CPU and Vulkan, whereas upstream `llama.cpp` currently aborts
  at `ggml_backend_tensor_set` because `tail_idxs` is allocated as an unused
  graph input. Real GGUF verification, multi-sequence pools, and Metal kernels
  remain open.

### S6 — `hy_v4_flash` Engram n-gram lookup tables

**Upstream `src/models/hy-v4-flash.cpp` (`engram_hash`, `engram_index`,
`build_engram`, `llm_graph_input_hy_v4_flash`, `load_arch_tensors`).** Infr has
no `deepseek41`/Engram port; this slice builds it.

- **Metadata keys**:
  - `{arch}.ple.layers` (1-based layer ids, sorted; one Engram module per listed
    layer),
  - `{arch}.ple.ngram_size` (`n_gram`, >= 2),
  - `{arch}.ple.heads_per_ngram` (`h_per`, >= 1),
  - `{arch}.embedding_length_per_layer_input` (`ple_head_dim`),
  - `{arch}.ple.layer_multipliers` flat `[module][order]`, uint64, odd
    multipliers (length `n_modules·n_gram`),
  - `{arch}.ple.head_offsets` and `{arch}.ple.head_vocab_sizes` flat
    `[module][column]` where `column = (order-1)·h_per + head` and
    `n_cols = (n_gram-1)·h_per` (length `n_modules·n_cols`; primes >= 2,
    offset + prime < 2^31),
  - `{arch}.engram.pad_token_id` (index into `engram.token_map`),
  - `{arch}.engram.token_map` (`uint32[n_vocab]`, token id → compressed id; pad
    id refers to a mapped value).
  - `expert_latent_length` (S4) is independent and not part of Engram.
- **Tensors**:
  - Shared table `per_layer_token_embd.weight`, shape `[ple_head_dim, n_rows]`
    where `n_rows = max_{module,column}(offset + prime)`; the table is shared by
    every Engram layer and can be ~118 GiB at full size (upstream marks it
    `TENSOR_READ_LAZY`; only rows the ubatch hashes to are faulted in).
  - Per Engram layer `i`: `blk.%d.engram_kv`
    `[ple_n_heads·ple_head_dim, n_embd·(hc+1)]` (fused projections of all
    looked-up columns to `hc` keys + one value), `blk.%d.engram_kv_b`
    `[n_embd, hc+1]`, `blk.%d.engram_gate` `[n_embd, hc]`,
    `blk.%d.engram_lookup_norm` `[ple_head_dim, ple_n_heads]`,
    `blk.%d.engram_pre_gamma` `[n_embd]`, `blk.%d.engram_hc_scale`
    `[n_embd, hc]`.
- **Hash (host-side, n-gram history from the sequence cache):**
  - For each token position `i`: history comes from the sequence's prior tokens
    (`mctx->get_prev_tokens`, shared sequences resolve to their first sequence's
    history); positions `< 0` and embedding/image rows are invalid; a token id
    outside `engram.token_map` is dead;
  - per order `s = 0..n_gram-1`, `toks[0]` is the current token mapped id,
    `toks[s]` the `s`-th previous mapped id (dead or missing history → `pad`
    entry from `token_map[pad_token_id]`);
  - rolling hash: `rolling = toks[0]·mult[0]`; for `o = 1..n_gram-1`,
    `rolling ^= toks[o]·mult[o]`, then for each head `h` of that order,
    `col = (o-1)·h_per + h`, row id
    `id(module, col, token) = rolling % prime[col] + offset[col]`;
  - `valid(module, col, token) = 0` if the token is dead (embedding or outside
    the map; short history is padded, not invalid), else `1`, for every column.
- **Math (per Engram layer, applied to the iHC input streams):**
  - Gather rows `rows[ple_head_dim, n_cols, nt]` from
    `per_layer_token_embd.weight` by `id`, batched across all modules before the
    first gather for one readahead;
  - RMSNorm rows with **fp32 machine epsilon `1.1920929e-07`** (upstream uses
    `HY_V4_FLASH_ENGRAM_EPS`, not the model's `rms_norm_eps` and not a 1e-5
    LayerNorm epsilon), multiply by `engram_lookup_norm` per head, multiply by
    `valid`, reshape to `[ple_head_dim·n_cols, nt]`;
  - `kv = engram_kv · r + engram_kv_b` reshaped `[n_embd, hc+1, nt]`; split keys
    `[n_embd, hc, nt]` and one value `[n_embd, 1, nt]`;
  - `dot = sum_rows((RMSNorm(x, eps=1e-7) · RMSNorm(key[stream], eps=1e-7)) · engram_gate) / sqrt(n_embd)`;
    `gate = sigmoid(sign(dot) · sqrt(max(|dot|, 1e-6)))` with `sign(0) = +1`;
  - `signal = RMSNorm(value, eps=1e-7) · engram_pre_gamma`;
    `scale = repeat(gate across n_embd) + engram_hc_scale` (per-stream,
    per-channel additive offset); `delta = repeat(signal across hc) · scale`;
  - if no column is valid for a token (`step(sum(valid over cols)) == 0`), the
    whole `delta` for that token is zeroed (the gate still reaches the value
    path otherwise); add `delta` to the `hc` input streams **before** the
    attention iHC pre-mix (Engram runs before the attention block's `hc_pre`).
- **Storage and backends:**
  - Reuse/extend `per_layer_embd.rs`'s lazy host gather, but Engram is
    multi-module, hashed, and far larger: add a row reader over the mmap with
    batched readahead across all valid rows of the ubatch (upstream calls
    `llama_prefetch_rows`), and wire the disk-backed pager (`hostpager` /
    `blockio`) so a table larger than RAM streams rows per ubatch. Quantized
    rows are dequantized to f32 in the gather; only the gathered rows become
    graph inputs (uploaded as a fixed `[ple_head_dim, n_cols, nt]` input tensor
    on GPU backends, or computed on the host into that input).
  - The host hash (`ids`, `valid`) is an input like upstream's
    `llm_graph_input_hy_v4_flash`, recomputed per ubatch; keep it out of the GPU
    graph except for the `values` path ops (RMSNorm, multiply, matmul, gate,
    delta, add), which are ordinary ops on all three backends.
  - Add bounds checks matching upstream: primes >= 2, offsets/primes in int32
    range, `n_cols != 0`, `ple_head_dim != 0`, array lengths consistent, layer
    ids in range and strictly increasing, `engram_pad_id < token_map.len()`.
- **Verification:** unit tests for the hash (token map/pad/dead, history across
  ubatch boundaries, multi-sequence history), synthetic parity against upstream
  with a tiny table (including dead/pad tokens and multi-layer modules), CPU
  logit parity and golden on a real `hy_v4_flash` file if its table fits disk, a
  disk-streamed run at a reduced table, and GPU seam parity on Vulkan and Metal
  with the gathered-row input.
- **Status (2026-12-29):** CPU + Vulkan synthetic parity landed
  (`hy_v4_flash_engram_rows` non-cascading dead-predecessor hash and dead-row
  zeroing in `seam.rs`, shared `per_layer_token_embd.weight` gather plus
  `engram_lookup_norm`, `engram_kv_b`, `engram_pre_gamma`, and
  `Op::PleGate { hc_scale, valid, copysign: true }` with
  `HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-7`; `synthetic_hy_v4_flash.rs` verifies
  CPU logits with Engram and dead token `13` match `llama-debug` within
  `2.38e-6`, planted Engram and dead-token-mask ablations, and Vulkan-vs-CPU
  prefill + decode parity including dead token `13` with `INFR_PROF_OPS=1`
  confirming `ple_gate`). Real-file disk streaming at full ~118 GiB scale and
  Metal parity remain open.

## Track 3 — Hy4-Flash ecosystem and multimodal

### S7 — `hy_v4_flash` MTP/NextN and DFly2/DFlash2 drafter

**Upstream state read from the tree.** In `src/models/hy-v4-flash.cpp` the NextN
block's tensors are loaded
(`blk.%d.nextn.{enorm,hnorm,eh_proj, shared_head_norm}` plus a full sparse-layer
block, without iHC), are marked `TENSOR_SKIP | TENSOR_NOT_REQUIRED` in the trunk
load, and the MTP graph is rejected outright:
`throw std::runtime_error("hy_v4_flash: the MTP block is not supported yet")`.
The Hy4-Flash converter exports the checkpoint's MTP draft block as one extra
sparse layer past `block_count`; it drops `model.dfly_layers.` and `vit.`
prefixes ("The vision tower and the dfly draft layers are not converted"). The
supported speculative path for this architecture in upstream is the separate
`dflash` arch with the `DFLASH2` variant (`DFlash2DraftModel`): a DFlash
backbone with local convolutions (`blk.%d.attn_conv_base`,
`blk.%d.attn_conv_proj`, `blk.%d.ffn_conv_base`, `blk.%d.ffn_conv_proj`,
`blk.%d.ctx_mix`, `blk.%d.ctx_norm`, `blk.%d.attn_k_ctx`, `blk.%d.attn_v_ctx`,
`blk.%d.attn_k_ctx_norm`) and a candidate selector (`selector_predecessor`,
`selector_successor`, `selector_hidden`; keys `dflash.block_size`,
`conv_kernel_size`, `conv_group_size`, `selector_rank`, `selector_top_k`,
`selector_softcap_after_correction`, `has_markov_context`), driven by target
hidden features (`h_nextn`) and its own KV cache — it does not reuse the
target's KV/sparse cells.

**Work (scoped in this order):**

- First, match upstream trunk parity: load the Hy4-Flash GGUF's extra sparse
  block's tensors as skipped/optional so a file with `nextn_predict_layers > 0`
  loads and its trunk logits are identical to a header-only export. Refuse draft
  use by name rather than silently ignoring it.
- Decide with the owner whether to implement a real draft path, and from which
  oracle:
  1. **Hy4-Flash in-file NextN block**: build a single-block draft layer (sparse
     MLA + pooled indexer, no iHC) conditioned on the target's
     post-`output_norm` `h_nextn` and the next-token embedding
     (`eh_proj`/`enorm`/`hnorm`, `shared_head_norm`), with its own DSA KV cache;
     reuse infr's parked single-head MTP driver (`crates/infr-llama/src/mtp/`)
     and its verify/ accept path once unparked. Upstream has no oracle for the
     MTP graph, so parity must be against the reference/training implementation
     (or a synthetic spec test with a second full layer); do not report parity
     against upstream's throwing graph.
  2. **DFly2/DFly2.1**: the checkpoint's `model.dfly_layers.` are not exported
     by upstream's converter. Supporting them requires extending the converter
     (outside this repo), defining the draft graph and selector semantic from
     the published DFly2/DFly2.1 reference, and a released draft GGUF or
     checkpoint to test. Until those exist, record the gap in the backlog rather
     than guessing.
  3. **Upstream DFlash2 drafter**: a separate `dflash`-arch model, with conv +
     selector tensors and `dflash.*` keys, targeting `h_nextn` features. This is
     a self-contained arch, independent of the Hy4-Flash text graph, and can
     land once a DFlash2 draft GGUF and its target model are available for
     parity.
- Reuse check: infr's MTP is currently disabled (`mtp_enabled()` false);
  unparking it or building a drafter-only path is a prerequisite decision, not
  part of trunk support.
- **Verification:** trunk logits equal with and without the NextN block (a
  test); a draft-forward CPU parity test against the reference implementation if
  one is available, otherwise a synthetic draft/verify acceptance test that
  asserts the committed tokens equal the target-only greedy output; GPU seam
  parity for the draft layer only if the driver is enabled.

### S8 — `hy_v4_flash` vision projector (SigLIP-style ViT + `hy_v4_flash`)

Depends on [image-input](image-input.md) (image pipeline, ViT builder, dynamic
resize, splice/serve) and the text model from S4/S5.

- **Upstream encoder/projector** (`tools/mtmd/models/hy-v4.cpp`, projector type
  `hy_v4_flash`):
  - Generic SigLIP-style ViT via `build_vit`: LayerNorm (`NORM_TYPE_NORMAL`),
    GELU-tanh FFN (`ffn_op = FFN_GELU`), learned 2D position embeddings
    `[n_embd, ph·pw]` supplied as an F32 host-filled input named
    `hunyuanvl_pos_embd` (identical mechanism to `hunyuanvl`; the converter
    stores the position table and strips CLS if present); patch embedding is the
    standard ViT patch conv/unfold; standard Q/K/V/O attention.
  - Projector: RMSNorm pre-norm (`mm_pre_norm_w`), reshape `[n_embd, pw, ph]` →
    permute to `[W, H, C]`, `Conv2d(mm_0_w, k=2, s=2, merge)` + `mm_0_b` →
    `GELU-erf` → `Conv2d(mm_1_w, k=1, s=1)` + `mm_1_b`; append `image_newline`
    after each output row (`ol`), flatten to `[oc, (ow+1)·oh]`; no post-norm and
    no final model projection tensor.
  - Preprocessing (`mtmd` hparams): `n_merge = 2`, dynamic-size resize with
    bicubic filtering (upstream notes the HF processor replaces lanczos with
    bicubic; round-half-even), no padding, token limits 4..4096, patch size from
    the `clip.*` metadata; output positions are `MTMD_POS_TYPE_MROPE` (the
    projector rejects a text model without M-RoPE rope sections), and the
    Hy4-Flash text model uses IMROPE when `rope_sections` is present (S4):
    `hy_v4_flash_pos` duplicates the temporal position into the 4th dim for the
    interleaved rope halves.
  - Text splicing: image spans wrapped by `<｜hy_image▁start:opensource｜>` /
    `<｜hy_image▁end:opensource｜>` (fullwidth `｜` and `▁` matching the
    vocabulary), dynamic-size image token grid.
- **Work:**
  - Land after the [image-input](image-input.md) ViT builder exists; add the
    `hy_v4_flash` row to the projector table (preprocess policy: bicubic,
    round-half-even, merge 2, 4..4096 tokens; ViT settings; projector tail
    `Conv2d` chain + newline).
  - Implement the two conv2d projections (as host-to-device patch unfold +
    `Linear`/GEMM where viable, or a small conv2d op if the
    [image-input](image-input.md) ViT needs one) plus `GELU-erf`; reuse
    [image-input](image-input.md)'s 2D position-embedding resampler and M-RoPE
    image position rules.
  - Handle image markers, token count, and the text model's
    `rope.dimension_sections` / IMROPE path in the splice and session tests.
- **Verification:** a tiny synthetic mmproj parity test against upstream `mtmd`
  (encoder + projector outputs within tolerance), a real Hy4-Flash `mmproj`
  image prompt if a file is available, M-RoPE position-identity tests for
  text-only and image spans, and Vulkan/Metal parity for the new ops.

### S9 — `hunyuan_vl` text and `hunyuanvl` projector (HunyuanOCR)

**Upstream `src/models/hunyuan-vl.cpp` and `tools/mtmd/models/hunyuanvl.cpp`.**

- **Text model (`hunyuan_vl`)**: same graph/tensors as `hunyuan-dense` (S1) —
  GQA, post-rope Q/K RMSNorm, SwiGLU dense FFN, standard residual, optional
  output weight fallback — plus:
  - keys `{arch}.attention.layer_norm_rms_epsilon`,
    `{arch}.rope.dimension_sections` (4 ints; when nonzero `use_mrope()` is true
    and the rope type is M-RoPE, else NEOX), `{arch}.rope.scaling.alpha`
    (optional; when > 0 the loader multiplies `rope.freq_base` by
    `alpha^(dim/(dim-2))`, the XD-RoPE/NTK-aware base — verify whether the
    converter also writes a scaled base and avoid double-scaling), and
    `{arch}.rope.{dimension_count,freq_base}` plus optional
    `rope.scaling.{type,factor,original_context_length}`.
  - Tokenizer/EOG: HunyuanOCR uses the Hunyuan tokenizer and chat template;
    verify the `tokenizer.ggml.pre` name against the existing rows and check
    `eos`/`eot` markers (the converter overrides `eos` from
    `eod_token_id`/`generation_config`).
- **Vision projector (`hunyuanvl`)**:
  - Generic ViT via `build_vit`: LayerNorm, GELU-tanh FFN, learned/resampled 2D
    F32 position embedding (position table stored without CLS, resampled on the
    host when the grid differs), `MM_POS_TYPE_HUNYUANVL` positions.
  - Projector: RMSNorm pre-norm (`mm_pre_norm_w`), reshape/permute to
    `[W, H, C]`, `Conv2d(mm_0_w, k=2, s=2, merge)` + bias → `GELU` →
    `Conv2d(mm_1_w, k=1, s=1)` + bias; append `image_newline` per output row,
    permute/flatten; `mm_model_proj` Linear + bias (`mm_model_proj_b`); wrap
    with `mm_img_begin`/`mm_img_end` tokens; post RMSNorm (`mm_post_norm_w`).
  - Preprocessing: dynamic-size resize with Lanczos, no padding, merge 2, limits
    256..16384 tokens (from `mmproj` metadata keys: spatial merge size, image
    min/max pixels, patch size, image size/max_image_size).
  - Positions and splicing (`MTMD_POS_TYPE_HUNYUANVL`): image tokens are
    `[BOI][row0 tokens + newline]...[row(ny-1) tokens + newline][EOI]`, total
    `(nx+1)·ny + 2`; BOI/EOI use sequential positions in every dim; content and
    newline tokens use `(row, col)` with XD-RoPE dim-3 (the 4th section) set to
    the image index; the text model's position stack advances by the full image
    token count (not `max(nx, ny)`). Image markers are the fullwidth tokens
    `<｜hy_place▁holder▁no▁100｜>` / `<｜hy_place▁holder▁no▁101｜>` from the
    vocabulary.
  - HunyuanOCR prompt/task handling (OCR instruction and response decoding) is
    the model's chat template; verify the template text and EOG tokens from a
    real `HunyuanOCR-GGUF` file.
- **Status (2026-12-29, text decoder):** `hunyuan_vl` text graph (`HUNYUAN_VL`
  in `crates/infr-llama/src/arch.rs`, post-RoPE per-head QK-norm,
  `rope.scaling.alpha` NTK-aware base scaling, optional non-interleaved M-RoPE
  `rope.dimension_sections`, fused/split QKV, tied `output.weight` fallback) is
  live on CPU and Vulkan (`synthetic_qwen3tts_hunyuan_vl.rs`, matching
  `llama-debug` on CPU and CPU on Vulkan; Metal and EP refused). The `hunyuanvl`
  vision projector (under [image-input](image-input.md)), real-GGUF
  metadata/tokenizer/EOG checks, CPU golden, and Metal parity remain open.
- **Work:**
  - Implement `hunyuan_vl` as the shared Hunyuan dense graph (S1) with
    `rope_sections` M-RoPE and XD-RoPE base scaling; it lands as the same arch
    handler as `hunyuan-dense` (upstream subclasses them together). (Done for
    text-only prompts on CPU and Vulkan.)
  - Add the `hunyuanvl` projector row after [image-input](image-input.md)'s
    pipeline; implement the conv2d merge/projector and the BOI/EOI/newline
    layout and position rules; add image-marker tokenization and chat-template
    verification.
  - Refuse unsupported shapes by name (missing sections, mismatched merge or
    position counts, wrong image marker ids) rather than running misaligned
    grids.
- **Verification:** CPU logit parity vs upstream on a real HunyuanOCR GGUF
  (text-only and with a synthetic image token grid), CPU golden, Vulkan/Metal
  parity for the text additions and the new vision ops, and an end-to-end
  `infr serve` OCR request if a real mmproj file is available.

## Verification summary

- Each slice: CPU logit parity against upstream llama.cpp on synthetic and
  (where disk and VRAM allow) real files; CPU golden captured with
  `INFR_BLESS=1`, with the generated text read before the hash is kept.
- GPU seam tests: strict token-identical for the dense families, loose
  top-k/cosine for MoE families, on Vulkan; Metal CI parity per the macOS job.
- Metadata/tensor checks: every slice starts from a dumped GGUF header diff;
  every new tensor name/key is asserted in a load test (an unknown key or a
  missing required tensor is refused by name).
- Streaming: Engram's giant table is tested both with a small in-memory table
  and with the disk pager (rows faulted per ubatch, readahead batched across
  modules); the 118 GiB-scale run is recorded as a disk-streamed CPU/GPU test,
  not a full offload.
- Tokenizer/chat: per-family real-file checks of `tokenizer.ggml.pre`,
  `tokenizer.chat_template`, `eos`/`eot` and `add_chat_eos` output.
- Scope note: upstream implements `hunyuan-moe` and `hy_v3` separately; the
  `Hy-MT3-30B-A3B` file's `general.architecture` is confirmed by S0 before S2
  starts. Upstream's Hy4-Flash MTP graph and DFly layers are not runnable in the
  reference; what that means for S7 is stated there.
