# Qwen4 and Qwen3.8-Flash-Next (`qwen4exp`)

`Qwen/Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) and
`Qwen/Qwen3.8-Flash-Next` (`Qwen4ExpForConditionalGeneration`) both declare
`general.architecture = qwen4exp`. In Hugging Face `transformers`,
`Qwen4MoeTextModel` is an empty subclass of `Qwen4ExpTextModel`, so both models
share one architecture implementation
(`crates/infr-llama/src/config/qwen4exp.rs`) patterned after `llama.cpp`
(`src/models/qwen4exp.cpp`, at or after `74e7f4465`).

## Status

- **Backends:** `qwen4exp` is enabled on CPU, Vulkan, and Metal
  (`crates/infr-llama/src/seam/runner/refusals.rs`; `expert_parallel` refuses
  it).
- **Verified synthetically:** CPU logits match `llama.cpp` (`7b923e60af`) and
  Vulkan matches CPU across main layers, PLE (optional `.scale`,
  `ple.eos_token_id` resets, `IQ4_NL` tables), and QSA block-sparse attention
  past block boundaries (`crates/infr-llama/tests/synthetic_qwen4exp.rs`).
- **Open:** PLE-free paged-expert fit and real `Qwen4-35B-A3B` runs
  ([`qwen4exp-paged-experts-without-ple`](../backlog/qwen4exp-paged-experts-without-ple.md)),
  QSA row gather / decode replay / fused HC speed work
  ([`qwen4exp-vulkan-speed`](../backlog/qwen4exp-vulkan-speed.md)), and
  512-expert synthetic + real `Qwen3.8-Flash-Next` verification
  ([`qwen38-flash-next-verification`](../backlog/qwen38-flash-next-verification.md)).

## Model shapes

| Model                     | Layers | Hidden | Heads / KV | Head dim |  Vocab | Context | Experts (active) | Expert FF | DeltaNet V:K |
| ------------------------- | -----: | -----: | ---------: | -------: | -----: | ------: | ---------------: | --------: | -----------: |
| `Qwen/Qwen4-35B-A3B`      |     40 |   2048 |     16 / 2 |      256 | 248320 | 1048576 |          256 (8) |       512 |      32 : 16 |
| `Qwen/Qwen3.8-Flash-Next` |     48 |   2560 |     24 / 2 |      256 | 248320 |  262144 |         512 (10) |       640 |      48 : 16 |

Both cycle 3× gated-DeltaNet linear-attention layers then 1× QSA full-attention
layer (`full_attention_interval = 4`), with a sigmoid-gated shared expert of the
same width as the routed experts, `hc_count = 4` (`hc_low_rank = 256` on
35B-A3B, `320` on Flash-Next), PLE on layer 1 (`ple.layers = [1]`), and a QSA
lightning indexer with 4 heads of 128, `compress_ratio = 4`, and `top_k = 2048`.

## Architecture changes relative to `qwen35`

1. **Elementwise-gated hyper-connections (HC).** Four parallel residual streams
   (`[n_embd, 4, T]`) replace `attn_norm`, `post_attention_norm`, and
   `output_norm` entirely. Each sub-block runs per-stream RMSNorm scaled by
   `w_norm`, `lo = silu((w_down @ xn) / hc)`, `gate = sigmoid(w_up @ lo)`,
   `Op::HyperConnectPreGated` (`mean_over_streams(xn * gate)`),
   `inject = (w_inject @ xn) / hc`, and `Op::HyperConnectPostGated`
   (`x + broadcast(sub_block) * 2 * sigmoid(inject)`). The head uses
   `output_hc_{norm,down,up}` (no inject). Unlike DeepSeek V4's Sinkhorn mHC,
   `qwen4exp` has no `comb` stream-mixing matrix.
2. **PLE (per-layer n-gram hash embeddings).** Runs at the single
   linear-attention layer listed in `ple.layers`
   (`crates/infr-llama/src/seam.rs`, `qwen4_ple_rows`). For each token, the last
   `ngram_size` (3, `n in {2, 3}`) token IDs are hashed with 64-bit
   `ple.layer_multipliers` (resetting the window across `ple.eos_token_id`;
   `ple.image_token_id` falls back to `ple.eos_token_id`) and mapped via
   `mixed % head_vocab_sizes[h] + head_offsets[h]` across `head_count` heads.
   Rows are lazily gathered and dequantized on the host from the mmap'd
   `per_layer_token_embd.weight` (applying optional F32 `[1]`
   `per_layer_token_embd.scale`). The gathered vector drives key/value
   projections, per-stream RMSNorm, `Op::PleGate` (`1 / sqrt(n_embd)` scaling
   before `sigmoid(sgn(s') * sqrt(max(|s'|, 1e-6)))`), and a dilated depthwise
   causal `Op::Conv1dSilu` (`dilation = ple.ngram_size`, expanded with zero taps
   to `(conv_kernel - 1) * ngram_size + 1` with its own recurrent state buffer
   separate from DeltaNet state), adding `hidden + gated + silu(conv_out)`.
   - `per_layer_token_embd.weight` is `[160, 320001536]` in `IQ4_NL` (~11.5 GB
     on `Qwen4-35B-A3B`, ~28.8 GB on `Qwen3.8-Flash-Next`) and stays
     host-resident; `Config::qwen4_ple` is separate from
     `Config::n_embd_per_layer` so Gemma E2B paths are never triggered.
3. **QSA (block-sparse attention via lightning indexer).** On full-attention
   layers (`crates/infr-llama/src/seam/runner/qsa.rs`), raw indexer keys keep a
   `kpool`-row (`compress_ratio = 4`) tail ring. Completed blocks are
   mean-pooled, normed (`indexer.k_norm`) and M-RoPEd at the block's first
   member position, and written to a pooled indexer cache. Queries run
   `indexer.q_proj` → `indexer.q_norm` → `Rope`, score `relu(q · k)` summed over
   4 heads and scaled by `1 / sqrt(idx_dim)` via `Op::LightningIndexer`, and
   `Op::TopkMask { block_ratio: kpool, select_tail: true }` selects the top
   `indexer_top_k / kpool` whole blocks plus the incomplete tail
   (`compress_ratio - 1` cells) into `Op::Attention::key_bias`. Attention `wq`
   emits interleaved `[Q | gate]` per head (`attn_q_norm` / `attn_k_norm` before
   IMRoPE, `sigmoid(gate)` before `attn_output`). Up to 2051 tokens (2048 budget
   plus incomplete tail), every key remains visible.
4. **Sigmoid GDN output gate.** Unlike `qwen35`'s SiLU GDN output gate,
   `qwen4exp` uses `sigmoid` (matching `qwen4exp.cpp`'s GDN path), emitted via
   `Op::QkNorm` + `GatedAct` (`Activation::Sigmoid`).
5. **MTP.** `conversion/qwen4exp.py` supports MTP export (`blk.{l}.*` past
   `block_count` and `nextn.*`), which `qwen4exp` skips cleanly at load; infr's
   MTP runner currently supports `qwen35` only ([`mtp.md`](mtp.md)).
6. **Merged GGUF tensor variants.** `infr-gguf` splits `attn_qkv_gate`
   (`attn_qkv` + `attn_gate`) and `ssm_beta_alpha` (`ssm_beta` + `ssm_alpha`)
   ([`qwen35.md#merged-tensors`](qwen35.md#merged-tensors)) as well as
   `hc_{attn,ffn}_down_inject` (`hc_{attn,ffn}_down` + `hc_{attn,ffn}_inject`),
   and `qwen4exp` accepts either split `ffn_gate_exps` / `ffn_up_exps` or fused
   `ffn_gate_up_exps`.

## Card fit estimates

Computed from unsloth `Qwen4-35B-A3B` GGUF headers (in GB; "resident" excludes
experts, MTP, and the ~11.5 GB `IQ4_NL` PLE table kept on the host). F16 KV adds
20,480 bytes/token (0.67 GB at 32k), and recurrent state takes ~66 MB:

| Quant      | Resident | Experts | Card total |
| ---------- | -------: | ------: | ---------: |
| UD-IQ1_S   |     1.86 |    7.30 |        9.2 |
| UD-IQ2_XXS |     2.07 |    9.36 |       11.4 |
| UD-Q2_K_XL |     2.39 |   13.77 |       16.2 |
| UD-Q4_K_M  |     2.91 |   20.15 |       23.1 |
| Q8_0       |     3.08 |   34.23 |       37.3 |

- **24 GB:** `Q4_K_M` resident with 32k context.
- **16 GB:** `IQ2_XXS` resident, or `Q4_K_M` with paged experts once
  `moe_resident_load_held` excludes host-resident PLE tables
  ([`qwen4exp-paged-experts-without-ple`](../backlog/qwen4exp-paged-experts-without-ple.md)).
- **`Qwen3.8-Flash-Next`:** smallest quant is 66.4 GB (37.6 GB model + 28.8 GB
  PLE table), so experts always page and `moe_topk` runs at 512 experts
  ([`qwen38-flash-next-verification`](../backlog/qwen38-flash-next-verification.md)).

## Design notes and open questions

- **`output_gate_type`:** Hugging Face's `Qwen4ExpTextConfig` defines this
  field, but `llama.cpp`'s converter omits it and `qwen4exp.cpp` hardcodes
  sigmoid; infr hardcodes sigmoid to match.
- **Recurrent-state rollback:** `qwen4exp` uses infr's `has_unrewindable_state`
  path (reusing state only on exact prompt extension and resetting otherwise).
- **Standalone `engram` files** in unsloth repos match the PLE table sizes and
  are not needed separately.
- **Unverified on real weights:** frequency and tie-breaking of exact QSA score
  ties against `llama.cpp`, and real 128-wide `IQ4_NL` PLE row decoding.
