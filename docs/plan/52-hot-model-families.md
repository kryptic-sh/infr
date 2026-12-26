# 52 — Hot open-weight model families

**Status:** in progress (2026-12-26): S1 (`mistral4`) code written, checked on
synthetic files only; S2 is next in the model order, S3–S6 not started.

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

### S2 — `mistral3` (Mistral Small 3.1/3.2, Ministral 3 3B/8B/14B, Devstral Small/2)

Widely used local dense models (3B to 24B, all fitting comfortably on a 24 GB
card). In `ref/llama.cpp` (`src/models/mistral3.cpp`, 275 lines), `mistral3` is
the standard `llama` transformer block plus:

- YaRN / LongRoPE scaling (`rope.scaling.yarn_log_multiplier`, optional
  `rope_factors_long` / `rope_factors_short` / `rope_freqs`);
- `llama_4_scaling` floored-log query temperature scaling
  (`attention.temperature_scale`), which maps directly onto infr's existing
  `Op::AttnTemp`;
- `tekken` pre-tokenizer (`crates/infr-llama/src/tokenizer.rs` already maps
  `tekken` to `TEKKEN_PRE_RE` with `ignore_merges = true`; its ids match
  llama.cpp's on Ministral 3's vocabulary, not yet checked on a Mistral Small
  3.x one).

- **Work:**
  - Dump Ministral 3 (3B or 8B) and Mistral Small 3.1/3.2 GGUFs to verify exact
    metadata keys and tensor set.
  - Register `mistral3` in `arch.rs` and `config/parse.rs`, enabling
    `Op::AttnTemp` when `attention.temperature_scale != 0.0` (with floor scale
    from `rope.scaling.original_context_length`) and YaRN scaling.
  - Verify EOG handling against `llama.cpp`, and `tekken` ids on a Mistral Small
    3.x vocabulary.
- **Verification:** CPU logit parity vs `llama.cpp`, CPU golden, strict
  token-identical GPU seam test, and `infr compare` on a local Ministral 3 or
  Mistral Small 3.x quant.

### S3 — `kimi-k2` / `Kimi-K2.5` tokenizer and EOG

Kimi-K2 and Kimi-K2.5 use the `deepseek2` graph that infr already runs, so no
new model builder is needed. What is missing is tokenizer and end-of-generation
parity:

- `crates/infr-llama/src/tokenizer.rs` does not yet have a `kimi-k2` row in
  `BPE_PRE_TYPES` (tracked in
  [`tokenizer-llama-cpp-differences.md`](../backlog/tokenizer-llama-cpp-differences.md)),
  so files with `tokenizer.ggml.pre = "kimi-k2"` currently fall back to the
  GPT-2 regex with a warning.
- EOG markers in `crates/infr-llama/src/eog.rs` have not been checked against
  Kimi vocabularies.

- **Work:**
  - Port `kimi-k2`'s pre-tokenizer regex from `ref/llama.cpp` into
    `BPE_PRE_TYPES` with unit tests matching `llama.cpp` token IDs.
  - Inspect a Kimi-K2 / Kimi-K2.5 GGUF header (or tokenizer JSON) to verify
    `eos_token_id` and chat end-of-turn markers in `add_chat_eos`.
  - Trim `kimi-k2` and the Kimi EOG note from
    [`tokenizer-llama-cpp-differences.md`](../backlog/tokenizer-llama-cpp-differences.md)
    when complete.
- **Verification:** Tokenizer parity tests against `llama.cpp` on ASCII,
  Unicode, code, and chat-template prompts; synthetic `deepseek2` EOG test.

### S4 — `minimax-m2` (MiniMax M2)

Compact builder in `ref/llama.cpp` (`src/models/minimax-m2.cpp`, 157 lines): GQA
with full-projection QK-norm (applied across flat Q and K via `Op::RmsNorm`
before reshaping to heads), partial RoPE, and a routed MoE FFN.

- `crates/infr-llama/src/tokenizer.rs` already maps `minimax-m2` to
  `LLAMA4_PRE_RE`; EOG markers still need to be checked against a real MiniMax
  vocabulary
  ([`tokenizer-llama-cpp-differences.md`](../backlog/tokenizer-llama-cpp-differences.md)).
- **Work:**
  - Dump a MiniMax M2 GGUF header and diff metadata/tensors against `qwen3moe`
    and `ernie4_5-moe`.
  - Register `minimax-m2` in `arch.rs`, `config/parse.rs`, weight loading, and
    the unified runner graph builder (reusing existing `Op::RmsNorm` for
    full-projection QK-norm, partial RoPE, and batched/paged MoE ops).
  - Verify EOG markers and chat template.
- **Verification:** Synthetic and/or real-file CPU logit parity vs `llama.cpp`,
  CPU golden, loose MoE GPU seam test.

### S5 — `glm-dsa` (GLM-5 / GLM-5.2)

MLA + DeepSeek Sparse Attention (DSA) lightning indexer + shared-expert MoE
(`ref/llama.cpp/src/models/glm-dsa.cpp`, 710 lines). Shares core machinery with
infr's existing `deepseek32` and with [Plan 07](07-mistral-large4.md)
(`mistral-large4`), notably `attention.indexer.types` (full vs shared indexer
layers in GLM-5.2, whereas GLM-5 / GLM-5.1 use full indexers on every layer) and
optional MTP tensors (ignored while MTP is parked).

- **Work:**
  - Read `src/models/glm-dsa.cpp` in full and diff against `deepseek32.cpp` and
    Plan 07's shared-indexer design so `attention.indexer.types` is implemented
    once for both families.
  - Register `glm-dsa`, parse its MLA/indexer/MoE metadata, upload weights, and
    wire the graph.
  - Test via synthetic `deepseek2`/`deepseek32`-style harness first (full models
    are too large for a single consumer GPU), then verify against a reference
    logits dump or disk-streamed CPU run.
- **Verification:** Synthetic CPU logit parity vs `llama.cpp`, synthetic GPU
  seam parity (CPU vs Vulkan), and Metal CI build/parity.

### S6 — `minimax-m3` (MiniMax M3) and `kimi-linear` (Kimi-Linear-48B-A3B)

Two larger architectures that each introduce a new attention/recurrent
primitive:

- **S6a — `minimax-m3` (MiniMax M3):** `ref/llama.cpp/src/models/minimax-m3.cpp`
  (617 lines). Adds MiniMax Sparse Attention (MSA — block-sparse attention with
  a dedicated index KV cache and gather/mask paths for decode vs prefill),
  per-head QK-norm, and the `swigluoai` FFN activation on top of leading-dense +
  routed/shared-expert MoE.
- **S6b — `kimi-linear` (Kimi-Linear-48B-A3B):**
  `ref/llama.cpp/src/models/kimi-linear.cpp` (558 lines). Hybrid Kimi Delta
  Attention (KDA) recurrent layers interleaved with MLA attention layers and
  shared-expert MoE (27 layers, 48B total / 3B active — locally runnable via
  paged experts or low-bit quants). Serves as the clean stepping stone for the
  KDA machinery needed by `kimi-k3` and `kimi-k31`.

- **Work:**
  - Read each builder in full before writing code; classify every new `Op`
    needed across CPU, Vulkan, and Metal (`Op::io()` completeness and
    `seam_op_parity` cases for each).
  - Land `kimi-linear`'s KDA ops so `kimi-k3` / `kimi-k31` can reuse them
    directly when promoted from candidate status.
- **Verification:** Per-op CPU/Vulkan/Metal parity tests, synthetic and
  real-model CPU logit parity vs `llama.cpp`, CPU golden, and GPU seam tests.
