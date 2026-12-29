# Phase 07 — Mistral Large 4 (`mistral-large4`)

**Status (2026-12-29):** Stages 1–6 CPU reference and Vulkan support
(`Op::Ssmax` in `infr-core` / `infr-cpu` / `infr-vulkan`, `ssmax.comp` with
`-DUSE_PARAMS` decode replay, `mistral-large4` config parsing and validation,
runner MLA/NoPE/`kv_source_map`/shared-indexer/`rope_freqs`/YaRN/softcap
support, unit tests, and synthetic `llama.cpp` CPU + Vulkan parity fixtures) are
implemented and passing; `infr-metal` explicitly refuses `Op::Ssmax` and Metal
`mistral-large4` loads until Metal kernels are added. Stage 7 (real GGUF file,
Tekken tokenizer verification, placement/streaming, Metal `Op::Ssmax` kernel and
Metal parity) remains open.

**What it is:** DeepSeek V3.2's design — multi-head latent attention (MLA), the
lightning indexer, MoE with shared experts — with five additions and three
removals. infr has the base from `deepseek2` / `deepseek32`. Only one addition
needs a new op.

**Where this comes from:** a read-only pass on 2026-11-13 over
`src/models/mistral-large4.cpp` (in full), `deepseek32.cpp` (in full),
`deepseek2.cpp`, the graph, KV-cache and converter code it uses in llama.cpp
`5676dfbe0`, against infr's config, runner and ops. The reader's line references
are not repeated here; **re-read each claim at its site before writing code
against it.** Not read: the MLA and indexer shaders and Metal kernels, the
`dflash` draft model, most of infr's handle plumbing.

## The delta

**Added over `deepseek32`:**

1. **SSMax: a per-head, position-dependent scale on the query.** For head `h` at
   absolute position `p` the factor is `s[h] · ln(p + 1) + b[h]`, with `s` and
   `b` learned per head (`attn_ssmax.weight` / `.bias`), and the query is
   multiplied by it before attention. The indexer's query gets its own
   (`indexer.ssmax`), applied before its ReLU — the factor can be negative, so
   the order matters. `n` is the count of causally visible keys by position, not
   the number of keys the top-k kept. **This is the new op** (CPU, Vulkan,
   Metal): infr's one attention temperature, `Op::AttnTemp` (Mistral-Large-3's,
   the closed plan 13 S5), takes one factor per position shared by every head,
   from a floored logarithm, so it cannot carry a learned per-head scale and
   bias.
2. **A per-layer RoPE pattern** (`attention.rope_pattern`, a bool array): NoPE
   layers use the whole head width without rotation. The reference keeps the
   cache layout uniform by zero-padding the rope tail, and mirroring that needs
   no kernel change.
3. **A KV source map** (`attention.kv_source_map`): a layer may read another
   layer's MLA cache and then writes none of its own. infr's only cross-layer KV
   read today is gemma4's prefix rule.
4. **Shared indexer layers** (`attention.indexer.types`): a "shared" layer
   reuses the most recent "full" layer's top-k selection. Graph assembly only.
5. **Learned RoPE frequencies** (`rope_freqs.weight`, required) combined with
   the YaRN ramp, and a **final logit soft-cap** (`final_logit_softcapping`).
   infr has both pieces (`rope_freqs` for Llama, `Op::Softcap` for Gemma), gated
   on other archs.

**Removed relative to `deepseek32`:** the query LoRA (the query comes from one
`attn_q`, which is the "lite" path infr already has), the router bias
(`exp_probs_b` is never created), and the YaRN magnitude boost on the attention
score — the score scale is plain `1/sqrt(key_length_mla)`.

**Differences that are parameters, not new work:** the indexer query comes from
a LayerNorm of the hidden state with a bias (not from the query LoRA), its
epsilon is read from `attention.layer_norm_epsilon` (infr hardcodes the
deepseek32 value), its RoPE is the normal form with the learned factors and is
skipped on NoPE layers; `rope.scaling.yarn_log_multiplier` is used raw, where
`deepseek2` divides it; `expert_gating_func` is required; `output.weight` is
required (no tied fallback).

## What is not known without a file

Every dimension, the actual patterns (does any released file share KV?), the
model's size and whether it fits the 7900 XTX resident, whether its MLA width
fits the Vulkan MLA kernel's cache-row cap, and the tokenizer: the converter
writes a `tekken` pre-tokenizer for Mistral vocabularies, which infr maps to
llama.cpp's Tekken regex with `ignore_merges` (checked against llama.cpp's ids
on Ministral 3's vocabulary, not on a Mistral Large 4 one). The reference
builder names no model size at all.

There is unlikely to be a file small enough to run under llama.cpp here, so
correctness rests on synthetic models plus a reference logits dump taken
elsewhere, as it did for DeepSeek.

## Stages

1. **Config and load, refusing non-CPU backends:** **done (CPU).** Arch const
   `MISTRAL_LARGE4`, metadata parsing (`attention.rope_pattern`,
   `attention.kv_source_map`, `attention.indexer.types`,
   `attention.layer_norm_epsilon`, `final_logit_softcapping`, required
   `expert_gating_func` and `expert_shared_count`, raw
   `rope.scaling.yarn_log_multiplier`, lite `attn_q`), tensor validation
   (`rope_freqs.weight`, `output.weight`, `attn_ssmax.*`, `indexer.q_norm.*`,
   `indexer.ssmax.*`, no `exp_probs_b.bias`), and non-CPU load refusal.
2. **The SSMax op:** **CPU and Vulkan done; Metal open.** `Op::Ssmax` in
   `infr-core`, `infr-cpu`, and `infr-vulkan` (`ssmax.comp` vectorized `vec4`
   kernel + `-DUSE_PARAMS` `ssmax_dyn` decode-replay twin, with identity,
   sign-flip, replay bit-identity, and `seam_op_parity` tests); Metal explicitly
   refuses `Op::Ssmax`.
3. **The uniform graph:** **CPU and Vulkan done; Metal open.** Direct `attn_q`,
   `LayerNorm` indexer query + SSMax + NORM RoPE, attention SSMax before
   `Op::Mla`, combined `rope_freqs.weight` + YaRN frequency divisors, plain
   `1/sqrt(key_length_mla)` score scale, sigmoid MoE + ungated shared expert,
   and `final_logit_softcapping` (`Op::Softcap`).
4. **NoPE layers:** **CPU and Vulkan done.** Zero-padded tails on `mla_q` and
   cached K row preserving uniform cache geometry, skipping RoPE and YaRN query
   gain on NoPE layers; verified invariant to `rope.freq_base`.
5. **Shared indexer layers:** **CPU and Vulkan done.** Mask reuse across
   `shared` layers diverging from all-full when `top_k < kv_len` and matching
   when `top_k >= kv_len`.
6. **The KV source map:** **CPU and Vulkan done.** Zero-width K cache rows
   (`kv_row_elems`), skipped `emit_kv_row` and KV weight loading on sharing
   layers, `Op::Mla` reading `k_cache[kv_src_layer]`, `seed_from` and
   `layer_stack_spannable` guards; verified by zeroing source output projection
   and perturbing source KV weights, and by synthetic mixed Vulkan-vs-CPU
   parity.
7. **A real file:** **open.** Tekken pre-tokenizer, GPU placement and streaming,
   real-file `llama.cpp` logit comparison, and Metal `Op::Ssmax` parity.

## Risks

- Stage 2 puts a new input into the hottest kernels' neighbourhood. It should be
  a separate multiply on the query before `Op::Mla`, not a change inside the
  attention kernels; confirm that is equivalent (the factor is per head and the
  absorption and rotation are linear) before choosing.
- Stage 6's zero-width K side is the change most likely to break something
  unrelated.
- Metal cannot be run locally; its arms are first compiled by CI.
