# DeepSeek V4 (`deepseek4`, V4-Flash / V4-Pro) — Stage 4

This is Stage 4 of the [DeepSeek support plan](deepseek.md), split out of it
unchanged apart from heading levels and links. "This document" below means the
DeepSeek plan as it stood when each passage was written; "stage 2" and "stage 3"
are the stages in [deepseek.md](deepseek.md). The maths is read out of llama.cpp
at the pin given there, and what is still to build for V4 (the real-file oracle,
the GPU backends, the performance work) is
[plan 09](../plan/09-deepseek-v4-compressed.md).

**Progress: every V4 layer tier generates on the CPU backend, under either
routing.** The ratio-0 tier is emitted end to end and runs on CPU and Vulkan;
the ratio-128 (HCA) and ratio-4 (CSA) tiers run on the CPU and match llama.cpp
there on synthetic files (see "The HCA tier" and "The CSA tier" below); a
compressed layer on a GPU backend is refused by name. **What a V4 file needs to
run now:** the CPU backend (`--dev cpu`), RAM for its weights (the shipped
V4-Flash Q2_K_S is 98.6 GB, which this machine's 64 GB cannot hold; a run pages
it from disk through the host weight arena, one routed expert at a time). The
CPU prefills a V4 prompt in chunks of many positions per graph, as it does every
other model (see `deepseek-v4-prefill.md`, "Batched prefill"); the GPU backends
prefill one position per graph. The shipped file runs on the CPU since
2026-11-16: with a 12 GB arena it prefills a 5-token prompt in 16.2 s and
decodes at 1.28 s a token, nearly all of it expert reads from disk, and it
answered two prompts coherently (`docs/backlog.md` § B-DSV4-REAL has the
measurements). No number it computes has been checked by any oracle: llama.cpp
cannot load it on this machine. The compressed caches default to f16 (what the
oracle checks); a quantized KV format is an explicit opt-in, unverified against
the reference, which Hadamard-rotates those rows before quantizing them. See
"Slice A — ratio 0" below for what that covers, "Slice A2 — hash routing" for
the `ffn_gate_tid2eid` gather, and `docs/backlog.md` § B-DSV4-WIRING for what is
left. Note that no layer of the SHIPPED V4-Flash file is both ratio-0 and
bias-routed — see `docs/backlog.md` § B-DSV4-REAL.

The 2026-08-10 read slice that preceded it was a read, not a port:
`llama-kv-cache-dsv4.cpp` had never been read in full, which made this section's
account of the compressed caches the least trustworthy part of the document. It
has been, and "The compressed-KV state machine" below is rewritten off it — the
real inventory, the per-ubatch index plan, four boundary conditions, and two
corrections to what this document previously claimed about V4's indexer (its
rope type and its head order were both stated backwards).

## Slice A — ratio 0 end to end (2026-08-10)

`seam::runner`'s `MixerW::Dsv4` arm emits, per layer:

```text
hc wrap (attn) : rmsnorm(res, ones) -> Linear(hc_attn_fn) -> HyperConnectMix
                 -> HyperConnectPre -> RmsNorm(attn_norm)
attention      : wq_a -> q_a_norm -> wq_b -> QkNorm{weight:None}
                 -> rope the [nope|rope] TAIL -> Copy to f16 q
                 wkv -> attn_kv_a_norm -> rope the tail -> WriteKv (K only)
                 Attention{ k_cache = v_cache, n_kv:1, sinks, SlidingWindow(swa) }
                 -> rope BACKWARD (de-rope) -> per-group Linear(wo_a, w_off)
                 -> Linear(wo_b)
hc post (attn) : HyperConnectPost  res[0] -> res[1]
hc wrap (ffn)  : ... on res[1] -> RmsNorm(ffn_norm)
ffn            : [hash layers only] GatherI32(tok_ids, ffn_gate_tid2eid)
                 MoeFfn{ SqrtSoftplus, swiglu_clamp_exp[il],
                         exp_probs_b XOR expert_ids }
                 + shared expert (swiglu_clamp_shexp[il]), summed
hc post (ffn)  : HyperConnectPost  res[1] -> res[0]
```

then, once, `HyperConnectMix { gates: None }` + `HyperConnectPre` collapse the
streams back into `hidden` for `output_norm`. Four resolved design points:

- **The residual PING-PONGS between two `[batch, hc_mult, n_embd]` buffers.**
  `Op::HyperConnectPost` cannot run in place — every output element reads every
  `src` stream of `residual`. A layer wraps exactly two sublayers, so the parity
  returns to buffer 0 at every layer boundary and the pair is a fixed a→b→a.
- **The widened stream is seeded by REPLICATING the embedding across the
  `hc_mult` streams.** Read at llama.cpp `57291f2`: `deepseek4.cpp`'s graph
  prologue does the same (`ggml_repeat_4d` of the token embedding to
  `[n_embd, hc, n_tokens]`, named `hc_init`).
- **The `[nope | rope]` tail is sliced with ONE `Op::CopyStrided` each way**, at
  `rows = batch * n_head`, `src_stride = head_dim`, `src_off = nope` — the
  packed result is then a plain `n_head`-head rope row. Three sites: q, kv, and
  the backward de-rope of the attention output.
- **`Op::Attention` reads an f16 `q`** (the seam's producer→consumer dtype
  flow), so the normed+roped f32 query is `Op::Copy`d into `q16` exactly as
  llama4's NoPE layer casts its unroped one. The rope itself stays on the f32
  buffer.

Two things outside the emit had to move with it:

- **Vulkan's `Op::Linear` now takes `w_off` on an F32 weight**, by shifting the
  weight's `bufferDeviceAddress` base rather than adding a push field — every
  float GEMV here already addresses its weight by pointer, and `w_off` is
  row-aligned, so the slice IS a shifted pointer. F16 stays refused (four more
  call sites, an alignment obligation, and no caller). Without this the grouped
  output projection could not run on Vulkan at all with an f32 `wo_a`.
- **V4 is excluded from the record-once decode replay tape**, exactly as
  `deepseek2` already is. Its four new ops have no dyn twins, so the adapter's
  `decode_eligible` is false and the tape would have been executed STATICALLY
  with `pos = 0` baked into every `WriteKv` and `Attention` — every token
  writing its KV to row 0 and attending only itself. Measured before the fix:
  the CPU-vs-Vulkan cosine fell 1.0 → 0.95 → 0.67 over prompt lengths 1, 2, 3,
  while a `sliding_window = 1` model (where attending only your own row IS
  correct) stayed exact and hid it.

What ratio 0 does NOT cover: compressed layers. Ratio 128 has generated on the
CPU since slice S6 ("The HCA tier" below), ratio 4 since S7 ("The CSA tier").

## Slice A2 — hash routing end to end (2026-08-13)

A layer below `hash_layer_count` takes its experts from its own
`blk.N.ffn_gate_tid2eid` — an i32 `{n_expert_used, n_vocab}` table indexed by
TOKEN ID — instead of the router's top-k. The op that consumes the selection
(`Op::MoeFfn::expert_ids`) already existed; what was missing was the gather that
produces it, so the layer was refused by name. It now emits:

- **`Op::GatherI32`** — `ggml_get_rows` on an integer table:
  `dst[r, :] = table[ids[r], :]`, values copied, no dequant and no scale. CPU
  interpreter arm plus `gather_i32.comp` on Vulkan; **Metal refuses it by name**
  (its device MoE path already refuses V4's mandatory sqrt-softplus gating, so a
  V4 MoE layer could not run there either way — `docs/backlog.md` §
  B-DSV4-HASH).
- **Not a mode of `Op::EmbedGather`.** That kernel walks the table in whole
  32-element sub-blocks (`nsub = ne / 32`), so a row of `n_expert_used` integers
  (6 on the shipped file) is narrower than one sub-block and gathers nothing —
  since `c5f542a` a hard host-side assert rather than silent zeros. It also
  dequantizes through `native_decode.glsl`, which has no I32 format, and scales
  the result. Three semantics that do not belong on an integer lookup.
- **The table is BOUND as a storage buffer**, not read through the resident-BDA
  arena the way `embed_gather` reads `token_embd`: it is
  `n_expert_used * n_vocab` dwords (3.1 MB on the shipped V4 file), far inside
  `maxStorageBufferRange`, and one addressing mode is cheaper to reason about
  than two.
- **The token-id Input is declared for the gather's sake too.** It used to exist
  only under `gpu_embed` (the on-device embed gather), which gates on a
  `token_embd` dtype the gather kernels cover — a model can fail that and still
  be hash-routed. `build` now declares the ids whenever a hash-routed layer is
  in the span, and `hidden` stays an Input unless the EMBEDDING really is
  gathered on-device. Both binds live in one place (`bind_step_input`) so the
  per-token and record-once paths cannot drift.
- **No host round trip is added.** V4 is excluded from the record-once replay
  tape and from the chained decode, so every V4 step already goes through the
  per-token loop, where the host has just fed `cur[pos]`; the gather's input is
  the same 4-byte id upload that path already does (or, under `gpu_embed`, the
  identical buffer the embed gather reads).
- **The table's shape is validated, not clamped.** `generate_dense_backend`
  refuses a `ffn_gate_tid2eid` that is not `expert_used_count * vocab` entries,
  because the gather indexes it by token id with no bounds clamp — the same
  contract `Op::EmbedGather` reads `token_embd` under.

What the routing weights are is unchanged and was already pinned at the op
level: `build_moe_ffn` takes them from `ggml_get_rows(probs, selected_experts)`,
i.e. the router's own sqrt-softplus probability at each hash-chosen expert, so
the router matmul still runs and only `argsort_top_k` (with `exp_probs_b` and
the group masking that feed only it) is skipped.

Slice 2 added the op-level pieces V4's attention needs, on CPU, Vulkan and
Metal, with op-level parity tests in `crates/infr-llama/tests/seam_op_parity.rs`
and `crates/infr-metal/tests/parity.rs`:

1. **Unweighted per-head RMS norm on Q** — `Op::QkNorm { weight: Option<_> }`.
   `None` is the bare `ggml_rms_norm` V4 calls after `wq_b`; a ones-vector
   weight would be a fake operand costing a real allocation.
2. **Attention sinks** — `Op::Attention { sinks: Option<_> }`, `[n_head]` f32.
   Read off `ggml_compute_forward_soft_max_f32`'s `src2` handling: the sink
   joins the softmax MAX **and** the DENOMINATOR, and never the numerator.
   `None` for every existing arch, so no current model's numerics move.
3. **Rope BACKWARD** — `Op::Rope { backward: bool }`. `ggml_rope_ext_back` is
   the same kernel with `sin_sign = -1`: `cos` untouched, `sin` negated, i.e.
   the TRANSPOSE. That is only the INVERSE when `mscale == 1` — ggml applies
   `attn_factor` to both `cos` and `sin` and `sin_sign` does not undo it, so a
   YaRN'd forward-then-back scales by `mscale²`. V4 sidesteps it exactly:
   `dsv4_rope_attn_factor` returns `1/(1 + 0.1·ln(1/freq_scale))` whenever
   `ext_factor != 0`, cancelling YaRN's correction to `mscale == 1` at every V4
   rope call site. `Op::Rope` carries no magnitude scale at all, so `backward`
   is an exact inverse there.
4. **The grouped low-rank output projection needs NO new op.** `wo_a`'s batch
   axis is the OUTERMOST axis of both operands in `ggml_mul_mat`, so group `g`
   is exactly `Op::Linear` over `wo_a` rows `[g·o_lora_rank, (g+1)·o_lora_rank)`
   — which `Op::Linear::w_off` already selects — over output columns
   `[g·o_group_dim, (g+1)·o_group_dim)`, which `Op::CopyStrided` already slices.
   The Vulkan caveat this listed — `w_off` refused on the f32/f16 fallbacks — is
   half resolved: F32 now rides a shifted device address (see "Slice A"), F16 is
   still refused.

The GPU coverage is deliberately narrow, because each new capability lives in
ONE kernel rather than across the whole tier ladder — see `docs/backlog.md` (§
B-DSV4) for exactly which shapes are refused and what a perf pass would need.

**The LOAD path is complete.** A `deepseek4` GGUF registers, parses into a
`Config` — including the per-layer `compress_ratios` array, the per-layer SwiGLU
clamps and the mandatory sqrt-softplus gating — and loads every tensor, with
each layer's set chosen by its ratio and its hash/bias routing.
`Config::deepseek2` is FALSE for V4 (unlike V3.2, which genuinely is V2 plus an
indexer); every reader of that flag was enumerated and is MLA-specific. `wpush`
declares every tensor `wload` uploads, the compressor's and the indexer's
included (`Dsv4W::comp`, after the hyper-connection triples, in upload order),
so the build closure's old ratio-0-only `assert!` is gone; a ratio-4 layer is
refused by name before the build. Hash-routed layers are no longer refused:
their `ffn_gate_tid2eid` occupies the SAME slot of the upload order that a
bias-routed layer's `exp_probs_b` does, and `wpush` pushes exactly one of the
two.

A genuinely different architecture, not an increment. Sharing with stage 2 is
limited to the MoE block, the FFN, norms, and generic rope/embedding plumbing.

**V4 is not MLA.** There is no `kv_lora_rank`, no `wk_b`/`wv_b`. Instead:

1. **Single-head MQA KV** — `wkv` is `{n_embd, n_embd_head}`, one KV head for
   all query heads. The Q path keeps its LoRA (`wq_a`/`q_a_norm`/`wq_b`) and
   adds an **unweighted per-head RMS-norm on Q** with no analogue in V2/V3.2.
2. **Low-rank grouped output projection** — `wo_a` + `wo_b` over
   `attention.output_group_count` groups.
3. **Attention sinks** — `attn_sinks {n_head}`.
4. **De-roping of the attention output** — the rope slice of the output is
   rotated _backwards_ by the query position before the output projection
   (`ggml_rope_ext_back`). Nothing else in the family does this.
5. **Hyper-connections** — `hc_mult` parallel residual streams with learned
   Sinkhorn-normalised mixing, replacing `x = x + f(x)` everywhere.
6. **Three-tier per-layer attention** keyed on
   `compress_ratios[il] ∈ {0, 4, 128}`.
7. **Compressor blocks** that softmax-pool blocks of tokens into single KV rows.
8. **Hash-routed MoE** on the first `hash_layer_count` layers. ✓ emitted (see
   "Slice A2").
9. **`sqrt(softplus)` gating**, mandatory (`MoeGating::SqrtSoftplus`, already
   there since stage 2).
10. **Per-layer SwiGLU clamping**, with V4 clamping the gate **pre-SiLU** where
    every other arch clamps post-SiLU. ✓ emitted.

No dense-lead layers, no NextN.

### ✓ LANDED (2026-08-10 at the op level, 2026-08-13 emitted) — items 8 and 10

**Per-layer SwiGLU clamping** is `swiglu_clamp: Option<f32>` on `Op::GatedAct`,
`Op::GatedActFused` (the dense / shared-expert path, `swiglu_clamp_shexp[il]`)
and `Op::MoeFfn` (the routed experts, `swiglu_clamp_exp[il]`). One arithmetic,
read off `llm_graph_context::build_ffn` and `build_moe_ffn`:

```text
up   = clamp(up, -limit, +limit)      // symmetric
gate = clamp(gate, -INFINITY, limit)  // ONE-SIDED, upper bound only
out  = silu(gate) * up                // the gate clamp is BEFORE the activation
```

- The `limit > 1e-6` disabled gate lives in exactly one place,
  `infr_core::graph::swiglu_clamp(limit)`, which turns a raw per-layer array
  entry into the field. Passing a non-clamping layer's `0.0` straight through as
  `Some(0.0)` would clamp that whole FFN to zero — verified by injection, the
  output goes to all ±0.
- **Where the pre/post orders actually differ is narrower than it looks.** For a
  positive limit the two agree everywhere the gate is negative
  (`silu(g) < 0 < limit`, so the upper bound never bites either way), and the
  whole negative lobe is inert. They separate only where `gate > limit`, by
  `|silu(limit) − limit|` times the clamped `up` — the gap therefore grows with
  the LIMIT, not with how far the gate reaches below zero. `seam_op_parity.rs`'s
  `swiglu_clamp_orders_are_distinguishable` asserts both halves of that.
- Only the gated SiLU/GELU forms carry it (llama.cpp clamps in its
  `LLM_FFN_SILU` arm); a clamped `Activation::Sigmoid`, and a clamp alongside
  llama4's `weight_before` (which would clamp the already-weighted values), are
  refused on every backend rather than silently approximated.

**Hash-routed MoE** is `expert_ids: Option<TensorId>` on `Op::MoeFfn` — the
`[rows, n_expert_used]` I32 selection already gathered from `ffn_gate_tid2eid`
by TOKEN ID, i.e. llama.cpp's `selected_experts_in`. What supplying it changes,
read off `build_moe_ffn`, is **only the selection**:

- The router matmul still runs and the gating function still produces `probs`.
  The routing WEIGHTS stay `ggml_get_rows(probs, selected_experts)` — the
  router's own probability at each hash-chosen expert, then `norm_w` and
  `w_scale` exactly as on a top-k layer. **They are not uniform**; the uniform
  `1/n_used` reading is asserted to differ and shown to fail.
- `ggml_argsort_top_k` is skipped, and with it everything that only feeds
  `selection_probs`: `exp_probs_b` and the group masking. llama.cpp nulls
  `exp_probs_b` on a hash layer for the same reason, so the two are refused
  alongside `expert_ids` instead of being computed and discarded. Every backend
  branches around the selection rather than overwriting it.

**The gather is `Op::GatherI32`** — see "Slice A2 — hash routing end to end"
above for why it is a separate op rather than a mode of `Op::EmbedGather`, and
`docs/backlog.md` § B-DSV4-HASH for what it still does not cover (Metal, the
paged MoE path, perf).

## The HCA tier (2026-11-16, slices S5 and S6)

A ratio-128 layer now runs on the CPU, and the synthetic all-HCA file matches
llama.cpp at every stored length (max |logit diff| 1.85e-6 to 4.49e-5 from 7 to
520 tokens, top-1 agreeing everywhere; "Buffers, rewind and breaks" below has
the table). `synthetic_dsv4_hca_cpu_matches_llama_cpp` holds it at the ratio-0
bound in CI.

**The emit** (`seam/dsv4_emit/`, called by the runner's V4 arm between the raw
cache write and the attention) follows `build_attention_impl`:

- every rope of a compressed layer — query, raw kv row, the backward de-rope and
  each compressed row — runs at `compress_rope_theta` with the YaRN divisors
  (`Dsv4Rope::for_layer`; the divisors ride the `yarn_ff` Input, which V4 has no
  other use for), while ratio-0 layers keep the plain rope;
- `kv = attn_compressor_kv·x` and
  `score = attn_compressor_gate·x + ape[pos % 128]`, the APE row gathered with
  `Op::EmbedGather` by a per-step id input, so the scores carry it before
  anything reads or persists them;
- when the graph's positions complete a block: the source
  `[ring | this graph's rows]` is assembled with two copies per half (the ring
  is an f32 Input, and `Op::GatherRows` must read an op-produced tensor), each
  block's 128 rows are gathered with the plan port's `gather_read_idxs()`,
  pooled by `Op::CompressPool` (window 128), RMS-normed by
  `attn_compressor_norm`, roped at the block's FIRST position
  (`state_write_pos`) and written with ONE `WriteKv` (a contiguous sequence
  commits consecutive rows). Real commits only: a step that completes no block
  emits none of this, which changes no number, because the reference's dummy
  commit writes a row no token can see before a real commit overwrites it;
- the step's rows are then persisted into the ring (`state_persist_*`, in runs
  consecutive on both sides), AFTER the commit has read it;
- the attention gets `comp: Some { cache, len: n_visible_max, ratio: 128 }`, or
  `None` while no block is visible to any row.

The commit lands before the attention, so the token that completes a block
attends it. Per-step i32 inputs (APE ids, gather indices, block positions) are
declared by `Dsv4Tier` once per graph and uploaded at each bind site
(`upload_step_i32`); the record-once decode tape never takes a graph that has
any.

**Buffers** (`seam::dsv4_comp_bufs`, one answer for allocation, declaration,
fork, reset and every estimate): per HCA layer the compressed cache
(`ceil(ctx/128)` rows of `head_dim`, in the raw cache's format, which the CPU
attention requires) and the ring (128 rows of `head_dim`, f32, kv and score);
per CSA layer the CSA and LID caches and rings (8 rows of twice the width). They
live in `SeamKv::cbufs`, are forked with the slot, are priced in
`kv_bytes_estimate_fmt` (so the VRAM/RAM fits and the `--ctx` clamp see them)
and in the KV allocation guard, one entry each.

**No partial rewind.** `Config::has_unrewindable_state` is true for a V4 file
with a compressed layer, as for qwen35 and LFM3, and every caller that would
truncate a session reads it: the runner's prefix reuse (a turn reuses the
session only when its prompt extends exactly what the session holds, and
otherwise zeroes the rings and re-prefills from position 0), `SeamKv::seed_from`
(a no-op) and the SWA-ring fallback. The invariant this keeps: every ring row
and compressed row a graph reads was written since the last reset by the one
contiguous sequence the session holds. An extending turn does read rows earlier
turns wrote — a block that straddles two turns pools ring rows the first one
persisted — but every other turn resets first. Within the sequence a compressed
row is read only once its block is committed (the segment's `len` is the graph's
widest visible count, and the attention masks each row to its own
`(pos+1)/ratio`), a block pools only positions from its first to the one that
completes it, and a position below 0 is never read from a buffer (HCA reads
none; the CSA and LID compressors read block 0's previous window as the
sentinel, which the gather writes from its fill: value 0, score `-inf`). That is
why the reset zeroes the rings but not the compressed caches. Speculative
verify, layer-major prefill and the record-once tape never see V4 (MoE, or
excluded by name); batched prefill does since `deepseek-v4-prefill.md`, "Batched
prefill", on the CPU.

What the tests found when the code was broken on purpose ("Buffers, rewind and
breaks" below has the full table): ropes at position 0 are the identity, so a
wrong rope on compressed rows is invisible until block 1 (the oracle catches it
from 300 tokens, the compressor's from-definition test at once), and persisting
before compressing is invisible when every graph holds one token — only the
compressor test that feeds 50- and 150-token graphs catches it.

## The CSA tier (2026-11-16, slice S7)

A ratio-4 layer now runs on the CPU. On synthetic files llama.cpp runs, infr's
CPU logits match llama.cpp's at every stored length: the every-tier `mixed` file
from 7 to 520 tokens (at most 9.35e-5) and the all-CSA `csa` file from 7 to 131
tokens at `top_k` 5 (at most 7.95e-5), where the indexer's top-k drops blocks
from 24 tokens on. `synthetic_dsv4_csa_cpu_matches_llama_cpp` and
`synthetic_dsv4_mixed_cpu_matches_llama_cpp` hold both at the ratio-0 bound in
CI; `deepseek-v4-oracle.md`, "Slice S7", has the tables.

**The emit** (`seam/dsv4_emit/`) shares the HCA tier's compressor
(`Dsv4Tier::compress`) and runs it twice per CSA layer, with the overlapping
window:

- the CSA compressor at `head_dim` with `attn_compressor_*`, and the LID
  compressor at `indexer_head_size` with `indexer_compressor_*`, each into its
  own cache and ring, from one plan (the reference builds the two plans with
  identical parameters, and the caches and rings have equal row counts);
- a state row is twice the compressor's width: kv and score rows `kv·x` /
  `gate·x + ape[pos % 4]`, both `2·width` wide, the APE added before anything
  reads or persists them;
- each block pools a window of 8 slots: its previous 4 positions' FIRST halves
  (channels `[0, width)`), then its own 4 positions' SECOND halves (channels
  `[width, 2·width)`), gathered by two `Op::GatherRows` into one window; a
  position before the sequence start reads the sentinel (value 0, score `-inf`,
  the gather's fill for the `-1` that `gather_read_idxs()` writes), so block 0
  pools its own positions alone;
- `Op::CompressPool` at window 8, the norm, the rope of the row's last
  `rope_dim` dims at the block's first position (the reference's `n_rot()` is
  the model's rope width for every head, the LID row's included: 64 of 128 on
  V4-Flash, 16 of 128 on the oracle files), one `WriteKv` per cache;
- the ring of 8 rows persisted after the commit has read it.

Then, once some row of the graph sees a block (`n_visible_max > 0`):

- the indexer query `indexer.attn_q_b · qr` (`qr` the normed low-rank query), no
  norm, each head's tail roped at the token's position with the compressed-layer
  rope; the per-head weights `indexer.proj · x`, scaled by
  `1/sqrt(indexer_head_size · indexer_n_head)` inside `Op::LightningIndexer`;
- `Op::LightningIndexer` over the LID cache with `block_ratio` 4,
  `kv_len = n_visible_max` and `top_k = min(n_visible_max, index_topk)`, then
  `Op::TopkMask` into the `[rows, len]` bias of the segment
  `comp: Some { cache: CSA cache, len, ratio: 4, bias }`.

While no block is visible the indexer, the mask and the segment are skipped (an
all-masked compressed half adds nothing, and both ops refuse zero keys).

**The Hadamard rotation is not ported.** llama.cpp rotates the LID row before
storing it as f16, and the indexer query, by one orthonormal Walsh-Hadamard
matrix (`llama_kv_cache` forces it on the LID cache, whose head width is the
indexer's). In exact arithmetic it changes no score; it changes where the f16
rounding of the stored row lands. Measured on the `csa` file over 131 tokens:
with the rotation skipped, 2 of the 432 rows where the top-k drops blocks keep a
different block than llama.cpp (both in the last layer, at positions 111 and
122, with infr's kept-versus-dropped margins 1.2e-4 and 1.8e-4); a temporary
rotation in infr made all 432 agree. Neither flip reaches the stored logits (a
last-layer selection at an earlier position feeds nothing the last position
reads). Porting the rotation is in `docs/backlog.md` § B-DSV4-ORACLE. Every
row's selection is compared with llama.cpp's in CI
(`synthetic_dsv4_indexer_keeps_what_llama_cpp_keeps`, reading infr's through
`infr_cpu::indexer_tap`), those two rows listed as near-ties with their margins;
the regenerator refuses data with any other row whose kept and dropped scores
tie or come within 1e-3 relative.

**Exact-zero indexer scores are an implementation-defined tie.** A block scores
exactly 0 when every indexer head's dot with it is negative (the ReLU), which
with the canonical fixture's 4 indexer heads happens to one block in sixteen;
two such blocks competing for the last kept slot are a tie that llama.cpp breaks
by `std::partial_sort`'s order and infr toward the lower index. On the first
`csa` file this moved 9 selections in 131 tokens and, through them, the logits
by 3.4e-3. No weight noise can expose it (a negative dot stays negative), so the
regenerator's robustness check could not see it. The `csa` oracle file now has
16 indexer heads (the real file has 64), which left no exact zero among the
scores that decide a selection over the whole run.

**What breaking it showed** (`deepseek-v4-oracle.md`, "Slice S7", has the full
table): every break of the emit turned a test red except three that are
equivalent to the correct code by construction (the window's slot order, which
the per-channel softmax ignores; a nonzero sentinel value, which a `-inf` score
weighs 0; the indexer weight scale, which keeps the order). Two are visible only
in graphs of several tokens, which the runner never builds for V4 (`block_ratio`
1 in the indexer, and persisting before compressing); the stand-alone tests in
`seam/dsv4_emit/tests/compressor.rs` hold them.

## The CSA tier's CPU cost (2026-11-16)

The CPU's compressed layers now cost what they use. `Op::Attention` attends only
the compressed keys whose top-k bias is finite — a key at `-inf` is skipped
before its dot, as llama.cpp's
`ggml_compute_forward_flash_attn_ext_f16_one_chunk` skips it — and converts to
f32 only the cache rows some query keeps (at most `top_k` per row at f16 or f32;
every visible row on an HCA layer, which has no bias). `Op::LightningIndexer`
splits one row's keys across the pool, dots four query heads against four keys
at a time (`dot_mn`), and keeps the top-k by a partial selection.

**Output bits do not change.** A skipped key's exponential is exactly 0, so the
max, the denominator (summed in key order) and the weighted sum are what they
were; each kept key's dot is the same `dot` (`dot_n` and `dot_mn` equal it bit
for bit); each indexer score sums the heads in the same order; and the selection
keeps the same keys in the same order, ties to the lower index, a row with a NaN
score handed to the old scan. The synthetic V4 file's logits after 64, 256 and
512 tokens have the same digest before and after. Two inputs can differ: a NaN
or infinity in a masked compressed row no longer reaches the output (it is never
read, as in llama.cpp), and a weighted sum that was `-0.0` can now be `+0.0`.

Measured with `crates/infr-llama/tests/dsv4_cpu_bench.rs` (one decode row of one
layer at V4-Flash's geometry — 64 heads of 512, raw window 128, indexer 64 heads
× 128, `top_k` 512 — over random f16 caches; median ms; 32 threads on a Ryzen 9
9950X3D, total CPU load 0-3% before and after, no other build or bench running).
Synthetic and op-level; the real file's per-token cost is disk-bound (§
B-DSV4-REAL) and was not broken down by op. Two interleaved rounds, the commit
before (`0be008dd`) then this change:

| context | CSA blocks | indexer before | indexer after | CSA attention before | CSA attention after | CSA layer before | CSA layer after |
| ------- | ---------- | -------------- | ------------- | -------------------- | ------------------- | ---------------- | --------------- |
| 2k      | 512        | 1.24 / 1.15    | 0.063 / 0.061 | 0.73 / 0.62          | 0.69 / 0.72         | 1.88 / 1.78      | 0.75 / 0.78     |
| 8k      | 2 048      | 4.82 / 4.86    | 0.079 / 0.080 | 2.53 / 2.28          | 0.69 / 0.68         | 7.34 / 7.12      | 0.77 / 0.76     |
| 32k     | 8 192      | 19.36 / 19.33  | 0.201 / 0.196 | 7.79 / 9.44          | 0.63 / 0.71         | 27.07 / 28.75    | 0.83 / 0.91     |
| 64k     | 16 384     | 38.78 / 38.61  | 0.389 / 0.355 | 18.85 / 18.82        | 0.77 / 0.71         | 57.51 / 57.21    | 1.15 / 1.05     |

The CSA layer is the indexer, its top-k mask and the attention; the mask is a
few microseconds at every size. The HCA layer's attention (16 to 512 compressed
rows, no bias, all kept) did not change: 0.23-0.82 ms before, 0.23-0.70 after.
At 64k context the compressed layers went from about 21 × 57 + 20 × 0.7 ≈ 1.2 s
per token to about 21 × 1.1 + 20 × 0.7 ≈ 37 ms. What dominates now is the
attention's 64 heads each reading the same kept rows (`docs/backlog.md` §
B-DSV4-CPU-PERF).

The synthetic file end to end (ratios `[0, 4, 128, 4, 0]`, `top_k` 5, prefill
token by token) is unchanged within noise: 512 tokens in 1724 / 1699 ms before
and 1683 / 1702 ms after. Its indexer took 16.4 ms of the run before and 0.8 ms
after (`INFR_PROF_OPS=1`); a first cut split its tiny keys over the pool and
took 223 ms, which is why a scoring task now has a minimum amount of work.

## What the reference moved past earlier records (2026-11-16)

Fixed in slice S0; boundary conditions 2 to 4 below carry items 1 to 3 of what
moved at `5676dfbe0` (the padded compressed width, the HCA dummy commit, the CSA
block padding under `split_equal`), and the LID plan's own call is in the
inventory below. Three more:

- `B-DSHW-FUSED-REF` was stale: the reference's Vulkan backend has
  `dsv4_hc_{comb,pre,post}.comp` and `lightning_indexer.comp` (no top-k-mask
  case), and its CPU and Metal backends implement the HC, indexer and top-k-mask
  ops.
- `docs/models/deepseek.md` said no public GGUF declares `deepseek32`. The HF
  API reports that architecture for `sszymczyk/DeepSeek-V3.2-Exp-light-GGUF`
  (Q4_K_M 404 GB; V3.2-Exp weights; tensor list not read). It cannot run on this
  box. Corrected in `docs/models/deepseek.md`, the README, B102 and the
  `cpu_backend.rs` V3.2 comment.
- The CSA refusal of a sequence two or more blocks short ("DSV4 CSA sequence
  positions are not contiguous") was unreachable under `split_simple`; under
  `split_equal` the function can reach it, though `llama_batch_allocr::init`
  rejects a sequence with non-continuous positions before `init_batch` runs, so
  the port carries it as a guard, not as a path a real batch takes. Dummies only
  land in the masked row `kv_size-1`, so no number changes **[I]**.

## What a compressed layer computes (V4-Flash)

Read from llama.cpp at `5676dfbe0` (`src/models/deepseek4.cpp`,
`src/llama-kv-cache-dsv4.cpp`, `src/llama-graph.cpp`, `src/models/models.h`) on
2026-11-16. Statements marked **[I]** were inferred, not read. Cite functions,
not lines: both reference files have grown since the notes in the sections above
were written.

## 1. What a compressed layer computes

Reference names: ratio 4 is **CSA** and comes with the **LID** lightning
indexer; ratio 128 is **HCA**; the plain sliding window is **raw**.

V4-Flash (`config.json` of `deepseek-ai/DeepSeek-V4-Flash`): hidden 4096, head
dim 512 of which the last 64 are rotated, 64 heads, `q_lora` 1024, window 128,
indexer 64 heads × 128, `index_topk` 512, `compress_rope_theta` 160000,
`rope_theta` 10000, YaRN factor 16 with original context 65536. CSA layers are
2, 4, …, 42; HCA layers 3, 5, …, 41, read off the GGUF's `compress_ratios` (46
entries for 43 blocks: the three surplus are zeros, which infr's loader drops by
reading a prefix).

### Persistent buffers per layer

From the `llama_kv_cache_dsv4` constructor and `llama_dsv4_comp_state`:

| buffer                     | dtype             | row width × rows                |
| -------------------------- | ----------------- | ------------------------------- |
| raw window (K only, V = K) | f16               | 512 × window                    |
| `kv_csa` (CSA layers)      | f16               | 512 × `PAD(ceil(ctx/4), 256)`   |
| `kv_lid` (CSA layers)      | f16               | 128 × `PAD(ceil(ctx/4), 256)`   |
| `kv_hca` (HCA layers)      | f16               | 512 × `PAD(ceil(ctx/128), 256)` |
| `csa_state`                | f32, kv and score | 1024 × 8                        |
| `lid_state`                | f32, kv and score | 256 × 8                         |
| `hca_state`                | f32, kv and score | 512 × 128                       |

All are zeroed at construction. A partial rewind (`seq_rm` with `p0 > 0`) is
only supported through rollback planes infr does not port; otherwise the cache
is cleared. infr needs no 256 padding.

### Shared prologue (`build_attention_impl`)

`cur = attn_norm(hc_pre(…))`.

- **RoPE on a compressed layer is not the plain one.** Every rope there (query,
  kv, the backward de-rope, compressed rows, indexer query) uses
  `freq_base = compress_rope_theta` with YaRN: `freq_scale = 1/factor`,
  `ext_factor` 1 (because the file's `rope.scaling.type` is `"yarn"`; a
  `"linear"` or absent type gives 0, a uniform `1/freq_scale` angle scale),
  `n_ctx_orig`, betas 32 and 1 (no V4 loader key reads the beta keys).
  `dsv4_rope_attn_factor` cancels the magnitude scale to 1. Ratio-0 layers keep
  `rope_theta` with no YaRN, which infr already does. All are NORM ropes over
  the tail of the head. `Config::dsv4_compressed_rope_divisors` (S1) builds the
  `freq_factors` vector, and its doc states the mapping onto `Op::Rope`.
- **Query:** `qr = rmsnorm_w(q_a_norm, wq_a·cur)`; `q = wq_b·qr` as
  `[512, heads, T]`, a weightless per-head RMS norm, tail roped at the token
  position.
- **Key/value:** `kv = rmsnorm_w(attn_kv_a_norm, wkv·cur)`, tail roped at the
  token position; this one row is both K and V of the raw cache.

### CSA compressor (`build_overlap_compressed_kv_from_state`)

- `skv = attn_compressor_kv·cur` (1024 wide);
  `ssc = attn_compressor_gate·cur + ape[pos % 4]`. The positional term is added
  before persisting, so persisted scores include it.
- Source rows: `[ring of 8 | this ubatch's T rows | sentinel]`; the sentinel is
  0 for kv and `-inf` for score.
- Per token at `pos`: `n_visible = (pos+1)/4` (floor). A block is committed only
  when `(pos+1) % 4 == 0`, to cache row `pos/4`, roped at its first position
  `pos+1-4`. A source position below 0 reads the sentinel, one inside this
  ubatch reads its scratch row, anything older reads ring row `pos % 8`.
- Each block reads its previous window (4 rows) and its current window (4 rows).
  The previous-window rows contribute channels `[0, 512)` of their 1024-wide
  state row, the current-window rows channels `[512, 1024)`. Swapping either
  pair still runs and is wrong.
- Pool: per channel, softmax over the 8 window slots of the scores, weighted sum
  of the values (`Op::CompressPool`, window 8); then
  `rmsnorm_w(attn_compressor_norm)`, rope the tail at the block's first
  position, write to `kv_csa`.
- **Commit before attention** (a token that completes a block sees it in the
  same step). **Persist after compressing** (the ring is written after the
  compress has read it).
- The LID compressor is the same at width 128 with `indexer_compressor_*`
  tensors, rotating the last 64 dims, writing `kv_lid`.

### Indexer and attention on a CSA layer

`build_lid_top_k`, `build_top_k_mask`, `build_csa_lid_attention`:

- `iq = indexer.attn_q_b·qr` as `[128, 64, T]`, no norm, tail roped at the token
  position with the compressed-layer rope.
- `w = (indexer.proj·cur) / sqrt(128·64)`;
  `score[t,j] = Σ_h w[t,h]·relu(iq[t,h]·lidK[j])`, with `j >= n_visible[t]`
  masked.
- Keep the top `min(rows, 512)`; a compressed key is visible only if it is in
  the top-k and `j < n_visible[t]` (`build_top_k_mask` adds the 0/`-inf`
  selection mask to the compressed causal mask; when fewer than 512 rows are
  visible, the selected tail is masked rows and stays masked). Top-k only bites
  once `n_visible > 512`, from position 2051 on (`(2051 + 1) / 4 = 513`).
- Attention: one softmax over the raw window, the visible compressed keys and
  the per-head sink, scale `1/sqrt(512)`, V = K; de-rope at the query position;
  grouped `wo_a`/`wo_b` as on ratio 0.

### HCA layer

`build_hca_compressed_kv_from_state`, `build_hca_attention`: `skv` and `ssc` are
512 wide, `ape` has 128 rows, the source is `[ring of 128 | T rows]` with no
sentinel, each block reads its own 128 rows, `CompressPool` with window 128,
norm, rope at the block's first position, write `kv_hca`, persist. Attention is
raw plus the visible prefix of `kv_hca`; no indexer.

Decode is the same graph with `T = 1`. The raw window `[p-127, p]` matches
`AttnMask::SlidingWindow`.

## Contracts the emit keeps

S0 to S7 built everything infr was missing for the compressed tiers (the
per-item write-up is in `git log -- docs/plan/09-deepseek-v4-compressed.md`).
What binds the emit and every later slice:

- **The gather sentinel contract.** A negative index in `Op::GatherRows` is the
  fill; an index at or past the source rows is an error, which the CPU refuses
  and the GPU kernels (which cannot see index values when recording) write as
  the fill. `Dsv4CompPlan::gather_read_idxs` hands the emit the reads with the
  sentinel already `DSV4_GATHER_SENTINEL` (`-1`). The reference's sentinel is a
  position (`dsv4_append_zero_row`, `state_read_idxs`), which `dsv4_plan.rs`
  reproduces. Declined: "index == source rows is the sentinel" everywhere,
  because a source with spare rows would read a real row where the sentinel was
  meant. The op reads one source tensor, which must be an internal tensor, so
  the emit assembles `[persistent state | this step's rows]` with copies.
- **`Op::Attention::comp`** (`CompSegment { cache, len, ratio, bias }`; key
  `j < len` is visible to row `t` iff `j < (pos+t+1)/ratio`) requires
  `key_bias: None` and a causal or sliding-window mask (`check_attention`).
  Vulkan runs it through `-DCOMP` builds of `attn_kv.comp` (f16 caches, head dim
  up to 512, static recording only); Metal refuses it. Declined: copying both
  segments into one scratch cache.
- **`Op::LightningIndexer`'s `block_ratio`** (1 keeps V3.2 bit for bit); the V4
  emit passes the LID cache as `k_cache`, `kv_len = n_visible_max` and
  `top_k = min(kv_len, 512)`. The Hadamard rotation of the LID compressor and
  the indexer query is skipped on both sides (one orthogonal transform each
  way); S7 measured 2 of 432 selections differing from llama.cpp's at f16-scale
  near-ties.
- **No scatter is needed [I]:** committed rows are consecutive and the persisted
  ring rows are at most two contiguous runs.
- **Still owed:** a one-layer `hc_mult = 1` fixture for from-definition checks
  (llama.cpp asserts `hc_mult == 4`), checkable only against a hand computation;
  `docs/backlog.md` § B-DSV4-HC1-FIXTURE.

S2's logits check was a one-off: a temporary test wrote the bit patterns of four
ratio-0 fixtures (`PROMPT`; windows 1 and 3 at a 40-token prompt; hash-routed)
on CPU, Vulkan0 and Vulkan1 from the pre-change tree, and the changed tree
reproduced all twelve exactly; the test was then deleted. No permanent lock was
added, because `docs/testing/synthetic-models.md` rule 2 allows a synthetic
golden only when it is blessed against an external oracle, and these values
would be self-blessed. The oracle-blessed V4 lock came with S5a: llama.cpp's
logits over the synthetic file, scored in CI (`deepseek-v4-oracle.md`, "The
synthetic llama.cpp oracle").

S4's "unchanged" check was the same kind of one-off: a temporary test wrote the
output bits of twelve `Op::Attention` shapes (causal, sliding window and ring,
canvas, sinks, `key_bias`, both, the V4 one-cache shape; head dims 48 to 512;
prefill and decode) and three `Op::LightningIndexer` shapes on CPU, Vulkan0 and
Vulkan1 from the pre-change tree; the changed tree, with `comp: None` and
`block_ratio: 1`, reproduced every one. Separately, the fifteen existing
`attn_kv.comp` builds compile to byte-identical SPIR-V before and after
(compiled with `build.rs`'s `glslc` flags and hashed).

## Build record (2026-11-16)

Every slice left the ratio-0, hash, `deepseek2` and `deepseek32` tests
unchanged. Slices S0 to S7 are all done; S8 onward is
[plan 09](../plan/09-deepseek-v4-compressed.md).

| #   | Slice                                                                                                                                                  | Verification that can fail                                                                                                                                                                                                                                                                                   |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| S0  | **Done 2026-11-16.** Re-sync `dsv4_plan.rs` with the reference's move (boundary conditions above), add a count of real commits; fix the docs           | literal-vector tests: an HCA decode step gets one dummy at the last row; a 9-token CSA ubatch with no commit is refused (one block short gets one dummy); the commit count excludes dummies                                                                                                                  |
| S1  | **Done 2026-11-16.** `deepseek4` YaRN config and the compressed-tier `ff` vector (unused yet)                                                          | `ff` against a closed form at chosen positions; a file with no scaling keys gives 1; a factor without a type is "linear", a uniform divisor                                                                                                                                                                  |
| S2  | **Done 2026-11-16.** B53: one cache as K and V (`kv_row_elems` → `(hd, 0)`, CPU attention takes one guard at a time)                                   | an op-parity case binding one id to both sides; ratio-0 logits bit-identical, checked ONCE by hand (no test in the tree locks them; see below)                                                                                                                                                               |
| S3  | **Done 2026-11-16.** `Op::GatherRows` on CPU and Vulkan; Metal arm written                                                                             | from-definition parity with fill, grouping and column offset; a swapped column offset goes red                                                                                                                                                                                                               |
| S4a | **Done 2026-11-16.** CPU two-segment attention and the indexer block ratio                                                                             | equals single-segment attention over a concatenated cache with an explicit bias; `None` and ratio 1 bit-identical to today                                                                                                                                                                                   |
| S4b | **Done 2026-11-16.** Vulkan: the same; Metal refuses the segment, its indexer kernel takes the ratio                                                   | CPU-vs-Vulkan op parity at head dim 48 and 512                                                                                                                                                                                                                                                               |
| S5a | **Done 2026-11-16.** llama.cpp loads the synthetic V4 file; ratio-0 compared in CI; compressed-case data checked in, every biting indexer point robust | ratio-0 comparison red under a window off by one and under dropped sinks; digest guard red under a one-value change; robustness check red on the near-ties it found; sums parse test red on a dropped line; YaRN ramp test red at original context 65536; compare-only regeneration red on one changed logit |
| S5  | **Done 2026-11-16.** Persistent buffers, geometry, the no-rewind predicate, `wpush` handles                                                            | hand-computed V4-Flash footprint; a V4 session refuses a partial rewind                                                                                                                                                                                                                                      |
| S6  | **Done 2026-11-16.** CPU HCA emit; lift the ratio-128 refusal; score the `hca` oracle case                                                             | perturbing `attn_compressor_kv` leaves positions 0..126 bit-identical and moves 127 on; a from-definition cache row on the one-layer fixture; a run split at 150 of 200 tokens equals the unsplit run                                                                                                        |
| S7  | **Done 2026-11-16.** CPU CSA emit: overlap, LID, indexer, top-k; lift the last refusal; score `csa` and `mixed`                                        | commit timing at position 3; from-definition rows 0 and 1 (row 1 reads block 0 as its previous half); with `top_k` 5, indexer weights are inert up to position 22 and move logits from 23; `top_k >= n_visible` equals zeroed indexer weights                                                                |

## Buffers, rewind and breaks: slices S5 and S6 (2026-11-16)

**Buffers.** `seam::dsv4_comp_bufs` is the one geometry: per HCA layer the
compressed cache (`ceil(ctx/128)` rows of `head_dim`) and the ring's kv and
score halves (f32, 128 rows of `head_dim`); per CSA layer the CSA cache and ring
(8 rows of `2*head_dim`) and the LID cache and ring at `indexer_head_size`.
Allocated in `generate_dense_backend`'s cold init and in `SeamKv::fork`
(`SeamKv::cbufs`, geometry-checked against the source), declared as graph Inputs
and bound in `bind_layer_io`, priced in `kv_bytes_estimate_fmt` (which the VRAM
fit, the CPU RAM fit, the `--ctx` clamp and the live re-clamp all read) and
listed one entry each in the KV allocation guard (`dsv4_comp_allocs`, from the
runner and `kv_floor_alloc_bytes`). `kv_row_align_ok` holds the compressed rows
to the 32-element block rule too. Pinned by
`kv_footprint_of_deepseek4_flash_counts_its_compressed_tiers`: at the V4-Flash
geometry and 4096 tokens of f16, 220 741 976 bytes, of which 40 386 560 are the
compressed tiers. Multi-session serving forks slots, so it gets the buffers
through `fork`.

**Disagreement with the persistent-buffers table above:** the compressed caches
are not always f16. `llama_kv_cache_dsv4` builds every tier with the session's
`type_k`, and infr's `check_attention` requires the compressed segment to share
the raw cache's dtype, so they take `k_fmt`. infr also skips the 256-row
padding.

**No rewind.** `Config::has_unrewindable_state` (recurrent state, or a V4
compressed layer) replaced `has_recurrent_state` at every caller meaning "cannot
truncate": the runner's prefix-reuse arm (reuse only an exactly extended prompt,
else zero and re-prefill from 0), its SWA-ring fallback and debug assertion, the
`cached.clear()` backstop, and `SeamKv::seed_from` (a no-op, so a forked serve
slot re-prefills). Audited and left alone: the prefill-boundary snapshot
(`snapshot_delta` covers recurrent layers only, so a V4 session has no snapshot
to resume from), `dense_multi_gpu_guard` (V4 is MoE, refused before),
speculative verify (MoE refused), the batched and layer-major prefill (V4
excluded by name) and the record-once tape (V4 excluded; a graph with per-step
inputs is now also never replayed). The invariant it keeps: every ring row and
compressed row a graph reads was written since the last reset by the one
contiguous sequence the session holds — an extending turn reads rows earlier
turns wrote (a block straddling two turns pools ring rows the first persisted),
every other turn resets first; a compressed row is read only once committed
(`len` is the widest visible count, the attention masks each row to
`(pos+1)/ratio`); a position below 0 is never read from a buffer (HCA reads
none; CSA and LID read the sentinel, which the gather writes from its fill). So
the reset zeroes the rings, not the compressed caches, where the reference's
`clear_compressed` zeroes both.

**Oracle result: infr's CPU matches llama.cpp on `hca` with no bisect needed.**
Max |logit diff| at 7 / 30 / 70 / 131 / 300 / 520 tokens: 1.847744e-6 /
5.2452087e-6 / 1.9788742e-5 / 3.838539e-5 / 2.0742416e-5 / 4.49121e-5;
probability cosine at least 0.9999999999031617; top-1 agrees at every length.
`synthetic_dsv4_hca_cpu_matches_llama_cpp` holds it at 2e-3 in CI, and the
regenerator in compare mode reproduced every fixture with the new header lines.
The sums file was not needed.

**Breaks** (each applied alone, then reverted). "oracle" is the test above;
"definition" is `hca_compressor_rows_match_their_definition_in_any_graphs` (one
HCA compressor's ops, 300 positions token by token and in graphs of 100, 50 and
150 tokens, against a host computation of each block row); "inert", "split",
"reset" and "rewind" are the session tests beside it in `dsv4_emit.rs`, which
also assert how many positions each turn took from the session (an extending
turn its whole previous prompt, a non-extending one none), since a turn that
re-prefilled from 0 ends on the same logits.

| break                                              | caught by                                                         |
| -------------------------------------------------- | ----------------------------------------------------------------- |
| plain rope on the query                            | oracle (1.51 at 7 tokens, 4.58 at 520)                            |
| plain rope on the compressed rows                  | definition; oracle from 300 tokens only (0.109, 1.02)             |
| APE added after persisting                         | definition; oracle from 131 (2.0e-2 to 7.9e-2)                    |
| persist before compress                            | definition only                                                   |
| commit after attention                             | inert, rewind; oracle from 131 (4.0e-3 to 6.7e-3)                 |
| `(pos+1)/ratio` as `pos/ratio` (plan)              | inert; oracle from 131 (4.2e-3 to 6.6e-3)                         |
| block roped at its last position                   | definition; oracle from 131 (0.162 to 0.402)                      |
| rings not zeroed on reset                          | reset (byte comparison of the rings; no logit moves)              |
| V4 treated as rewindable                           | reset, rewind                                                     |
| extending turn re-prefilled from 0 (reuse arm off) | inert, split (the turn's `GenStats::n_cached`; logits stay equal) |
| non-extending turn rewound without a reset         | reset (rings), rewind (`n_cached`)                                |

Two of these are blind spots of the oracle, both by construction. A rope at
position 0 is the identity, so a wrong rope on compressed rows shows only from
block 1 (position 255 on). And with one token per graph, every ring row a block
reads was written at least one step earlier and is not the row this step
persists over, so persisting first changes nothing; only a graph of several
tokens can show it, which is why the definition test runs some. Unzeroed rings
move no logit either: by the invariant above, every ring row a turn reads was
written since the reset by the sequence it belongs to. "reset" therefore
compares the rings themselves with a fresh session's.

**Not done here:** the one-layer `hc_mult = 1` file (§ B-DSV4-HC1-FIXTURE in
`docs/backlog.md`); the from-definition row is checked on the compressor's ops
alone instead.

## `compress_ratio` is the master per-layer switch

`hparams.set_swa_pattern(0)` makes **every** layer sliding-window, so long-range
recall comes exclusively from the compressed caches.

| ratio | flavour                 | caches                                                |
| ----: | ----------------------- | ----------------------------------------------------- |
|     0 | pure sliding window     | raw SWA only                                          |
|     4 | CSA + lightning indexer | raw SWA + CSA(4:1) + LID(4:1) + two compressor states |
|   128 | HCA                     | raw SWA + HCA(128:1) + compressor state               |

The two ratio-4 compressor states are **overlapping** (`state_size == 2*ratio`,
so each committed row pools a 2×ratio window); the ratio-128 one is **not**
(`state_size == ratio`). That asymmetry is in the constructor, not in the graph
— see "The compressed-KV state machine" below.

Only `{0, 4, 128}` are accepted. Compressed layers use YaRN at
`compress_rope_theta`; ratio-0 layers use plain unscaled rope. `kq_scale` is
plain `1/sqrt(n_embd_head)` at all three call sites — none of stage 2's mscale²
games.

V4's indexer differs from V3.2's in three structural ways. **There is no
`indexer_attn_k` and no `indexer_k_norm`** — the indexer keys come from the
compressor, so `index_topk` counts _compressed blocks_, not tokens. And its rope
is **NORM** with a **`[nope | rope]`** head, both the opposite of V3.2: see "Two
corrections to what this document said about V4's indexer" below, which reads
them off the source.

## Sinkhorn hyper-connections

The residual stream is widened to `hc_mult` copies. Each sublayer is wrapped
`pre → sublayer → post`, where one matmul produces three chunks — `pre` (stream
collapse weights), `post` (per-stream output gates) and `comb` (an `hc × hc`
mixing matrix). `comb` is made approximately doubly-stochastic by Sinkhorn
iteration, so no stream's mass blows up or vanishes with depth.

```
comb = softmax(comb) + eps          # softmax over dst
norm_cols()                          # then n_iter column normalisations
for i in 1..n_iter: norm_rows(); norm_cols()
```

Then `out[i, dst] = x[i]·post[dst] + Σ_src residual[i, src]·comb[dst, src]`.

**Expect to get this wrong twice.** The index formula is
`logits[dst, src, t] = mixes[2·hc + dst + hc·src, t]·scale + base[...]`; the
loop is asymmetric (`n_iter` column normalisations, `n_iter − 1` row); eps is
added in three distinct places; and llama.cpp's own lambda names
`norm_rows`/`norm_cols` are **inverted** relative to its header's `dst`/`src`
vocabulary. Trust the index formula and the lambda bodies, not the names.

### ✓ LANDED at the op level (2026-08-10), emitted by slice A

Three ops on CPU + Vulkan + Metal, mirroring llama.cpp's three fused nodes:
`Op::HyperConnectMix` (`ggml_dsv4_hc_comb` plus the `pre`/`post` gate arithmetic
the reference leaves as elementwise views), `Op::HyperConnectPre`
(`ggml_dsv4_hc_pre`) and `Op::HyperConnectPost` (`ggml_dsv4_hc_post`).
`build_hc_head` is NOT a fourth op: its `output_hc_fn` is `{hc_dim, hc}` so its
`mixes` is exactly the `pre` chunk, read at the same `scale[0]` / `base[0..hc]`
indices — it is `Op::HyperConnectMix { gates: None }`. `hc_mult` is accepted in
`1..=HYPER_CONNECT_MAX_MULT` (8) and refused on the host beyond that, because
every backend holds a token's whole `hc × hc` matrix in a fixed-size array.

Resolving the warnings above, verified in `seam_op_parity.rs`'s
`hyper_connect_*` against a from-definition f64 reference (each of the nine
deviations below was injected into the CPU arm and shown to go red):

- **`norm_cols` reduces over `src`; `norm_rows` reduces over `dst`.**
  llama.cpp's `norm_cols` permutes so `src` is `ne[0]` before `ggml_sum_rows`;
  its `norm_rows` sums the matrix as laid out, whose `ne[0]` is `dst`. Both
  names are the opposite of the axis they touch. The loop therefore ends on an
  over-`src` normalisation, which is why `Σ_src comb[dst, ·] = 1` comes out
  exact to eps level while `Σ_dst` is only as converged as the iteration got.
- **The doubly-stochastic property does NOT catch a transposed `comb` index.**
  Sinkhorn of a transposed matrix is Sinkhorn of another matrix: it still ends
  on `norm_src` and its sums are just as well behaved. What the sums DO catch is
  giving the extra normalisation to `dst` (i.e. trusting the lambda names). The
  transposed index is caught by value — it moves the output by ~1.
- **Sinkhorn does not converge on peaked logits.** At `hc = 4, n_iter = 3` with
  logits spread over ±8, `|Σ_dst − 1| ≈ 0.5`. That is the algorithm (its rate
  collapses as the matrix approaches a permutation), not a port bug; asserting
  convergence needs mild logits and tens of iterations.
- **The asymmetric COUNT is nearly inert, for a reason worth knowing.** The
  softmax already leaves every `src` column summing to `1 + hc·eps`, so the
  symmetric variant's extra leading `norm_dst` is a UNIFORM rescale that the
  following `norm_src` undoes. What survives is second order in eps: ~1e-11 at
  `eps = 1e-6`, ~9e-5 at `eps = 1e-2`. The count is pinned, but only the
  large-eps case pins it for an f32 backend.
- **At `hc = 1` almost every Sinkhorn detail is genuinely inert** (a 1×1 matrix
  is its own transpose, `norm_src` and `norm_dst` are the same operation, and
  the iteration's fixed point does not depend on the initial value). It is a
  kernel SHAPE case, not a semantics one.

## The compressed-KV state machine

This is the **largest single porting risk in the family**, and it is now
specified rather than guessed: `llama-kv-cache-dsv4.cpp` (1978 lines) has been
read in full, together with its header, `deepseek4.cpp`'s consumers and
`llama-graph.cpp`'s input setters. Everything below is read off those files;
where an earlier revision of this document disagreed, the file won and the
paragraph was rewritten.

### The inventory, exactly

Not "seven cache structures" — the constructor
(`llama-kv-cache-dsv4.cpp:1013-1131`) builds **five caches and three compressor
states**, and only four of the caches are reachable from a V4 graph:

| structure   | kind                | rows                            | row width             |
| ----------- | ------------------- | ------------------------------- | --------------------- |
| `kv_raw`    | ISWA base half      | —                               | never read by V4      |
| `kv_raw`    | ISWA **SWA** half   | the sliding window              | `n_embd_head_k`       |
| `kv_csa`    | K-only block cache  | `PAD(ceil(kv_size/4), 256)`     | `n_embd_head_k`       |
| `kv_hca`    | K-only block cache  | `PAD(ceil(kv_size/128), 256)`   | `n_embd_head_k`       |
| `kv_lid`    | K-only block cache  | `PAD(ceil(kv_size/4), 256)`     | `indexer_head_size`   |
| `csa_state` | compressor state ×2 | `state_size = 2*4 = 8`          | `2*n_embd_head_k`     |
| `hca_state` | compressor state ×2 | `state_size = 128` (**not** 2×) | `n_embd_head_k`       |
| `lid_state` | compressor state ×2 | `state_size = 2*4 = 8`          | `2*indexer_head_size` |

"×2" is literal: each compressor state is **two** f32 tensors, `kv` and `score`,
both `[n_embd_state, state_size, n_stream]` and both always f32 regardless of
`type_k`. The raw base half is allocated for generic ISWA bookkeeping and the
header says so outright: "DSV4 raw attention only uses the SWA half of
`kv_raw`."

Two consequences the old prose hid. **`state_size == 2*ratio` is what makes a
compressor overlapping, and only CSA and LID are** — `hca_state` gets
`state_size == ratio`, so HCA pools a single non-overlapping block. And **the
LID plan is built from the same parameters as the CSA plan**: the
`llama_kv_cache_dsv4_context` constructor calls `dsv4_build_comp_plans` once per
tier, and the LID call reads its own state and cache, whose ratio (4), overlap,
state size (8) and row count equal the CSA ones on V4, with the same
`pad_blocks = true` — so the two plans are equal. Only the row widths differ.

### The per-ubatch plan

`dsv4_build_comp_plan` is the whole state machine. Per token, at absolute
position `pos`:

```text
state_pos[i]  = pos % ratio                 // APE row id, gathers attn_comp_ape
n_visible[i]  = (pos + 1) / ratio           // FLOOR — completed blocks only
plan.n_kv     = max(GGML_PAD(max_i n_visible[i], 256), 256)
```

The compressor state is a **ring of `state_size` rows** indexed
`pos % state_size`, and `state_persist_{src,dst}_idxs` carry one entry per
distinct ring row the ubatch touches, keeping the highest `pos` when several
tokens collide (lines 496-505) and sorted by destination (line 576) so the write
order is deterministic.

A compressed row is committed **only on a block boundary**,
`(pos + 1) % ratio == 0` (line 507), to cache row `pos / ratio`, with
`state_write_pos = pos + 1 - ratio` — the block's FIRST position, which is what
the compressed row then ropes at.

`state_source_idx` (lines 461-476) is the join that makes this work. It
addresses a graph-local tensor laid out
`[persistent_state | current_ubatch_scratch | sentinel]`:

- `pos < 0` → `state_rows + n_tokens`, the appended zero/`-inf` sentinel row;
- `pos` present in this ubatch → `state_rows + i`, the scratch row;
- otherwise → `stream_off + pos % state_size`, the persistent ring row.

For the overlapping compressors the reads are collected into **two contiguous
halves** — every block's previous-window indices, then every block's
current-window indices (lines 565-572) — which is exactly how
`build_overlap_compressed_kv_from_state` slices them back apart
(`deepseek4.cpp:463-489`). Getting that concatenation order wrong swaps the two
halves of every pooling window and still runs.

The pooling itself (the same four lines in
`build_overlap_compressed_kv_from_state` and in the HCA variant) is
**per-channel softmax over the WINDOW axis** — the `ratio` (or `2*ratio`) cached
rows a block pools — not over the feature axis: values and scores are both
permuted so the window index becomes the fast axis, `soft_max` runs, and
`sum_rows` collapses it. Then RMS-norm by `attn_comp_norm`, rope the
`[nope | rope]` tail at `compress_rope_base`, and write.

### ✓ LANDED at the op level (2026-08-13), emitted for HCA since slice S6

`Op::CompressPool` on CPU + Vulkan + Metal, one op for the four ggml nodes both
compressor variants share once their gathers have diverged (the pair of
`ggml_permute`+`ggml_cont`s, the `soft_max`, the `mul` and the `sum_rows`).
`values`/`scores` arrive `[blocks, window, n_embd]` and the permutes are folded
into the op's indexing, so infr pays none of the reference's two `ggml_cont`s of
the full permuted tensor. `window` is the op's name for what is `DSV4_HCA_RATIO`
on an HCA layer and `2*ratio` on the overlapping CSA/LID one, which is why one
op serves both.

Verified in `seam_op_parity.rs`'s `compress_pool_*` against a from-definition
f64 reference over windows 4 / 8 / 128, `blocks` 1 and >1, and an `n_embd` that
is not a multiple of a workgroup. Four deviations were injected into the CPU arm
and shown to go red; two are worth carrying forward:

- **Softmaxing the feature axis runs and looks fine.** It stays finite, keeps
  the output shape and lands in the right order of magnitude — it moved the
  answer by ~14× the output scale, but nothing downstream would have said so.
  This is the whole reason the pooling is one op rather than four generic ones.
- **The `-inf` sentinel does NOT by itself expose a missing max-subtract.**
  `exp(-inf)` is exactly `0.0`, so the naive `exp(s)/Σexp(s)` is algebraically
  the same answer on a window with SOME sentinel lanes. It breaks in exactly two
  places, and both are now test cases: scores large enough for `exp` to overflow
  f32, and a window that is ENTIRELY `-inf`.

That last case is `0/0`. **infr writes `0.0`; ggml produces `NaN`** — its
`ggml_vec_soft_max_f32` computes `exp(-inf − -inf)` and scales by `1/NaN`,
caught only by an `assert(sum > 0.0)` that release builds compile out. The
deviation is deliberate: zero is the value the sentinel's own zero `values` make
meaningful, a NaN cannot be told from a real defect once it has spread, and
three backends can be tested to agree on `0.0` where `NaN != NaN` makes a parity
assertion vacuous.

### The four boundary conditions

Each is a place where a plausible implementation runs and is wrong.

1. **A partial block at the end of a prefill is invisible, and is never
   committed.** `n_visible` floors, and the commit is gated on
   `(pos + 1) % ratio == 0`. Tokens in a trailing partial block are recalled
   through the raw sliding window alone; their compressor-state rows persist and
   the block completes on a later ubatch. An implementation that ceils
   `n_visible`, or that flushes the partial block at the end of a prefill,
   exposes a row built from a half-filled window.

2. **The compressed half is always in the graph, even before any block
   completes.** `dsv4_build_comp_plan` ends with
   `plan.n_kv = max(GGML_PAD(plan.n_kv, 256), 256)`, so `n_kv` is never 0 and
   the compressed mask, and with it the compressed branch, exist on every
   ubatch; a ubatch in which no token has completed a block — any prefill
   shorter than 128 tokens on an HCA layer, shorter than 4 on a CSA layer — gets
   an all-`-inf` compressed half. (Earlier pins skipped the branch when `n_kv`
   was 0; that is no longer the reference.) An all-masked half weighs exactly
   zero, so infr may skip the segment when every `n_visible` is 0 and compute
   the same numbers; `dsv4_plan.rs` reports the unpadded width for that reason.

3. **Padded `n_kv` versus per-token visible length.** `plan.n_kv` is padded to
   256 so the graph shape does not change at every block boundary, and the mask
   is a plain per-token prefix:
   `data[i*ne0 + j] = j < n_visible[i] ? 0 : -INFINITY`
   (`llama-graph.cpp:659-681`). Rows in `[n_visible[i], n_kv)` therefore cover
   committed-but-not-yet-visible data and never-written zeros alike, and both
   are masked identically. A token whose `n_visible` is 0 while others in the
   ubatch are larger gets an **all-`-inf` compressed half** and must survive on
   the raw half plus the attention sink — which is exactly why the sink joins
   the softmax max as well as the denominator.

4. **Dummy commits to the last row, on every tier.** A dummy commit writes
   `cache_off + kv_size - 1` — the cache's LAST row — at rope position 0,
   sourced from the first token's state row repeated, purely so the compress and
   write ops keep their place in the graph. It is garbage, safe only because
   `n_visible < kv_size` always keeps it masked. Two rules add one, selected by
   `dsv4_build_comp_plan`'s `pad_blocks` argument:
   - **CSA and LID (`pad_blocks = true`)** pad each sequence's commits up to the
     ubatch's block count `ceil(max(1, n_seq_tokens)/ratio)`. `init_batch`
     splits with `split_equal`, so for one sequence `n_seq_tokens` is the whole
     ubatch. Contiguous positions complete that many blocks or one fewer, so
     this adds at most one dummy; a sequence two or more blocks short is refused
     ("DSV4 CSA sequence positions are not contiguous").
   - **HCA (`pad_blocks = false`)** adds one dummy when the ubatch commits
     nothing at all (`!pad_blocks && state_write_idxs.empty()`).

   Dummies are appended after every real commit, in the write vectors and in
   each read half, so a consumer that writes only the real commits takes a
   prefix.

### Two corrections to what this document said about V4's indexer

Both are contradicted by the source, and both would produce silent wrongness.

- **V4's indexer ropes NORM, not NEOX.**
  [Stage 3](deepseek.md#stage-3--deepseek32-v32) makes much of V3.2's indexer
  being NEOX-hardcoded while the main rope is NORM. V4 does **not** inherit
  that: `build_lid_top_k` ropes `indexer_q_pe` with the graph's `rope_type`
  (`deepseek4.cpp:555-557`), and `llama_model::rope_type` puts
  `LLM_ARCH_DEEPSEEK4` in the NORM group (`llama-model.cpp:2530`). Every V4 rope
  call site — q, kv, both compressors, the indexer — is NORM. The
  `hparams_lid.rope_type = LLAMA_ROPE_TYPE_NEOX` at
  `llama-kv-cache-dsv4.cpp:1063` is dead: it feeds only the KV-shift path, and
  `llama_kv_cache_dsv4::get_can_shift()` returns `false`.
- **V4's indexer head layout is `[nope | rope]`** — the opposite of V3.2's, and
  the same order as V4's own q and kv heads. `indexer_q_nope` is the view at
  offset 0, `indexer_q_pe` the view at `row_size(nope)`, concatenated in that
  order (`deepseek4.cpp:546-560`).

### What the Hadamard rotation actually gates

`attn_rot_k` is normally on only for a quantized KV cache, but
`llama-kv-cache.cpp:346-356` force-enables it when the arch is DEEPSEEK32,
DEEPSEEK4 or GLM_DSA **and** `n_embd_head_k_full == indexer_head_size` — which
is true for the LID cache by construction (`hparams_lid` sets both, lines
1059-1062) and generally false for raw/CSA/HCA. That matters because
`build_attention`'s CSA dispatch is guarded on `inp_dsv4->get_lid().k_rot` being
non-null (`deepseek4.cpp:1053`): the guard passes for the reason above, but it
is keyed on a quantisation artifact rather than on anything semantic. The
rotation itself is orthogonal and applied to both sides of every dot product, so
an unquantised port skips it entirely — as
[stage 3](deepseek.md#stage-3--deepseek32-v32) already does.

**Re-read at `5676dfbe0` for the HCA tier (slice S6).** The rule now lives in
`llama_kv_cache`'s constructor (the `attn_rot_k` / `n_rot_k` block before
`init_rotation`): K is rotated when rotation is not disabled
(`LLAMA_ATTN_ROT_DISABLE`, `llama_model_set_attn_rot`), the cache has heads,
`type_k` is quantized and `n_embd_head_k() % 64 == 0`; or, for these DeepSeek
arches, when the cache's `n_embd_head_k_full` equals `indexer_head_size`. Each
V4 tier is its own `llama_kv_cache` with its own hparams, and only the LID cache
sets its head width to the indexer's. So at f16 neither the raw nor the HCA
cache is rotated — V4-Flash's head is 512 against an indexer width of 128, the
oracle fixture's 48 against 128 — and infr's unrotated f16 caches compute the
reference's function exactly. At a quantized `type_k` whose head width is a
multiple of 64 (q8_0 or q4_0 on V4-Flash's 512; never the fixture's 48) the
reference rotates the query, the raw row, the compressed row and the attention
output, and infr does not: the same function in exact arithmetic, but the
quantization error lands on rotated values there and on raw ones here. That
precision difference is unmeasured (`docs/backlog.md` § B-DSV4-WIRING).

Budget stage 4 accordingly, and do not start it until stages 2–3 are solid.

## Open questions — V4 only

These were items 2 and 9 of the DeepSeek plan's
[open questions](deepseek.md#open-questions--check-these-before-trusting-the-above);
the numbers are kept so that citations of "open question 2" and "open question
9" still resolve.

**Open question 2.** **ggml type ids in V4 GGUFs** — ✓ RESOLVED for the shipped
V4-Flash file: it opens and every tensor loads (`backlog.md` § B-DSV4-REAL). A
new V4 quant outside `ggml_type_to_dtype` would still fail at open and need a
new `DType`, `block_spec` and `dequant_block` arm; the i2_s commit `dbc8431` is
the template.

**Open question 9.** **llama.cpp's V4 support is young.** Its model-type
detection for V4 is a stub where both branches return `UNKNOWN`. Treat the
reference as possibly buggy rather than authoritative. Seen at `5676dfbe0`: a V4
file with no ratio-4 layer kills the process with an integer division by zero
while the lightning-indexer cache is built, and `hyper_connection.count` must be
4 (`deepseek-v4-oracle.md`, "The synthetic llama.cpp oracle").

## What was not covered

- The **DSpark speculative module** (`dspark_block_size`,
  `dspark_target_layer_ids`, `dspark_markov_rank`). It is a separate head over
  V4's last three layers and does not appear in the graph builder at all. `infr`
  has MTP machinery (`docs/models/mtp.md`) that may host it; not investigated.

## Related pages

- [deepseek-v4-oracle.md](deepseek-v4-oracle.md): "llama.cpp over the synthetic
  file", "The synthetic llama.cpp oracle", "Slice S7: what the oracle found, and
  what breaking it showed" and "Batched prefill: oracle numbers and what
  breaking it showed".
- [deepseek-v4-prefill.md](deepseek-v4-prefill.md): "Batched prefill" and
  "Layer-major prefill on the CPU".
