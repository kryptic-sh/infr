# DeepSeek V4 (`deepseek4`, V4-Flash / V4-Pro)

The reference for the `deepseek4` architecture: what it computes, how infr emits
it, what binds the emit, and what is verified against what. Stages 0 to 3 (V1 to
V3.2) are [deepseek.md](deepseek.md); "stage 2" and "stage 3" below name those.
The maths is read out of llama.cpp at the pin given there, and what is still to
build for V4 (the real-file oracle, the GPU backends, the performance work) is
[deepseek-v4-compressed](../plan/deepseek-v4-compressed.md).

## Status

Every V4 layer tier generates on the CPU backend, under either routing. The
ratio-0 tier runs on CPU and Vulkan; the ratio-128 (HCA) and ratio-4 (CSA) tiers
run on the CPU and match llama.cpp there on synthetic files
([deepseek-v4-oracle.md](deepseek-v4-oracle.md)). A compressed layer on a GPU
backend is refused by name.

**What a V4 file needs to run now:** the CPU backend (`--dev cpu`) and RAM for
its weights. The shipped V4-Flash Q2_K_S is 98.6 GB, which a 64 GB machine
cannot hold; a run pages it from disk through the host weight arena, one routed
expert at a time. The CPU prefills a V4 prompt in chunks of many positions per
graph, as it does every other model
([deepseek-v4-prefill.md](deepseek-v4-prefill.md)); the GPU backends prefill one
position per graph.

The shipped file has run on the CPU since 2026-11-16 and answered two prompts
coherently; nearly all of its decode time is expert reads from disk, and its
timings are in [perf/cpu.md](../perf/cpu.md), "DeepSeek-V4-Flash Q2_K_S". No
number it computes has been checked by any oracle: llama.cpp cannot load it on
this machine.

The compressed caches default to f16 (what the oracle checks); a quantized KV
format is an explicit opt-in, unverified against the reference, which
Hadamard-rotates those rows before quantizing them (see "What the Hadamard
rotation actually gates").
[deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) says what is left.
No layer of the SHIPPED V4-Flash file is both ratio-0 and bias-routed.

## What V4 changes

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
8. **Hash-routed MoE** on the first `hash_layer_count` layers.
9. **`sqrt(softplus)` gating**, mandatory (`MoeGating::SqrtSoftplus`, there
   since stage 2).
10. **Per-layer SwiGLU clamping**, with V4 clamping the gate **pre-SiLU** where
    every other arch clamps post-SiLU.

No dense-lead layers, no NextN.

**Loading.** A `deepseek4` GGUF registers, parses into a `Config` — including
the per-layer `compress_ratios` array, the per-layer SwiGLU clamps and the
mandatory sqrt-softplus gating — and loads every tensor, with each layer's set
chosen by its ratio and its hash/bias routing. `Config::deepseek2` is FALSE for
V4 (unlike V3.2, which genuinely is V2 plus an indexer); every reader of that
flag was enumerated and is MLA-specific. `wpush` declares every tensor `wload`
uploads, the compressor's and the indexer's included (`Dsv4W::comp`, after the
hyper-connection triples, in upload order). A hash-routed layer's
`ffn_gate_tid2eid` occupies the SAME slot of the upload order that a bias-routed
layer's `exp_probs_b` does, and `wpush` pushes exactly one of the two.

## The ratio-0 layer emit

The `MixerW::Dsv4` emit (`seam/runner/dsv4.rs`) emits, per layer:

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
streams back into `hidden` for `output_norm`. Design points:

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
- **K and V are one cache.** `kv_row_elems` answers `(head_dim, 0)` for it and
  the CPU attention takes one guard at a time, so the same id binds as both
  `k_cache` and `v_cache`.

Two things outside the emit move with it:

- **Vulkan's `Op::Linear` takes `w_off` on an F32 weight**, by shifting the
  weight's `bufferDeviceAddress` base rather than adding a push field — every
  float GEMV here already addresses its weight by pointer, and `w_off` is
  row-aligned, so the slice IS a shifted pointer. F16 stays refused (four more
  call sites, an alignment obligation, and no caller). Without this the grouped
  output projection could not run on Vulkan at all with an f32 `wo_a`.
- **V4 is excluded from the record-once decode replay tape**, exactly as
  `deepseek2` is. Its ops have no dyn twins, so the adapter's `decode_eligible`
  is false; were the tape taken, it would be executed STATICALLY with `pos = 0`
  baked into every `WriteKv` and `Attention` — every token writing its KV to row
  0 and attending only itself. Measured before the exclusion: the CPU-vs-Vulkan
  cosine fell 1.0 → 0.95 → 0.67 over prompt lengths 1, 2, 3, while a
  `sliding_window = 1` model (where attending only your own row IS correct)
  stayed exact and hid it.

The GPU coverage is deliberately narrow, because each new capability lives in
ONE kernel rather than across the whole tier ladder;
[`dsv4-attention-primitives`](../backlog/dsv4-attention-primitives.md) says
exactly which shapes are refused and what a perf pass would need.

## Attention primitives

The op-level pieces V4's attention needs, on CPU, Vulkan and Metal, with parity
tests in `crates/infr-llama/tests/seam_op_parity/` and
`crates/infr-metal/tests/parity/`:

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
   Vulkan's `w_off` is refused on the f16 fallback (the F32 case is above).

## Hash routing and the SwiGLU clamp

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
  the LIMIT, not with how far the gate reaches below zero.
  `seam_op_parity/elementwise.rs`'s `swiglu_clamp_orders_are_distinguishable`
  asserts both halves of that.
- Only the gated SiLU/GELU forms carry it (llama.cpp clamps in its
  `LLM_FFN_SILU` arm); a clamped `Activation::Sigmoid`, and a clamp alongside
  llama4's `weight_before` (which would clamp the already-weighted values), are
  refused on every backend rather than silently approximated. On Vulkan the
  strided `gelu_mul_off` and `mul_sigmoid` push the clamp words as zero, so the
  adapter refuses a clamp there; V4 is SiLU and needs neither.

**Hash-routed MoE.** A layer below `hash_layer_count` takes its experts from its
own `blk.N.ffn_gate_tid2eid` — an i32 `{n_expert_used, n_vocab}` table indexed
by TOKEN ID — instead of the router's top-k. `expert_ids: Option<TensorId>` on
`Op::MoeFfn` is the `[rows, n_expert_used]` I32 selection already gathered from
that table, i.e. llama.cpp's `selected_experts_in`. Supplying it changes, read
off `build_moe_ffn`, **only the selection**:

- The router matmul still runs and the gating function still produces `probs`.
  The routing WEIGHTS stay `ggml_get_rows(probs, selected_experts)` — the
  router's own sqrt-softplus probability at each hash-chosen expert, then
  `norm_w` and `w_scale` exactly as on a top-k layer. **They are not uniform**;
  the uniform `1/n_used` reading is asserted to differ and shown to fail.
- `ggml_argsort_top_k` is skipped, and with it everything that only feeds
  `selection_probs`: `exp_probs_b` and the group masking. llama.cpp nulls
  `exp_probs_b` on a hash layer for the same reason, so the two are refused
  alongside `expert_ids` instead of being computed and discarded. Every backend
  branches around the selection rather than overwriting it.

The gather that produces the selection is **`Op::GatherI32`** — `ggml_get_rows`
on an integer table: `dst[r, :] = table[ids[r], :]`, values copied, no dequant
and no scale. CPU interpreter arm plus `gather_i32.comp` on Vulkan and
`gather_i32` on Metal, which has no test there
([deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) S9).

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
  than two. `Recorder::vkb` asserts the range against the device's limit; a
  table past it would need a `-DSTREAMED` twin, which does not exist.
- **The token-id Input is declared for the gather's sake too.** It exists under
  `gpu_embed` (the on-device embed gather), which gates on a `token_embd` dtype
  the gather kernels cover — and a model can fail that and still be hash-routed.
  `build_graph` therefore declares the ids whenever a hash-routed layer is in
  the span, and `hidden` stays an Input unless the EMBEDDING really is gathered
  on-device. Both binds live in one place (`bind_step_input`) so the per-token
  and record-once paths cannot drift.
- **No host round trip is added.** V4 is excluded from the record-once replay
  tape and from the chained decode, so every V4 step already goes through the
  per-token loop, where the host has just fed `cur[pos]`; the gather's input is
  the same 4-byte id upload that path already does (or, under `gpu_embed`, the
  identical buffer the embed gather reads).
- **Declined 2026-08-13 (`613c2d1e`).** The host-gather alternative was
  reconsidered and declined again. The token ids ARE host-known on every V4 path
  today (V4 takes neither the record-once tape nor the chained decode, so every
  step goes through the per-token loop where the host has just fed `cur[pos]`),
  so a host gather would have worked with no new kernel. Declined because it
  needs one extra graph Input and one extra per-step upload PER HASH LAYER, a
  host dequant of every table, and because it would have to be undone the moment
  V4 gets a GPU-resident decode — where the sampled id never reaches the host.
  The device gather costs one small shader and reuses the ids Input that already
  exists.
- **The table's shape is validated, not clamped.** `generate_dense_backend`
  refuses a `ffn_gate_tid2eid` that is not `expert_used_count * vocab` entries,
  because the gather indexes it by token id with no bounds clamp — the same
  contract `Op::EmbedGather` reads `token_embd` under.

## What a compressed layer computes (V4-Flash)

Read from llama.cpp at `5676dfbe0` (`src/models/deepseek4.cpp`,
`src/llama-kv-cache-dsv4.cpp`, `src/llama-graph.cpp`, `src/models/models.h`) on
2026-11-16. Statements marked **[I]** were inferred, not read. Cite functions,
not lines: both reference files grow.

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
is cleared. infr needs no 256 padding, and its compressed caches are not always
f16: `llama_kv_cache_dsv4` builds every tier with the session's `type_k`, and
infr's `check_attention` requires the compressed segment to share the raw
cache's dtype, so they take `k_fmt`.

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
  the tail of the head. `Config::dsv4_compressed_rope_divisors` builds the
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

## The compressed tiers in the emit

### Both tiers

**The emit** (`seam/dsv4_emit/`, called by the runner's V4 arm between the raw
cache write and the attention) follows `build_attention_impl`. Every rope of a
compressed layer — query, raw kv row, the backward de-rope and each compressed
row — runs at `compress_rope_theta` with the YaRN divisors
(`Dsv4Rope::for_layer`; the divisors ride the `yarn_ff` Input, which V4 has no
other use for), while ratio-0 layers keep the plain rope. The commit lands
before the attention, so the token that completes a block attends it. Per-step
i32 inputs (APE ids, gather indices, block positions) are declared by `Dsv4Tier`
once per graph and uploaded at each bind site (`upload_step_i32`); the
record-once decode tape never takes a graph that has any. Real commits only: a
step that completes no block emits none of the commit ops, which changes no
number, because the reference's dummy commit writes a row no token can see
before a real commit overwrites it.

`Dsv4Tier::compress` is the one compressor emit both tiers share: state rows
`coff · width` wide, the gathers by `Op::GatherRows` with the plan port's
`gather_read_idxs()`, `Op::CompressPool`, the norm, the rope of the row's last
`rope_dim` dims at the block's first position (`state_write_pos`) and ONE
`WriteKv` (a contiguous sequence commits consecutive rows). The source is
`[ring | this graph's rows]`, assembled with copies (the ring is an f32 Input,
and `Op::GatherRows` must read an op-produced tensor). The step's rows are then
persisted into the ring (`state_persist_*`, in runs consecutive on both sides),
AFTER the commit has read it.

### HCA (ratio 128)

- `kv = attn_compressor_kv·x` and
  `score = attn_compressor_gate·x + ape[pos % 128]`, the APE row gathered with
  `Op::EmbedGather` by a per-step id input, so the scores carry it before
  anything reads or persists them;
- each block's 128 rows are gathered and pooled by `Op::CompressPool`
  (window 128) and normed by `attn_compressor_norm`;
- the attention gets `comp: Some { cache, len: n_visible_max, ratio: 128 }`, or
  `None` while no block is visible to any row.

### CSA (ratio 4) and its indexer

The CSA tier runs the compressor twice per layer, with the overlapping window:

- the CSA compressor at `head_dim` with `attn_compressor_*`, and the LID
  compressor at `indexer_head_size` with `indexer_compressor_*`, each into its
  own cache and ring, from one plan (the reference builds the two plans with
  identical parameters, and the caches and rings have equal row counts);
- a state row is twice the compressor's width: kv and score rows `kv·x` /
  `gate·x + ape[pos % 4]`, both `2·width` wide, the APE added before anything
  reads or persists them;
- each block pools a window of 8 slots: its previous 4 positions' FIRST halves
  (channels `[0, width)`), then its own 4 positions' SECOND halves (channels
  `[width, 2·width)`), gathered by two `Op::GatherRows` into one window (real
  blocks only, so the plan's dummy entries are cut from each half); a position
  before the sequence start reads the sentinel (value 0, score `-inf`, the
  gather's fill for the `-1` that `gather_read_idxs()` writes), so block 0 pools
  its own positions alone;
- `Op::CompressPool` at window 8, the norm, the rope of the row's last
  `rope_dim` dims at the block's first position (the reference's `n_rot()` is
  the model's rope width for every head, the LID row's included: 64 of 128 on
  V4-Flash, 16 of 128 on the oracle files), one `WriteKv` per cache;
- an odd indexer key width, or on a ratio-4 layer one narrower than `rope_dim`,
  is refused by name at load (`Config::from_gguf`, which also refuses zero
  indexer dimensions).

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

**Exact-zero indexer scores are an implementation-defined tie.** A block scores
exactly 0 when every indexer head's dot with it is negative (the ReLU), which
with the canonical fixture's 4 indexer heads happens to one block in sixteen;
two such blocks competing for the last kept slot are a tie that llama.cpp breaks
by `std::partial_sort`'s order and infr toward the lower index. On the first
`csa` oracle file this moved 9 selections in 131 tokens and, through them, the
logits by 3.4e-3. No weight noise can expose it (a negative dot stays negative),
so the regenerator's robustness check could not see it. The `csa` oracle file
therefore has 16 indexer heads (the real file has 64), which leaves no exact
zero among the scores that decide a selection over the whole run.

## Buffers and rewind

**Buffers.** `seam::dsv4_comp_bufs` is the one geometry, for allocation,
declaration, fork, reset and every estimate: per HCA layer the compressed cache
(`ceil(ctx/128)` rows of `head_dim`, in the raw cache's format, which the CPU
attention requires) and the ring's kv and score halves (f32, 128 rows of
`head_dim`); per CSA layer the CSA cache and ring (8 rows of `2*head_dim`) and
the LID cache and ring at `indexer_head_size`. Allocated in
`generate_dense_backend`'s cold init and in `SeamKv::fork` (`SeamKv::cbufs`,
geometry-checked against the source, so multi-session serving gets them through
`fork`), declared as graph Inputs and bound in `bind_layer_io`, priced in
`kv_bytes_estimate_fmt` (which the VRAM fit, the CPU RAM fit, the `--ctx` clamp
and the live re-clamp all read) and listed one entry each in the KV allocation
guard (`dsv4_comp_allocs`, from the runner and `kv_floor_alloc_bytes`).
`kv_row_align_ok` holds the compressed rows to the 32-element block rule too,
and `kv_turbo_align_ok` holds TurboQuant to every compressed row. Pinned by
`kv_footprint_of_deepseek4_flash_counts_its_compressed_tiers`: at the V4-Flash
geometry and 4096 tokens of f16, 220 741 976 bytes, of which 40 386 560 are the
compressed tiers.

**Recorded 2026-11-24 (`bea1cf0c`): the device memory allocations one Vulkan
session slot makes, each KV buffer being its own `VkDeviceMemory` counted
against `maxMemoryAllocationCount`.** Per slot, read in code (`kv_slot_allocs`):
two per layer, plus three per V4 HCA layer and six per CSA layer, plus two per
recurrent layer's snapshot. DeepSeek V4-Flash (43 layers: 2 ratio-0, 21 CSA, 20
HCA) is the largest in the codebase: 2 x 43 + 20 x 3 + 21 x 6 = 272.

**No partial rewind.** `Config::has_unrewindable_state` (recurrent state, or a
V4 compressed layer) is true for a V4 file with a compressed layer, as for
qwen35 and LFM3, and every caller that would truncate a session reads it: the
runner's prefix-reuse arm (a turn reuses the session only when its prompt
extends exactly what the session holds, and otherwise zeroes the rings and
re-prefills from position 0), its SWA-ring fallback and debug assertion, the
`cached.clear()` backstop, and `SeamKv::seed_from` (a no-op, so a forked serve
slot re-prefills). Audited and left alone: the prefill-boundary snapshot
(`snapshot_delta` covers recurrent layers only, so a V4 session has no snapshot
to resume from), `dense_multi_gpu_guard` (V4 is MoE, refused before) and
speculative verify (MoE models are refused there, `qwen35moe` aside — and no V4
file is one). The record-once tape excludes V4 by name, and a graph with
per-step inputs is never replayed. Batched prefill reaches V4 on the CPU
([deepseek-v4-prefill.md](deepseek-v4-prefill.md)).

The invariant this keeps: every ring row and compressed row a graph reads was
written since the last reset by the one contiguous sequence the session holds.
An extending turn does read rows earlier turns wrote — a block that straddles
two turns pools ring rows the first one persisted — but every other turn resets
first. Within the sequence a compressed row is read only once its block is
committed (the segment's `len` is the graph's widest visible count, and the
attention masks each row to its own `(pos+1)/ratio`), a block pools only
positions from its first to the one that completes it, and a position below 0 is
never read from a buffer (HCA reads none; the CSA and LID compressors read block
0's previous window as the sentinel, which the gather writes from its fill:
value 0, score `-inf`). That is why the reset zeroes the rings but not the
compressed caches, where the reference's `clear_compressed` zeroes both.

**One sequence per session.** `build_dsv4_comp_plan` refuses a ubatch of several
sequences (as the reference does for one stream) and none of the rollback
(`n_rs_seq`) planes are ported, so a V4 session cannot roll back a speculative
draft; it re-prefills instead. Parallel serving forks one session per slot,
which this covers. A multi-stream graph would need per-sequence ring and cache
offsets and the per-sequence block padding.

**Decided 2026-11-16 (`c0bd942e`).** **The reset does not zero the compressed
caches**, where llama.cpp's `clear_compressed` does. Why that is safe is the
invariant above. Zeroing a CSA cache costs a context-sized upload per new prompt
(`runner::slot_start::zero_unrewindable_state` has the argument). Decided, not
an oversight; revisit if a path ever reads a compressed row past a row's own
`(pos+1)/ratio`, or resumes a session without that reset.

## Compressed layers on the CPU

The CPU's compressed layers cost what they use. `Op::Attention` attends only the
compressed keys whose top-k bias is finite — a key at `-inf` is skipped before
its dot, as llama.cpp's `ggml_compute_forward_flash_attn_ext_f16_one_chunk`
skips it — and converts to f32 only the cache rows some query keeps (at most
`top_k` per row at f16 or f32; every visible row on an HCA layer, which has no
bias). `Op::LightningIndexer` splits one row's keys across the pool, dots four
query heads against four keys at a time (`dot_mn`), and keeps the top-k by a
partial selection. A scoring task has a minimum amount of work, because a first
cut that split the synthetic file's tiny keys over the pool cost more than it
saved.

**Output bits do not depend on any of this.** A skipped key's exponential is
exactly 0, so the max, the denominator (summed in key order) and the weighted
sum are what they would be without the skip; each kept key's dot is the same
`dot` (`dot_n` and `dot_mn` equal it bit for bit); each indexer score sums the
heads in the same order; and the selection keeps the same keys in the same
order, ties to the lower index, a row with a NaN score handed to the plain scan.
The synthetic V4 file's logits after 64, 256 and 512 tokens have the same digest
with and without them. Two inputs differ from a plain scan: a NaN or infinity in
a masked compressed row never reaches the output (it is never read, as in
llama.cpp), and a weighted sum that a plain scan leaves at `-0.0` can come out
as `+0.0`.

The costs are measured in [perf/cpu.md](../perf/cpu.md), "DeepSeek V4 CSA layer
on the CPU" (`crates/infr-llama/tests/dsv4_cpu_bench.rs`, synthetic and
op-level; the real file's per-token cost is disk-bound and was not broken down
by op). What dominates is the attention's 64 heads each reading the same kept
rows ([deepseek-v4-compressed](../plan/deepseek-v4-compressed.md),
"Performance").

## Contracts the emit keeps

What binds the emit and every later change:

- **The gather sentinel contract.** A negative index in `Op::GatherRows` is the
  fill; an index at or past the source rows is an error, which the CPU refuses
  and the GPU kernels (which cannot see index values when recording) write as
  the fill. `Dsv4CompPlan::gather_read_idxs` hands the emit the reads with the
  sentinel already `DSV4_GATHER_SENTINEL` (`-1`). The reference's sentinel is a
  position (`dsv4_append_zero_row`, `state_read_idxs`), which `dsv4_plan.rs`
  reproduces. Declined: "index == source rows is the sentinel" everywhere,
  because a source with spare rows would read a real row where the sentinel was
  meant. The op reads one source tensor, which must be an internal tensor, so
  the emit assembles `[persistent state | this step's rows]` with copies. The
  from-definition parity test of `Op::GatherRows` covers the fill, the grouping
  and the column offset, and goes red on a swapped column offset.
- **`Op::Attention::comp`** (`CompSegment { cache, len, ratio, bias }`; key
  `j < len` is visible to row `t` iff `j < (pos+t+1)/ratio`) requires
  `key_bias: None` and a causal or sliding-window mask (`check_attention`).
  Vulkan runs it through `-DCOMP` builds of `attn_kv.comp` (f16 caches, head dim
  up to 512, static recording only); Metal runs it (`attention_comp`).
  CPU-vs-Vulkan op parity runs at head dim 48 and 512. Declined: copying both
  segments into one scratch cache.
- **`Op::LightningIndexer`'s `block_ratio`** (1 keeps V3.2 bit for bit); the V4
  emit passes the LID cache as `k_cache`, `kv_len = n_visible_max` and
  `top_k = min(kv_len, 512)`. The Hadamard rotation of the LID compressor and
  the indexer query is skipped on both sides (one orthogonal transform each
  way); 2 of 432 selections differ from llama.cpp's at f16-scale near-ties (see
  "What the Hadamard rotation actually gates").
- **No scatter is needed [I]:** committed rows are consecutive and the persisted
  ring rows are at most two contiguous runs.
- **One-layer `hc_mult = 1` from-definition check:** llama.cpp asserts
  `hc_mult == 4`, so `hc_mult = 1` cannot be checked against it.
  `synthetic_deepseek4_hc1_ratio0_matches_definition`,
  `synthetic_deepseek4_hc1_csa_matches_definition`, and
  `synthetic_deepseek4_hc1_hca_matches_definition` (in
  `crates/infr-llama/tests/synthetic_deepseek2/deepseek4_hc1.rs`) build
  one-layer `hc_mult = 1` synthetic fixtures for each tier and check every
  prefill and decode position's logits on `infr-cpu` (F32 and default F16
  caches) against a host computation written from the mathematical definition,
  alongside the stand-alone compressor op tests.
- **No self-blessed lock on the ratio-0 logits.** A temporary test once wrote
  the bit patterns of four ratio-0 fixtures (`PROMPT`; windows 1 and 3 at a
  40-token prompt; hash-routed) on CPU, Vulkan0 and Vulkan1, and a changed tree
  reproduced all twelve exactly; no permanent lock was added, because
  `docs/testing/synthetic-models.md` rule 2 allows a synthetic golden only when
  it is blessed against an external oracle, and these values would be
  self-blessed. The oracle-blessed V4 lock is llama.cpp's logits over the
  synthetic file, scored in CI ([deepseek-v4-oracle.md](deepseek-v4-oracle.md),
  "The synthetic llama.cpp oracle").
- **The attention and indexer ops were checked unchanged by a one-off.** When
  `Op::Attention::comp` and `Op::LightningIndexer`'s `block_ratio` were added, a
  temporary test wrote the output bits of twelve `Op::Attention` shapes (causal,
  sliding window and ring, canvas, sinks, `key_bias`, both, the V4 one-cache
  shape; head dims 48 to 512; prefill and decode) and three
  `Op::LightningIndexer` shapes on CPU, Vulkan0 and Vulkan1 from the pre-change
  tree; the changed tree, with `comp: None` and `block_ratio: 1`, reproduced
  every one. Separately, the fifteen existing `attn_kv.comp` builds compile to
  byte-identical SPIR-V before and after (compiled with `build.rs`'s `glslc`
  flags and hashed). No permanent lock exists, for the same reason as above.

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

V4's indexer differs from V3.2's structurally. **There is no `indexer_attn_k`
and no `indexer_k_norm`** — the indexer keys come from the compressor, so
`index_topk` counts _compressed blocks_, not tokens. And its rope is **NORM**
with a **`[nope | rope]`** head, both the opposite of V3.2: see "Where V4's
indexer differs from V3.2's" below, which reads them off the source.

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

### The ops

Three ops on CPU + Vulkan + Metal, mirroring llama.cpp's three fused nodes:
`Op::HyperConnectMix` (`ggml_dsv4_hc_comb` plus the `pre`/`post` gate arithmetic
the reference leaves as elementwise views), `Op::HyperConnectPre`
(`ggml_dsv4_hc_pre`) and `Op::HyperConnectPost` (`ggml_dsv4_hc_post`).
`build_hc_head` is NOT a fourth op: its `output_hc_fn` is `{hc_dim, hc}` so its
`mixes` is exactly the `pre` chunk, read at the same `scale[0]` / `base[0..hc]`
indices — it is `Op::HyperConnectMix { gates: None }`. `hc_mult` is accepted in
`1..=HYPER_CONNECT_MAX_MULT` (8) and refused on the host beyond that, because
every backend holds a token's whole `hc × hc` matrix in a fixed-size array.

Resolving the warnings above, verified in `seam_op_parity/hyper_connect.rs`'s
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

This is the **largest single porting risk in the family**. Everything below is
read off `llama-kv-cache-dsv4.cpp` (1978 lines), its header, `deepseek4.cpp`'s
consumers and `llama-graph.cpp`'s input setters.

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

Two consequences. **`state_size == 2*ratio` is what makes a compressor
overlapping, and only CSA and LID are** — `hca_state` gets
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

### `Op::CompressPool`

`Op::CompressPool` on CPU + Vulkan + Metal, one op for the four ggml nodes both
compressor variants share once their gathers have diverged (the pair of
`ggml_permute`+`ggml_cont`s, the `soft_max`, the `mul` and the `sum_rows`).
`values`/`scores` arrive `[blocks, window, n_embd]` and the permutes are folded
into the op's indexing, so infr pays none of the reference's two `ggml_cont`s of
the full permuted tensor. `window` is the op's name for what is `DSV4_HCA_RATIO`
on an HCA layer and `2*ratio` on the overlapping CSA/LID one, which is why one
op serves both.

Verified in `seam_op_parity/compress_pool.rs`'s `compress_pool_*` against a
from-definition f64 reference over windows 4 / 8 / 128, `blocks` 1 and >1, and
an `n_embd` that is not a multiple of a workgroup. Four deviations were injected
into the CPU arm and shown to go red; two are worth carrying forward:

- **Softmaxing the feature axis runs and looks fine.** It stays finite, keeps
  the output shape and lands in the right order of magnitude — it moved the
  answer by ~14× the output scale, but nothing downstream would have said so.
  This is the whole reason the pooling is one op rather than four generic ones.
- **The `-inf` sentinel does NOT by itself expose a missing max-subtract.**
  `exp(-inf)` is exactly `0.0`, so the naive `exp(s)/Σexp(s)` is algebraically
  the same answer on a window with SOME sentinel lanes. It breaks in exactly two
  places, and both are test cases: scores large enough for `exp` to overflow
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
   an all-`-inf` compressed half. An all-masked half weighs exactly zero, so
   infr may skip the segment when every `n_visible` is 0 and compute the same
   numbers; `dsv4_plan.rs` reports the unpadded width for that reason.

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
     ("DSV4 CSA sequence positions are not contiguous"). `split_simple` could
     not reach that refusal; `split_equal` can, though
     `llama_batch_allocr::init` rejects a sequence with non-continuous positions
     before `init_batch` runs, so the port carries it as a guard, not as a path
     a real batch takes.
   - **HCA (`pad_blocks = false`)** adds one dummy when the ubatch commits
     nothing at all (`!pad_blocks && state_write_idxs.empty()`).

   Dummies are appended after every real commit, in the write vectors and in
   each read half, so a consumer that writes only the real commits takes a
   prefix. Dummies only land in the masked row `kv_size-1`, so no number changes
   **[I]**. Literal-vector tests of `dsv4_plan.rs` pin it: an HCA decode step
   gets one dummy at the last row; a 9-token CSA ubatch with no commit is
   refused (one block short gets one dummy); the commit count excludes dummies.

### Where V4's indexer differs from V3.2's

Both differences are read off the source, and getting either wrong produces
silent wrongness.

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

**At `5676dfbe0`** the rule lives in `llama_kv_cache`'s constructor (the
`attn_rot_k` / `n_rot_k` block before `init_rotation`): K is rotated when
rotation is not disabled (`LLAMA_ATTN_ROT_DISABLE`, `llama_model_set_attn_rot`),
the cache has heads, `type_k` is quantized and `n_embd_head_k() % 64 == 0`; or,
for these DeepSeek arches, when the cache's `n_embd_head_k_full` equals
`indexer_head_size`. Each V4 tier is its own `llama_kv_cache` with its own
hparams, and only the LID cache sets its head width to the indexer's. So at f16
neither the raw nor the HCA cache is rotated — V4-Flash's head is 512 against an
indexer width of 128, the oracle fixture's 48 against 128 — and infr's unrotated
f16 caches compute the reference's function exactly. At a quantized `type_k`
whose head width is a multiple of 64 (q8_0 or q4_0 on V4-Flash's 512; never the
fixture's 48) the reference rotates the query, the raw row, the compressed row
and the attention output, and infr does not: the same function in exact
arithmetic, but the quantization error lands on rotated values there and on raw
ones here. That precision difference is unmeasured
([`kv-hadamard-rotation`](../backlog/kv-hadamard-rotation.md)).

**The rotation is not ported.** llama.cpp rotates the LID row before storing it
as f16, and the indexer query, by one orthonormal Walsh-Hadamard matrix. In
exact arithmetic it changes no score; it changes where the f16 rounding of the
stored row lands. Measured on the `csa` oracle file over 131 tokens: with the
rotation skipped, 2 of the 432 rows where the top-k drops blocks keep a
different block than llama.cpp (both in the last layer, at positions 111 and
122, with infr's kept-versus-dropped margins 1.2e-4 and 1.8e-4); a temporary
rotation in infr made all 432 agree. Neither flip reaches the stored logits (a
last-layer selection at an earlier position feeds nothing the last position
reads). Porting the rotation is in
[`dsv4-oracle-gaps`](../backlog/dsv4-oracle-gaps.md). Every row's selection is
compared with llama.cpp's in CI
(`synthetic_dsv4_indexer_keeps_what_llama_cpp_keeps`, reading infr's through
`infr_cpu::indexer_tap`), those two rows listed as near-ties with their margins;
the regenerator refuses data with any other row whose kept and dropped scores
tie or come within 1e-3 relative. [deepseek-v4-oracle.md](deepseek-v4-oracle.md)
has the bisect.

## Where upstream's fused DeepSeek kernels live

Recorded 2026-08-11 and updated 2026-11-16, from llama.cpp's backends:

At llama.cpp `5676dfbe0` the DeepSeek ops `GGML_OP_LIGHTNING_INDEXER`,
`GGML_OP_DSV4_HC_COMB` / `_PRE` / `_POST` and `GGML_OP_TOP_K_MASK` have a case
in the CPU, CUDA and Metal backends' op switches. Vulkan has the indexer and the
three hyper-connection ops (`lightning_indexer.comp`, `dsv4_hc_comb.comp`,
`dsv4_hc_pre.comp`, `dsv4_hc_post.comp` under
`ggml/src/ggml-vulkan/vulkan-shaders/`) but no `GGML_OP_TOP_K_MASK` case; SYCL
likewise has the four but not the mask. Listed by grepping each backend's op
switch and the Vulkan shader directory, not by reading the kernels. These are
the reference kernels to read before writing or tuning infr's own
([`dsv4-hyperconnect-ops`](../backlog/dsv4-hyperconnect-ops.md) and the
indexer's Vulkan cost in
[deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) § 2).

The reference's CSA attention is sparse where flash attention is on.
`deepseek4.cpp`'s `build_top_k_mask` still expands the selected indices into a
`-inf` mask over every compressed row, but `build_csa_attention` passes
`n_kv_max` (the raw window plus the top-k count) through `build_attn_mha` to
`ggml_flash_attn_ext_set_n_kv_max`, and the CUDA and Vulkan backends compact the
mask and attend over at most that many columns (`fattn-common.cuh`'s
`use_sparse`; `flash_attn_sparse_compact.comp`); Metal has `n_kv_max` handling
in `fa_aux.metal`. Read on 2026-11-16, kernels not run. So infr's two-segment
attention (`Op::Attention::comp`), which masks rather than gathers, does more
work than the reference from position 2051 on, when a CSA row's visible blocks
first outnumber the top-k;
[deepseek-v4-compressed](../plan/deepseek-v4-compressed.md) § 2 lists gathering
the CSA top-k as its answer. The OpenCL and Hexagon backends also have cases for
these ops and were not looked at.

## The shipped V4-Flash file's tensor shapes

Recorded 2026-08-12, when the first real V4 GGUF was opened:

**A real V4 GGUF HAS now been opened** (2026-08-12) —
`ggml-org/DeepSeek-V4-Flash-0731-GGUF:Q2_K_S`, 43 layers, 1328 tensors. Every
tensor name and every shape `dsv4_model`'s formulas derive, evaluated at the
real file's hyperparameters, matches the file exactly: no missing tensor, no
extra tensor, no shape mismatch. `Config::from_gguf` and `upload_dsv4` both run
clean and the model reaches the designed compressed-layer refusal. The formulas
that were only inferred and are now MEASURED: `attn_output_a` =
`[n_head·key_length/o_groups, o_lora_rank·o_groups]`, `attn_output_b` =
`[o_groups·o_lora_rank, n_embd]`, `hc_*_fn` =
`[hc_mult·n_embd, (2+hc_mult)·hc_mult]` with a `[3]` scale, the compressor's
`coff = 2 iff ratio == 4` channel doubling, and `attn_compressor_norm` staying
`[key_length]` in BOTH tiers while `_kv`/`_gate`/`_ape` widen with `coff`.

Recorded 2026-08-13, from the same file's metadata:

Measured from the file's metadata (`block_count = 43`, `hash_layer_count = 3`,
`compress_ratios` = `[0, 0, 4, 128, 4, 128, …, 4]` over the 43 layers, then
three surplus zeros): **no layer of the real model is both ratio-0 and
bias-routed.** Layers 0 and 1 are the only ratio-0 layers and both are
hash-routed; layers 2..42 are all compressed (alternating 4/128), and layer 2 is
compressed AND hash-routed. The geometry
`kv_footprint_of_deepseek4_flash_counts_its_compressed_tiers` prices: head 512
with a 64-dim rope, indexer 64 heads × 128 with `top_k` 512, window 128,
`compress_rope_freq_base` 160000, YaRN factor 16 over 65536.

## Caveats

- **ggml type ids in V4 GGUFs.** The shipped V4-Flash file opens and every
  tensor loads. A new V4 quant outside `ggml_type_to_dtype` would still fail at
  open and need a new `DType`, `block_spec` and `dequant_block` arm; the i2_s
  commit `dbc8431` is the template.
- **llama.cpp's V4 support is young.** Its model-type detection for V4 is a stub
  where both branches return `UNKNOWN`. Treat the reference as possibly buggy
  rather than authoritative. Seen at `5676dfbe0`: a V4 file with no ratio-4
  layer kills the process with an integer division by zero while the
  lightning-indexer cache is built, and `hyper_connection.count` must be 4
  ([deepseek-v4-oracle.md](deepseek-v4-oracle.md), "The synthetic llama.cpp
  oracle").
- **What the reference's backends have at `5676dfbe0`.** Its Vulkan backend has
  `dsv4_hc_{comb,pre,post}.comp` and `lightning_indexer.comp` (no top-k-mask
  case), and its CPU and Metal backends implement the HC, indexer and top-k-mask
  ops.

## What was not covered

- The **DSpark speculative module** (`dspark_block_size`,
  `dspark_target_layer_ids`, `dspark_markov_rank`). It is a separate head over
  V4's last three layers and does not appear in the graph builder at all. `infr`
  has MTP machinery (`docs/models/mtp.md`) that may host it; not investigated.

## Related pages

- [deepseek-v4-oracle.md](deepseek-v4-oracle.md): "llama.cpp over the synthetic
  file", "The synthetic llama.cpp oracle", "Slice S7: what the oracle found, and
  what breaking it showed", "The HCA tier: what breaking it showed" and "Batched
  prefill: oracle numbers and what breaking it showed".
- [deepseek-v4-prefill.md](deepseek-v4-prefill.md): "Batched prefill" and
  "Layer-major prefill on the CPU".
- [../perf/cpu.md](../perf/cpu.md): the V4 measurements.
