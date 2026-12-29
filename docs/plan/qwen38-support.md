# Qwen3.8 and Qwen4 support

"Qwen3.8" and "Qwen4" are release names, not architectures. The open-weight
models under them land on **three different `general.architecture` strings**,
two of which infr already runs:

| Model                     | HF `architectures`                 | GGUF arch   | Params                         | infr today                                                         |
| ------------------------- | ---------------------------------- | ----------- | ------------------------------ | ------------------------------------------------------------------ |
| `Qwen/Qwen3.8-27B`        | `Qwen3_5ForConditionalGeneration`  | `qwen35`    | 27.3 B                         | **arch already supported**                                         |
| `Qwen/Qwen3.8-2.4T-A95B`  | `Qwen3_5MoeForCausalLM`            | `qwen35moe` | 2.446 T                        | arch supported, one GPU bug                                        |
| `Qwen/Qwen3.8-Flash-Next` | `Qwen4ExpForConditionalGeneration` | `qwen4exp`  | 176.9 B                        | **net-new architecture**                                           |
| `Qwen/Qwen4-35B-A3B`      | `Qwen4MoeForConditionalGeneration` | `qwen4exp`  | 35 B, plus a 20 B n-gram table | **same net-new architecture, a subset of Flash-Next; comes first** |

So this is not one port. It is one config check, one shader fix, and one large
new family — and they are independent, so they are staged that way below.
Qwen4-35B-A3B and Flash-Next differ in numbers only, so one port serves both.

Neither Qwen publishes GGUFs itself; every conversion below is third-party but
produced by llama.cpp's own `conversion/` package. Its versions differ: newer
ones [merge tensors](../models/qwen35.md#merged-tensors) that older ones keep
split, so a loader has to take both spellings.

## The evidence base

Everything in this document was read from the shipped artifacts, not inferred:

- GGUF headers pulled by HTTP range request and parsed directly (metadata KVs +
  full tensor directory) for `ggml-org/Qwen3.8-27B-GGUF:Q4_K_M`, its
  `mtp-Qwen3.8-27B-Q4_0.gguf` sidecar, and
  `unsloth/Qwen3.8-Flash-Next-GGUF:UD-IQ1_S` (shards 1 and 2).
- Diffed against the locally cached `unsloth/Qwen3.5-4B-MTP-GGUF:UD-Q4_K_XL`,
  which infr already runs.
- `llama.cpp` at `89a6a470` — `src/models/qwen4exp.cpp`,
  `src/models/qwen35.cpp`, `src/llama-arch.cpp`, `conversion/qwen4exp.py`,
  `conversion/qwen.py`.
- HuggingFace `transformers@main` `modeling_qwen3_5.py` / `modular_qwen4_exp.py`
  where the C++ was ambiguous.

---

## Stage A — Qwen3.8-27B (`qwen35`), dense

**Cost so far:** unsloth's file, which keeps the split names, loaded as it was;
ggml-org's needed the loader to split its
[merged tensors](../models/qwen35.md#merged-tensors).

This is the same dense gated-DeltaNet hybrid described in
[`models/qwen35.md`](../models/qwen35.md), at 27 B instead of 0.8 B.

### It is the arch infr already loads

Metadata from the shipped `Qwen3.8-27B-Q4_K_M.gguf`:

```
general.architecture         = qwen35
qwen35.block_count           = 64        embedding_length     = 5120
qwen35.attention.head_count  = 24        head_count_kv        = 4
qwen35.attention.key_length  = 256       value_length         = 256
qwen35.feed_forward_length   = 17408     (dense — no expert_count key)
qwen35.ssm.conv_kernel       = 4         state_size           = 128
qwen35.ssm.group_count       = 16        time_step_rank       = 48
qwen35.ssm.inner_size        = 6144
qwen35.full_attention_interval = 4
qwen35.rope.dimension_count  = 64        dimension_sections   = [11,11,10,0]
qwen35.rope.freq_base        = 1e7       rms_eps              = 1e-6
```

Normalising block indices, the **tensor-name set of a file that keeps the split
names is identical** to the cached Qwen3.5-4B's, with exactly two differences
(ggml-org's file instead holds
[merged DeltaNet tensors](../models/qwen35.md#merged-tensors)):

- the 4B has `blk.N.nextn.{eh_proj,enorm,hnorm,shared_head_norm}` — its MTP head
  is inline; the 27B ships MTP as a separate file (see below);
- the 27B has `output.weight` — it does not tie its LM head, and the `untied_lm`
  check in `seam/runner.rs` already detects the untied case, and
  `seam/runner/weight_order/model_wide.rs` loads it.

The metadata-key sets differ only by `qwen35.nextn_predict_layers` and
provenance/imatrix keys. So this classifies as **"only metadata differs"** under
[the recipe](../models/adding-an-architecture.md) — the cheapest of the three
categories.

### The shapes that look alarming are already exercised

- **`head_dim` 256 with 24 heads over hidden 5120** — 24×256 = 6144 ≠ 5120, so
  the q/k/v projections are not square. This is not a new hazard: the cached
  0.8B and 4B are the same shape class (16×256 = 4096 ≠ 2560). `key_length` is
  read as its own metadata key, never derived as `n_embd / n_head`, and weight
  shapes come from the GGUF tensor headers rather than from arithmetic.
- **48 value heads over 16 key heads (a 3× ratio)** — the DeltaNet broadcast is
  `h % nk` on every backend (`infr-cpu/src/exec/recurrent.rs`, `deltanet.comp`,
  `deltanet_chunked.comp`), generic to any ratio. The cached 4B already runs a
  2× ratio, so this is a wider case of a live path, not an unimplemented one.
- **`output_gate_type: "swish"`** in the HF config is a **dead key**. It appears
  nowhere in llama.cpp (`src/`, `conversion/`, `gguf-py/`) and nowhere in
  HuggingFace's own `modeling_qwen3_5.py`, which hardcodes
  `attn_output = attn_output * torch.sigmoid(gate)` (line 775). infr's sigmoid
  gate matches the reference. **Do not "fix" this into a swish gate.**
- **262144 context, 248320 vocab, 64 layers** — no fixed-size array or cap
  found; vocab is taken from the `token_embd.weight` shape.

### Precedent at this exact size

An August run benched **Qwen3.6-27B Q4_K_M** — same `qwen35` family, same
parameter scale, dense — end to end, including the Vulkan submit splitter. The
27 B-scale loading, streaming and kernel paths are not speculative here.

### What Stage A actually has to do

1. Pull `ggml-org/Qwen3.8-27B-GGUF:Q4_K_M` (19.0 GB) or
   `unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_M` (16.5 GB). Both fit the 7900 XTX's 25.75
   GB.
2. Run recipe step 7 in order: logits vs llama.cpp on CPU, then a CPU golden in
   `tests/cpu_backend/`, then `gpu_seam_matches_cpu_*`, then `infr compare`.
3. Only if something disagrees does this become a code task. **Budget the
   verification, not the implementation.**

Add the golden as a self-skipping case keyed on the HF cache directory, matching
the existing `find_gguf(...)` helpers, so it runs where the model exists and
skips where it does not.

**File sizes and repos (read on Hugging Face 2026-12-06).**
`ggml-org/Qwen3.8-27B-GGUF` Q4_K_M is 18.07 GiB, which fits the RX 7900 XTX.
`Qwen/Qwen3.8-27B` and `Qwen/Qwen3.8-Flash-Next` each have an FP8 twin (the
safetensors route, [model-formats](model-formats.md)).
`unsloth/Qwen3.8-Flash-Next-GGUF` UD-Q2_K_XL is 74.12 GiB and UD-Q4_K_XL 103.69
GiB, so Flash-Next runs through the streaming tiers here. The 27B repo also
ships `mtp-*`, `dflash-*` and `mmproj-*` files: MTP is enabled
(`mtp_enabled() == true`, [`models/mtp.md`](../models/mtp.md)), DFlash runs via
`SpecChat` (`--draft`), and vision follows [image-input](image-input.md).

**Stage A's check:** done are the logits against llama.cpp on the CPU, and on
Vulkan with a resident file, chat and a tool call
([what was measured](../models/qwen35.md#qwen38-27b-against-llamacpp)). Left:
Q4_K_M at every position against llama.cpp's own spread, the 2413-token row
first, Vulkan logits of a streamed file, the self-skipping golden, tolerance
rows, and the speed against llama.cpp at the usual depths.

### Two gaps that are real but out of scope for "it runs"

- **MTP is a sidecar file.** `mtp-Qwen3.8-27B-Q4_0.gguf` is a standalone GGUF
  declaring `qwen35`, `block_count = 65`, `nextn_predict_layers = 1`, and
  carrying exactly `blk.64.{attn_*,ffn_*,nextn.*,post_attention_norm}` plus its
  own copies of `token_embd` / `output` / `output_norm`. The tensor names are
  the ones `mtp/weights.rs` already knows — but `load_mtp_head` takes a single
  `Gguf` handle, and nothing in `infr-hub`/`infr-cli` opens a second GGUF
  (`fetch_companions` is hardcoded to `generation_config.json`). So the head is
  loadable in principle and unreachable in practice (see
  [`models/mtp.md`](../models/mtp.md)). Base text inference does not need it.
- **Vision is ignored.** infr has no multimodal support at all, and the
  `mmproj-*.gguf` is a separate file infr never opens. The text GGUF still runs
  correctly text-only: nothing in the `qwen35` path reads or reserves image
  token ids. Worth stating in the README row so nobody expects images.

---

## Stage B — Qwen3.8-2.4T-A95B (`qwen35moe`)

**Blocked on hardware, not on infr** (its one code defect is fixed — below).

`Qwen3_5MoeForCausalLM` maps to `qwen35moe` (`conversion/qwen.py`), which infr
already parses — `Config::from_gguf` widens `qwen35_moe` into the `qwen35` bool
so the whole DeltaNet/attention parse is shared and only the FFN shape differs.
Config: 92 layers, hidden 8192, 64 heads / 4 KV, head_dim 256, 512 experts with
10 active, `moe_intermediate_size` 2048, a shared expert, and a 128:16 value:key
head ratio. It is text-only — no mrope sections, no vision — and the
sectioned-RoPE parse falls back cleanly when the key is absent.

### The 256-expert defect — fixed, but never exercised

This section used to record an out-of-bounds `ssel_adj` write in `moe_topk.comp`
above 256 experts, with no host-side guard. Both halves are fixed: the shader
sizes `ssel_adj` from its own scan headroom, and the recorder's `moe_topk`
refuses `n_expert` above `MOE_TOPK_MAX_EXPERTS` loudly
(`moe_topk_shader_ceiling_matches_host` keeps the two in step). What is still
open is that no model above 256 experts has ever been RUN, so routing at 512
experts is unverified — see
[`moe-above-256-experts`](../backlog/moe-above-256-experts.md). Both Qwen3.8 MoE
models are the first that would exercise it.

### Otherwise: hardware, not code

The smallest published conversion is `unsloth/Qwen3.8-2.4T-A95B-GGUF:UD-Q1_0` at
**397.3 GB across 10 shards**; Q8_0 is 2.6 TB and BF16 is 4.9 TB. That exceeds
local disk, so this model is **not developable here** — the same shape of
constraint [`models/deepseek.md`](../models/deepseek.md) is staged around. Treat
Stage B as: confirm the config parses, and stop. Do not claim support for a
model that has never been loaded.

---

## Stage C — `qwen4exp`: Qwen4-35B-A3B, then Qwen3.8-Flash-Next

**A genuinely new architecture — and the one that overlaps the DeepSeek V4 work
already in flight.**

Both `Qwen/Qwen4-35B-A3B` and `Qwen/Qwen3.8-Flash-Next` are `qwen4exp`. In
transformers, Qwen4's text model is an empty subclass of Flash-Next's
(`Qwen4MoeTextModel(Qwen4ExpTextModel)`, `e5f7ee364`), and llama.cpp has no file
of its own for it. **Qwen4-35B-A3B comes first:** it is the smaller one, and the
owner wants it for slower cards (2026-12-28).

Upstream (read 2026-12-28 at llama.cpp `6a1e889f`): the arch came with
`6c84c7d5d` (2026-08-27, #27742), the 35B with `74e7f4465` (2026-12-03, #33626).
**A reference build has to be at or after `74e7f4465`**: `89a6a470` is a day
older and lacks the tokenizer pre-type `qwen4`, the chat template and the 35B
type; its main-layer maths is the same. The code still moves. Prefer the
HuggingFace `modular_qwen4_exp.py` where the two disagree.

### Shape — `Qwen4-35B-A3B`

40 layers, hidden 2048, 16 heads / 2 KV, head_dim 256, vocab 248320, ctx
1048576, three `linear_attention` layers then one `full_attention`. 256 experts,
8 active, width 512, and a shared expert of the same width. `hc_count` 4,
`hc_lowrank` 256, 32 value heads over 16 key heads in the DeltaNet, PLE on the
second layer. The indexer has 4 heads of 128, blocks of 4 tokens and a budget of
2048 tokens, as Flash-Next's. Apache-2.0.

### Shape — `Qwen3.8-Flash-Next` (~177 B)

48 layers, hidden 2560, 24 heads / 2 KV, head_dim 256, vocab 248320, ctx 262144.
Layers cycle 3× `linear_attention` then 1× `full_attention`
(`full_attention_interval = 4`) — the same hybrid pattern as `qwen35`. MoE
everywhere: 512 experts, 10 active, `moe_intermediate_size` 640, plus a
sigmoid-gated shared expert of the same width.

### What is new relative to `qwen35`

**1. Hyper-connections (HC) replace every norm and every residual add.**
`hc_count = 4`, `hc_lowrank = 320`. The residual is not `[n_embd, T]` but
`[n_embd, 4, T]` — four parallel streams. There is no `attn_norm`, no
`post_attention_norm` and no `output_norm` tensor anywhere in the file; the
dumped `blk.3` confirms this directly. Instead each of the two sub-blocks per
layer is wrapped by a mixer:

```
xn     = rms_norm_per_stream(x) * w_norm        # w_norm is [4*n_embd]
lo     = silu((w_down @ xn) / hc)               # -> [320]
gate   = sigmoid(w_up @ lo)                     # -> [4*n_embd]
mixed  = mean_over_streams(xn * gate)           # -> [n_embd, T]  == sub-block input
inject = w_inject @ xn                          # -> [4, T]
...
w      = 2 * sigmoid(inject / hc)               # centred on 1
x      = x + broadcast(sub_block(mixed)) * w    # per-stream gated scatter
```

Tensors per layer: `hc_{attn,ffn}_{norm,down,up,inject}`; at the head,
`output_hc_{norm,down,up}` — the final mixer **is** the output norm.

**2. PLE — per-layer n-gram hash embeddings.** One tensor dominates the model:

```
per_layer_token_embd.weight   IQ4_NL   [160, 320001536]
```

320 million rows. At IQ4_NL's 18 bytes per 32 weights that is 51,200,245,760
weights → **≈28.8 GB in the smallest published quant**, roughly 40% of the file
as it was then (66.4 GB in December 2026).

It works by hashing the last _n_ token ids (`ngram_size = 3`, so n ∈ {2,3}) with
64-bit multipliers, taking `mixed % head_vocab_sizes[h] + head_offsets[h]` for
each of 16 hash heads, gathering those rows, and folding the result into the raw
HC residual through a sigmoid-gated key/query/value interaction plus a dilated
depthwise causal conv. `ple.layers = [1]` — **it runs at exactly one layer**,
and llama.cpp asserts that (`GGML_ASSERT(n_ple == 1)`).

Exact implementation details to match:

- Optional `per_layer_token_embd.scale` (`F32` `[1]`) scales FP8 PLE tables
  (absent for IQ4_NL tables where the block scale already applies).
- `ple_image_token_id` falls back to `ple_eos_token_id`; `ple_eos_token_id`
  resets the preceding n-gram window (no hash crosses an EOS boundary).
- The gate applies `1 / sqrt(n_embd)` scaling before a **signed square root then
  sigmoid**: `s' = s / sqrt(n_embd)`,
  `sigmoid(sgn(s') * sqrt(max(|s'|, 1e-6)))`, not plain `sigmoid(s)`.
- The conv is a **dilated depthwise causal conv1d** with
  `dilation = ple_ngram_size`, carrying its own recurrent state row **separate
  from the GDN state**.
- The PLE residual update is `hidden + gated + silu(conv_out)`.

Two consequences worth planning around:

- The hash needs **raw token ids, including predecessors**, read back from KV
  cell metadata. That is a real constraint on infr's GPU-resident pipeline,
  which uploads token ids and otherwise stays on-device — see
  `gpu-resident-pipeline` in the memory notes. It is a once-per-ubatch host-side
  computation, not per layer, so the cost is small; the _plumbing_ is the work.
- The 28.8 GB table is a pure gather of 16 rows × 160 values per token. It never
  needs to be resident. This is the natural first candidate for host residency
  or mmap, and it is what makes a model of that size plausibly runnable on a
  25.75 GB card at all.

**3. QSA — block-sparse attention via a lightning indexer.** On full-attention
layers only. Indexer keys are mean-pooled into blocks of `compress_ratio`
tokens, normed and roped once per block, scored `relu(q·k)` summed over 4
indexer heads, scaled by `weights = 1.0f / sqrtf((float) idx_dim)` (matching HF
`relu` score scaling — resolves the former scaling open question), and the top
`indexer_budget / compress_ratio` **whole blocks** are selected (plus the
incomplete tail). Attention then runs dense over the selected set via a mask.
GGUF: `indexer.{q,k}_proj`, `indexer.{q,k}_norm`,
`attention.indexer.{head_count 4, key_length 128, top_k 2048}`.

Exact QSA details verified against `qwen4exp.cpp`:

- The indexer cache stores `[raw_key | pooled_key]` (`2 * idx_dim` per cell),
  tracking the attention KV cache cell-for-cell.
- The pooled key is the mean over `compress_ratio` cells in cache order,
  followed by `index_k_norm` and M-RoPE at the **first member's** position.
- The incomplete tail (`compress_ratio - 1` cells) is always kept, not pooled
  away.
- Attention's `wq` emits **interleaved `[Q | gate]` per head**, with
  `attn_q_norm` / `attn_k_norm` applied before IMRoPE, and `sigmoid(gate)` is
  applied before `wo`.

**4. The GDN output gate is sigmoid, not silu.** Verified in `qwen4exp.cpp`'s
GDN output path, which carries the comment "the one numerical difference from
Qwen3.5's GDN: sigmoid output gate, not silu", against `ggml_silu` in
`qwen35.cpp`. A single wrong activation here produces plausible-looking garbage,
so it belongs in a parity test, not a comment.

**5. MTP.** `conversion/qwen4exp.py` now sets `supports_mtp_export = True` and
`qwen4exp.cpp` implements `graph_mtp`, so the format supports an MTP head. Base
text inference does not need it; infr's MTP driver (`load_mtp_head`) currently
supports `qwen35` only ([`models/mtp.md`](../models/mtp.md)).

**6. Merged-weight GGUF tensor variants.** Some converted files merge tensors
that others keep split. The loader splits `attn_qkv_gate` and `ssm_beta_alpha`
for [`qwen35` and `qwen35moe`](../models/qwen35.md#merged-tensors); it has to do
so for `qwen4exp` too, and accept `hc_{attn,ffn}_down_inject` and
`ffn_gate_up_exps` in either spelling. The first shard of ggml-org's files holds
no tensors.

### What infr has, and what is missing

Read in the code on 2026-12-28, not run. The V4 pieces this arch reuses are done
on the CPU ([deepseek-v4-compressed](deepseek-v4-compressed.md), S7), so Stage C
waits for nothing: QSA attends over the raw K/V and needs neither V4's
compressed segment nor its GPU slice.

| Feature                                                 | infr                                                                         | State                                                              |
| ------------------------------------------------------- | ---------------------------------------------------------------------------- | ------------------------------------------------------------------ |
| DeltaNet and its conv                                   | `Op::DeltaNet`, `Op::Conv1dSilu`                                             | CPU, Vulkan, Metal                                                 |
| Sigmoid output gate                                     | `GatedRmsNorm` hard-codes silu; `QkNorm` with `GatedAct` does it             | exists, needs emit code                                            |
| Merged tensors                                          | the loader splits rows for qwen35 and qwen35moe                              | `qwen4exp` and the HC and gate/up banks are open                   |
| Hyper-connections                                       | `HyperConnectPre` has one scalar per stream, `HyperConnectPost` needs `comb` | **do not fit**: an element-wise gate and an optional `comb`        |
| PLE rows                                                | `e2b_ipl_rows` and `PerLayerEmbd` index by token id                          | the hash lookup is missing                                         |
| PLE gate                                                | none                                                                         | **missing**, one new op                                            |
| PLE conv (kernel 4, dilation 3)                         | `Conv1dSilu`, kernel 10 with zeroed taps                                     | CPU, Vulkan; equivalence inferred                                  |
| QSA block pooling                                       | `CompressPool` with zero scores, `GatherRows`                                | CPU, Vulkan                                                        |
| QSA scores                                              | `LightningIndexer`, `block_ratio` 4, weights of one                          | CPU, Vulkan, Metal                                                 |
| Chosen blocks to a token mask, with the unfinished tail | `TopkMask` (`block_ratio > 1`, `pos`) on CPU and Vulkan; Metal refuses       | CPU (Q7) and Vulkan (Q8 synthetic parity) done; Metal open         |
| Attention under that mask                               | `Op::Attention::key_bias`                                                    | CPU, Vulkan, Metal; on Vulkan an f16 KV and the scalar kernel only |
| Routed MoE, shared expert                               | `MoeFfn`, `MoeSharedExpertAdd`                                               | CPU, Vulkan; Metal refuses the shared expert                       |
| Tokenizer pre-type `qwen4`                              | `BPE_PRE_TYPES`                                                              | exists                                                             |
| Decode replay                                           | `adapter/eligibility.rs`                                                     | refuses the indexer and `key_bias`                                 |

llama.cpp's V4 hyper-connections are a full-rank Sinkhorn-normalised variant
with other tensors: same name, different maths.

**Expert paging takes the banks as they are** (`moe_role_of`, `paged_bank`,
`execute_paged_moe`). What gets in the way is around it: `weight_upload_units`,
read by `moe_resident_load_held`, counts the PLE table as resident and would
refuse the model (the defect of
[`per-layer-table-on-small-cards`](../backlog/per-layer-table-on-small-cards.md));
`n_embd_per_layer > 0` switches on gemma's E2B paths, so PLE needs a field of
its own; `ArchCtx::moe` does not know the arch.

### Which cards can run Qwen4-35B-A3B

Computed from the headers of unsloth's GGUFs, in GB; "resident" is everything
but the experts, the PLE table and MTP. The table itself stays on the host: 11.5
GB as IQ4_NL.

| Quant      | Resident | Experts | Card total |
| ---------- | -------: | ------: | ---------: |
| UD-IQ1_S   |     1.86 |    7.30 |        9.2 |
| UD-IQ2_XXS |     2.07 |    9.36 |       11.4 |
| UD-Q2_K_XL |     2.39 |   13.77 |       16.2 |
| UD-Q4_K_M  |     2.91 |   20.15 |       23.1 |
| Q8_0       |     3.08 |   34.23 |       37.3 |

The KV adds 20,480 bytes a token at f16 (0.67 GB at 32k), the recurrent state
about 66 MB. From that, not yet run:

- **24 GB:** `Q4_K_M` resident with 32k of context.
- **16 GB:** `IQ2_XXS` resident; `Q4_K_M` with about 12 of its 20 GB of experts
  on the card. The best target for paging.
- **Raphael, 32 GB of host memory:** `IQ1_S` resident, slowly; the table and the
  page cache share that memory.
- **MX550, 2 GB:** not the real model, whose resident part alone fills the card.
  It can prove the synthetic files.

Flash-Next's smallest quant is 66.4 GB (37.6 and a table of 28.8), so its
experts stream on every card we have, and it is, with Stage B, the first run of
`moe_topk` at 512 experts
([`moe-above-256-experts`](../backlog/moe-above-256-experts.md)).

### Slices

Up to 2051 tokens (the budget and an unfinished block) QSA keeps every key, so
plain causal attention is exact. Capping the context there lets paging land
before QSA.

| Slice | What                                                                                                              | Needs  | Closes with                                                                                                          |
| ----- | ----------------------------------------------------------------------------------------------------------------- | ------ | -------------------------------------------------------------------------------------------------------------------- |
| Q0    | A pinned llama.cpp reference at or after `74e7f4465`                                                              | –      | the sha recorded                                                                                                     |
| Q1    | Config and loader: HC, PLE and QSA keys, the remaining merged names, MTP skipped, unknown layouts refused by name | Q0     | merged and split fixtures give equal weights; real headers parse                                                     |
| Q2    | Synthetic files and their reference logits                                                                        | Q0     | a planted change moves the logits                                                                                    |
| Q3    | CPU main layers: HC, sigmoid gates, gated attention, MoE; context capped at 2051                                  | Q1, Q2 | logits at several lengths, on a file without PLE                                                                     |
| Q4    | CPU PLE: hash, gate op, conv and its state                                                                        | Q3     | logits across an end-of-text token; chunked equals token by token; then the real `UD-IQ1_S`                          |
| Q5    | Vulkan main layers and PLE                                                                                        | Q4     | within computed bounds of the CPU, planted mistakes fail                                                             |
| Q6    | Paged experts: the fit without the PLE table, then paging                                                         | Q5     | synthetic under a small `INFR_CACHE` equals resident; real `IQ2_XXS` paged against resident; `Q4_K_M` paged on 16 GB |
| Q7    | CPU QSA; lifts the cap there                                                                                      | Q3     | logits with blocks dropped; the same choice whole or chunked                                                         |
| Q8    | Vulkan QSA; lifts the cap there                                                                                   | Q5, Q7 | the fixture, then the real model past 2051 tokens                                                                    |
| Q9    | Speed: gather the at most 2051 kept rows, decode replay, fused HC                                                 | Q6, Q8 | `pp512` at 16k and 32k against llama.cpp, bounds held                                                                |
| Q10   | Flash-Next                                                                                                        | Q6, Q8 | a 512-expert synthetic file, then `UD-IQ1_S` streamed                                                                |

Q1 and Q2 can run side by side, and so can Q7 beside Q4 to Q6.

**Stage C progress (Q0–Q5, Q7–Q8):**

- **Q0:** Reference logits generated against `llama-debug`
  `1.2.0-dev (build 13368, commit 7b923e60af)`, past `74e7f4465`.
- **Q1:** Config parsing, shape checks, merged tensor splitting, inline MTP
  skipping, and HC/GDN/attention/MoE/output-HC weight loading landed in
  `infr-llama`.
- **Q2:** Synthetic `qwen4exp` harness
  (`crates/infr-llama/tests/synthetic_qwen4exp.rs`) and `llama.cpp` reference
  fixture (`crates/infr-llama/tests/fixtures/synthetic_qwen4exp_llama_cpp.txt`)
  added covering prompt lengths 1, 7, and 16, merged vs split equality, chunked
  vs token-by-token row identity, inline MTP skip, and planted changes on HC,
  GDN, attention, and shared-expert gates.
- **Q3:** CPU main layers (`Op::HyperConnectPreGated`,
  `Op::HyperConnectPostGated`, `Op::Silu`, sigmoid GDN output gate, gated
  attention, MoE + shared expert, and `output_hc` head) landed with non-CPU
  backends, PLE models, and context requests above 2051 refused; CPU logits
  match `llama.cpp` within `7.2e-6` across `[1, 7, 16]`.
- **Q4:** CPU PLE (`Op::PleGate`, host-side n-gram hash + lazy quantized row
  gather with optional `.scale` and `ple_eos_token_id` window reset, dilated
  depthwise causal conv1d via zero-tap-expanded `Op::Conv1dSilu` with its own
  recurrent state buffer) landed with CPU PLE refusal lifted (non-CPU backends
  and `ctx > 2051` still refused). Synthetic PLE logits match `llama.cpp`
  (`crates/infr-llama/tests/fixtures/synthetic_qwen4exp_ple_llama_cpp.txt`)
  within `1.8e-6` across `[1, 5, 6, 12, 16]` crossing `ple_eos_token_id`,
  chunked prefill matches token-by-token decode bit-for-bit, session
  continuation/reset/`grow()` hold, and planted changes on the PLE table,
  `.scale`, projections, norms, conv, and `ple_eos_token_id` move logits. Real
  `UD-IQ1_S` verification remains open.
- **Q5 & Q8 (Vulkan main layers, PLE, and QSA):** Vulkan refusal for `qwen4exp`
  lifted in `crates/infr-llama/src/seam/runner/refusals.rs` (Metal and
  `expert_parallel` remain refused). Fixed `qsa.rs` `QkNormRope` / `Rope` dtype
  alignment (`F16` `pooled_normed`, `F32` `sel.q`) and non-unit `pos_stride`
  handling in `qk_norm_rope.comp` / `rope.comp` for strided block positions.
  `synthetic_qwen4exp_vulkan_matches_cpu` verifies Vulkan-vs-CPU parity across
  `main-f32`, `main-q8-merged`, `ple-f32`, `ple-q8-iq4nl`, `qsa-f32-len44`,
  `qsa-q8-len47`, and prefill across
  `QSA_PROMPT_LENS = [3, 4, 19, 20, 27, 44, 47]`, with `INFR_PROF_OPS=1`
  confirming `silu`, `ple_gate`, `hyper_pre_gated`, `hyper_post_gated`,
  `lightning_indexer_mask`, and `silu_mul_fused_q8`. Real-file verification
  (`Q6`, `Q9`, `Q10`) remains open.
- **Q7:** CPU QSA (`qwen4exp` sparse lightning indexer + pool-to-token mask
  expansion) landed and lifted the 2051-token CPU cap (Metal remains refused).
  Full-attention layers keep a per-layer pooled indexer cache plus a `kpool`-row
  F32 raw-key tail ring, mean-pool completed blocks of `compress_ratio` raw
  keys, apply `indexer.k_norm` + RoPE at each block's first member position,
  score via `Op::LightningIndexer`, and expand top-`k` blocks plus the
  incomplete tail into `Op::Attention::key_bias` via extended
  `Op::TopkMask { block_ratio, pos }` (Vulkan lifted in Q8; Metal still refuses
  `block_ratio != 1`). Synthetic QSA logits
  (`crates/infr-llama/tests/fixtures/synthetic_qwen4exp_qsa_llama_cpp.txt`,
  `top_k = 16`, `kpool = 4`) match `llama.cpp` within `8.8e-6` across
  `[3, 4, 19, 20, 27, 44, 47]` (including dropped blocks and incomplete tails),
  chunked prefill matches token-by-token decode bit-for-bit across block
  boundaries, planted ablations on `indexer.{q_proj,k_proj,q_norm,k_norm}` move
  logits cleanly, and CPU executes contexts past 2051 tokens.

**The synthetic files hold** at least 8 layers in the 3:1 pattern with PLE on
the second, 4 streams, value heads at 2x and 3x of the key heads, 2 KV heads, a
head dim above the rotary width, a QSA budget of 16 to 32 tokens so that blocks
drop within a hundred, weights whose scores do not tie at zero, a tiny PLE table
with real 64-bit multipliers and prime sizes, an end-of-text token inside the
prompt, merged and split tensors, an MTP block to skip, quantized expert banks
and an untied output. Prompts cross block and chunk edges.

---

## Suggested order

1. **Stage A** — pull, verify, bench, add a golden. Independent of everything
   else and probably the cheapest supported-model row infr has ever added.
2. **Stage B config confirmation** — parse-only; do not claim support. The
   `moe_topk.comp` 512-expert fix it once waited on has landed
   ([`moe-above-256-experts`](../backlog/moe-above-256-experts.md) holds what is
   still unverified).
3. **Stage C** — Qwen4-35B-A3B first, by the slices above; Flash-Next last.

## Open questions

- **`output_gate_type` in `qwen4exp`.** Unlike `qwen3_5`, HF's
  `Qwen4ExpTextConfig` genuinely reads this field, but the converter never
  writes it and the C++ hardcodes sigmoid. Correct for the one shipped
  checkpoint (`"sigmoid"`); a port should hardcode it the same way and say so,
  not generalise silently.
- **Recurrent-state rollback.** `qwen4exp` is absent from llama.cpp's
  `llm_arch_supports_rs_rollback`, unlike `qwen35`/`qwen35moe`, so `n_rs_seq` is
  silently clamped to 0 there. Whether infr's own DeltaNet state snapshotting
  has an equivalent limitation for this arch is unexamined.
- **The `engram` files** in unsloth's repos are most likely the PLE table alone:
  their sizes match the PLE shards exactly. Nothing else needs them.
- **Ties in QSA's scores.** How often they occur on the real model, and whether
  the engines break them alike, is unknown.
- **One 128-wide `IQ4_NL` row** of the PLE table: not checked that infr decodes
  it right.

## References

- llama.cpp `89a6a470` (Stage C: at or after `74e7f4465`):
  `src/models/qwen4exp.cpp`, `src/models/qwen35.cpp`, `src/llama-arch.cpp`,
  `conversion/qwen4exp.py`, `conversion/qwen.py`, `gguf-py/gguf/constants.py`.
  MIT.
- transformers `main`: `models/qwen3_5/modeling_qwen3_5.py`,
  `models/qwen4_exp/modular_qwen4_exp.py`. Apache-2.0 — **read for math,
  reimplement**; do not copy code into this MIT tree.
- Upstream PRs: `#27742` (add qwen4exp), `#27880` (graph splits), issue `#27941`
  ("qwen4exp: follow up fixes") — check these before implementing Stage C.
