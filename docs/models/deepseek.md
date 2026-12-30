# DeepSeek (`deepseek`, `deepseek2`, `deepseek32`, `deepseek4`) support

Status: **Stage 3 done.** A `deepseek32` (V3.2) model loads, builds a graph with
the lightning indexer wired in, and generates on CPU and Vulkan — see § Stage 3
for what that is verified against. The `deepseek32` path is exercised by
synthetic fixtures only. Public GGUFs that declare `deepseek32` do exist — the
Hugging Face API reports that architecture for
`sszymczyk/DeepSeek-V3.2-Exp-light-GGUF` (Q4_K_M, about 404 GB; tensor list not
read) — but none fits this box. The conversion the tree does test,
`unsloth/DeepSeek-V3.2-GGUF`, declares `deepseek2` and drops the indexer
tensors, so it runs the stage-2 dense-MLA path instead
(`cpu_deepseek_v32_config` and the `#[ignore]`d `cpu_deepseek_v32_golden`).

**That file attends densely where the original model attends sparsely.** V3.2's
indexer keeps `attention.indexer.top_k` keys per query. Up to that many tokens
of context the two are the same computation
(`synthetic_deepseek32_full_top_k_matches_no_indexer_at_all`); past it, the
converted file computes something the original does not. infr follows the file.
What it costs in quality at long context has not been measured.

Stage 2: CPU path works end-to-end on V2-Lite; Vulkan and Metal MLA kernels are
implemented, wired, and executed on their real devices (Vulkan on the GPU box,
Metal via the macOS CI job's parity suite); Vulkan MoE is implemented;
exp_probs_b loads from V3 GGUFs; the GPU seam test passes (cosine 0.9955
CPU-vs-Vulkan, matching greedy output vs llama.cpp c629da5); the YaRN ramp is
verified numerically against llama.cpp at short AND long context (see the
checklist).

Stage 1 (`deepseek`) is accepted and CPU-tested only: `cpu_deepseek_config` and
`cpu_deepseek_prefill_paris` pass on DeepSeek-MoE-16B (dense DeepSeek-LLM-7B
GGUFs declare `llama`, so they cannot test this arch). There is no CPU-vs-Vulkan
seam test for it. V2-Lite is the development model for the rest.

The reference implementation is llama.cpp, checked out locally at
`ref/llama.cpp`. Every claim about DeepSeek's maths in this document was read
out of that tree at `b10356-2-g030ebb5`
(`030ebb558a5820b444a8f836ed5cdd46c9b4bd7a`), and every claim about what `infr`
already has was read out of this one. Where something was **not** verified it
says so — those lines are the ones to check first, not to trust.

**On 2026-11-12 the checkout read was at `b10688-1-g57291f2`**
(`57291f2644af8c9df0dd8d44395881c5bdcf0ecd`), 331 commits past that pin, and
those commits were **not** re-diffed against this document. Re-read at `57291f2`
were only `deepseek4.cpp`'s `load_arch_tensors` shapes and the hyper-connection
stream seed in its graph prologue; see
[`deepseek-reference-recheck`](../backlog/deepseek-reference-recheck.md).

The document was originally written against `b10218-1-gc629da5`
(`c629da565c80b0b17fac6262acdca4d772e745d8`). The 2026-08-11 pull advanced the
checkout by 139 commits and touched all four files this document draws from, so
each maths claim was re-checked at the new pin: the trunk YaRN pre-scale, the
lightning indexer, the V4 hyper-connection helpers and `build_moe_ffn`'s router
bias are all **unchanged**. What did move — a second YaRN copy in the new
`graph_mtp`, the SwiGLU-clamp arm widening to `LLM_ARCH_DFLASH`, and the V3.2
layer-count switch — is itemised in "The 2026-08-11 reference pull, itemised",
below.

Re-verified against both trees on 2026-08-05. That pass corrected the stage-1
rope-type mapping (it prescribed a permute that would have corrupted output),
renamed the router fields to where they actually live, and closed the Metal
shared-expert and LayerNorm questions. Everything else below survived the check
unchanged, including the llama.cpp line counts and every GGUF key name.

The generic procedure for adding any architecture — dump, diff, register, load,
graph, verify — is [Adding a model architecture](adding-an-architecture.md).
This document is only what is DeepSeek-specific on top of it.

Disk paging is what stages 3–4 run on at all; it landed (`69b6de0`, `588653b`).
[`paging-optimizations`](../backlog/paging-optimizations.md) holds the paging
optimizations that were measured but **not** built.

## Why this order

llama.cpp keeps **five** DeepSeek architectures, not one. They are separate
model classes with separate builders (`llama-model.cpp`, the
`LLM_ARCH_DEEPSEEK*` arms of `llama_model::create`):

| GGUF `general.architecture` | models                         | llama.cpp builder             |       size |
| --------------------------- | ------------------------------ | ----------------------------- | ---------: |
| `deepseek`                  | DeepSeek-LLM 7B/67B, MoE-16B   | `src/models/deepseek.cpp`     |  194 lines |
| `deepseek2`                 | V2, V2-Lite, V3, V3-0324, V3.1 | `src/models/deepseek2.cpp`    |  438 lines |
| `deepseek2-ocr`             | DeepSeek-OCR                   | `src/models/deepseek2ocr.cpp` |          — |
| `deepseek32`                | V3.2                           | `src/models/deepseek32.cpp`   |  506 lines |
| `deepseek4`                 | V4-Flash, V4-Pro               | `src/models/deepseek4.cpp`    | 1203 lines |

The staging follows from one hard constraint: **only the first two stages have a
model small enough to develop against.**

| stage | arch         | development model                                | fits a 24 GB card?   |
| ----- | ------------ | ------------------------------------------------ | -------------------- |
| 1     | `deepseek`   | `deepseek-llm-7b-chat`, `deepseek-moe-16b-chat`  | yes (~4 / ~10 GB Q4) |
| 2     | `deepseek2`  | `DeepSeek-V2-Lite-Chat` (16B total, 2.4B active) | yes (~10 GB Q4)      |
| 3     | `deepseek32` | **none — V3.2 is 671B**                          | no                   |
| 4     | `deepseek4`  | V4-Flash Q2_K_S (98.6 GB), paged from disk       | yes, CPU only        |

No model source infr's tests may use publishes a GGUF of `deepseek-moe-16b-chat`
or `DeepSeek-V2-Lite-Chat`, so their tests take one converted from
`deepseek-ai`'s safetensors, named by `INFR_TEST_DEEPSEEK` or
`INFR_TEST_DEEPSEEK2`. Stages 3 and 4 can only ever be exercised through the
disk pager at 80+ GB, at a few tokens/sec, with no CPU oracle that finishes in
reasonable time. **So stages 1–2 must leave behind MLA and MoE-routing pieces
that are independently tested, because from stage 3 on there is no cheap way to
find a bug.**

`deepseek2-ocr` is out of scope; it is a vision model that reuses the arch id.

## What `infr` already has

Verified against this tree. There is **no plugin system** — an architecture is a
set of fields on one `Config`, branched on inside one graph builder and one
weight-load loop.

Already present and directly reusable:

Note on naming: there is no `MoeConfig` type. Everything the router is
configured by lives as **fields on the `Op::MoeFfn` variant** in
`infr-core/src/graph/op.rs` (`gating`, `norm_w`, `scale`, `n_expert`, `n_used`,
`n_ff_exp`, `down_scale`, `fused_gate_up`, `weight_before`, `ep_band`) — grep
for the variant, not for a struct.

- **Sigmoid MoE gating** — `MoeGating::Sigmoid` (`infr-core/src/graph/op.rs`),
  CPU + Vulkan. This is V3's `scoring_func`.
- **Gate-weight normalisation on/off** (`Op::MoeFfn`'s `norm_w`) — DeepSeek's
  `norm_topk_prob`.
- **Routed scaling factor** (`Op::MoeFfn`'s `scale`), read from
  `{arch}.expert_weights_scale` — the same GGUF key DeepSeek uses.
- **Shared experts, plain-summed** — `FfnW::Moe { shexp }` with tensor names
  `ffn_{gate,up,down}_shexp`. DeepSeek's shared expert is plain-summed, so the
  llama4 path fits.
- **Expert count headroom** — the Vulkan `moe_topk.comp` supports up to 1024
  experts; V3/V4's 256 fit.
- **Expert paging** — `infr-core/src/pager.rs` + `hostpager.rs` +
  `infr-vulkan/src/pager/`, keyed `(layer, role, expert_id)`.
- **Partial RoPE** — `Op::Rope` rotates the first `rope_dim` of each head and
  passes the rest through, which is exactly DeepSeek's decoupled rope shape.
- **Per-layer heterogeneity** — `Config::layer_head_dim`, `layer_n_kv`,
  `layer_rope_theta`, `is_swa_layer`, `is_moe_layer` and friends already exist.
- **Low-rank projections** need no new op: `Linear → RmsNorm → Linear` covers
  `wq_a → q_a_norm → wq_b`.
- **All the weight quants** V4 ships — every IQ1/IQ2/IQ3/IQ4 and k-quant has a
  native Vulkan dense kernel.

What this inventory once listed as missing — MLA attention, group-limited
routing, the router selection bias, YaRN, an indexer, and a first-N-dense
`is_moe_layer` — has all landed; the stage sections below say how, and what each
is verified against. What is still missing:

- **The V4 compressed-KV tiers** (`compress_ratio` 4 and 128) on the GPU
  backends: they run on the CPU backend only. See
  [deepseek-v4.md](deepseek-v4.md) and
  [`dsv4-graph-left`](../backlog/dsv4-graph-left.md).
- **Metal cannot run a DeepSeek MoE layer at all.** Its `Op::MoeFfn` arm
  implements softmax gating + top-k renorm + output-weighting and asserts on
  anything else, so V2-Lite (`norm_topk_prob = false`) fails that assert, and V3
  (sigmoid) fails it too. It also reads neither `exp_probs_b` nor the
  group-routing fields — softmax + renorm + `expert_group_count > 1` is a legal
  `deepseek2` config that used to pass the assert and then route with neither
  applied, silently; that combination now asserts as well. DeepSeek is CPU +
  Vulkan for the MoE layers until a Metal router gains those inputs. MLA
  attention itself IS implemented on Metal.
- **Metal has no `MoeSharedExpertAdd` kernel** (`infr-metal/src/exec/moe.rs`
  refuses it by name), but **this does not bite DeepSeek**: that op is only
  emitted for a per-token-sigmoid-gated shared expert (qwen35moe); an ungated
  one is summed in plain with `Op::Add`, which is the llama4 path and exists on
  all three backends — see `FfnW::Moe`'s `shexp` doc in `seam/weights.rs` and
  `Config::shexp_gated`.

### Places a new arch string must be registered

1. `infr-llama/src/arch.rs` — the `pub const`, plus `arch::TRANSFORMER` and
   `arch::ALL`. Neither list gates anything: `TRANSFORMER` is read once to
   render the rejection message (`config/parse.rs`), and `ALL` currently has
   **no consumer at all**. They are documentation that happens to compile —
   adding to them does not make the arch load.
2. `infr-llama/src/config/parse.rs`, `arch_qk_norm` — **this is the load gate**;
   an unknown arch fails here and nowhere else, so add its arm to that `match`.
   A per-arch flag goes in `ArchCtx::new`.
3. `infr-cli/src/sampling_defaults.rs`, `arch_sampling` — recommended sampling
   defaults (optional; falls back to `(0.6, 20, 0.95)`).
4. `infr-llama/src/tokenizer.rs`, the `match pre` — see below, this one is
   required for DeepSeek.

The two commits worth reading as templates are `5b44ef9` (BitNet — the floor for
a config-only arch, 5 files) and `e24399d` (llama4 Scout — the shape of an arch
that needs new op semantics, 15 files including `graph.rs` and all backends).

## Stage 0 — prerequisites, before any architecture

These are independent of which DeepSeek you start with, and two of them are
things you would otherwise discover as silent wrongness.

### 0.1 Dump a real GGUF first

`crates/infr-gguf/examples/dump.rs` exists for this. Run it on a real DeepSeek
GGUF before planning around anything below. Specifically confirm: the ggml type
ids used (anything outside `ggml_type_to_dtype` in `infr-gguf/src/layout.rs`
fails at `Gguf::open`), the exact metadata keys, and the head layouts.

### 0.2 Tokenizer — a real gap, not a formality

llama.cpp maps three DeepSeek pre-tokenizers (`src/llama-vocab.cpp`):

| `tokenizer.ggml.pre` | patterns | `clean_spaces` |
| -------------------- | -------: | -------------- |
| `deepseek-llm`       |        6 | false          |
| `deepseek-coder`     |        5 | false          |
| `deepseek-v3`        |        3 | false          |

V3 uses `deepseek-v3`; V4 reuses it (there is no `deepseek-v4` pre-type).

llama.cpp applies these as an **ordered list of successive splits**. `infr`
delegates GGUF pre-tokenization to `tknz` (`tknz::Tokenizer::from_gguf`), which
implements each DeepSeek pre-type as N `Split` pre-tokenizers in `Isolated` mode
followed by `ByteLevel`, using the three regex lists transcribed from
`llama-vocab.cpp` (`deepseek-llm`, `deepseek-coder`, `deepseek-v3`).

**Collapsing the list into one alternation is not equivalent** — and the
successive form is no longer an assumption either. It was checked against
`llama-tokenize` token ids; see "Questions that were open", item 3, which is now
resolved.

All fourteen regexes were diffed codepoint by codepoint against
`llama-vocab.cpp` (2026-08-09) and now match it exactly. Two did not, and the
symptom of each is instructive: a wrong character inside a class compiles, runs,
raises nothing, and merely moves a chunk boundary.

- `DEEPSEEK_LLM_PRE_RES[2]` opened its quote range with `'` (U+0027) where the
  reference has `‘` (U+2018), so the class ran U+0027–U+201F instead of the
  eight quote characters — most of the BMP, including the ASCII digits, Hebrew,
  Arabic and Devanagari.
- `DEEPSEEK_LLM_PRE_RES[1]` had `ℹ-ℿ` where the reference has `ℹℼ-ℿ`, adding
  U+213A and U+213B to the letter class.

`clean_spaces = false`, which llama.cpp sets for all three DeepSeek pre-types,
**needs no equivalent here**. It is read in exactly one place —
`llama_vocab::impl::detokenize` in `llama-vocab.cpp` — where it drops the space
before `?!.,`, strips a lone apostrophe between spaces, and closes up
`'s`/`'m`/`'re`/`'ve`. It is a detokenizer post-process (HF's
`clean_up_tokenization_spaces`) and never runs during encoding, so it cannot
affect token ids. llama.cpp defaults the flag to `false`, turns it ON for every
BPE vocab, and the DeepSeek arms turn it back off. `infr` detokenizes through
`tknz::Tokenizer::decode`, which has no such pass for BPE decoders — so `infr`
is unconditionally in the `clean_spaces = false` state DeepSeek wants. (It is
therefore also unconditionally in that state for BPE pre-types where llama.cpp
leaves the flag ON. That is a display-only divergence, not an id one, and it is
out of scope here.)

The lists are guarded by
`deepseek_pre_split_boundaries_match_the_reference_lists` in `tokenizer.rs`,
which pins the chunk boundaries all three produce and needs no model file.

Getting this wrong degrades output with **no error at all**, which is why it is
stage 0.

### 0.3 Pager LRU

Done: `Pager` keeps its state by slot with recency as a linked list, so a miss
walks from the cold end past the protected blocks only, instead of scanning
every resident block (the closed pager-eviction plan, step 2, which had the
measurements at V4-Flash-scale pool sizes).

## Stage 1 — `deepseek` (V1)

**Smallest possible first step, and it buys a real model.** No MLA, no YaRN, no
indexer. Plain MHA plus DeepSeek-style MoE.

### Hyperparameters (`{arch}.` prefixed)

| key                                | maps to                              |
| ---------------------------------- | ------------------------------------ |
| `attention.layer_norm_rms_epsilon` | RMS eps                              |
| `leading_dense_block_count`        | `n_layer_dense_lead`                 |
| `expert_feed_forward_length`       | `n_ff_exp`                           |
| `expert_shared_count`              | `n_expert_shared`                    |
| `expert_weights_scale`             | routed scaling (absent/0 = unscaled) |

V1 has **no** `expert_gating_func` and **no** `expert_weights_norm` — it
hardcodes softmax scoring and no normalisation.

### Attention

Vanilla MHA. `n_embd_head_v == n_embd_head_k == n_rot` (llama.cpp asserts it).
Full-dim rope on Q and K, rope type **NORM** (interleaved consecutive pairs).
`kq_scale = 1/sqrt(n_embd_head)`.

**Do NOT set `Config::permute_qk_neox`.** All five DeepSeek arches return
`LLAMA_ROPE_TYPE_NORM` from `llama_model_rope_type` (`src/llama-model.cpp`) —
the same arm as `LLM_ARCH_LLAMA`, not the NEOX arm that `LLM_ARCH_QWEN2` sits
in. The permute exists to make infr's interleaved (NORM) `Op::Rope` reproduce
**NEOX** for an arch whose GGUF stayed in HF rotate-half order (qwen2, bitnet —
see the field's own doc in `config.rs`). DeepSeek is already NORM with
converter-permuted rows, exactly like llama, so permuting would rotate the wrong
pairs and produce fluent nonsense. This applies to stage 2's `q_pe`/`k_pe` as
well; the one NEOX rope in the family is the V3.2 indexer (stage 3), which is
hardcoded NEOX against a NORM main rope.

Nothing new is required in the IR.

### MoE

`softmax(logits)` → top-k → gather → **no** normalisation → `× scale` → SwiGLU
experts → add shared expert. All of this exists.

### What stage 1 had to add (landed)

- Arch registration (§ above).
- `is_moe_layer` has a **first-N-dense threshold** mode alongside the periodic
  one.
- Shared-expert width: llama.cpp allocates `ffn_*_shexp` as
  `{n_embd, n_ff_exp * n_expert_shared}` — one fused branch of `n_expert_shared`
  experts' width. `infr` models exactly one branch of width `shexp_ff`, so
  `shexp_ff = n_ff_exp * n_expert_shared` lines up — confirmed on V2-Lite
  (`n_shared_experts = 2`), whose next-token distribution matches llama.cpp (§
  Stage 2's checklist).

### Done when

- `cpu_deepseek_config` — opens the GGUF, asserts the arch string, asserts every
  gate boolean including that other arches' gates are false. (Pattern:
  `cpu_bitnet_config_sets_sub_norm_and_neox_rope` in
  `infr-llama/tests/cpu_backend/bitnet.rs`.)
- `cpu_deepseek_prefill_paris` — top-1 token after "The capital of France is".
  (Pattern: `cpu_bitnet_prefill_matches_transformers`.)
- `gpu_seam_matches_cpu_deepseek` — token-identical CPU vs Vulkan, `#[ignore]`d
  behind a GPU. Use the **strict** form for the 7B dense model and the **loose**
  form (top-5 overlap + `cosine > 0.5`) for MoE-16B, for the same reason
  `gpu_seam_matches_cpu_qwen35moe` does: routing near-ties legitimately flip.
  **Not written.** The first two exist and run against the
  `deepseek-moe-16b-chat` GGUF `INFR_TEST_DEEPSEEK` names (the dense 7B declares
  `llama`, so the "strict form for the 7B" half no longer applies); this one is
  still owed.

**No CI golden.** The `cpu-goldens` job downloads two ~1B GGUFs; the smallest
DeepSeek is 7B. Commit `273f8d4` already removed qwen35 from that job because an
exact-token golden did not reproduce across machines.

## Stage 2 — `deepseek2` (V2, V2-Lite, V3, V3.1)

The big one, and the one with a 16 GB development model. Everything here is
reused by stage 3 almost verbatim.

### Hyperparameters

Adds to stage 1: `attention.q_lora_rank`, `attention.kv_lora_rank`,
`attention.key_length_mla`, `attention.value_length_mla`, `expert_weights_norm`,
`expert_gating_func` (1 softmax / 2 sigmoid / 3 softmax-on-weights / 4
sqrt-softplus), `rope.scaling.yarn_log_multiplier`, `expert_group_count`,
`expert_group_used_count`.

Derived: `key_length = kv_lora_rank + qk_rope_head_dim` (576 for V3),
`value_length = kv_lora_rank` (512), `head_count_kv = 1`,
`rope.dimension_count = qk_rope_head_dim` (64). **Read these from a GGUF rather
than trusting the numbers here** — they were derived from the conversion
script's formulas, not read out of a file.

Two loader details worth copying exactly:

- **`rope_yarn_log_mul /= 0.1`** on load. The convert script writes
  `0.1 * mscale_all_dim`; the loader divides it back out. Double-applying or
  double-cancelling this is a silent long-context quality bug.
- **"lite" detection.** llama.cpp has a heuristic on layer count and vocab size,
  but the graph actually decides on **tensor presence** (`wq` present ⇒ lite,
  else `wq_a`/`wq_b`). Port the tensor-presence test and drop the heuristic.

### Tensors

Per layer, beyond the stage-1 set:

| tensor            | GGUF name                      | shape                                       |
| ----------------- | ------------------------------ | ------------------------------------------- |
| `wq_a`            | `blk.%d.attn_q_a.weight`       | `{n_embd, q_lora_rank}`                     |
| `attn_q_a_norm`   | `blk.%d.attn_q_a_norm.weight`  | `{q_lora_rank}`                             |
| `wq_b`            | `blk.%d.attn_q_b.weight`       | `{q_lora_rank, n_head * head_k_mla}`        |
| `wq` (lite)       | `blk.%d.attn_q.weight`         | `{n_embd, n_head * head_k_mla}`             |
| `wkv_a_mqa`       | `blk.%d.attn_kv_a_mqa.weight`  | `{n_embd, kv_lora_rank + qk_rope}`          |
| `attn_kv_a_norm`  | `blk.%d.attn_kv_a_norm.weight` | `{kv_lora_rank}`                            |
| `wk_b`            | `blk.%d.attn_k_b.weight`       | `{qk_nope, kv_lora_rank, n_head}`           |
| `wv_b`            | `blk.%d.attn_v_b.weight`       | `{kv_lora_rank, v_head_dim, n_head}`        |
| `wo`              | `blk.%d.attn_output.weight`    | `{n_head * v_head_dim, n_embd}`             |
| `ffn_exp_probs_b` | `blk.%d.exp_probs_b.bias`      | `{n_expert}` — optional, V3's noaux_tc bias |

**`wk_b` is transposed relative to the HF weight and `wv_b` is not.** The
conversion script splits `kv_b` into `k_b`/`v_b` and calls `.transpose(1, 2)` on
`k_b` only. This is the classic MLA porting bug — getting it backwards produces
plausible-looking garbage.

### The attention, step by step

Head layout is **`[nope | rope]`, nope first**, on Q. The KV projection is
`[latent(512) | rope(64)]`.

```
q      = wq_b · RMSNorm_{q_a_norm}(wq_a · x)      # or wq · x when lite
q_nope = q[0 .. qk_nope]                          # per head
q_pe   = q[qk_nope .. qk_nope+qk_rope]

kv_cmpr_pe = wkv_a_mqa · x                        # {512+64, n_tokens}
kv_cmpr    = kv_cmpr_pe[0 .. 512]                 # the latent
k_pe       = kv_cmpr_pe[512 .. 576]               # ONE rope head, shared by all query heads

q_pe = rope(q_pe, n_rot=64, NORM)
k_pe = rope(k_pe, n_rot=64, NORM)
kv_cmpr = RMSNorm_{kv_a_norm}(kv_cmpr)            # AFTER the split, BEFORE absorption
```

`attn_kv_a_norm` applies **only** to the 512-wide latent, not to `k_pe`.
`attn_q_a_norm` sits **only** between `wq_a` and `wq_b`.

Then the absorbed form:

```
q_nope_absorbed = wk_b[h]ᵀ · q_nope[h]            # {128} -> {512}, per head
Q = concat(q_nope_absorbed, q_pe)                 # {576, n_head}
K = concat(kv_cmpr, k_pe)                         # {576, 1}
V = kv_cmpr                                       # {512, 1}  -- an ALIASED PREFIX VIEW of K
out = wv_b · attn(Q, K, V)                        # wv_b applied to the OUTPUT, {512}->{128} per head
```

Three things that will each silently corrupt output:

1. **Only one 576-wide row is cached per token per layer.** There is no separate
   V cache; V is the first 512 columns of K.
2. **`wv_b` is applied after the KQV product**, not to the cache.
3. **`kq_scale` divides by `head_k_mla` (192), not by 576** and not by the
   concatenated Q width.

There is also an "unabsorbed" legacy path for older GGUFs carrying `wkv_b`
instead of `wk_b`/`wv_b`: it up-projects to full MHA, broadcasts `k_pe` across
all heads, and uses ordinary K/V caches. **Skip it** unless a target GGUF needs
it — it is a much larger cache for identical output.

### YaRN

Two stages that must not double-apply:

```
attn_factor_org = attn_factor * (1 + 0.1·ln(1/freq_scale))
mscale          = attn_factor_org * (1 + 0.1·rope_yarn_log_mul·ln(1/freq_scale))
kq_scale        = mscale² / sqrt(head_k_mla)
```

The mscale² is folded into the **softmax scale**, not applied to Q. ggml's rope
also multiplies the rotated slices of Q and K by `attn_factor_org` (the
magnitude `m`); that reaches only the rotary half of the score, so infr applies
it separately: when `m` is not 1 the runner multiplies the query's rotary
columns by `m²` (`Op::MulVec`, see "Questions that were open", item 6), and when
`m` is 1 it emits nothing. Every published DeepSeek file has `m = 1`.

For `infr`, the frequency ramp itself should fold into the existing
`freq_factors` mechanism (`Op::Rope`'s optional per-pair divisor, already used
by gemma4's proportional rope): precompute the ramp on the host at load and bind
it like `rope_freqs.weight`. **This is an inference from the maths, not
something either codebase states — validate numerically against llama.cpp before
relying on it.**

#### A KV shift and the YaRN magnitude

Recorded 2026-11-25, a finding read from the reference, not verified by a run:

llama.cpp's KV shift (`build_rope_shift` in `llama-kv-cache.cpp`) re-ropes the
cached K with `ggml_rope_ext(…, yarn_ext_factor, yarn_attn_factor, …)`, so it
puts the YaRN magnitude on the cached rotary half again. infr caches an MLA
`k_pe` without the magnitude and puts `m²` on the query instead
(`mla_q_rope_gain`), so a shift ported from the reference would have to leave
the magnitude out (or account for it) to stay equal. It matters only if infr
ever shifts an MLA cache of a file whose magnitude is not 1; infr has no KV
shift today and no published file has such a magnitude.

### MoE

Order matters:

1. `logits = gate_inp · x`
2. score: softmax / sigmoid / sqrt-softplus per `expert_gating_func`
3. **`selection_probs = probs + exp_probs_b`** — bias affects _selection only_;
   the returned weights are read from the **unbiased** `probs`
4. group-limited routing when `n_expert_groups > 1`: per group take the **top
   2** scores and sum them for a group score, take the top `n_group_used`
   groups, mask the rest to `-inf`. The top-2-within-group is **hardcoded** in
   llama.cpp and matches V3, but is not the general `topk_group` formulation.
5. top-k over `selection_probs`
6. gather weights from `probs`
7. if `norm_w`: divide by `clamp(sum, 6.103515625e-5, inf)` — the clamp is the
   smallest normal f16
8. if `scale != 0 && != 1`: multiply
9. SwiGLU experts, weighted sum
10. add the shared expert; first `n_layer_dense_lead` layers instead run a plain
    dense SwiGLU with `n_ff` (not `n_ff_exp`) and no shared expert

#### The renormalized weight sum's clamp in infr

Recorded 2026-11-14, when ERNIE 4.5 MoE brought the first softmax router with a
selection bias:

llama.cpp's `build_moe_ffn` (`src/llama-graph.cpp`, the `norm_w` branch) clamps
the selected weights' sum with
`ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY)` (the smallest normal
f16) before dividing (except `LLM_ARCH_DEEPSEEK41`, which adds 1e-20). infr's
CPU backend (`Op::MoeFfn`), the Metal host path, the Metal `moe_topk` kernel and
the parity harness's `moe_ref` use `max(sum, 1e-20)` on the selected
probabilities; Vulkan's `moe_topk.comp` renormalizes exponentials shifted by the
selection's largest logit, whose sum is at least 1, so its clamp never acts and
it divides by the true sum. The two rules differ only when the selected UNBIASED
probabilities sum below 6.1e-5, which a selection bias can in principle cause:
ERNIE 4.5 MoE is the first softmax model with one. On the 21B-A3B Q4_K_M file it
does not come close: `llama-eval-callback` on the chat-rendered "What is the
capital of France? Answer in one paragraph." (19 prompt tokens, one generated)
printed 314 values of `ffn_moe_weights_sum` across the 27 MoE layers (it elides
middle rows), between 0.1847 and 0.8639. No change made; matching the clamp
would only matter for a router whose bias routinely selects
near-zero-probability experts.

### What stage 2 had to add (landed)

- **MLA in the IR**, as its own `Op::Mla` rather than asymmetric K/V dims on
  `Op::Attention`. This touches KV-cache sizing (`kv_row_elems` in
  `seam/kv_size.rs`, which the session and `seam/runner/` size their rows from)
  and every attention kernel on CPU, Vulkan and Metal. It was the single biggest
  item in the plan, and was prototyped on CPU alone first.
- `MoeFfn` gains an `exp_probs_b` input and group-routing fields; the Vulkan
  `moe_topk.comp` must select on the biased score and weight from the unbiased.
- YaRN ramp precomputation at load.
- A new `MixerW::Mla(MlaW { .. })` variant plus a third branch in each of the
  three lockstep walks in the runner (`load_weights` and `declare_weights` in
  `runner/weight_order.rs`, emit in `runner/layer.rs`). The file's own comments
  say these MUST mirror; getting them out of step is silent corruption.

### Done when

- [x] Config + CPU-finite + CPU-top-token tests on V2-Lite
      (`cpu_deepseek2_config`, `cpu_deepseek2_prefill_finite`,
      `cpu_deepseek2_prefill_paris` — all added 2026-08-06, gated behind model
      file).
- [x] `gpu_seam_matches_cpu_deepseek2` — skeleton added 2026-08-06; passing on
      the GPU box 2026-08-07 (CPU-vs-Vulkan cosine 0.9955, matching top-5) after
      the YaRN ramp + wk_b/wv_b orientation fixes.
- [x] `cpu_deepseek2_golden` — hash-locked generation, blessed from the coherent
      post-fix output (2026-08-07).
- [x] **An op-level MLA parity test** in
      `infr-llama/tests/seam_op_parity/mla.rs` against a hand-written CPU
      reference, following `deltanet_parity`. This is the one that matters: it
      is the only cheap check that survives into stages 3–4.
- [x] **A numeric YaRN check against llama.cpp at a long context** — done
      2026-08-07 on the V2-Lite Q4_K GGUF vs llama.cpp `c629da5` (CPU
      reference):
  - 228-token prompt, infr CPU prefill vs llama.cpp last-row logits: cosine
    0.978, greedy token identical (185).
  - 4560-token prompt (positions past `n_ctx_orig`=4096, in the ramp region),
    infr Vulkan prefill vs llama.cpp: cosine 0.860, greedy token identical
    (549). The seam's ff divisors / mscale are context-independent (llama.cpp
    runs the full ramp at every context length), so the short-CPU and long-GPU
    runs exercise the same numbers; both greedy tokens match.
  - **Ignore those two cosine numbers; the greedy tokens are the result.** This
    entry used to say both sat "in the established deepseek2 infr-vs-llama.cpp
    range (~0.79–0.91)". That range means nothing. Measured 2026-08-11 by
    `cpu_prefill_matches_llama_debug_dump`, on the same V2-Lite GGUF and over
    llama.cpp's own token ids: a **correct** match — both engines picking token
    8913 (" Paris"), probability cosine 0.9969 — scores a logit cosine of only
    **0.774**, while two **unrelated** rows of Qwen3-0.6B score **0.851**. A
    whole-vocab logit cosine is dominated by the per-token bias every row of a
    model shares, so a correct row can score below an unrelated one and the
    metric cannot separate them. Score agreement on mutual top-5 containment and
    a cosine over softmax **probabilities** (0.9969 vs 0.0164 for that unrelated
    pair). The greedy-token identity above is real evidence and stands.
- [x] Metal MLA kernel — `mla_f16kv` in `attention.metal` +
      `exec/attention_mla.rs` dispatch (2026-08-06; ported from `mla.comp`, f16
      KV cache), plus the YaRN `mla_f16kv_ff` twin. Executed for the first time
      by `mla_parity` / `mla_ff_parity` in the Metal parity suite on the macOS
      CI job (2026-08-07) — which also caught and fixed an ff/params
      buffer-index swap in the kernel declaration.
- [x] **The doubled MLA residual** — found 2026-08-12 with a per-op tap on the
      CPU interpreter compared against `llama-debug --verbose`'s per-tensor
      `sum =` lines. `MixerW::Mla` pushed its own `hidden += sub` and then fell
      through to the shared post-mixer residual add, so every layer computed
      `x + 2·Wo·attn`. At layer 0 of a ten-token prefill, llama.cpp's
      `ffn_inp-0` last row reads `[-0.0645, 0.0322, -0.1029, …]` and infr's
      residual read `[-0.0921, 0.0076, -0.2065, …]` =
      `[-0.0636, 0.0309, -0.1029, …]` plus the attention output a second time.
      Everything upstream of it matched llama.cpp to four printed decimals,
      `k_pe` rope included. Next-token probability cosine against llama.cpp at
      ten tokens: 0.3336 → 0.9998 (CPU), 0.3156 → 0.99998 (Vulkan). Guarded by
      `synthetic_deepseek2_attention_enters_the_residual_once`, which recomputes
      a one-token MLA layer by hand — the only kind of check that can see it, as
      a doubled residual is indistinguishable from a `Wo` scaled by 2 to any
      test that only varies weights. Two goldens moved with it and were
      re-blessed in the same change, both because the residual stream they were
      blessed off was wrong: `cpu_deepseek2_golden` (V2-Lite now generates
      `" Paris."`, llama.cpp's own greedy continuation of that prompt at pin
      030ebb5, token for token) and `GOLDEN_DS32_TOPK5` /
      `synthetic_deepseek32_indexer_selection_is_locked` (the indexer's queries
      and keys are both projections of the attn-normed residual, so on every
      layer but the first the blessed key set came off the doubled stream). The
      indexer's own mechanism tests —
      `synthetic_deepseek32_top_k_restricts_attention` and
      `synthetic_deepseek32_full_top_k_matches_no_indexer_at_all` — were green
      before and after, and are what still holds that arithmetic in place.
- [x] YaRN per-dimension frequency ramp in `Op::Rope` and MLA kernels — the
      `freq_factors` divisors (`ff[p] = 1/s(p)` from the corr_dims spectral
      ramp) + the constant `mla_scale = mscale²/√(qk_nope+qk_rope)` landed in
      `784704e` (2026-08-07); verified numerically above.

### Activation precision: int8 is not a DeepSeek defect

Recorded 2026-08-11 and closed 2026-08-12, when DeepSeek-V2-Lite's decay into
repetition on Vulkan was traced:

DeepSeek-V2-Lite output once decayed into repetition on Vulkan. **That symptom
is fixed** and its cause was not activation precision: `MixerW::Mla` in
`seam/runner.rs` pushed its own `Op::Add{a: hidden, b: sub, dst: hidden}` AND
fell through to the shared post-mixer residual add, so the attention output
entered the residual stream TWICE on every DeepSeek2 layer, on both backends.
Removed 2026-08-12; the same generation now reads

```
The sky appears blue because of a phenomenon called Rayleigh scattering. When
sunlight enters the Earth's atmosphere, it collides with molecules and small
particles in the air. …
```

on Vulkan (`--temp 0 --max-new 60`, `Why is the sky blue?`), with the CPU run
differing in one word ("process" for "phenomenon") — a near-tie flip, not
degeneration. `gpu_seam_matches_cpu_deepseek2` measures the whole-vocab
CPU/Vulkan cosine at **0.99861** on the 55-token sky paragraph, against the
0.9385 measured at 56 tokens before the fix, and that prompt + a 0.99 floor is
now what the test carries.

What is worth keeping is everything that was ruled OUT on the way, each by
measurement, plus one decision.

#### The activation-precision lead is DEAD — do not re-open it

The reading that the Vulkan `Op::Linear` int8 activation prepass (`quant_q8`,
per-32-block symmetric) was the error rested on a layer-0 isolation showing the
int8 route at 6.423e-3 relative L2 against an f64 oracle where the
f32-activation GEMV is 9.081e-8. That isolation is correct about the MATMUL and
wrong about the CONCLUSION. Two independent measurements killed it, both taken
while the doubled residual was still in the tree:

**1. Taking every activation off int8 did not fix the output, and barely moved
the agreement.** Whole-vocab CPU-vs-Vulkan logits cosine on llama.cpp's own 56
token ids for the sky-scattering paragraph, one model load per row (table under
"The activation-route ladder" below).

All three still degenerated end to end. The perf column there is the honest
price of each, and the f32 row is the all-f32-activation route the reverted
`exact_linear_acts` flag measured.

Coverage was checked rather than assumed. `mmq` off removes the only int8
dense-Linear arm a Q4_K prefill can take on this box (`nc_mmq` needs
`!f16_coopmat()`, which is false on RADV); `moe_small_m = 64` routes the whole
56-row MoE onto `linear_native_id_multi`'s native-block f32 GEMVs instead of
`quant_q8_gather` + `matmul_mmq_experts`; the m=1 decode GEMV was already
`linear_native` on AMD (`mmv_mw_choice` returns `None`, `mmv_decode.enabled`
defaults off), which is why tg64 is flat across all three rows.
`gemm_warp.enabled` off on top of the f16 row changed the output BIT-IDENTICALLY
(cos 0.951823 twice), i.e. no warp-tile shape was in play to begin with.

**2. llama.cpp's Vulkan backend uses the SAME int8 activation prepass here.**
Read at pin 030ebb5. `ggml_vk_mul_mat_q_f16`
(`ggml/src/ggml-vulkan/ggml-vulkan.cpp:9172`) sets `quantize_y` from
`device->integer_dot_product && src1 is contiguous f32 && (ne11*ne10)%4==0` and
then tries the mmq pipeline FIRST, with no perf heuristic — it is demoted only
if no q8_1 pipeline exists for the dtype, and Q4_K has one. `quantize_q8_1.comp`
is a per-32-block symmetric `d = amax/127` quantizer, and `mul_mmq_funcs.glsl`'s
Q4_K arm is `dotPacked4x8EXT` integer dot. The gate is
`VK_KHR_shader_integer_dot_product` +
`integerDotProduct4x8BitPackedSignedAccelerated`, on by default (kill switch:
`GGML_VK_DISABLE_INTEGER_DOT_PRODUCT`), which RADV satisfies. Decode is the same
prepass behind a per-vendor `k` threshold (`ggml_vk_should_use_mmvq`: AMD uses
int8 once `k >= 2048`). The one architecture that never gets int8 activations at
prefill is coopmat2 (NVIDIA `VK_NV_cooperative_matrix2`), which force-converts
src1 to f16 at `ggml-vulkan.cpp:9163` and builds no q8_1 pipelines at all.

So **infr's int8-activation default is not a divergence from upstream**: the
coherent reference implementation reduces activations exactly the same way on
exactly this hardware.

#### Also ruled OUT by measurement — do not re-walk these

- **`mla.comp` is not a defect.** Two independent checks. (1) A DeepSeek-sized
  sweep (`n_head` 16, `kv_lora_rank` 512, `qk_nope_dim` 128, `qk_rope_dim` 64,
  `v_head_dim` 128) over `kv_len` 2…2048, with and without the `-DFREQ_FACTORS`
  build, against an f64 reference: max relative error 6e-7…4e-6. (2) The REAL
  layer-0 `Op::Mla` inputs (`q`, the f16 KV rows, `wk_b`, `wv_b`,
  `freq_factors`, `rows`=59, `kv_len`=59) captured out of the CPU backend's own
  arm and replayed through `Recorder::mla`: per-row cosine 1.00000000 against
  the CPU's output, max absolute error 1.8e-7.
- **Not the YaRN trunk scale, not the rope type, not the freq_factors ramp** —
  every constant read out of llama.cpp at the pinned revision and compared to
  what infr dispatches: `kq_scale` 0.11472137 on both,
  `llama_model_rope_type(LLM_ARCH_DEEPSEEK2)` is `LLAMA_ROPE_TYPE_NORM`
  (`neox: false`), and infr's `yarn_ff` divisors reproduce `rope_yarn_ramp`
  exactly (p=0 → 1.0, p=11 → 1.081081, p≥23 → 40.0).
- **Not the in-shader Q4_K WEIGHT dequant.** `native_decode.glsl`'s `dqblk` was
  read out of the device for EVERY element of the real
  `blk.0.attn_kv_a_mqa.weight` (Q4_K, 2048→576) by dispatching
  `native_gemv.comp` with one-hot activations: 1179648 elements, **0 not
  bit-identical** to `infr_gguf::dequant::dequant_block`.
- **Not `Op::EmbedGather`'s dequant of `token_embd`** (Q4_K, 2048×102400): 64
  rows spread across the vocabulary gathered on the GPU, 131072 elements, **0
  not bit-identical**.
- **Not `Op::RmsNorm` on `attn_norm`**: real weight, real embedding rows, eps
  from the file, against an f64 reference — max relative error 2.365e-7
  (256-thread prefill build) / 1.191e-7 (`-DWIDE` decode build).

All three dequant/norm results are guarded by
`crates/infr-vulkan/tests/weight_dequant_parity.rs`, and each assertion was
shown to go red before being trusted.

#### Coverage gaps, stated plainly

- The f32-activation row ("The activation-route ladder" below) also drops
  coopmat from the ATTENTION kernels (`INFR_COOPMAT=0` disables the device
  feature wholesale), so it is not a pure activation-precision A/B. Its pp512
  matching the earlier `exact_linear_acts` measurement to within a point is what
  makes it trustworthy as one anyway.
- The Metal MLA path was not looked at at all, and the residual fix was verified
  on CPU and Vulkan only. Metal shares the same `seam/runner/mla.rs` emit, so it
  gets the fix by construction, but nothing was RUN there.
- Whether V3/V3.2/V4 were affected is **untested**. They share the `MixerW::Mla`
  arm, so they were, but the 671B V3.2 has no llama.cpp oracle on this box (it
  cannot load there). `cpu_deepseek_v32_golden` was re-blessed afterwards (its
  comment records the 2026-08-12 re-bless and the text it now generates), but it
  locks what infr does, not what is correct — see
  [`deepseek-v32-real-file-gaps`](../backlog/deepseek-v32-real-file-gaps.md).

#### Considered and declined

**Landing the f16 activation route for `cfg.deepseek2`.** It is nearly free (see
the pp512 prices below) and its matmul really is more accurate than int8.
Declined: it did not fix the reported bug (the residual did), its CPU-agreement
gain was not even monotone across prompt lengths (worse than int8 at len 16 and
32, better at 56), and upstream ships int8 on this exact path. The lever already
exists as `INFR_TUNE=gemm.mmq=false` if a later slice wants to A/B it again —
nothing needs to be built.

##### The activation-route ladder

Entry dated 2026-08-11, closed 2026-08-12. DeepSeek-V2-Lite-Chat Q4_K_M on
Vulkan under RADV (driver version not stated in the source), whole-vocab
CPU-vs-Vulkan logits cosine on llama.cpp's 56-token sky-scattering ids:

| activation route                                                                                     | cos(cpu, vk) | pp512     | tg64  |
| ---------------------------------------------------------------------------------------------------- | -----------: | --------- | ----- |
| int8 `quant_q8` + dp4a mmq (shipping default)                                                        |       0.9385 | 977.6 t/s | 111.5 |
| f16 (`INFR_NO_MMQ=1` → coopmat GEMM, f16 A staging; since removed, today `INFR_TUNE=gemm.mmq=false`) |       0.9503 | 968.0 t/s | 111.6 |
| f32 (`INFR_NO_COOPMAT=1 INFR_NO_MMQ_FALLBACK=1 INFR_MOE_SMALL_M=64`)                                 |       0.9625 | 708.6 t/s | 111.2 |

f16 costs 1.0% of pp512 and f32 costs 27.5%; all three still degenerated end to
end.

## Stage 3 — `deepseek32` (V3.2)

**Progress: complete — a `deepseek32` model loads, builds a graph and
generates.** The indexer is wired end to end on CPU and Vulkan (executed on an
RX 7900 XTX under the validation layer) and typechecks on Metal, whose first
real execution is the macOS CI job's parity suite. What landed, on top of the
already-tested `Op::LayerNorm` and `Op::LightningIndexer`:

- **`Op::Rope` gained `neox`.** The indexer's rope is NEOX where the MLA rope
  beside it is NORM; `Op::Rope` had only the interleaved NORM pairing (the NEOX
  one existed solely fused inside `Op::QkNormRope`). CPU branches on the field;
  Vulkan compiles two more `rope.comp` builds (`rope_neox`, `rope_ff_neox`) and
  REFUSES `neox` on the f16-out / record-once paths, which have no such build;
  Metal carries it as a `RopeParams` field.
- **`Op::Mla` gained `key_bias`**, an optional additive `[rows, kv_len]` score
  mask, and **`Op::TopkMask`** expands the indexer's indices into it. `None` for
  `deepseek2`, where every backend takes exactly the code it took before.
- **The indexer's second KV cache rides the V side MLA leaves empty** — see
  `seam::kv_row_elems`, which answers
  `(kv_lora_rank + qk_rope_dim, indexer_head_size)` for `deepseek32`. Every
  geometry site (allocation, graph declaration, `fork`, `seed_from`, both VRAM
  estimates) therefore sizes and copies it without any of them growing a private
  branch. The allocation asserts the cache does not ring, because
  `Op::LightningIndexer` masks causally only.
- **The refusal is gone**, replaced by an assertion on `MlaW::indexer`: a
  `deepseek32` model whose indexer weights were not captured fails at the emit
  instead of degrading to the deepseek2 graph.

### The cache and mask decisions, with their costs

**Second cache on the V side.** One `indexer_head_size`-wide f16 row per token
per layer: on V3.2 that is 128 halves = 256 B/token/layer against MLA's 576
halves = 1152 B, so the KV footprint grows ~22%. It cannot ring (see above), so
it is sized at the full context like any non-SWA side.

**Mask, not gather.** `Op::Mla` takes the `[rows, kv_len]` f32 mask; the inner
loop pays one extra f32 load per key and the graph pays `rows × kv_len` floats
of scratch (16 MiB at a 512-row ubatch and an 8192 context — the same order as
the indexer's own score scratch, which was already there). The alternative,
membership-testing the index list inside the MLA kernel, needs no scratch but
scans `top_k` (≈2048 on V3.2) per (row, head, key) — three orders of magnitude
worse on the inner loop. The mask is also what llama.cpp materialises, so the
numerics are comparable term by term. **The FLOP saving is still not realised**;
a gather remains a pure optimisation on top.

### What is verified, and what cannot be

All verification of the indexer is synthetic — `tests/synthetic_deepseek2/`
builds a `deepseek32` GGUF from the same description as the `deepseek2` one plus
an indexer. A real V3.2 file exists locally, but it declares `deepseek2` and
carries no indexer tensors, so it cannot exercise any of this; the public files
that do declare `deepseek32` are far larger than this box can run.

- `synthetic_deepseek32_cpu_prefill_is_finite` — the whole model runs.
- `gpu_synthetic_deepseek32_matches_cpu` — CPU vs Vulkan: cosine
  `0.9999999999998446`, same top token, on the GPU box under the Khronos
  validation layer with zero VUID lines. Everything the indexer adds executes
  there: `layernorm.comp`, `rope.comp`'s `-DNEOX` build, the second `WriteKv`,
  `lightning_indexer.comp`, `topk_mask.comp`, `mla.comp`'s `-DKEY_BIAS` build.
- `synthetic_deepseek32_full_top_k_matches_no_indexer_at_all` — with
  `top_k >= kv_len` the mask is all-zero and the CPU logits are
  **bit-identical** (`max|Δ| = 0`) to the same model with no indexer at all.
  This is the property that makes the mask faithful, and it is also what proves
  the indexer perturbs nothing else. Its Vulkan twin can only assert ~1 ULP
  (`9.536743e-7`): the masked build's score is `red[0]*scale + kbias[j]`, which
  the compiler fuses into one FMA where the unmasked build rounds the product
  separately, so the two pipelines differ by a rounding even at `kbias == 0`.
- `synthetic_deepseek32_top_k_restricts_attention` — at `top_k = 5` of 8 keys
  the output moves by `max|Δ| = 2.52` against a logit rms of `1.11`. A version
  of this suite without that case would pass with the mask never reaching the
  kernel.
- `rope_neox_and_norm_parity` in `seam_op_parity/norm_rope.rs`,
  `topk_mask_parity` in `seam_op_parity/indexer.rs` and
  `mla_key_bias_removes_the_masked_keys` in `seam_op_parity/mla.rs` — op-level,
  CPU vs from-definition references and CPU vs Vulkan. The `key_bias` case
  checks the equivalence that matters: masking a key is exactly the key not
  being in the cache.
- `synthetic_deepseek32_indexer_selection_is_locked` — a tolerance-based lock on
  the restricted run's logits. It is a REGRESSION lock blessed from this
  implementation, not an independent oracle; what it buys is that the indexer's
  NEOX pairing and its `[rope | nope]` head order cannot change silently.
  **Re-blessed 2026-11-25 for the YaRN attention factor, not the indexer.** The
  fixture declares V2-Lite's YaRN multiplier, and `llama-context.cpp` sets
  `mscale = mscale_all_dims` for `LLM_ARCH_DEEPSEEK2` only. The old values were
  blessed under that `deepseek2` rule, which infr applied to `deepseek32` too
  (with a load warning): rope magnitude 1, score scale from
  `get_mscale(f, mscale_all_dims)`. The new ones are blessed under the
  reference's own `deepseek32` rule (`config::yarn_mscale_ratio`): magnitude
  `get_mscale(f, 1) / get_mscale(f, mscale_all_dims)`, score scale from
  `get_mscale(f, 1)`. `synthetic_deepseek32_yarn_rule_matches_the_reference`
  checks that rule independently of the lock: the fixture against a twin at
  V3.2's multiplier (magnitude 1, same score scale) whose MLA and indexer query
  rotary rows are scaled by the square of the magnitude computed in f64 from the
  formula. llama.cpp does not load the synthetic V3.2 file, so the rule is
  checked against the formula, not the engine.

Each of the three traps was applied as a perturbation, seen to fail, and
reverted (2026-08-10, CPU, `--test synthetic_deepseek2`; the lock's own scale is
logit rms `1.0331706e0`):

| perturbation                                     | what went red                    |            max\|Δ\| |
| ------------------------------------------------ | -------------------------------- | ------------------: |
| indexer roped NORM instead of NEOX               | the selection lock               |       `8.557266e-2` |
| indexer head read as `[nope \| rope]`            | the selection lock               |       `1.0638273e0` |
| `Op::Mla::key_bias` passed `None` (mask dropped) | the lock AND `top_k_restricts_…` | `2.5244246e0` / `0` |

The third row is the important one: with the mask dropped, `top_k = 5` and
`top_k >= kv_len` become **indistinguishable** (`max|Δ| = 0`), which is exactly
the failure a suite without that case would have shipped.

**Not verified, and not verifiable here:** anything against llama.cpp's own
numbers. There is no V3.2 GGUF that carries the indexer and no CPU oracle, so
the indexer's absolute scores, the top-k it picks on a real model, and the
resulting text are all unchecked. The synthetic harness proves the pieces agree
with their own specifications and with each other across backends; it cannot
prove the specification matches DeepSeek.

**Metal has not executed any of this.**
`cargo check -p infr-metal --target x86_64-apple-darwin` typechecks the new arms
and the four `mla_f16kv*` entry points; the macOS CI parity job is the first
thing that runs them. (And a `deepseek32` MoE layer cannot run on Metal at all
yet, for the router reasons in "What `infr` already has".)

**~80% of this is stage 2 copied verbatim.** llama.cpp's `deepseek32.cpp` is
deepseek2's absorbed MLA path plus the lightning indexer. Non-MLA is rejected
outright. No small model exists; budget for slow iteration.

Adds: `attention.indexer.head_count`, `attention.indexer.key_length`,
`attention.indexer.top_k`, and `f_norm_eps` hardcoded to `1e-6`.
`expert_gating_func` is **mandatory** here (no fallback), and `q_lora_rank` is
mandatory (no lite variant).

### The lightning indexer

Per layer, unconditionally. It computes a scalar relevance score per (query
token, key token) and keeps the top-k keys for the real attention.

```
w[h, t]     = (indexer_proj · x)[h, t] / sqrt(index_head_dim · index_n_heads)
score[t, j] = Σ_h  w[h, t] · ReLU( q[h, t] · k[j] )  + causal_mask[t, j]
top_k       = argsort_top_k(score, min(n_kv, index_topk))
```

Note: **one key head shared by all indexer query heads** (MQA), the **ReLU is
inside the head-weighted sum**, and the `1/sqrt(d·H)` normaliser is pre-folded
into `w` to avoid scaling a huge score tensor.

New tensors: `indexer.k_norm.{weight,bias}`, `indexer.proj.weight`,
`indexer.attn_k.weight`, `indexer.attn_q_b.weight`.

Traps, each of which produces silent wrongness:

- **The indexer's rope type is NEOX, hardcoded**, while the main MLA rope is
  NORM. Same width, same frequencies, different pairing. **Done**: `Op::Rope`
  carries a `neox` flag on all three backends (§ Stage 3 progress above).
  `Config::permute_qk_neox` is NOT the tool — it is model-wide and keyed on
  `attn_q`/`attn_k` tensor names, so it cannot say "this one projection ropes
  NEOX while the model's main rope is NORM" (see § Stage 1).
- **The indexer head layout is `[rope | nope]`** — the _opposite_ of the MLA
  head. Worse, llama.cpp writes the nope view's offset as `row_size(nope)`
  rather than `row_size(rope)`; these coincide only because both are 64 for
  V3.2. **Ported as the layout says**: rope occupies each head's first `n_rot`
  dims, which is what makes both indexer ropes a plain `Op::Rope` with no offset
  and no split (that op rotates `[0, rope_dim)` of each head and passes the tail
  through). This port therefore does not depend on the coincidence at all, and
  the synthetic fixture runs at `head_size = 24, n_rot = 16` — nope 8 ≠ rope 16,
  a geometry where the two readings genuinely differ. Note the consequence: on a
  hypothetical V3.2-shaped model with nope ≠ rope, llama.cpp's view arithmetic
  and this port would disagree, and llama.cpp would be the one reading a
  misaligned nope.
- `indexer_k_norm` is a real **LayerNorm with bias** (mean-centred), the only
  non-RMS norm anywhere in the family — `graph.rs` carried `RmsNorm` and
  `RmsNormAdd` and nothing mean-centred, so it needed a new op rather than a
  config flag. **Done**: `Op::LayerNorm` landed on CPU, Vulkan
  (`layernorm.comp`) and Metal (`layernorm_f32`), with `layernorm_parity` in
  `seam_op_parity/norm_rope.rs` checking the CPU kernel against a
  from-definition f64 reference, and the per-kernel harness's `norm` family
  (`infr-vulkan`'s `kernel_precision`) holding `layernorm.comp` to its own f64
  reference and bound. The arithmetic follows `ggml_compute_forward_norm_f32`:
  the BIASED variance estimator, `eps` INSIDE the sqrt, then `* weight` then
  `+ bias`. The `deepseek32` indexer emit is its only caller.
- The indexer keeps a **second, independent KV cache**: one
  `index_head_dim`-wide row per token per layer, on top of the 576-wide MLA
  cache. **Done**: it rides the V side MLA leaves empty (`seam::kv_row_elems`),
  and it must never ring.
- A **Hadamard rotation** is applied to q and k. It is an orthogonal transform
  applied identically to both, so dot products are preserved: it exists for
  quantisation friendliness and **can be skipped entirely** in an unquantised
  port.

### How top-k feeds attention

llama.cpp does **not** gather or compact. It builds a `-inf` mask everywhere
except the selected indices, adds it to the ordinary causal mask, and runs dense
attention over the full `n_kv`. The FLOP saving is not realised — only the
numerics are faithful.

**This is the interesting decision for `infr`.** A port that wants the actual
speedup must gather, and the selected indices are per (query token, stream), not
per head. Doing the mask version first is the safe order: it is checkable
against llama.cpp token-for-token, and the gather can follow as a pure
optimisation.

**Done, as the mask.** `Op::LightningIndexer` emits indices, `Op::TopkMask`
expands them into an additive `[rows, kv_len]` f32 mask (0 on the selected keys,
`-inf` elsewhere), and `Op::Mla::key_bias` adds it to the score. Costs are in §
Stage 3's "cache and mask decisions". `-inf` is safe rather than a large finite
negative because at least one key is always selected — `top_k >= 1`, and the
indexer ranks every causally-eligible key above every ineligible one — so each
row's softmax max is finite and `exp(-inf - max)` is 0 exactly.

## Stage 4 — `deepseek4` (V4-Flash / V4-Pro)

Stage 4 has its own document: [deepseek-v4.md](deepseek-v4.md). It holds the
status, the layer emit, the compressed tiers, the hyper-connection and
compressed-KV notes, and the V4-only caveats. The llama.cpp oracle is in
[deepseek-v4-oracle.md](deepseek-v4-oracle.md), and batched and layer-major
prefill in [deepseek-v4-prefill.md](deepseek-v4-prefill.md).

## Questions that were open, and what settled them

Checked against llama.cpp or a real file; ordered by how much damage a wrong
assumption would have done. Item 7 is still open (backlog).

1. **Head layouts and exact dims** — ✓ RESOLVED. The
   `192 / 576 / 512 / 64 / 128` figures came from conversion-script formulas;
   `cpu_deepseek_v32_config` now asserts the MLA dims off a real V3-scale GGUF,
   and `cpu_deepseek2_config` does the same for V2-Lite.
2. **ggml type ids in V4 GGUFs** — V4-only; see [deepseek-v4.md](deepseek-v4.md)
   § "Caveats".
3. **Whether N successive splits reproduce llama.cpp's tokenizer** (§0.2) — ✓
   RESOLVED (2026-08-09), for `deepseek-llm` only. `infr`'s ids were compared
   against `llama-tokenize --ids --no-bos --no-escape` on
   `deepseek-v2-lite-chat-q4_k_m.gguf`. Note that this GGUF is
   `tokenizer.ggml.pre == "deepseek-llm"`, **not** `deepseek-v3` — so what it
   exercises is the six-regex V1 list, the one that carried both transcription
   slips. They agreed **exactly on all 31 texts**, covering digits, decimals and
   grouped numbers, CJK, Hangul, Greek, Hebrew, Arabic, Devanagari, punctuation
   runs, code, emoji, CRLF, smart quotes and non-ASCII whitespace. So N
   successive `Isolated` splits do reproduce `unicode_regex_split` here.

   The comparison was shown to be capable of failing: re-introducing the U+0027
   slip made `infr` disagree with llama.cpp on 8 of 11 texts in the
   NBSP-before-punctuation battery (e.g. `"a \u{00A0}. b"` → llama.cpp
   `[64, 207, 1202, 13, 270]`, broken `infr` `[64, 30683, 13, 270]`).

   **The `deepseek-v3` list is checked against ids too**, on DeepSeek V4's
   vocabulary: `tokenizer.ggml.pre == "joyai-llm"` splits with the same list,
   and `deepseek_v4_tokenizes_as_llama_cpp` compares `infr`'s ids with
   `llama-tokenize`'s. **`deepseek-coder` has no token-id coverage**: no GGUF of
   that pre-type was available. It is structurally identical (same
   `build_multi_split_seq`) and byte-identical to the reference, and its chunk
   boundaries are pinned by the unit test, which is not the same as having been
   checked against llama.cpp. Re-open this if a matching GGUF appears.

4. **Shared-expert width when `n_shared_experts > 1`** — ✓ RESOLVED on V2-Lite
   (2 shared experts): see § Stage 1.
5. **`rope_off`** — ✓ RESOLVED (2026-08-06). `Op::Rope` only rotates standalone
   k_pe slices (extracted via `CopyStrided`, no nope prefix). The q_pe rope is
   done inside the MLA kernel at offset `qk_nope_dim` — the offset lives in the
   kernel, not in `Op::Rope`. No `rope_off` field needed.
6. **YaRN** — RESOLVED (2026-08-07). The per-dimension frequency ramp IS
   implemented and the mscale² is a constant (both folded per `ggml_rope_yarn` +
   `deepseek2.cpp:162-172`). The earlier note claimed the ramp is "INERT for
   default deepseek2 GGUFs" because it assumed the convert script never writes
   `rope.scaling.factor`/`type` — **wrong**: the V2-Lite Q4_K GGUF declares
   `rope.scaling.type = yarn`, `factor = 40`, `original_context_length = 4096`,
   `yarn_log_multiplier = 0.0707`, which makes llama.cpp set
   `yarn_ext_factor = 1.0` (llama-context.cpp:189-191) and run the FULL ramp at
   every context length. Without it, infr's greedy output was
   `"Reply Collabor…"` garbage while llama.cpp produced coherent text. The ramp
   lives in `Op::Rope.freq_factors` (per-pair divisors, computed in the seam
   from the corr_dims spectral ramp) plus the MLA kernels' internal q_pe rope;
   the mscale² is folded into the MLA attention scale as a constant
   (`mscale = 1 + 0.1·log_mul·ln(factor)`, applied via
   `mla_scale = mscale²/√(qk_nope + qk_rope)` — note `qk_nope = head_k_mla` is
   128 for V2-Lite, so the denominator is √192, not √576). The rope vector
   magnitude `m` (`Config::mla_rope_magnitude`, llama.cpp's `attn_factor_org`)
   is a separate factor ggml's rope puts on `q_pe` and `k_pe` (and V3.2's
   indexer q and k). It is 1 for every published file; when it is not, the
   runner multiplies the query's rotary columns by `m²` with an `Op::MulVec`
   before `Op::Mla` (and before `Op::LightningIndexer` on deepseek32), which
   gives the same scores, and emits nothing when it is 1.
7. **DeepSeek's EOS** — open; tracked in
   [`deepseek-tokenizer-checks`](../backlog/deepseek-tokenizer-checks.md).
8. **`LLM_TENSOR_ATTN_KV_NORM` and `LLM_TENSOR_ATTN_KV_A_NORM` share the on-disk
   name** `blk.%d.attn_kv_a_norm`. Two enum values, one string — not
   distinguishable on disk.
9. **llama.cpp's V4 support is young** — V4-only; see
   [deepseek-v4.md](deepseek-v4.md) § "Caveats".

## The 2026-08-11 reference pull, itemised

Recorded 2026-08-11, when the llama.cpp checkout was pulled to the pin this
document names:

The checkout was pulled from `b10218-1-gc629da5`
(`c629da565c80b0b17fac6262acdca4d772e745d8`) to `b10356-2-g030ebb5`
(`030ebb558a5820b444a8f836ed5cdd46c9b4bd7a`) — 139 commits, and all four files
`docs/models/deepseek.md` names as the source of its maths changed.
`docs/models/deepseek.md`'s pin line was updated to the new SHA in the same
pass.

**Re-verified unchanged** (each by extracting the block from both revisions and
diffing a non-empty extraction, not by reading a diffstat):

- The trunk **YaRN pre-scale** in `deepseek2.cpp`'s `graph::graph` —
  `attn_factor_org`, `mscale`, `kq_scale` — byte-identical.
- The **lightning indexer** in `deepseek32.cpp` — every line of the indexer body
  is unchanged; the file's additions are all MTP.
- The **hyper-connection helpers** in `deepseek4.cpp` — `build_hc_pre`,
  `build_hc_post`, `build_hc_head` — 201 lines compared, identical.
- **`build_moe_ffn`'s router bias** in `llama-graph.cpp` — the bias is still
  added to `probs` (the gated/sigmoid output) and not to `logits`, which is the
  semantics `fa6a7a8` fixed on the Vulkan side.

**Changed, and worth knowing:**

- `build_moe_ffn` changed by **exactly one line**: the asymmetric-gate SwiGLU
  clamp arm, previously `arch == LLM_ARCH_DEEPSEEK4`, now also fires for
  `LLM_ARCH_DFLASH` when `dsv4_hc_mult > 0`. The clamp maths itself
  (`ggml_clamp(gate, -INFINITY, limit)` with a symmetric `[-limit, limit]` on
  `up`) is untouched.
- `deepseek4.cpp` now reads `swiglu_clamp_exp` / `swiglu_clamp_shexp` over
  `n_layer_all` rather than `n_layer()` — an array **length** change to cover
  MTP layers, not a change to the clamp.
- `deepseek32.cpp`'s layer-count→model-type switch moved from `case 62` to
  `case 61`, consistent with it now switching on `hparams.n_layer()` (trunk
  only) rather than the all-layers count.
- **A second copy of the YaRN pre-scale now exists** in `deepseek2.cpp`'s new
  `graph_mtp`, and it divides by `n_embd_head_k_mla` where the trunk copy
  divides by `n_embd_head_k`. Flagged because `docs/models/deepseek.md` treats
  the YaRN block as having one home; anyone re-deriving it from upstream will
  now find two, and should read the trunk one.
- MTP/NextN support landed for **V3.2 and V4** (`graph_mtp` in both
  `deepseek2.cpp` and `deepseek32.cpp`, plus `load_mtp`/`TENSOR_SKIP` loader
  plumbing). `infr`'s MTP work may want to track it; not assessed here.

**Not checked:** everything else in the 139 commits. The Vulkan backend moved
only three commits in that range (a submission-batching fix,
`GATED_LINEAR_ATTN`, and a `topk_moe` fusion extension), so none of them touched
its capability probing; no other subsystem was diffed.

## The attention temperature and the MLA magnitude: oracle findings

Recorded 2026-11-25, when `Op::AttnTemp` and the MLA rope magnitude landed (for
[`attention-temperature-mla-left`](../backlog/attention-temperature-mla-left.md)),
from runs of the synthetic Mistral-Large-3 and deepseek2 files against llama.cpp
and the CPU reference:

- **llama.cpp's CPU flash-attention path rounds the query to f16**, which put it
  4e-3 (max logit difference) from infr on the synthetic Mistral-Large-3 file at
  an f32 KV cache; with `--flash-attn off` the two are 4e-6 apart (measured
  2026-11-25, `030ebb5`). An oracle fixture that should judge differences below
  that needs the flag, as `synthetic_mistral_large3_*` does.
- **`synthetic_deepseek2_mla_magnitude_without_a_multiplier_matches_the_reference`
  holds to `NO_MULTIPLIER_TOL` (2e-4) of the logit rms**, because moving the
  twin's gain by one f32 ulp moved that file's logits by up to 1.12e-4 of their
  rms (measured). The power-of-two cases agree to the bit.

Quantizing the oracle file's experts to Q8_0 so llama.cpp sees the batched chunk
was tried and left: infr's CPU then missed llama.cpp by 2.08e-2 / 1.31e-2 /
7.5e-4 at 16 / 17 / 40 tokens (f32 KV, flash attention off), with the
temperature off as far apart at 16 tokens, so the gap is the expert activations'
int8 rounding (infr's float reference backend was 4.3e-2 to 5.2e-2 away), not
the temperature, and too wide to judge a row mapping (the per-head red moved the
f32 oracle by 5.9e-3). Measured 2026-11-25.

## What was not covered

- `deepseek2-ocr` — out of scope.
- The DSpark speculative module — V4-only; see [deepseek-v4.md](deepseek-v4.md)
  § What was not covered.
- V3.2's **NextN** tensors — loaded but skipped by llama.cpp.
- Performance. This page is about correctness only. Nothing here is measured,
  and no throughput claim is made.
