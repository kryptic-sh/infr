# Qwen3.5 / Qwen3.6 / Qwen3.8-27B (`qwen35`) support

The `unsloth/Qwen3.5-*`, `unsloth/Qwen3.6-*` and Qwen3.8-27B GGUFs declare
`general.architecture = qwen35`: a hybrid of **gated DeltaNet linear-attention**
layers and **gated full-attention** layers, with SwiGLU (dense for ≤1B; MoE for
larger) and sectioned RoPE. Our engine is a pure transformer, so this is a
net-new architecture family. (Qwen3.6 has no ≤1B variant; smallest is 27B. The
development model is `unsloth/Qwen3.5-0.8B-GGUF:Qwen3.5-0.8B-Q4_K_M.gguf`.)

> **Not Qwen3-Next.** llama.cpp's `qwen3next` is a _sibling_ arch in the same
> DeltaNet family, but its V heads broadcast differently — Qwen3-Next in blocks
> (`[k0_v0, k0_v1, k1_v2, k1_v3]`), Qwen3.5 interleaved
> (`[k0_v0, k1_v1, k0_v2, k1_v3]`, the `h % n_khead` tiling infr implements). A
> `qwen3next` GGUF through this code would be silently wrong; the arch gate
> rejects it on purpose. `qwen35moe` is its own arch string: the same skeleton
> with routed experts and a shared expert, supported on the same path.

## 0.8B config (metadata)

- block_count=24, embedding_length=1024, context_length=262144
- full_attention_interval=4 → attention layers at i where (i+1)%4==0 → **layers
  3,7,11,15,19,23** (6 attention); the other **18 are linear (gated DeltaNet)**.
- ssm: conv_kernel=4, state_size=128, inner_size=2048, group_count=16,
  time_step_rank=16
- attention: head_count=8, head_count_kv=2, key_length=value_length=256
- rope: dimension_count=64, dimension_sections=[11,11,10,0], freq_base=1e7
- rms_eps=1e-6

### Derived dims (llama.cpp reuses SSM hparam fields)

- head_k_dim = state_size = 128 ; num_k_heads = group_count = 16 → key_dim =
  2048
- num_v_heads = time_step_rank = 16 ; d_inner = inner_size = 2048 → head_v_dim =
  128
- conv_channels = d_inner + 2*group_count*state_size = 2048 + 4096 = **6144** (=
  attn_qkv out)

## Linear layer (gated DeltaNet) — per layer tensors

- attn_norm[1024] (input RMSNorm)
- attn_qkv[1024,6144] → q(2048)+k(2048)+v(2048) (NO z here)
- attn_gate[1024,2048] → z (the output gate)
- ssm_conv1d[4,6144] depthwise causal conv over the 6144 qkv channels
- ssm_beta[1024,16] → b ; ssm_alpha[1024,16] → a (per v-head)
- ssm_a[16] = −exp(A_log) ; ssm_dt.bias[16]
- ssm_norm[128] (RMSNorm over head_v_dim)
- ssm_out[2048,1024]
- ffn_norm? (post_attention_norm[1024]) + ffn_gate/up[1024,3584] +
  ffn_down[3584,1024]

### Forward (per token, decode/recurrent form — matches HF `fused_recurrent_gated_delta_rule`)

1. x = rmsnorm(hidden, attn_norm)
2. qkv = x @ attn_qkv → [6144]; z = x @ attn_gate → [2048]
3. qkv = silu(causal_conv1d(qkv, ssm_conv1d, k=4)) (per-channel depthwise; state
   = last k-1 cols)
4. split qkv → q[16×128], k[16×128], v[16×128]
5. b = x@ssm_beta[16]; a = x@ssm_alpha[16]; beta = sigmoid(b); g = ssm_a \*
   softplus(a + ssm_dt.bias) (g ≤ 0, per v-head)
6. per head h (q,k L2-normed, scale=1/sqrt(128)): S = S _ exp(g_h) (S:
   [head_k_dim=128, head_v_dim=128]) kv = kᵀS ; delta = (v − kv) _ beta_h ; S +=
   k ⊗ delta ; out_h = qᵀS (out [128])
7. out = silu_gated_rmsnorm(out, ssm_norm, gate=z): rmsnorm(out)\*silu(z) (per
   head_v_dim)
8. y = out @ ssm_out → [1024]; hidden += y
9. h2 = rmsnorm(hidden, post_attention_norm); hidden += swiglu_ffn(h2) (note:
   confirm whether attn_norm/ffn ordering uses pre+post norms — see graph
   build_layer)

## Merged tensors

Newer llama.cpp converters merge two pairs of a linear layer's weights, and
ggml-org's Qwen3.8 GGUFs are written that way. Both `qwen35` and `qwen35moe`
files load in either spelling:

| Merged tensor    | Rows, in stored order    | Split names                  |
| ---------------- | ------------------------ | ---------------------------- |
| `attn_qkv_gate`  | conv_channels, d_inner   | `attn_qkv`, then `attn_gate` |
| `ssm_beta_alpha` | num_v_heads, num_v_heads | `ssm_beta`, then `ssm_alpha` |

The order is that of the converter's `_SHARED_INPUT_MERGES`
(`conversion/qwen.py`) and of the slices `qwen35.cpp` takes of the product.
`Gguf::open` lists each part under its split name, as a range of the merged
tensor's bytes, so nothing is copied and the graph and the kernels are those of
a split file.

A file is refused when the merged tensor's rows are not the sum of the parts',
when it also holds one of the parts (llama.cpp reads the merged one, then
refuses the unused other), and when the merged tensor is `i2_s`, whose one scale
at the end of the whole tensor no range of its rows includes. A `.scale` beside
a merged tensor is refused as one beside a part is.

## Attention layer — per layer tensors

- attn_norm[1024]; attn_q[1024,4096]=q(8×256)+gate(2048);
  attn_k[1024,512]=2×256; attn_v[1024,512]
- attn_q_norm[256], attn_k_norm[256] (per-head RMSNorm); attn_output[2048,1024]
- ffn\_\* same as above

### Forward: standard GQA softmax attention, head_dim=256, 8 q / 2 kv heads, sectioned RoPE

(dimension_sections [11,11,10,0]); output gated by sigmoid(gate) before
attn_output.

## State caches (decode)

- conv state: per linear layer, [conv_channels=6144, k-1=3] rolling window.
- recurrent state: per linear layer, [num_v_heads=16, head_k_dim=128,
  head_v_dim=128] f32.
- KV cache: only for the 6 attention layers (head_dim 256).

**Recorded 2026-11-24 (`d9e46449`): Qwen3.5-0.8B's state buffers against the
VRAM guard's minimum, in the refuse rung (`kv_guarded_bytes`) and the KV
estimate (`kv_bytes_estimate_fmt`).** The guard (and so the floor) counts only
buffers of at least `infr_vulkan::VRAM_GUARD_MIN_ALLOC`: on Qwen3.5-0.8B each
DeltaNet layer's S state is exactly 1 MiB and counts, and only its 73 728-byte
convolution state is skipped (18 layers x (73 728 + 1 048 576) = 20 201 472
bytes, the snapshot the estimate adds).

## How it runs

- **On the shared transformer runner** (`seam::generate_dense_backend`) via
  `MixerW::DeltaNet`, on CPU, Vulkan and Metal — the same run / serve / bench
  paths, multi-slot serve, and shared-path optimizations as every other arch.
- **The no-rewind rule.** DeltaNet layers keep conv/S state in the session's
  per-layer buffers (fixed f32, no KV). The session reuses that state only on an
  EXACT prompt extension: recurrent state cannot rewind, so anything else
  zero-resets and re-prefills.
- **The interleaved q+gate trap.** `attn_q` packs query and gate INTERLEAVED PER
  HEAD — `[h0 q | h0 gate | h1 q | h1 gate | …]` — not as two contiguous blocks.
  Splitting it as two blocks was the one real bug of the CPU reference bring-up.

## Qwen3.8-27B against llama.cpp

Checked 2026-12-28 on a Ryzen 5 7600 and an RX 9060 XT (RADV, Mesa 26.3.1)
against llama.cpp `89a6a470`: unsloth's UD-Q3_K_XL, which keeps the split names
and is resident on that card, on infr `ad41f807f`, and ggml-org's Q4_K_M, which
holds the merged tensors, on `5aa099387` with the loader splitting them.

Both sides ran the same token ids: `llama-debug --save-logits` wrote llama.cpp's
last row and its ids, which the ignored tests
`cpu_prefill_matches_llama_debug_dump` and
`gpu_prefill_matches_llama_debug_dump`
(`crates/infr-llama/tests/cpu_backend/llama_dump.rs`) read. For every position,
llama.cpp's came from one `llama_decode` with all logits kept, and infr's from
`SeamModel::forced_logits` with `PrefillHead::All`.

The last prompt row against llama.cpp's CPU, as the cosine of the next-token
probabilities. The five likeliest tokens are the same in every cell:

| Prompt tokens | Q3 CPU  | Q3 RX 9060 XT | Q4 CPU  |
| ------------- | ------- | ------------- | ------- |
| 5             | 0.99993 | 0.99992       | 0.99997 |
| 43            | 0.99117 | 0.99507       | 0.99856 |
| 594           | 0.99961 | 0.99865       | 0.99956 |
| 2413          | 1.00000 | 1.00000       | 0.99869 |

The 43-token prompt ends in a flat row (entropy 3.60 nats, margin of the
likeliest token 0.34). Every position of UD-Q3_K_XL shows no defect there: KL
divergence from llama.cpp's CPU in nats, with llama.cpp's own Vulkan backend as
the yardstick, and infr's CPU reference, which decodes the weights to f32:

| Prompt tokens | Run              | KL mean | KL max  | Same top-1 |
| ------------- | ---------------- | ------- | ------- | ---------- |
| 5             | llama.cpp Vulkan | 0.00141 | 0.00182 | 5 / 5      |
| 5             | infr RX 9060 XT  | 0.00153 | 0.00211 | 5 / 5      |
| 5             | infr CPU         | 0.00166 | 0.00199 | 5 / 5      |
| 5             | infr f32 CPU     | 0.00136 | 0.00159 | 5 / 5      |
| 43            | llama.cpp Vulkan | 0.00326 | 0.02388 | 42 / 43    |
| 43            | infr RX 9060 XT  | 0.00133 | 0.00673 | 42 / 43    |
| 43            | infr CPU         | 0.00207 | 0.00971 | 42 / 43    |
| 43            | infr f32 CPU     | 0.00131 | 0.00607 | 42 / 43    |
| 594           | llama.cpp Vulkan | 0.00632 | 0.04700 | 560 / 594  |
| 594           | infr RX 9060 XT  | 0.00402 | 0.04875 | 571 / 594  |
| 594           | infr CPU         | 0.00506 | 0.06025 | 567 / 594  |

infr is not inside the yardstick everywhere. On the RX 9060 XT and the CPU its
mean and largest KL at 5 tokens and its largest at 594 are above llama.cpp's
own, the last by 4% on the card and 28% on the CPU.

UD-Q3_K_XL also answered a chat with thinking on and off, and a tool call and
its follow-up through `infr serve`, stopping where it should.

The 2413-token row of Q4_K_M is further off than that of UD-Q3_K_XL (largest
logit difference on the CPU 1.25 against 0.63) and has not been held to the
yardstick yet.

Not checked: the f32 reference at 594 tokens, every position at 2413, a deeper
prompt, any position but the last on Q4_K_M, and Q4_K_M's logits on a GPU, where
16 GB of memory has to stream it.

## Fine-tunes

Fine-tunes on `qwen35` / `qwen35moe` run unchanged. **Ornith-1.0**
(DeepReinforce.AI, agentic coding) was validated 2026-07-09: the 9B rides
`qwen35` and the 35B rides `qwen35moe` with no code changes
(`infr run ornith-ai/Ornith-1.0-9B-GGUF:Q4_K_M "..."`). A `qwen35moe` file with
an MTP head (`nextn_predict_layers = 1`) self-speculates through the same
`INFR_MTP=1` path as `qwen35`'s, its head layer's FFN being the MoE one, and
speculative verify accepts a `qwen35moe` target (only the MTP loop has been run
on one; every other MoE arch stays refused) ([`mtp.md`](mtp.md)). Prism ML's
Ternary-Bonsai 2 also rides `qwen35`, through the `prism.hadamard` weight
contract ([bonsai.md](bonsai.md)).

## Qwen3.8-27B and Qwen3.8-2.4T-A95B notes

- **`Qwen/Qwen3.8-27B` (`qwen35`, 27.3 B):** `block_count=64`,
  `embedding_length=5120`, `head_count=24`, `head_count_kv=4`,
  `key_length=value_length=256`, `feed_forward_length=17408` (dense),
  `ssm.conv_kernel=4`, `state_size=128`, `group_count=16`, `time_step_rank=48`
  (3× value:key head ratio via `h % nk`), `ssm.inner_size=6144`,
  `full_attention_interval=4`, `rope.dimension_count=64`,
  `dimension_sections=[11,11,10,0]`, `freq_base=1e7`, `rms_eps=1e-6`, untied
  `output.weight`. `ggml-org/Qwen3.8-27B-GGUF:Q4_K_M` is 18.07 GiB.
  - **`output_gate_type: "swish"`** in the HF config is a dead key: neither
    `llama.cpp` nor HF `modeling_qwen3_5.py` reads it; both hardcode
    `sigmoid(gate)`, matching infr. Do not change infr to a swish gate.
  - **MTP sidecar and vision:** `mtp-Qwen3.8-27B-Q4_0.gguf` is a separate GGUF
    (`block_count=65`, `nextn_predict_layers=1`, `blk.64.*` plus copies of
    `token_embd`/`output`/`output_norm`), unreachable until sidecar GGUF loading
    exists ([`mtp.md`](mtp.md)). `mmproj-*.gguf` vision projectors are ignored;
    text-only inference works cleanly without reserving image token IDs.
- **`Qwen/Qwen3.8-2.4T-A95B` (`qwen35moe`, 2.446 T):** 92 layers, hidden 8192,
  64 heads / 4 KV, `head_dim=256`, 512 experts (10 active),
  `moe_intermediate_size=2048`, shared expert, 128:16 value:key head ratio,
  text-only (no mrope sections or vision). Smallest quant
  (`unsloth/Qwen3.8-2.4T-A95B-GGUF:UD-Q1_0`) is 397.3 GB across 10 shards,
  exceeding local disk; config parses only, never loaded or claimed supported.
  The 512-expert `moe_topk.comp` / `MOE_TOPK_MAX_EXPERTS` ceiling is fixed,
  while >256-expert runtime routing parity stays in
  [`qwen38-flash-next-verification`](../backlog/qwen38-flash-next-verification.md).

## References (read for math, reimplement — both MIT)

- HF transformers `modeling_qwen3_next` (recurrence: fused_recurrent +
  chunk_gated_delta_rule)
- llama.cpp `src/models/qwen3next.cpp` (GGUF tensor→role mapping, ggml_ssm_conv
  usage)
