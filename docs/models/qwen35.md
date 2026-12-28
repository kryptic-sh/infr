# Qwen3.5 / Qwen3.6 (`qwen35`) support

Both `unsloth/Qwen3.5-*` and `unsloth/Qwen3.6-*` GGUFs declare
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

## Fine-tunes

Fine-tunes on `qwen35` / `qwen35moe` run unchanged. **Ornith-1.0**
(DeepReinforce.AI, agentic coding) was validated 2026-07-09: the 9B rides
`qwen35` and the 35B rides `qwen35moe` with no code changes
(`infr run ornith-ai/Ornith-1.0-9B-GGUF:Q4_K_M "..."`). Prism ML's
Ternary-Bonsai 2 also rides `qwen35`, through the `prism.hadamard` weight
contract ([bonsai.md](bonsai.md)).

## References (read for math, reimplement — both MIT)

- HF transformers `modeling_qwen3_next` (recurrence: fused_recurrent +
  chunk_gated_delta_rule)
- llama.cpp `src/models/qwen3next.cpp` (GGUF tensor→role mapping, ggml_ssm_conv
  usage)
