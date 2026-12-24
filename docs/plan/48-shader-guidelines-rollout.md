# 48 — Shader guidelines rollout across all models and formats

**Status:** approved 2026-12-25; S1 next.

## Goal

Bring every Vulkan weight format, attention/KV path, and elementwise/MoE/EXL3
kernel up to the eight rules in
[`docs/internals/shader-guidelines.md`](../internals/shader-guidelines.md), in
priority order: highest-leverage dispatch cuts and correctness/portability
guards first, then weight-format and prefill/decode kernel gaps, then cleanup
and Metal parity follow-ups.

Every slice keeps accuracy held (bit-identical where promised, or within
existing tolerance rows on every model it touches) and records shallow plus
`pp512@d16384` / `pp512@d32768` A/B figures on the hardware it targets.

## Gap matrix

### Weight formats

| Format family                  | Open guideline gaps                                                                           | Slice  |
| ------------------------------ | --------------------------------------------------------------------------------------------- | ------ |
| `Q4_K`, `Q5_K`                 | Packed metadata (`wb_k4`) missing on `Q5_K` and remaining `Q4_K` builds (`FUSE_QUANT`, `_o2`) | S7     |
| `Q6_K`, `Q3_K`, `Q8_0`, `Q4_0` | Odd-stride funnel-shifted `rw4` / SWAR weight loads across `native_gemm_mmq_*`                | S7     |
| `Q5_0`, `Q5_1`                 | Missing `mmq_wide`, `i8cm_kq` and `kq_fma` prefill tile coverage                              | S8     |
| `NVFP4`                        | Per-element `dq()` loop; `dqblk` run-decode still open                                        | S7     |
| `F16`                          | Narrow `float16_t[]` reads; missing `MR=16` band and wide prefill tile                        | S6, S9 |
| `PTQ1_0`, `Q1_0`, `TQ1_0`      | Float fallback instead of int8 `dp4a` + `MROW` tier                                           | S9     |
| `EXL3`                         | Missing `saddr` BDA, `wave64.glsl`, `USE_RES`, `MROW`, and fused prefill trellis GEMM         | S11    |

### Attention and KV formats

| Kernel area                 | Open guideline gaps                                                                          | Slice |
| --------------------------- | -------------------------------------------------------------------------------------------- | ----- |
| Staged flash prefill        | `attn_flash_partial` / `attn_flash_warp` 32-row tile needs 33,152 B (> 32 KB LDS)            | S3    |
| Flash & decode combine      | Runs `attn_flash_combine` / `attn_combine_live` even when `n_splits == 1`                    | S5    |
| Subgroup width portability  | `attn_flash_sg`, `attn_ktile`, `attn_nc_fa` unguarded for wave64 / clustered ops             | S2    |
| F16 decode RoPE + KV        | Narrow `float16_t[]` path in `rope.comp`, `attn_kv.comp`, `store_f16.comp`                   | S6    |
| Quantized KV, MLA, DeltaNet | Missing `-DUSE_PARAMS` / BDA replay (`quant_kv`, `store_kv_dense`), `mla.comp`, 0-LDS decode | S10   |

### Elementwise, MoE and producer-quant fusion

| Kernel area                | Open guideline gaps                                                                             | Slice |
| -------------------------- | ----------------------------------------------------------------------------------------------- | ----- |
| Biased-QKV memoization     | `lower_op` clears `mmv_memo` before `Op::AddBias` (Qwen2 re-quantizes `norm_out` 3×/layer)      | S1    |
| Subgroup width portability | `moe_topk`, `native_mmv`, `native_gemm_fma`, `native_gemm_i8cm_kq`, unpinned `native_mmv_mrow`  | S2    |
| Producer + Q8 fusion       | Missing `-DQ8` on `silu_mul*`, `rmsnorm_add`/`gate`, `attn_combine_live`, `hadamard`, `m > 1`   | S4    |
| Hadamard LDS               | `hadamard.comp` LDS footprint can be reduced for higher occupancy                               | S10   |
| Elementwise & MoE cleanup  | `vec4` + `exact_div.glsl` in `layernorm`, `add`, `softcap`, `moe_accumulate*`; Metal follow-ups | S12   |

## Ordered slices

### S1 — Preserve `mmv_memo` across non-aliasing ops

Keep `LowerCtx::mmv_memo` alive across non-aliasing ops such as `Op::AddBias`
instead of unconditionally clearing it on every `lower_op` entry, so biased-QKV
models (Qwen2) quantize `norm_out` once per layer instead of 3×.

- **Closes:** [`qwen2-qbias-mmv-memo`](../backlog/qwen2-qbias-mmv-memo.md).

### S2 — `wave64.glsl` and subgroup-width portability sweep

Bring `moe_topk`, `attn_flash_sg`, `attn_ktile`, `attn_nc_fa`, `native_mmv`,
`native_gemm_fma` and `native_gemm_i8cm_kq` onto `wave64.glsl`, guard
`subgroupClustered*` uses, and pin required subgroup widths on
`native_mmv_mrow` builds (with host-test enforcement).

- **Closes:**
  [`unpinned-subgroup-width`](../backlog/unpinned-subgroup-width.md).

### S3 — Sub-32 KB LDS guard and fallback for staged flash prefill

Gate staged flash prefill (`attn_flash_partial` / `attn_flash_warp`, 33,152 B
at `BM=32`) on its actual shared-memory requirement and provide a sub-32 KB
fallback so 32 KB-LDS devices never fail pipeline creation.

- **Closes:** [`flash-stage-tile-32k`](../backlog/flash-stage-tile-32k.md).

### S4 — Producer + Q8 fusion (`-DQ8`) across remaining producers

Extend fused `-DQ8` output to `silu_mul`, `silu_mul_fused`, `rmsnorm_add` /
`rmsnorm_gate`, `attn_combine_live` and `hadamard`, and extend `-DQ8` to
multi-row `m > 1` where measured beneficial.

- **Advances:** [`int8-quantize-fusion`](../backlog/int8-quantize-fusion.md),
  [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md).

### S5 — Single-split combine skip for flash and decode attention

Skip `attn_flash_combine` when `n_splits == 1` in `attn_flash_reg`,
`attn_flash_warp` and staged flash (`recorder/attention_prefill.rs`), and skip
`attn_combine_live` for single-split shallow `attn_decode` (saving 28
dispatches/tok on Qwen3-0.6B).

- **Closes:**
  [`single-split-attn-combine-skip`](../backlog/single-split-attn-combine-skip.md).

### S6 — Coalesced F16 decode RoPE + KV path and `float16_t[]` elimination

Replace narrow `float16_t[]` storage loads with coalesced 32-bit/128-bit loads
and unpacked register math across `rope.comp`, `attn_kv.comp`, `store_f16.comp`
and `native_gemv_f16_anyk*.comp`.

- **Advances:** [`f16-gemv-structure`](../backlog/f16-gemv-structure.md).

### S7 — Packed metadata, `rw4`/SWAR loads, and `NVFP4` run-decode

Add `wb_k4` packed metadata headers to `Q5_K` and the remaining `Q4_K` builds,
adopt funnel-shifted `rw4` / SWAR weight loads across `native_gemm_mmq_*`, and
resolve `NVFP4` `dqblk` run-decode.

- **Closes:**
  [`q4k-packed-metadata-left`](../backlog/q4k-packed-metadata-left.md).
- **Advances:** [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md),
  [`nvfp4-run-decode`](../backlog/nvfp4-run-decode.md).

### S8 — Complete `mmq_wide`, `i8cm_kq` (`Q5_0`/`Q5_1`), and `kq_fma` coverage

Finish `Q5_0` / `Q5_1` coverage in `mmq_wide` and `i8cm_kq`, and complete the
remaining float prefill tile (`kq_fma`) formats.

- **Tracks:**
  [`float-prefill-tile-formats`](../backlog/float-prefill-tile-formats.md).

### S9 — `PTQ1_0`/`Q1_0`/`TQ1_0` int8 `dp4a` + `MROW` and F16 `MR=16` / prefill

Move `PTQ1_0`, `Q1_0` and `TQ1_0` onto the int8 `dp4a` + `MROW` tier, and add
the F16 `MR=16` band and wide prefill tile.

- **Tracks:** [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md),
  [`f16-gemv-structure`](../backlog/f16-gemv-structure.md).

### S10 — Record-once replay, BDA parity, MLA, DeltaNet, and Hadamard LDS

Add `-DUSE_PARAMS` record-once replay and BDA parity for quantized KV
(`quant_kv`, `store_kv_dense`) and `mla.comp`, build a 0-LDS single-warp
`deltanet_decode`, and shrink `hadamard.comp` LDS usage.

- **Tracks:** [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md),
  [`deepseek-mla-occupancy-arm`](../backlog/deepseek-mla-occupancy-arm.md).

### S11 — EXL3 `saddr` BDA, `wave64.glsl`, `USE_RES`, `MROW`, and prefill GEMM

Bring the native EXL3 Vulkan kernels onto scalar-base BDA (`saddr`),
`wave64.glsl`, `-DUSE_RES`, `MROW` multi-row decode/short-turn, and a fused
prefill trellis GEMM.

- **Tracks:** [`exl3-native-speed`](../backlog/exl3-native-speed.md),
  [`exl3-vulkan-left`](../backlog/exl3-vulkan-left.md).

### S12 — Elementwise `vec4` + `exact_div.glsl` cleanup and Metal follow-ups

Vectorize `layernorm`, `add`, `softcap` and `moe_accumulate*` with `vec4` loads
and `exact_div.glsl`, and track the corresponding Metal parity follow-ups.

- **Tracks:**
  [`metal-kv-quant-prepass`](../backlog/metal-kv-quant-prepass.md),
  [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).
