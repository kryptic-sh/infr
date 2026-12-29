# Shader guidelines rollout across all models and formats

**Status:** in progress (2026-12-25): S1 (`088a1540`), S2 (`30fb72b0`;
`wave64.glsl` sweep confirmed clean), S3 (`bc5e27a2`), S4
`silu_mul`/`attn_combine`/`rmsnorm_gate_q8`/`hadamard_q8` (`4d9416aa`,
`c227d836`, `rmsnorm_gate_q8`, `hadamard_q8`; `rmsnorm_add` skipped; `m > 1`
`-DQ8` fusion implemented, pending GPU parity + ABBA benchmarks), S5
(`111d976c`), S6 (`91d6edcf` `rope`, `attn_kv`, `native_gemv_f16_anyk*.comp`;
`store_f16.comp` intentionally stays on `float16_t`), S7 Part A (`Q4_K`/`Q5_K`
packed metadata), S7 Part B `q2_0` / `q6_k` MMQ wide loads (`43f925ee`), S7 Part
C `q4_0` / `q4_1` / `q5_1` / `q5_k` MMQ wide loads, S7 `NVFP4` `dqblk`
run-decode (`5e13ba640`), S8 `mmq_wide`, `i8cm_kq` and `kq_fma` for
`Q5_0`/`Q5_1` (`kq_fma`: `60b4e837a`), S9 (F16 `MR=16` band,
`Q1_0`/`PQ1_0`/`PTQ1_0`/`TQ1_0` int8 `dp4a` + `MROW` + 1-warp decode/verify, and
wide `F16`/`BF16`/`F32` FMA prefill tile), S10 `mla.comp` `kread2` (`38291e127`,
PR #158; hardware A/B perf owed), `deltanet_decode` (0-LDS single-warp decode),
and `hadamard.comp` LDS reduction (`d85631f65`), S11a EXL3 `saddr` BDA /
`wave64.glsl` / `USE_RES` (`51f3aadfc`) and S11b EXL3 `MROW` (`m = 2..=8`), and
S12 Vulkan work (`5779afacb`, PR #156; `exact_div.glsl` on `layernorm`/`softcap`
dropped per `docs/internals/math.md`) done; next: S11c (EXL3 prefill trellis
GEMM).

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

| Format family                  | Open guideline gaps                                                                                                                                         | Slice             |
| ------------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- |
| `Q4_K`, `Q5_K`                 | Packed metadata (`wb_k4`) on `Q5_K` and all `Q4_K` `mmv_mrow` builds (Part A done)                                                                          | S7 (done)         |
| `Q6_K`, `Q3_K`, `Q8_0`, `Q4_0` | Odd-stride funnel-shifted `rw4` / SWAR weight loads across `native_gemm_mmq_*` (Parts B & C done)                                                           | S7 (done)         |
| `Q5_0`, `Q5_1`                 | `mmq_wide`, `i8cm_kq` and the `kq_fma` prefill tile done (`kq_fma` off by default, `gemm.kq_fma`)                                                           | S8 (done)         |
| `NVFP4`                        | 32-element `dqblk` run-decode sharing `kv_mxfp4.glsl` (`5e13ba640`)                                                                                         | S7 (done)         |
| `F16`                          | Narrow `float16_t[]` reads done (`rope`, `attn_kv`, `native_gemv_f16_anyk*.comp`; `store_f16` stays on `float16_t`); `MR=16` and wide FMA prefill tile done | S6, S9 (done)     |
| `PTQ1_0`, `Q1_0`, `TQ1_0`      | `Q1_0`/`PQ1_0`/`PTQ1_0`/`TQ1_0` int8 `dp4a` + `MROW` + 1-warp done                                                                                          | S9 (done)         |
| `EXL3`                         | `saddr` BDA, `wave64.glsl`, `USE_RES` (S11a `51f3aadfc`), and `MROW` (`m = 2..=8`, S11b) done; fused prefill trellis GEMM open                              | S11 (partly done) |

### Attention and KV formats

| Kernel area                 | Open guideline gaps                                                                                                                                   | Slice     |
| --------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------- | --------- |
| Staged flash prefill        | `attn_flash_partial` / `attn_flash_warp` 32-row tile > 32 KB LDS (done in `bc5e27a2`)                                                                 | S3 (done) |
| Flash & decode combine      | Skip `attn_flash_combine` when `n_splits == 1` (done in `111d976c`; decode replay declined)                                                           | S5 (done) |
| Subgroup width portability  | `attn_flash_sg`, `attn_ktile`, `attn_nc_fa` confirmed clean and enforced by `subgroup_kernels_are_wave64_safe`                                        | S2 (done) |
| F16 decode RoPE + KV        | `rope.comp`, `attn_kv.comp` done; `store_f16.comp` intentionally stays on `float16_t` (`OpFConvert` tests)                                            | S6 (done) |
| Quantized KV, MLA, DeltaNet | Missing `-DUSE_PARAMS` / BDA replay (`quant_kv`, `store_kv_dense`); `mla.comp` `kread2` (`38291e127`; A/B perf owed) and 0-LDS `deltanet_decode` done | S10       |

### Elementwise, MoE and producer-quant fusion

| Kernel area                | Open guideline gaps                                                                                                | Slice      |
| -------------------------- | ------------------------------------------------------------------------------------------------------------------ | ---------- |
| Biased-QKV memoization     | `lower_op` clears `mmv_memo` before `Op::AddBias` (done in `088a1540`)                                             | S1 (done)  |
| Subgroup width portability | `mmv_mrow` pinned (`30fb72b0`); `moe_topk`, `native_mmv`, `native_gemm_fma`, `native_gemm_i8cm_kq` confirmed clean | S2 (done)  |
| Producer + Q8 fusion       | `m > 1` `-DQ8` implemented (pending GPU parity + ABBA benchmarks); `rmsnorm_add` skipped                           | S4         |
| Hadamard LDS               | `hadamard.comp` LDS footprint reduced (`d85631f65`)                                                                | S10 (done) |
| Elementwise & MoE cleanup  | Vulkan work done (`vec4` in `5779afacb`; `exact_div.glsl` on `layernorm`/`softcap` dropped); Metal follow-ups left | S12        |

## Ordered slices

### S1 — Preserve `mmv_memo` across non-aliasing ops (done: `088a1540`)

Keep `LowerCtx::mmv_memo` alive across non-aliasing ops such as `Op::AddBias`
instead of unconditionally clearing it on every `lower_op` entry, so biased-QKV
models (Qwen2) quantize `norm_out` once per layer instead of 3×.

- **Done (`088a1540`, PR #149):** closed `qwen2-qbias-mmv-memo`.

### S2 — `wave64.glsl` and subgroup-width portability sweep (done: `30fb72b0`)

Bring `moe_topk`, `attn_flash_sg`, `attn_ktile`, `attn_nc_fa`, `native_mmv`,
`native_gemm_fma` and `native_gemm_i8cm_kq` onto `wave64.glsl`, guard
`subgroupClustered*` uses, and pin required subgroup widths on `native_mmv_mrow`
builds (with host-test enforcement).

- **Done (`30fb72b0` + sweep audit):** `native_mmv_mrow` subgroup pinning, host
  SPIR-V allowlist guard, and extended `mmv_row1_bit_identical` landed in
  `30fb72b0`. The `wave64.glsl` sweep audit confirmed all 7 listed shaders are
  already clean and enforced by `subgroup_kernels_are_wave64_safe` (4 have zero
  subgroup ops: `attn_ktile`, `attn_nc_fa`, `native_mmv`, `native_gemm_fma`; 2
  are coopmat-only pinned `sg = 32`: `attn_flash_sg`, `native_gemm_i8cm_kq`;
  `moe_topk` is explicitly `WIDTH_AGNOSTIC`), and zero unguarded
  `subgroupClustered*` sites exist repo-wide.
- **Advances:**
  [`unpinned-subgroup-width`](../backlog/unpinned-subgroup-width.md).

### S3 — Sub-32 KB LDS guard and fallback for staged flash prefill (done: `bc5e27a2`)

Gate staged flash prefill (`attn_flash_partial` / `attn_flash_warp`, 33,152 B at
`BM=32`) on its actual shared-memory requirement and provide a sub-32 KB
fallback so 32 KB-LDS devices never fail pipeline creation.

- **Done (`bc5e27a2`, PR #150):** closed `flash-stage-tile-32k`.

### S4 — Producer + Q8 fusion (`-DQ8`) across remaining producers (implemented; GPU parity + ABBA benchmarks pending)

Extend fused `-DQ8` output to `silu_mul`, `silu_mul_fused`, `rmsnorm_add` /
`rmsnorm_gate`, `attn_combine_live` and `hadamard`, and extend `-DQ8` to
multi-row `m > 1` where measured beneficial.

- **Implemented (`4d9416aa`, `c227d836`, `rmsnorm_gate_q8`, `hadamard_q8`,
  `m > 1` fusion):** `silu_mul_q8` / `silu_mul_fused_q8` / `gelu_mul_fused_q8`,
  `attn_combine_q8` / `attn_combine_live_q8` (decode-only `m == 1`),
  `rmsnorm_q8` / `rmsnorm_wide_q8` (`rmsnorm_wide_q8` decode-only),
  `rmsnorm_gate_q8`, and `hadamard_s128_q8` / `hadamard_q8` now fuse `-DQ8`
  across both decode (`m == 1`) and multi-row (`m > 1`) int8 `Linear` consumers
  (`mrow`, `q2_warp`, `kq_warp` `ExpInt8`, `untiled_int8_chunk`, `i8cm_kq`,
  `mmq_q4k`, and plain `!gemm_mmq_lo` `NcGemm::Mmq`). `rmsnorm_add` is skipped
  because Gemma post-norm feeds the next norm, never a `Linear`. GPU parity and
  ABBA benchmarks for `m > 1` remain.
- **Advances:** [`int8-quantize-fusion`](../backlog/int8-quantize-fusion.md),
  [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md).

### S5 — Single-split combine skip for flash and decode attention (done: `111d976c`)

Skip `attn_flash_combine` when `n_splits == 1` in `attn_flash_reg`,
`attn_flash_warp` and staged flash (`recorder/attention_prefill.rs`), and
evaluate skipping `attn_combine_live` for single-split shallow `attn_decode`.

- **Done (`111d976c`):** prefill single-split `attn_flash_combine` skip landed;
  decode replay `dispatch_indirect(0)` skip was declined (recorded in
  `docs/perf/vulkan-decode.md`). Closed `single-split-attn-combine-skip`.

### S6 — Coalesced F16 decode RoPE + KV path and `float16_t[]` elimination (done)

Replace narrow `float16_t[]` storage loads with coalesced 32-bit/128-bit loads
and unpacked register math across `rope.comp`, `attn_kv.comp`, `store_f16.comp`
and `native_gemv_f16_anyk*.comp`.

- **Done:** 64-lane `rope.comp` (`91d6edcf`), `attn_kv.comp` vectorized f16 K
  loads (`KV4` / `uint` + `unpackHalf2x16`) and `wave64.glsl`
  `subgroupMax`/`subgroupAdd` reductions, and `native_gemv_f16_anyk.comp` /
  `native_gemv_f16_anyk_res.comp` (`uint` + `unpackHalf2x16` without
  `GL_EXT_shader_16bit_storage` / `float16_t`) landed. `store_f16.comp`
  intentionally stays on `float16_t` because `spirv.rs`
  (`patches_a_real_f16_shader`) and `probes.rs`
  (`f16_conversion_rounds_to_nearest`) rely on `store_f16_spv()` using
  `OpFConvert`.
- **Advances:** [`f16-gemv-structure`](../backlog/f16-gemv-structure.md).

### S7 — Packed metadata, `rw4`/SWAR loads, and `NVFP4` run-decode (done: `43f925ee`, `5e13ba640`)

Add `wb_k4` packed metadata headers to `Q5_K` and the remaining `Q4_K` builds,
adopt funnel-shifted `rw4` / SWAR weight loads across `native_gemm_mmq_*`, and
resolve `NVFP4` `dqblk` run-decode.

- **Done (`43f925ee`, Part C, Part A, `5e13ba640`):** packed 16-byte metadata
  twins across all `Q4_K` and `Q5_K` `native_mmv_mrow` builds (`_o2`, `_o4`,
  `_m4`, `_res`, `_m16`, `FUSE_QUANT`), `q2_0` / `q6_k` (plus `q4_k`
  dead-include cleanup), `q4_0` / `q4_1` / `q5_1` / `q5_k` MMQ wide loads, and
  `NVFP4` 32-element `dqblk` run-decode sharing `kv_mxfp4.glsl` (`NW4` quad +
  single block scale word read, verified bit-identical to host decode on live
  Vulkan GPU in `5e13ba640`, closing `nvfp4-run-decode`).
- **Advances:**
  [`q4k-packed-metadata-left`](../backlog/q4k-packed-metadata-left.md) (only
  unmeasured non-RDNA2 AMD iGPU arch note left),
  [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md).

### S8 — Complete `mmq_wide`, `i8cm_kq` (`Q5_0`/`Q5_1`), and `kq_fma` coverage (done)

Finish `Q5_0` / `Q5_1` coverage in `mmq_wide` and `i8cm_kq`, and complete the
remaining float prefill tile (`kq_fma`) formats.

- **Done:** `FMT_Q5_1` in `native_gemm_mmq_wide.comp` (all 4 builds: `128x64` /
  `128x128` × plain / `-DACT_LO`, alongside existing `FMT_Q5_0`) and `FMT_Q5_0`
  / `FMT_Q5_1` in `kq_stage.glsl` + `native_gemm_i8cm_kq.comp` (all 4 builds per
  format: `_l` / `_m` × RDNA3 / `_gfx12`) landed; `native_gemm_kq_fma` took
  `Q5_0`, `Q5_1`, `Q8_0`, `Q4_1` and `IQ4_NL` in `60b4e837a`, off by default
  behind `gemm.kq_fma`. The formats it still lacks are
  [float-lineup](float-lineup.md)'s S5.
- **Tracks:**
  [`float-prefill-tile-formats`](../backlog/float-prefill-tile-formats.md).

### S9 — `PTQ1_0`/`Q1_0`/`TQ1_0` int8 `dp4a` + `MROW` and F16 `MR=16` / prefill (done)

Move `PTQ1_0`, `Q1_0` and `TQ1_0` onto the int8 `dp4a` + `MROW` tier, and add
the F16 `MR=16` band and wide prefill tile.

- **Done:** F16 `MR=16` band (`native_mrow_f16_m16`, `m=9..=16`), `Q1_0`/`PQ1_0`
  (`mmv_unpack_q1.glsl`) and `TQ1_0`/`PTQ1_0` (`mmv_unpack_tq1.glsl`) int8
  `dp4a` + `MROW` (`native_mmv_mrow.comp`, `native_gemv_mrow.comp`, and 1-warp
  `native_mmv_q2_warp{,_mrow}.comp`), and the wide `F16`/`BF16`/`F32` FMA
  prefill tile (`native_gemm_fma.comp` `-DWIDE` with `saddr` BDA, `NW4`/`vec4`
  loads, `128×64`/`128×128` bank-conflict-free LDS, register prefetch,
  `fma(vec4)` and split-K) landed.
- **Tracks:** [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md),
  [`f16-gemv-structure`](../backlog/f16-gemv-structure.md).

### S10 — Record-once replay, BDA parity, MLA, DeltaNet, and Hadamard LDS (`mla.comp` `kread2`, `deltanet_decode` & `hadamard.comp` LDS done)

Add `-DUSE_PARAMS` record-once replay and BDA parity for quantized KV
(`quant_kv`, `store_kv_dense`) and `mla.comp`, build a 0-LDS single-warp
`deltanet_decode`, and shrink `hadamard.comp` LDS usage.

- **Partly done (`38291e127`, PR #158; `deltanet_decode`; `d85631f65`):**
  `mla.comp` `kread2` u32-pair load (hardware A/B perf still owed), 0-LDS,
  0-barrier single-warp `deltanet_decode` / `deltanet_decode_strided`, and
  `hadamard.comp` LDS reduction (`d85631f65`) landed; `-DUSE_PARAMS` / BDA
  replay for `quant_kv` and `store_kv_dense` remains.
- **Tracks:** [`bonsai-gpu-speed`](../backlog/bonsai-gpu-speed.md),
  [`deepseek-mla-occupancy-arm`](../backlog/deepseek-mla-occupancy-arm.md).

### S11 — EXL3 `saddr` BDA, `wave64.glsl`, `USE_RES`, `MROW`, and prefill GEMM (S11a & S11b done)

Bring the native EXL3 Vulkan kernels onto scalar-base BDA (`saddr`),
`wave64.glsl`, `-DUSE_RES`, `MROW` multi-row decode/short-turn, and a fused
prefill trellis GEMM.

- **Partly done (S11a `51f3aadfc`, S11b):** `saddr` BDA
  (`native_weight_addr.glsl`), `wave64.glsl` + `subgroupClusteredAdd(..., 4u)`,
  and `-DUSE_RES` (`exl3_mmv_w*_res`, `exl3_reduce_had_res`) landed in
  `51f3aadfc`; `-DMROW` multi-row `exl3_mmv_mrow_w{1,2,4}` for `m = 2..=8`
  (skipping `exl3_dequant` and `W_hat` scratch) landed in S11b. Fused prefill
  trellis GEMM remains.
- **Tracks:** [`exl3-native-speed`](../backlog/exl3-native-speed.md),
  [`exl3-vulkan-left`](../backlog/exl3-vulkan-left.md).

### S12 — Elementwise `vec4` + `exact_div.glsl` cleanup and Metal follow-ups (Vulkan work done: `5779afacb`)

Vectorize `layernorm`, `add`, `softcap` and `moe_accumulate*` with `vec4` loads
and track the corresponding Metal parity follow-ups.

- **Vulkan work done (`5779afacb`, PR #156):** 4-wide vectorization of `add`,
  `softcap`, `layernorm`, `moe_accumulate`, and `moe_accumulate_scaled` landed;
  `exact_div.glsl` on `layernorm`/`softcap` was dropped per
  [`docs/internals/math.md`](../internals/math.md) (only bit-exact quantizers
  and RoPE's `ff` divide use `exact_div.glsl`). Metal follow-ups remain.
- **Tracks:** [`metal-kv-quant-prepass`](../backlog/metal-kv-quant-prepass.md),
  [`metal-prefill-levers`](../backlog/metal-prefill-levers.md).
