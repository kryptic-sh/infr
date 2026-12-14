# 22 — The right precision per op, format and model

**Status: parked.** The owner's order (2026-11-30): finish the CPU perf pass
(plan 21), then the current GPU kernel work, then this. Nothing here is built.

**Why.** The owner asked whether our kernels use the right numeric type for each
case, and suspected gaps. A code-reading review (2026-11-30, at `96c46852`; no
runs) found that they do not follow weight precision or the op's bottleneck, and
that the tuning table cannot express the choices already measured. The owner
then asked for per-model or per-format tuning to be a real option, in both
directions: kernels that are properly accurate where a model or format needs
them, and faster kernels within the accuracy bounds where a model tolerates
them.

**What "int8" and "float" mean here.** Both decode the same quantized weights;
they differ in the activations. Int8 kernels round each activation block to int8
with a scale, float kernels keep f32 (f16 on matrix units). The CPU reference
decodes weights to f32 and keeps f32 activations
(`docs/internals/cpu-activations.md`), so the tolerance gate measures activation
rounding and summation only, never the weight-quantization error. Relative to
the weight error, int8 activations cost least on low-bit formats (Q4_K) and most
on high-precision ones (Q8_0, Q6_K).

## Device classes

From `crates/infr-vulkan/src/tuning/fixtures.toml`:

| Class | Facts                                | Fixtures                                                        |
| ----- | ------------------------------------ | --------------------------------------------------------------- |
| (a)   | no int8 dot                          | `unknown`, and any device with `i8_dot` off                     |
| (b)   | dot present, not accelerated         | RX 580 (also wave64, no coopmat)                                |
| (c)   | dot accelerated, no f16 matrix units | Raphael iGPU, Intel RPL-U, Arc A770 (8x8 coopmat opt-in), MX550 |
| (d)   | dot accelerated, f16 matrix units    | RX 7900 XTX, RX 9060 XT, RTX 2080 Ti (untested)                 |

## What runs today, in short

- **Dense prefill (m > 16):** (a) per-row f32 GEMV (Q4_K/Q6_K/Q4_0 get the plain
  f32 FMA tile `native_gemm_kq_fma` with `gemm.kq_fma`; Kahan compensation
  removed in plan 23 S10); (b) and (c) int8 (`dp4a_kq`, `mmq`); (d) the f16
  coopmat GEMMs (`native_gemm_warp`, `gemm_proj`), int8 coopmat for K-quants
  under the AMD Windows driver on RDNA3 (`amd-proprietary-i8cm-kq`). Metal: f16
  coopmat. Float weights take `native_gemm_fma` (uncompensated f32) off coopmat.
- **Small batches:** m = 2 is f32 everywhere; m = 3..16 is int8
  `native_mmv_mrow` only for weights of at least 8M elements in the formats of
  `mrow_int8_prefill_dtypes`.
- **Decode (m = 1):** Q4_K, Q6_K, Q2_K, Q4_0, Q5_0, Q5_1, IQ4_NL int8 on (c) and
  (d) (`decode_int8_default`); (b) takes f32 for Q4_K/Q6_K (`gemv.kq_fma`
  defaults to `!dot_accelerated`); Q8_0, Q5_K, Q3_K, Q4_1, IQ4_XS and float
  formats f32 everywhere; weights under 2M elements and any graph with routed
  experts f32. Rows: RDNA4 under RADV takes f32 Q4_K, the MX550 f32 Q4_K/Q6_K.
- **MoE:** batched expert prefill int8 (`moe_mmq`) on every device with the dot,
  (d) included; no float expert GEMM exists. Decode f32 (`mmv_mw.moe_float`).
- **Attention:** Q in f16 everywhere but MLA. On (d) at `hd == 128` the flash
  coopmat kernel keeps P in f16 in shared memory; at `hd != 128` the non-flash
  coopmat path stores S and P in f16 in global memory. Norms and softmax are
  f32.
- **Metal:** f32 at decode, f16 at m >= 16, no tolerance rows.

## Gaps, ranked by likely impact

Verified means read in code; impact is a guess until measured (M-numbers refer
to "Measurements" below).

1. **One run mixes int8 and f32** (verified). Decode splits by size (2M) and
   format; m = 3..16 splits at 8M; (d) prefills f16 and decodes int8; MoE models
   prefill experts int8 and decode f32. The two decode rows flip one phase only.
   Mixes measured worse than either pure lineup on the MX550
   (B-MX550-FLOAT-FORWARD: f32 decode with int8 prefill moved gemma-3 and
   Qwen3-0.6B away; with f32 prefill too, Qwen3-0.6B's decode `kl_max` fell from
   3.6e-3 to 8.3e-6). Why is not established. M1.
2. **f16 scores and probabilities in the non-flash coopmat attention**
   (verified; the scores and probabilities are f32 now, P rounds to f16 only as
   `attn_pv` stages its operand). `attn_qk.comp` wrote S as f16 and
   `attn_softmax.comp` wrote P as f16; at |s| near 30 the f16 step is 0.016,
   about 1.6% in exp(s). It serves every gemma-3 and Qwen3.5 prefill on (d), and
   nothing isolated it from the coopmat GEMMs; it was a candidate for gemma-3's
   Float 1.03e-2 against FloatNoCoopmat 8.8e-4. M2.
3. **Format routing ignores weight precision** (verified). Q6_K decodes int8;
   Q8_0 prefills int8 on (b) and (c) and at m = 3..16. M3.
4. **No float expert GEMM on any device** (verified). Even (d) prefills experts
   int8, and paged experts and non-K-quant formats lose the outlier quantizer
   (`quant_q8.experts_hi` covers resident Q4_K/Q6_K only). M6.
5. **No range guard in the f16 coopmat GEMMs** (verified). bf16 weights and
   activations past 65504 become inf; small bf16 weights become f16 subnormals.
   M7.
6. **Class (b) routes on the dot's presence, not its acceleration** (verified):
   `mmv_gate`, `mmv_mw_choice`, `nc_gemm_choice` and the MoE batched gate read
   `caps.i8_dot`, so the RX 580 runs emulated int8 everywhere but Q4_K/Q6_K
   decode. M8.
7. **The same card has different precision under its two drivers** (verified):
   the RX 7900 XTX prefills K-quants int8 under the AMD Windows driver
   (`amd-proprietary-i8cm-kq`, evidence speed only) and f16 under RADV. M5.
8. **Missing kernels force a worse choice** (verified): per-row f32 prefill for
   most formats (plan 16 S3 and S5), uncompensated `native_gemm_fma` (plan 20
   S10), F32 weights on (d) as a row-tiled GEMV.
9. **Device facts do not predict the speed choice** (verified from the rows):
   the MX550 reports an accelerated dot yet decodes 20% faster on f32;
   `decode_int8`'s speed rationale was measured on RDNA3 only; no test checks a
   fact against the choice it drives. M4.
10. **Metal is unmeasured** (verified from docs): no tolerance rows, and the
    same GGUF is int8 on Vulkan and f32 on Metal. M10.
11. **f32 decode on the MX550 moved gemma-3 away** even with every decode format
    off int8: the kernel or the phase mix. M11 with M1.

## Per-model and per-format rows (candidate design)

**What it unblocks.** Three measured decisions are blocked only because a row
cannot name a model:

- Intel `gemm.mmq_lo` helps gemma-3's accuracy but costs every model's prefill
  (pp512 −46% Qwen3-1.7B, −45% Llama-3.2-1B, −28% gemma-3, from the row's
  evidence in `table.toml`).
- MX550 `gemm.kq_fma` passes on Qwen3, Llama, Qwen3.5 and ERNIE (pp512 about
  +45%) but fails gemma-3, so no row can ship it.
- MX550 `gemv.kq_fma` cannot leave gemma-3 out.

`mmv_mw.moe_float` is already a model-keyed choice in effect (it keys on
`Graph::has_routed_experts`).

**Keying.** The GGUF `general.architecture`, an optional size band (`n_embd` min
and max, as `cu_min` does), and a routed-experts flag; per format, the existing
`Axis::Dtype` qualifier, extended to prefill by making
`mrow_int8_prefill_dtypes` a qualified parameter. No file-hash keys in built-in
rows. Scope: an allow-list of precision choices only (`gemm.mmq_lo`,
`gemm.kq_fma`, `gemv.kq_fma`, `mmv_mw.decode_int8@fmt`, `mmv_mw.moe_float`,
`quant_q8.experts_hi`, later plan 16's `linear.lineup`); shape and speed
thresholds stay per device.

**Composition.** `Tuning` resolves at backend open, before a model is known, so
model rows resolve at model load into a per-model overlay. The server holds
several models on one backend (plan 18), so the overlay lives on the per-model
seam scope or is stamped on the graph: the same plumbing as plan 16 S1's lineup
stamp, so the two are built together. Inside the row stage, a row naming model
fields applies after device-only rows, the most specific winning; user levels
still override all.

**How the gate proves a row.** Each model row names the gated models it covers
and the device classes it was run on, with `infr tune check` on and off; a table
test requires every row's architecture to have a tolerance `TABLE` entry; a
speed-direction row shows the run inside its class rows on every model it
matches; an architecture plus size band that covers untested sizes says so in
its `source`.

**Cost.** A second resolution at model load, a tuning report and hash per model,
snapshots only for (fixture, model) pairs with model rows, a "which rows
matched" line per load. No tested hash moves.

**Recommendation (the reviewer's, adopted as the starting point):** worth it in
that minimal form, alongside plan 16 S1, with the three blocked cases as the
first rows.

## Measurements

Code reading first was the owner's call; these are what the reading says is
worth measuring, in rough priority. None is run yet.

- **M1** Phase-mix matrix: MX550, and the RX 7900 XTX with coopmat masked;
  gemma-3, Qwen3-0.6B, Llama-3.2-1B; prefill × decode in {int8, f32}, four
  combinations; `infr tune check`, decode KL; then the size floors forced to 0
  and to max.
- **M2** f64 op test of `attn_qk` / `attn_softmax` / `attn_pv` against
  `attn_nc_fa` at `hd = 256`; then gemma-3 on the RX 7900 XTX under RADV with
  only attention off coopmat (needs a hook).
- **M3** f64 per-op int8 against f32 for Q8_0, Q6_K, Q4_K and Q5_0 on gemma-3's
  linear-tap rows: the iGPU and the RX 7900 XTX, both drivers.
- **M4** Decode int8 against f32 per format on dense models: `tune check` plus
  tg at d0 and d4096, alternated; RX 7900 XTX (both drivers), Raphael, Intel, RX
  9060 XT.
- **M5** `gemm_i8cm_kq.enabled` accuracy on the RX 7900 XTX under the AMD
  Windows driver: gemma-3, Qwen3-0.6B, LFM3.
- **M6** MoE batched int8 against forced small-m f32 at chunk <= 64, and the
  paged against the resident quantizer: ERNIE-21B, Qwen3-30B-A3B; KL and pp512.
- **M7** CPU-only scan of the largest |x| at Linear inputs and of bf16 weight
  ranges across the gated models and one bf16 checkpoint, against the f16
  limits.
- **M8** RX 580 (the contributor): emulated int8 against f32 per op, speed and
  accuracy.
- **M9** Per-model candidates: Intel one code against two on Qwen3-0.6B, LFM3
  and Llama; reuse the MX550 `gemm.kq_fma` per-model figures.
- **M10** A Metal tolerance arm and rows (needs code).
- **M11** f64 ranking of the decode GEMVs, `kq_fma`, `linear_f32_mo` and
  `linear_bf16` included (plan 20 S2).

## Not covered by the review

Shader internals of `native_mmv_mrow`, `attn_nc_fa`, `attn_decode` and
`attn_partial`; the MLA, DeltaNet and multi-GPU paths; Metal's routing for float
weights and MoE; whether the seam computes the head for the last prefill row
only; the KV cache (out of scope).

## Slices

Drawn up when the plan is picked up, after M1 to M4: their results decide
whether the first slice is the per-model overlay with plan 16 S1, or a fix to
the attention or MoE precision.
