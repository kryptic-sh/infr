# The right precision per op, format and model

**Status: parked.** The owner's order (2026-11-30): finish the CPU perf pass
(`docs/perf/cpu.md`), then the current GPU kernel work, then this. The plan's
own work is not started, and the gaps below were checked against the tree again
on 2027-01-02.

**Why.** The owner asked whether our kernels use the right numeric type for each
case, and suspected gaps. A code-reading review (2026-11-30, at `96c46852`; no
runs) found that they do not follow weight precision or the op's bottleneck, and
that the tuning table cannot express the choices already measured. The owner
then asked for per-model or per-format tuning to be a real option, in both
directions: kernels that are properly accurate where a model or format needs
them, and faster kernels that pass the three accuracy gates where a model
tolerates them.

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

## Gaps, ranked by likely impact

Verified means read in code; impact is a guess until measured (M-numbers refer
to "Measurements" below).

1. **One run mixes int8 and f32** (verified). The splits by weight size are gone
   (`mmv_mw.min_elems` and `mmv_mrow.min_elems` default to 0), and classes (a)
   and (b) run all-float (`linear.lineup`). Left on (c) and (d): decode splits
   by format; (d) prefills f16 and decodes int8; MoE models prefill experts int8
   and decode f32. The two decode rows flip one phase only. Mixes measured worse
   than either pure lineup on the MX550
   ([`mx550-float-forward`](../backlog/mx550-float-forward.md): f32 decode with
   int8 prefill moved gemma-3 and Qwen3-0.6B away; with f32 prefill too,
   Qwen3-0.6B's decode `kl_max` fell from 3.6e-3 to 8.3e-6). Why is not
   established. M1.
2. **f16 scores and probabilities in the non-flash coopmat attention**
   (verified; the scores are f32 now, the probabilities stay f16).
   `attn_qk.comp` wrote S as f16 and `attn_softmax.comp` writes P as f16; at |s|
   near 30 the f16 step is 0.016, about 1.6% in exp(s). It serves every gemma-3
   and Qwen3.5 prefill on (d), and nothing isolated it from the coopmat GEMMs;
   it was a candidate for gemma-3's Float 1.03e-2 against FloatNoCoopmat 8.8e-4.
   M2.
3. **Format routing ignores weight precision** (verified). Q6_K decodes int8;
   Q8_0 prefills int8 on (b) and (c) and at m = 3..16. M3.
4. **Float expert GEMMs are opt-in** (verified). They exist for twelve formats,
   resident and paged, behind `gemm.kq_fma` ([float-lineup](float-lineup.md)
   S4), which classes (a) and (b) turn on; (c) and (d) still prefill experts
   int8 or on coopmat, and paged experts and non-K-quant formats lose the
   outlier quantizer (`quant_q8.experts_hi` covers resident Q4_K/Q6_K only). M6.
5. **The range guard in the f16 coopmat GEMMs is off** (verified).
   `gemm.act_scale=row` scales a loud row before the f16 cast, off by default
   pending timings (`docs/kernel-tuning/gemm.md`). Small bf16 weights still
   become f16 subnormals. M7.
6. **Class (b) on emulated int8:** fixed (`f7dcb944`).
7. **The same card has different precision under its two drivers** (verified):
   the RX 7900 XTX prefills K-quants int8 under the AMD Windows driver
   (`amd-proprietary-i8cm-kq`, evidence speed only) and f16 under RADV. M5.
8. **Missing kernels force a worse choice** (verified): per-row f32 prefill for
   the formats with no tile ([float-lineup](float-lineup.md)'s generic arm),
   uncompensated `native_gemm_fma` ([reference-kernels](reference-kernels.md)
   S10).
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
`Axis::Dtype` qualifier, which `mmv_mrow.prefill_int8` and `gemm.mmq_lo` already
use for prefill. No file-hash keys in built-in rows. Scope: an allow-list of
precision choices only (`gemm.mmq_lo`, `gemm.kq_fma`, `gemv.kq_fma`,
`mmv_mw.decode_int8@fmt`, `mmv_mw.moe_float`, `quant_q8.experts_hi`, later
[float-lineup](float-lineup.md)'s `linear.lineup`); shape and speed thresholds
stay per device.

**Composition.** `Tuning` resolves at backend open, before a model is known, so
model rows resolve at model load into a per-model overlay. The server holds
several models on one backend ([serve-model-manager](serve-model-manager.md)),
so the overlay lives on the per-model seam scope or is stamped on the graph: the
same plumbing as [float-lineup](float-lineup.md) S1's lineup stamp, so the two
are built together. Inside the row stage, a row naming model fields applies
after device-only rows, the most specific winning; user levels still override
all.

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
that minimal form, alongside [float-lineup](float-lineup.md) S1, with the three
blocked cases as the first rows.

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
- **M9** Per-model candidates: Intel one code against two on Qwen3-0.6B, LFM3
  and Llama; reuse the MX550 `gemm.kq_fma` per-model figures.
- **M10** A Metal tolerance arm and rows (needs code).
- **M11** f64 ranking of the decode GEMVs, `kq_fma`, `native_gemv_f32_mo` and
  `native_gemv_bf16_anyk` included ([reference-kernels](reference-kernels.md)
  S2).

## Not covered by the review

Shader internals of `native_mmv_mrow`, `attn_nc_fa`, `attn_decode` and
`attn_partial`; the MLA, DeltaNet and multi-GPU paths; Metal's routing for float
weights and MoE; whether the seam computes the head for the last prefill row
only; the KV cache (out of scope).

## Slices

Drawn up when the plan is picked up, after M1 to M4: their results decide
whether the first slice is the per-model overlay with
[float-lineup](float-lineup.md) S1, or a fix to the attention or MoE precision.
