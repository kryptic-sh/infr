# GPU tolerance: device and kernel findings

Hardware accumulate fits, driver arithmetic order, f32/int8 prefill mixing,
placement chunking, MoE routing, and per-kernel case notes. See
[`../gpu-tolerance.md`](../gpu-tolerance.md) for the gate overview and
[`../../internals/int8-activations.md`](../../internals/int8-activations.md) for
GPU int8 activation quantization.

## The RDNA3 cooperative-matrix accumulate

Recorded 2026-12-09, when
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5d measured the
RX 7900 XTX's cooperative-matrix GEMMs and S5d2 fitted their accumulate bit for
bit and modelled it in the per-kernel harness.

[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5d's per-kernel
harness (`kernel_precision.rs`, `float_gemm_coopmat`), on `Vulkan0` (RX 7900
XTX, RADV, Mesa 26.3.1), measured the f16-operand cooperative-matrix GEMMs
against a host f32 sum of the same rounded products. The RMS error, in units of
`u·Σ|t|`, over that floor:

| Case                                      | Floor  | RMS     | RMS/floor | Signed mean |
| ----------------------------------------- | ------ | ------- | --------- | ----------- |
| `native_gemm_f16` F16 m=4 k=512           | 2.6812 | 10.8188 | 4.04      | +0.210      |
| `native_gemm_f16` F16 m=64 k=512          | 1.4184 | 5.7315  | 4.04      | −0.022      |
| `native_gemm_f16` F16 m=130 k=512         | 1.4259 | 5.7151  | 4.01      | −0.039      |
| `native_gemm_warp_f16_sk` F16 m=64 k=4096 | 1.4351 | 2.1415  | 1.49      | −0.010      |
| `native_gemm_warp_bf16_n128` m=64 k=512   | 1.3857 | 5.9143  | 4.27      | −0.026      |
| `native_gemm_warp_bf16_n128` m=130 k=512  | 1.3726 | 5.6773  | 4.14      | +0.003      |
| `native_gemm_warp_bf16_n128` m=64 k=4096  | 1.4116 | 16.3961 | 11.61     | −0.186      |

This is the unit behind the XTX's other tolerance misses then: native EXL3's
prefill (fixed by routing it to the fma GEMM, `18d0cdb9`) and the Qwen3 ub32
prefill miss
([`qwen3-ub32-prefill-rdna3`](../../backlog/qwen3-ub32-prefill-rdna3.md)).
Owner's decision (2026-12-09): model the accumulate rounding in the emulation,
not a wider bound.

**Fitted and emulated
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5d2,
2026-12-09).** The rule is `coopmat_rdna3_step` in `infr_core::emulate::order`
(its doc states it), summed by `coopmat_rdna3_dot` with the split-K form: K
pairs as (2i, 2i+1); each step aligns the two products and the accumulator at an
exponent from the products' operand-exponent sums (not their values) and the
accumulator's, truncates to 26 bits below it, puts a fixed offset on each
negative addend, and rounds once to nearest even; bf16 weights are rounded to
f16 first. Measured matches on `Vulkan0` with a scratch probe that was not kept:
2048/2048 for `native_gemm_f16` (f16, k = 32, 64, 512), `native_gemm_bf16` (k
= 32) and `native_gemm_warp_bf16_n128` (k = 64, 512, 4096), and 1024/1024 for
`native_gemm_warp_f16_sk` at k = 4096, whose 512-long ranges each run the rule
from zero before the f32 reduce. The harness's own transcription matches bit for
bit too (`measure_reduction_orders`, 8192 of 8192 outputs on each coopmat stem),
and with it as the floor every coopmat case above sits at 1.00 times its floor
with the RMS unchanged. A CPU test pins the hand-worked cases.

## The RX 7900 XTX's negative-times-zero product on the AMD Windows driver

Recorded 2026-12-06, when the XTX's f16-operand prefill GEMMs were probed for
how they round their operands.

Measured on 2026-12-06 on the RX 7900 XTX under the AMD proprietary driver
2.0.353 (Windows), at the device's defaults, in
`crates/infr-vulkan/tests/f16_operand_rounding.rs` on the remote branch
`xtx-win/coopmat-neg-zero-parked`, not on `main`. The branch's own entry on it
is in that branch's backlog, on `origin/xtx-win/s6-pq2_0m-kv-parked`; what is
open is in [pq2_0m-kv-cache](../../plan/pq2_0m-kv-cache.md) S2. The setup and
the first and third findings are from `fe3e6284`: a prefill `Op::Linear` on an
identity weight, int8 tiers off, through `native_gemm_f16` (F16),
`native_gemm_warp_*_n128_ag` after `store_f16` (Q8_0, Q4_0) and
`native_gemm_q2_0` (Q2_0), with the tests
`prefill_gemm_f16_operands_round_to_nearest_even` and
`prefill_gemm_without_coopmat_keeps_f32_operands`.

- **Operands round to nearest even over the normal range**, ties to even
  included, not truncated (`fe3e6284`). The exceptions that commit listed, a
  result one f32 ulp below a power of two and f16 subnormal results slightly
  off, were traced to the bias below.
- **A negative activation times a zero weight pulls the f32 result one step
  toward −∞** (`9ca40627`, `probe_wmma` and `probe_subnormals`). All four
  formats fail the same 2106 of 8192 elements, and f16-exact inputs fail exactly
  as rounded ones do, so the f32 to f16 conversion is not the cause. Rows of
  positives and zeros are exact. 32 comes out as 31.999998 and −1 as −1.0000001
  (one f32 ulp for a normal result), and a 2^-24 result comes out 2^-38 low.
- **Control** (`fe3e6284`): with the coopmat tier off, or on the iGPU (no f16
  cooperative matrices), every output is the input, bit for bit.

The RDNA3 fit on RADV above puts a fixed offset on each negative addend, so the
zero-weight case is one instance of it there. Whether this driver follows the
same rule is untested.

## The RDNA4 cooperative-matrix accumulate

Recorded 2026-12-12, when RDNA4's WMMA accumulate was fitted bit for bit on the
RX 9060 XT under RADV and modelled in the per-kernel harness.

The LFM3-F16 first-position diagnosis
([`kernel-tuning/gemm.md`](../../kernel-tuning/gemm.md), `gemm.float_coopmat`)
localised the bias to the coopmat GEMMs; RDNA3's accumulate was fitted the same
way ("The RDNA3 cooperative-matrix accumulate", above). Fitted on the RX 9060 XT
(RADV GFX1200, Mesa 26.3.1); the harness models it as `CoopmatUnit::Rdna4`
(selected for the `AmdRdna4` architecture bucket), `coopmat_rdna4_group` /
`coopmat_rdna4_step` / `coopmat_rdna4_dot`, and `Order::CoopmatRdna4`, which is
the floor of `float_gemm_coopmat` on such a device (the same
`coopmat_split_k_sum` split-K form as RDNA3).

**The rule.** One K = 16 WMMA step takes its four 4-wide K groups in the order K
offsets 0..3, 8..11, 4..7, 12..15 (not K order). A group, given the accumulator:

1. is two pairs, (k, k+1) and (k+2, k+3). A pair's `Ep` is the largest of its
   nonzero products' operand-exponent sums (f16 exponents, a subnormal or zero
   read at −14, as on RDNA3) plus 2; each product is floored toward −∞ to a
   multiple of `2^(Ep−26)` and the pair sum is the exact sum of those;
2. `E` is the largest `Ep` and, when the accumulator is not zero, its own
   exponent; the two pair sums and the accumulator are each floored toward −∞ to
   a multiple of `Q = 2^(E−26)`, and their exact sum is rounded once to f32,
   nearest even;
3. a group with no nonzero product leaves the accumulator unchanged.

Against RDNA3: a plain floor everywhere (RDNA3 put one's-complement offsets on
negatives, which made its error zero-mean; this one is one-signed, down), groups
of 4 as two levels of pairs, and the 0, 8, 4, 12 group order. The accumulator
error being a floor is the bias recorded under `gemm.float_coopmat` in
[`kernel-tuning/gemm.md`](../../kernel-tuning/gemm.md).

**Measured (bit for bit, m = 64, n = 128, 8192 outputs per dump): the rule
matches all 8192 on 32 of the 34 dumps, and 8191 of 8192 on the other two,
`p331_f16` and `p331_bf16` (an unresolved edge, left open in
[`rdna4-coopmat-accumulate`](../../backlog/rdna4-coopmat-accumulate.md)).
Experiments:** `native_gemm_f16` f16 with single pairs; products at K distance
2, 4, 8 and 16; 3 and 4 products in one group; one product in each of a step's 4
groups; all-positive; all-negative; accumulator-then-pair; single products;
random full k = 32, 64 and 512. bf16 weights through `native_gemm_bf16` (k ≤ 32)
and `native_gemm_warp_bf16_n128` (k = 64, 512) matched too, except the same
output in `p331_bf16`; the bf16 inputs were also exact f16 values, so whether
bf16 is converted to f16 first is not distinguished by that probe (the harness
converts, as for RDNA3).

**The probe** was a temporary ignored test in infr-vulkan, not kept: it ran
`native_gemm_f16` and the BF16 GEMMs at m = 64, n = 128 on crafted operands of
the form `sig × 2^e` (`sig` 1 to 63, so exact in f16 and bf16, with every
product exact in f32, so only the accumulate can round) and dumped the outputs,
which were fitted offline. The exponents span −10..10 for the sparse-position
and single-product experiments, −4..4 for the K = 16 pairs,
accumulator-then-pair, all-positive and all-negative ones, and −7..6 for the
full k = 32, 64 and 512 ones.

**Harness run on the RX 9060 XT (RADV GFX1200, Mesa 26.3.1, `AmdRdna4`):**

- `float_gemm_coopmat_matches_its_emulation`: 7 of 7 PASS at 1.00x the floor,
  floor order `CoopmatRdna4`: `native_gemm_f16` F16 k = 512 at m = 4, 64 and
  130, `native_gemm_warp_f16_sk` k = 4096 (split-K), and
  `native_gemm_warp_bf16_n128` at k = 512 (m = 64, 130) and k = 4096. Summary:
  `RAN float_gemm_coopmat on AMD Radeon RX 9060 XT (RADV GFX1200) (AmdRdna4, MESA_RADV): 7 cases, worst ratio to the bound 0.0311, worst RMS over its floor 1.000`.
- `measure_reduction_orders`: "matches bit for bit" for every coopmat class
  (`native_gemm_f16` k = 512, `native_gemm_warp_bf16_n128` k = 512 and 4096, and
  the split-K `native_gemm_warp_f16_sk` k = 4096). That settles the split-K form
  the probe did not cover.
- The planted round-to-nearest test: `native_gemm_f16` modelled as a plain f32
  sum differs on 5719 of 8192 outputs, PASS; its host margin test measures the
  same 5719 of 8192 for RDNA4 and 7964 of 8192 for RDNA3, so the test's
  threshold is per unit (`min_coopmat_rne_disagreement_percent`: RDNA3 90, RDNA4
  60).
- nextest: `3 tests run: 3 passed`.

Recorded 2026-12-14, when the coopmat flash prefill on the same card was
measured for the same bias and the fresh-accumulator twins were built.

**Flash attention carries the same bias (2026-12-14).** The coopmat flash
prefill accumulates P.V in the same unit, so its output is biased low too,
one-signed and growing with the keys of a split. Measured by
`attn_flash_few_rows_matches_per_row_route_on_noisy_inputs`
(`crates/infr-vulkan/src/attn_flash_few_rows_tests.rs`) on the RX 9060 XT (RADV
GFX1200, Mesa 26.3.1, `INFR_DEV=Vulkan0`, release build): noisy inputs, one
independent stream per case, 2 to 7 query rows over 8269 and 16449 keys, hd 128,
16/8 and 32/8 heads, three seeds. The pooled z of `flash - per-row`, per build
over its own cases (the sg and fold builds see the same inputs, so they are not
pooled together):

| Build                      | Cases | Pooled z | Max \|z\| | Mean error against f64 |
| -------------------------- | ----- | -------- | --------- | ---------------------- |
| `attn_flash_sg`            | 72    | -27.90   | 7.79      | -2.915e-6 +- 9.9e-8    |
| `attn_flash_own_fold_bm16` | 60    | -28.24   | 10.18     | -3.123e-6 +- 1.0e-7    |

against -9.78e-9 +- 1.0e-9 for the per-row `attn_partial_bda`. The warp build
`attn_flash_warp_bm32` (the default on AMD Windows RDNA4) is dispatched on this
card with `attn_flash.sg_rows=false` and its output is bit-identical to
`attn_flash_sg`'s on all 72 cases, so it reads the same figures. The bias
follows mostly the keys a split covers, not the cache depth: `attn_flash_sg`
reads -2.65e-6 at 8269 keys over 4 splits and -3.11e-6 at 16449 over 8 (the same
keys a split, though the two still differ by about 2 to 3 standard errors), and
the fold -1.28e-6 against -2.76e-6 when its splits go from 8 to 4 at 8269 keys.
These per-depth figures are unweighted means of the per-case means.

Measured: `attn_flash_sg`, `attn_flash_own_fold_bm16` and
`attn_flash_warp_bm32`. Inferred, not run: `attn_flash_own_fold` and
`_fold_bm32` (the same source with another tile, `attn_flash_own.comp`) and the
64-row `attn_flash_warp` (the same accumulate loop as its bm32 build); they
share the P.V accumulate and so the bias.

**The fix exists, off by default.** `attn_flash.fresh_acc` takes the `_fa` twins
of the hd=128 flash builds (each key block's P.V accumulated into a zeroed
accumulator and added to O in f32, as `gemm.coopmat_fresh_acc` does for the
GEMMs): `attn_flash_sg_fa`, `attn_flash_warp{,_bm32}{,_bda}_fa`,
`attn_flash_own{,_bm32,_bm16}_fa` and `attn_flash_own_fold{,_bm32,_bm16}_fa`.
The few-rows test runs plain and `_fa` builds and gates the twins per cache
depth. The same machine and inputs, per depth (36 cases for `attn_flash_sg`, 30
for the fold; z is `flash - per-row`, then the mean error against f64 with its
standard error; `Fold` is the GQA-fold build at the tile each case takes):

| Depth | per-row mean error (z)    | Sg plain                      | Sg `_fa`                     | Fold plain                    | Fold `_fa`                   |
| ----- | ------------------------- | ----------------------------- | ---------------------------- | ----------------------------- | ---------------------------- |
| 8269  | -8.25e-9 +- 1.5e-9 (-5.5) | z -15.08, -2.595e-6 +- 1.7e-7 | z +0.32, +6.9e-8 +- 1.7e-7   | z -10.89, -1.823e-6 +- 1.6e-7 | z +0.04, +1.4e-8 +- 1.6e-7   |
| 16449 | -1.12e-8 +- 1.4e-9 (-7.7) | z -24.38, -3.085e-6 +- 1.2e-7 | z -3.35, -4.251e-7 +- 1.2e-7 | z -29.05, -4.055e-6 +- 1.4e-7 | z -2.95, -3.830e-7 +- 1.4e-7 |
| 32833 | -1.20e-8 +- 1.5e-9 (-8.1) | z -52.55, -5.557e-6 +- 1.0e-7 | z -1.70, -1.531e-7 +- 1.0e-7 | z -64.15, -7.640e-6 +- 1.1e-7 | z -0.85, -1.142e-7 +- 1.1e-7 |

A pool across depths (-2.14 for `attn_flash_sg_fa`) hides that the 16449 cell
carries the residual. `attn_flash_warp_bm32_fa` is bit-identical to
`attn_flash_sg_fa` on every case, as the plain pair is.

**What the twin removes and what stays.** Against the plain build at the same
depth, `_fa` removes 86 to 99% of the bias (sg: 97%, 86%, 97%; fold: 99%, 91%,
99% at the three depths). It does not make the build unbiased. A small real
negative residual stays, which this test cannot resolve precisely. Per depth, as
measured (sg, `_fa`; the fold agrees within its error):

- 8269 keys: +6.9e-8 +- 1.7e-7 (z +0.4). Unresolved from zero; the plain build
  reads -2.6e-6 there.
- 16449 keys: -4.25e-7 +- 1.2e-7 (z -3.5). Resolved: negative, about 14% of the
  plain build's -3.1e-6.
- 32833 keys: -1.53e-7 +- 1.0e-7 (z -1.5). Unresolved (negative, 1.5 standard
  errors), about 3% of the plain build's -5.6e-6.

Across the twelve pinned-split `_fa` cells below, nine are negative. The three
depths are independent draws of inputs; the split counts of a depth are only
partly correlated (the f16 rounding of P is relative to each split's own max),
so they are not one sample, and not four.

**The per-row route has a small one-signed bias of its own.** The baseline
`attn_partial_bda` reads -8.25e-9 +- 1.5e-9 (z -5.5) at 8269 keys, -1.12e-8 +-
1.4e-9 (z -7.7) at 16449 and -1.20e-8 +- 1.5e-9 (z -8.1) at 32833 against f64:
about 1e-8, growing with depth. Its source is unknown (the exp allowance, its
combine, or the reference are candidates); nothing here isolates it. It is the
bias test's baseline, so it belongs beside the `_fa` residual: the twin's
residual is several times larger (up to about 40 times at 16449), so it is not
the per-row bias.

**What the residual fits.** `attn_flash_few_rows_bias_by_split_count` pins the
split count at each depth (sg, 36 cases a cell). The plain build tracks the keys
per split almost exactly, as a rounding relative to a running sum should:
-1.115e-5, -5.39e-6, -2.60e-6, -1.51e-6 at 8269 keys over 1, 2, 4, 8 splits, and
-2.246e-5 to -3.09e-6 over the same counts at 16449. The twin shows no trend
with the keys per split or the split count, and no monotone trend with depth: at
16449 keys it reads -5.7e-7, -4.6e-7, -3.0e-7, -4.3e-7 (z -2.97, -2.71, -2.04,
-3.48; keys per split 16512 down to 2112), all negative and all at -2.0 to -3.5
standard errors; at 8269 keys -1.7e-7, +5.3e-8, +6.9e-8, -2.1e-7, and at 32833
keys -1.6e-7, +3.9e-8, -7.6e-8, -1.5e-7. The 8269 and 16449 cells of sg `_fa`
differ by about 2.4 standard errors, so "constant" overstates it.

That shape is what a per-block one-signed chain predicts, and it is not evidence
against the accumulate: a per-block chain error is relative to the block's tile,
and the output is N/l with l also growing with the blocks, so the relative error
of the output is flat in blocks per split, while the plain build's rounding is
relative to the running sum and grows. The estimate for the within-block P.V
chain, about 1.5e-7 times the output magnitude, is the right order. The residual
therefore fits a per-block one-signed chain. Candidates, which the split data
cannot separate: the within-block P.V chain (the step the twin bounds, so the
leading one), the score accumulate (also a per-block chain, over the head dim,
unchanged), the f16 rounding of P, and exp.

**What the twin tests can see** (`attn_flash_few_rows_tests.rs`). The guard on
the mean of `flash - per-row` (`signed_mean_term`) is a worst case over the
signs of the products: 4.4e-4 to 1.24e-3 in the pinned `_fa` cells and 4.5e-4 to
6.5e-4 in the policy cells, against measured `_fa` values of 5e-8 to 5.6e-7. It
does not resolve the residual, and the plain bias (1.5e-6 to 4.4e-5) passes it
too. A tighter bound would need the signs of the sums, which are data.

- On RDNA4 a broken twin is caught by `bias_gate`: it must read below the plain
  build by more than 4 standard errors of both, in every cell.
- On a device that rounds to nearest `bias_gate` is only printed. A broken twin
  is caught there by the guard, the f64 mean check (about 1.7e-4; a scale break
  of 3e-4 failed it) and the elementwise bounds.
- Not caught: a twin whose residual lies between about 1e-6 and the plain level,
  such as a tile reset only every few blocks.
- `bias_gate`'s margin shrinks with the plain bias, which falls as the split
  count rises. A card with more compute units takes more splits, so a correct
  twin could fail there. The smallest margin among the policy cells on the RX
  9060 XT is 5.3e-7 (the fold at 8269 keys); pinned to 8 splits, `attn_flash_sg`
  has about 1.8e-7. No other RDNA4 card has run it.

**Why a fresh accumulator per step is not an obvious next step.** One K = 16
step is four groups, each flooring every product and the incoming accumulator,
so a fresh tile per block takes 16 accumulator floors plus the floors of every
product. The product floors do not depend on the accumulator. A fresh tile per
step would leave 3 accumulator floors a step and every product floor, and costs
three more f32 adds per fragment per block.

**Under AMD's Windows driver (2026-12-14).** At `9f42c778` the five
fresh-accumulator tests (`attn_flash_few_rows_tests` and the two `fresh_acc`
adapter tests) passed on the RX 9060 XT, AMD Windows 26.11.2, with nearly the
same bias as under RADV: `attn_flash_sg` at 16,449 keys over 8 splits reads
-3.08e-6 plain and -4.25e-7 fresh.

### `attn_flash.fresh_acc` at 16k on Qwen3-1.7B: a loss is not resolved from the split-count spread (2026-12-22)

With the policy split count, `attn_flash.fresh_acc=true` reads further from the
CPU reference than `false` on Qwen3-1.7B at every depth tried around 16k. Two
measurements on the RX 9060 XT (RADV, Mesa 26.3.1) say the option is not shown
to be the cause.

**The kernel, on a real layer's inputs.** Q, K and V of one layer, captured on
the CPU at depth 16384, replayed through `attn_flash_sg` and `attn_flash_sg_fa`
against an f64 reference (64 rows, `kv_len` 16448; mean signed error and its z,
then the mean absolute error):

| Model      | Layer | plain              | `_fa`             | abs, plain | abs, `_fa` |
| ---------- | ----- | ------------------ | ----------------- | ---------- | ---------- |
| Qwen3-0.6B | 2     | -1.79e-8 (z -1.7)  | +5.7e-9 (z +0.6)  | 2.268e-6   | 2.267e-6   |
| Qwen3-0.6B | 14    | -1.70e-7 (z -2.4)  | +3.4e-9 (z +0.1)  | 1.591e-5   | 1.590e-5   |
| Qwen3-0.6B | 26    | -2.33e-6 (z -17.4) | -4.62e-7 (z -3.6) | 2.715e-5   | 2.698e-5   |
| Qwen3-1.7B | 2     | -3.00e-8 (z -2.0)  | +2.0e-9 (z +0.1)  | 2.882e-6   | 2.881e-6   |
| Qwen3-1.7B | 14    | -2.68e-7 (z -1.7)  | +3.9e-8 (z +0.3)  | 3.442e-5   | 3.442e-5   |
| Qwen3-1.7B | 26    | -4.79e-6 (z -12.1) | -3.77e-7 (z -1.0) | 8.413e-5   | 8.386e-5   |

The twin reads nearer zero in every captured layer, and the absolute error is
essentially unchanged (at most 0.6% lower). The plain build's bias is only about
1 to 9% of that absolute error.

**The model's output, against the split-count spread.** A split count changes
the order of the rounding. In the twin, whose residual shows no trend with the
count, the spread over counts is a noise baseline. In the plain build the count
also changes the bias (about fourfold from 8 splits to 2), so its spread may
include some of the effect under test. Qwen3-1.7B `gpu-float`,
`attn_flash.splits` 0 (the policy) and 2 to 8, both arms, one prompt per depth,
128 prefill and 32 decode positions, `INFR_TOL_REFCACHE=on`. Each cell is the
mean over the eight counts and their standard deviation:

| Depth | Phase   | `false`           | `true`            | `true` worse in | policy count alone |
| ----- | ------- | ----------------- | ----------------- | --------------- | ------------------ |
| 15360 | prefill | 2.09e-6 +- 5.0e-7 | 2.59e-6 +- 6.9e-7 | 5 of 8          | 2.03e-6 -> 3.10e-6 |
| 16384 | prefill | 2.84e-6 +- 4.4e-7 | 2.67e-6 +- 2.1e-7 | 3 of 8          | 2.86e-6 -> 3.15e-6 |
| 17408 | prefill | 3.04e-6 +- 1.1e-6 | 3.10e-6 +- 8.7e-7 | 5 of 8          | 1.68e-6 -> 3.35e-6 |
| 15360 | decode  | 2.09e-6 +- 5.5e-7 | 1.74e-6 +- 4.2e-7 | 3 of 8          | 1.38e-6 -> 1.67e-6 |
| 16384 | decode  | 5.04e-6 +- 2.7e-6 | 7.64e-6 +- 3.3e-6 | 6 of 8          | 2.34e-6 -> 5.77e-6 |
| 17408 | decode  | 1.61e-6 +- 6.4e-7 | 1.60e-6 +- 6.6e-7 | 3 of 8          | 1.27e-6 -> 2.37e-6 |

- The option is worse in 13 of the 24 prefill pairs and 12 of the 24 decode
  pairs. The mean change is +1.3e-7 (standard error 2.1e-7) in prefill and
  +7.5e-7 (5.8e-7) in decode.
- Two split counts of the same arm differ by 5.7e-7 (median) in prefill and
  7.9e-7 in decode, up to 3.6e-6 and 1.1e-5. The policy count's differences are
  of that size.
- The plain build's bias doubles as the split count halves
  (`attn_flash_few_rows_bias_by_split_count`, synthetic inputs). Its KL over 8,
  4 and 2 splits reads 2.35e-6, 2.69e-6, 2.82e-6 in prefill and 2.87e-6,
  3.06e-6, 4.84e-6 in decode (mean of the depths). That is the direction the
  bias predicts, but the depths disagree (prefill falls at 15360; decode's rise
  is depth 16384 alone) and the counts between do not follow it (prefill 3.20e-6
  at 7, 2.38e-6 at 3). Whether the bias reaches the output is not resolved.
- The top-1 token agrees with the reference at every position of every run.

**What this does not show.** It does not prove the effect zero. Two standard
errors leave room for +5.6e-7 in prefill, a fifth of the level, and +1.9e-6 in
decode, two thirds of it. Those errors treat the 24 pairs as independent, which
they are not: the eight counts of a depth share one prompt, and clustered by
depth the decode error is 9.3e-7. With the policy count, the shipped setting,
the option is worse in all six cells, each by an amount the split counts also
produce. Decode at 16384 is unresolved: +2.6e-6 (standard error 1.6e-6), half
the plain level, worse in 6 of 8. One position (16461) is the largest term in 15
of its 16 runs, with 45 to 81% of the total there, so more prompts, not more
split counts, would settle it. One card, one model at output level; Qwen3-0.6B
was not put through the same comparison.

On this model and depth, a difference in mean KL from one prompt and one split
count that is no larger than the spread above does not rank two builds.

### The flash emulation cases on the RX 9060 XT under AMD Windows (2026-12-22)

RX 9060 XT (`Vulkan0`), AMD Windows driver 26.11.2, `f7b7ea65` with the change
that made the flash cases expect the 32-row builds where shared memory does not
hold the 64-row tile (32768 B here), release build:

`INFR_DEV=Vulkan0 cargo nextest run --release --locked -p infr-vulkan --lib --run-ignored only --test-threads 1 --no-capture -E 'test(=kernel_precision::attention::a_planted_wrong_kv_tile_exceeds_the_bound) | test(=kernel_precision::attention::attn_flash_matches_its_emulation) | test(=kernel_precision::measure_reduction_orders)'`

Repeating it now takes `INFR_MEASURE=1`, without which
`measure_reduction_orders` does nothing.

- `attn_flash_matches_its_emulation`: all 7 cases PASS on `attn_flash_own_bm32`
  and `attn_flash_warp_bm32`, the worst at 0.3224 of its bound, floored as
  sequential.
- `a_planted_wrong_kv_tile_exceeds_the_bound`: caught on `attn_flash_own_bm32`
  by the RMS, 348.96 against a floor of 62.09.
- `measure_reduction_orders`: against the sequential floor, 3308 of 7168 outputs
  differ for `attn_flash_own_bm32` at 64 keys, and 976 of 1024 for it and for
  `attn_flash_warp_bm32` at 4096 keys.

A host calculation made in review, not kept as a test, applied the RDNA4 rule
above, fitted under RADV (`coopmat_rdna4_group`, `coopmat_rdna4_step`), to
`exact_inputs` in these builds' order: 3308 of 7168 and 976 of 1024 outputs
differ from the sequential floor, the two measured counts. The same groups in
plain K order give 3244 and 952. Its limits: counts were compared, not output
bits; Q is zero in those inputs, so Q·K, the `exp`, the rescale and P's rounding
are not exercised; and `attn_flash_own_bm32` has no direct bitwise test against
the 64-row build.

### `mla_sg`'s running sums on AMD's Windows 26.12.1 (2026-12-24, 2026-12-26)

`mla_sg` keeps two running sums over the keys, the weighted V in `sv` and the
weights in `l`, and adds `MLA_SG_KB` keys up in `acc` and `psum` first. On the
RX 9060 XT under AMD's Windows driver 26.12.1 (`attn_mla`, 1 row over 4096 keys)
`attn_mla_matches_its_emulation` failed: an RMS of 2.0779 u·Σ|t| against a floor
of 0.3887, about what the scalar `mla` reads there (2.0635), which adds key by
key and is that way by design. Six runs gave the same figure, half of them
without the pipeline cache.

The figures in the paragraph above, the table and the two experiments below are
from before the two adds were marked `precise`, and from before `38291e12`
(#158), which rewrote the score and V loops of `mla.comp` and the floor in
`mla_floor`. Their floor and figures can't be compared with those of 2026-12-26,
further down.

| Device, driver                          | `mla_sg`, RMS over u·Σ\|t\| |
| --------------------------------------- | --------------------------- |
| RX 9060 XT, Windows 26.11.2, 2026-12-23 | 0.3782                      |
| RX 9060 XT, Windows 26.12.1, 2026-12-24 | 2.0779                      |
| RX 9060 XT, RADV (Mesa 26.3.1)          | 0.3804                      |
| Raphael iGPU, Windows 26.12.1           | 0.3530                      |

The SPIR-V was byte-identical on both Windows drivers. The driver's machine code
showed it regrouping `l * alpha + psum`, so that the batch went into `l` key by
key. `measure_attention_orders` cannot see that, since with Q zero every weight
is 1 and their sum is exact. Of the 269 kernel listings read, `mla_sg` was the
only one flagged.

Two experiments each fixed it, with `precise` on one of the two sums. Declared
on a variable of `main`, it also reached the score sums, so neither is the
kernel as it is now:

| `precise` on           | RX 9060 XT | Raphael |
| ---------------------- | ---------- | ------- |
| `acc` and the new `sv` | 0.3917     | 0.3898  |
| `psum` and the new `l` | 0.3917     | 0.3886  |

The machine code was read through `VK_AMD_shader_info`, with the pipeline cache
off. The dump code is not on `main`.

**Before and after the fix, on the current source** (2026-12-26, release build,
AMD's Windows driver 26.12.1, the tree of the fix on `33035fedb`; "old" is the
same tree with `33035fedb`'s `mla.comp`). `attn_mla`, `mla_sg`, 1 row over 4,096
keys, RMS over u·Σ|t| against a floor of 0.4381:

| Card       | Old shader                  | Fixed                |
| ---------- | --------------------------- | -------------------- |
| RX 9060 XT | 2.0509 (4.68x floor), fails | 0.4148 (0.95x floor) |
| Raphael    | 0.4007, passes              | 0.3991               |

`mla_sg_adds_sv_and_l_in_one_order`, the worst |sv/l - 1| against a limit of
3.576e-7:

| Card       | Old shader                                 | Fixed               |
| ---------- | ------------------------------------------ | ------------------- |
| RX 9060 XT | 1.287e-5, 8192 of 8192 outputs over, fails | 5.960e-8, none over |
| Raphael    | 1.192e-7, none over                        | 1.192e-7, none over |

**Under RADV on the RX 7900 XTX** (2026-12-30, Mesa 26.3.3, release build,
`INFR_DEV=Vulkan0`):

- `attn_mla_matches_its_emulation` (14 cases, 0 skipped; worst ratio to the
  bound `0.0008`, worst RMS over its floor `1.198`; RMS error in units of
  `u·Σ|t|` against each case's floor):

  | Build            | `1 × 64` (RMS / floor)  | `1 × 4096` (RMS / floor) | `4 × 512` (RMS / floor) |
  | ---------------- | ----------------------- | ------------------------ | ----------------------- |
  | `mla_sg`         | 0.3489 / 0.3074 (1.13x) | 0.4158 / 0.4390 (0.95x)  | 0.3384 / 0.3144 (1.08x) |
  | `mla_sg_ff`      | 0.2667 / 0.2770 (0.96x) | 0.3253 / 0.3354 (0.97x)  | 0.3008 / 0.2898 (1.04x) |
  | `mla_sg_bias`    | 0.3182 / 0.2827 (1.13x) | 0.4588 / 0.4548 (1.01x)  | 0.3313 / 0.3344 (0.99x) |
  | `mla_sg_ff_bias` | 0.2975 / 0.2812 (1.06x) | 0.3914 / 0.4233 (0.92x)  | 0.3511 / 0.2931 (1.20x) |
  | `mla` (scalar)   | 0.3541 / 0.3363 (1.05x) | 2.0955 / 2.0896 (1.00x)  | —                       |

- `mla_sg_adds_sv_and_l_in_one_order`: all four `mla_sg`, `mla_sg_ff`,
  `mla_sg_bias` and `mla_sg_ff_bias` builds read `5.960e-8` worst `|sv/l - 1|`
  against the `3.576e-7` limit (`0 of 8192 over`).
- **Timing at depth** (ABBA order through `bench::run` GPU timestamps after
  32-rep warmups, `rows = 1`, `nh = 16`, comparing current `mla_sg` with
  `precise` on `running_sum` against `mla_sg` with `precise` removed from
  `running_sum`):
  - `kv = 4096` (200 reps/leg): unpinned `(3303.69, 3303.49) -> 3303.59 us`,
    fixed `(3307.75, 3308.06) -> 3307.90 us` (`+0.13%`).
  - `kv = 16384` (100 reps/leg): unpinned `(12261.43, 12265.57) -> 12263.50 us`,
    fixed `(12276.19, 12280.73) -> 12278.46 us` (`+0.12%`).

Not run: RADV on RDNA4 (RX 9060 XT), and timing on AMD's Windows driver.

### What holds the `attn_decode` builds (2026-12-27)

`attn_decode_builds_match_their_emulation`
(`kernel_precision/attention/decode.rs`) holds every `attn_decode` build, and
the `attn_partial` builds decode takes with `attn_decode.enabled` off, to the
CPU reference at the chunk each path cuts. It replaces three tests that compared
them bit for bit (`attn_decode_is_bit_identical_to_attn_partial`,
`attn_decode_gqa_heads_are_bit_identical` and
`attn_decode_short_pipeline_is_bit_identical`): a driver may round two builds of
one sum apart, and `a_planted_wrong_ring_row_exceeds_the_bound` shows that the
bound catches a mistake in the row map. A shape's Q is shrunk for a scale over
`1/√hd`, and `a_dropped_key_leaves_the_bound_in_every_decode_shape`, a host
test, holds that no shape would pass the last attended key dropped. With `RROW`
in `attn_ring.glsl` off by one row in the shader itself, the test fails on the
Raphael in every `_swa` build and in `attn_partial` on the shapes with a ring,
and in no other run.

**On AMD's Windows driver 26.12.1** (2026-12-27), release build of these tests
on `30a5f712`, with `INFR_DEV=Vulkan0` (RX 9060 XT) and `Vulkan1` (Raphael
iGPU):

```text
cargo nextest run --release -p infr-vulkan --locked --run-ignored only \
  --no-capture -E 'test(/kernel_precision::attention::decode::/)'
```

Each card ran 342 runs of 24 kernels, the 22 `attn_decode` builds and the two
`attn_partial` ones, none out of bounds, in 20 s and 15 s. The planted wrong row
left the bound on both call paths, at 13,635 times its floor. Worst RMS error
over its floor:

| Build                                 | RX 9060 XT | Raphael |
| ------------------------------------- | ---------- | ------- |
| All                                   | 1.30       | 1.16    |
| `attn_decode`, one head at hd128      | 1.15       | 1.16    |
| `attn_decode_swa`, one head, windowed | 1.04       | 1.04    |

The highest on the RX 9060 XT is at head dim 256: `attn_decode_hd256` and
`attn_partial` at 4,096 keys, and `attn_decode_hd256_short` at 67. The one-head
hd128 worst on both cards is at 16,416 keys in chunks of 64.

**On other drivers** (2026-12-27), release builds: the Xe1 and the MX550 on
`09d9d771f`; the Mesa 26.3.3 cards on that commit cherry-picked onto
`e0c68edfa`; the Mesa 26.3.1 RADV cards on `e1a9bd342`. Each card ran the same
342 runs of 24 kernels, none skipped and none out of bounds, and the planted
wrong row left the bound on each:

| Card         | Driver            | Highest RMS over its floor                          |
| ------------ | ----------------- | --------------------------------------------------- |
| RX 7900 XTX  | RADV, Mesa 26.3.3 | 1.40                                                |
| Raphael iGPU | RADV, Mesa 26.3.3 | 1.40                                                |
| RX 9060 XT   | RADV, Mesa 26.3.1 | 1.40, `attn_partial_dynac_bda` at 4,096 keys, hd256 |
| Raphael iGPU | RADV, Mesa 26.3.1 | 1.40, `attn_partial_dynac_bda` at 4,096 keys, hd256 |
| Intel Xe1    | Mesa 26.3.1       | 1.45, the `_g2` builds at 71 keys, hd128            |
| NVIDIA MX550 | 620.85.02         | 1.40, the `_g2` builds at 67 keys, hd128            |

Not run: other cards.

**With `attn_decode.g4_rowsplit`** (2026-12-30), release build on `4529d60fa`
(over `ac4acce21`, repeating `a7b684f38` over `49270596e` and `48efb3414` over
`4f3889917`): adding `attn_decode_g4_rowsplit` and
`attn_decode_g4_rowsplit_dynac` brings the test to 398 runs of 36 kernels (34
`attn_decode` builds and the two `attn_partial` ones). Those two builds sum
their `P·V` pass sequentially in one 32-lane subgroup and reduce softmax across
32 lanes, while `score_build` still scores them against `attn_partial`'s floor
order (`BlockSubgroups(2)` `P·V` and `Halving64` softmax). On the Intel Arc A750
(Mesa 26.3.3 ANV), all 398 runs of 36 builds passed in 33.15 s with none skipped
and none out of bounds (highest RMS over floor 1.45× overall on `attn_decode_g2`
at 71 keys, hd128; 1.34× on `attn_decode_g4_rowsplit` at 71 keys, worst 0.0021
of the bound), and the planted wrong ring row left the bound on both call paths
at 6.623× the bound (13,635.7× floor). Not run: other cards.

Bit identity between the builds is not required, and nothing pins it. On the
Raphael under AMD's Windows driver, the builds compared at one chunk print the
same figures, which does not show that their bits are equal. On the RX 9060 XT
under 26.12.1 the figures differ, the cause not shown:

- the one-head hd128 build without a window from `attn_partial` and from the
  `_g2`/`_g4` builds in every shape;
- `attn_decode_swa` from `attn_partial` in 3 of 7 shapes;
- the hd256 `_short` builds from the full ones in every shape, causal and
  windowed.

Neither AMD's 26.11.2 nor RADV 26.3.1 rounded the one-head build apart from
those on that card. Pinning the order was not tried.

### The fresh-accumulator row on the RX 9060 XT, accuracy runs (2026-12-13)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-radv.md` (the 2026-12-13
A/B of `gemm.coopmat_fresh_acc`, whose speed table stays there).

**Accuracy**, all on this card.

- S7 shadow gate at `fa312854`, 26 tests per arm, default tuning against
  `INFR_TUNE=gemm.coopmat_fresh_acc=true` standing in for the row
  (`INFR_DEV=Vulkan0 INFR_TEST_REQUIRE_MODELS=1 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored only --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`).
  In both arms four failures were missing models (`bonsai2`, `bonsai2_pq2_0`,
  `bonsai2_ptq1_0`, `exl3_qwen3`, not in the HF cache then); the fifth was
  `gpu_seam_tolerance_qwen3_1_7b` in the default arm (the row miss below) and
  `gpu_seam_tolerance_lfm3` in the fresh-acc arm, which panicked on the three
  stale known-defect entries after lfm3-q4, so lfm3-f16 never ran there.
- The four models were then pulled and rerun in both arms (the same command
  filtered to those four tests, with `INFR_EXL3_DUMP_MODEL` naming the EXL3
  model directory): the three Bonsai2 tests pass in both, `exl3_qwen3` fails in
  both on `exl3-qwen3-gpu-ub32-tail-conflict`, an entry stale under the default
  tuning too and not this row's, and the shadow verdicts of the two arms are
  identical (45 `UNEXPECTED` in each, the same cells, from the Bonsai2 and ub32
  conflicted-ops cells; the Bonsai2 op-4 refusal, "the emulated GPU run filed no
  Linear at Prefill op 4", is not this card's: the MX550 (NVIDIA) run of
  `gpu_seam_tolerance_bonsai2` hit it too, a `GraphShape` / `gated_rmsnorm`
  mismatch (Vulkan emits `Op::GatedRmsNorm`, the CPU `Op::QkNorm` +
  `Op::GatedAct`); the ub32 conflicted-ops cells are not shown to be
  device-independent here).
- Per-cell comparison, every model except lfm3-f16: no `UNEXPECTED` line in
  either 26-test log, and identical shadow verdicts except the three `lfm3-q4`
  `gpu-float`, `gpu-float-ub32` and `gpu-float-static` prompt 0 first `kl_mean`
  cells, which go clean: shadow `kl_mean` 2.8232e-5 (bound 2.0000e-5, emulated
  offset 4.5143e-6) becomes 3.1913e-6, GPU-vs-f32 mean 3.134541e-5 becomes
  4.538962e-6. Their `KNOWN_DEFECTS` entries
  (`lfm3-q4-gpu-float-first-kl-mean-rdna4`, `-ub32-` and `-static-` forms) were
  removed at that commit. Note, 2026-12-13: they are now `-nofa` entries
  (`lfm3-q4-gpu-float-first-kl-mean-rdna4-nofa`, `-ub32-` and `-static-` forms)
  that apply only with `gemm.coopmat_fresh_acc=false` and `gemm.quant_coopmat`
  on, so a run overriding the row off has them.
- `qwen3-1.7b` `gpu-float` and `gpu-float-static` prompt 2 first, mean KL
  against f32 7.212370e-6 (worst 1.323503e-5) over the 7.0e-6 row becomes
  3.583064e-6 (worst 6.473582e-6). That cell failed bit-identically at
  `53eac501` (where the gate was added), `c3367895`, `21048df0` and `fa312854`,
  so it never passed on RDNA4: the row's bound (`7e893db7`) came from four
  device setups, none RDNA4 (the RX 7900 XTX with and without coopmat, the Ryzen
  iGPU under the AMD Windows driver and the Intel Raptor Lake-U iGPU under Mesa
  ANV), and the worst first mean, 3.452e-6 (RX 7900 XTX), set it. The tolerance
  row is unchanged.
- Run on the row's tree (`ad503675` plus this slice's diff, no `INFR_TUNE`,
  `gpu_seam_tolerance_lfm3` and `gpu_seam_tolerance_qwen3_1_7b`, the same
  environment and `cargo nextest` flags as the gate above):
  `Summary [3556.729s] 2 tests run: 2 passed (2 slow), 58 skipped`, 0
  `UNEXPECTED`, 0 `STALE`. lfm3-f16: 9 of 9 shadow cells PASS (`gpu`,
  `gpu-ub32`, `gpu-float-static`, 3 prompts each). lfm3-q4: prompt 0 first
  GPU-vs-f32 mean KL 4.538962e-6 (worst 7.674065e-6) in `gpu-float`,
  `gpu-float-ub32` and `gpu-float-static`; its 14 remaining shadow FAILs are all
  prefill-mixed or decode-mixed cells matched by existing entries, none of the
  removed first-`kl_mean` class, and its `gpu-ub32` prompt 1 (119 conflicted
  ops) is a separate `NOT_EMULATED` cell matched by the ub32 tail-conflict
  entry. qwen3-1.7b: `gpu-float` and `gpu-float-static` prompt 2 first mean KL
  3.583064e-6 (worst 6.473582e-6), inside its row; 11 shadow cells PASS, 5 FAIL
  (known mixed entries) and 2 `NOT_EMULATED` (known ub32 tail-conflict entries).

The former open finding, LFM3-F16 under float coopmat, is now resolved
(2026-12-25: intrinsic to `Act::F16` activation narrowing; `gemm.float_coopmat`
in [`kernel-tuning/gemm.md`](../../kernel-tuning/gemm.md)).

**Declined (2026-12-22): landing the capture harness** that took these layers.
It adds a feature and an attention capture to `infr-cpu`'s op tap and five
settings, its GPU test asserts only that it ran, and `attn_flash_few_rows_tests`
already gates the twins' bias on synthetic inputs. The branch
`rdna4-linux/fa-capture` keeps it.

## The Xe1 cooperative-matrix accumulate

The matrix unit of an Arc A750 (DG2, `IntelXe1`) under Mesa ANV 26.3.3 does not
add as an f32 sum in K order does. One 8x8x16 multiply-add with an f32
accumulator, `coopmat_xe1_step` in `infr_core::emulate::order`, is, for each
output:

- The 16 products are taken in pairs, K and K + 1. Two sums run beside each
  other: pairs 0, 2, 4 and 6 go into the first, which starts at the accumulator,
  and pairs 1, 3, 5 and 7 into the second, which starts at zero.
- A step adds a running sum and one pair's two products and rounds once, to
  nearest even. Before that, all three are floored toward negative infinity to a
  multiple of `2^(E - 27)`, where `E` is the largest of the running sum's
  exponent and each nonzero product's operand-exponent sum. A product of two or
  more gets no higher `E`.
- The second sum is added to the first in f32.

The floor makes the error one-signed, so it grows with K faster than a
sequential sum's: on f16 operands over four decades the RMS error of 8,192
outputs is 1.03 times that of a sequential sum at K 512 and 2.58 times at 4,096.
A case with a long sum would therefore fail `RMS_MULTIPLE` against a sequential
floor though the unit is as it should be. The floor of the float 8x8x16 GEMMs
(`gemm.float_cm8`, the case family `float_gemm_cm8`) is this order on an Xe1
(`CoopmatUnit::Xe1`). No other floor uses it: the 16x16x16 tiles and the
attention tiles were not measured and stay unmodelled on `IntelXe1`.

The f16 and bf16 GEMMs named below are the 8x8x16 builds of
`native_gemm_warp_f16`.

**What it was fitted on**: two probes with one term of 2^24 and small ones
beside it, and 4,096 outputs of an f16 and a bf16 GEMM on seeded operands over
four decades, K 16, 32, 64 and 512. At K 64, 5 bits in place of 4 below the last
place of an f32 at `E` match 424 of the 512 f16 outputs and 462 of the 512 bf16
ones, and a floor in the last add too matches 502 and 504.

**What tested it, with the rule fixed before**: 22 sets of 1,024 outputs of the
same two GEMMs, K 500 to 4,096, on another seed, over half a decade and seven,
on sums that cancel, on sums that start large or small, with zeros of either
sign and with f16 subnormals; all 22,528 are equal bit for bit. A sequential f32
sum equals between 2 and 530 of 1,024 in 21 of the sets; the last one, bf16 over
half a decade, does not tell the two apart.
`the_float_8x8x16_gemm_adds_in_the_xe1_order` runs these sets.
`the_xe1_matrix_unit_adds_in_the_modelled_order` holds the rule to the card
through a kernel it was not fitted on, the Q8_0 8x8x16 GEMM (`gemm.cm8`): twelve
sets, 12,288 outputs, all equal, where a sequential f32 sum equals 3,885: 813 of
the first nine sets', and every one of the last three's, whose sums are exact.

**How a subnormal and a zero count toward `E`** shows only where no other term
sets it, which none of the 22 sets was built for. The last three sets of the
Q8_0 test are: beside a small running sum they put a subnormal or a zero whose
partner is large. The card follows the rule there too. With the subnormal
counted at f16's least normal exponent, as the RDNA3 and RDNA4 models count it,
472 of the 1,024 outputs of the first of them differ. With zeros counted
instead, read at an exponent of -15, 232 outputs of the first set differ, 264 of
the second and 992 of the third. The other nine sets cannot see either.

**Not covered**: other Xe1 devices, other drivers, the 16x16x16 tiles, and
values that are infinite, NaN or nonzero under f32's least normal value. The
model panics on such an operand (only bf16 has nonzero ones so small),
accumulator, result, or sum of the two a step ends with; it does not check the
sums between two pairs. Attention tiles are unmodelled on this unit
([backlog](../../backlog/xe1-coopmat-accumulate.md)).

## F16 prefill on the 8x8x16 tile (`gemm.float_cm8`)

`gpu_seam_tolerance_ernie_f16` on an Arc A750 (Mesa ANV 26.3.3) on 2026-12-26 at
`cc5d5c24`, `INFR_TOL_REFCACHE=on`, with the parameter off, on with its default
floor of 64 tiles (`gemm.float_cm8_min_grid`), and on with the floor at 0. All
three pass the ERNIE-4.5-0.3B F16 `Float` rows. The worst value over the three
configurations and three prompts:

| Metric                     | off     | on, floor 64 | on, floor 0 | bound  |
| -------------------------- | ------- | ------------ | ----------- | ------ |
| steady `kl_max`            | 2.36e-5 | 3.36e-5      | 3.15e-5     | 1.2e-4 |
| steady `kl_mean`           | 2.29e-6 | 2.69e-6      | 3.50e-6     | 7.5e-6 |
| steady logit deviation     | 7.46e-4 | 1.10e-3      | 9.47e-4     | 1.4e-3 |
| first rows `kl_max`        | 1.20e-6 | 2.31e-6      | 9.21e-5     | 1.9e-4 |
| first rows `kl_mean`       | 6.02e-7 | 1.65e-6      | 4.77e-5     | 9.5e-5 |
| first rows logit deviation | 3.92e-4 | 5.73e-4      | 2.46e-3     | 3.7e-3 |

The top-k cosine is at least 0.99997 (bound 0.9999), the reference's top-1 keeps
rank 0, and 91 of 91 greedy tokens agree, in every arm. So the kernel moves away
from the reference in each of the table's metrics, within the bounds. With the
default floor the closest figure is the steady logit deviation, 1.10e-3 of
1.4e-3 (`gpu-float-static`, 12-token prompt, decode).

Those runs had `attn_flash.cm8` off. With it on, its default on this card since,
the test passes as well at `168025441` with this parameter off and on; the worst
steady logit deviation is 8.39e-4 and 1.17e-3, the worst steady `kl_max` 2.20e-5
and 3.30e-5.

**What each arm covers.** The prompts have 12, 36 and 185 tokens.

- On 185 tokens the default floor sends the 1024x6144 and 1024x2048 Linears to
  the kernel, and a floor of 0 sends every Linear, 2048x1024 and 3072x1024
  included. On 36 tokens, and in `gpu-ub32`'s 32-row chunks, the default floor
  leaves it the 1024x6144 one.
- On 12 tokens `gpu` and `gpu-ub32` take the multi-row GEMVs in every arm and
  say nothing about the kernel; `gpu-float-static` runs it in both.
- Above 185 rows the evidence is a kernel test,
  `float_cm8_matches_host_reference_across_dividing_and_tail_shapes`: against a
  host reference, up to 512 rows, but at 512 with one weight shape only (1024
  in, 3072 out). `float_cm8_split_grid_matches_unsplit` shows equal bits from a
  split and a flat grid, on 133 and 197 rows.

**The emulated check reports the prefill as mixed.** With the default floor
large Linears run with f16 operands and small ones with f32 operands, which is a
failure of its own there ("Mixed Linear data types"), in seven of the nine runs;
with the floor at 0 in one. No emulated bound was exceeded. On this card the
check is only logged, and the parameter is off everywhere:
[`float-cm8-mixed-prefill`](../../backlog/float-cm8-mixed-prefill.md).

## The int8 minimum term's form on each driver

Recorded when [tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5e
ran its int8 cases on RADV (2026-12-09) and on the Intel Xe1 and NVIDIA MX550
(2026-12-10).

- What these classes show is the association of a term's adds, not its
  contraction: their inputs make every leaf exact
  ([The precision report](precision-and-op-tap.md#the-precision-report), "The
  orders bit for bit").
- The floor's term forms are RADV's (the minimum taken after the scaled dot,
  `Term::ScaledThenMinusMin`); the other enumerated forms of each term are held
  to `RMS_MULTIPLE` times it (`int8::candidates`, `bfab1ad7`). Measured by
  `measure_reduction_orders`:
  - **Intel Xe1 (`Vulkan0`, Intel(R) Graphics (RPL-U), Mesa ANV):** Q4_K
    `lanes 16, min` (`native_mmv_mrow_q4k_o4_m4_packed_meta`, k=1024, 1536),
    `lanes 64, min` (`native_mmv_mrow_q4k_m4`, k=4096, 6144) and
    `sequential, min` (`native_gemm_mmq_q4k_streamed`, k=512, 4096) match RADV's
    `min after` (`(acc + P) − M`) bit for bit (differing from `as written` on
    48/129, 71/129, 58/129, 54/129, 4570/8192 and 4593/8192 outputs); Q4_K
    `sequential, fma min` (`native_gemm_dp4a_q4k`, k=512, 4096) matches
    `as written` bit for bit.
  - **NVIDIA MX550 (`Vulkan1`, NVIDIA GeForce MX550, proprietary 620.85.02):**
    Q4_K `lanes 16, min`, `lanes 64, min` and `sequential, min` match
    `as written` (`acc + (P − M)`) bit for bit (differing from RADV/Xe1's
    `min after` on 48/129, 71/129, 58/129, 54/129, 4570/8192 and 4593/8192
    outputs); Q4_K `sequential, fma min` (`native_gemm_dp4a_q4k`, k=512, 4096)
    matches `as written` bit for bit.

## Mixing f32 and int8 prefill Linears

Measured 2026-11-26 on the RX 7900 XTX under RADV with the cooperative-matrix
tier masked (`INFR_NO_COOPMAT=1`), a forced stand-in for a device without
cooperative matrices, not a GCN card: `gpu_seam_tolerance_gemma3`, the Int8
(`gpu`) row, prompt 1, prefill. gemma-3-1b Q4_K_M's prefill Linears whose `in_f`
is a multiple of 256 are `attn_output` (Q4_K) and `ffn_down` (Q4_K, Q6_K); its
q/k/v, gate/up and head (Q5_0, Q8_0) stay on the int8 `mmq` tile throughout.

| Those Q4_K/Q6_K Linears on                           | Worst KL (position 13) | Mean KL |
| ---------------------------------------------------- | ---------------------- | ------- |
| the int8 `mmq` tile (`gemm.kq_fma` off, its default) | 0.31                   | 1.7e-2  |
| `native_gemm_kq_fma` (`INFR_TUNE=gemm.kq_fma=true`)  | 0.74                   | 8.0e-2  |
| the f32 dequant GEMV (a throwaway hook)              | 1.12                   | 1.1e-1  |
| `native_gemm_kq_fma` on `attn_output` only           | 1.42                   | 1.3e-1  |

The row's bounds are 0.52 and 2.7e-2. An f32 kernel that was already in the
tree, given the same Linears, lands further out than the new one, and on this
device the float runs with the new kernel on the same Linears pass their rows
(next section): the distance comes from mixing f32 and int8 Linears in one
prefill, not from either kernel. Why the mix is further from the reference than
all-int8 is not established. That is why `gemm.kq_fma` is off by default
wherever the int8 dot is accelerated (without it, the default has been on with
an all-float lineup since `924ea8822`,
[`gemm.kq_fma`](../../kernel-tuning/gemm.md#gemmkq_fma)) — and since 2026-12-03
the choice enforces it: the tile is selected only into a prefill that is f32
throughout (the adapter's `prefill_is_f32_only`), so the mix this table measures
can no longer be built. On this device, when the gate landed, `gemm.kq_fma=true`
built no `native_gemm_kq_fma` kernel for gemma-3 and reproduced the default's
numbers to the digit. The tile has since taken Q5_0 and Q8_0, which hold
gemma-3's 1152-wide weights, so with the parameter on its prefill is now f32
throughout and takes the tile.

Measured 2026-12-22 under RADV (Raphael iGPU), gemma-3-1b Q4_K_M, the harness's
`gpu-float-nocoopmat` configuration, against the CPU f32 reference, KL worst /
mean on prompt 1 (the row is 1.8e-3 / 1.2e-4). The first two rows with the
parameter on were taken with the tile's earlier order, one running f32 sum over
`k` in each split-K slice; the last is the tile as it is now, each 32-element
run summed with FMAs from zero and the run sums added in order, for which only
the worst KL was recorded:

| `gemm.kq_fma`                                      | prefill             | decode              |
| -------------------------------------------------- | ------------------- | ------------------- |
| off                                                | 6.3730e-4 / 3.13e-5 | 3.6194e-4 / 2.30e-5 |
| on, Q4_K and Q6_K tiles, one running sum           | 4.0108e-3 / 1.81e-4 | 2.4338e-3 / 1.37e-4 |
| on, with Q5_0 and Q8_0 in, one running sum         | 3.0716e-3 / 1.48e-4 | 2.2785e-3 / 1.25e-4 |
| on, with Q5_0 and Q8_0 in, sums of 32-element runs | 6.8732e-4 (worst)   | 3.8060e-4 (worst)   |

**With one running sum the configuration missed its rows with the parameter
on**, with or without the new formats; the second row is the previous format
gate, restored for one run. With the 32-element runs the worst KL of prompt 1 is
inside the row's limit in both phases. The full gate run with the parameter on
had not finished when these figures were taken, so they say nothing about the
other prompts, the mean KL or the other models. With one running sum the new
formats also moved prompt 2's `first` phase: mean KL 2.64e-6 off, 2.34e-6 with
the Q4_K and Q6_K tiles, 1.50e-5 with all of them, which put it over the shadow
gate's 1e-5 (report-only) in every configuration; which of Q5_0 and Q8_0 moved
it was not isolated. The emulated reference sums in its own orders (`SumOrder`),
none of which is the tile's: `Blocked32` has the same 32-element blocks but
rounds each product before adding it, where the tile uses `fma()`, and has no
split-K slices. The per-kernel harness does model it (`Order::BlockedFma`).

Recorded 2026-12-03, when the int8 mix was gated out of the prefill:

**The int8 mix is gated out instead (2026-12-03).** `nc_gemm_choice` now chooses
the fp32 K-quant tile only when the whole prefill runs f32:
`prefill_is_f32_only` refuses the graph when any `Op::Linear` of more than one
row takes an int8-activation arm — the int8 multi-row GEMV (`mrow_arm`, the same
predicate the Linear routing now calls) or the dp4a `mmq` tile for a weight the
tile cannot cover (Q5_0/Q8_0, a K-quant whose `in_f` is not a multiple of 256) —
or when any `Op::MoeFfn` past `moe.small_m` can run the batched int8 expert
GEMMs, or any `Op::MoeFfn` at `rows > 1` (up to `moe.small_m`) with a `Q4_K`
expert bank can run the small-batch int8 id-GEMV (`native_mmv_id_multi`; the
paged small-batch arm itself stays f32). The small-batch refusal is conservative
about paging: `prefill_is_f32_only` sees no per-layer pager state, and a layer
promoted to resident runs the resident int8 arm, so a backend with a pager is
refused too. A linear-only part of a routed forward (a multi-GPU segment, a
layer span) carries no expert dtype, so it conservatively refuses any `rows > 1`
part whenever `caps.i8_dot && moe.int8_experts` (its experts may be a `Q4_K`
small-m int8 bank), while decode (`rows == 1`) stays f32-only. Decode rows are
not part of the phase and do not count. The GPU-free tests
`the_fp32_kq_tile_is_chosen_only_into_an_f32_prefill`,
`an_int8_multi_row_gemv_is_an_int8_phase_the_fp32_tile_demotes`,
`a_small_m_q4k_moe_prefill_is_not_f32_only` (plus
`a_routed_expert_prefill_past_the_small_batch_threshold_is_not_f32_only`) assert
the exact choices and were seen to fail on the pre-gate choice;
`a_linear_part_of_a_routed_forward_is_judged_by_its_own_rows` holds the
part-of-a-routed-forward rule.

Measured 2026-12-03 under RADV (Mesa 26.3.1, RX 7900 XTX, `INFR_NO_COOPMAT=1` as
the non-coopmat stand-in), gemma-3-1b Q4_K_M prompt 1, the harness's `gpu`
configuration. With `gemm.kq_fma` forced on and no gate: prefill worst KL 0.7447
at position 13 (bound 0.52), mean 8.00e-2, cosine 0.695 — the size the table
above records before the summation fix, not the 1.19 that "The fp32 K-quant
prefill GEMM in the float runs" records after it (the difference is not
explained here). With the gate: the same run builds no `native_gemm_kq_fma`
kernel and measures the default's values to the digit (kl_max 0.5175, mean
6.3767e-2, cosine 0.684093). **The default itself is outside the Int8 row's mean
and cosine bounds on that forced configuration** (6.3767e-2 against 2.7e-2 and
0.684093 against 0.7106, with the parameter on or off; `infr tune check` fails
it), which is a separate finding — the row's worst-KL bound alone (0.5175 <
0.52) does not show it. Qwen3-0.6B Q4_K_M does take the tile (every `in_f` a
multiple of 256): prefill worst KL 3.0e-6, 2.7e-6 and 1.9e-5 on prompts 0-2, its
kernels the `native_gemm_kq_fma_*` tiles. Qwen3-30B-A3B with the parameter on
builds no tile either (its expert GEMMs are int8), prefill worst KL 7.3e-4 on
prompt 0. **The default stayed off** then: no device class that takes this tier
had a measured row. Since `924ea8822` it is on without an accelerated int8 dot
([`gemm.kq_fma`](../../kernel-tuning/gemm.md#gemmkq_fma)).

Recorded 2026-11-30 on the NVIDIA MX550:

**On the NVIDIA MX550 too (2026-11-30):** with `gemm.kq_fma` on where int8 arms
run, gemma-3-1b-it Q4_K_M's `gpu` rows fail at prefill KL 1.19 against a 0.52
bound, while its float configurations, where no int8 arm runs, pass
([`mx550-float-forward`](../../backlog/mx550-float-forward.md) has the figures).

## The fp32 K-quant prefill GEMM in the float runs

Where no int8 arm runs at all, the tile would replace only the per-row f32
dequant GEMV, so it was measured there too, in the harness's float runs (whose
configuration masks the int8 dot): the whole `gpu_seam_tolerance` gate with
`gemm.kq_fma` off against on, both GPUs under RADV on Linux (Mesa version not
recorded), 2026-11-26 (the AMD Windows driver's figures are further down). Float
and FloatNoCoopmat rows, worst KL and mean KL over each model's prompts and
phases, GEMV against the tile:

| Device, model, class                    | per-row GEMV    | `native_gemm_kq_fma` |
| --------------------------------------- | --------------- | -------------------- |
| RX 7900 XTX, gemma-3-1b, FloatNoCoopmat | 7.1e-4 / 3.5e-5 | 1.7e-3 / 7.9e-5      |
| Ryzen iGPU, gemma-3-1b, Float           | 7.1e-4 / 3.5e-5 | 2.7e-3 / 1.2e-4      |
| Ryzen iGPU, gemma-3-1b, FloatNoCoopmat  | 7.1e-4 / 3.5e-5 | **2.7e-3** / 1.2e-4  |
| Ryzen iGPU, Qwen3-0.6B, Float           | 1.8e-5 / 1.4e-6 | 1.1e-5 / 1.4e-6      |
| Ryzen iGPU, Qwen3.5-0.8B, Float         | 3.8e-7 / 3.9e-8 | 3.6e-7 / 3.6e-8      |
| Ryzen iGPU, ERNIE-0.3B Q4, Float        | 2.2e-5 / 2.0e-6 | 2.3e-5 / 2.1e-6      |
| Ryzen iGPU, LFM3 Q4, Float              | 2.4e-6 / 1.3e-6 | 2.0e-6 / 3.2e-7      |

On the RX 7900 XTX only gemma-3's FloatNoCoopmat runs change (its other float
runs keep the cooperative-matrix tier); the f16 and synthetic models take no
Q4_0/Q4_K/Q6_K Linear and do not change. gemma-3's FloatNoCoopmat row has a
worst-KL bound of 1.8e-3: the tile passes it on the RX 7900 XTX and fails it on
the integrated GPU, where the GEMV passes. On the other models it is about as
close as the GEMV or closer. That was the tile as contributed; the cause and the
fix follow.

These cells are the worst and mean KL over each model's prompts and phases on
the 2026-11-26 tree. The S10 update below is a separate 2026-12-11 run on the
current tree: prompt 1 prefill's `kl_max`, with the `TABLE` figures against the
unemulated CPU reference and the S7 shadow figures against the emulated one. The
two runs are not directly comparable, and the plain tile's XTX cell (`1.7e-3`
here against `2.56e-3` below) is not reconciled here.

### Why: one f32 running sum over the whole `k` range

This subsection and the 2026-12-11 update below are about the tile as it was
before 2026-12-22. Since then every build of `native_gemm_kq_fma.comp` sums each
32-element run with FMAs from zero and adds the run sums in order
(`Order::BlockedFma`), without compensation; the figures here that are labelled
plain tile or `SequentialFma` were taken with the single running sum over `k`.
The later figures for the current order are in "Mixing f32 and int8 prefill
Linears".

**Per Linear, against an f64 host reference.** A probe (a throwaway test, since
deleted) ran gemma-3-1b Q4_K_M's prompt 1 on the CPU reference with the Linear
tap (`infr_cpu::linear_tap`), kept 11 of its 33 activation rows for every
Linear, and fed those rows and that Linear's GGUF weight to three kernels on the
integrated GPU: the tile (direct, both tile widths, and split-K at every slice
count the shape allows), the per-row GEMV (`Recorder::linear_native_at`,
`native_gemv.comp`), and, as the reference, an f64 dot of the host-dequantized
weight (`infr_gguf::dequant::dequant_block`). The tile takes 52 of gemma-3's
Linears: `attn_output` (Q4_K, `k` = 1024) and `ffn_down` (Q4_K and Q6_K, `k`
= 6912) in all 26 layers; every other Linear has `in_f` = 1152, not a multiple
of 256. The same probe ran Qwen3-0.6B Q4_K_M, whose 196 layer Linears all take
it. Error over all of a model's Linears (RMS over each Linear's outputs, then
RMS over Linears; max over everything), and how many Linears have an RMS error
above the GEMV's on the same rows:

| Kernel                               | gemma-3 RMS / max | above GEMV | Qwen3 RMS / max   | above GEMV |
| ------------------------------------ | ----------------- | ---------- | ----------------- | ---------- |
| per-row GEMV                         | 1.10e-7 / 7.97e-6 | -          | 8.02e-7 / 6.98e-4 | -          |
| CPU reference's own f32 dot          | 2.25e-7 / 2.78e-5 | 52 of 52   | 1.64e-6 / 1.05e-3 | 196 of 196 |
| the tile as contributed              | 7.85e-7 / 1.10e-4 | 52 of 52   | 1.00e-5 / 1.36e-2 | 196 of 196 |
| the tile, fixed (direct)             | 9.23e-8 / 7.01e-6 | 0 of 52    | 6.56e-7 / 6.98e-4 | 0 of 196   |
| the tile, fixed, split-K at 2 slices | 1.42e-7 / 7.97e-6 | 0 of 26    | 6.75e-7 / 6.98e-4 | 0 of 196   |
| the tile, fixed, split-K at 4 slices | 1.38e-7 / 8.32e-6 | 0 of 26    | 7.66e-7 / 6.98e-4 | 0 of 196   |
| the tile, fixed, split-K at 8 slices | -                 | -          | 9.93e-8 / 5.11e-6 | 0 of 28    |

So the tile as contributed was further from the exact sum than the GEMV, per
Linear, on every Linear of both models: about seven times on gemma-3 and about
twelve times on Qwen3 (the RMS columns), less accurate per op, not equally
accurate but different. (Its Qwen3 row is the host emulation below, which
matched it bit for bit on gemma-3.) Every figure in this table is one prompt per
model on the integrated GPU under RADV; "0 of N above the GEMV" is a statement
about these Linears and these activations, not a bound. The split-K rows cover
only the Linears whose `k` the slice count divides (gemma-3's `attn_output` at 2
and 4, Qwen3's `attn_output`, `k` = 2048, at 8). The CPU reference's own dot
(eight lanes of FMA, `Dots::dot`) is itself two to three times further out than
the GEMV, so below about 1e-5 the gate's distance does not rank two f32 kernels.

**The hypotheses, one measurement each** (all on the integrated GPU under RADV;
every "bit for bit" below is what that driver did, and GLSL's `fma()` is not
required to be fused, so another driver may differ in the last bit without being
wrong):

- **Summation order and width: the cause.** A host emulation of one f32 FMA
  running sum over `k` in order reproduced the tile's output bit for bit on all
  52 gemma-3 Linears (12672 of 12672 outputs each), and an emulation of the
  GEMV's 32-element partials and tree reproduced the GEMV bit for bit. On those
  emulations: partials of 32 added in order cut the error to 1.72e-7, partials
  of 256 to 2.86e-7, a Kahan sum of the products to 4.9e-8, and partials of 32
  Kahan-added into the running sum to 9.3e-8, below the GEMV's 1.10e-7. That
  last form, with the compensation carried as the next partial's start value
  (9.2e-8, the same), is the fix.
- **FMA contraction and its order: not the cause.** The tile's output matched
  the FMA emulation bit for bit and a separate multiply-then-add emulation on
  under a fifth of the outputs, so RADV contracts it; contraction is what the
  GEMV and the fix do too.
- **Dequantization: not the cause.** Read through one-hot activation rows
  (identity blocks, so every output is one weight times 1.0, exactly), the
  weights the tile and the GEMV decode equal `dequant_block`'s, which the CPU
  reference uses, bit for bit, on every element of all 52 gemma-3 weights. That
  is RADV's evidence, on the tile as contributed (no `precise` anywhere in it);
  no such probe ran under the AMD Windows driver on an unmarked build.
- **Split-K: not the cause, and it narrowed the gap.** As contributed, 2 and 4
  slices measured 6.47e-7 and 4.02e-7 against the direct tile's 1.06e-6 on the
  same 26 Linears (shorter running sums). With the fixed slices, the plain
  in-order sum of the slice planes (`splitk_reduce`) left some Linears above the
  GEMV (gemma-3 at 4 slices: 2 of 26); the compensated build
  (`splitk_reduce_kahan`, later removed in S10) took them to none. The GPU's
  split-K output matched a host emulation of slices plus compensated plane sum
  bit for bit.
- **Activations: not the cause.** Both kernels read the same `xb` row-major
  buffer at stride `in_f` (`nc_prefill_gemm`, `linear_native_routed_at`), and
  the probe fed both the same rows.
- **Other kernels: none.** The kernels the gemma-3 FloatNoCoopmat run builds
  (`INFR_TOL_ROWS=1`, prompt 1, integrated GPU) differ with the parameter on
  only in `native_q4k` (the per-row GEMV) giving way to
  `native_gemm_kq_fma_q4k_t128` and `native_gemm_kq_fma_q6k_t128`, plus the
  reduce.

**[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S10 update
(2026-12-11): `kahanStep` and `splitk_reduce_kahan` removed.** Once
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) gave
`native_gemm_kq_fma` its own per-kernel bound against an f64 reference and its
own reduction order (`kernel_precision::kq_fma_gemm_matches_its_emulation`), the
Kahan compensation (`kahanStep` + second accumulator set `part[8][TNV]` in
`native_gemm_kq_fma.comp`) and `splitk_reduce_kahan`
(`splitk_reduce.comp -DKAHAN`) were removed. From then until 2026-12-22
`native_gemm_kq_fma.comp` accumulated directly into `acc[8][TNV]` with
`fma(...)`, and its split-K path has used plain `splitk_reduce` since (measured
then at RMS `1.000×` its `Order::SequentialFma { splits }` floor on RADV).
`nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
`nc_kq_fma_splitk_is_as_accurate_as_the_gemv` in `tests/nc_gemm_parity.rs` were
replaced by `kernel_precision::kq_fma_gemm_matches_its_emulation` (across Q4_0,
Q4_K, Q6_K, both tile widths `t64`/`t128`, direct including `k = 6912` and
split-K `2`/`4`/`8` slices, with exact dispatched grid width and `splitk_reduce`
asserted, plus a planted dropped-K-slice fault test; worst ratio `0.0263`, RMS
`1.000×` its `SequentialFma` floor on both `Vulkan0` RX 7900 XTX and `Vulkan1`
Raphael iGPU under RADV), and `splitk_reduce_builds_match_their_host_sums` was
updated to `splitk_reduce_matches_its_host_sum`. Under the S7 whole-model shadow
gate with `INFR_TUNE=gemm.kq_fma=true`, the float configurations that ran pass
on both GPUs (`gemma3-1b` `gpu-float-nocoopmat` prompt 1 prefill `kl_max`
`4.67e-4` vs bound `4.34e-3` on `Vulkan1`, `8.62e-5` vs `4.34e-3` on `Vulkan0`;
`qwen3-0.6b` passes both S7 shadow and today's `TABLE` on `Vulkan1`), while
`gemma3-1b`'s earlier `FloatNoCoopmat` `TABLE` row (against the unemulated CPU
reference) reopens on prompt 1 (`4.01e-3` on `Vulkan1`, `2.56e-3` on `Vulkan0`
vs `1.8e-3`) until S9 retires `TABLE`. The history below documents why the
removed workaround existed before
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md).

**The historical fix (removed in S10)** (`native_gemm_kq_fma.comp`): each
32-element K tile's products went into a partial with explicit FMAs, and the
partial was Kahan-added into the running sum once per tile, its compensation
carried as the next tile's starting partial, so the tile held two accumulator
sets rather than three; `precise` kept the compiler from folding the
compensation away; the last carry was added on the write. Its split-K pass was
`splitk_reduce_kahan`.

`precise` reaches further than the variable it is written on: glslang marks as
`NoContraction` every float operation whose result reaches a precise value, and
to find them it follows the writes to each variable that value reads, across
functions, through locals, globals and the shared arrays alike (`Ws`, which
`storeTile` fills, and the prefetch registers `loadRaw` writes). A function
parameter or return value stops it. The fix's first form declared the
compensation `precise` inline in `main`, and that marked the whole kernel, with
decorated operations in `storeTile` and `loadRaw` as well (seen in an
unoptimized build by the second reviewer), the dequantization (`dl * q - mm` and
the like) included, so the driver could no longer fuse those multiply-adds
either. Counted with `glslc -O` (the build's flags) and `spirv-dis`, Vulkan SDK
1.4.357.0, `NoContraction` decorations in the six builds of
`native_gemm_kq_fma.comp`:

| Build        | `main` (contributed) | first form | `kahanStep` |
| ------------ | -------------------- | ---------- | ----------- |
| Q4_0, BN=64  | 0                    | 84         | 24          |
| Q4_0, BN=128 | 0                    | 141        | 48          |
| Q4_K, BN=64  | 0                    | 89         | 24          |
| Q4_K, BN=128 | 0                    | 146        | 48          |
| Q6_K, BN=64  | 0                    | 123        | 24          |
| Q6_K, BN=128 | 0                    | 180        | 48          |

The historical shipped form moved the compensation into its own function,
`kahanStep`, whose parameter stopped the propagation: what was left was exactly
one `OpFAdd` and two `OpFSub` per accumulator (8 accumulators of `vec4` per
column group, one group at BN=64 and two at BN=128), so the products and the
dequantization were as free to contract as in the contributed tile. The
compensated reduce had 4: per plane, the carry subtracted from the plane's
value, the add into the total, and the two subtractions that recovered the new
carry. Under the AMD Windows driver the two forms gave the same `nc_gemm_parity`
figures to every printed digit on both GPUs (36 cases each), and gemma-3's
tolerance test with `INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1` the same KL,
top-k cosine and logit-deviation lines (216 of 216 on each GPU), so the Windows
figures for the fixed tile below stood for the shipped form on gemma-3; the
other models were not re-run on it, and nothing was re-run under RADV. The
bit-for-bit probes described in this section ran on the first form. Structurally
the Kahan form cost a second set of accumulator registers per thread and three
adds per 32 FMAs, plus three adds per plane in the reduce; the first form also
gave up any contraction of the dequantization. Its speed was not measured, in
either form, on any device before S10 removed it; S10's A/B against the second
form (below) put the plain tile 0.4% to 0.9% ahead in gemma-3-1b prefill on the
RX 7900 XTX, and cut the Q6_K and Q4_K tiles' device time 25% and 11% on the
Raphael iGPU (whose end-to-end figures were taken under load and are indicative
only).

**The A/B for removing `kahanStep` and `splitk_reduce_kahan`
([tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S10,
2026-12-11).** gemma-3-1b-it Q4_K_M with the tile forced
(`INFR_NO_I8DOT=1 INFR_NO_COOPMAT=1 INFR_TUNE=gemm.kq_fma=true`), `4f26f431`
(Kahan tile and `splitk_reduce_kahan`) against the S10 tree (plain tile and
`splitk_reduce`), RADV with Mesa 26.3.1, under `gatr perf`, the two builds
alternated:

| Device, runs                              | Cell           | Kahan (t/s) | Plain (t/s) | Change |
| ----------------------------------------- | -------------- | ----------- | ----------- | ------ |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp512          | 1468.2      | 1479.8      | +0.8%  |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp2048         | 1496.1      | 1501.5      | +0.4%  |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp512 @ d4096  | 1425.0      | 1434.4      | +0.7%  |
| `Vulkan0` RX 7900 XTX, 3 rounds × `-r 3`  | pp512 @ d16384 | 1338.7      | 1350.3      | +0.9%  |
| `Vulkan1` Raphael iGPU, 3 rounds × `-r 1` | pp512          | 23.53       | 23.73       | +0.9%  |
| `Vulkan1` Raphael iGPU, 2 rounds × `-r 1` | pp512 @ d4096  | 23.2        | 23.4        | +0.9%  |

The 1-minute load sat near 1.9 from desktop applications during the iGPU leg,
above the "below 1" rule, so the iGPU's end-to-end cells are indicative only
(within the spread of 2-3 rounds of `-r 1`); the speed claim rests on the RX
7900 XTX cells and on the iGPU's per-kernel device times below. Per-kernel
device time on the iGPU (`INFR_PROF_OPS=1`, one pp512 run of each build, not a
speed figure): `native_gemm_kq_fma_q6k_t128` 453.0 to 339.8 ms (−25%),
`native_gemm_kq_fma_q4k_t128` 440.1 to 392.4 ms (−11%), the split-K reduce 3.5
ms in both. The tiles are a small share of that iGPU run
([`kq-fma-gemm-default`](../../backlog/kq-fma-gemm-default.md)), so the
per-kernel gain shows as under 1% of pp512.

One behaviour had changed outside the finite range while Kahan was present: once
a 32-element partial or the running sum reached ±inf, the compensation was inf −
inf, so the Kahan tile and `splitk_reduce_kahan` wrote NaN where the plain sum
writes inf (restored when S10 removed Kahan). That was read from the arithmetic,
not run.

**Historical tests (replaced in S10)**
(`crates/infr-vulkan/tests/nc_gemm_parity.rs`): before
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S10,
`nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
`nc_kq_fma_splitk_is_as_accurate_as_the_gemv` required the tile's RMS error
against an f64 host reference to be no larger than the GEMV's on the same
weights and activations, for Q4_0, Q4_K and Q6_K, both tile widths, at
gemma-3-shaped and deeper `k` and at 2, 4 and 8 slices. The tile as contributed
failed both (`k` = 6912, Q4_0: 8.67e-6 against the GEMV's 3.48e-7 under RADV).
From 2026-11-27 until S10, each case was also held to the reference itself: the
tile's RMS error could not exceed `KQ_FMA_REL_BOUND_EPS` times `f32::EPSILON`
times the RMS of the f64 outputs, so the tests could not pass because the GEMV
got worse. `recorder::tests::splitk_reduce_builds_match_their_host_sums` held
the plain and compensated reduce builds each to a host emulation of its own sum,
bit for bit. In S10 those two parity tests were replaced by
`kernel_precision::kq_fma_gemm_matches_its_emulation`, and the reduce test
became `recorder::tests::matmul::splitk_reduce_matches_its_host_sum`. None of
these ran in the GPU gate before 2026-11-27: its filter did not select
`binary(nc_gemm_parity)` (it does now:
[Running it](../gpu-tolerance.md#running-it)).

**On the Ryzen integrated GPU under the AMD Windows driver, 2026-11-27**
(`INFR_DEV=Vulkan1`, "AMD Radeon(TM) Graphics", Windows 11, AMD proprietary
driver: `driverVersion` 2.0.353, `driverInfo` "25.10.42 (AMD proprietary shader
compiler)" on this GPU and "25.10.36 (LLPC)" on the RX 7900 XTX, read with
`vulkaninfo --summary` the same day; the figures above are RADV's, whose Mesa
version was not recorded for them; the RX 7900 XTX under the same driver gives
these figures too, see the end of this section). Both tests pass, every case,
with the two tile widths giving the same figures. Errors in units of
`f32::EPSILON` times the RMS of the f64 outputs; "tile / GEMV" is the ratio of
the two RMS errors, under 1 where the tile is closer:

| Cases                 | Tile, fixed  | GEMV         | Tile / GEMV  | Thinnest case, tile / GEMV                        |
| --------------------- | ------------ | ------------ | ------------ | ------------------------------------------------- |
| direct, 18            | 0.20 to 0.89 | 0.34 to 1.65 | 0.52 to 0.89 | Q6_K, `k` = 1024: 0.879 / 0.988 = 0.890           |
| split-K (2, 4, 8), 18 | 0.21 to 0.93 | 0.34 to 1.81 | 0.52 to 0.93 | Q6_K, `k` = 1024, 4 slices: 0.923 / 0.988 = 0.934 |

So the Kahan tile sat 11 % under the GEMV at its thinnest direct case and 6.6 %
under it at its thinnest split-K case on this driver. Its worst case against the
reference itself was 0.930 (Q6_K, `k` = 8192, 8 slices), under
`KQ_FMA_REL_BOUND_EPS` (retired in S10). That second bound had been an extra
requirement, not a relaxation of the first: a case failed when it crossed
either, preventing the tile from passing because the GEMV got worse with it (the
GEMV was not the same on the two drivers: Q4_0, `k` = 6912, 4.32e-7 here and
3.48e-7 under RADV).

`KQ_FMA_REL_BOUND_EPS` was 2 when the bound was added and was lowered to 1.2
before S10 retired it, with the fixed tile's worst case (0.930, the same on both
GPUs) 1.29 times under it. At 2 the carry-dropped tile below crossed the bound
on only 2 of its 18 direct cases; at 1.2 it crossed on 14, so on the direct path
the bound on its own caught most of a lost compensation. On the split-K path it
did not: none of the 8 carry-dropped cases above the GEMV was above the bound,
and the 2 cases above the bound were below the GEMV, so there the two
requirements caught different cases.

That historical 1.2 margin was measured on those tests' seeded inputs, one
driver release (2.0.353) and two GPUs whose shader compilers (LLPC on the RX
7900 XTX, AMD's proprietary compiler on the integrated GPU) agreed to the
printed digit; nothing was measured in those units under RADV or on Intel. Each
historical test was seen to fail on this device, with the kernel changed and
then restored. The first and third rows ran at the bound of 2 (with the first
form of the fix), and the bound columns there are its counts; the second row ran
at 1.2 on the shipped Kahan form:

| Kernel change                                         | Direct test                                              | Split-K test                                                             | Reduce's host-sum test             |
| ----------------------------------------------------- | -------------------------------------------------------- | ------------------------------------------------------------------------ | ---------------------------------- |
| the tile as contributed (one running sum)             | fails: 18 of 18 cases above the GEMV, 18 above the bound | fails: 18 of 18 above the GEMV, 10 above the bound                       | not run                            |
| partials of 32, compensation dropped (carry set to 0) | fails: 18 of 18 above the GEMV, 14 above the bound       | fails: 10 of 18: 8 above the GEMV, 2 others above the bound only         | not run                            |
| `splitk_reduce_kahan` with its compensation set to 0  | passes (the direct tile has no reduce)                   | fails: 4 of 18 above the GEMV, none above the bound (its worst is 1.013) | fails: 1523 of 4096 outputs differ |

The tile as contributed measures 3.9 to 12.3 in the same units on the direct
cases (Q4_0, `k` = 6912: 8.67e-6, RADV's figure to the digit) and 1.07 to 4.83
on the split-K ones, so the bound alone fails it on every direct case, and on 10
of the 18 split-K cases at 2 or 16 of them at 1.2 (counted from those printed
figures, not run at 1.2); the rest it fails through the GEMV comparison.

A throwaway probe (deleted, like the RADV one) compared the fixed tile's output,
in its first form (`precise` over the whole kernel), on this driver with a host
emulation of its sum (`f32::mul_add` partials of 32 over `dequant_block`'s
weights, Kahan-added, and the compensated plane sum for split-K), on the tests'
synthetic weights: bit-identical on all 30 cases (three formats, both widths;
`k` = 6912 and 1024 direct, 1024 at 2 and 4 slices, 8192 at 8), every output of
each. With each of the three changes above applied the same probe reported
differing outputs (under the reduce change only on the split-K cases at 4 and 8
slices), so it could have failed. So this driver fuses the tile's `fma()` and,
with contraction forbidden, decodes these weights as the host does. The probe
did not run on the shipped form, nor on the RX 7900 XTX (whose `nc_gemm_parity`
figures match to every printed digit). That is two AMD drivers on one GPU
family; no other vendor's driver was run.

**Model figures, before and after.** The gate with `INFR_NO_COOPMAT=1`, worst KL
/ largest per-phase mean KL of the `gpu-float` run over each model's prompts and
phases (FloatNoCoopmat matches it on gemma-3; the `-ub32` and `-static` runs are
left out), both GPUs under RADV on Linux (Mesa version not recorded),
2026-11-26:

| Device      | Model         | per-row GEMV    | tile as contributed | tile, fixed     |
| ----------- | ------------- | --------------- | ------------------- | --------------- |
| RX 7900 XTX | gemma-3-1b    | 7.1e-4 / 3.5e-5 | 1.7e-3 / 7.9e-5     | 1.5e-4 / 7.4e-6 |
| RX 7900 XTX | Qwen3-0.6B    | 1.3e-5 / 1.2e-6 | 1.0e-5 / 1.2e-6     | 1.4e-5 / 1.3e-6 |
| RX 7900 XTX | Qwen3.5-0.8B  | 3.6e-7 / 3.6e-8 | 4.7e-7 / 3.9e-8     | 3.9e-7 / 3.7e-8 |
| RX 7900 XTX | LFM3 Q4       | 2.4e-6 / 1.3e-6 | 1.3e-6 / 3.6e-7     | 2.6e-6 / 1.5e-6 |
| RX 7900 XTX | ERNIE-0.3B Q4 | 2.2e-5 / 1.8e-6 | 1.5e-5 / 1.9e-6     | 1.5e-5 / 1.8e-6 |
| Ryzen iGPU  | gemma-3-1b    | 7.1e-4 / 3.5e-5 | 2.7e-3 / 1.2e-4     | 3.4e-4 / 1.6e-5 |
| Ryzen iGPU  | Qwen3-0.6B    | 1.1e-5 / 1.1e-6 | 1.1e-5 / 1.4e-6     | 1.7e-5 / 1.9e-6 |
| Ryzen iGPU  | Qwen3.5-0.8B  | 3.8e-7 / 3.9e-8 | 3.6e-7 / 3.6e-8     | 4.1e-7 / 3.3e-8 |
| Ryzen iGPU  | LFM3 Q4       | 2.4e-6 / 1.3e-6 | 2.0e-6 / 3.2e-7     | 2.4e-6 / 1.4e-6 |
| Ryzen iGPU  | ERNIE-0.3B Q4 | 2.2e-5 / 1.9e-6 | 1.6e-5 / 2.1e-6     | 2.1e-5 / 1.9e-6 |

Under RADV, the Kahan form passed gemma-3's FloatNoCoopmat row (1.8e-3) with
margin on both GPUs and sat closer than the GEMV; under the AMD Windows driver
it passed on both but sat closer than the GEMV only on the integrated GPU (next
table). On the other models every figure moves at the 1e-8 to 1e-5 level, in
either direction from phase to phase, far inside their rows; there the
per-Linear table above, not the gate, says which kernel is closer. LFM3 Q4's
worst is one first-token position (prompt 1) that the GEMV puts at the same
2.4e-6. With the parameter on, gemma-3's Int8 row still fails as described in
"Mixing f32 and int8 prefill Linears", and further out than before (0.74 to 1.19
on the RX 7900 XTX, 0.67 to 1.22 on the integrated GPU), so the parameter stays
off by default where the int8 dot is accelerated.

**The same figures under the AMD Windows driver, 2026-11-27** (Windows 11,
reference cache on; `Vulkan0` the RX 7900 XTX, `Vulkan1` the Ryzen integrated
GPU, "AMD Radeon(TM) Graphics"; AMD proprietary driver 2.0.353, the `driverInfo`
of each GPU as given above; the table above is RADV's, on Linux). Every
`gpu_seam_tolerance_*` test, on each device. The GEMV column is the gate with
`gemm.kq_fma` at its default (on the RX 7900 XTX with `INFR_NO_COOPMAT=1`, so
that the float runs take the GEMV rather than the cooperative-matrix GEMM), the
fixed column `INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1`. The integrated GPU
has no cooperative-matrix tier under this driver (gemma-3's Float and
FloatNoCoopmat runs give the same figures in every run there, and the whole gate
with the parameter on and `INFR_NO_COOPMAT` unset fails and passes the same
tests with the same failure text), so its default run is the comparison. The
middle column is two runs of gemma-3 alone: on the integrated GPU with the
tile's shader put back to the contributed one, and on the RX 7900 XTX from
`main` at `2813f6e4` (which has the contributed tile) with
`INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1`:

| Device      | Model         | per-row GEMV    | tile as contributed | tile, fixed     |
| ----------- | ------------- | --------------- | ------------------- | --------------- |
| RX 7900 XTX | gemma-3-1b    | 3.0e-4 / 1.4e-5 | 1.7e-3 / 7.8e-5     | 4.8e-4 / 2.3e-5 |
| RX 7900 XTX | Qwen3-0.6B    | 9.8e-6 / 8.3e-7 | not run             | 1.9e-5 / 2.0e-6 |
| RX 7900 XTX | Qwen3.5-0.8B  | 4.4e-7 / 4.4e-8 | not run             | 4.6e-7 / 3.8e-8 |
| RX 7900 XTX | LFM3 Q4       | 2.4e-6 / 1.4e-6 | not run             | 2.4e-6 / 1.4e-6 |
| RX 7900 XTX | ERNIE-0.3B Q4 | 1.4e-5 / 1.7e-6 | not run             | 1.2e-5 / 1.9e-6 |
| Ryzen iGPU  | gemma-3-1b    | 1.6e-3 / 7.7e-5 | 2.6e-3 / 1.2e-4     | 7.8e-4 / 3.7e-5 |
| Ryzen iGPU  | Qwen3-0.6B    | 1.2e-5 / 1.1e-6 | not run             | 1.2e-5 / 1.8e-6 |
| Ryzen iGPU  | Qwen3.5-0.8B  | 4.4e-7 / 3.5e-8 | not run             | 4.6e-7 / 3.8e-8 |
| Ryzen iGPU  | LFM3 Q4       | 2.6e-6 / 1.4e-6 | not run             | 2.4e-6 / 1.4e-6 |
| Ryzen iGPU  | ERNIE-0.3B Q4 | 1.9e-5 / 2.2e-6 | not run             | 1.9e-5 / 2.0e-6 |

These do not repeat RADV's picture. On the integrated GPU the order is RADV's at
about twice its values for the GEMV and the fixed tile, while the tile as
contributed is where RADV put it (2.58e-3 here, 2.65e-3 there) and fails the
FloatNoCoopmat row, the fixed tile passes at 7.8e-4 (RADV: 3.4e-4), closer than
the GEMV, and the GEMV itself is at 1.6e-3 (RADV: 7.1e-4), 0.2e-3 inside the
row's 1.8e-3. On the RX 7900 XTX the tile as contributed is where RADV put it
too (1.67e-3 here, 1.74e-3 there), just inside the row, and the fix takes it to
4.8e-4; but the GEMV measures 3.0e-4, so there the fixed tile is further from
the reference than the GEMV on gemma-3, where RADV has it at 1.5e-4 against
7.1e-4. Both are well inside the row. All of gemma-3's figures are at prompt 1,
prefill, position 13. (The contributed run on the RX 7900 XTX failed only its
Int8 rows, worst prefill KL 1.13 at position 13 of prompt 1, the parameter's
known failure; its greedy checks passed.) Per op, on the same card and driver,
the fixed tile is closer than the GEMV on every case of the `nc_gemm_parity`
accuracy tests (next paragraph), so the gate's distance and the per-op error
disagree about the order on that device; which other kernel accounts for it was
not looked into, and "closer than the GEMV" is a statement about RADV and about
this integrated GPU, not about the tile everywhere.

The `nc_gemm_parity` accuracy tests on the RX 7900 XTX under this driver give
the integrated GPU's figures above: the tile's errors are the same to every
printed digit in all 36 cases, and the GEMV's differ in the third digit (Q4_0,
`k` = 6912: 4.31e-7 against 4.32e-7), so the ranges are the same on both and the
thinnest margins nearly so (direct 11 % on each; split-K 6.6 % on the integrated
GPU and 6.7 % on the RX 7900 XTX, whose GEMV gives 0.989 there against 0.988).
The split-K, reduce and `kq_fma` tests of the `infr-vulkan` lib pass on both.

What passed and what did not, under this driver, of the 14 `gpu_seam_tolerance`
tests:

| Run                                            | RX 7900 XTX                                               | Ryzen iGPU                                    |
| ---------------------------------------------- | --------------------------------------------------------- | --------------------------------------------- |
| defaults                                       | 13 pass; the routed-expert one fails                      | 13 pass; gemma-3 fails its float greedy check |
| `INFR_NO_COOPMAT=1`                            | 13 of 13 (routed-expert one not run)                      | not run (no tier to mask)                     |
| `INFR_TUNE=gemm.kq_fma=true`                   | 13 pass; the routed-expert one fails                      | 13 pass; gemma-3 fails                        |
| `INFR_TUNE=gemm.kq_fma=true INFR_NO_COOPMAT=1` | 12 of 13 (routed-expert one not run): gemma-3's Int8 rows | 12 of 13 (routed-expert one not run): gemma-3 |

With the parameter on and no cooperative-matrix tier, gemma-3's Int8 rows fail
on both devices as on RADV (worst prefill KL 1.30 at position 13 of prompt 1 on
each, over 0.52), which is why the default stays off where the int8 dot is
accelerated; with the tier present on the RX 7900 XTX the Int8 runs do not take
the tile and the test passes. On the integrated GPU gemma-3 also fails the
greedy check of its `gpu-float` run in every run, the default one included, and
`main` fails that identically without this change (since fixed: on 2026-12-08
the default float greedy check passes there, 105 of 105, on 5d61ac4a and on
f9e1a0d3; the commit that fixed it was not identified); with the parameter on
the `gpu` run's greedy check fails too (not re-run since). The routed-expert
test (`gpu_seam_tolerance_moe_decode_float_reaches_moe_models_only`) fails on
the RX 7900 XTX at the defaults, on `main` the same way, and with the parameter
on the same way again
([`ernie-moe-float-bits`](../../backlog/ernie-moe-float-bits.md)); it passes on
the integrated GPU, with the parameter on too. No teacher-forced float row fails
in any run with the fixed tile, on either device.

**Not verified:** the tile as contributed on any model but gemma-3 under the
Windows driver; the routed-expert test with the parameter on and
`INFR_COOPMAT=0`, and with `INFR_COOPMAT=0` alone; a model of 3B or more with
the parameter on (the gate has none that takes the tile); another vendor's
driver; and speed, on any device: no figure exists for the fixed tile, and a
quiet-window A/B is owed before the parameter is recommended for speed.

## gemma-3 on the float lineup

Recorded 2027-01-02, `52f1da56e`: `gpu_seam_tolerance_gemma3` with
`INFR_TUNE=linear.lineup=float INFR_COOPMAT=0`, once as it is and once with
`INFR_FORCE_WAVE64=1`, on an RX 9060 XT and on the Raphael iGPU of a Ryzen 5
7600, RADV, Mesa 26.3.1. All 96 comparisons (a configuration on a prompt) pass
and none is unexpected. Both Raphael runs still ended red, only for the stale
entry `gemma3-1b-gpu-int8-prefill-top1-rdna2`, on a run that dispatched no int8
kernel (the gate has since counted such an entry as not exercised).

Prompt 2's prefill at position 115 is the one place over a bound: its KL is
above the row's 6.39e-5 and passes by the order floor, which lifts the limit to
1.07e-4 (set by `Pairwise/LaneTree64`). The bound is unchanged.

| Run             | Comparisons over the bound | KL      |
| --------------- | -------------------------- | ------- |
| RX 9060 XT      | 3                          | 9.23e-5 |
| RX 9060 XT, w64 | 0                          |         |
| Raphael         | 3                          | 9.80e-5 |
| Raphael, w64    | 5                          | 1.01e-4 |

Every other KL figure is inside its bound. The largest shares of a bound among
them:

| Phase   | Worst KL | Mean KL |
| ------- | -------- | ------- |
| First   | 0.17     | 0.70    |
| Prefill | 0.66     | 0.39    |
| Decode  | 0.37     | 0.15    |

Top-1 agrees at every scored position. With `INFR_COOPMAT=0` the `nocoopmat`
configurations run the same as the float ones, and the ub32 configurations
differ only on prompt 2, so each run holds five different results rather than 24
(compared to three digits).

## Placement and the prefill chunk

Recorded 2026-11-26, when a streamed, spilled session on the RX 7900 XTX decoded
other tokens than a resident one; it is not a defect:

**What was seen.** SmolLM3-3B Q4_K_M on the RX 7900 XTX (`INFR_DEV=Vulkan0`),
`infr run --temp 0` with two chat turns piped on stdin, resident against
`INFR_VRAM_LIMIT=4g INFR_KV_OVERFLOW=1 --ctx 32768` (weights streamed, 70 to 72
of the 72 KV buffers in system RAM): the replies differ in places. A first
reading said the first turn was identical and the second differed; that was the
one prompt. Four other conversations all diverged within the FIRST reply (at
reply tokens 33 to 95), so nothing is specific to the second turn, the prefix
reuse or the re-prefill at an offset.

**The one factor.** Each variable alone, with every decode row's logits dumped
and compared bit for bit against the resident default (both turns):

| run                                                      | logits vs resident        |
| -------------------------------------------------------- | ------------------------- |
| `--ctx 32768`, resident                                  | bit-identical             |
| KV spilled (`INFR_KV_OVERFLOW_VRAM_MB=64`), weights res. | bit-identical             |
| weights streamed (`INFR_CACHE=1g`), KV resident, 1024    | bit-identical             |
| `INFR_UBATCH=128`, everything resident                   | differs from turn one on  |
| streamed + spilled (the reported placement)              | = `INFR_UBATCH=128`, bits |

The streamed placement settles on a 128-row prefill chunk (`vulkan_moe_binder`'s
sweep down `seam::ubatch_candidates` / `DENSE_UBATCH_LADDER`; the log says
`chunk=128`), where resident keeps 1024. With 1024 a 256-token chat prompt is
one chunk; with 128 it is three, and the later chunks attend to cached rows
through the split-KV attention (`attn_partial_bda` + `attn_combine`,
`attn_flash_warp` + `attn_flash_combine`) instead of `attn_kv_bda`, and run
their GEMMs at another `m`. Reduction order differs, so the KV rows the prompt
writes differ in the last bits, and every later row (turn two included) reads
them. Streaming and the spill themselves change nothing: same chunk, same bits,
which is what `spilled_kv_gives_the_logits_of_a_resident_one` claims, here
confirmed on a 3B model across two chat turns.

**Against the CPU reference** (`SeamModel::forced_logits` with
`ForcedOn::CpuReference`, prefill head on every row, along the conversation's
own tokens up to the flip): both placements are equally close. Per-row KL from
the reference, means over the reply up to the flip, resident / chunk 128:
2.44e-4 / 2.45e-4, 1.49e-4 / 2.10e-4, 3.06e-4 / 2.79e-4; max abs logit
difference about 0.4 on both. Resident and chunk 128 differ from each other by
max abs 0.3 to 0.5 and KL 3e-4 to 1.5e-3 at the flip. Every flip is a near tie
in the reference: top-2 margins 0.065, 0.059 and 0.0023 logits. Which placement
picked the reference's token there varies (chunk 128 on two, resident on one).

**Why it is not a defect.** GPU kernels are not chunk-height invariant by design
(only the CPU backend is, `internals/math.md`), and the chunked prefill is
already held to the reference by the tolerance gate's `SMALL_UBATCH` runs.
Neither placement is further from the reference than the other. If greedy output
that does not depend on the chunk height is ever wanted, that is a feature
(chunk-invariant GPU prefill), not a fix to the streaming or spill paths.

**Not verified:** other models and devices, and prompts of more than a few
hundred tokens (more chunks). Streamed weights with a resident cache at chunk
128 was not run on its own: every memory limit small enough to stream refused a
resident cache on that desktop, so streaming was forced with `INFR_CACHE=1g` at
the default chunk.

## MoE routing, int8 against float

Measured 2026-11-25
([`tolerance-gate-blind-spots`](../../backlog/tolerance-gate-blind-spots.md),
[`spilled-kv-prefill-chunk`](../../backlog/spilled-kv-prefill-chunk.md) item 2
at `3c15a6ad`): on ERNIE-4.5-21B-A3B the shipped int8 runs select other experts
than the CPU reference at margins up to twice a uniform share, the int8-free
ones at margins a thousand times smaller. The question was whether routing on
float activations, with everything else as shipped, closes that gap.

**The router already runs on float activations; nothing int8 touches it.** Read
in the code:

- **The router's GEMV is never an int8 kernel on Vulkan.** Every site that
  dispatches it (`moe_route` in the Vulkan adapter's `adapter/lower/moe.rs`, the
  batched and the small-m branches of `moe_ffn` in `adapter/lower/moe/`
  (`batched.rs`, `small_m.rs`), and `execute_paged_moe` in
  `adapter/paged_moe.rs`) chooses by the router weight's dtype between
  `Recorder::linear_native` (the SG, RM and plain dequantizing GEMVs, on f32
  activations), `linear_f32` and `linear` (f16 weight). None of them goes
  through `quant_q8` or an int8 tier (`quant_linear`'s), whatever the router's
  dtype.
- **Both models ship the router as F32** (`ffn_gate_inp.weight`: `[2560, 64]` on
  ERNIE, `[2048, 128]` on Qwen3-30B-A3B, read off the files' headers).
  llama.cpp's quantizer leaves that tensor in whatever type it had
  (`llama-quant.cpp`: "do not quantize expert gating tensors"); it does not make
  it F32. The F32 router takes `native_gemv_f32_v4` for a decode row and
  `native_gemv_f32_mrow8_v4` (`native_gemv_f32_mrow4_v4` up to four rows) for a
  prefill chunk, in the shipped and the Float configurations alike: the kernel
  lists `INFR_TOL_ROWS=1` prints have the same router kernels in both
  (`native_gemv_f32_mo` takes the decode row where `gemv.kq_fma` is on). The
  dtype is not why it is float: a quantized router would take `linear_native`,
  float activations too. Kernel lists were read for both models: ERNIE on both
  GPUs, Qwen3-30B-A3B on the integrated GPU (the second round's runs, below).
- **Its input is the float hidden state.** `router_x` is `hn`, the f32 RMSNorm
  output of the residual stream the routed experts read too (the MoE arm of
  `crates/infr-llama/src/seam/runner/ffn.rs`). The experts quantize their own
  copy of it afterwards (`quant_q8_gather`, the batched prefill path); the
  router reads it before that. So "the router on the pre-quantization hidden
  state" is what ships as well.
- **The CPU production path routes in float on these files too.**
  `infr_cpu::moe::router_logits` takes its activation form from
  `expert_acts_kind`: an F32 router is `ActsKind::Raw`, f32 activations. A Q4_K,
  Q5_K, Q6_K or Q8_0 router would route on int8 activations there
  (`ActsKind::Super`; a Q5_0 one, or a Q8_0 one whose width is not a multiple of
  256, on `ActsKind::Blk32`) and on float ones on Vulkan: read in the code, not
  run, since neither file has one.

So the candidate change, the router's GEMV on a float-activation kernel with
everything else int8, is the shipped behaviour, and a switch for it would select
no other kernel on either model; none was built. The int8 error reaches the
routers through the hidden state, from the int8 kernels upstream of them. Which
ones those are differs by device (the kernel lists of the shipped against the
Float runs, ERNIE):

- **RX 7900 XTX**: the dense decode GEMVs (`native_mmv_mrow_q4k_*`,
  `native_mmv_mrow_q6k_*`: the attention projections, the shared expert, ERNIE's
  dense first layer; prefill chunks up to 16 rows take them too) and the routed
  experts' batched prefill GEMM (`native_gemm_mmq_q4k_xp32w`,
  `native_gemm_mmq_q6k_xp32w` on `quant_q8_gather`). Taller dense prefill chunks
  take the f16 cooperative-matrix GEMMs (`native_gemm_warp_*`) in both classes,
  and the routed experts' decode GEMVs (`native_idm_q4k`, `native_idm_q6k_sg2`)
  are float in both.
- **The integrated GPU**: the same, plus the dense prefill GEMM
  (`native_gemm_mmq_q4k_streamed`, `native_gemm_mmq_q5k`,
  `native_gemm_mmq_q6k_streamed`). `nc_gemm_choice` gives it the int8 `mmq` tile
  whenever `i8_dot` is on and `gemm.mmq` is on; with `gemm.mmq_fallback` off it
  returns no tile and the dense prefill takes the float GEMVs
  (`linear_native_routed_at`).

**The configurations measured** (`measure_gpu_tolerance`; the last four are
`DIAGNOSIS_CONFIGS` in `crates/infr-llama/tests/support/forced.rs`, scored by no
gate, all at the 32-row prefill chunk so every chunk fits the small-batch MoE
path, and all with the packed int8 dot set on over a table row):

- `gpu`, `gpu-ub32`: shipped, int8 (the router float, as above).
- `gpu-float`, `gpu-float-ub32`: every int8 kernel off (the Float class).
- `gpu-ub32-moe-float`: the routed experts on their float per-row GEMVs at every
  row (`moe.small_m` at the chunk height, `moe.int8_experts` off), every dense
  `Linear` on int8.
- `gpu-ub32-dense-float`: the dense `Linear`s off the int8 kernels their own
  switches name, `i8_dot` on, so the routed experts keep the int8 batched GEMM
  (and the integrated GPU its int8 dense prefill GEMM).
- `gpu-ub32-both-float`: both of those. On the RX 7900 XTX that runs no int8
  kernel and measures what `gpu-float-ub32` does, figure for figure; on the
  integrated GPU it leaves the dense prefill GEMM on int8 alone.
- `gpu-ub32-both-float-nofallback`: `gpu-ub32-both-float` with
  `gemm.mmq_fallback` off, so the integrated GPU's dense prefill takes the float
  GEMVs; `i8_dot` stays on. Run on the integrated GPU only (a second round the
  same day): its kernel list is the Float run's, kernel for kernel, on both
  models, and no int8 kernel is built.

That a configuration runs the kernels it names was read off its kernel list
(`INFR_TOL_ROWS=1`: ERNIE, one prompt, each device; the second round, both
models, the integrated GPU), not asserted by a test.

**Measured 2026-11-25**, Linux 7.3.5-arch1-1, Mesa RADV 26.3.1, headless, both
GPUs of the Linux machine (`Vulkan0` RX 7900 XTX, `Vulkan1` the integrated GPU),
native lanes, tuning rows on, no knob but `INFR_DEV` and the harness's own; the
gate's three prompts and `N_DECODE` forced decode steps, every logit row scored
(326 positions on ERNIE, 319 on Qwen3-30B-A3B) and every router of every fed
position compared (8802 selections on ERNIE's 27 routed layers, 15312 on
Qwen3-30B-A3B's 48). A uniform share is 1.6e-2 of selection probability among
ERNIE's 64 experts and 7.8e-3 among Qwen3-30B-A3B's 128.

- **Forced**: tokens and expert selections the reference's
  (`Op::MoeFfn::expert_ids`); "differ" counts the run's own routers
  (`Op::MoeRoute`) selecting another set, with the widest reference margin among
  them, and the KL is the arithmetic alone: worst and mean from position 2 on,
  then the worst of the first two positions.
- **Unforced** (`INFR_TOL_OWN_ROUTING=1`): the run follows its own routers, as a
  user's does, still on the reference's tokens; its KL and top-1 agreement
  (argmax equal to the reference's, over every position, no near-tie exclusion)
  are what that routing costs on top.
- **CPU production** is scored the same way on the same rows (`cpuprod`), forced
  and unforced; it runs on the CPU, so its row is the same in both device
  tables.

Commands (one GPU process at a time; `INFR_DEV=Vulkan1` for the second device,
`INFR_TOL_MODELS=qwen3-30b-moe` for the second model, and
`INFR_TOL_OWN_ROUTING=1` for the unforced half):

```text
INFR_DEV=Vulkan0 INFR_TOL_MODELS=ernie-21b-moe \
  INFR_TOL_ONLY=gpu,gpu-ub32,gpu-float,gpu-float-ub32,gpu-ub32-moe-float,gpu-ub32-dense-float,gpu-ub32-both-float \
  cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all \
  --no-capture -E 'test(measure_gpu_tolerance)'
```

The second round (`Vulkan1`, both models, forced and unforced) ran
`INFR_TOL_ONLY=gpu-ub32,gpu-float-ub32,gpu-ub32-both-float,gpu-ub32-both-float-nofallback`
with `INFR_TOL_ROWS=1`; the three configurations it shares with the first round
measured the same figures in both.

Each cell sums the three prompts (selections) or takes their worst (widest
margin, worst KL); the mean is over every position from 2 on.

ERNIE-4.5-21B-A3B, `Vulkan0` (8802 selections):

| Configuration            | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ------------------------ | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production           | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (int8)             | 242 (1.7e-3)            | 3.6e-3 / 1.4e-4         | 1.2e-3     | 417 (6.5e-3)              | 1.4e-2 / 6.5e-4           | 324/326        |
| `gpu-ub32` (int8)        | 247 (1.7e-3)            | 3.6e-3 / 1.3e-4         | 1.1e-3     | 429 (6.5e-3)              | 1.4e-2 / 6.2e-4           | 322/326        |
| `gpu-float` (Float)      | 12 (1.5e-5)             | 4.6e-6 / 5.1e-7         | 1.1e-6     | 56 (3.2e-3)               | 6.8e-3 / 7.8e-5           | 324/326        |
| `gpu-float-ub32` (Float) | 18 (2.7e-5)             | 6.1e-6 / 5.9e-7         | 1.1e-6     | 61 (4.6e-3)               | 6.8e-3 / 7.5e-5           | 326/326        |
| `gpu-ub32-moe-float`     | 88 (1.7e-3)             | 9.9e-4 / 3.2e-5         | 2.0e-6     | 193 (9.1e-3)              | 6.7e-3 / 1.7e-4           | 326/326        |
| `gpu-ub32-dense-float`   | 192 (7.2e-4)            | 3.6e-3 / 1.0e-4         | 1.1e-3     | 353 (4.6e-3)              | 1.5e-2 / 6.3e-4           | 323/326        |
| `gpu-ub32-both-float`    | 18 (2.7e-5)             | 6.1e-6 / 5.9e-7         | 1.1e-6     | 61 (4.6e-3)               | 6.8e-3 / 7.5e-5           | 326/326        |

ERNIE-4.5-21B-A3B, `Vulkan1` (8802 selections):

| Configuration                    | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| -------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                   | 1003 (1.5e-2)           | 3.3e-2 / 2.1e-3         | 1.1e-2     | 1300 (1.6e-1)             | 1.1e-1 / 4.1e-3           | 315/326        |
| `gpu` (int8)                     | 425 (3.2e-2)            | 1.3e-2 / 4.3e-4         | 1.7e-3     | 674 (5.2e-2)              | 3.1e-2 / 1.2e-3           | 322/326        |
| `gpu-ub32` (int8)                | 434 (1.3e-2)            | 1.3e-2 / 4.6e-4         | 1.7e-3     | 680 (2.1e-2)              | 3.1e-2 / 1.3e-3           | 322/326        |
| `gpu-float` (Float)              | 8 (5.7e-6)              | 3.8e-6 / 1.6e-7         | 1.5e-7     | 49 (1.5e-3)               | 2.7e-3 / 3.4e-5           | 324/326        |
| `gpu-float-ub32` (Float)         | 13 (1.1e-5)             | 3.8e-6 / 1.7e-7         | 1.5e-7     | 57 (3.2e-3)               | 2.7e-3 / 3.7e-5           | 324/326        |
| `gpu-ub32-moe-float`             | 375 (3.2e-2)            | 4.3e-3 / 3.7e-4         | 1.6e-3     | 679 (1.4e-1)              | 1.6e-2 / 1.2e-3           | 324/326        |
| `gpu-ub32-dense-float`           | 413 (1.3e-2)            | 1.3e-2 / 4.4e-4         | 1.7e-3     | 699 (2.1e-2)              | 3.1e-2 / 1.4e-3           | 322/326        |
| `gpu-ub32-both-float`            | 353 (3.2e-2)            | 4.3e-3 / 3.5e-4         | 1.6e-3     | 669 (1.4e-1)              | 1.0e-2 / 1.2e-3           | 325/326        |
| `gpu-ub32-both-float-nofallback` | 13 (1.1e-5)             | 3.8e-6 / 1.7e-7         | 1.5e-7     | 57 (3.2e-3)               | 2.7e-3 / 3.7e-5           | 324/326        |

Qwen3-30B-A3B, `Vulkan0` (15312 selections):

| Configuration            | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| ------------------------ | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production           | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (int8)             | 339 (6.0e-4)            | 2.2e-3 / 1.8e-4         | 3.8e-2     | 974 (1.7e-2)              | 1.4e-2 / 9.1e-4           | 318/319        |
| `gpu-ub32` (int8)        | 344 (5.8e-3)            | 2.0e-3 / 1.8e-4         | 3.8e-2     | 1135 (4.1e-2)             | 2.1e-2 / 1.1e-3           | 312/319        |
| `gpu-float` (Float)      | 23 (3.4e-4)             | 5.8e-6 / 4.4e-7         | 1.2e-5     | 377 (2.2e-2)              | 8.7e-3 / 2.6e-4           | 319/319        |
| `gpu-float-ub32` (Float) | 20 (3.4e-4)             | 5.8e-6 / 4.5e-7         | 1.2e-5     | 304 (2.2e-2)              | 1.7e-2 / 2.3e-4           | 319/319        |
| `gpu-ub32-moe-float`     | 124 (6.0e-4)            | 1.7e-3 / 8.4e-5         | 1.8e-5     | 549 (2.2e-2)              | 1.7e-2 / 4.5e-4           | 319/319        |
| `gpu-ub32-dense-float`   | 280 (5.8e-3)            | 2.0e-3 / 9.6e-5         | 3.8e-2     | 1132 (4.1e-2)             | 2.1e-2 / 1.1e-3           | 313/319        |
| `gpu-ub32-both-float`    | 20 (3.4e-4)             | 5.8e-6 / 4.5e-7         | 1.2e-5     | 304 (2.2e-2)              | 1.7e-2 / 2.3e-4           | 319/319        |

Qwen3-30B-A3B, `Vulkan1` (15312 selections):

| Configuration                    | Forced: differ (widest) | Forced KL, worst / mean | First rows | Unforced: differ (widest) | Unforced KL, worst / mean | Unforced top-1 |
| -------------------------------- | ----------------------- | ----------------------- | ---------- | ------------------------- | ------------------------- | -------------- |
| CPU production                   | 1135 (1.8e-2)           | 5.2e-2 / 2.9e-3         | 1.1e-2     | 1957 (4.7e-2)             | 1.0e-1 / 4.7e-3           | 307/319        |
| `gpu` (int8)                     | 564 (1.7e-2)            | 3.3e-3 / 4.4e-4         | 3.8e-2     | 1341 (4.1e-2)             | 2.2e-2 / 1.6e-3           | 313/319        |
| `gpu-ub32` (int8)                | 574 (1.7e-2)            | 3.4e-3 / 4.1e-4         | 3.9e-2     | 1447 (2.2e-2)             | 1.6e-2 / 1.6e-3           | 313/319        |
| `gpu-float` (Float)              | 11 (2.4e-5)             | 2.9e-6 / 1.5e-7         | 6.7e-8     | 317 (2.2e-2)              | 5.0e-2 / 3.9e-4           | 319/319        |
| `gpu-float-ub32` (Float)         | 14 (2.4e-5)             | 4.0e-6 / 1.5e-7         | 6.7e-8     | 315 (2.2e-2)              | 5.0e-2 / 4.4e-4           | 319/319        |
| `gpu-ub32-moe-float`             | 434 (1.4e-2)            | 4.7e-3 / 3.5e-4         | 1.2e-3     | 1248 (3.7e-2)             | 1.6e-2 / 1.3e-3           | 315/319        |
| `gpu-ub32-dense-float`           | 534 (5.8e-3)            | 3.4e-3 / 3.3e-4         | 3.9e-2     | 1407 (2.2e-2)             | 1.6e-2 / 1.5e-3           | 315/319        |
| `gpu-ub32-both-float`            | 389 (1.6e-3)            | 4.7e-3 / 2.7e-4         | 1.0e-3     | 1200 (3.4e-2)             | 1.4e-2 / 1.2e-3           | 316/319        |
| `gpu-ub32-both-float-nofallback` | 14 (2.4e-5)             | 4.0e-6 / 1.5e-7         | 6.7e-8     | 315 (2.2e-2)              | 5.0e-2 / 4.4e-4           | 319/319        |

What the numbers say:

- **Routing on float activations is already what ships, so it closes nothing.**
  The gap between the shipped and the Float runs is the hidden state the router
  is given. Forced along the reference's routing, Float runs select differently
  at 8 to 23 selections, at margins up to 2.7e-5 (ERNIE) and 3.4e-4
  (Qwen3-30B-A3B, `Vulkan0`); shipped runs at 242 to 574, at margins up to
  3.2e-2 (ERNIE, `Vulkan1`), twice a uniform share.
- **Which upstream kernels matter depends on the device.** On the RX 7900 XTX
  the routed experts' int8 batched prefill GEMM is the larger share (ERNIE 247
  differing selections to 88 without it, Qwen3-30B-A3B 344 to 124) and the dense
  decode GEMVs the rest (to 192 and 280 without them); without both the run is
  the Float run. On the integrated GPU the dense prefill GEMM (the int8 `mmq`
  tile `nc_gemm_choice` picks while `i8_dot` is on) carries most of it: with the
  other two float, 353 and 389 selections still differ (434 and 574 shipped),
  and with that GEMM off as well (`gpu-ub32-both-float-nofallback`) 13 and 14
  do, the Float run's figures in every column of both tables. The decomposition
  is closed on both devices: those three families are the whole int8 gap. No
  single family is "the router input"; a fix would be per family and per device.
- **Qwen3-30B-A3B's first rows are mostly the routed experts' int8 GEMM.**
  Shipped (`gpu-ub32`), the first two positions measure 3.8e-2 on the RX 7900
  XTX and 3.9e-2 on the integrated GPU (position 0 worst on every prompt, both
  GPUs), three times the CPU production's 1.1e-2; with the routed experts float
  (`gpu-ub32-moe-float`), 1.8e-5 and 1.2e-3. Two candidate causes, neither
  tried: the massive-activation case `docs/internals/cpu-activations.md` fixed
  on the CPU with the outlier split, here in the GPU's `quant_q8` (one scale per
  32 activations, `amax/127`, no split); and `quant_q8.comp` storing each
  block's scale (`dact`) as f16, and in the build measured its sum (`sact`) too,
  which is an integer today.
- **Unforced, a router near tie goes either way even on the Float path**, and
  every later router and row inherits it: Float runs select differently at 49 to
  377 selections and score a worst KL of 2.7e-3 to 5.0e-2 (Qwen3-30B-A3B on
  `Vulkan1`: 5.0e-2 Float against 2.2e-2 shipped). That worst row is prompt 2's
  prefill row at position 163 (`gpu-float`); there the run's routers first part
  from the reference's at layer 16, on a reference margin of 4.1e-6, and nine
  later layers of the same position then select otherwise at margins up to
  2.1e-3, with 194 differing selections at earlier positions of the prompt
  feeding it through the KV. That the row's KL comes from those differences, and
  not from the arithmetic, is inferred (the forced Float runs' worst on that GPU
  is 4.0e-6); no single selection was flipped to show it. Unforced KL measures
  where the near ties fell, not the arithmetic; it is why the gate forces the
  routing. What the user sees is in the top-1 column: shipped 312 to 324 of the
  reference's tokens, Float 319 to 326, CPU production 307 to 315.
- **The CPU production path is further from the reference than the shipped GPU
  on most measures, on both devices**: selections differing, forced (1003 and
  1135 against at most 434 and 574) and unforced (1300 and 1957 against at most
  680 and 1447); worst and mean KL from position 2 on, forced (3.3e-2 and 5.2e-2
  against at most 1.3e-2 and 3.4e-3) and unforced; unforced top-1 (315 and 307
  against at least 322 and 312). Not on every one: the widest forced margin is
  wider on the shipped integrated GPU for ERNIE (3.2e-2 against the CPU's
  1.5e-2) and about level there for Qwen3-30B-A3B (1.7e-2 against 1.8e-2), the
  widest unforced margin is about level for Qwen3-30B-A3B on both GPUs (4.1e-2
  against 4.7e-2), and Qwen3-30B-A3B's first rows are worse on both GPUs
  (above). So the shipped GPU's routing error is not out of line with what the
  CPU already ships; the CPU's own distance is a finding of its own
  ([`tolerance-gate-blind-spots`](../../backlog/tolerance-gate-blind-spots.md)).
  Candidate causes, inferred: `quantize_q8` takes one scale per 256 activations
  where `quant_q8.comp` takes one per 32; the outlier split acts only above
  `HI_RATIO`; and the CPU quantizes every K-quant `Linear`, the prefill's
  attention projections included, where the RX 7900 XTX keeps its dense prefill
  on f16 cooperative-matrix GEMMs. **Partly tested** (`cpu_act_quant`'s
  `per_position_against_the_reference`, its own four chat prompts and 8 decoded
  tokens, routing forced, the simulation on dense `Linear`s only, the expert
  banks and the router left float): the CPU reference with its dense activations
  round-tripped through production's rule (`256:2:16:127:1`) measures a mean KL
  from position 2 on of 1.8e-3, 1.9e-3, 4.2e-3 and 8.5e-4 on Qwen3-30B-A3B's
  four prompts (production: 4.0e-3, 2.6e-3, 4.9e-3, 1.9e-3), and through
  32-element blocks (`32:0:0:127`) 3.9e-4, 4.2e-4, 7.6e-4 and 2.7e-4; on ERNIE
  2.8e-3, 2.9e-3, 3.7e-3, 7.8e-4 (production 4.5e-3, 3.7e-3, 3.8e-3, 1.05e-3)
  against 6.3e-4, 4.5e-4, 6.25e-4, 1.4e-4. So the dense `Linear`s' 256-element
  blocks carry much of production's distance and 32-element blocks would cut
  that part three to seven times; the rest is the expert banks, which that
  simulation did not reach (`linear_tap::simulated` was read in `Op::Linear`
  only). Routing selections were not counted in the simulation.

**Cost.** The Float alternative was timed on Qwen3-30B-A3B Q4_K_M, RX 7900 XTX,
2026-11-25, the shipped run and the Float run (the flags below) alternated three
times each, `-r 3`, load average 8 to 13 with a desktop session in use, so not a
quiet window: decode `tg128` 216.8 to 217.4 t/s shipped against 216.9 to 217.2
Float, no difference; prefill `pp512` 3915.8 to 4021.1 t/s shipped against 711.1
to 716.4 Float, about 5.6 times slower, which is the batched expert GEMM not
being taken. Not timed: ERNIE, the integrated GPU, and the routed-experts-float
configuration on its own. Structurally: one router GEMV per routed layer per
token, F32 weights read in full each time, ERNIE 27 of 64 × 2560 (655,360 bytes
each) and Qwen3-30B-A3B 48 of 128 × 2048 (1,048,576 bytes), on
`native_gemv_f32_v4` for a decode row (`native_gemv_f32_mo` under `gemv.kq_fma`)
and `native_gemv_f32_mrow8_v4` for a prefill chunk, in every configuration: no
extra activation pass (the router reads `hn` as it is), and nothing in the
replayed or chained decode or the batched prefill changes for it. The
alternatives that do move routing cost elsewhere: Float turns the dense decode
GEMVs from `native_mmv_mrow_*` to the float `native_*_rm2`/`sg2` builds, and
with `i8_dot` off the routed experts' batched prefill GEMM is not taken at all
(its gate is `i8_dot`), so every prefill chunk goes through the per-row
small-batch path. The A/B for the Float alternative (decode and prefill as
separate runs, `-p 0 -n 128` and `-p 512 -n 0`; one run given both prints the
decode figure only):

```text
INFR_DEV=Vulkan0 infr bench -p 512 -n 128 -r 5 <model.gguf>
INFR_DEV=Vulkan0 infr bench -p 512 -n 128 -r 5 <model.gguf> \
  --set kernels.vulkan.i8_dot=false \
  --set kernels.vulkan.tune.gemm_i8cm_kq.enabled=false \
  --set kernels.vulkan.tune.gemm.mmq=false \
  --set kernels.vulkan.tune.mmv_mw.decode_int8=false \
  --set kernels.vulkan.mrow=false
```

**The routing near tie each option would need** (the table's rule: 1.5 times the
widest margin at which a legitimate run's own router selected otherwise, both
GPUs and both chunk heights, forced runs):

| Model             | Float class              | Int8 class, as shipped   | Int8, routed experts float |
| ----------------- | ------------------------ | ------------------------ | -------------------------- |
| ERNIE-4.5-21B-A3B | 4.0e-5 (1.5 × 2.6703e-5) | 4.9e-2 (1.5 × 3.2436e-2) | 4.9e-2 (1.5 × 3.2436e-2)   |
| Qwen3-30B-A3B     | 5.1e-4 (1.5 × 3.4305e-4) | 2.5e-2 (1.5 × 1.6739e-2) | 2.1e-2 (1.5 × 1.3964e-2)   |

An Int8 near tie of three times a uniform share holds almost nothing, and the
cheapest partial fix leaves it where it is (the integrated GPU sets it). The
Float rows' near ties are of the order the synthetic row has and would hold a
router bug (bug (i) in [mutations.md](mutations.md#mutations) moved selections
at margins up to 0.37).
[`tolerance-gate-blind-spots`](../../backlog/tolerance-gate-blind-spots.md)
records the recommendation and what stays open.

## Elementwise per-kernel cases

[`per-kernel-elementwise-cases`](../../backlog/per-kernel-elementwise-cases.md)
holds what [tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5g
leaves.

- The plan's planted fault does not show on RADV. `inversesqrt` replaced by
  `1.0 / sqrt` in a copy of `rmsnorm.comp`
  (`a_planted_rsqrt_as_one_over_sqrt_is_measured`) compiles to different SPIR-V
  but gives the same bits on all 38400 outputs of the family's case: the driver
  folds the reciprocal of the root back into its reciprocal-root instruction.
  With the scale `precise` the copy moves 12729 of 38400 outputs and its scale
  reaches 2.047 ulp of the exact root on 8192 rows whose mean square is exact
  (the built kernel 0.789). That is past `inversesqrt`'s 2-ulp allowance; it
  sits inside the family's bound (0.48 of it) only because the bound also allows
  the quotient `tot / dim` its 2.5 ulp, which on these rows is exact. So the
  test is a measurement, not a gate: a driver with a correctly rounded `sqrt`
  and `/` would give the copy no visible error, and a gate there would fail
  correct hardware. The precision faults that are gates are an f16 sum of
  squares in `rmsnorm` and, in the softmax, a scale cut to f16's mantissa and an
  f16 row sum. (Figures the same on the XTX and the Raphael iGPU.)
- The RMS check is judged only where an output's error is the reduction's.
  `the_rms_is_judged_only_where_a_conforming_exp_stays_under_it` evaluates each
  case on the host with an `exp` off by the spec's whole `3 + 2·|x|` ulp, one
  way every call (the worst bias a conforming driver may have), against the
  host's own `exp`: the norms without a gate do not move, `rmsnorm_gate` goes
  from 1.22 to 12.3 and the softmax cases from 13.7, 13.3 and 7.0 to 101, 70.5
  and 49.7 (units of `u·mag`). Ten times the floor and more, where the check
  fails at `RMS_MULTIPLE` (2), so a conforming device could fail them, and both
  are now held by the bound alone. The softmax's reduction keeps an
  `exp`-independent check from its production outputs: each is `e'·inv` with
  `inv = 1/tot'` and `tot'` the GPU's own sum of the same `e'`, so a row's
  outputs added in f64 come to `1 + δ_div − δ_sum` plus at most one u from the
  products, whatever `exp` returned. `row_sum_score` holds the RMS over rows of
  `(Σ row − 1)/u` to `RMS_MULTIPLE` times the host's plus two allowances the
  floor does not carry: the driver divide's 2.5 ulp, and a contraction term,
  `Σ w_i·|d_i|/u` per row, `d_i` the element's unfused argument less its fused
  one (`(x·scale − m0) − fma(x, scale, −m0)`, computed on the host), because
  without `NoContraction` the spec lets a driver contract `x·scale − m0` into an
  fma at one of the kernel's two `exp` sites and not the other, so the two
  exponents need not be the same bits. It also relies on `exp` giving the same
  bits for the same argument at both sites, which every driver does in practice
  but GLSL does not promise for an expression that is not `precise`. The term is
  zero where `x·scale` is exact (scales 1 and 0.5) and 7.68 u at scale 0.7. On
  the XTX and the Raphael iGPU (the same figures) the cases sit at 1.078 to
  1.550 u against limits of 5.053 to 14.128 u, and the f16 row sum fails it at
  5738 times its limit (it passed the worst-case bound's 1.26 times only
  narrowly). `rmsnorm_gate`'s reduction is the same code as `rmsnorm`'s, whose
  RMS is still judged.
- The activations, which only the worst-case bound judges, measure at most 0.50
  of their bound on the XTX.
- Each RMS-judged norm also holds the other enumerated forms (`norm_forms`: in
  order, reversed, pairwise or cross pairs `dot`, or a chain from `ss`; squares
  and output multiply-adds fused or not) to `RMS_MULTIPLE` times the floor
  (`bfab1ad7`), and the measurement names the forms a device matches; on exact
  squares fusing is invisible, so it tells the `dot` orders apart, not
  contraction. The `dot` chains started from `ss` move nothing on the 4096-wide
  case, where each of the 1024 threads takes one `vec4` and `ss` is zero. The
  norms' mean is now `precise`, which `glslc` carries back to the squares and
  the row sum as `NoContraction`: a conforming driver can no longer fuse a
  square into `ss`, or start a `dot` chain from it. Those forms are still
  checked. Fusing inside `dot` and in an output's multiply-add stays open. The
  floor adds `rmsnorm_wide`'s `dot` in order: with the `precise` mean, RADV on
  the RX 7900 XTX and the Raphael iGPU (Mesa 26.3.3), the Intel Xe1 (Mesa
  26.3.1) and the NVIDIA MX550 (620.85.02) all do. The Xe1 and the MX550 ran
  `54af6ceae`'s shader arithmetic (the MX550 a release build, 2026-12-27) and
  both printed `order norm, wide` (`rmsnorm_wide_order`, dim=4096): 11 of 64 row
  sums differ from the `reversed` floor of the time, matching in order, rounded
  or fused, also as a chain from `ss`, with 64 of 64 sums rounding. Not measured
  with the `precise` mean: the RX 9060 XT under RADV, and under AMD's Windows
  driver the RX 9060 XT, the RX 7900 XTX and both machines' Raphael iGPUs. The
  adopted form was `reversed` until 2026-12-27; on the 4096-wide case the
  floor's RMS moved from 1.0060 to 1.0395 u, and its limit with it from 2.012 to
  2.079 (owner, 2026-12-27).
- The floors assume 32-lane subgroups, which every reducing kernel here pins
  (`kernel_sg(.., 32)`).

## MoE, EXL3 and recurrent per-kernel cases

Recorded 2026-12-09 on the RX 7900 XTX and the Raphael iGPU (RADV), and
2026-12-10 on Intel Xe1 and the NVIDIA MX550, when
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5h ran its
cases:

- **The floors are the kernels' order, fused.** `measure_reduction_orders` on
  the RX 7900 XTX, the Raphael iGPU (RADV) and Intel Xe1 (`Vulkan0`, Mesa ANV)
  alike: the accumulates, the Q4_0, Q8_0 and Q6_K expert GEMMs and `shortconv`
  equal the model with each `acc += a·b` fused into an fma, bit for bit; Q4_K's
  (plain and `_hi`) equals it only with the term reassociated as "The int8
  minimum term's form on each driver" records, `fma(−mm, sval, fma(x, q, acc))`
  (`fma-contracted, min after`). On NVIDIA MX550 (`Vulkan1`, proprietary
  620.85.02), Q4_K `moe_mmq` (`native_gemm_mmq_q4k_xp`, `xp32`, `xp128`, `xp32w`
  and their `_hi` builds) matches `fma-contracted` (as-written minimum term) bit
  for bit instead of RADV/Xe1's `fma-contracted, min after`. The floors take the
  RADV models (`ACC_FLOOR`, `MMQ_FLOOR`, `RECURRENT_FUSED`); the as-written
  models differ in a third to two thirds of the outputs. The EXL3 trellis GEMV
  equals its shader's order with the explicit `fma` kept fused (`MMV_FLOOR`),
  the as-written model differing in 70 to 77 percent of the outputs; the
  Hadamard transforms and `exl3_reduce_had` equal their one written order (the
  reduce's reassociated plane sums, checked past two planes, are candidates
  only). `conv1d_silu` and `deltanet` match neither, the host's `exp` not being
  the driver's.

Recorded 2026-12-09, when
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5h landed:

- **Mirrors beside the floors.** `seam_op_parity/moe.rs`'s `moe_ref`,
  `select_experts` and `softmax_ref`, and the MoE parity tests' Vulkan halves,
  stay: they are the CPU routing semantics and the only check of the small-m
  arm's `native_id_f32`. In `moe_batched_ffn_widths.rs` the batched arm's
  `MAX_REL` stays as the guard against columns left unwritten (the bug the file
  was written for), now documented as that rather than a precision bound; the
  small-m arm's `SMALL_M_MAX_REL` and the dispatch check stay.
- `moe_weight_scale` (no multiply-add, one rounded multiply per output) reaches
  1.000 of its half-ulp bound, which a tie meets exactly; not a fault.

**Recorded 2026-12-09 (`c6aae912`), when
[tolerance-by-data-type](../../plan/tolerance-by-data-type.md) S5h landed:** the
offsets of the three S5h data-type workarounds, each from the case named.

- **`exl3.prefill_coopmat`:** Against one reference, the f64 product over the
  f32 activations, the coopmat leg is 1.5e-4 to 2.5e-4 off and the fma leg
  4.0e-7 to 1.9e-6 (outliers 100 to 10000, `measure_exl3_prefill_coopmat`).
- **`quant_q8.experts_hi`:** On the outlier tokens' slots, the plain build loses
  0.29 to 0.36 of the output past the outlier's own term (outliers 1500 and
  10000; 0.038 to 0.065 at 100), the outlier build 0.011 to 0.014, so it cuts
  the loss about 25-fold; whole-output offsets hide most of this (6.1e-3 against
  2.3e-4 at 1500), `measure_experts_hi`.
- **`mmv_mw.moe_float`:** Nothing in the int8 GEMV is MoE-specific, and it
  passes its own bound, but on a first-token outlier row (a worst case, not a
  typical decode row) it loses 0.14 to 0.41 of the output past the outlier's own
  term at outliers 1500 and 10000 (0.025 to 0.043 at 100), `measure_moe_float`.

## F16 GEMV per-kernel cases

The F16 builds of `native_gemv_bf16.comp` have their own family, `f16_gemv`
(`src/kernel_precision/f16_gemv.rs`), driving the recorder. Recorded 2026-12-22,
when the builds landed, on the Raphael iGPU (RADV RAPHAEL_MENDOCINO,
`vulkan-radeon` 1:26.3.2-1), with `INFR_DEV=Vulkan1` and
`cargo nextest run -p infr-vulkan --run-ignored all --test-threads 1`:

- `f16_gemv_matches_its_emulation`: 54 cases pass, worst ratio to the bound
  0.0111, worst RMS over its floor 1.115.
- `measure_reduction_orders`, every width alike: the class each case is held to
  equals the kernel bit for bit at k = 512 and 4096, except the multi-row loop
  over an even weight offset at k = 4096. There a step sums two chunks,
  `Order::Dot8Rows` writes it in the source's order, and no class matches (304
  of 1024 outputs differ from `Dot8Rows`, 484 from `Dot8`, 633 from `Dot8Odd`).
- At one chunk per lane (k <= 512) the multi-row loop is held to `Order::Dot8`,
  as `native_mrow_bf16` is: nothing is summed across chunks, and the kernel
  equals `Dot8` bit for bit, `Dot8Rows` differing in 421 of 1024 outputs.

The mismatch at k = 4096 is acceptable because a floor needs only the class of
the order: the same lanes, the same chunks paired the same way. A case's RMS is
judged against `bound::RMS_MULTIPLE` times its floor's, which leaves room for
the order a compiler picks inside a step.

## K-quant GEMV per-kernel cases

The GEMVs over Q4_K and Q6_K weights have their own family, `kq_gemv`
(`src/kernel_precision/kq_gemv.rs`), driving the recorder:
`native_gemv_kq_fma*`, `native_gemv_kq_warp*` and the experimental
`exp_native_gemv_kq_warp*`, with their multi-row twins and residual builds.
There is no Q5_K build. Each output is held to a bound taken on the leaves the
shader adds, so a Q4_K minimum or a Q6_K rebias that cancels in the decoded
weight still counts (the int8 builds' leaves are their exact integer dots over
groups of four codes), and the RMS to the shader's own f32 arithmetic on the
host, which every enumerated order of a subgroup add has to fit. Planted tests
drop a superblock and clear a Q4_K minimum in each kernel family, and
`INFR_DEV=Vulkan0 cargo nextest run -p infr-vulkan --lib --run-ignored all -E 'test(kq_gemv::)' --test-threads 1 --no-capture`
runs them.

Recorded 2026-12-27, when the cases were first run, on an Intel Xe1 (RPL-U, Mesa
ANV 26.3.1) and an NVIDIA MX550 (620.85.02) with that filter: every case passes
on both, the worst output at 0.0135 of its bound and the worst RMS at 1.000 of
its floor, and each planted fault fails. On both, the adjacent tree matches the
device bit for bit on the one-row shape `measure_reduction_orders` takes. The
nearest another order comes to `RMS_MULTIPLE` is lanes in turn on the int8 Q4_K
build, at 1.977 times the floor (one row, `k` 768, on the MX550).
