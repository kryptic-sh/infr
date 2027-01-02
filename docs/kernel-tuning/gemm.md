# Prefill GEMMs and split-K

Vulkan tuning parameters for prefill GEMMs and their split-K policies (`gemm.*`,
`gemm_warp.*`, `gemm_kq_fma.*`, `gemm_proj.*`, `gemm_i8cm_kq.*`,
`gemm_bf16cm.*`, `gemm_f8cm.*`, `split_k.*`). See
[`../kernel-tuning.md`](../kernel-tuning.md) for resolution levels, CLI
inspection, and overrides.

## Cooperative-matrix float and quantized prefill GEMMs

### `gemm.float_coopmat`

- **Type / default:** `bool`, default `true`; built-in rows turn it off on
  discrete RDNA3 under RADV (`radv-rdna3-float-coopmat-off`) and on RDNA4 under
  RADV (`radv-rdna4-float-coopmat-off`) and AMD Windows
  (`amd-proprietary-rdna4-float-coopmat-off`).

Lets float-weight prefill Linears (`F16`, `BF16` through the quantised-weight
route, and `F32` past its `m <= 8` row-tiled GEMV band) take the
cooperative-matrix GEMMs (`native_gemm_f16`, `native_gemm_warp_f16`,
`native_gemm_warp_f16_sk`, `native_gemm_warp_bf16*`; `F32` has no coopmat GEMM
and stays on `native_gemv_f32_mrow8_v4`). Off, those Linears take the
non-coopmat fma GEMMs (`native_gemm_fma_{f16,bf16,f32}` and
`native_gemm_fma_wide_*` from `gemm.fma_wide_min_m`) instead, while attention,
K-quant and int8 coopmat GEMMs stay on coopmat. One-row decode takes the GEMV
path and is unaffected, while multi-row `F16` Linears (`2 <= m <= 16`) take
`native_mrow_f16*`, `BF16` small `m` takes its multi-row arm first, and `F32`
(`2 <= m <= 8`) keeps `native_gemv_f32_mrow{4,8}_v4`. `BF16` takes the same
route and is unmeasured.

**RDNA4 under RADV (`radv-rdna4-float-coopmat-off`, 2026-12-12):** RDNA4's
coopmat accumulate floors every term toward minus infinity, a one-signed bias
that LFM3-F16 failed the tolerance gate on
([`rdna4-coopmat-accumulate`](../backlog/rdna4-coopmat-accumulate.md)); set
`gemm.float_coopmat=true` to restore coopmat GEMMs on RADV. Setup: RX 9060 XT
(RADV GFX1200, Mesa 26.3.1, kernel 7.3.7-arch1-1, `c5ea4e31`, ON OFF OFF ON,
`infr bench -r 3` / `-r 2` at depth):

| Model, cell                        | ON (coopmat) t/s   | OFF (fma) t/s    | Mean ON  | Mean OFF | OFF / ON |
| ---------------------------------- | ------------------ | ---------------- | -------- | -------- | -------- |
| LFM3-1.7B-F16 pp512                | 2401.22, 2200.45   | 1520.39, 1522.39 | 2300.84  | 1521.39  | 0.661    |
| LFM3-1.7B-F16 pp2048               | 2346.78, 2344.69   | 1602.11, 1600.81 | 2345.74  | 1601.46  | 0.683    |
| LFM3-1.7B-F16 pp512@d16384         | 2326.55, 2322.58   | 1532.42, 1534.70 | 2324.57  | 1533.56  | 0.660    |
| ERNIE-4.5-0.3B-PT-F16 pp512        | 12841.42, 10658.61 | 6238.98, 6066.02 | 11750.01 | 6152.50  | 0.524    |
| ERNIE-4.5-0.3B-PT-F16 pp2048       | 13080.50, 16475.12 | 8595.00, 9219.51 | 14777.81 | 8907.26  | 0.603    |
| ERNIE-4.5-0.3B-PT-F16 pp512@d16384 | 7124.33, 7092.72   | 5388.13, 5373.61 | 7108.52  | 5380.87  | 0.757    |

Accuracy, GPU vs plain f32 reference, max KL over positions, config `gpu`
(`gpu-float-static` reads the same, `gpu-ub32` differs only at prompt 2):

| Model, prompt            | First, ON | First, OFF | Prefill, ON | Prefill, OFF |
| ------------------------ | --------- | ---------- | ----------- | ------------ |
| LFM3-1.7B-F16 p0         | 1.3794e-4 | 3.8309e-7  | 2.8058e-5   | 3.4986e-7    |
| LFM3-1.7B-F16 p1         | 1.9099e-4 | 6.6130e-7  | 1.0537e-5   | 7.2119e-7    |
| LFM3-1.7B-F16 p2         | 5.3191e-5 | 1.2305e-7  | 2.5402e-5   | 1.6784e-6    |
| ERNIE-4.5-0.3B-PT-F16 p0 | 2.8803e-6 | 7.9442e-7  | 3.4242e-6   | 1.8385e-6    |
| ERNIE-4.5-0.3B-PT-F16 p1 | 1.2655e-5 | 1.0156e-6  | 1.8213e-5   | 4.6233e-6    |
| ERNIE-4.5-0.3B-PT-F16 p2 | 9.2532e-5 | 6.3805e-7  | 1.6033e-5   | 3.3368e-5    |

Five of six ERNIE-F16 cells and all six LFM3-F16 cells improve (14x to 432x on
LFM3-F16; ERNIE-F16 p2 prefill worsens 2.1x). `Q4_K_M` models' KL is unchanged.

**RDNA4 under AMD Windows (`amd-proprietary-rdna4-float-coopmat-off`,
2026-12-13):** RX 9060 XT (AMD Software 26.11.2, `3760c705`): LFM3-1.7B-F16
first-position max KL drops from `2.1543e-5`/`2.9733e-4`/`4.1926e-5` to
`3.8276e-7`/`6.8992e-7`/`1.1104e-7`. Prefill speed cost: LFM3-1.7B-F16 `pp512`
`2003.82` -> `1498.58` (`-25.2%`), `pp2048` `2293.57` -> `1492.45` (`-34.9%`),
`pp512@d16384` `1822.97` -> `1418.96` (`-22.2%`), `pp512@d32768` `1729.27` ->
`1342.61` (`-22.4%`); ERNIE-4.5-0.3B-PT-F16 `pp512` `15955.56` -> `8300.37`
(`-48.0%`), `pp2048` `15479.57` -> `8363.34` (`-46.0%`), `pp512@d16384`
`5219.39` -> `3989.36` (`-23.6%`), `pp512@d32768` `3175.06` -> `2682.81`
(`-15.5%`). Full runs and KL tables are in
[`perf/devices/rx9060xt-amdwin.md`](../perf/devices/rx9060xt-amdwin.md).

**RDNA3 under RADV (`radv-rdna3-float-coopmat-off`, 2026-12-17, resolved
2026-12-25):** On the RX 7900 XTX (Mesa RADV 26.3.1, `3afff3b0`),
`gemm.coopmat_fresh_acc=true` worsened `lfm3-f16` p0 first-position max KL by
`+28%` (`1.2284e-4` -> `1.5718e-4`), confirming RDNA3's excess is not the RDNA4
accumulate-bias bug
([`testing/gpu-tolerance/findings.md`](../testing/gpu-tolerance/findings.md),
"The RDNA3 cooperative-matrix accumulate"), whereas `gemm.float_coopmat=false`
drops first-position max KL 321x (`3.8309e-7`, `cos_min=1.000000`), prefill max
KL 33x (`3.4986e-7`), and decode max KL 9.5x (`3.0951e-7`). A 2026-12-25
simulation and live `Vulkan0` `pp512@d0` A/B (`gemm.float_coopmat = false`
`FmaWide` vs `true` 64x64 F16 coopmat, Mesa 26.3.3) proved the KL divergence is
intrinsic to `Act::F16` activation narrowing across LFM3's 13 layers, and
`FmaWide` beats F16 coopmat by `+21.0%` on `LFM3-1.7B-F16` (`6,111.1` vs
`5,049.2 t/s`) while effectively tying on `ERNIE-4.5-0.3B-PT F16` (`24,435` vs
`24,994 t/s`, `-2.2%`). Thus `radv-rdna3-float-coopmat-off` stays permanent and
an Ozaki / 2-term `a_hi + a_lo` F16 coopmat split is declined on RDNA3.

### `gemm.quant_coopmat`

- **Type / default:** `bool`, default `true` everywhere (no built-in row).

Same switch as `gemm.float_coopmat` for quantized-weight prefill Linears: the
K-quants (`Q4_K`, `Q5_K`, `Q6_K`, etc.), `Q8_0`, and every other native block
format (`BF16` follows `gemm.float_coopmat`). Off, those Linears see the device
as one without f16 coopmat, leaving `native_gemm_warp*` and the int8/fp8 coopmat
tiers (`gemm_i8cm_kq` included) for the non-coopmat tier: the dp4a int8 mmq GEMM
(`MOE_MMQ_DTYPES`), `gemm.kq_fma` if on and covering the shape, else the scalar
GEMV. Attention, float-weight Linears, EXL3 weights (governed by
`exl3.prefill_coopmat`), decode, and `gemm.cm8` are unaffected.

**Three-arm measurement on RX 9060 XT (RADV, Mesa 26.3.1, 2026-12-13):** arms ON
(default coopmat K-quant GEMMs), OFF (`gemm.quant_coopmat=false`: int8 dp4a mmq
GEMMs), and KQ (`gemm.quant_coopmat=false,gemm.kq_fma=true`: fp32 K-quant tile,
measured with its earlier single running sum over `k`). Speed (`5fec828b`, ABBA
`ON OFF KQ KQ OFF ON`, `-r 3` / `-r 2` at depth):

| Model, cell             | ON t/s  | OFF t/s | OFF / ON | KQ t/s  | KQ / ON |
| ----------------------- | ------- | ------- | -------- | ------- | ------- |
| LFM3 pp512              | 8545.05 | 4770.00 | 0.56     | 2844.43 | 0.33    |
| LFM3 pp2048             | 8891.40 | 5719.48 | 0.64     | 3009.14 | 0.34    |
| LFM3 pp512@d16384       | 7267.48 | 4814.69 | 0.66     | 2707.43 | 0.37    |
| LFM3 pp512@d32768       | 6288.69 | 4356.93 | 0.69     | 2557.11 | 0.41    |
| Qwen3-Q6_K pp512        | 5953.24 | 4038.49 | 0.68     | 2504.32 | 0.42    |
| Qwen3-Q6_K pp2048       | 6529.29 | 5440.60 | 0.83     | 2973.76 | 0.46    |
| Qwen3-Q6_K pp512@d16384 | 4135.24 | 3494.76 | 0.85     | 2263.44 | 0.55    |
| Qwen3-Q6_K pp512@d32768 | 2951.81 | 2598.64 | 0.88     | 1849.28 | 0.63    |

Per-run values (`ON` / `OFF` / `KQ`): LFM3 `pp512` `8524.62, 8565.47` /
`4205.28, 5334.72` / `2705.92, 2982.93`; `pp2048` `8753.96, 9028.85` /
`5736.40, 5702.55` / `3012.18, 3006.11`; `pp512@d16384` `7292.12, 7242.83` /
`4822.50, 4806.89` / `2707.06, 2707.80`; `pp512@d32768` `6305.64, 6271.75` /
`4356.39, 4357.46` / `2553.92, 2560.30`; Qwen3-Q6_K `pp512` `5988.13, 5918.35` /
`3658.76, 4418.23` / `2411.98, 2596.67`; `pp2048` `6429.03, 6629.55` /
`5444.86, 5436.34` / `2975.41, 2972.12`; `pp512@d16384` `4137.45, 4133.03` /
`3493.42, 3496.10` / `2264.23, 2262.66`; `pp512@d32768` `2953.00, 2950.62` /
`2597.44, 2599.85` / `1849.99, 1848.56`.

Accuracy (`7a6f2047`, config `gpu`, `kl_max` against f32 reference): at longer
prompts (p1, p2) KQ was 68x to 1095x closer than ON at first position (`lfm3-q4`
p1 `3.2739e-4` ON vs `2.9897e-7` KQ) and 2.9x to 36x closer in prefill
(`1.9411e-5` vs `5.3810e-7`), while OFF is farther (`1.1088e-2`). At p0 (12
tokens) before `kq_f32_prefill` demotion, both OFF and KQ ran int8 (`2.6836e-2`
first vs `6.4004e-3` ON); with `gemm.kq_fma`'s current demotion of the int8
multi-row arm, `lfm3-q4` p0 first drops to `6.9259e-8` and prefill to
`4.5670e-7` (`qwen3-1.7b-q6k` p0 first `2.3594e-7`, prefill `2.7096e-7`),
running `native_gemm_kq_fma_*` tiles with no `mmvr_streamed` and no `mmq`
(device time at 12 tokens `60.3 ms` for LFM3 and `67.8 ms` for Qwen3, one
`INFR_PROF_OPS` run; without demotion not recorded,
[`kq-fma-gemm-default`](../backlog/kq-fma-gemm-default.md)). Because KQ runs at
`0.33x`–`0.63x` of ON, the owner decided to keep coopmat as the RDNA4 K-quant
default and contain the bias via `gemm.coopmat_fresh_acc`.

### `gemm.coopmat_fresh_acc`

- **Type / default:** `bool`, default `false`; `radv-rdna4-coopmat-fresh-acc`
  sets `true` on RDNA4 under RADV.

Selects the fresh-accumulator twins (suffix `_fa`) of the cooperative-matrix f16
prefill GEMMs that float, K-quant, `Q2_0`, and `PQ2_0` weights take:
`native_gemm_f16` and `native_gemm_warp_f16`, the `native_gemm_warp` F16 split-K
and BF16 tiles, the `Q2_K`–`Q6_K` tiles of every variant (plain, narrow,
`A_GLOBAL`, split-K, direct, `bm32`, `bm16`), and the `Q2_0`/`PQ2_0` warp tiles
of `gemm.q2_warp`. Other formats (`Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, i-quants), the
64x64 `native_gemm_q2_0`/`native_gemm_pq2_0` tile, `_cm8`, `_bf16cm`, and the
int8/fp8 coopmat tiers have no twin. Each `BK` k-tile (`32` in
`native_gemm_f16`, `16` in `native_gemm_warp_f16`, `64` narrow / `32` under
`BK32`, `32` wide / `64` under `BK64W`) multiply-accumulates into
zero-initialised accumulators and then adds them into the running accumulators
with an elementwise f32 add (round to nearest even). Default builds remain
byte-identical.

**Diagnosis and measurements (2026-12-12 to 2026-12-13, RX 9060 XT RADV):**
RDNA4's WMMA accumulate floors every term toward minus infinity relative to the
accumulator's exponent
([`rdna4-coopmat-accumulate`](../backlog/rdna4-coopmat-accumulate.md)). On
`float_gemm_coopmat_matches_its_emulation`, the plain coopmat tiles read RMS /
mean in `u * sum(|t|)` of `2.5968` to `8.0985` / `-2.3120` to `-6.6295` against
floors of `1.3726` to `2.6812`, whereas `_fa` twins (`9d93d266`) read `0.8604`
to `1.0128` RMS / `-0.7882` to `-1.0011` mean (`every_fresh_acc_twin_builds`
built all 51 `_fa` pipelines with zero spilled VGPRs/SGPRs and no scratch under
`RADV_DEBUG=shaderstats,nocache`; real prefills peaked at 192 VGPRs with zero
spills). On RDNA4 under RADV (`radv-rdna4-coopmat-fresh-acc`), K-quant depth
prefill (`pp512@d16384`/`d32768`) reads `+2.1%` to `+3.2%` with zero speed loss
and clears the `qwen3-1.7b` and `lfm3-q4` prompt 0 accuracy excesses
([`perf/devices/rx9060xt-radv.md`](../perf/devices/rx9060xt-radv.md) and
[`testing/gpu-tolerance/findings.md`](../testing/gpu-tolerance/findings.md)).
One-row decode and small-`m` multi-row GEMVs are unaffected.

### `gemm.q2_warp@<format>`

- **Type / default:** `bool` per format (`@q2_0`, `@pq2_0`), default `false` (no
  built-in row sets it). Unqualified sets both.

Gives `Q2_0` / `PQ2_0` prefill the `native_gemm_warp` tiles (`_n128_ag`,
`_sk_ag`, `_ag` under `gemm_warp.wide_tile`, and `_fa` twins under
`gemm.coopmat_fresh_acc`) in place of the 64x64 `native_gemm_q2_0` /
`native_gemm_pq2_0` tile. Requires `gemm_warp.enabled`, `in_f % 64 == 0`, and
`out_f % 128 == 0` (other shapes keep the 64x64 tile). Has no residual build
(`Linear+Add` runs unfused). `gemm_i8cm_kq.enabled` takes covered shapes ahead
of it, and by default chunks of `2..=16` rows take `mmv_mrow`
(`mmv_mrow.max_m`), so the GEMM starts at 17 rows. Parity test:
`q2_gemm_coopmat_matches_its_emulation`.

The warp tiles need cooperative matrices, so the parameter does nothing without
them. Measured on a Vega 7 by the reporter of issue #248 (`main` `8c3ff2a`,
`Ternary-Bonsai-2-2B-Q2_0`, `ubatch 512`, `gemm_warp.enabled` with
`gemm.q2_warp@q2_0` against `gemm.kq_fma`, before the fp32 tile took `Q2_0`):
`pp512` `32.29` vs `32.28`, `pp2048` `32.22` vs `32.22`, `tg64` `21.49` both,
`tg64_d2048` `20.79` vs `20.78` t/s.

**Prototype measurements (`75d7209b`, RX 9060 XT, AMD Windows 26.11.2,
2026-12-23):** Ternary-Bonsai-8B `Q2_0_g64` (`infr bench -n 0 -r 6`, first
dropped): `pp512@d0` `942` (64x64) / `2,576` (warp) / `2,383` (warp `_fa`);
`pp2048@d0` `912` / `2,328` / `2,164`; `pp512@d16384` `627` / `1,079` / `1,044`;
`pp512@d32768` `479` / `702` / `687` t/s. Accuracy on 1089-token prompt: prefill
KL max `3.70e-5` / `3.70e-5` / `1.08e-5`, prefill mean `9.28e-7` / `8.05e-7` /
`4.58e-7`, all-float decode KL max `3.90e-6` / `3.14e-6` / `1.93e-6`. On
Ternary-Bonsai-2-2B `Q2_0`/`PQ2_0`, 64x64 vs warp `_fa` prefill KL max at 34/180
tokens: `5.20e-7`/`1.57e-6` vs `3.43e-6`/`1.98e-6`; per-kernel RMS error
`9.47`–`16.91` on 64x64 vs `0.45`–`0.48` on warp `_fa`.

### `gemm.cm8`

- **Type / default:** `bool`, default `false` everywhere.

Selects the 8x8x16 f16 cooperative-matrix tile and the `native_gemm_warp` `_cm8`
prefill GEMM (F16, BF16, the K-quants, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, the IQ4
and FP4 formats and the Bonsai ones; the list is
`native_gemm_warp_cm8_build_spv`) on a device whose only trusted f16 tile it is
and that can pin a subgroup of 16 (Intel Arc / ANV XMX; the 16 is what those
builds' 8-warp index math needs, the matrix unit itself is SIMD8-native); no
effect where 16x16x16 is available or no usable 8x8x16 tile exists
(`infr tune show` and the startup log say why). Every other coopmat kernel but
the `gemm.float_cm8` GEMMs and `attn_flash_cm8` (`attn_flash.cm8`) stays on its
non-coopmat fallback on an 8x8x16 device. Cooperative matrix on Intel pre-Xe2 is
a documented regression in llama.cpp, so `gemm.cm8` stays off everywhere;
`attn_flash.cm8`, measured faster there, is on for discrete Intel Xe1 under Mesa
ANV (`intel-xe1-discrete-attn-flash-cm8`,
[`kernel-tuning/attention.md`](attention.md)).

**Capability trust rules (`caps::coopmat_trust`):**
`crates/infr-vulkan/src/caps/coopmat.rs` filters the enumerated coopmat shape
list (`init/capabilities.rs`, `init/coopmat.rs`) matching llama.cpp's
`ggml_vk_khr_cooperative_matrix_support`: AMD proprietary + AMDVLK are trusted
only on RDNA3+, and Intel pre-Xe2 drops 16x16x16 while keeping 8x8x16 behind
`gemm.cm8=true`, `gemm.float_cm8=true` or `attn_flash.cm8=true`. Generalizing
known-answer validation to f16/bf16/f8 coopmat tiers was considered and
declined: unlike int8 (which reads accumulator elements directly), those tiers
only move data via `coopMatLoad`/ `coopMatStore` with an explicit layout enum.

### `gemm.float_cm8`

- **Type / default:** `bool`, default `false` everywhere.

Selects the same 8x8x16 tile for F16 and BF16 weights alone:
`native_gemm_warp_f16_cm8_sg8` and `native_gemm_warp_bf16_cm8_sg8`, the `-DCM8`
builds of `native_gemm_warp_f16.comp`, on a device whose only trusted f16 tile
it is and that can pin a subgroup of 8, the width DG2's XMX runs at. The BF16
one also needs an 8x8x16 bf16 tile and `VK_KHR_shader_bfloat16`; without them a
BF16 weight stays on the fma GEMM. One fixed 64x64 tile (16 subgroups, each
owning a 16x16 output) takes any shape the multi-row GEMV band (up to 16 rows)
does not take, reads the weight by address, so a streamed weight takes it too,
and writes nothing outside the output. An EXL3 prefill Linear dequantized to F16
takes it too where `exl3.prefill_coopmat` is on. `gemm.float_coopmat` off sends
the Linears back to the fma GEMM. A weight past the u32 addressing cap
(`kernels.vulkan.bda_chunk_elems` and `bda_chunk_bytes`) keeps the route it has
with the parameter off, and so does an MTP verify batch of up to 16 rows on a
mixture-of-experts model while `mmv_mw.moe_float` is on, since one-row decode
keeps its activations in f32. It is independent of `gemm.cm8`, whose builds need
a subgroup of 16 and take quantized weights too; with both on, this one takes
the F16 and BF16 Linears it covers. Each is turned off, with the reason in
`infr tune show` and the startup log, where the device has the 16x16x16 tile, no
usable 8x8x16 one, or cannot pin that parameter's subgroup. No table row sets
it.

The kernel's staging reads decide its speed. Where `k` is a multiple of 8 and
the weight offset even, the `_wr` builds (`-DWIDE_READS`) read four activations
and eight weights at a time; the other shapes keep the build that reads one
element a lane and waits for it, 24 times for every 32 of `k`.

Measured on an Arc A750 (Mesa ANV 26.3.3) on 2026-12-31 with ERNIE-4.5-0.3B F16:
`main` at `d413e9e4f` at its defaults, where `attn_flash.cm8` is on ("off"),
`168025441` (`measured/float-cm8-8` in `digitaloten/infr`) with the parameter
on, and llama.cpp `5090ef2`, run in turn. It is 1.43 to 1.56 times as fast on a
new prompt and 4 to 8% faster at depth:

| Shape          | off t/s | on t/s | llama.cpp t/s | on/off | on/llama.cpp |
| -------------- | ------- | ------ | ------------- | ------ | ------------ |
| `pp512`        | 7,590   | 11,851 | 12,401        | 1.56   | 0.96         |
| `pp2048`       | 7,375   | 10,513 | 9,681         | 1.43   | 1.09         |
| `pp512@d16384` | 1,564   | 1,684  | 1,562         | 1.08   | 1.08         |
| `pp512@d32768` | 871     | 907    | 830           | 1.04   | 1.09         |

Each figure is the mean of two runs. Without depth the order was off, on,
llama.cpp, llama.cpp, on, off after one discarded run of each, with six
repetitions a run. At depth it was llama.cpp, off, on, on, off, llama.cpp, with
four, and infr paused before each as long as llama.cpp took to restore its cache
([depth cells](../perf/benchmarking.md#depth-cells-start-from-an-idle-card)).
The first repetition of a run is dropped for both tools. llama.cpp's two `pp512`
runs are 10% apart (11,812 and 12,991); against the faster one the ratio is
0.91. The 1-minute load was 0.99 to 1.16 without depth, and fell from 4.7 to 1.4
over the runs at depth, after other work had ended. The commands, with 6 or 4
for `<reps>`, and `--rep-pause-ms` 23.6 and 49.4 for infr at the two depths:

```
INFR_DEV=Vulkan0 INFR_TUNE=gemm.float_cm8=<false|true> infr bench ERNIE-4.5-0.3B-PT-F16.gguf -p <P> -n 0 -d <depth> -r <reps> --json
llama-bench -m ERNIE-4.5-0.3B-PT-F16.gguf -ngl 999 -dev Vulkan0 -fa auto -p <P> -n 0 -d <depth> -r <reps> -o json
```

At depth attention takes most of the time, which this kernel does not touch: in
profiles of the timed prompt (`INFR_PROF_OPS=1`, two runs an arm) it is 81% of
the device time at 16,384 with the parameter off and 87% with it on, and 90% and
93% at 32,768.

`gemm.cm8` has builds for F16 and BF16 as well, at a subgroup of 16. On the same
card and model at `ac4acce21` they lose to the default kernels. Two runs an arm
in mirrored order, the first repetition dropped, 1-minute load 0.76 to 2.23:

| Shape          | default t/s | `gemm.cm8` t/s |
| -------------- | ----------- | -------------- |
| `pp512`        | 7,322       | 3,424          |
| `pp2048`       | 6,688       | 3,148          |
| `pp512@d16384` | 1,281       | 1,032          |

### `gemm.float_cm8_min_grid`

- **Type / default:** `0..=65536`, default `64`.

The fewest 64x64 tiles for which a Linear takes the kernel. In profiles of
`pp512`, `pp1024` and `pp2048` with the floor at 0 (two runs an arm; the off
arm's time includes its `splitk_reduce` pass), a grid of 32 tiles lost (`m` 512,
1024x256: 108 against 75 us a Linear), one of 64 tied (`m` 1024, the same
weight: 120 against 123), and the grids measured from 128 to 1,536 tiles won, by
1.41 to 2.06 times. Not measured: other models, other cards, and the speed on a
BF16 weight. The accuracy is in
[`gpu-tolerance/findings.md`](../testing/gpu-tolerance/findings.md#f16-prefill-on-the-8x8x16-tile-gemmfloat_cm8).

### `gemm.act_scale`

- **Type / default:** `{"off", "row"}`, default `"off"` everywhere.

Enables per-row power-of-two activation scaling before f16 casts in the
cooperative-matrix prefill GEMMs (`store_f16_row` on the pre-cast `*_ag` path,
max-only `row_scale_f16` on the staged `native_gemm`, `native_gemm_warp`,
`native_gemm_f16`, and `native_gemm_warp_f16` paths, with `splitk_reduce_srow`
and `*_srow` epilogues undoing the scale in f32; CPU emulation
`Act::F16RowScaled`). Quiet rows (`amax <= 65504`) keep `e = 0` and remain
bit-identical to `off`; loud rows scale by `2^-e` before the f16 cast so inputs
past `65504` stay finite instead of turning into `inf` / `NaN`. Opt-in
`gemm_warp.direct_a` and `gemm.cm8` remain unscaled; the coopvec GEMVs scale per
32-element block ([`gemv.coopvec`](gemv.md#gemvcoopvec)).

**Real-model dense `Op::Linear` activation loudness (2026-12-30):** measured on
the CPU reference (`infr_cpu::linear_tap`, `ForcedOn::CpuReference`,
`PrefillHead::LastOfChunk`) across three chat-templated prompts (when a chat
template is present), raw prompt 0, and 4 greedy decode steps per prompt (all
prefill rows on `<= 40`-token models below `10^9` dense `layers * ne * nff`
weights; 8–10 sampled rows spanning early, middle, and late positions on larger
models and long system-prompted templates, plus all 4 single-row decode steps).
No cached dense or MoE model's dense `Op::Linear` reached `65504`; peak across
all 25 tested files was `17,557.9` (`Qwen3-1.7B-Q4_K_M`, `ffn_down` row 0):

| Model                                      | Kind / layers    | `ffn_down` max \|x\| | `attn_output` max \|x\| | Overall max \|x\| | Where overall max occurs                        |
| ------------------------------------------ | ---------------- | -------------------: | ----------------------: | ----------------: | ----------------------------------------------- |
| `Qwen3-1.7B-Q4_K_M.gguf`                   | dense, 28L       |             17,557.9 |                   102.0 |          17,557.9 | `ffn_down`, chat0 prefill row 0                 |
| `Qwen3-8B-Q4_K_M.gguf`                     | dense, 36L       |             10,596.6 |                    36.7 |          10,596.6 | `ffn_down`, chat0 prefill row 0                 |
| `Qwen3-14B-Q8_0.gguf`                      | dense, 40L       |              7,247.6 |                    73.9 |           7,247.6 | `ffn_down`, chat0 prefill row 0                 |
| `gemma-3-12b-it-Q4_K_M.gguf`               | dense, 48L       |              7,074.3 |                   548.0 |           7,074.3 | `ffn_down`, chat0 prefill row 1                 |
| `Qwen3-0.6B-Q4_K_M.gguf`                   | dense, 28L       |              4,198.2 |                    50.4 |           4,198.2 | `ffn_down`, chat0 prefill row 0                 |
| `gemma-4-12b-it-Q4_K_M.gguf`               | dense, 48L       |              3,051.3 |                    21.9 |           3,051.3 | `ffn_down`, chat2 decode                        |
| `Ministral-3-3B-Instruct-2512-Q4_K_M.gguf` | dense, 26L       |              2,920.1 |                     5.3 |           2,920.1 | `ffn_down`, raw0 prefill row 0                  |
| `diffusiongemma-26B-A4B-it-Q4_K_M.gguf`    | MoE + dense, 30L |              2,886.0 |                    21.3 |           2,886.0 | dense `ffn_down`, chat0 prefill row 0           |
| `gemma-4-E2B-it-Q4_K_M.gguf`               | dense PLE, 35L   |                836.8 |                    22.1 |           1,915.1 | `per_layer_proj_in` (`1536×256`), chat2 row 25  |
| `ERNIE-4.5-0.3B-PT-Q4_K_M.gguf`            | dense, 18L       |              1,818.6 |                     8.2 |           1,818.6 | `ffn_down`, raw0 prefill row 0                  |
| `Ternary-Bonsai-8B-Q2_0_g64.gguf`          | dense, 36L       |              1,201.0 |                    58.1 |           1,201.0 | `ffn_down`, chat0 prefill row 2                 |
| `Llama-3.2-1B-Instruct-Q8_0.gguf`          | dense, 16L       |              1,161.3 |                     3.4 |           1,161.3 | `ffn_down`, chat0 prefill row 0                 |
| `ggml-model-i2_s.gguf` (BitNet 2B-4T)      | dense SubLN, 30L |                826.5 |                   107.8 |             826.5 | `ffn_down`, chat2 decode                        |
| `SmolLM3-3B-Q4_K_M.gguf`                   | dense, 36L       |                677.4 |                     8.9 |             677.4 | `ffn_down`, chat0 prefill row 0                 |
| `qwen2.5-0.5b-instruct-q4_k_m.gguf`        | dense, 24L       |                439.2 |                    10.4 |             439.2 | `ffn_down`, chat0 prefill row 0                 |
| `gemma-3-1b-it-Q4_K_M.gguf`                | dense, 26L       |                369.3 |                    81.9 |             369.3 | `ffn_down`, chat0 prefill row 0                 |
| `gpt-oss-20b-MXFP4.gguf`                   | MoE 32x4, 24L    |                    — |                    26.8 |             244.4 | `lm_head` decode (`attn_qkv` 206.7)             |
| `Qwen3.5-4B-Q4_K_M.gguf`                   | dense, 32L       |                167.5 |                    49.2 |             167.5 | `ffn_down`, chat0 prefill row 2                 |
| `ERNIE-4.5-21B-A3B-PT-Q4_K_M.gguf`         | MoE 64x6, 28L    |                156.5 |                    25.4 |             156.5 | shared-expert `ffn_down`, chat1 prefill row 22  |
| `Qwen3.6-35B-A3B-UD-Q4_K_M.gguf`           | MoE 256x8, 40L   |                152.0 |                    69.2 |             152.0 | shared-expert `ffn_down`, chat0 prefill row 1   |
| `Qwen3-30B-A3B-Q4_K_M.gguf`                | MoE 128x8, 48L   |                    — |                    15.1 |              89.6 | `lm_head` decode                                |
| `Ternary-Bonsai-2.5-27B-PQ2_0.gguf`        | dense, 64L       |                  9.3 |                     9.9 |              78.6 | DeltaNet gate (`5120×48`), chat0 prefill row 0  |
| `Qwen3.5-0.8B-Q4_K_M.gguf`                 | dense, 24L       |                 74.4 |                    40.4 |              74.4 | `ffn_down`, chat0 prefill row 0                 |
| `LFM3-1.7B-Q4_K_M.gguf`                    | dense, 24L       |                 41.5 |                  <=15.2 |              41.5 | `ffn_down`, raw0 decode                         |
| `Ternary-Bonsai-2-2B-Q2_0.gguf`            | dense, 24L       |                 10.2 |                     6.7 |              33.7 | DeltaNet gate (`2048×16`), chat0 prefill row 19 |

Notes: `—` indicates routed-only MoE models whose expert down projections run
through `Op::MoeFfn` (int8-quantized on Vulkan with integer block sums) rather
than `Op::Linear`; `ERNIE-4.5-21B-A3B` layer 0 dense `ffn_down` peaked at `12.8`
(below its shared-expert `156.5`). `gemma-4` reports the larger of its SWA and
global attention outputs (`16.0` / `22.1` on E2B, `16.0` / `21.9` on 12B).
`LFM3-1.7B` shares `(2048, 2048)` across `attn_q`, `attn_output`, and shortconv
out projections (`15.2` is the maximum across all `2048×2048` ops). Every tested
model's dense `Op::Linear` inputs stayed at least `3.7x` below `65504`.

**RX 7900 XTX under RADV (`496e11caa`, 2026-12-30):** ABBA (`off`, `row`, `row`,
`off`) on `Vulkan0` (Mesa RADV 26.3.3-arch1.1, Linux `7.3.11-arch1-2`,
`infr bench -n 0 -r 3 --dev Vulkan0 --config /dev/null --json` under
`gatr perf`, load `5.47` -> `1.26`):

| Model, cell                  | `off` t/s          | `row` t/s          | Mean `off` | Mean `row` | `row` / `off` |  Delta |
| ---------------------------- | ------------------ | ------------------ | ---------: | ---------: | ------------: | -----: |
| Qwen3-8B-Q4_K_M pp24         | 1328.12, 1343.89   | 1273.91, 1274.60   |    1336.01 |    1274.26 |         0.954 | -4.62% |
| Qwen3-8B-Q4_K_M pp512        | 4104.02, 4083.88   | 4050.52, 4042.70   |    4093.95 |    4046.61 |         0.988 | -1.16% |
| Qwen3-8B-Q4_K_M pp2048       | 3912.22, 3908.25   | 3912.41, 3907.76   |    3910.24 |    3910.09 |         1.000 | -0.00% |
| Qwen3-8B-Q4_K_M pp512@d16384 | 2015.31, 2006.71   | 2007.57, 1996.05   |    2011.01 |    2001.81 |         0.995 | -0.46% |
| Qwen3-8B-Q4_K_M pp512@d32768 | 1287.81, 1281.03   | 1286.89, 1285.38   |    1284.42 |    1286.14 |         1.001 | +0.13% |
| Qwen3-1.7B-Q4_K_M pp24       | 3033.70, 3043.77   | 2873.64, 2868.60   |    3038.74 |    2871.12 |         0.945 | -5.52% |
| Qwen3-1.7B-Q4_K_M pp512      | 15607.99, 15587.71 | 15279.84, 15238.06 |   15597.85 |   15258.95 |         0.978 | -2.17% |
| Qwen3-1.7B-Q4_K_M pp2048     | 16732.65, 16851.51 | 16698.01, 16751.85 |   16792.08 |   16724.93 |         0.996 | -0.40% |

Long prefills and depth runs (`pp2048`, `pp512@d16384`, `pp512@d32768`) are flat
within `0.5%`; `pp512` loses `-1.16%` on 8B and `-2.17%` on 1.7B, and the short
`pp24` prompt (`BM=32` split-K, where `store_f16_row` and `splitk_reduce_srow`
add per-row reduction overhead) loses `-4.62%` on 8B and `-5.52%` on 1.7B.
`gemm.act_scale` remains `off` by default pending RX 9060 XT and AMD Windows
timing and deciding whether to skip row-scaling on bounded RMSNorm inputs for
short prompts.

### `gemm_proj.warp_min_m`

- **Type / default:** `1..=usize::MAX`, default `768`.

Fewest rows (`m`) that take the 8-warp `BN=256` f16 projection GEMM
(`native_gemm_warp_f16`) over the 64x64 `native_gemm_f16`, where
`out_f % 256 == 0`.

## Cooperative-matrix warp tiles and split-K (`gemm_warp.*`, `split_k.*`)

- **`gemm_warp.enabled`:** `bool`, default `true`. Enables the coopmat warp-tile
  prefill GEMM builds (`native_gemm_warp_*`, `A_GLOBAL`, direct-A, split-K, and
  the f16 projection warptile); `false` falls back to the 64x64
  cooperative-matrix tiles (or `matmul_mmq_q4k` for `Q4_K`).
- **`gemm_warp.bm32_max_m`:** `0..=256`, default `24`. Max token rows `m`
  selecting the `BM=32` coopmat warp-GEMM tile over `BM=64` (`0` disables
  `BM=32`).
- **`gemm_warp.bm16_max_m`:** `0..=256`, default `16`. Max token rows `m`
  selecting the `BM=16` coopmat warp-GEMM tile over `BM=32` within the `BM=32`
  band (`0` disables `BM=16`).
- **`gemm_warp.wide_min_grid`:** `0..=65536`, default `128`. Minimum `BN=256`
  tile grid count before taking the wide `BN=256` warp-GEMM tile instead of
  narrow `BN=128`.
- **`gemm_warp.wide_tile`:** `bool`, default `false` (`BN=128` beats `BN=256` on
  RDNA3). Enables the wide `BN=256` `A_GLOBAL` coopmat warp-GEMM tile when its
  grid reaches `gemm_warp.wide_min_grid`. Only `Q4_K`'s wide `BN=256` `A_GLOBAL`
  build uses `-DBK64W` (double K stage, half the barriers: `+14%` on
  Qwen3.5-4B-UD-Q4_K_XL, `pp512` `3811` -> `4330 t/s`, RX 7900 XTX, `51a35c81`;
  `Q5_K`, `Q6_K`, and `Q8_0` were slower with it at `4000` vs `4330 t/s`).
- **`gemm_warp.direct_a`:** `bool`, default `false`. Fuses the `store_f16` pass
  into the coopmat warp GEMM by reading f32 activations directly and casting to
  f16 in shared memory.
- **`gemm_warp.q5_0_ag`:** `bool`, default `false`; built-in row
  `radv-rdna3-dense-q5-0-ag` turns it on for discrete RDNA3 under Mesa RADV.
  Enables the Q5_0 A_GLOBAL warp tiles (`native_gemm_warp_q5_0_ag`, `_n128_ag`,
  `_sk_ag`) for Q5_0-weight prefill Linears; off keeps the staged narrow tile
  (`native_gemm_warp_q5_0` / `_n128`, f32 A staged in shared memory). The
  A_GLOBAL narrow and split-K tiles are bit-identical to the staged narrow tile
  (same BK=64 and MMA order, the activations already rounded to f16 in both;
  `warp_q5_0_ag_matches_the_staged_tile_and_host` asserts `_n128_ag` bitwise
  against `_n128` at `m = 256`, `k = 512`, `n = 256`, and `_sk_ag` against the
  host L2 bound; the wide `_ag`, BN=256 / BK=32, is not compared). A_GLOBAL
  drops the As stage and its LDS/occupancy cost, as for the Q4_K/Q6_K/Q8_0
  A_GLOBAL family. Measured at DiffusionGemma's dense FFN-down shape (`m = 256`,
  `k = 2112`, `n = 2816`, 17 steady-step calls = 16 dense FFN down + the fused
  self-conditioning down): staged `native_gemm_warp_q5_0_n128` 197.6 µs average
  a call (3.36 ms/step) against the split-K A_GLOBAL `_sk_ag` 72.1 µs plus
  `splitk_reduce` 5.8 µs (1.33 ms a step). End-to-end ABBA on the 26B Q4_K_M
  (2026-12-31, RX 7900 XTX RADV 26.3.3,
  `INFR_TUNE_DISABLE=radv-rdna3-dense-q5-0-ag`): in-step parallel 2606.1/2596.4
  vs 2570.7/2561.6 t/s (ops runs) and 2626.2/2618.1 vs 2597.8/2584.1 t/s (stage
  runs), gen128 27.1/27.0 vs 26.8/26.7 t/s, whole-run device total 4.76/4.76 vs
  4.81/4.81 s; dense q/k/v/o + FFN rows 18.89 → 17.01 ms/step. Parity:
  `warp_q5_0_ag_matches_the_staged_tile_and_host` (and
  `q5_0_ag_switch_gates_the_fused_split_k_fallback` for the routing switch). The
  Q5_0 `dqblk` rewrite (2027-01-01, bit-identical) then cut the same FFN-down
  call to 70.8 µs in the 26B decode profile (81.8 µs before;
  `dense_m256_projection_bench` direct arm 76.5/76.9 → 63.9/63.9 µs a call) and
  the decode-side `native_idm_q5_0` from 169.5 to 152.8 µs a call; the numbers
  are under "Dense projections at `m = 256`" below. Measured on that card and
  driver only; other devices keep the staged tile through the row gate.
- **`split_k.fixed_grid`:** `0..=usize::MAX`, default `128`. Coopmat prefill
  GEMM splits K when the plain tile grid has fewer than this many workgroups
  (the window's floor).
- **`split_k.fill_per_cu`:** `0..=u32::MAX`, default `4`. Workgroups per compute
  unit the split-K window widens to when `split_k.scale_by_cu` is on.
- **`split_k.scale_by_cu`:** `bool`, default `false`; `amd-proprietary-split-k`
  turns it on for `AMD_PROPRIETARY`. Widens the split-K window with the
  compute-unit count.
- **`split_k.min_k`:** `128..=65536`, default `1024`. Smallest input width `k`
  eligible for coopmat prefill GEMM split-K.
- **`split_k.max_splits`:** `1..=32`, default `8`. Maximum K splits for the
  coopmat prefill GEMM (`1` disables split-K).
- **`split_k.min_k_per_split`:** `0..=65536`, default `0`. Smallest per-split
  depth `k / splits` a coopmat prefill GEMM whose plain tile grid is above half
  the split-K window may split to; a grid at or below half the window is exempt
  from this gate (the other split-K conditions still apply), and `0` accepts
  every split. The gated band is grids in `(window / 2, window)`, so it scales
  with the row's window.

### Dense projections at `m = 256` (DiffusionGemma 26B, 2026-12-31; Q5_0 2027-01-01)

`gemm_bench dense_m256_projection_bench` on the RX 7900 XTX (RADV, Mesa 26.3.3)
gives one row per profiled DiffusionGemma dense shape. It drives the recorder
arms directly — `matmul_native_f16a` (the A_GLOBAL narrow tile, Q5_0's included)
and `matmul_native_splitk` with the device's `split_k_splits` — which pins the
kernel each arm measures, not the adapter's tuning gate: on a device whose row
keeps Q5_0 staged, the `q5_0_ffn_down` direct arm still measures the A_GLOBAL
build while production takes the staged tile. Numbers are µs a call, two warm
runs; the second column is the split-K arm where the plan splits (`splits` > 1,
so a shape whose plan returns 1 prints no split-K row):

| Shape (`k × n`, dtype)           | N    | direct A_GLOBAL | split-K (splits) |
| -------------------------------- | ---- | --------------: | ---------------: |
| `q4k_kv` 2816×2048 Q4_K          | 2048 |           159.6 |  130.0–136.5 (4) |
| `q6k_kv` 2816×2048 Q6_K          | 2048 |           178.3 |  122.4–123.5 (4) |
| `q4k_q_swa` 2816×4096 Q4_K       | 4096 |           187.0 | — (`splits` = 1) |
| `q4k_ffn_gate_up` 2816×4224 Q4_K | 4224 |           170.7 | — (`splits` = 1) |
| `q4k_q_full` 2816×8192 Q4_K      | 8192 |           224.4 | — (`splits` = 1) |
| `q4k_o_swa` 4096×2816 Q4_K       | 2816 |           135.2 |  120.0–122.2 (2) |
| `q4k_o_full` 8192×2816 Q4_K      | 2816 |           237.5 |  233.3–235.5 (2) |
| `q5_0_ffn_down` 2112×2816 Q5_0   | 2816 |       63.9–70.7 | — (`splits` = 1) |
| `q8_0_ffn_down` 2112×2816 Q8_0   | 2816 |            60.9 | — (`splits` = 1) |

**Q5_0 `dqblk` load-packed (measured 2027-01-01):** the Q5_0 `dqblk`
(`native_decode.glsl`) now pulls its 16-byte `qs` body as one `rw4` quad and
extracts each nibble with `bitfieldExtract`, replacing the byte-at-a-time
32-iteration loop. The decode is bit-identical — the new ignored GPU guard
`q5_0_dqblk_copies_the_host_dequant_bit_for_bit`
(`tests/q5_0_dequant_parity.rs`) compares every element's `f32::to_bits` against
`dequant_block` over 3-, 9- and 24-block buffers, covering both `rw4` arms and
the last block of an odd-count buffer. The `q5_0_ffn_down` row above is
re-measured with it on two release builds (parent and this change), same card
and driver, in new/old/new order: direct A_GLOBAL old 76.5/76.9 → new 63.9/63.9
µs a call (two warm runs each; six new-arm runs 63.9–70.7 µs; one new-arm run
was discarded whole as an outlier — its Q5_0 read 129.6 µs beside a 124.8 µs
Q8_0 row that reads 59–65 in every other run). No split-K row prints for the
shape at the current depth gate (`splits` = 1, see below). Two profiles of the
26B Q4_K_M decode (`INFR_PROF_OPS=1 INFR_PROF_OP_SHAPES=1 INFR_SEAM_REPLAY=0`,
`-p 0 -n 128 -r 1`), old against new: `native_gemm_warp_q5_0_n128_ag` 81.8 →
70.8 µs a call (848 calls), and the MoE decode side `native_idm_q5_0` 169.5 →
152.8 µs (64 calls). End-to-end `infr bench -p 0 -n 128 -r 3` in the same
new/old/new order: run 1 new gen128 30.7/30.7, run 2 old 30.6/30.6, run 3 new
30.7/30.6 t/s; in-step parallel run 1 new 2948.4/2944.8, run 2 old
2934.3/2935.5, run 3 new 2947.4/2940.4 t/s — the dense Q5_0 calls are too small
a share of the step for that to leave a visible mark on gen128.

The split-K plan splits any plain narrow grid below the window
(`narrow_grid < split_k.fixed_grid` with `scale_by_cu` off; 128 here): at
`m = 256` that keeps the 4-way split on the 64-workgroup `n = 2048` shapes. The
at-or-below-half band (grids `<= window / 2`, 64 workgroups here) is exempt from
the depth gate, while a half-filled grid above half the window (65–127
workgroups) requires `k / splits >= split_k.min_k_per_split`, which
`radv-rdna3-split-k-depth` sets to 1152 on discrete RDNA3 under RADV: the
88-workgroup `n = 2816` shapes at `k = 2112` (2 splits, 1056 each) take the
direct A_GLOBAL tile, while `k = 4096` (2048 a split) and `k = 8192` keep their
2-way split. DiffusionGemma 26B Q4_K_M ABBA (2027-01-01, 44 profiled decode
steps an arm, 0 vs 1152): gen128 29.9/29.9 vs 30.2/30.2 t/s, in-step parallel
2871.4/2868.0 vs 2895.2/2900.9 t/s, whole-run device total 4.36/4.37 vs
4.32/4.32 s (68,116 vs 66,568 dispatches), steady-step device time 86.98/86.90
vs 86.04/85.87 ms. The 31 dense calls the gate touches are each slower at 1152
(`n128_ag` 82.0 µs against `sk_ag` 71.3 + `splitk_reduce` 6.0 for the 17 Q5_0
calls, 67.4 against 57.0 + 6.0 for the 14 Q8_0), so dense `native_gemm_warp`
plus `splitk_reduce` is flat, 24.51 vs 24.53 ms/step, with the 31
`splitk_reduce` dispatches a step gone; the ~1 ms/step difference in the MoE
expert rows (gate_up 17.03 → 16.54, expert_down Q5_0 5.77 → 5.48, Q8_0 4.42 →
4.25) is run-to-run drift, since MoE expert GEMMs never consult `split_k_plan`.
Qwen3-0.6B and Qwen3-1.7B have no shape in the band at `m = 512`/`1024` (their
splits all sit on 64-workgroup grids) and every prefill cell stays within noise;
gemma-3-1b's 72-workgroup `6912×1152` down keeps its 4-way split (1728 a split)
and only its `1024×1152` o projection (256 a split) goes direct, 32.1 vs 23.6 +
7.2 µs a call = +0.03 ms on a 25.4 ms step. A 2048 floor was measured and
declined: it drops gemma-3-1b's down split and costs −7.3% at pp512@d0.

**BM=128 row tile (declined):** `native_gemm_warp -DBM128` (`WM 64`, 4×2
accumulator fragments a warp) was built for Q4_K/Q5_K/Q6_K/Q8_0 A_GLOBAL and
Q5_0 staged and measured bitwise equal to BM=64, but slower nearly everywhere:
at the same shapes, BM=64 → BM=128 µs a call: `q4k_kv` 161.5 → 234.8, `q6k_kv`
153.2 → 206.4, `q5_0_ffn_down` 202.0 → 331.6, `q8_0_ffn_down` 56.5 → 142.4,
`q4k_o_swa` 114.7 → 168.7, `q4k_o_full` 206.1 → 339.1, `q4k_q_full` 196.4 →
221.1; only `q4k_q_swa` (161.5 → 155.9) and `q4k_ffn_gate_up` (148.7 → 144.0)
edged ahead by 3%. The doubled row tile halves the workgroup grid (32 workgroups
at `n = 2048` on 48 WGPs) and doubles the accumulator fragments per warp, the
same occupancy cost the wide BN=256 tile pays. No BM=128 build is kept.

**Int8 coopmat route on the dense projections (declined):** with
`INFR_TUNE=gemm_i8cm_kq.enabled=true` on the same card, the 26B Q4_K_M's dense
FFN-down Q5_0 gained (196 → 127 µs a call) but the route's activation
quantization cost 121 `quant_q8` and 60 `gelu_mul_fused_q8` dispatches (about 1
ms a step, replacing 104 `store_f16`), and the int8 tiles lost on the Q4_K/Q8_0
split-K shapes (`4096×2816` 102 → 131 µs, `2112×2816` Q8_0 57 → 125 µs,
`2816×8192` 209 → 286 µs); whole-run end to end it was flat to worse: gen128
26.5 vs 27.0 t/s, in-step parallel 2540.0 vs 2587.3 t/s. Its Q5_0 win is
superseded by the Q5_0 A_GLOBAL build above, which keeps f16 activations. No
RADV row sets `gemm_i8cm_kq.enabled` (see that section for the earlier Qwen3
measurement).

**LM head at `m = 256` (measured 2026-12-31):** the bench also carries the
canvas LM-head shapes (`q6k_lm_head` 2816×262144 — the 7.6 ms/step row — plus a
narrower-`N`, wider-`k` and Q4_K variant). Two changes landed and two levers
were declined:

| Shape (`k × n`, dtype)          | N      | baseline µs | swizzled µs | TF (swizzled) |
| ------------------------------- | ------ | ----------: | ----------: | ------------: |
| `q6k_lm_head` 2816×262144 Q6_K  | 262144 |      8122.4 |      6985.5 |         54.11 |
| `q6k_lm_head_n24576` 2816×24576 | 24576  |       717.2 |       640.3 |         55.34 |
| `q6k_lm_head_k4096` 4096×262144 | 262144 |     10034.2 |      8443.6 |         65.11 |
| `q4k_lm_head` 2816×262144 Q4_K  | 262144 |      5509.3 |      4665.1 |         81.02 |

- **Workgroup-grid swizzle (landed, in `native_gemm_warp.comp`):** `tile_coords`
  walks the M tiles of one N column consecutively in groups of four, so the four
  64-row tiles of `m = 256` stream one weight column in the same L2 window (the
  LM head's 605 MB weight is fetched from DRAM once instead of four times). The
  LM-head rows above are 11–16% faster. The nine dense shapes above, from the
  same two bench runs as the table, moved between −6.8% (`q6k_kv` split-K 139.8
  → 130.3) and +2.8% (`q4k_ffn_gate_up` 188.3 → 193.5): `q4k_q_swa` 209.2 →
  200.5 and `q8_0_ffn_down` 68.3 → 65.5 (−4.1%) also fell, the rest (e.g.
  `q4k_kv` 157.5 → 159.2, `q4k_q_full` 246.2 → 252.7) stayed within ±3%. The map
  is a bijection over the tile grid, so each output's accumulation is unchanged.
- **Direct output write (landed, `with_padded_dst`):** an Output whose rows are
  a whole 64-row pad (the 256-row `sc_ping` slot) is now written directly
  instead of through the pooled padded temp plus `copy_buffer`. On
  DiffusionGemma that removes one 268 MB copy a step (571/568 µs measured) and
  leaves the f32 logits written once; over the whole run the dispatches fall
  68,213 → 68,163 (the 50 `copy_buffer` calls).
- **Softcap epilogue fold (landed, `kernels.vulkan.fuse_softcap` /
  `INFR_FUSE_SOFTCAP`, on by default):** the DiffusionGemma LM head's
  `Linear(logits) → Softcap(x = logits, dst = logits)` pair folds into the
  `native_gemm_warp_*_n128_ag_softcap` builds (`-DSOFTCAP` on the plain BM=64
  A_GLOBAL n128 tile and its `_fa`/`_srow` twins: `cap · tanh(y / cap)` over the
  stored tile). Other routes (wide, `_direct`, split-K, BM=16/32, float weights,
  non-warp fallbacks, and the opt-in ternary formats) keep the split pair. ABBA
  (`INFR_FUSE_SOFTCAP=0|1`, OFF/ON/ON/OFF, one release binary built before the
  final-tree Q2_0/PQ2_0 predicate exclusion, which leaves the measured Q6_K
  route and its shader unchanged) on the 26B Q4_K_M: in-step parallel
  2837.1/2824.2 vs 2844.2/2842.0 t/s, gen128 29.6/29.4 vs 29.6/29.6 t/s, device
  total 4.42/4.45 vs 4.41/4.41 s, dispatches 68,166 vs 68,116. Op rows: off
  `native_gemm_warp_q6k_n128_ag` 361.3/364.5 ms over 50 calls (7.2–7.3 ms) plus
  `softcap` 26.6/26.6 ms over 53 calls (502.0/501.3 µs); on
  `native_gemm_warp_q6k_n128_ag_softcap` 371.1/371.9 ms over 50 calls (7.4 ms)
  plus `softcap` 158.2/41.8 µs over the 3 remaining prefill calls. The epilogue
  costs the GEMM ~0.15–0.2 ms/step and removes the 0.55 ms/step standalone pass.
- **Wide BN=256 tile (declined):** `INFR_TUNE=gemm_warp.wide_tile=true`
  (`native_gemm_warp_q6k_ag`, BK=32) is slower on every LM-head row:
  `q6k_lm_head` 8122 → 10381 µs, `q6k_lm_head_k4096` 10034 → 16024,
  `q4k_lm_head` 5509 → 6908, `q6k_lm_head_n24576` 717 → 830, and `q4k_q_full`
  246 → 585. Its 8 accumulators a warp cost more occupancy than the wider tile
  saves. No row sets `gemm_warp.wide_tile`.
- **Int8 coopmat Q6_K route (declined):** `INFR_TUNE=gemm_i8cm_kq.enabled=true`
  runs the 2816→262144 LM head as `native_gemm_i8cm_q6k_l` at 8.25 ms/step
  against 7.34 ms for the f16 warp tile, and the route's activation quantize
  adds 1.21 ms/step (`quant_q8` 121 calls 13.1 µs vs 0.38 ms/step, 31 calls).
  Whole run: gen128 27.9 vs 28.9 t/s, in-step parallel 2677.0 vs 2770.9 t/s,
  device total 4.67 vs 4.52 s (final binary: 28.4 vs 29.4 t/s, 4.62 vs 4.45 s).
  Q6_K's in-shader dequant is not cheaper on the int8 tile, and the int8 WMMA
  peak equals f16's, so there is no ceiling to reach either. No RADV row sets
  `gemm_i8cm_kq.enabled`.
- **Left open:** the LM head is still at ~7.3 ms against its 3.1 ms f16 compute
  floor, dequant-bound like the dense tiles (the Q4_K LM-head row at 4.67 ms /
  81 TF shows the format is the limit); see
  [diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md) S6
  and S7.

## Int8, BF16, and FP8 cooperative-matrix prefill GEMMs

### `gemm.i8_coopmat_q8`

- **Type / default:** `bool`, default `false`.

Turns on the int8 cooperative-matrix `Q8_0` prefill GEMM
(`native_gemm_i8cm_q8_0`) where `caps.i8_coopmat` holds and the
accumulator-layout probe recognised the driver's layout.

### `gemm_i8cm_kq.enabled` and `gemm_i8cm_kq.l_fill_per_cu`

- **`gemm_i8cm_kq.enabled`:** `bool`, default `false`. Built-in row
  `amd-proprietary-i8cm-kq` turns it on under `AMD_PROPRIETARY`, and
  `amd-proprietary-rdna4-i8cm-kq-off` turns it back off on RDNA4 there.

Turns on `native_gemm_i8cm_kq` for `Q2_K`–`Q6_K`, `Q2_0`, `PQ2_0`, `IQ4_NL`,
`IQ4_XS`, `Q8_0`, `Q4_0`, and `Q4_1` weights, requiring `caps.i8_coopmat` and
`i8cm_kq_ready`. Uncovered shapes fall back to the f16 coopmat GEMM (or `mmq`
for `Q4_K` where no warp tile fits); for `Q8_0`, `gemm_f8cm.enabled` and
`gemm.i8_coopmat_q8` take precedence when on.

- **RX 7900 XTX, AMD Windows (2026-11-15):** Qwen3-1.7B `Q4_K_M` `pp512` rose
  from `7580.6`/`7504.5` to `11901.5`/`11869.9 t/s`.
- **RX 9060 XT, AMD Windows 26.11.2 (`Q2_0`, 2026-12-23):** Ternary-Bonsai-8B
  `Q2_0_g64` (1089-token prompt), 64x64 `native_gemm_q2_0` vs `gemm_i8cm_kq` vs
  f16 warp (`gemm.q2_warp`): prefill KL max `3.70e-5` vs `1.54e-2` (mean
  `9.28e-7` vs `2.76e-4`); `pp512@d0` `942` vs `2507` vs `2576 t/s`.
- **RX 7900 XTX, Mesa RADV 26.3.1 (2026-12-02):** layout probe arms and
  `i8cm_kq_matches_its_decomposition` passes (`3.79e-8` to `4.46e-8`), but loses
  prefill: `pp512` falls from `14,721`–`14,829` to `13,012`–`13,141 t/s` on
  Qwen3-1.7B `Q4_K_M` (`-11.5%`) and `3,258`–`3,279` to `3,007`–`3,017` on
  Qwen3-8B `Q6_K` (`-7.5%`). No RADV row sets it.
- **RX 9060 XT, Mesa RADV 25.3.5 (`_gfx12` builds, `5ac0d13f`, 2026-11-30):**
  RDNA4 blocks its accumulator fragments (`8*(l>>4) + i`) vs RDNA3 interleaving
  (`2*i + (l>>4)`). Qwen3-1.7B `Q4_K_M` `pp2048` (`-r 10`, A B B A A B B A) mean
  `7885.7` (off) vs `7937.1 t/s` (`+0.65%`, within 2–3% higher sclk); no RADV
  row sets it.

- **`gemm_i8cm_kq.l_fill_per_cu`:** `0..=u32::MAX`, default `2`. Workgroups per
  compute unit the large tile (`I8cmTile::L`, 128x128) must reach before it is
  taken over the medium tile (`I8cmTile::M`, 64x64). On Qwen3-1.7B `pp512` under
  AMD Windows (2026-11-15): fused gate/up `417.1 us` (L) vs `491.6 us` (M);
  2048-wide projections `103.6` vs `101.5 us`; `ffn_down` `347.6`/`304.7` vs
  `354.7`/`298.8 us` (`Q6_K`/`Q4_K`); 1024-wide K/V `101.4` vs `64.2 us`.

### `gemm_bf16cm.enabled`, `gemm_f8cm.enabled`, `gemm_f8cm.coopmat2`

- **`gemm_bf16cm.enabled`:** `bool`, default `false`. Opt-in native bfloat16
  cooperative-matrix prefill GEMM (`native_gemm_warp -DBF16CM`), gated on
  `caps.bf16_coopmat`.
- **`gemm_f8cm.enabled`:** `bool`, default `false`. Opt-in experimental FP8
  (E4M3) cooperative-matrix `Q8_0` prefill GEMM (`native_gemm_f8cm_q8_0`), gated
  on `caps.f8_coopmat`.
- **`gemm_f8cm.coopmat2`:** `bool`, default `false`. Opt-in
  `VK_NV_cooperative_matrix2` in-fragment descale epilogue
  (`native_gemm_f8cm_cm2_q8_0`, `native_gemm_f8cm_cm2_q8_0_n128`, built from
  `native_gemm_f8cm_q8_0.comp -DUSE_CM2`), gated on
  `caps.f8_coopmat && caps.coopmat2 && gemm_f8cm.enabled`. With `caps.coopmat2`
  the same switch also selects the workgroup-scope builds of other GEMMs, each
  beside the parameter that turns its plain form on: F16 (`native_gemm_cm2_f16`,
  `gemm.float_coopmat`), `Q4_K` and `Q6_K` at the medium tile
  (`native_gemm_i8cm_cm2_*`, `gemm_i8cm_kq.enabled`) and their expert banks
  (`moe.coopmat_experts`). Those read no fragment layout, so they need no int8
  layout probe. The BF16 build (`native_gemm_cm2_bf16`) has no route yet. None
  has run on hardware: no device here passes `caps.coopmat2`.
- **Native FP4 (`E2M1`) cooperative-matrix GEMM:** blocked on the shader
  toolchain (`GL_EXT_float_e2m1` forbids buffer/shared memory and glslang
  rejects `coopmat<floate2m1_t, ...>`; see
  [`perf/playbook.md`](../perf/playbook.md), "Why no 8-bit operand swap wins").

## Non-coopmat MMQ, dp4a, and wide tiles

### `gemm.mmq`

- **Type / default:** `bool`, default `true`.

Turns on the non-coopmat tier's dense dp4a prefill GEMM (`native_gemm_mmq_*`
tile, `NcGemm::Mmq`) and the coopmat tier's `Q4_K` `matmul_mmq_q4k` arm. Off, a
`Linear` the non-coopmat tier would give that tile takes `gemm.kq_fma` where its
plan covers the shape, else the fma warptile or the scalar GEMV; the coopmat
tier's `Q4_K` `Linear` keeps `native_warp_gemm`. `gemm.mmq_fallback = false`
turns the whole non-coopmat tier off.

### `gemm.mmq_fallback`

- **Type / default:** `bool`, default `true`.

Turns on the non-coopmat tiled prefill GEMM tier: `false` turns off all three of
its tiles (the dp4a `mmq`, the fp32 K-quant `kq_fma`, and the fma warptile),
and, in the check that decides whether a prefill is f32-only, a `Linear` no
longer counts as int8 for want of the `mmq` tile. Unlike `gemm.mmq` (which only
removes the coopmat `Q4_K` `matmul_mmq_q4k` arm and the non-coopmat `mmq` tile),
this disables the entire non-coopmat tiled prefill tier.

### `gemm.mmq_lo@<format>`

- **Type / default:** `bool` per format (the 18 `MMQ_DTYPES`: `q4_k`, `q6_k`,
  `q2_k`, `q3_k`, `q5_k`, `q8_0`, `q4_0`, `q5_0`, `q4_1`, `q5_1`, `iq4_nl`,
  `iq4_xs`, `iq2_s`, `iq3_s`, `mxfp4`, `nvfp4`, `q2_0`, `pq2_0`). Default
  `false` for all 18 formats.
  - Integrated Intel Xe1 under Mesa ANV: `intel-xe-lp-anv-integrated-mmq-lo`
    turns `gemm.mmq_lo = true` (gemma-3's Int8 row fails on one code), and
    `intel-xe-lp-anv-integrated-mmq-lo-q2-off` turns `@q2_0` and `@pq2_0` back
    off (`+41.6%` to `+50.5%` on Bonsai `Q2_0`/`PQ2_0` `pp512`).
  - Discrete Intel Xe1 under Mesa ANV: `intel-xe1-discrete-gemm-mmq-lo` turns on
    the 16 formats other than `@q2_0` and `@pq2_0` (for the deep Qwen3 tolerance
    test, [`internals/int8-activations.md`](../internals/int8-activations.md),
    "Two int8 codes per activation").

Decides whether the non-coopmat tier's int8 prefill GEMMs run on two int8 codes
per activation (~16-bit activation precision at the cost of a second int8 dot).
Formats with a `-DACT_LO` build read both codes in one dispatch; seven formats
without a fused `native_gemm_mmq_lo_spv` build (`Q2_K`, `Q3_K`, `IQ4_NL`,
`IQ2_S`, `IQ3_S`, `MXFP4`, `NVFP4`) run the GEMM twice (`Q4_0` and `IQ4_XS` now
have fused builds). Under `@q8_0` a Q8_0 `Linear` that `mmv_mrow.untiled_int8`
sends to the int8 multi-row GEMV takes two codes as well ([`gemv.md`](gemv.md)).
Cooperative-matrix devices, decode GEMVs, and routed-expert GEMMs do not read
it.

**Arc A750 measurements (Mesa ANV 26.3.3, 2026-12-27 to 2026-12-28):** comparing
previous defaults `A` (`64c810e43`, `dp4a_kq=true`, `mmq_wide=off`,
`mmq_lo=false`), base two-pass `B`, fused `C` (`4e794b7c2` for `Q4_0` Run 4,
`ae6d2411d` for Run 5 and `IQ4_XS`), and `llama.cpp`:

- `Qwen3-0.6B Q4_0`: `pp512@d0` `A 8,017.09`, `B 4,800.06`, `C 6,430.49`,
  `llama.cpp 9,055.74` (`C/B 1.340x`, `C/A 0.802x`; llama.cpp counted medians
  `9,260`/`9,249`); `pp2048@d0` `A 6,451.68`, `B 4,087.57`, `C 5,343.39`,
  `llama.cpp 6,772.93` (`1.307x`/`0.828x`); `pp512@d16384` `A 820.41`,
  `B 792.60`, `C 812.58`, `llama.cpp 941.71`; `pp512@d32768` `A 390.32`,
  `B 367.95`, `C 375.97`, `llama.cpp 495.95`.
- `Qwen3-0.6B IQ4_XS`: `pp512@d0` `A 7,638.65`, `B 4,549.22`, `C 6,061.00`,
  `llama.cpp 6,139.46` (`C/B 1.332x`, `C/A 0.794x`; llama.cpp counted medians
  `6,267`/`6,263`); `pp2048@d0` `A 6,192.62`, `B 3,913.86`, `C 5,091.47`,
  `llama.cpp 5,011.33`; `pp512@d16384` `A 819.44`, `B 781.51`, `C 797.14`,
  `llama.cpp 889.91`; `pp512@d32768` `A 385.56`, `B 374.02`, `C 372.58`,
  `llama.cpp 481.35`.
- Run 3 (`6d0264b2d`, `A` vs shipped rows `D`): `Q8_0` (fused wide tile)
  `0.9372x` (`pp512@d0`), `1.0087x` (`pp2048@d0`), `1.0039x` (`pp512@d16384`);
  `Q4_K_M` `pp32@d0`/`pp64@d0` `0.8313x`/`0.8434x` on 0.6B and `0.8368x`/
  `0.8370x` on 1.7B. Depth ratios vs `llama.cpp` are in
  [`perf/devices/arc-a750-anv.md`](../perf/devices/arc-a750-anv.md).
- Raphael iGPU (Mesa RADV 26.3.3, `c484bafc7`, 2026-12-28, rough under load 8.4
  -> 2.3): with `gemm.mmq_lo=true`, fused beats two-pass (`Q4_0` `360.4` ->
  `420.0 t/s`, `IQ4_XS` `339.2` -> `401.0 t/s`), vs `632.5`/`602.7 t/s` on one
  code (Raphael defaults to one code).
- Integrated Intel Xe1 (Mesa ANV 26.3.1, `544593e7f` vs `56a4c56ba`, 2026-12-28,
  two codes by default): `Q4_0` `724.8` -> `959.5 t/s` (`1.324x`), `IQ4_XS`
  `667.4` -> `886.5 t/s` (`1.328x`) across the whole commit pair. No tolerance
  gate runs a `Q4_0` or `IQ4_XS` model in this repository.

**Accuracy on discrete Xe1 (Arc A750, Mesa ANV 26.3.3, `21925dc54`, 2027-01-02,
@digitaloten, #208):** `gpu_deep_tolerance_qwen35` (Qwen3.5-0.8B) at 8,192
tokens, int8 run, against the computed bounds of the emulated gate. No run mixed
data types.

| Setting                        | Verdict | Prefill KL max (limit) | Prefill KL mean | Decode KL max (limit) | Decode KL mean | Top-1 (prefill, decode) |
| ------------------------------ | ------- | ---------------------- | --------------- | --------------------- | -------------- | ----------------------- |
| two codes (default)            | pass    | 1.4998e-6 (1.0000e-2)  | 9.9316e-8       | 1.8654e-3 (1.0000e-2) | 3.3016e-4      | 72/72, 28/28            |
| one code (`gemm.mmq_lo=false`) | miss    | 2.2015e-2 (1.5145e-2)  | 9.0199e-4       | 5.8018e-3 (1.0000e-2) | 5.9667e-4      | 71/71, 27/27            |
| two codes, `gemm.mmq_lo_joint` | pass    | 1.9440e-6 (1.0000e-2)  | 1.0193e-7       | 2.8235e-3 (1.0000e-2) | 3.2296e-4      | 72/72, 28/28            |

The miss is one row, position 8234, and its limit includes the order floor.
Everything else is inside its bound (2.0e-3 for every mean). So
`intel-xe1-discrete-gemm-mmq-lo` stays on for the computed bounds too, not only
for the old rows. The float cases were not scored, and the one-code runs of
Qwen3-0.6B and gemma-3-1b were not finished.

### `gemm.mmq_lo_joint`

- **Type / default:** `bool`, default `false`.

Picks how a dense `mmq` tile takes the two codes of `gemm.mmq_lo`. Off, each
code has its own integer sum, conversion and scaled term. On, the tile sums
`code1 * 254 + code2` as one integer and converts and scales it once
(`-DACT_LO_JOINT`): the 64x64 tile in `Q4_K`, `Q6_K`, `Q5_0`, `Q5_1`, `Q8_0`,
`Q4_1` and `Q5_K`, and `gemm.mmq_wide`'s `128x64` tile in `Q4_K`, `Q5_K`,
`Q6_K`, `Q5_0`, `Q5_1` and `Q8_0`, which then stages one 32-element block at a
time in about half the shared memory. `Q4_0` and `IQ4_XS` have a split `_lo`
build only and keep it; other wide builds, the two-pass formats and
`native_gemm_dp4a_kq` do not read it. The integer sum is exact; its conversion
to `f32` is exact for `Q4_K`, `Q4_1`, `Q6_K` and `Q5_0` and rounds once for
`Q5_K`, `Q5_1` and `Q8_0`. The last bits differ from the split form, so each
form is bit-identical only between its own two tiles.

Measured on the Intel Arc A750 alone (Mesa ANV 26.3.3, Q4_K_M files; release
builds of `530f74d28`, a commit on the contributor's fork, branch
`measured/joint-tile-2`, not in this repo, on `ac4acce21`, whose discrete Xe1
rows set `gemm.dp4a_kq=false`, `gemm.mmq_lo=true`, `gemm.mmq_wide=128x64` and
`gemm.mmq_wide_min_m=321`). In mirrored order `llama.cpp`, `ac4acce21` with the
same hardware rows, and the `64x64` and `128x64` tiles split and joint, two
rounds per arm at `pp512` (`-r 9`) and `pp2048` (`-r 6`) at depth 0 and `pp512`
(`-r 4`) at depths 16,384 and 32,768, one warm-up per arm, first repetition
dropped, under `gatr perf` (one-minute load 0.70 to 2.33 at cell starts). On the
`128x64` tile, split to joint in t/s: Qwen3-0.6B 6,162.9 to 7,138.1, 5,602.3 to
5,923.1, 798.6 to 819.4 and 372.0 to 379.4; Qwen3-1.7B 2,631.2 to 2,856.8,
2,479.0 to 2,706.8, 676.4 to 685.6 and 357.5 to 354.6; gemma-3-1b-it 4,445.5 to
4,779.1, 5,257.0 to 5,394.1, 2,314.5 to 2,403.9 and 1,617.5 to 1,652.6. The
`64x64` tile moves by -0.15% to +2.32%. The parent binary and the joint-off run
sit within 1.0% in every cell. Qwen3-0.6B's `pp512` at depth 0 repeated after
`llama.cpp`'s halves lay 5.5% and 6.2% apart, its `pp512` at 16,384 after a 3.1%
first-pass split arm, and Qwen3-1.7B's `pp512` at depth 0 after `llama.cpp`'s
3.5%; the repeat passes gave 6,161.5 to 7,131.5 (+15.7%), 803.2 to 813.9 (+1.3%)
and 2,629.6 to 2,852.5 (+8.5%). All other halves are within 3%. At depth,
`llama-bench` restores its cache before each repetition and `infr` did not pause
here (#199); on this card removing the restore raised `llama.cpp`'s `pp512` and
`tg64` at depth 16,384 by under 1% (`docs/perf/benchmarking.md`), while other
depths and models were not measured that way. On gemma-3-1b the joint tile
passes the binding tolerance rows, while two advisory shadow rows move over
their bound (prompt 1 decode Int8 `kl_mean` 1.3565e-2 over 5.4757e-3) and joint
off passes all 24. On Qwen3.5-0.8B the int8 run of the deep test at 8,192 tokens
passes the emulated gate with almost the figures of the split form (the table
under [`gemm.mmq_lo`](#gemmmmq_loformat)); its float runs were not scored. It
stays off by default because no other card has been timed; a discrete Xe1 row is
open in [`xe1-two-code-prefill-cost`](../backlog/xe1-two-code-prefill-cost.md).

### `gemm.dp4a_kq` and `gemm.dp4a_kq_min_rows`

- **`gemm.dp4a_kq`:** `bool`, default `true`; built-in rows turn it off on
  integrated Intel Xe1 (`intel-xe-lp-anv-integrated-no-dp4a-kq`), discrete Intel
  Xe1 (`intel-xe1-discrete-no-dp4a-kq`), and NVIDIA MX550
  (`nvidia-mx550-no-dp4a-kq`).
- **`gemm.dp4a_kq_min_rows`:** `1..=4096`, default `64`.

Controls the non-coopmat tier's `Q4_K`, `Q5_K`, and `Q6_K` prefill GEMMs on the
register-blocked int8-dot GEMM (`native_gemm_dp4a_kq`) wherever its shape
contract holds and `m > gemm.dp4a_kq_min_rows`. At or below that row floor, or
with `gemm.dp4a_kq = false`, they take `native_gemm_mmq_*` instead (one or two
codes). The floor of `64` was measured on Qwen3: `pp64` `139.3 t/s` on dp4a vs
`145.3` on mmq, `pp80` `162.6` vs `93.8`.

### `gemm.mmq_wide` and `gemm.mmq_wide_min_m`

- **`gemm.mmq_wide`:** `{"off", "128x64", "128x128"}`, default `"off"`; built-in
  rows set `128x64` on integrated Intel Xe1 under ANV
  (`intel-xe-lp-anv-integrated-gemm-mmq-wide`), discrete Intel Xe1 under ANV
  (`intel-xe1-discrete-gemm-mmq-wide`), integrated AMD RDNA2 under
  `AMD_PROPRIETARY` (`amd-proprietary-rdna2-integrated-mmq-wide`), and NVIDIA
  MX550 (`nvidia-mx550-gemm-mmq-wide`).
- **`gemm.mmq_wide_min_m`:** `1..=usize::MAX`, default `65`; built-in row
  `intel-xe1-discrete-gemm-mmq-wide-min-m` raises it to `321` on discrete Intel
  Xe1 under ANV.

Selects the wide, register-cached, bank-conflict-free non-coopmat dp4a prefill
MMQ GEMM (`native_gemm_mmq_wide`: `Q4_K`, `Q5_K`, `Q6_K`, `Q5_0`, `Q5_1`,
`Q8_0`, `Q4_0`, `Q4_1`, `IQ4_NL`, `IQ4_XS`, `MXFP4`, `Q2_0`, `PQ2_0`, `Q1_0`,
`PQ1_0`, `TQ1_0`, `PTQ1_0`, `IQ2_S`, `IQ3_S`, plain and `-DACT_LO` two-code
alike) when `gemm.dp4a_kq` does not take the shape and
`m >= gemm.mmq_wide_min_m`. Requires `in_f` a multiple of `64` (`128` for
`PQ2_0`/`Q1_0`/`PTQ1_0`, `256` for `TQ1_0`), `out_f % bn == 0`, block-aligned
weight offsets (`256` for `Q4_K`/`Q5_K`/`Q6_K`/`TQ1_0`, `128` for
`PQ2_0`/`Q1_0`/`PTQ1_0`, `64` for `Q2_0`/`PQ1_0`, `32` for
`Q5_0`/`Q5_1`/`Q8_0`), and shared memory within the device's limit. On Arc A750,
`Q4_K`, `Q6_K`, `Q5_0`, and `Q8_0` are measured; the others share the tile path
without individual timing cells there.

**Discrete Intel Xe1 measurements (Arc A770, Linux 6.18 `xe` KMD, Mesa 26.2.4
ANV, `#208`, `3b96386`, `@netkid4ever`, default `mmq_lo=true`, `-r 3`, `ubatch`
1024, `kv f16`):**

- `gemm.mmq_wide_min_m = 321`: with `mmq_lo=true`, `native_gemm_mmq_*_lo` beats
  `wide_128x64_lo` from `pp96` through `pp320` (`+10%` to `+36%` on
  `gemma-4-E4B-it` and `Qwen3-1.7B`, `+18%` to `+26%` on `gemma-3-1b-it` at
  `pp160–pp320`; holds at `@d4096` with `+13.0%` to `+25.6%`), while keeping the
  `pp512` win on `gemma-4-E4B-it` (`1099.8` vs `985.1 t/s`, `-10.4%`) and
  `Qwen3-1.7B` (`2941.1` vs `2743.6 t/s`).
- `gemm.mmq_wide = "128x128"` (negative check): `gemma-4-E4B-it` `pp512`
  collapses `1101.8 -> 51.1 t/s` (`21.6×` slower, `split/24`), so discrete Xe1
  keeps `128x64`.

**`Q5_K` on the same A770** (`#246`, `1d02bff`, 2027-01-02, `Qwen3.5-0.8B`
`Q4_K_M`, `-r 3`), `Q5_K` prefill time in `pp2048` with op profiling on. Before
the wide `Q5_K` tile the 64x64 one took `156.5 ms`:

- one code (`intel-xe1-discrete-gemm-mmq-lo` disabled): `84.7 ms`; `pp2048`
  `7437.0 t/s`. It is not the default: it misses an accuracy limit on the A750
  (`#208`);
- `gemm.mmq_lo_joint = true`: `139.2 ms`; `5920.7 t/s`;
- default, two codes: `179.9 ms`; `5368.8 t/s`.

`gemm.mmq_wide_min_m = 321` holds with `Q5_K` in: `64` loses `8%` to `17%` at
every cell from `pp96` to `pp320`.

### `gemm.fma_wide_min_m`

- **Type / default:** `2..=usize::MAX`, default `65`; built-in row
  `radv-rdna3-fma-wide-min-m` lowers it to `9` on discrete RDNA3 under Mesa
  RADV.

Fewest rows `m` that take the wide float FMA prefill tile
(`native_gemm_fma_wide_*`, `BM=128`, `NW4` 128-bit weight loads, double-buffered
register prefetch, and optional split-K) over the 64x64 scalar-load
`native_gemm_fma_*` tile on the non-coopmat float prefill tier. Small-batch
multi-row GEMVs still run ahead of it (`m <= 16` for `F16`, `m <= 8` for `BF16`
and `F32`).

**RX 7900 XTX (`Vulkan0`) and Raphael iGPU (`Vulkan1`, 2 CUs) sweep (Mesa RADV
26.3.3, 2026-12-29):** on discrete RDNA3 (`Vulkan0`), `FmaWide` beats the 64x64
`Fma` tile across `m = 17..64` on `F16` (`ERNIE-4.5-0.3B-PT-F16`: `pp17`
`1,118.7` -> `2,278.8`, `pp32` `2,136.5` -> `4,367.7`, `pp64` `3,734.4` ->
`8,112.8 t/s`, 1.93x–2.17x; `LFM3-1.7B-F16`: `pp17` `512.8` -> `702.3`, `pp32`
`922.1` -> `1,277.4`, `pp64` `1,512.8` -> `2,510.3 t/s`, +36.6% to +65.9%) and
across `m = 9..64` on `gemma-4-E2B` `F32` projections (`pp32` `2,026.6` ->
`2,787.8 t/s`, `pp128` F32 kernel time `2.47` -> `1.24 ms`, `pp512` `6.85` ->
`2.47 ms`). On Raphael iGPU (`Vulkan1`), `FmaWide` (`BM=128`) loses 19–22% to
`Fma` (`BM=64`) across `pp17..pp64` (`ERNIE-F16`: `pp17` `139.0` -> `109.0`,
`pp32` `247.4` -> `199.9`, `pp64` `487.2` -> `377.9 t/s`), so the global default
stays `65` and `radv-rdna3-fma-wide-min-m` scopes `9` to discrete RDNA3 under
RADV.

## FP32 K-quant prefill GEMM (`gemm.kq_fma`, `gemm.kq_fma_split_k`, `gemm_kq_fma.*`)

### `gemm.kq_fma`

- **Type / default:** `bool`, default `true` on a device whose packed int8 dot
  is missing or not accelerated (`!dot_accelerated`), `false` elsewhere (follows
  `linear.lineup` when that is set).

Turns on the fp32 quantized-weight prefill GEMM (`native_gemm_kq_fma`:
`Q4_K`/`Q5_K`/`Q6_K`/`Q3_K`/`Q2_K`/`IQ4_XS` weights with `in_f % 256 == 0`,
`PQ2_0` with `in_f % 128 == 0`, `Q2_0` with `in_f % 64 == 0`, and
`Q4_0`/`Q5_0`/`Q8_0`/`Q4_1`/`Q5_1`/`IQ4_NL` weights with `in_f % 32 == 0`,
dequantized in-shader on f32 activations; each 32-element run of `k` summed with
FMAs from zero and the run sums added in order) on a device without cooperative
matrices, in place of int8 GEMMs where the int8 dot is live and of the per-row
f32 GEMV where it is not. Leaves a shape to its fallback when shared memory
cannot hold the tile, the grid exceeds `maxComputeWorkGroupCount[0]`, or the
weight exceeds the 2³² addressing cap. Its split-k sum pass splits its grid in
two dimensions past 65,535 workgroups on every device.

**Graph-level int8 multi-row demotion:** when chosen for a prefill, no row of
that prefill runs int8: `mmv_mrow.enabled` (`2..=16` rows past
`mmv_mrow.min_elems`) and `mmv_mrow.untiled_int8` give up their int8 arms for
every Linear of the graph, so `2..=16` rows take the f32 dequantizing multi-row
GEMV and `17+` take the tile. If any Linear would still run int8 after that (a
weight the tile cannot cover that goes to `mmq` and int8 routed experts), the
whole graph keeps its int8 routes. An MTP verify batch is never demoted, since
its int8 multi-row GEMV must match decode.

On RADV, summing 32-element runs in `q4k_t128` went from 128 to 192 VGPRs and
3002 to 3065 instructions vs a single running sum (`60b4e837a`, 2026-12-22); see
[`testing/gpu-tolerance/findings.md`](../testing/gpu-tolerance/findings.md) for
the float and mixed-prefill tolerance findings.

**On a Vega 7** (Ryzen 5 5600G, RADV RENOIR, Mesa 26.2.4, `3b96386`, measured by
the reporter of issue #207), the default float lineup, `pp512` in t/s:
Qwen3-1.7B `Q4_K_M` 231.2 against 31.7 with `linear.lineup=int8`, gemma-4-E4B
`Q4_K_M` 80.6 and `Q8_0` 81.3 (8.4 with the old default), gemma-4-26B-A4B
UD-`Q4_K_XL` 37.0. At 4 rows it is level with int8 (33.1 against 33.5 on
Qwen3-1.7B); one-row decode was not compared with int8. Earlier builds on Mesa
25.0.7 gave 9.8 on E4B `Q4_K_M` before the tile, and on the 26B 12.0 before the
tile and 20.4 before the batched fp32 expert GEMM.

The same card with the tile's `Q2_0` build (`a80885a`, by the reporter of issue
#248, `ubatch 512`, `prof.ops` on, a video decode running beside it):
Ternary-Bonsai-2-2B `Q2_0` `pp512` 220.05 against 32.29 and `pp2048` 217.57
against 32.22 before it, the tile at 88.8% of `pp2048`; decode did not change
(`tg64` 20.96 against 21.49). With the earlier builds (`1d02bff`): LFM2-8B-A1B
`Q8_0` `pp512` 168.60, gemma-4-E2B UD-`Q4_K_XL` (QAT) 160.02. On LFM2-8B-A1B
`Q4_K_M` there, `gemv_kq_fma.rows=8` lost 3.5% on `tg64` and
`gemm_kq_fma.split_k_per_cu` at 16 against 8 changed nothing (-0.4%), so the
defaults hold.

### `gemm.kq_fma_split_k`

- **Type / default:** `bool`, default `true` on every device.

Allows `native_gemm_kq_fma` to split its k range across workgroups when tiles
alone leave compute units idle (each slice a whole number of blocks: 256 for the
K-quants and `IQ4_XS`, 128 for `PQ2_0`, 64 for `Q2_0`, 32 for the rest);
`splitk_reduce` sums the slices. Off, every shape runs one slice. On the NVIDIA
MX550 (Qwen3-0.6B `Q4_K_M`, prototype with one running sum over `k`), one slice
measured faster (`pp512` `1415.7`/`1385.2`/ `1373.5` vs
`1308.0`/`1275.4`/`1267.6 t/s`, `pp2048` `1081.7`–`1093.8` vs `1018.7`–`1047.6`
hitting slow mode later), passing `infr tune check` on Qwen3-0.6B both ways; no
row sets it because `gemm.kq_fma` has no row there
([`mx550-float-forward`](../backlog/mx550-float-forward.md),
[`mx550-slow-mode`](../backlog/mx550-slow-mode.md)).

### `gemm_kq_fma.wide_fill_per_cu` and `gemm_kq_fma.split_k_per_cu`

- **`gemm_kq_fma.wide_fill_per_cu`:** `0..=64`, default `1`. Workgroups per
  compute unit the wide (`BN=128`) tile's grid must reach before taking it over
  the narrow one (only where shared memory fits and `out_f % 128 == 0`; `0`:
  whenever those hold).
- **`gemm_kq_fma.split_k_per_cu`:** `0..=64`, default `8`. Workgroups per
  compute unit `gemm.kq_fma`'s split-K aims at (power of two capped by kernel,
  each slice whole blocks of the weight format; one slice when the grid already
  reaches the aim, and always at `0`).

The DiffusionGemma 26B `Q4_K_M` `sc_embT` shape (`m=256`, `k=262144`, `n=2816`,
the `lin_vocab_in` op; RADV RDNA3 takes the non-coopmat FMA-wide tile because
`radv-rdna3-float-coopmat-off` turns float coopmat off) is flat in
`split_k_per_cu`: in the earlier baseline runs (4.76–4.78 s over 58,895
dispatches; a fresh `eeb294dba` profile, which includes the bench's untimed
`prepare` steps and a prefill, is 4.92 s over 62,017 dispatches), the 1, 2, 4
and 8-slice arms (`gemm_kq_fma.split_k_per_cu` = 0, 1, 2, 4) measured 4.76,
4.81, 4.73 and 4.77 s device time over the same 48-step run (47 with
self-conditioning on; the SC softmax + GEMM pair 21.9–22.8 ms/step), because the
tile reads the weight per BM=128 row tile and the f32 activations per BN column
tile and split-K changes neither total. `wide_fill_per_cu = 0` takes the BN=128
tile there in those earlier runs (`lin_vocab_in` `946.9` -> `838.4 ms`, `20.1`
-> `17.8 ms` per SC call, device total `4.77` -> `4.66 s`; 4-round ABBA gen128
`20.85` -> `21.13 t/s`, in-step `1999.9` -> `2029.4 t/s`, setup-included rate
convention), but it regresses small-m F16/F32 prefill (`LFM3-1.7B-F16` `pp64`
`2557` -> `2439 t/s`, `gemma-4-E2B-it-Q4_K_M` `pp128` `8578` -> `8338 t/s`), so
no row sets it; a shape rule in the tile choice is left for
[diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md) S3.

The same `sc_embT` shape runs as one fused build on Vulkan (`Op::SoftmaxLinear`,
`native_gemm_fma_wide_f16_{t64,t128}_sc`, the wide tile with
`-DWIDE -DFMT_F16 -DSC_SOFT` plus the `max`/`Z`/temperature bindings and
`splitk_reduce` when the plan splits k): the activation is loaded as
`exp(x·t − max[row]) / z[row]` from the raw logits and the previous denoise
step's `Op::EbSample` row statistics, so `softmax_dyn` and the `[256, 262144]`
probability buffer are gone. On the RX 7900 XTX the fused GEMM takes 21.7–21.8
ms/step at `m = 256` (`BN=64`, 8 slices) against the plain tile's 20.2 ms plus
`softmax_dyn`'s 1.9 ms, and the whole bench run drops 4.46 → 4.38 s device time
(`docs/plan/diffusion-gemma-beyond-vulkan.md`, S4). The op is built only where
`Backend::sc_softmax_linear` answers for the device and shape — the coopmat tier
has no fused build, so those devices keep `Op::Softmax` + `Op::Linear`.
