# Intel Xe1 (RPL-U iGPU) — Mesa ANV

Every sweep number below is from this device under Mesa ANV 26.3.1
(`INTEL_OPEN_SOURCE_MESA`, `driver_version=0x6803001`, `INFR_DEV=Vulkan0`, 13th
Gen Intel Core i7-1355U host, kernel `7.3.6-arch1-2`, 11.48 GiB unified
device-local RAM, 48 KB shared memory, subgroup 8–32, preferred 16), against
`llama-bench` built from `ref/llama.cpp` (`d8c5a344f`, `-DGGML_VULKAN=ON`,
release). The `diff` column is `(infr / llama.cpp - 1)` in percent (+N% = infr
faster, -N% = slower), computed from `infr compare`'s unrounded throughput
ratio; the raw `t/s` sit beside every diff because a comparison alone does not
survive a move of the oracle, the driver or the tree (AGENTS.md, "Performance
claims"). How to reproduce a sweep, and the methodology a comparison has to
respect, is [`../results.md`](../results.md); the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the decode
analysis is [`../vulkan-decode.md`](../vulkan-decode.md).

**2026-12-05 sweep** (`infr` release at `e723a3e3`, `tune:59ed822e`,
`ubatch=256`, `--config` empty file, f16 KV, under `agent-lock perf`; **35 wins,
0 ties, 20 losses across all 55 measured Qwen3/Gemma3 rows**, with all 6/6
shallow decode cells and all 5/5 depth decode cells at 8k–16k beating
`llama.cpp`). **Shallow rows** (`pp512`, `tg128`, `tg64@d4096`, `pp4@d4096`) are
`infr compare --sweep --dev Vulkan0 -r 3`. **Depth rows** are
`infr compare --dev Vulkan0 --reps 1` at the contexts practical on this 15 W
iGPU: `8192` (`--turn 2048,256`) on all three models, plus `16384` on
`gemma-3-1b-it` (whose 5:1 sliding-window KV keeps attention cost near-constant
with depth) and `load@16k` (150.59 vs 102.75 t/s), `load@32k` (75.31 vs 52.82
t/s), and `tg256@16k` (8.88 vs 8.80 t/s) on `Qwen3-0.6B`. Larger Q4_K_M models
(`Qwen3-8B` and above) are omitted as too slow at depth on this 15 W part.

| Model         | Quant  | Shape               | infr | llama.cpp | diff |
| ------------- | ------ | ------------------- | ---: | --------: | ---: |
| Qwen3-0.6B    | Q4_K_M | pp512               |  930 |     1,135 | -18% |
| Qwen3-0.6B    | Q4_K_M | tg128               |   43 |        40 |  +9% |
| Qwen3-0.6B    | Q4_K_M | tg64@d4096          |   22 |        21 |  +5% |
| Qwen3-0.6B    | Q4_K_M | pp4@d4096           |   45 |        70 | -35% |
| Qwen3-0.6B    | Q4_K_M | pp2@d0              |   88 |        77 | +14% |
| Qwen3-0.6B    | Q4_K_M | pp4@d0              |  156 |       139 | +12% |
| Qwen3-0.6B    | Q4_K_M | pp8@d0              |  195 |       197 |  -1% |
| Qwen3-0.6B    | Q4_K_M | pp16@d0             |  376 |       243 | +55% |
| Qwen3-0.6B    | Q4_K_M | load@8k             |  274 |       198 | +38% |
| Qwen3-0.6B    | Q4_K_M | load@16k            |  151 |       103 | +47% |
| Qwen3-0.6B    | Q4_K_M | load@32k            |   75 |        53 | +43% |
| Qwen3-0.6B    | Q4_K_M | tg256@8k            |   15 |        14 |  +2% |
| Qwen3-0.6B    | Q4_K_M | tg256@16k           |    9 |         9 |  +1% |
| Qwen3-0.6B    | Q4_K_M | pp2@8k              |   16 |        27 | -39% |
| Qwen3-0.6B    | Q4_K_M | pp4@8k              |   27 |        45 | -41% |
| Qwen3-0.6B    | Q4_K_M | pp8@8k              |   43 |        57 | -24% |
| Qwen3-0.6B    | Q4_K_M | pp16@8k             |   85 |        61 | +39% |
| Qwen3-0.6B    | Q4_K_M | turn pg2048,256@8k  |   66 |        54 | +23% |
| Qwen3-1.7B    | Q4_K_M | pp512               |  365 |       544 | -33% |
| Qwen3-1.7B    | Q4_K_M | tg128               |   17 |        16 |  +4% |
| Qwen3-1.7B    | Q4_K_M | tg64@d4096          |   12 |        12 |  +3% |
| Qwen3-1.7B    | Q4_K_M | pp4@d4096           |   32 |        42 | -24% |
| Qwen3-1.7B    | Q4_K_M | pp2@d0              |   41 |        31 | +32% |
| Qwen3-1.7B    | Q4_K_M | pp4@d0              |   66 |        62 |  +8% |
| Qwen3-1.7B    | Q4_K_M | pp8@d0              |   57 |        84 | -32% |
| Qwen3-1.7B    | Q4_K_M | pp16@d0             |  112 |       106 |  +5% |
| Qwen3-1.7B    | Q4_K_M | load@8k             |  188 |       167 | +12% |
| Qwen3-1.7B    | Q4_K_M | tg256@8k            |    9 |         9 |  +1% |
| Qwen3-1.7B    | Q4_K_M | pp2@8k              |   14 |        18 | -25% |
| Qwen3-1.7B    | Q4_K_M | pp4@8k              |   22 |        33 | -35% |
| Qwen3-1.7B    | Q4_K_M | pp8@8k              |   28 |        41 | -32% |
| Qwen3-1.7B    | Q4_K_M | pp16@8k             |   55 |        46 | +19% |
| Qwen3-1.7B    | Q4_K_M | turn pg2048,256@8k  |   48 |        42 | +14% |
| gemma-3-1b-it | Q4_K_M | pp512               |  681 |       835 | -19% |
| gemma-3-1b-it | Q4_K_M | tg128               |   21 |        20 |  +4% |
| gemma-3-1b-it | Q4_K_M | tg64@d4096          |   20 |        20 |  +3% |
| gemma-3-1b-it | Q4_K_M | pp4@d4096           |   72 |        66 |  +8% |
| gemma-3-1b-it | Q4_K_M | pp2@d0              |   57 |        39 | +48% |
| gemma-3-1b-it | Q4_K_M | pp4@d0              |   87 |        73 | +20% |
| gemma-3-1b-it | Q4_K_M | pp8@d0              |  108 |       109 |  -1% |
| gemma-3-1b-it | Q4_K_M | pp16@d0             |  220 |       154 | +43% |
| gemma-3-1b-it | Q4_K_M | load@8k             |  572 |       561 |  +2% |
| gemma-3-1b-it | Q4_K_M | load@16k            |  465 |       499 |  -7% |
| gemma-3-1b-it | Q4_K_M | tg256@8k            |   20 |        19 |  +4% |
| gemma-3-1b-it | Q4_K_M | tg256@16k           |   19 |        19 |  +3% |
| gemma-3-1b-it | Q4_K_M | pp2@8k              |   45 |        34 | +31% |
| gemma-3-1b-it | Q4_K_M | pp4@8k              |   65 |        61 |  +7% |
| gemma-3-1b-it | Q4_K_M | pp8@8k              |   61 |        92 | -34% |
| gemma-3-1b-it | Q4_K_M | pp16@8k             |  123 |       124 |  -1% |
| gemma-3-1b-it | Q4_K_M | pp2@16k             |   39 |        33 | +21% |
| gemma-3-1b-it | Q4_K_M | pp4@16k             |   52 |        59 | -11% |
| gemma-3-1b-it | Q4_K_M | pp8@16k             |   46 |        85 | -46% |
| gemma-3-1b-it | Q4_K_M | pp16@16k            |   92 |       111 | -17% |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@8k  |  134 |       130 |  +3% |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@16k |  117 |       110 |  +6% |

### 2026-12-05 Ternary-Bonsai `Q2_0` sweep

Measured on a release build of `dcf4d07a` (`tune:301d1221`, with
`mmv_mw.decode_int8@q2_0 = true`, `--config` empty file, f16 KV, under
`agent-lock perf`) against `llama-bench` (`d8c5a344f`) across all four models
resident in 11.48 GiB unified RAM: `Ternary-Bonsai-1.7B` shallow (`-r 3`) + `8k`
depth (`--ctx 8192 --turn 2048,256 --reps 1`), `4B` and `8B` shallow (`-r 3`),
and `2.5-27B` `pp128`/`pp512`/`tg32` (`-r 1`).

| Model                  | Quant    | Shape              |  infr | llama.cpp | diff |
| ---------------------- | -------- | ------------------ | ----: | --------: | ---: |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp512              |   227 |       488 | -54% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg128              |    27 |        35 | -23% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg64@d4096         |    17 |        20 | -15% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp4@d4096          |    34 |        62 | -45% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp2@d0             |    53 |        66 | -20% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp4@d0             |    72 |       113 | -36% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp8@d0             |    47 |       148 | -68% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp16@d0            |    93 |        94 |  -1% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | load@8k            |   143 |       161 | -11% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg256@8k           |    12 |        14 | -11% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp2@8k             |    15 |        26 | -44% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp4@8k             |    22 |        44 | -50% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp8@8k             |    26 |        52 | -51% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp16@8k            |    51 |        44 | +16% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | turn pg2048,256@8k |    51 |        50 |  +2% |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp512              |    89 |       182 | -51% |
| Ternary-Bonsai-4B      | Q2_0_g64 | tg128              |    14 |        15 |  -9% |
| Ternary-Bonsai-4B      | Q2_0_g64 | tg64@d4096         |     9 |        10 |  -7% |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp4@d4096          |    14 |        19 | -28% |
| Ternary-Bonsai-8B      | Q2_0_g64 | pp512              |    50 |       109 | -54% |
| Ternary-Bonsai-8B      | Q2_0_g64 | tg128              |     8 |         8 | +10% |
| Ternary-Bonsai-8B      | Q2_0_g64 | tg64@d4096         |     6 |         6 |  +4% |
| Ternary-Bonsai-8B      | Q2_0_g64 | pp4@d4096          |    11 |        18 | -39% |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | pp128              | 14.46 |     28.38 | -49% |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | pp512              | 14.43 |     25.92 | -44% |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | tg32               |  2.17 |      1.84 | +18% |

## What the table says

- **Every decode cell, every whole turn, and every 8k–32k Qwen3 context load
  beats `llama.cpp`**: all 6/6 shallow decode cells (`tg128` +4% to +9%,
  `tg64@d4096` +3% to +5%) and all 5/5 depth decode cells (`tg256@8k` +1% to
  +4%, `tg256@16k` +1% / +3%) win across `Qwen3-0.6B`, `Qwen3-1.7B`, and
  `gemma-3-1b-it`; whole turns win across all three models (`pg2048,256@8k` +23%
  / +14% / +3%, `gemma-3-1b-it` `@16k` +6%); `Qwen3-0.6B` leads `load@8k`
  (+38%), `load@16k` (+47%), and `load@32k` (+43%); `Qwen3-1.7B` leads `load@8k`
  (+12%); and `gemma-3-1b-it` leads `load@8k` (+2%, narrowing `load@16k` to
  -7%). Cold short turns (`pp2`, `pp4`, `pp16`) also win across all three models
  (+5% to +55%).
- **Remaining Qwen3/Gemma3 gaps are shallow `pp512` and short-turn
  `pp2`/`pp4`/`pp8` at depth**: `pp512` trails -18% on `Qwen3-0.6B` (930 vs
  1,135 t/s), -33% on `Qwen3-1.7B` (365 vs 544 t/s), and -19% on `gemma-3-1b-it`
  (681 vs 835 t/s) because `gemm.mmq_lo = true` runs two int8 activation codes
  per prefill matmul. At 8k–16k depth, `pp2`/`pp4`/`pp8` lag -41% to -24% on
  Qwen3 and `pp8@depth` lags -34% / -46% on `gemma-3-1b-it` (while `pp16@8k`
  wins +39% on `0.6B` and +19% on `1.7B`).
- **Ternary-Bonsai `Q2_0_g64` shows sharp prefill and `pp8` gaps while larger
  models already win decode**: `pp512` trails -44% to -54% across all four
  models (`1.7B` 227 vs 488 t/s -54%, `4B` 89 vs 182 -51%, `8B` 50 vs 109 -54%,
  `2.5-27B` 14.43 vs 25.92 -44%) because `gemm.mmq_lo = true` dispatches the old
  `64x64 BK=32` `native_gemm_mmq_q2_0` twice per linear plus `add_scaled` (89.3%
  of GPU time, with no `FMT_Q2_0` build in `native_gemm_mmq_wide.comp`); `1.7B`
  `pp8@d0` collapses to 47 vs 148 t/s (-68%, below `pp4`'s 72 t/s); and `1.7B`
  decode trails -23% (`tg128` 27 vs 35 t/s), narrowing to -9% on `4B` (14 vs 15
  t/s), while `8B` (`tg128` +10%, `tg64@d4096` +4%) and `2.5-27B` (`tg32` 2.17
  vs 1.84 t/s, +18%) already beat `llama.cpp`.

## Post-sweep A/Bs (2026-12-05)

### `native_gemm_mmq_wide` `FMT_Q2_0` (`gemm.mmq_wide=off` vs `128x64`)

Measured 2026-12-05 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`, `--config` empty
file, f16 KV, `gemm.mmq_lo = true`, 3-round ABBAAB under `agent-lock perf`)
comparing `gemm.mmq_wide=off` (two-pass 64×64 `native_gemm_mmq_q2_0` +
`add_scaled`) against `128x64` (single-pass fused
`native_gemm_mmq_wide_q2_0_128x64_lo`, active by default via
`intel-xe-lp-anv-integrated-gemm-mmq-wide`). Parity verified by
`mmq_wide_matches_mmq_and_decomposition_across_all_20_builds` on `Vulkan0`
(including under `VK_LAYER_KHRONOS_validation`, 0 errors; 100% bitwise identical
to 64×64 `native_gemm_mmq_q2_0` on plain builds; `<= 8.57e-8` relative error
against host f64 decomposition on `-DACT_LO`).

| Model                  | Quant    | Shape           | `off` (mean, t/s) | `128x64` (mean, t/s) |   diff | Rounds (`off` → `128x64`)                       |
| ---------------------- | -------- | --------------- | ----------------: | -------------------: | -----: | ----------------------------------------------- |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp512 (`r=3`)   |            226.66 |               407.12 | +79.6% | `226.66/226.55/226.76` → `407.49/406.75/407.12` |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | load@8k (`r=1`) |            143.34 |               199.21 | +39.0% | `143.34/143.30/143.38` → `199.17/199.20/199.27` |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp512 (`r=2`)   |             89.03 |               162.79 | +82.9% | `89.11/89.01/88.97` → `162.73/162.93/162.72`    |
| Ternary-Bonsai-8B      | Q2_0_g64 | pp512 (`r=1`)   |             49.77 |                91.38 | +83.6% | `49.75/49.80/49.75` → `91.72/91.15/91.28`       |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | pp128 (`r=1`)   |             14.43 |                26.79 | +85.7% | `14.43/14.44/14.42` → `26.73/26.80/26.84`       |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | pp512 (`r=1`)   |             14.42 |                26.28 | +82.3% | `14.42/14.42/14.41` → `26.32/26.26/26.27`       |

### `mmv_mrow.wide_out_f_max` & `mmv_mrow.m16_wide_out_f_max` (`8192` vs `65536`)

Measured 2026-12-05 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`, `--config` empty
file, f16 KV, 3-round ABBAAB under `agent-lock perf`) raising the multi-row GEMV
wide-output ceiling from `8192` to `65536`
(`intel-xe-lp-anv-integrated-mrow-wide-out-f` sets both
`mmv_mrow.wide_out_f_max = 65536` and `mmv_mrow.m16_wide_out_f_max = 65536`),
keeping fused `gate+up` projections (`out_f = 12288` on
`Bonsai-1.7B`/`Qwen3-1.7B`, `out_f = 13824` on `gemma-3-1b-it`) on
`native_mmv_mrow` at `pp8` and `pp16` instead of falling onto 64×64
`native_gemm_mmq`. `infr tune check --dev Vulkan0` PASS on both
`gemma-3-1b-it-Q4_K_M.gguf` and `Qwen3-0.6B-Q4_K_M.gguf` (0 greedy token misses;
`gemma-3-1b-it` `gpu`/`gpu-ub32` prefill `kl_max` improved `0.036882 → 0.016361`
[bound `0.520`], `kl_mean` `0.006090 → 0.005545` [`0.027`], and `topk_cos_min`
`0.9566 → 0.9846` [`0.7106`], while 5 metrics moved within bounds:
`first kl_max` `0.006297 → 0.014161` [`1.800`], `first kl_mean`
`0.003222 → 0.007312` [`1.200`], `first topk_cos_min` `0.999650 → 0.990805`
[`0.010`], `first logit_dev_max` `0.02722 → 0.029975` [`0.190`], and
`prefill logit_dev_max` `0.02405 → 0.041110` [`0.150`]; `Qwen3-0.6B` unchanged
because all projections are `<= 6144`).

| Model               | Quant    | Shape           | `8192` (mean, t/s) | `65536` (mean, t/s) |    diff | Rounds (`8192` → `65536`)                       |
| ------------------- | -------- | --------------- | -----------------: | ------------------: | ------: | ----------------------------------------------- |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8 (`r=3`)     |              47.33 |               95.20 | +101.1% | `47.34/47.34/47.32` → `95.21/95.15/95.23`       |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16 (`r=3`)    |              92.86 |              169.90 |  +83.0% | `92.71/92.92/92.95` → `169.83/169.77/170.10`    |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@8k (`r=1`)  |              25.37 |               34.79 |  +37.1% | `25.36/25.46/25.29` → `34.67/34.70/35.01`       |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@8k (`r=1`) |              49.91 |               66.49 |  +33.2% | `49.69/50.08/49.95` → `66.30/66.43/66.75`       |
| Ternary-Bonsai-4B   | Q2_0_g64 | pp8 (`r=2`)     |              18.99 |               37.31 |  +96.5% | `18.99/18.98/18.99` → `37.38/37.30/37.25`       |
| Ternary-Bonsai-4B   | Q2_0_g64 | pp16 (`r=2`)    |              37.26 |               69.99 |  +87.9% | `37.30/37.19/37.28` → `69.92/70.05/70.00`       |
| Qwen3-1.7B          | Q4_K_M   | pp8 (`r=3`)     |              57.57 |               91.40 |  +58.8% | `57.73/57.51/57.48` → `91.41/91.59/91.21`       |
| Qwen3-1.7B          | Q4_K_M   | pp16 (`r=3`)    |             111.26 |              156.57 |  +40.7% | `111.03/111.43/111.33` → `156.55/156.50/156.66` |
| Qwen3-1.7B          | Q4_K_M   | pp8@8k (`r=1`)  |              28.23 |               34.40 |  +21.8% | `28.24/28.17/28.28` → `34.63/34.35/34.21`       |
| Qwen3-1.7B          | Q4_K_M   | pp16@8k (`r=1`) |              55.36 |               64.76 |  +17.0% | `55.30/55.04/55.74` → `64.74/65.26/64.29`       |
| gemma-3-1b-it       | Q4_K_M   | pp8 (`r=3`)     |             108.96 |              139.15 |  +27.7% | `109.13/108.94/108.80` → `139.35/138.99/139.11` |
| gemma-3-1b-it       | Q4_K_M   | pp16 (`r=3`)    |             220.40 |              268.25 |  +21.7% | `219.86/220.65/220.70` → `267.92/268.65/268.19` |
| gemma-3-1b-it       | Q4_K_M   | pp8@8k (`r=1`)  |              61.00 |               69.54 |  +14.0% | `61.04/60.95/61.01` → `69.58/69.46/69.59`       |
| gemma-3-1b-it       | Q4_K_M   | pp16@8k (`r=1`) |             122.75 |              136.02 |  +10.8% | `122.53/122.66/123.05` → `136.13/135.91/136.01` |
| gemma-3-1b-it       | Q4_K_M   | pp8@16k (`r=1`) |              45.95 |               50.50 |   +9.9% | `46.02/45.86/45.96` → `50.48/50.53/50.48`       |

## Earlier point measurements

Pre-sweep measurements referenced from `docs/backlog.md` and kept here until
their topics absorb them.

### Baseline against llama.cpp

2026-11-28; Mesa ANV, version not stated in the source. llama.cpp `9fa7a33cb`
(`ref/llama.cpp`, Vulkan backend, `-ngl 99`) against infr `53d15f19`, all three
models Q4_K_M, `-r 3`, alternated over two rounds in a quiet window at load
average 0.08 to 1.19; `llama-bench -p 512 -n 0` and `-p 0 -n 128`, and the same
flags to `infr bench --dev Vulkan0 --json`. "infr i8" is one more round of infr
with `INFR_TUNE=device.i8_dot=true` (load under 1).

| model, test         | llama.cpp     | infr        | infr i8 |
| ------------------- | ------------- | ----------- | ------- |
| Qwen3-1.7B pp512    | 523.24/519.89 | 13.14/13.15 | 148.33  |
| Qwen3-1.7B tg128    | 15.73/15.74   | 10.25/10.27 | 16.65   |
| Llama-3.2-1B pp512  | 741.42/746.40 | 22.31/22.37 | 212.12  |
| Llama-3.2-1B tg128  | 20.82/21.61   | 14.23/14.34 | 20.96   |
| gemma-3-1b-it pp512 | 768.79/776.74 | 15.83/15.85 | 345.20  |
| gemma-3-1b-it tg128 | 20.02/20.11   | 9.09/9.08   | 16.82   |

### K-quant prefill off the dp4a tile

`intel-xe-lp-anv-integrated-no-dp4a-kq`, 2026-11-29; Mesa ANV, version not
stated in the source. pp512 on two codes:

- Qwen3-1.7B: 306.73/306.43 t/s.
- Llama-3.2-1B: 442.48/442.10 t/s.
- gemma-3-1b: 371.42/370.79 t/s.

### gemma-3 decode gain from the RoPE table

2026-11-28; Mesa ANV, version not stated in the source.
`--set kernels.vulkan.tune.device.i8_dot=true`, quiet machine, builds
alternated. gemma-3-1b-it Q4_K_M tg128 went from 15.2 to 18.2 t/s
(`infr bench -p 0 -n 128 -r 3`, two rounds each); the build before the RoPE work
ran at 15.0. Exec time per token went from 65.4 to 54.3 ms. In prefill,
`qk_norm_rope` went from about 20 µs to 8 µs a dispatch.

### Replay against static decode at depth

2026-12-02; Mesa 26.3.1 ANV. Qwen3-0.6B Q4_K_M tg64, f16 KV, three alternated
rounds under `agent-lock perf`: the static split at `c34d1e8c`
(`INFR_SEAM_NO_REPLAY=1`) against the replayed default at `440c828e`.

- End to end: d16384 8.1/8.2/7.6 against 7.3/7.4/7.3 t/s; d32768 3.8/4.4/4.4
  against 3.5/3.5/3.5; d4096 18.8/19.2/19.0 against 19.8/19.3/19.2.
- Per op (`INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`, both binaries, one run):
  d32768 pass 1 is 7.2 ms a call as `attn_decode` and 9.0 ms as
  `attn_decode_dynac`; the combine is 58 against 59 µs.
- Isolated, one backend and one input, 28 layers' caches at Qwen3-0.6B's shape
  (16 query heads, 8 KV heads, hd 128), the two call paths alternated, µs a
  call, static against replay: d32768 7564/7655/7770 against 9751/9810/9740
  (+28%), d16384 3572/3476/3479 against 3727/3644/3704, d4096 792/772/786
  against 790/795/825. With `attn_split.decode_gqa_heads` 2 the gap is gone
  (d32768 6538/6400/6380 against 6374/6450/6430).

### `gemv.kq_fma` decode A/B

Measured 2026-11-27; Mesa ANV, version not stated in the source. With the
`device.i8_dot` row on, `-r 3`, alternated, load under 1.6:

- Qwen3-1.7B Q4_K_M tg128: 10.18/10.20 → 19.14/19.18 t/s.
- gemma-3-1b tg128: 9.13/9.12 → 9.58/9.59 t/s.

### `attn_nc_fa.gqa_heads` prefill A/B

2026-11-30; Mesa ANV 26.3.1.
`infr bench <gguf> --dev D -p 512 -n 0 -d DEPTH -r REPS`,
`INFR_TUNE=attn_nc_fa.gqa_heads=G`, G = 1 and 2 in three rounds ordered 1 2 / 2
1 / 1 2; 128-row prefill chunks; pp reps 3 / 2 / 1 at d0 / d8192 / d32768.
Qwen3-1.7B (16/8 heads) pp512: d0 296.8 → 287.4 (−3.2%), d8192 114.1 → 115.1
(+0.9%), d32768 34.1 → 34.5 (+1.1%); tg64 d0 and d8192 +0.0% and +0.3%.
