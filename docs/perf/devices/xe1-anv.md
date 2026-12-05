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

**2026-12-04 sweep** (`infr` release at `25c5d599`, with
`intel-xe-lp-anv-integrated-mmq-lo`, `intel-xe-lp-anv-integrated-no-dp4a-kq`,
and `intel-xe-lp-anv-integrated-decode-gqa2` active, `tune:c00f1c78`, `--config`
empty file, f16 KV, under `agent-lock perf`). **Shallow rows** (`pp512`,
`tg128`, `tg64@d4096`, `pp4@d4096`) are
`infr compare --sweep --dev Vulkan0 -r 3`. **Depth rows** are
`infr compare --dev Vulkan0 --reps 1` at the contexts practical on this 15 W
iGPU: `8192` (`--turn 2048,256`) on all three models, plus `16384` on
`gemma-3-1b-it` (whose 5:1 sliding-window KV keeps attention cost near-constant
with depth) and `load@16k`, `load@32k`, and `tg256@16k` on `Qwen3-0.6B` (a
single `pp32768` cell on `Qwen3-0.6B` takes ~35 minutes across both tools, so a
full 32k matrix is impractical on this GPU). Larger models (`Qwen3-8B` and
above) are omitted as too slow at depth on this 15 W part.

| Model         | Quant  | Shape               | infr | llama.cpp |  diff |
| ------------- | ------ | ------------------- | ---: | --------: | ----: |
| Qwen3-0.6B    | Q4_K_M | pp512               |  789 |     1,153 |  -32% |
| Qwen3-0.6B    | Q4_K_M | tg128               |   37 |        42 |  -11% |
| Qwen3-0.6B    | Q4_K_M | tg64@d4096          |   21 |        22 |   -6% |
| Qwen3-0.6B    | Q4_K_M | pp4@d4096           |   23 |        69 |  -67% |
| Qwen3-0.6B    | Q4_K_M | pp2@d0              |   43 |        77 |  -44% |
| Qwen3-0.6B    | Q4_K_M | pp4@d0              |   51 |       138 |  -63% |
| Qwen3-0.6B    | Q4_K_M | pp8@d0              |   55 |       199 |  -72% |
| Qwen3-0.6B    | Q4_K_M | pp16@d0             |  193 |       243 |  -21% |
| Qwen3-0.6B    | Q4_K_M | load@8k             |  258 |       199 |  +29% |
| Qwen3-0.6B    | Q4_K_M | load@16k            |  145 |       103 |  +40% |
| Qwen3-0.6B    | Q4_K_M | load@32k            |   72 |        53 |  +37% |
| Qwen3-0.6B    | Q4_K_M | tg256@8k            |   14 |        14 |   -3% |
| Qwen3-0.6B    | Q4_K_M | tg256@16k           |    9 |         9 |   -3% |
| Qwen3-0.6B    | Q4_K_M | pp2@8k              |   14 |        13 |   +8% |
| Qwen3-0.6B    | Q4_K_M | pp4@8k              |   14 |        47 |  -69% |
| Qwen3-0.6B    | Q4_K_M | pp8@8k              |   18 |        57 |  -67% |
| Qwen3-0.6B    | Q4_K_M | pp16@8k             |   43 |        61 |  -28% |
| Qwen3-0.6B    | Q4_K_M | turn pg2048,256@8k  |   63 |        54 |  +18% |
| Qwen3-1.7B    | Q4_K_M | pp512               |  304 |       515 |  -41% |
| Qwen3-1.7B    | Q4_K_M | tg128               |   18 |        16 |   +8% |
| Qwen3-1.7B    | Q4_K_M | tg64@d4096          |   13 |        12 |   +5% |
| Qwen3-1.7B    | Q4_K_M | pp4@d4096           |   21 |        42 |  -51% |
| Qwen3-1.7B    | Q4_K_M | pp2@d0              |   16 |        31 |  -49% |
| Qwen3-1.7B    | Q4_K_M | pp4@d0              |   40 |        61 |  -34% |
| Qwen3-1.7B    | Q4_K_M | pp8@d0              |   36 |        84 |  -57% |
| Qwen3-1.7B    | Q4_K_M | pp16@d0             |   94 |       106 |  -11% |
| Qwen3-1.7B    | Q4_K_M | load@8k             |  170 |       165 |   +3% |
| Qwen3-1.7B    | Q4_K_M | tg256@8k            |    9 |         9 |   +1% |
| Qwen3-1.7B    | Q4_K_M | pp2@8k              |    9 |        17 |  -48% |
| Qwen3-1.7B    | Q4_K_M | pp4@8k              |   13 |        33 |  -59% |
| Qwen3-1.7B    | Q4_K_M | pp8@8k              |   16 |        41 |  -62% |
| Qwen3-1.7B    | Q4_K_M | pp16@8k             |   35 |        46 |  -23% |
| Qwen3-1.7B    | Q4_K_M | turn pg2048,256@8k  |   47 |        42 |  +12% |
| gemma-3-1b-it | Q4_K_M | pp512               |  370 |       839 |  -56% |
| gemma-3-1b-it | Q4_K_M | tg128               |   18 |        20 |  -11% |
| gemma-3-1b-it | Q4_K_M | tg64@d4096          |   18 |        20 |  -11% |
| gemma-3-1b-it | Q4_K_M | pp4@d4096           |   47 |        66 |  -30% |
| gemma-3-1b-it | Q4_K_M | pp2@d0              |   21 |        38 |  -45% |
| gemma-3-1b-it | Q4_K_M | pp4@d0              |   50 |        73 |  -31% |
| gemma-3-1b-it | Q4_K_M | pp8@d0              |   41 |       109 |  -62% |
| gemma-3-1b-it | Q4_K_M | pp16@d0             |   87 |       154 |  -44% |
| gemma-3-1b-it | Q4_K_M | load@8k             |  320 |       604 |  -47% |
| gemma-3-1b-it | Q4_K_M | load@16k            |  288 |       489 |  -41% |
| gemma-3-1b-it | Q4_K_M | tg256@8k            |   17 |        19 |  -11% |
| gemma-3-1b-it | Q4_K_M | tg256@16k           |   16 |        19 |  -12% |
| gemma-3-1b-it | Q4_K_M | pp2@8k              |   20 |        36 |  -45% |
| gemma-3-1b-it | Q4_K_M | pp4@8k              |   44 |        62 |  -30% |
| gemma-3-1b-it | Q4_K_M | pp8@8k              |   32 |        92 |  -66% |
| gemma-3-1b-it | Q4_K_M | pp16@8k             |   66 |       124 |  -46% |
| gemma-3-1b-it | Q4_K_M | pp2@16k             |   18 |         4 | +358% |
| gemma-3-1b-it | Q4_K_M | pp4@16k             |   38 |        58 |  -36% |
| gemma-3-1b-it | Q4_K_M | pp8@16k             |   27 |        85 |  -68% |
| gemma-3-1b-it | Q4_K_M | pp16@16k            |   57 |       111 |  -49% |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@8k  |  104 |       129 |  -20% |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@16k |   96 |       117 |  -19% |

## What the table says

- **Long-context loads and whole turns are ahead on the Qwen3 models**:
  `Qwen3-0.6B` leads `load@8k` by +29%, `load@16k` by +40%, `load@32k` by +37%,
  and `turn pg2048,256@8k` by +18%; `Qwen3-1.7B` leads `load@8k` by +3% and
  `turn pg2048,256@8k` by +12%. On `gemma-3-1b-it` (sliding-window attention, so
  linear GEMMs dominate even at 8k–16k), `load@8k`/`@16k` sit at -47% / -41% and
  whole turns at -20% / -19%.
- **Decode is near parity on `0.6B`/`gemma-3` and slightly ahead on `1.7B`**:
  `tg128` is -11% on `0.6B` and `gemma-3-1b-it`, +8% on `1.7B`; `tg64@d4096` is
  -6% / +5% / -11%; `tg256@8k` and `tg256@16k` sit at -3% to +1% on Qwen3 and
  -12% to -11% on `gemma-3-1b-it`.
- **Short-turn prefills (`pp2`–`pp8`) are the sharpest gap**: across all three
  models, `pp2`/`pp4`/`pp8` sit at -72% to -31% cold and -69% to -30% at depth
  (except `Qwen3-0.6B` `pp2@8k` at +8% and `gemma-3-1b-it` `pp2@16k` at +358%,
  where `llama-bench` drops to 4 t/s). Throughput jumps sharply once the batch
  reaches 16 rows (`pp16@d0` -21% on `0.6B`, -11% on `1.7B`), pointing directly
  at the sub-16 multi-row linear path.
- **Shallow prefill (`pp512`) still lags on the non-dp4a GEMM**: -32% on
  `Qwen3-0.6B`, -41% on `Qwen3-1.7B`, and -56% on `gemma-3-1b-it` (the Xe1 row
  turns `gemm.dp4a_kq` off and runs the scalar K-quant GEMM).

## Post-sweep A/Bs (2026-12-04)

Measured on a release build of `d48e9b9c` after the 2026-12-04 sweep above
(`25c5d599`), under Mesa ANV 26.3.1 (`driverVersion 0x6803001`, i915), f16 KV,
`--config <empty>`, and `agent-lock perf`, three alternated rounds per cell with
round 2 flipped.

### Q8_0 int8 decode (`intel-xe-lp-anv-integrated-decode-int8-q8-0`)

Command:
`infr --config <empty> bench --dev Vulkan0 gemma-3-1b-it-Q4_K_M.gguf -p 0 -n N -d D -r R --set kernels.vulkan.tune.mmv_mw.decode_int8@q8_0=false|true`.

| Model         | Quant  | Shape              | `decode_int8@q8_0=false` (3 rounds, mean) | `decode_int8@q8_0=true` (3 rounds, mean) |   diff |
| ------------- | ------ | ------------------ | ----------------------------------------: | ---------------------------------------: | -----: |
| gemma-3-1b-it | Q4_K_M | tg128 (r=3)        |             17.80/17.53/17.54 (17.62 t/s) |            19.98/20.09/20.09 (20.05 t/s) | +13.8% |
| gemma-3-1b-it | Q4_K_M | tg64@d4096 (r=2)   |             17.19/17.77/17.78 (17.58 t/s) |            19.62/20.00/20.40 (20.01 t/s) | +13.8% |
| gemma-3-1b-it | Q4_K_M | tg256@d8192 (r=1)  |             17.39/17.36/17.39 (17.38 t/s) |            19.51/19.53/19.49 (19.51 t/s) | +12.3% |
| gemma-3-1b-it | Q4_K_M | tg256@d16384 (r=1) |             16.76/16.74/16.71 (16.74 t/s) |            19.14/19.13/19.16 (19.14 t/s) | +14.4% |

**Tolerance (`infr tune check --dev Vulkan0`, `INFR_TOL_REFCACHE=on`):**
`gemma-3-1b-it-Q4_K_M.gguf` PASS on every configuration and greedy check (0
token misses). Movements away from the CPU reference on `gpu` and `gpu-ub32`
decode (with bounds): `kl_max` `0.04417` → `0.04868` (`0.52`), `kl_mean`
`0.005525` → `0.005973` (`0.027`), `logit_dev_max` `0.04116` → `0.04153`
(`0.15`), `topk_cos_min` `0.9462` → `0.9411` (`0.7106`).

### Small-batch int8 multi-row GEMV (`intel-xe-lp-anv-integrated-mrow-int8-small`)

Measured on a release build of `5879322a` plus the `mmv_mrow.*` tuning
parameters under Mesa ANV 26.3.1 (`driverVersion 0x6803001`, i915), f16 KV,
`--config <empty>`, and `agent-lock perf`, three alternated rounds per cell with
round 2 flipped. Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p P -n 0 [-d D] -r R`
default (`mmv_mrow.min_elems=8388608`, `mmv_mrow.min_m=3`) against
`--set kernels.vulkan.tune.mmv_mrow.min_elems=0 --set kernels.vulkan.tune.mmv_mrow.min_m=2`
(keeping `mmv_mrow.max_out_f=65536`; default llama-bench workload).

| Model         | Quant  | Shape           |         Default (3 rounds, mean) | `min_elems=0, min_m=2` (3 rounds, mean) |    diff |
| ------------- | ------ | --------------- | -------------------------------: | --------------------------------------: | ------: |
| Qwen3-0.6B    | Q4_K_M | pp2 (r=3)       |     43.09/43.15/43.22 (43.2 t/s) |            88.08/87.97/87.91 (88.0 t/s) | +103.9% |
| Qwen3-0.6B    | Q4_K_M | pp4 (r=3)       |     50.68/50.63/50.55 (50.6 t/s) |        157.05/156.65/155.68 (156.5 t/s) | +209.1% |
| Qwen3-0.6B    | Q4_K_M | pp8 (r=3)       |     54.94/54.95/54.96 (55.0 t/s) |        195.15/194.68/195.30 (195.0 t/s) | +254.9% |
| Qwen3-0.6B    | Q4_K_M | pp16 (r=3)      | 194.37/193.96/194.10 (194.1 t/s) |        377.27/376.12/376.32 (376.6 t/s) |  +94.0% |
| Qwen3-0.6B    | Q4_K_M | pp4@d4096 (r=1) |     23.21/23.20/23.14 (23.2 t/s) |            33.56/33.48/33.48 (33.5 t/s) |  +44.5% |
| Qwen3-0.6B    | Q4_K_M | pp8@d4096 (r=1) |     24.40/24.36/24.36 (24.4 t/s) |            35.79/35.88/35.71 (35.8 t/s) |  +46.9% |
| Qwen3-1.7B    | Q4_K_M | pp2 (r=3)       |     16.08/16.08/16.09 (16.1 t/s) |            42.80/42.83/42.57 (42.7 t/s) | +165.7% |
| Qwen3-1.7B    | Q4_K_M | pp4 (r=3)       |     39.80/39.85/39.77 (39.8 t/s) |            66.67/66.69/66.67 (66.7 t/s) |  +67.5% |
| Qwen3-1.7B    | Q4_K_M | pp8 (r=3)       |     36.00/36.03/36.01 (36.0 t/s) |            57.30/57.34/57.23 (57.3 t/s) |  +59.1% |
| Qwen3-1.7B    | Q4_K_M | pp16 (r=3)      |     94.47/94.46/94.30 (94.4 t/s) |        112.81/112.98/112.92 (112.9 t/s) |  +19.6% |
| gemma-3-1b-it | Q4_K_M | pp2 (r=3)       |     21.22/21.21/21.23 (21.2 t/s) |            56.84/56.69/56.84 (56.8 t/s) | +167.6% |
| gemma-3-1b-it | Q4_K_M | pp4 (r=3)       |     50.10/49.99/50.08 (50.1 t/s) |            86.76/86.78/86.50 (86.7 t/s) |  +73.2% |
| gemma-3-1b-it | Q4_K_M | pp8 (r=3)       |     41.16/41.23/41.23 (41.2 t/s) |            62.70/62.72/62.77 (62.7 t/s) |  +52.2% |
| gemma-3-1b-it | Q4_K_M | pp16 (r=3)      |     87.40/87.45/87.15 (87.3 t/s) |        127.53/127.68/127.43 (127.5 t/s) |  +46.0% |
| gemma-3-1b-it | Q4_K_M | pp4@d8192 (r=1) |     43.49/43.43/43.16 (43.4 t/s) |            64.29/63.68/64.24 (64.1 t/s) |  +47.8% |

**Tolerance (`infr tune check --dev Vulkan0`, `INFR_TOL_REFCACHE=on`):**
`Qwen3-0.6B-Q4_K_M.gguf` and `gemma-3-1b-it-Q4_K_M.gguf` PASS every
configuration and greedy check (0 token misses). Movements away from the CPU
reference (moving `m <= 16` short prompts from two-code `mmq_lo` to one-code
`native_mmv_mrow`, all well inside Int8 bounds): on `Qwen3-0.6B` (`gpu` and
`gpu-ub32`): `first kl_max` `1.665e-6` → `0.03510` (`0.070`), `first kl_mean`
`1.158e-6` → `0.01832` (`0.039`), `first logit_dev_max` `2.558e-4` → `0.03423`
(`0.052`), `first rank_max` `0` → `1` (`5`), `first topk_cos_min` `1.0` →
`0.9958` (`0.9687`), `prefill kl_max` `6.034e-6`/`1.047e-5` → `0.005552`
(`0.045`), `prefill kl_mean` `1.084e-6`/`1.123e-6` → `0.001670` (`0.0041`),
`prefill logit_dev_max` `4.971e-4`/`0.006006` → `0.01187` (`0.049`),
`prefill topk_cos_min` `1.0` → `0.9956` (`0.9687`), and on `gpu`
`decode logit_dev_max` `0.01474` → `0.01668` (`0.049`), `decode rank_max` `0` →
`1` (`5`); on `gemma-3-1b-it` (`gpu` and `gpu-ub32`): `first kl_max` `4.391e-5`
→ `0.006297` (`1.800`), `first kl_mean` `4.026e-5` → `0.003222` (`1.200`),
`first logit_dev_max` `9.659e-4` → `0.02722` (`0.190`), `first topk_cos_min`
`0.999958` → `0.999650` (`>= 0.010`), `prefill kl_max` `9.298e-4` → `0.03688`
(`0.520`), `prefill kl_mean` `4.239e-5` → `0.006090` (`0.027`),
`prefill logit_dev_max` `0.002796` → `0.02405` (`0.150`), `prefill rank_max` `0`
→ `1` (`5`), `prefill topk_cos_min` `0.9989` → `0.9566` (`0.7106`).

### 4-block K-tiled vectorized Q5_0 and Q8_0 MMQ (`native_gemm_mmq_q5_0.comp`, `native_gemm_mmq_q8_0.comp`)

Measured on a release build of the 4-block K-tiled vectorized MMQ shaders
against baseline `0aa27fb7` under Mesa ANV 26.3.1 (`driverVersion 0x6803001`,
i915), f16 KV, `--config <empty>`, and `agent-lock perf`, three alternated
rounds per cell with round 2 flipped. Command:
`infr --config <empty> bench --dev Vulkan0 gemma-3-1b-it-Q4_K_M.gguf -p N -n 0 -r R`
(default llama-bench workload).

| Model         | Quant  | Shape         | Baseline `0aa27fb7` (3 rounds, mean) | 4-block K-tiled MMQ (3 rounds, mean) |   diff |
| ------------- | ------ | ------------- | -----------------------------------: | -----------------------------------: | -----: |
| gemma-3-1b-it | Q4_K_M | pp512 (r=3)   |        372.0/371.7/371.7 (371.8 t/s) |        577.9/576.7/578.0 (577.5 t/s) | +55.3% |
| gemma-3-1b-it | Q4_K_M | pp8192 (r=1)  |        320.3/319.7/320.5 (320.2 t/s) |        462.5/462.8/462.9 (462.7 t/s) | +44.5% |
| gemma-3-1b-it | Q4_K_M | pp16384 (r=1) |        288.4/288.3/288.3 (288.3 t/s) |        398.7/398.5/398.6 (398.6 t/s) | +38.3% |

**Tolerance (`infr tune check --dev Vulkan0`, `INFR_TOL_REFCACHE=on`):** 100%
bit-identical to baseline `0aa27fb7` on `gemma-3-1b-it-Q4_K_M.gguf` (0 metric
differences across all 164 metrics, PASS, 0 greedy token misses).

### Small-projection int8 decode (`intel-xe-lp-anv-integrated-mmv-mw-min-elems`)

Measured on a release build of `530f02b0` plus Slice 4A (`OUTS4` clustered
subgroup reduction and `mmv_mw.min_elems`) under Mesa ANV 26.3.1
(`driverVersion 0x6803001`, i915), f16 KV, `--config <empty>`, and
`agent-lock perf`, three alternated rounds per cell with round 2 flipped.
Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p 0 -n N [-d D] -r R --set kernels.vulkan.tune.mmv_mw.min_elems=2097152|0`
(default llama-bench workload).

| Model         | Quant  | Shape             | `min_elems=2097152` (3 rounds, mean) | `min_elems=0` (3 rounds, mean) |  diff |
| ------------- | ------ | ----------------- | -----------------------------------: | -----------------------------: | ----: |
| gemma-3-1b-it | Q4_K_M | tg128 (r=3)       |            20.5/20.1/20.1 (20.2 t/s) |      21.5/21.5/21.5 (21.5 t/s) | +6.3% |
| gemma-3-1b-it | Q4_K_M | tg64@d4096 (r=2)  |            19.8/19.8/19.9 (19.8 t/s) |      20.8/20.8/21.0 (20.9 t/s) | +5.2% |
| gemma-3-1b-it | Q4_K_M | tg256@d8192 (r=1) |            19.5/19.4/19.5 (19.5 t/s) |      20.5/20.5/20.5 (20.5 t/s) | +5.3% |
| Qwen3-0.6B    | Q4_K_M | tg128 (r=3)       |            37.1/37.2/37.1 (37.1 t/s) |      40.8/40.6/40.5 (40.6 t/s) | +9.4% |

### FP32 decode GEMVs on Xe1 (`intel-xe-lp-anv-integrated-gemv-kq-fma`)

Measured on the same release build of `530f02b0` plus Slice 4A over
`mmv_mw.min_elems=0` under Mesa ANV 26.3.1 (`driverVersion 0x6803001`, i915),
f16 KV, `--config <empty>`, and `agent-lock perf`, three alternated rounds per
cell with round 2 flipped. Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p 0 -n N [-d D] -r R --set kernels.vulkan.tune.mmv_mw.min_elems=0 --set kernels.vulkan.tune.gemv.kq_fma=false|true`
(default llama-bench workload).

| Model         | Quant  | Shape             | `gemv.kq_fma=false` (3 rounds, mean) | `gemv.kq_fma=true` (3 rounds, mean) |  diff |
| ------------- | ------ | ----------------- | -----------------------------------: | ----------------------------------: | ----: |
| Qwen3-0.6B    | Q4_K_M | tg128 (r=3)       |            40.6/40.5/40.5 (40.5 t/s) |           43.4/43.4/43.4 (43.4 t/s) | +7.1% |
| Qwen3-0.6B    | Q4_K_M | tg64@d4096 (r=2)  |            21.4/22.0/21.8 (21.7 t/s) |           22.4/22.7/23.2 (22.8 t/s) | +4.8% |
| Qwen3-0.6B    | Q4_K_M | tg256@d8192 (r=1) |            14.4/14.4/14.4 (14.4 t/s) |           14.8/14.8/14.8 (14.8 t/s) | +2.8% |
| Qwen3-1.7B    | Q4_K_M | tg128 (r=3)       |            17.2/17.2/17.2 (17.2 t/s) |           17.9/17.8/17.8 (17.8 t/s) | +3.7% |
| Qwen3-1.7B    | Q4_K_M | tg64@d4096 (r=1)  |            12.4/12.4/12.5 (12.4 t/s) |           12.8/12.8/12.9 (12.8 t/s) | +3.2% |
| gemma-3-1b-it | Q4_K_M | tg128 (r=3)       |            21.6/21.5/21.5 (21.5 t/s) |           21.6/21.6/21.6 (21.6 t/s) | +0.3% |

**Tolerance (`infr tune check --dev Vulkan0`, both rows active together, against
`901be619` baseline):** `Qwen3-0.6B-Q4_K_M.gguf` and `gemma-3-1b-it-Q4_K_M.gguf`
PASS every configuration and greedy check (0 token misses). On `Qwen3-0.6B`,
`gpu`/`gpu-ub32` decode improved sharply (`kl_max` `0.005809`/`0.004723` →
`5.248e-4`, bound `0.045`; `kl_mean` `8.916e-4`/`8.889e-4` → `1.830e-4`, bound
`0.0041`; `topk_cos_min` `0.9952`/`0.9966` → `0.9997`, bound `0.9687`;
`logit_dev_max` `0.01668`/`0.01926` → `0.009414`, bound `0.049`), while
`gpu-float-ub32` decode moved within bounds (`kl_max` `1.072e-5` → `2.343e-5`,
bound `8.5e-5`; `kl_mean` `1.039e-6` → `1.517e-6`, bound `7.3e-6`;
`topk_cos_min` `0.999994` → `0.999977`, bound `0.999900`; `logit_dev_max`
`4.254e-4` → `4.637e-4`, bound `0.0019`), `gpu-float`/`gpu-float-static`
`logit_dev_max` `3.663e-4` → `3.915e-4` (`0.0019`), and `gpu-kv-q8-float`
`kl_max` `0.004651` → `0.007478` (`0.039`), `kl_mean` `7.821e-4` → `9.899e-4`
(`0.0025`), `logit_dev_max` `0.01357` → `0.01495` (`0.031`). On `gemma-3-1b-it`,
float configs all improved (`kl_max` `5.312e-4` → `4.451e-4`) while
`gpu`/`gpu-ub32` decode moved within bounds (`kl_max` `0.04868` → `0.1079`,
bound `0.52`; `kl_mean` `0.005973` → `0.01554`, bound `0.027`; `topk_cos_min`
`0.9411` → `0.8601`, bound `0.7106`; `logit_dev_max` `0.04153` → `0.09105`,
bound `0.15`; `rank_max` `1` → `2`, bound `5`).

### Short-turn deep attention (`intel-xe-lp-anv-integrated-attn-depth-short`)

Measured on a release build of `fe731f7f` plus Slice 5 attention parameters
under Mesa ANV 26.3.1 (`driverVersion 0x6803001`, i915), f16 KV,
`--config <empty>`, and `agent-lock perf`, three alternated rounds per cell with
round 2 flipped. Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p P -n 0 [-d D] -r 1`
default against
`--set kernels.vulkan.tune.attn_mrows.min_rows=4 --set kernels.vulkan.tune.attn_mrows.min_kv=2048 --set kernels.vulkan.tune.attn_flash.min_kv_deep=1024 --set kernels.vulkan.tune.attn_nc_fa.gqa_heads=2`
(default llama-bench workload). `attn_mrows.min_rows` stays at `4` because a
`pp2@d4096` probe regressed `28.6` → `24.1 t/s`.

| Model         | Quant  | Shape            |      Default (3 rounds, mean) |          Row (3 rounds, mean) |    diff |
| ------------- | ------ | ---------------- | ----------------------------: | ----------------------------: | ------: |
| Qwen3-0.6B    | Q4_K_M | pp4@d4096 (r=1)  |     33.8/33.7/33.8 (33.8 t/s) |     45.6/45.4/45.4 (45.5 t/s) |  +34.6% |
| Qwen3-0.6B    | Q4_K_M | pp8@d4096 (r=1)  |     36.4/36.2/36.3 (36.3 t/s) |     69.1/70.0/70.3 (69.8 t/s) |  +92.3% |
| Qwen3-0.6B    | Q4_K_M | pp16@d4096 (r=1) |     40.3/40.1/40.4 (40.3 t/s) | 138.5/137.8/138.4 (138.2 t/s) | +243.3% |
| Qwen3-0.6B    | Q4_K_M | pp4@d8192 (r=1)  |     18.1/18.0/18.0 (18.0 t/s) |     26.7/26.6/26.7 (26.7 t/s) |  +47.9% |
| Qwen3-0.6B    | Q4_K_M | pp8@d8192 (r=1)  |     24.4/24.4/24.4 (24.4 t/s) |     42.9/43.0/42.9 (42.9 t/s) |  +76.0% |
| Qwen3-0.6B    | Q4_K_M | pp16@d8192 (r=1) |     48.7/48.7/48.5 (48.6 t/s) |     84.6/84.4/84.6 (84.5 t/s) |  +73.8% |
| Qwen3-1.7B    | Q4_K_M | pp4@d8192 (r=1)  |     15.7/15.6/15.7 (15.7 t/s) |     21.7/21.7/21.7 (21.7 t/s) |  +38.5% |
| Qwen3-1.7B    | Q4_K_M | pp8@d8192 (r=1)  |     18.9/18.8/18.8 (18.8 t/s) |     28.4/28.0/28.2 (28.2 t/s) |  +49.7% |
| Qwen3-1.7B    | Q4_K_M | pp16@d8192 (r=1) |     37.5/37.6/37.5 (37.5 t/s) |     55.8/55.6/55.5 (55.6 t/s) |  +48.2% |
| gemma-3-1b-it | Q4_K_M | pp4@d8192 (r=1)  |     65.1/65.3/65.3 (65.2 t/s) |     65.2/64.7/63.9 (64.6 t/s) |   -1.0% |
| gemma-3-1b-it | Q4_K_M | pp8@d8192 (r=1)  |     61.7/61.6/61.5 (61.6 t/s) |     61.6/61.6/61.6 (61.6 t/s) |   +0.0% |
| gemma-3-1b-it | Q4_K_M | pp16@d8192 (r=1) | 124.5/124.5/124.5 (124.5 t/s) | 124.2/124.0/124.1 (124.1 t/s) |   -0.3% |
| gemma-3-1b-it | Q4_K_M | load@8k (r=1)    | 462.5/462.6/462.7 (462.6 t/s) | 461.9/461.7/461.3 (461.6 t/s) |   -0.2% |

`gemma-3-1b-it` (5:1 SWA, 1 KV head) stays flat within noise across all four
cells.

**Parity (GPU tests on `Vulkan0`):** All four attention parity tests PASS
(`attention_prefill_nc_fa_gqa_is_bit_identical`,
`attention_prefill_nc_fa_matches_cpu`, `attn_kv_split_mrows_masked_nonfinite_v`,
`attn_partial_mrows_bda_matches_bound`); `attn_nc_fa.gqa_heads = 2` is
bit-identical to `1`.

### 1-warp K-quant decode (`intel-xe-lp-anv-integrated-gemv-kq-warp`)

Measured on a release build of `1fb35ed9` plus Slice 4B (`native_gemv_kq_warp`
and `native_gemv_kq_warp_mrow`, `gemv.kq_warp_rows = 2`) under Mesa ANV 26.3.1
(`driverVersion 0x6803001`, i915), f16 KV, `--config <empty>`, and
`agent-lock perf`, three alternated rounds per cell with round 2 flipped.
Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p 0 -n N [-d D] -r R --set kernels.vulkan.tune.gemv.kq_warp=false|true`
(default llama-bench workload).

| Model         | Quant  | Shape             | `gemv.kq_warp=false` (3 rounds, mean) | `gemv.kq_warp=true` (3 rounds, mean) |   diff |
| ------------- | ------ | ----------------- | ------------------------------------: | -----------------------------------: | -----: |
| Qwen3-0.6B    | Q4_K_M | tg128 (r=3)       |             35.7/34.7/34.7 (35.0 t/s) |            43.6/43.5/43.5 (43.5 t/s) | +24.3% |
| Qwen3-0.6B    | Q4_K_M | tg64@d4096 (r=2)  |             19.4/19.2/19.7 (19.4 t/s) |            22.3/22.3/22.8 (22.5 t/s) | +15.6% |
| Qwen3-0.6B    | Q4_K_M | tg256@d8192 (r=1) |             13.2/13.2/13.2 (13.2 t/s) |            14.8/14.8/14.8 (14.8 t/s) | +12.1% |
| Qwen3-1.7B    | Q4_K_M | tg128 (r=3)       |             15.3/15.3/15.3 (15.3 t/s) |            16.6/16.6/16.6 (16.6 t/s) |  +8.5% |
| Qwen3-1.7B    | Q4_K_M | tg64@d4096 (r=1)  |             11.3/11.3/11.3 (11.3 t/s) |            12.1/12.2/12.1 (12.1 t/s) |  +7.4% |
| gemma-3-1b-it | Q4_K_M | tg128 (r=3)       |             20.3/20.2/20.3 (20.3 t/s) |            21.1/21.2/21.2 (21.2 t/s) |  +4.4% |

**Parity & tolerance (`Vulkan0`):** `kq_warp_gemv_and_mrow_parity` PASS (100%
bit-identical decode vs MTP verify across `Q4_K`/`Q6_K`, `NR` = 2 and 4).
`infr tune check --dev Vulkan0` on `Qwen3-0.6B-Q4_K_M.gguf` and
`gemma-3-1b-it-Q4_K_M.gguf` PASS every configuration and greedy check (0 token
misses). Default `gpu`/`gpu-ub32` decode accuracy improved on both models
(`Qwen3-0.6B` `kl_max` `5.248e-4` → `5.191e-4`, `kl_mean` `1.830e-4` →
`1.811e-4`, `topk_cos_min` `0.999694` → `0.999696`, `logit_dev_max` `0.009414` →
`0.009373`; `gemma-3-1b-it` `kl_max` `0.1079` → `0.05336`, `kl_mean` `0.01554` →
`0.007765`, `topk_cos_min` `0.8601` → `0.9342`, `logit_dev_max` `0.09105` →
`0.05822`, `rank_max` `2` → `1`). Float-only decode moved within bounds:
`Qwen3-0.6B` `gpu-float`/`gpu-float-static` `kl_max` `6.061e-6` → `1.719e-5`
(`8.5e-5`), `kl_mean` `1.061e-6` → `1.718e-6` (`7.3e-6`), `topk_cos_min`
`0.999994` → `0.999983` (`0.999900`), `logit_dev_max` `3.915e-4` → `3.983e-4`
(`0.0019`), `gpu-float-ub32` `kl_mean` `1.517e-6` → `1.799e-6`, `logit_dev_max`
`4.637e-4` → `4.726e-4` while `kl_max` improved `2.343e-5` → `1.827e-5`,
`gpu-kv-q8-float` `kl_max` `0.007478` → `0.01054` (`0.039`), `kl_mean`
`9.899e-4` → `0.001033` (`0.0025`), `topk_cos_min` `0.9975` → `0.9971`
(`0.9479`); `gemma-3-1b-it` all 6 float configs `kl_max` `4.451e-4` → `5.349e-4`
(`0.0018`/`0.021`), `kl_mean` `2.500e-5` → `3.108e-5` (`1.2e-4`/`0.0017`),
`topk_cos_min` `0.999800` → `0.999769` (`0.9979`/`0.9790`), `logit_dev_max`
`0.006705` → `0.007249` (`0.012`/`0.042`).

### Wide `dp4a` prefill MMQ (`intel-xe-lp-anv-integrated-gemm-mmq-wide`)

Measured under Mesa ANV 26.3.1 (`driverVersion 0x6803001`, i915), f16 KV,
`gemm.mmq_lo = true`, `--config <empty>`, and `agent-lock perf`, three
alternated rounds per cell with round 2 flipped. Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p P -n 0 -r R --set kernels.vulkan.tune.gemm.mmq_wide=off|128x64`.

| Model         | Quant  | Shape        | `gemm.mmq_wide=off` (3 rounds, mean) | `gemm.mmq_wide=128x64` (3 rounds, mean) |   diff |
| ------------- | ------ | ------------ | -----------------------------------: | --------------------------------------: | -----: |
| Qwen3-0.6B    | Q4_K_M | pp128 (r=3)  |     878.76/879.18/877.82 (878.6 t/s) |        896.25/896.46/893.91 (895.5 t/s) |  +1.9% |
| Qwen3-0.6B    | Q4_K_M | pp512 (r=3)  |     789.80/790.02/789.52 (789.8 t/s) |        802.87/802.61/803.07 (802.9 t/s) |  +1.7% |
| Qwen3-0.6B    | Q4_K_M | pp8192 (r=1) |     259.89/259.61/259.55 (259.7 t/s) |        261.06/260.97/260.77 (260.9 t/s) |  +0.5% |
| Qwen3-1.7B    | Q4_K_M | pp512 (r=3)  |     304.29/304.18/304.59 (304.4 t/s) |        352.53/352.45/353.68 (352.9 t/s) | +15.9% |
| Qwen3-1.7B    | Q4_K_M | pp4096 (r=1) |     223.20/223.07/222.87 (223.0 t/s) |        248.45/248.24/248.07 (248.3 t/s) | +11.3% |
| gemma-3-1b-it | Q4_K_M | pp512 (r=3)  |     575.81/576.20/576.18 (576.1 t/s) |        597.49/604.99/606.64 (603.0 t/s) |  +4.7% |
| gemma-3-1b-it | Q4_K_M | pp8192 (r=1) |     461.43/461.73/462.04 (461.7 t/s) |        480.95/480.87/480.91 (480.9 t/s) |  +4.2% |

**Parity & tolerance (`Vulkan0`):**
`mmq_wide_matches_mmq_and_decomposition_across_all_16_builds` PASS (100% bitwise
identical to the 64×64 MMQ kernels across all 16 SPIR-Vs).
`infr tune check --config <empty> --dev Vulkan0 --set kernels.vulkan.tune.gemm.mmq_wide=128x64`
PASS on both models: `Qwen3-0.6B-Q4_K_M` PASS every configuration (`0` greedy
misses); `gemma-3-1b-it-Q4_K_M` `gpu (Int8)` first `kl_max` `0.006297`
(`<= 1.800`), prefill `kl_max` `0.036882` (`<= 0.520`), prefill `kl_mean`
`0.006090` (`<= 0.027`), decode `kl_mean` `0.007765` (`<= 0.027`), `0/70` greedy
misses.

### Non-saturating `dotPacked4x8EXT` across all int8 `dp4a` shaders

Measured against `afafc120` under Mesa ANV 26.3.1, f16 KV, `--config <empty>`,
and `agent-lock perf`, three alternated rounds per cell with round 2 flipped
(same shader change that gained +19.2% to +45.5% on MX550). Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p P -n N -r R`.

| Model         | Quant  | Shape       | Baseline `afafc120` (3 rounds, mean) | Non-saturating `dp4a` (3 rounds, mean) |  diff |
| ------------- | ------ | ----------- | -----------------------------------: | -------------------------------------: | ----: |
| Qwen3-0.6B    | Q4_K_M | pp16 (r=3)  |     375.26/376.20/375.70 (375.7 t/s) |       374.82/376.94/376.07 (375.9 t/s) | +0.1% |
| Qwen3-0.6B    | Q4_K_M | pp64 (r=3)  |     735.56/736.09/735.37 (735.7 t/s) |       723.05/723.60/723.21 (723.3 t/s) | -1.7% |
| gemma-3-1b-it | Q4_K_M | pp64 (r=3)  |     547.02/545.29/546.91 (546.4 t/s) |       533.27/533.52/533.07 (533.3 t/s) | -2.4% |
| gemma-3-1b-it | Q4_K_M | tg128 (r=3) |         21.25/21.14/21.11 (21.2 t/s) |           21.10/21.07/21.05 (21.1 t/s) | -0.4% |

On Xe1 (where hardware `dp4a` already accelerates saturating accumulate), `pp16`
and `tg128` are flat and 64×64 MMQ `pp64` shows a small -1.7% to -2.4% delta
from separate `OpIAdd`; `pp128+` stays on `native_gemm_mmq_wide` (already
non-saturating). GPU parity passed 15/15 `sg16`-supported tests on `Vulkan0`.

### Default prefill chunk height (`submit.ubatch_rows = 256`)

Measured on a release build of `07732677` under Mesa ANV 26.3.1
(`driverVersion 0x6803001`, i915), f16 KV, `--config <empty>`, and
`agent-lock perf`, three alternated rounds per cell with round 2 flipped
(`intel-xe-lp-anv-integrated-submit-ubatch-rows`). Command:
`infr --config <empty> bench --dev Vulkan0 <model> -p P -n 0 -r R -u 128|256`
(default llama-bench workload).

| Model         | Quant  | Shape        |         `u=128` (3 rounds, mean) |         `u=256` (3 rounds, mean) |   diff |
| ------------- | ------ | ------------ | -------------------------------: | -------------------------------: | -----: |
| Qwen3-0.6B    | Q4_K_M | pp512 (r=3)  | 801.90/803.29/801.48 (802.2 t/s) | 928.83/930.07/927.35 (928.8 t/s) | +15.8% |
| Qwen3-0.6B    | Q4_K_M | pp8192 (r=1) | 261.46/260.93/261.46 (261.3 t/s) | 274.10/274.32/274.23 (274.2 t/s) |  +4.9% |
| Qwen3-1.7B    | Q4_K_M | pp512 (r=3)  | 353.00/352.96/353.38 (353.1 t/s) | 363.52/364.39/364.61 (364.2 t/s) |  +3.1% |
| Qwen3-1.7B    | Q4_K_M | pp4096 (r=1) | 248.30/248.31/248.47 (248.4 t/s) | 256.12/256.18/256.09 (256.1 t/s) |  +3.1% |
| gemma-3-1b-it | Q4_K_M | pp512 (r=3)  | 606.51/606.66/605.53 (606.2 t/s) | 679.60/679.35/679.66 (679.5 t/s) | +12.1% |
| gemma-3-1b-it | Q4_K_M | pp8192 (r=1) | 481.03/481.19/481.00 (481.1 t/s) | 572.94/574.14/573.23 (573.4 t/s) | +19.2% |

`submit.ubatch_rows` changes only the default prefill chunk height (the same
kernel path already verified across `gpu` and `gpu-ub32` in `infr tune check`),
while explicit `device.ubatch` / `INFR_UBATCH` / `--ubatch` and adaptive VRAM
placement clamps still take precedence.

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
