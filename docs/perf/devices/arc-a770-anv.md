# Intel Arc A770 (DG2, Xe1, 16 GB) — Mesa ANV

| Row                  | Value                                                                                                                                                                                                         |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Intel(R) Arc(tm) A770 Graphics (DG2), `IntelXe1`, PCI id `8086:56a0`, 32 Xe-cores; 48 KB shared memory, subgroup 8–32 (sgp 16), no 16×16×16 cooperative matrix; f16/bf16/bf16dot/int8/int8dot/sgrot supported |
| Device memory        | 15.91 GiB device-local, not unified                                                                                                                                                                           |
| Host                 | AMD Ryzen 5 5600G with Radeon Graphics (6 physical cores pinned: `0,2,4,6,8,10`); 62.2 GiB (66,775,597,056 B) DDR4, 0 B swap                                                                                  |
| Driver               | Mesa ANV 26.2.4 (`26.2.4-1ubuntu1~26.04.1`, `INTEL_OPEN_SOURCE_MESA`, `driverVersion 0x6802004`), `xe` KMD                                                                                                    |
| OS                   | Unraid Linux, kernel `6.18.64-Unraid`, Linux container                                                                                                                                                        |
| Owner                | `netkid4ever` (Unraid Arc A770 box)                                                                                                                                                                           |
| Last full sweep      | 2027-01-01: `Qwen3-1.7B` `Q4_K_M` and `gemma-4-E2B-it-qat-UD` `Q4_K_XL` at `infr` `e1444ac9` (v0.12.0), `llama.cpp` `96585a55b` (build 13741); see Runs                                                       |

## Lagging (infr/llama < 1.0)

| Model                 | Quant   | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| --------------------- | ------- | --------------- | -------: | ------------: | ---------: | --- |
| Qwen3-1.7B            | Q4_K_M  | pp512@d0        |     2971 |          4053 |      0.733 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp2@d0          |     260† |           297 |      0.876 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp8k@d0         |     2317 |          2883 |      0.803 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp16k@d0        |     1726 |          2076 |      0.831 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp32k@d0        |     1093 |          1281 |      0.853 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp512@d16k      |     1195 |          1259 |      0.949 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp4k@d16k       |     1054 |          1199 |      0.879 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp2@d16k        |     59.9 |           121 |      0.493 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp8@d16k        |     62.2 |           106 |      0.587 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp4k@d32k       |      499 |           687 |      0.726 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp2@d32k        |     38.1 |          73.0 |      0.522 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp8@d32k        |     32.6 |          54.4 |      0.599 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pg2048,256@d32k |      237 |           239 |      0.991 | 1   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp512@d0        |     2261 |         6353† |      0.356 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp8k@d0         |     1944 |          4627 |      0.420 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp16k@d0        |     1412 |          3225 |      0.438 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp32k@d0        |      890 |          1918 |      0.464 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp512@d16k      |      956 |          1855 |      0.515 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp4k@d16k       |      810 |          1749 |      0.463 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp512@d32k      |      373 |          1001 |      0.373 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp4k@d32k       |      483 |          1005 |      0.481 | 2   |

## Winning (infr/llama >= 1.0)

| Model                 | Quant   | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| --------------------- | ------- | --------------- | -------: | ------------: | ---------: | --- |
| Qwen3-1.7B            | Q4_K_M  | tg128@d0        |      163 |           155 |      1.046 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp4@d0          |     492† |           467 |      1.054 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp8@d0          |      788 |           702 |      1.123 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp16@d0         |      953 |           261 |      3.648 | 1   |
| Qwen3-1.7B            | Q4_K_M  | tg64@d4k        |      124 |           117 |      1.059 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp4@d4k         |      283 |           233 |      1.214 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp4@d16k        |      117 |           102 |      1.142 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp16@d16k       |      117 |          65.8 |      1.777 | 1   |
| Qwen3-1.7B            | Q4_K_M  | tg256@d16k      |     73.0 |          67.8 |      1.077 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pg2048,256@d16k |      428 |           381 |      1.123 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp512@d32k      |      749 |           689 |      1.088 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp4@d32k        |     73.4 |          54.0 |      1.358 | 1   |
| Qwen3-1.7B            | Q4_K_M  | pp16@d32k       |     63.3 |          38.5 |      1.643 | 1   |
| Qwen3-1.7B            | Q4_K_M  | tg256@d32k      |     57.9 |          45.4 |      1.273 | 1   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | tg128@d0        |     90.3 |          56.9 |      1.587 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp2@d0          |     159† |           119 |      1.338 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp4@d0          |     279† |           227 |      1.230 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp8@d0          |      495 |           395 |      1.253 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp16@d0         |      660 |           431 |      1.532 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | tg64@d4k        |     75.0 |          46.2 |      1.622 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp4@d4k         |      184 |           150 |      1.222 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp2@d16k        |     86.1 |          53.4 |      1.613 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp4@d16k        |      102 |          78.3 |      1.305 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp8@d16k        |      148 |           104 |      1.420 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp16@d16k       |      175 |           150 |      1.166 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | tg256@d16k      |     52.0 |          31.5 |      1.650 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pg2048,256@d16k |      308 |           234 |      1.314 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp2@d32k        |     64.0 |          33.3 |      1.924 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp4@d32k        |     65.1 |          45.1 |      1.443 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp8@d32k        |     90.7 |          65.3 |      1.390 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pp16@d32k       |      103 |          94.0 |      1.092 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | tg256@d32k      |     46.5 |          21.1 |      2.198 | 2   |
| gemma-4-E2B-it-qat-UD | Q4_K_XL | pg2048,256@d32k |      236 |           153 |      1.546 | 2   |

### Runs

- **Run 1 — 2027-01-01 (20270101T203153Z–20270101T212406Z), `standard`**
  - infr: `e1444ac9` (v0.12.0), ubatch 1024 (pinned: false), KV f16/f16
  - llama.cpp: binary `llama-bench`, build_commit `96585a55b`, build `13741`,
    fork `not recorded`, build type `not recorded`, ubatch 512, KV f16/f16
  - Device: infr Vulkan (name `Intel(R) Arc(tm) A770 Graphics (DG2)`, index 0,
    vendor `intel`, driver `INTEL_OPEN_SOURCE_MESA` `0x6802004`); llama.cpp
    gpu_info `Intel(R) Arc(tm) A770 Graphics (DG2)`, backends `Vulkan`, cpu_info
    `AMD Ryzen 5 5600G with Radeon Graphics`
  - Host: OS `Linux 6.18.64-Unraid`, CPU
    `AMD Ryzen 5 5600G with Radeon Graphics`, RAM 62.2 GiB (66775597056 B)
  - Command: `infr-a compare --standard --dev Vulkan0 Qwen3-1.7B-Q4_K_M.gguf`
  - Arm order: ABBA (llama.cpp first at depth), reps `-r 3` (2 round(s) per
    cell)
  - Settings: ubatch flag `tool-default`, threads `tool-default`, config `none`,
    tuning hash `74078f6e`, match
    `vendor=intel arch=IntelXe1 driver=INTEL_OPEN_SOURCE_MESA integrated=false device_id=0x56a0 cu=32 subgroup=8-32 driver_version=0x6802004`,
    `--set` `none`, `INFR_TUNE` `none`
  - gatr perf: not recorded
  - Load: start 0.93, end 1.32, range 0.93–3.82
  - Rep pauses (ms): Qwen3-1.7B (tg64@d4k 84.4, pp4@d4k 86.1, pp512@d16k 345.3,
    pp4k@d16k 352.8, pp2@d16k 350.6, pp4@d16k 352.9, pp8@d16k 356.2, pp16@d16k
    351.6, tg256@d16k 349.5, pg2048,256@d16k 349.6, pp512@d32k 697.5, pp4k@d32k
    704.8, pp2@d32k 705.8, pp4@d32k 711.2, pp8@d32k 702.5, pp16@d32k 698.0,
    tg256@d32k 702.9, pg2048,256@d32k 696.9)
  - Models: `Qwen3-1.7B Q4_K_M` (trained context 40960)
  - Ratios are the three-decimal ones `infr compare` printed; `†` marks halves
    of a run's counted reps differing by more than 2% (`DRIFT_MARK`).

- **Run 2 — 2027-01-01 (20270101T212406Z–20270101T222237Z), `standard`**
  - infr: `e1444ac9` (v0.12.0), ubatch 1024 (pinned: false), KV f16/f16
  - llama.cpp: binary `llama-bench`, build_commit `96585a55b`, build `13741`,
    fork `not recorded`, build type `not recorded`, ubatch 512, KV f16/f16
  - Device: infr Vulkan (name `Intel(R) Arc(tm) A770 Graphics (DG2)`, index 0,
    vendor `intel`, driver `INTEL_OPEN_SOURCE_MESA` `0x6802004`); llama.cpp
    gpu_info `Intel(R) Arc(tm) A770 Graphics (DG2)`, backends `Vulkan`, cpu_info
    `AMD Ryzen 5 5600G with Radeon Graphics`
  - Host: OS `Linux 6.18.64-Unraid`, CPU
    `AMD Ryzen 5 5600G with Radeon Graphics`, RAM 62.2 GiB (66775597056 B)
  - Command:
    `infr-a compare --standard --dev Vulkan0 gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf`
  - Arm order: ABBA (llama.cpp first at depth), reps `-r 3` (2 round(s) per
    cell)
  - Settings: ubatch flag `tool-default`, threads `tool-default`, config `none`,
    tuning hash `74078f6e`, match
    `vendor=intel arch=IntelXe1 driver=INTEL_OPEN_SOURCE_MESA integrated=false device_id=0x56a0 cu=32 subgroup=8-32 driver_version=0x6802004`,
    `--set` `none`, `INFR_TUNE` `none`
  - gatr perf: not recorded
  - Load: start 1.32, end 3.46, range 1.02–12.80
  - Rep pauses (ms): gemma-4-E2B-it-qat-UD (tg64@d4k 9.0, pp4@d4k 8.4,
    pp512@d16k 23.1, pp4k@d16k 24.6, pp2@d16k 23.9, pp4@d16k 24.2, pp8@d16k
    22.9, pp16@d16k 24.5, tg256@d16k 26.2, pg2048,256@d16k 25.7, pp512@d32k
    45.0, pp4k@d32k 43.6, pp2@d32k 48.9, pp4@d32k 43.4, pp8@d32k 46.0, pp16@d32k
    49.3, tg256@d32k 46.7, pg2048,256@d32k 43.8)
  - Models: `gemma-4-E2B-it-qat-UD Q4_K_XL` (trained context 131072)
  - Ratios are the three-decimal ones `infr compare` printed; `†` marks halves
    of a run's counted reps differing by more than 2% (`DRIFT_MARK`).
