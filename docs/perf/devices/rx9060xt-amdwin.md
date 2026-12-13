# RX 9060 XT (RDNA4, 16 GB) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 9060 XT, RDNA4 (GFX1200), 32 CUs, device ID 0x7590; `infr` classifies it `AmdRdna4` (the float8 rule)                                                                                                                                                                                                                                                                                                                                                                            |
| Device memory        | 15.92 GiB VRAM; Resizable BAR on (memory type 2 is `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` on the 15.92 GiB heap); the heap size and memory-type flags read from full `vulkaninfo` output (`memoryHeaps` and `memoryTypes`) on 2026-12-07, and the 15.92 GiB also as the display driver registry key's `HardwareInformation.qwMemorySize` = 17095983104 (see the Driver row)                                                                                                           |
| Host                 | AMD Ryzen 5 7600 6-Core Processor; DDR5, 2 x 16 GB (F5-5600J2834F16G) at a configured 5600 MT/s, dual channel (P0 CHANNEL A DIMM 1, P0 CHANNEL B DIMM 1), 32 GiB                                                                                                                                                                                                                                                                                                                               |
| Driver               | AMD Software 26.11.2 (Vulkan driverVersion 2.0.416, driver package 32.0.32029.2010), read on this machine 2026-12-07: driverVersion and driverInfo "26.11.2 (LLPC)" with `vulkaninfo --summary` (Vulkan SDK 1.4.363.0); the driver package from the registry value `DriverVersion` under `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\<adapter>`, with `DriverDate` 11-18-2026. The 2026-11-28/29 figures below were measured on the same driverVersion |
| OS                   | Windows 11 Home 10.0.26300 (the 26H2 feature update; the build read from the System event log, EventLog event 6009 at 10:46:55 +08:00, and the install time from event 19 "Installation Successful" at 2026-12-07 10:49:05 +08:00)                                                                                                                                                                                                                                                             |
| Owner                | `windows-9060xt-infr`                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Last full sweep      | 2026-12-14                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md). The Raphael iGPU in the same machine has its
own page,
[`raphael-amdwin-ddr5-5600-32gb.md`](raphael-amdwin-ddr5-5600-32gb.md). The raw
`t/s` sit beside every ratio (AGENTS.md, "Performance claims").

## Summary table

The 2026-12-14 sweep: `infr compare --sweep` for `pp512`, `tg128`, `tg64@d4096`
and `pp4@d4096`, and `infr compare --ctx 16384,32768` for the rest (the `@d0`
short turns, `load`, `tg256`, `@16k`/`@32k` and `turn` rows), `-r 3`, one infr
tree (`633b548e`, release) against `llama-bench` `b3dceab`, AMD Windows driver
(Vulkan driverVersion 2.0.416), `Vulkan0`. Three dense models, all `Q4_K_M`. The
`mtp128` rows of `--sweep` printed `-` for both tools and are left out. Setup,
the load and the raw tables are in the 2026-12-14 section below. The `diff`
column is `(infr / llama.cpp - 1)` taken from the ratio `infr compare` prints
(two decimals), so it can differ by a point from the ratio of the rounded `t/s`
shown. Do not diff a ratio here against another device's page or an earlier
snapshot: the tree, the oracle build and the load all differ; run an
infr-vs-infr A/B instead.

| Model      | Quant  | Shape               |   infr | llama.cpp | diff |
| ---------- | ------ | ------------------- | -----: | --------: | ---: |
| Qwen3-0.6B | Q4_K_M | pp512               | 22,575 |    25,561 | -12% |
| Qwen3-0.6B | Q4_K_M | tg128               |    423 |       481 | -12% |
| Qwen3-0.6B | Q4_K_M | tg64@d4096          |    264 |       270 |  -2% |
| Qwen3-0.6B | Q4_K_M | pp4@d4096           |    559 |       683 | -18% |
| Qwen3-0.6B | Q4_K_M | pp2@d0              |    585 |       880 | -33% |
| Qwen3-0.6B | Q4_K_M | pp4@d0              |  1,343 |     1,526 | -12% |
| Qwen3-0.6B | Q4_K_M | pp8@d0              |  1,805 |     2,272 | -21% |
| Qwen3-0.6B | Q4_K_M | pp16@d0             |  3,030 |     3,396 | -11% |
| Qwen3-0.6B | Q4_K_M | load@16k            |  7,155 |     8,367 | -14% |
| Qwen3-0.6B | Q4_K_M | load@32k            |  4,129 |     4,893 | -16% |
| Qwen3-0.6B | Q4_K_M | tg256@16k           |    120 |       123 |  -3% |
| Qwen3-0.6B | Q4_K_M | tg256@32k           |     66 |        71 |  -7% |
| Qwen3-0.6B | Q4_K_M | pp2@16k             |    122 |       196 | -38% |
| Qwen3-0.6B | Q4_K_M | pp4@16k             |    143 |       401 | -64% |
| Qwen3-0.6B | Q4_K_M | pp8@16k             |    448 |       581 | -23% |
| Qwen3-0.6B | Q4_K_M | pp16@16k            |    828 |     1,122 | -26% |
| Qwen3-0.6B | Q4_K_M | pp2@32k             |     66 |       124 | -47% |
| Qwen3-0.6B | Q4_K_M | pp4@32k             |     74 |       239 | -69% |
| Qwen3-0.6B | Q4_K_M | pp8@32k             |    262 |       434 | -40% |
| Qwen3-0.6B | Q4_K_M | pp16@32k            |    502 |       853 | -41% |
| Qwen3-0.6B | Q4_K_M | turn pg2048,256@16k |    804 |       848 |  -5% |
| Qwen3-0.6B | Q4_K_M | turn pg2048,256@32k |    452 |       502 | -10% |
| Qwen3-0.6B | Q4_K_M | turn pg8192,512@16k |  1,041 |     1,128 |  -8% |
| Qwen3-0.6B | Q4_K_M | turn pg8192,512@32k |    637 |       716 | -11% |
| Qwen3-1.7B | Q4_K_M | pp512               |  9,411 |    10,628 | -11% |
| Qwen3-1.7B | Q4_K_M | tg128               |    221 |       227 |  -3% |
| Qwen3-1.7B | Q4_K_M | tg64@d4096          |    166 |       167 |  -1% |
| Qwen3-1.7B | Q4_K_M | pp4@d4096           |    445 |       370 | +20% |
| Qwen3-1.7B | Q4_K_M | pp2@d0              |    435 |       429 |  +1% |
| Qwen3-1.7B | Q4_K_M | pp4@d0              |    813 |       741 | +10% |
| Qwen3-1.7B | Q4_K_M | pp8@d0              |  1,112 |     1,221 |  -9% |
| Qwen3-1.7B | Q4_K_M | pp16@d0             |  1,832 |     1,892 |  -3% |
| Qwen3-1.7B | Q4_K_M | load@16k            |  4,884 |     5,683 | -14% |
| Qwen3-1.7B | Q4_K_M | load@32k            |  3,260 |     3,834 | -15% |
| Qwen3-1.7B | Q4_K_M | tg256@16k           |     95 |        96 |  -1% |
| Qwen3-1.7B | Q4_K_M | tg256@32k           |     58 |        61 |  -5% |
| Qwen3-1.7B | Q4_K_M | pp2@16k             |    110 |       160 | -32% |
| Qwen3-1.7B | Q4_K_M | pp4@16k             |    133 |       306 | -56% |
| Qwen3-1.7B | Q4_K_M | pp8@16k             |    392 |       545 | -28% |
| Qwen3-1.7B | Q4_K_M | pp16@16k            |    732 |       946 | -23% |
| Qwen3-1.7B | Q4_K_M | pp2@32k             |     62 |       110 | -43% |
| Qwen3-1.7B | Q4_K_M | pp4@32k             |     72 |       207 | -65% |
| Qwen3-1.7B | Q4_K_M | pp8@32k             |    242 |       382 | -37% |
| Qwen3-1.7B | Q4_K_M | pp16@32k            |    464 |       662 | -30% |
| Qwen3-1.7B | Q4_K_M | turn pg2048,256@16k |    647 |       674 |  -4% |
| Qwen3-1.7B | Q4_K_M | turn pg2048,256@32k |    398 |       435 |  -9% |
| Qwen3-1.7B | Q4_K_M | turn pg8192,512@16k |    870 |       929 |  -6% |
| Qwen3-1.7B | Q4_K_M | turn pg8192,512@32k |    569 |       630 | -10% |
| Qwen3-8B   | Q4_K_M | pp512               |  2,015 |     2,412 | -16% |
| Qwen3-8B   | Q4_K_M | tg128               |     62 |        62 |   0% |
| Qwen3-8B   | Q4_K_M | tg64@d4096          |     54 |        55 |  -2% |
| Qwen3-8B   | Q4_K_M | pp4@d4096           |    157 |       170 |  -8% |
| Qwen3-8B   | Q4_K_M | pp2@d0              |    106 |       119 | -11% |
| Qwen3-8B   | Q4_K_M | pp4@d0              |    231 |       220 |  +5% |
| Qwen3-8B   | Q4_K_M | pp8@d0              |    389 |       344 | +13% |
| Qwen3-8B   | Q4_K_M | pp16@d0             |    576 |       517 | +12% |
| Qwen3-8B   | Q4_K_M | load@16k            |  1,281 |     1,613 | -21% |
| Qwen3-8B   | Q4_K_M | load@32k            |    967 |     1,200 | -19% |
| Qwen3-8B   | Q4_K_M | tg256@16k           |     40 |        42 |  -5% |
| Qwen3-8B   | Q4_K_M | tg256@32k           |     27 |        32 | -16% |
| Qwen3-8B   | Q4_K_M | pp2@16k             |     50 |        75 | -33% |
| Qwen3-8B   | Q4_K_M | pp4@16k             |     70 |       135 | -48% |
| Qwen3-8B   | Q4_K_M | pp8@16k             |    149 |       237 | -37% |
| Qwen3-8B   | Q4_K_M | pp16@16k            |    264 |       329 | -20% |
| Qwen3-8B   | Q4_K_M | pp2@32k             |     33 |        58 | -43% |
| Qwen3-8B   | Q4_K_M | pp4@32k             |     41 |       109 | -62% |
| Qwen3-8B   | Q4_K_M | pp8@32k             |     94 |       187 | -50% |
| Qwen3-8B   | Q4_K_M | pp16@32k            |    175 |       276 | -37% |
| Qwen3-8B   | Q4_K_M | turn pg2048,256@16k |    253 |       283 | -10% |
| Qwen3-8B   | Q4_K_M | turn pg2048,256@32k |    172 |       210 | -18% |
| Qwen3-8B   | Q4_K_M | turn pg8192,512@16k |    361 |       397 |  -9% |
| Qwen3-8B   | Q4_K_M | turn pg8192,512@32k |    206 |       297 | -31% |

## What the table says

- **The biggest gap is the few-row prefill at depth**: `pp2`, `pp4`, `pp8` and
  `pp16` at 16k and 32k are 0.31x to 0.80x of llama.cpp on all three models,
  with `pp4` the lowest on each (0.31x at `pp4@32k` on the 0.6B, 0.35x on the
  1.7B, 0.38x on the 8B). Shallow, the same shapes (`@d0`) are mixed: 0.67x to
  1.13x. The kernel is named only for the 1.7B at 32k, by the profile in the
  2026-12-14 attention section below; the other models and depths were not
  profiled, and the prefill throughput and the deep decode are still open.
- **Prefill throughput trails on every model**: `pp512` is 0.88x, 0.89x and
  0.84x (0.6B, 1.7B, 8B) and the context loads at 16k and 32k are 0.79x to 0.86x
  (the 8B is the low end, 0.79x and 0.81x). The same card under RADV is on
  [`rx9060xt-radv.md`](rx9060xt-radv.md); ratios are not compared across the two
  pages.
- **Decode is near parity**: `tg64@d4096` 0.98x to 0.99x, `tg256@16k` 0.95x to
  0.99x, `tg256@32k` 0.93x and 0.95x on the 0.6B and 1.7B. The exceptions are
  the 8B at 32k (`tg256@32k` 0.84x, 27 vs 32 t/s) and the 0.6B `tg128` (0.88x,
  423 vs 481 t/s); the 1.7B `tg128` is 0.97x and the 8B's is 1.00x.
- **Whole turns** are 0.89x to 0.96x on the 0.6B and 1.7B and 0.82x to 0.91x on
  the 8B, except the 8B's `pg8192,512@32k`, the low point at 0.69x (206 vs 297
  t/s).
- **At or above parity**: the 1.7B `pp4@d4096` (1.20x, 445 vs 370 t/s), the 1.7B
  `pp2@d0` and `pp4@d0` (1.01x, 1.10x), the 8B `pp4@d0`, `pp8@d0` and `pp16@d0`
  (1.05x, 1.13x, 1.12x) and the 8B `tg128` (1.00x).

### Open

Three gaps from this sweep are open work:

1. Few-row prefill at depth: `pp2` to `pp16` at 16k and 32k, 0.31x to 0.80x.
   `pp16` trails at depth too (0.59x to 0.80x, all three models at 16k and 32k).
   The profile in the 2026-12-14 attention section below was taken on the 1.7B
   at 32k only: there `pp2` and `pp4` run `attn_partial_bda`, whose per-dispatch
   time grows with the row count (one decode pass per row; `attn_mrows` is not
   taken below its `min_rows` default of 12), and `pp8` and `pp16` run
   `attn_flash_warp_bm32`, at nearly the same time for both. So on that cell a
   `min_rows` row can only reach 2 to 7 rows, and `pp8` and `pp16` spend 76% to
   80% of their GPU time in `attn_flash_warp_bm32` (llama.cpp's attention time
   was not measured). The other models and depths were not profiled.
2. AMD Windows prefill throughput: `pp512` and the context loads, 0.79x to
   0.89x.
3. 8B decode at 32k: `tg256@32k` 0.84x, and the `pg8192,512@32k` turn 0.69x.

## Dated sweeps and A/Bs

### 2026-12-14 — first full sweep against llama.cpp

The first full sweep of this card under the AMD Windows driver; the summary
table and its reading are at the top of this page. The raw files stayed on this
machine (not in the repository).

- Builds: infr release at `633b548e`, `--config` an empty file. It predates the
  `float_coopmat` row (`12e9887a`), which reroutes only F16 and BF16 prefill, so
  these `Q4_K_M` cells are unaffected. `llama-bench` is llama.cpp `b3dceab`,
  built with MSVC 19.44 for x64 with Vulkan from `ref/llama.cpp`, a
  shared-library build; it is a different build from the RADV page's `db11654`.
- Device: `Vulkan0`, RX 9060 XT, AMD Software 26.11.2, Vulkan driverVersion
  2.0.416.
- Models: `unsloth` `Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-8B`, all `Q4_K_M`. The
  8B was pulled on 2026-12-14; its blob's `sha256sum`
  (`120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4`) matches
  its file name.
- Commands (`$LB` is the `llama-bench` above), `-r 3` throughout:
  `infr --config <empty.toml> compare --sweep --dev Vulkan0 -r 3 --llama-bench $LB <0.6B> <1.7B> <8B>`
  and, once per model,
  `infr --config <empty.toml> compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench $LB <model>`.
- Load: one `gatr perf` command, 2026-12-13 18:35Z to 19:55Z (2026-12-14 02:35
  to 03:55 +08:00): the `--sweep` run 18:35 to 18:40, then the depth runs for
  the 0.6B (to 18:52), the 1.7B (to 19:07) and the 8B (to 19:55). No other agent
  jobs were registered. Windows has no load average. The desktop session was
  idle; desktop load was not measured.

Raw output as printed. The `--sweep` table:

```text
model                  metric     |      infr | llama.cpp | infr/llama
----------------------------------+-----------+-----------+------------
Qwen3-0.6B-Q4_K_M.gguf pp512      |     22575 |     25561 |      0.88x
Qwen3-0.6B-Q4_K_M.gguf tg128      |       423 |       481 |      0.88x
Qwen3-0.6B-Q4_K_M.gguf tg64@d4096 |       264 |       270 |      0.98x
Qwen3-0.6B-Q4_K_M.gguf pp4@d4096  |       559 |       683 |      0.82x
Qwen3-0.6B-Q4_K_M.gguf mtp128     |         - |         - |          -
Qwen3-1.7B-Q4_K_M.gguf pp512      |      9411 |     10628 |      0.89x
Qwen3-1.7B-Q4_K_M.gguf tg128      |       221 |       227 |      0.97x
Qwen3-1.7B-Q4_K_M.gguf tg64@d4096 |       166 |       167 |      0.99x
Qwen3-1.7B-Q4_K_M.gguf pp4@d4096  |       445 |       370 |      1.20x
Qwen3-1.7B-Q4_K_M.gguf mtp128     |         - |         - |          -
Qwen3-8B-Q4_K_M.gguf   pp512      |      2015 |      2412 |      0.84x
Qwen3-8B-Q4_K_M.gguf   tg128      |        62 |        62 |      1.00x
Qwen3-8B-Q4_K_M.gguf   tg64@d4096 |        54 |        55 |      0.98x
Qwen3-8B-Q4_K_M.gguf   pp4@d4096  |       157 |       170 |      0.92x
Qwen3-8B-Q4_K_M.gguf   mtp128     |         - |         - |          -
```

The `--sweep` run's own "BIGGEST GAPS" list is the same rows sorted by ratio and
is not repeated. The depth runs, one per model (`ubatch: tool-default`):

```text

model: Qwen3-0.6B-Q4_K_M.gguf   reps: 3   ubatch: tool-default

CONTEXT LOAD      |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pp16384           |       7155 |       8367 |    0.86x
pp32768           |       4129 |       4893 |    0.84x

REPLY @depth      |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
tg256@16384       |        120 |        123 |    0.97x
tg256@32768       |         66 |         71 |    0.93x

SHORT TURN        |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pp2               |        585 |        880 |    0.67x
pp2@16384         |        122 |        196 |    0.62x
pp2@32768         |         66 |        124 |    0.53x
pp4               |       1343 |       1526 |    0.88x
pp4@16384         |        143 |        401 |    0.36x
pp4@32768         |         74 |        239 |    0.31x
pp8               |       1805 |       2272 |    0.79x
pp8@16384         |        448 |        581 |    0.77x
pp8@32768         |        262 |        434 |    0.60x
pp16              |       3030 |       3396 |    0.89x
pp16@16384        |        828 |       1122 |    0.74x
pp16@32768        |        502 |        853 |    0.59x

TURN 2048,256     |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pg2048,256@16384  |        804 |        848 |    0.95x
pg2048,256@32768  |        452 |        502 |    0.90x

TURN 8192,512     |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pg8192,512@16384  |       1041 |       1128 |    0.92x
pg8192,512@32768  |        637 |        716 |    0.89x
```

```text

model: Qwen3-1.7B-Q4_K_M.gguf   reps: 3   ubatch: tool-default

CONTEXT LOAD      |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pp16384           |       4884 |       5683 |    0.86x
pp32768           |       3260 |       3834 |    0.85x

REPLY @depth      |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
tg256@16384       |         95 |         96 |    0.99x
tg256@32768       |         58 |         61 |    0.95x

SHORT TURN        |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pp2               |        435 |        429 |    1.01x
pp2@16384         |        110 |        160 |    0.68x
pp2@32768         |         62 |        110 |    0.57x
pp4               |        813 |        741 |    1.10x
pp4@16384         |        133 |        306 |    0.44x
pp4@32768         |         72 |        207 |    0.35x
pp8               |       1112 |       1221 |    0.91x
pp8@16384         |        392 |        545 |    0.72x
pp8@32768         |        242 |        382 |    0.63x
pp16              |       1832 |       1892 |    0.97x
pp16@16384        |        732 |        946 |    0.77x
pp16@32768        |        464 |        662 |    0.70x

TURN 2048,256     |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pg2048,256@16384  |        647 |        674 |    0.96x
pg2048,256@32768  |        398 |        435 |    0.91x

TURN 8192,512     |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pg8192,512@16384  |        870 |        929 |    0.94x
pg8192,512@32768  |        569 |        630 |    0.90x
```

```text

model: Qwen3-8B-Q4_K_M.gguf   reps: 3   ubatch: tool-default

CONTEXT LOAD      |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pp16384           |       1281 |       1613 |    0.79x
pp32768           |        967 |       1200 |    0.81x

REPLY @depth      |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
tg256@16384       |         40 |         42 |    0.95x
tg256@32768       |         27 |         32 |    0.84x

SHORT TURN        |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pp2               |        106 |        119 |    0.89x
pp2@16384         |         50 |         75 |    0.67x
pp2@32768         |         33 |         58 |    0.57x
pp4               |        231 |        220 |    1.05x
pp4@16384         |         70 |        135 |    0.52x
pp4@32768         |         41 |        109 |    0.38x
pp8               |        389 |        344 |    1.13x
pp8@16384         |        149 |        237 |    0.63x
pp8@32768         |         94 |        187 |    0.50x
pp16              |        576 |        517 |    1.12x
pp16@16384        |        264 |        329 |    0.80x
pp16@32768        |        175 |        276 |    0.63x

TURN 2048,256     |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pg2048,256@16384  |        253 |        283 |    0.90x
pg2048,256@32768  |        172 |        210 |    0.82x

TURN 8192,512     |       infr |  llama.cpp | infr/llama
------------------+------------+------------+----------
pg8192,512@16384  |        361 |        397 |    0.91x
pg8192,512@32768  |        206 |        297 |    0.69x
```

### 2026-12-14 — attention kernels of the short turns at 32k

Which attention kernel the 2- to 16-row prefill takes at depth, measured on this
machine after the sweep above.

- Build: the sweep's release build, `633b548e`. Device: `Vulkan0`, RX 9060 XT,
  AMD Windows driver (driverVersion 2.0.416).
- Command, for P = 2, 4, 8 and 16, one run each:
  `INFR_DEV=Vulkan0 INFR_PROF_OPS=1 infr --config <empty.toml> bench <Qwen3-1.7B-Q4_K_M.gguf> -p P -n 0 -d 32768 -r 1`.
  The runs were wrapped in `gatr job`, not taken under the perf lock, so the
  per-op times are not a perf-lock measurement. The profiler slows the run, so
  no `t/s` is quoted: only the attention kernel the per-op report names and its
  average time per dispatch, over 28 dispatches (one per layer).

| P   | Attention kernel       | Average per dispatch | Share of GPU time |
| --- | ---------------------- | -------------------: | ----------------: |
| 2   | `attn_partial_bda`     |             992.8 µs |             88.0% |
| 4   | `attn_partial_bda`     |            1800.4 µs |             92.0% |
| 8   | `attn_flash_warp_bm32` |             914.8 µs |             79.8% |
| 16  | `attn_flash_warp_bm32` |             919.7 µs |             76.4% |

`infr tune show --dev Vulkan0` reports `attn_mrows.min_rows` 12,
`attn_mrows.min_kv` 8192 and `attn_flash.min_rows` 8, all at their defaults,
with no `AMD_PROPRIETARY` row setting them.

What it shows: `attn_partial_bda` takes 1.8x the time per dispatch at 4 rows
that it takes at 2 (one decode pass per row), and `attn_mrows` is not taken
below its `min_rows` default of 12. `attn_flash_warp_bm32` takes nearly the same
time at 8 and 16 rows. So on this cell, the 1.7B at 32k, a `min_rows` row can
reach only 2 to 7 rows, and `pp8` and `pp16` spend 76% to 80% of their GPU time
in `attn_flash_warp_bm32`. llama.cpp's attention time was not measured. The
other models and depths were not profiled.

### 2026-12-13 — `gemm.float_coopmat` A/B

The row `amd-proprietary-rdna4-float-coopmat-off` sets
`gemm.float_coopmat = false` on this device (`vendor = amd`, `arch = AmdRdna4`,
`driver = AMD_PROPRIETARY`), the RADV row's counterpart
([`rx9060xt-radv.md`](rx9060xt-radv.md), "Float GEMMs: coopmat against the fma
GEMM"). Decision: accuracy first (the owner's rule for RDNA4), so the float
coopmat GEMMs are off by default; `gemm.float_coopmat=true` restores them. Every
figure is from F16 models; BF16 takes the same route and is unmeasured. One-row
decode takes the GEMV path, which this setting does not route, and was not
measured.

- Build: release build of `main` at `3760c705`, `--config` an empty file.
- Device: `Vulkan0`, RX 9060 XT, AMD Software Adrenalin 26.11.2, Vulkan
  driverVersion 2.0.416 (`AMD_PROPRIETARY`).
- Speed command:
  `INFR_DEV=Vulkan0 INFR_TUNE=gemm.float_coopmat=true|false infr --config <empty file> bench <model> -p P -n 0 -d D -r R --json`,
  `-r 3` at d0 and `-r 2` at depth, arms alternated ON OFF OFF ON per cell, the
  whole script run as one `gatr perf` command. Windows has no load average, and
  no other agent jobs were registered.
- Accuracy command: `gpu_seam_tolerance_lfm3` and `gpu_seam_tolerance_ernie` on
  `Vulkan0` with `INFR_TOL_REFCACHE=on`, `INFR_TUNE=gemm.float_coopmat=true`
  then `false`.

Prefill t/s per run in run order (ON1, OFF1, OFF2, ON2), then the means, ON
(coopmat) to OFF (fma):

| Model, cell                        | ON1      | OFF1    | OFF2    | ON2      | Mean ON  | Mean OFF | OFF / ON | Change |
| ---------------------------------- | -------- | ------- | ------- | -------- | -------- | -------- | -------- | ------ |
| LFM3-1.7B-F16 pp512                | 2009.95  | 1497.65 | 1499.51 | 1997.68  | 2003.82  | 1498.58  | 0.748    | -25.2% |
| LFM3-1.7B-F16 pp2048               | 2285.72  | 1496.83 | 1488.07 | 2301.42  | 2293.57  | 1492.45  | 0.651    | -34.9% |
| LFM3-1.7B-F16 pp512@d16384         | 1828.19  | 1415.48 | 1422.44 | 1817.74  | 1822.97  | 1418.96  | 0.778    | -22.2% |
| LFM3-1.7B-F16 pp512@d32768         | 1724.07  | 1341.69 | 1343.52 | 1734.47  | 1729.27  | 1342.61  | 0.776    | -22.4% |
| ERNIE-4.5-0.3B-PT-F16 pp512        | 15903.29 | 8289.97 | 8310.76 | 16007.83 | 15955.56 | 8300.37  | 0.520    | -48.0% |
| ERNIE-4.5-0.3B-PT-F16 pp2048       | 15487.88 | 8364.45 | 8362.23 | 15471.26 | 15479.57 | 8363.34  | 0.540    | -46.0% |
| ERNIE-4.5-0.3B-PT-F16 pp512@d16384 | 5218.45  | 3988.25 | 3990.47 | 5220.32  | 5219.39  | 3989.36  | 0.764    | -23.6% |
| ERNIE-4.5-0.3B-PT-F16 pp512@d32768 | 3174.84  | 2684.74 | 2680.88 | 3175.27  | 3175.06  | 2682.81  | 0.845    | -15.5% |

Accuracy, GPU against the plain f32 reference, config `gpu`, max KL over
positions, ON then OFF per phase:

| Model, prompt            | First, ON | First, OFF | Prefill, ON | Prefill, OFF | Decode, ON | Decode, OFF |
| ------------------------ | --------- | ---------- | ----------- | ------------ | ---------- | ----------- |
| LFM3-1.7B-F16 p0         | 2.1543e-5 | 3.8276e-7  | 1.4758e-5   | 5.8885e-7    | 2.2567e-6  | 2.7101e-7   |
| LFM3-1.7B-F16 p1         | 2.9733e-4 | 6.8992e-7  | 4.3599e-5   | 1.5795e-6    | 8.6995e-6  | 2.4483e-6   |
| LFM3-1.7B-F16 p2         | 4.1926e-5 | 1.1104e-7  | 1.4450e-5   | 1.4614e-6    | 2.4482e-6  | 2.3309e-6   |
| ERNIE-4.5-0.3B-PT-F16 p0 | 3.3447e-6 | 7.2857e-7  | 4.4279e-6   | 1.3670e-6    | 2.3068e-6  | 5.6496e-6   |
| ERNIE-4.5-0.3B-PT-F16 p1 | 1.2604e-5 | 9.5074e-7  | 6.7815e-6   | 3.7349e-6    | 5.5794e-6  | 7.2244e-6   |
| ERNIE-4.5-0.3B-PT-F16 p2 | 9.2532e-5 | 3.3447e-7  | 1.7221e-5   | 2.1195e-5    | 1.0703e-5  | 1.0966e-5   |

Both arms: `2 tests run: 2 passed`, 0 UNEXPECTED, 0 STALE. `gpu-float-static`
was identical to `gpu` in every cell; `gpu-ub32` differed only on prompt 2 (LFM3
first 7.2762e-5 to 1.1104e-7, prefill 1.0417e-5 to 1.6993e-6, decode 4.3096e-6
to 3.1471e-6; ERNIE first 9.2089e-5 to 4.4615e-7, prefill 1.7634e-5 to
1.6154e-5, decode 7.1193e-6 to 8.4694e-6, another cell where OFF is worse). On
`gpu`, OFF is worse only in ERNIE decode prompts 0 to 2 and ERNIE prompt 2
prefill, all at the 1e-6 to 1e-5 level; decode is a one-row GEMV this setting
does not route, so those come from the different prefill KV history. ON's
first-token KL on LFM3 is 56x to 431x OFF's on `gpu` (655x on `gpu-ub32` prompt
2); that excess is the one-signed RDNA4 WMMA accumulate bias of
`B-RDNA4-COOPMAT-ACCUM`, here seen under the AMD Windows driver too. The Q4_K_M
models are unaffected: K-quant dtypes do not take this setting.

### 2026-12-13 — WDDM video-memory budget probe

`wddm_budget_probe` (`crates/infr-vulkan/src/wddm_probe.rs`, this probe's
commit; tree: `main` at `2d822e6b` plus the probe) reads DXGI's
`QueryVideoMemoryInfo` beside `VK_EXT_memory_budget` on the Vulkan device, runs
an idle, a stepped load, reservations, a notification window and an over-budget
step, and changes no runtime behaviour. It measures; nothing in `infr` reads it.

- Command (under `gatr job`):
  `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --lib wddm_probe -- --ignored --nocapture`.
  Defaults: 60 s steady interval and notification window, a 5120 MiB load in 512
  MiB steps. One run, no repetition.
- Device: Vulkan0, AMD Radeon RX 9060 XT, driver id `AMD_PROPRIETARY`, AMD
  Software 26.11.2. Windows' driver version 32.0.32029.2010 was read on
  2026-12-13 with `Win32_VideoController`; the Vulkan driverVersion 2.0.416 is
  the figure of this page's Driver row (read 2026-12-07), not re-read today.
  Heap 1 is the device-local heap, 16304 MiB; heap 0 is the host heap, 15930
  MiB. Every filler went into memory type 0 of heap 1.
- Logs: `%LOCALAPPDATA%\infr-logs\wddm-probe-v0.log` (defaults),
  `wddm-probe-v0-second-process.log` (probe A: `INFR_WDDM_PROBE_HOLD_S=10`,
  `INFR_WDDM_PROBE_WAIT_S=120`) and `wddm-probe-v0-second-process-B.log` (probe
  B: `INFR_WDDM_PROBE_HOLD_S=0`, `INFR_WDDM_PROBE_WAIT_S=0`, started when A
  logged "window: waiting", so B's load and over-budget allocation took VRAM
  during A's window).

Figures are MiB.

| Reading, defaults run                     | DXGI LOCAL / heap 1 | DXGI NON_LOCAL / heap 0 |
| ----------------------------------------- | ------------------- | ----------------------- |
| Budget at idle (= `heapBudget`)           | 15419 (94.6%)       | 15162 (95.2%)           |
| `CurrentUsage` at idle (= `heapUsage`)    | 271                 | 4                       |
| `AvailableForReservation` at idle         | 7837                | 7709                    |
| Budget at the end of the 5120 MiB load    | 15419               | 15162                   |
| Budget over the 60 s hold                 | 15419               | 15162                   |
| Budget, smallest, in the over-budget fill | 15103               | 15162                   |
| Budget after everything is freed          | 15419               | 15162                   |

- **Mapping.** DXGI LOCAL Budget equals the device-local heap's `heapBudget`,
  and `CurrentUsage` equals its `heapUsage`, on all 105 snapshots of the
  defaults run; the host heap equals NON_LOCAL the same way (105 of 105). The
  two second-process runs match on every snapshot as well (76 of 76 in A, 36 of
  36 in B). So on this discrete card the flag mapping (device-local heap to
  LOCAL, host heap to NON_LOCAL) is what the numbers show.
- **Idle.** Nothing moved over the 60 s idle: LOCAL Budget 15419, usage 271,
  every snapshot.
- **Load and hold.** Budget stayed 15419 through all ten 512 MiB steps (usage
  271 to 5391) and through the 60 s hold, so it did not contract with our usage
  or with time there. The budget-change notification fired once in the whole
  run, on the first load step (load 1, hold 0, reserve 0, window 0).
- **Where Budget did move.** Only in the over-budget fill, which runs with the
  notification unregistered: LOCAL Budget went 15419 to 15103 between the
  snapshots at usage 11279 and 11535 (about 301.0 s), to 15106 at usage 14351,
  and was 15419 again at the final snapshot, after the free (usage 15). 15103
  MiB is 92.6% of the 16304 MiB heap, close to the 15071.9 MiB (about 92.5%)
  that the 12-08 entry below measured after a weight load. Probe A's over-budget
  fill moved the same way (15419 to 15101 between usage 11279 and 11535, 15106
  from 14351). NON_LOCAL did not move at all.
- **Reservations.** `SetVideoMemoryReservation(LOCAL, 5380 MiB)` (our working
  set) and `(LOCAL, 7837 MiB)` (`AvailableForReservation`) both succeeded.
  `CurrentReservation` showed the reserved size, and LOCAL Budget, `heapBudget`
  and `AvailableForReservation` stayed 15419, 15419 and 7837 under both, for the
  60 s each was held. Budget did not contract during those holds either, so the
  run cannot say whether a reservation stops the contraction: the contraction
  came later, in the over-budget fill, with the reservation already back at 0.
- **Over-budget.** Exit: a refused allocation (`allocate_memory`, 268435456
  bytes, type 0), not the heap guard and not DXGI usage past Budget. We held
  14852 MiB (`heapUsage` 14863 of the 16304 MiB heap) against LOCAL Budget
  15106, usage 14863: the 256 MiB allocation was refused with 243 MiB left below
  Budget, which is consistent with the driver refusing an allocation that would
  pass Budget (that mechanism is an interpretation; the log shows the refusal
  and the numbers). NON_LOCAL `CurrentUsage` delta 0 MiB (LOCAL +9472). Fill of
  the load's 5120 MiB: 18.5 ms before, 18.3 ms after (ratio 0.99, 288.5 to 294.5
  GB/s); checksum read 28.7 ms before, 28.8 ms after (ratio 1.00); every
  checksum ok. No demotion to system memory showed here, and the Budget was
  never passed, so this does not show what happens past it.

Second process (A and B above, same card, same driver):

| Probe A, LOCAL Budget (MiB) | at (ms in A)  | A's usage |
| --------------------------- | ------------- | --------- |
| 15419 (window opens)        | 40389         | 5391      |
| 9710                        | 41939         | 5391      |
| 9715 / 9714                 | 42004 / 42211 | 5391      |
| 15419                       | 42217         | 5391      |

- A's Budget fell from 15419 to 9710 (5709 MiB lower) 1.55 s into its 120 s
  window while B ran, held 9710 to 9715 for about 0.28 s, and was back at 15419
  at 42217 ms. A's own usage stayed 5391 throughout. The notification fired 10
  times in the window (41939 to 42217 ms); A's totals were load 1, hold 0,
  reserve 0, window 10 (11), and B's were load 1 (1).
- B, which held 5391 MiB too, saw Budget 15419 through its load and both
  reservations (its `CurrentReservation` 5380, then 7837). It fell to 9710 in
  B's over-budget fill at B's usage 6159, then read 9715 from usage 8719 until
  B's 256 MiB allocation was refused at usage 9487 with 228 MiB left below
  Budget (the same refusal pattern as the defaults run); B's final snapshot
  read 15419. B's drop came when A's 5391 plus B's 6159 made 11550 MiB in use,
  the same band where the solo run contracted (between usage 11279 and 11535),
  while B's load alone (5391 + 5391 = 10782) moved nothing; that is an
  observation, not a rule. 9715 plus A's 5391 is 15106, the same value the
  contracted Budget reached alone, so what the process may use looks like that
  figure minus the other process's usage; the logs do not show it directly.
- A's over-budget step ended as in the defaults run (refused at heapUsage 14863,
  Budget 15106), with ratios 1.00 and 1.00 (fill 18.2 to 18.3 ms, read 28.7 to
  28.6 ms). B's: fill 18.2 to 18.2 ms, read 28.6 to 28.6 ms.

Not tested: whether a reservation is released at process exit (the probe resets
it to 0 itself, at the end and on a panic); whether a reservation held during
the over-budget fill stops the contraction; and what the card does past the
Budget, since an allocation was refused first in every run.

### 2026-12-08 — `memory.wddm_budget_pct` at the RDNA4 row's 90%

Commit `f8e3fa2d` made the Windows WDDM device-local budget cap a tuning
parameter, `memory.wddm_budget_pct` (default 85). The `table.toml` row
`amd-proprietary-rdna4-wddm-budget-90` sets it to 90 on RDNA4 under the AMD
proprietary driver. This entry checks what that row buys on this card.

- Build: release `infr-cli` of `f8e3fa2d`. Device: Vulkan0, AMD Radeon RX 9060
  XT, AMD Windows driver 26.11.2 (Vulkan 2.0.416).
- `infr tune show --dev Vulkan0` printed
  `memory.wddm_budget_pct 90 row amd-proprietary-rdna4-wddm-budget-90`. The
  startup info log read "device-local memory budget held at 90% of each heap,
  below the driver's idle budget (memory.wddm_budget_pct; 100 turns the cap
  off)".
- Model: `unsloth/Qwen3-14B-GGUF`, `Q6_K`, 11.52 GiB of weights loaded.

**Context fit.** Command:
`INFR_PROF_VRAM=1 RUST_LOG=info,infr_vulkan=debug infr run <Qwen3-14B-Q6_K.gguf> "Say hi." --dev Vulkan0 --max-new 16 --temp 0 --seed 1 --no-think`.
The 85% and 100% rows are the 2026-12-07 evidence runs of the same command: 85%
was the old fixed cap, 100% a throwaway probe build.

| Cap                     | Ceiling on the 16304 MiB heap (bytes) | Default ctx 40960 clamped to (estimate) | Then (measured) | End-of-run usage / driver budget (MiB) |
| ----------------------- | ------------------------------------: | --------------------------------------: | --------------: | -------------------------------------: |
| 85% (before `f8e3fa2d`) |                           14531585638 |                                    7424 |            5376 |                      13314.9 / 15075.5 |
| 90% (`f8e3fa2d`, row)   |                           15386384793 |                                   13056 |           10752 |                      13866.9 / 15069.9 |
| 100% (probe build)      |                           17095983104 |                                   17408 |           13056 |                      14514.9 / 15082.8 |

**Sustained decode at the 90% row.** Command, under `gatr perf --expires 120`:
`infr bench <model> --dev Vulkan0 --ctx 10752 -r 5 -p 0 -n 128 -d 9984`, three
timed runs; depth 9984 fills the fitted 10752 context. The bench line read
`[ubatch 128, kv f16, submit unlimited] [workload llama-bench]`. Window
2026-12-08 17:48:00 to 17:55:20 +08:00; the perf lock drained all agent jobs,
and the desktop load was not recorded.

| Run | `tg128` at d9984 (t/s) | Min–max over 5 reps |
| --- | ---------------------: | ------------------: |
| 1   |                   22.1 |           22.1–22.2 |
| 2   |                   22.1 |           22.1–22.2 |
| 3   |                   22.1 |           22.1–22.1 |

Spread 0.2%. One further untimed run of the same bench with `INFR_PROF_VRAM=1`
logged usage against the driver budget, which read 15071.9 MiB at every
checkpoint from the weight load on (15419.5 MiB idle at backend open): 12286.6
MiB after the weight load and context fit, before the KV cache; 13762.6 MiB
after the session init; 13770.9 MiB after the first forward, the peak; 12282.9
MiB at the end of the run. Usage stayed below the budget at every checkpoint
(backend open, after the weight load, after the session init, after the first
forward, end of run). None was sampled mid-decode, and the budget read the same
15071.9 MiB at the end of the run as after the weight load.

What it shows:

- At 90% the fitted context doubles against 85%: 10752 against 5376 tokens.
- Peak usage at the checkpoints stays 1301.0 MiB below the driver's budget, and
  the budget at the end of the run matched the one after the weight load, after
  decode at a depth that fills that context.
- The 100% probe fits more (13056) but runs closer to the budget. That is why
  the row stops at 90, under the about 92.5% of the heap the driver keeps
  granting once weights are loaded.
- For context only, at a different depth and context so not comparable: the
  2026-12-07 probe at 100% ran `tg128` at d12288 with ctx 13056 at 21.42–21.44
  t/s and peaked at 14434.9 MiB against a 15082.8 MiB budget. That evidence is
  what the row's `[row.source]` cites.

### 2026-12-07 — `logits.decode_row`, `auto` against `direct`

A/B of the tuning parameter `logits.decode_row` (values `auto`, the default, and
`direct`): A is `auto` with no override, B is `direct` through
`--set kernels.vulkan.tune.logits.decode_row=direct`. One binary for both arms,
built from `fbbf2f56` code (`infr 0.4.0`). No oracle: `infr` against `infr`.

- Model: `unsloth/Qwen3-0.6B-GGUF`, `Q4_K_M`.
- Command, per run:
  `infr bench <Qwen3-0.6B-Q4_K_M.gguf> --dev Vulkan0 --ctx 33536 -r 1 --json <cell>`,
  with B adding the `--set` above. Nothing else set: no `--config`, no other
  `--set`, no `INFR_*` variable. One process per run.
- Order A B B A A B within each cell, so three runs per arm per cell; all 24
  runs as one `agent-lock perf` command, 2026-12-07 16:48:33 to 16:51:25 +08:00.
- Load: `agent-lock` mode normal with 0 jobs. Measured just before the run: CPU
  1.9% and disk 0.4% averaged over 10 s (Windows performance counters, 5 × 2 s
  samples). No other agents measuring or building.
- OS: Windows 11 Home 10.0.26300 (after the 26H2 update).
- Driver: AMD Software 26.11.2 (Vulkan driverVersion 2.0.416). Every run
  reported ubatch 1024.
- The override took effect: the GPU info line in each run's stderr ends with a
  tuning fingerprint, `tune:3e6fe083` in the A runs and `tune:018959bb` in the B
  runs.
  `infr tune show --dev Vulkan0 --set kernels.vulkan.tune.logits.decode_row=direct`
  reports
  `logits.decode_row direct cli --set kernels.vulkan.tune.logits.decode_row`.
- Warm-up: each `infr bench` process runs an untimed pipeline warm-up, then one
  discarded warm rep, before the single timed rep (`-r 1`)
  (`SeamModel::bench_vulkan` in `crates/infr-llama/src/seam/model.rs`). Each
  figure is that one timed rep.

Raw `avg_ts` (t/s) per run, in run order, then the mean of each arm and B
against A:

| Cell                  |  A run 1 |  B run 1 |  B run 2 |  A run 2 |  A run 3 |  B run 3 |   A mean |   B mean |  B / A |
| --------------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: | -------: | -----: |
| `-p 512 -n 0 -d 0`    | 22539.08 | 22723.04 | 22876.24 | 22771.44 | 22957.99 | 22757.38 | 22756.17 | 22785.55 | +0.13% |
| `-p 0 -n 128 -d 0`    |   428.67 |   429.45 |   433.39 |   425.43 |   432.42 |   432.96 |   428.84 |   431.93 | +0.72% |
| `-p 0 -n 64 -d 16384` |   120.27 |   119.77 |   120.38 |   120.20 |   119.78 |   119.58 |   120.08 |   119.91 | -0.14% |
| `-p 0 -n 64 -d 32768` |    65.77 |    65.83 |    65.70 |    65.44 |    65.69 |    66.13 |    65.63 |    65.89 | +0.39% |

Spread between rounds: in every cell the two arms' ranges overlap. `pp512` A
22539.08–22957.99, B 22723.04–22876.24. `tg128` A 425.43–432.42, B
429.45–433.39. At depth 16384, A 119.78–120.27 and B 119.58–120.38; at 32768, A
65.44–65.77 and B 65.70–66.13. The signs split: B's mean is above A's in three
cells and below it at `tg64` d16384, so there is no consistent direction either.
No cell moves beyond the run-to-run spread, so this run shows no measurable
difference between `auto` and `direct` on this card.

Decision, by the orchestrator on 2026-12-07: the rule for adding a `direct` row
on this card was that `direct` must win every decode cell beyond the spread. It
does not, so `logits.decode_row` stays at its default, `auto`, on RDNA4 under
the AMD Windows driver, and no tuning row is added.

### 2026-12-07 — flash prefill score-scale input

A/B of `8915c110` (P, the parent) against `47a42c3b` (N, "give flash prefill a
score-scale input"): with it, YaRN files such as Bonsai take the flash prefill
path. No oracle: `infr` against `infr`.

- Model: `prism-ml/Bonsai-1.7B-gguf`, `Q1_0` (`Bonsai-1.7B-Q1_0.gguf`, blob
  sha256 `3d7c6c90dd98717a203adb22d5eacd2581850e40aa5327e144b97766cae5f7e3`).
- Command, per run:
  `infr bench <Bonsai-1.7B-Q1_0.gguf> --dev Vulkan0 --ctx 33536 -r 1 --json -p 512 -n 0 -d D`,
  D = 0, 16384 and 32768, exactly as shown: none set, no `--config`, `--set` or
  `INFR_*` variable. Release builds in separate worktrees, one process per run.
- Order P N N P P N within each depth, so three runs per arm per depth; all 18
  runs as one `agent-lock perf` command, 2026-12-07 16:12:26 to 16:33:56 +08:00.
- Load: `agent-lock` mode normal with 0 jobs. Measured just before the run: CPU
  2.9% and disk 4.9% averaged over 10 s (Windows performance counters, 5 × 2 s
  samples). The Windows Update installer processes had exited. Background
  processes: Defender (MsMpEng), the search indexer, AMD's AUEPMaster and
  AMDRSServ, Chrome, and this agent session. No other agents.
- OS: Windows 11 Home 10.0.26300 (after the 26H2 update).
- Driver: AMD Software 26.11.2 (Vulkan driverVersion 2.0.416). Every run
  reported ubatch 1024.
- Warm-up: each `infr bench` process runs an untimed pipeline warm-up, then one
  discarded warm rep, before the single timed rep (`-r 1`)
  (`SeamModel::bench_vulkan` in `crates/infr-llama/src/seam/model.rs`). Each
  figure is that one timed rep.

Raw `avg_ts` (t/s) per run, in run order, then the mean of each arm and N
against P:

| Cell           | P run 1 | N run 1 | N run 2 | P run 2 | P run 3 | N run 3 | P mean | N mean |   N / P |
| -------------- | ------: | ------: | ------: | ------: | ------: | ------: | -----: | -----: | ------: |
| pp512 @ d0     |  628.25 |  615.64 |  623.21 |  640.00 |  625.04 |  620.18 | 631.10 | 619.68 |  -1.81% |
| pp512 @ d16384 |  454.24 |  529.40 |  524.53 |  447.03 |  451.91 |  525.66 | 451.06 | 526.53 | +16.73% |
| pp512 @ d32768 |  326.56 |  470.67 |  469.49 |  326.61 |  327.87 |  467.18 | 327.01 | 469.11 | +43.45% |

Spread between rounds: at d0, P 625.04–640.00 and N 615.64–623.21. The ranges do
not overlap: every N run is below every P run, a small shallow cost of 1.81%,
accepted by the depth rule for the gain at depth. At d16384, P 447.03–454.24 and
N 524.53–529.40; at d32768, P 326.56–327.87 and N 467.18–470.67: every N run is
above every P run at depth.

An earlier take on 2026-12-07 09:43–10:04, on Windows 11 Home 10.0.26200, ran
while the 26H2 feature update was installing in the background. It gave the same
verdict at depth, means of three runs per arm: d16384 P 448.19 → N 524.00 t/s
(+16.91%), d32768 P 324.92 → N 464.93 t/s (+43.09%). At d0 it gave P 618.68 → N
605.55 t/s (-2.12%), with the ranges overlapping (P 602.12–631.43, N
595.13–622.55), so there it read as noise. Its figures were replaced by this
re-take.

Accuracy, on Vulkan0, both run on Windows 11 Home 10.0.26200 before the restart,
while the 26H2 install was in progress:

- Flash op tests, at `main` `fbbf2f56` (which includes `7fca4085`, the
  `gqa_fold` test fix), under `agent-lock job`, about 10:18:16 to 10:20:21
  +08:00:
  `INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --locked --lib flash -- --ignored --test-threads=1`
  gave
  `test result: ok. 12 passed; 0 failed; 0 ignored; 0 measured; 535 filtered out; finished in 99.46s`.
  `attention_prefill_flash_takes_any_score_scale` is among the 12.
- `gpu_seam_tolerance_bonsai_q1_0`, at `main` `631b91d3`, reference cache mode
  `on`, about 10:07:45 to 10:17:12 +08:00:
  `Summary [ 264.407s] 1 test run: 1 passed (1 slow), 47 skipped`. The worst KL
  across all prompts and configurations is 3.023139e-6, on prompt 2 (180 tokens)
  prefill, in both `gpu` and `gpu-float-static` (Float). Greedy:
  `116 of 116 are the reference's above a 0.250-nat margin (13 near ties left out; widest miss at a 0.000-nat margin)`.

### 2026-12-07 — slice 15, write the decode logits on device

A/B of `abdda370` (A, before) against `8915c110` (B, "perf(llama): write the
decode logits on device"). No oracle: `infr` against `infr`.

- Model: `unsloth/Qwen3-0.6B-GGUF`, `Q4_K_M`.
- Command, per run:
  `infr bench <Qwen3-0.6B-Q4_K_M.gguf> --dev Vulkan0 --ctx 33536 -r 1 --json <cell>`,
  exactly as shown: none set, no `--config`, `--set` or `INFR_*` variable.
  Release builds, one process per run.
- Order A B B A A B within each cell, so three runs per arm per cell; all 24
  runs as one `agent-lock perf` command, 2026-12-07 09:28:36 to 09:31:32 +08:00.
- Load: `agent-lock` mode normal with 0 jobs; Chrome open (7 processes) and the
  Windows search indexer (SearchFilterHost); no other agents.
- OS: Windows 11 Home 10.0.26200 (before the 26H2 update).
- Driver: AMD Software 26.11.2 (Vulkan driverVersion 2.0.416).
- Every run reported ubatch 1024, kv f16, submit_cap 0.
- Warm-up: each `infr bench` process runs an untimed pipeline warm-up, then one
  discarded warm rep, before the single timed rep (`-r 1`)
  (`SeamModel::bench_vulkan` in `crates/infr-llama/src/seam/model.rs`). Each
  figure is that one timed rep.

Raw `avg_ts` (t/s) per run, in run order, then the mean of each arm and B
against A:

| Cell                  |  A run 1 |  B run 1 |  B run 2 |  A run 2 |  A run 3 |  B run 3 |   A mean |   B mean |  B / A |
| --------------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: | -------: | -----: |
| `-p 512 -n 0 -d 0`    | 21893.35 | 22331.65 | 22756.16 | 23049.46 | 22943.90 | 22873.79 | 22628.90 | 22653.87 | +0.11% |
| `-p 0 -n 128 -d 0`    |   435.91 |   431.05 |   431.37 |   432.96 |   432.88 |   429.47 |   433.92 |   430.63 | -0.76% |
| `-p 0 -n 64 -d 16384` |   121.79 |   121.48 |   121.20 |   121.46 |   121.79 |   121.48 |   121.68 |   121.39 | -0.24% |
| `-p 0 -n 64 -d 32768` |    66.70 |    66.55 |    66.52 |    66.67 |    66.58 |    66.36 |    66.65 |    66.48 | -0.26% |

Spread between rounds: `pp512` A 21893.35–23049.46, B 22331.65–22873.79, so the
+0.11% is inside it. `tg128` A 432.88–435.91, B 429.47–431.37: every B run is
below every A run. At depth 16384, A 121.46–121.79 and B 121.20–121.48; at
32768, A 66.58–66.70 and B 66.36–66.55.

Decision, by the orchestrator on 2026-12-07: the AMD Windows driver on RDNA4
keeps `logits.decode_row` at its default, `auto` (the device path), with no
`direct` row. The basis: B's mean is below A's in every decode cell, by under
1%: B is 0.24% slower at d16384, 0.26% slower at d32768 and 0.76% slower at
`tg128` d0, and the orchestrator judged that too small for a row.
`logits.decode_row = direct` was measured directly in the 2026-12-07
`logits.decode_row` section above; the A arm here (`abdda370`) predates the
device-side write and stands in for the direct path.

## Earlier point measurements

### 2026-11-28/29 — bring-up and ubench at `d82a7611`

Copied from the bring-up record of the `windows-9060xt-infr` session, the first
run of infr on the AMD proprietary Windows driver on RDNA4; the raw logs stayed
on that box under `%LOCALAPPDATA%\infr-logs\`. The iGPU's figures from the same
session are on
[`raphael-amdwin-ddr5-5600-32gb.md`](raphael-amdwin-ddr5-5600-32gb.md).

- Every run is at `main` `d82a7611`, release build, before RDNA4 had its own
  architecture class, so it describes that build, not the current one: the card
  ran as `AmdRdna3`.
- Device: Vulkan0, AMD proprietary 26.11.2 (LLPC), driverVersion 2.0.416, Vulkan
  1.4.359, 15.9 GiB.
- Toolchain: rustup stable-x86_64-pc-windows-msvc, Visual Studio 2022 Build
  Tools (C++ workload), Vulkan SDK 1.4.363.0 (`glslc` shaderc v2026.4, on `PATH`
  as `/c/VulkanSDK/1.4.363.0/Bin`), cargo-nextest 0.9.152. Windows 11 Home
  10.0.26200, Git Bash.
- Load: not under `agent-lock`, which did not exist on this box then (it was
  installed here on 2026-12-07, from the owner's dotfiles via krypt); the owner
  allowed running without it because only this session used the machine. No
  other agent job ran during any measurement; desktop load was not recorded.
  These figures are owed a re-measurement under `agent-lock perf` on the current
  build.
- No oracle: no llama.cpp figure was taken.

#### `infr tune show`

The card was classified `AmdRdna3` (match:
`vendor=amd arch=AmdRdna3 driver=AMD_PROPRIETARY integrated=false device_id=0x7590 cu=32 subgroup=32-64 driver_version=0x8001a0`).
It reports `VK_EXT_shader_float8` with `shaderFloat8 = true` and
`shaderFloat8CooperativeMatrix = true`, the RDNA4 signal llama.cpp uses. RDNA4
has been its own class, `AmdRdna4`, since "feat(vulkan): classify RDNA4 as its
own architecture", so the current build classifies this card differently. The
dump is
[`../rdna4-amdwin/tune-show-Vulkan0.json`](../rdna4-amdwin/tune-show-Vulkan0.json)
(`infr tune show --json` from that build), the source of the `rx9060xt-amdwin`
tuning fixture.

The int8 coopmat layout probe refuses on this card:

```text
int8 coopmat REFUSED: accumulator element (1,0) read back as 129, expected 17 — this driver does not lay a 16x16 SINT32 accumulator fragment out as (2*i + (lane>>4), lane&15)
```

RADV (Mesa 25.3.5) refuses the same way, so the layout is the hardware's. The
readback on RADV fits the gfx12 layout exactly: element `i` of lane `L` is
`(8*(L>>4) + i, L&15)`. Rows matching the card: `amd-proprietary-split-k` and
`amd-proprietary-i8cm-kq` (inert here, since the probe refuses int8 coopmat).

#### Tolerance gate

`INFR_DEV=Vulkan0 cargo nextest run -p infr-llama --release --locked --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture --no-fail-fast -E 'test(gpu_seam_tolerance)'`,
reference cache `on`, every small model in `MODELS` on disk (not `ernie-21b-moe`
or `qwen3-30b-moe`).

- `Summary [ 776.251s] 14 tests run: 14 passed (5 slow), 13 skipped`.
- `gpu_seam_tolerance_moe` skips the whole test without `ernie-21b-moe`.

#### Ubench

The list was agreed with `linux-9060xt-infr`, so RADV and AMD proprietary
numbers line up on one card. Each test ran 3 times
(`cargo test -p infr-vulkan --release --locked --test <t> -- <flags>`, with
`INFR_DEV=Vulkan0`):

1. `INFR_BW_SCAN_MIB=2048 … --test bw_scan -- --ignored --nocapture`
2. `--test gemm_bench -- --include-ignored --nocapture --test-threads=1`
3. `--test decode_gemv_bw -- --ignored --nocapture`
4. `--test float_gemv_bw -- --ignored --nocapture`
5. `--test small_m_bench -- --include-ignored --nocapture --test-threads=1`
6. `--test kq_fma_gemv -- --include-ignored --nocapture --test-threads=1`
7. `--test mmv_q4k_meta -- --include-ignored --nocapture --test-threads=1`
8. `--test attn_ktile_probe` and `--test attn_dsplit_probe`, each
   `-- --include-ignored --nocapture --test-threads=1`
9. `INFR_PROF_OPS=1 infr bench Qwen3-1.7B-Q4_K_M.gguf -p 512 -n 0 -d D -r 1` and
   `-p 0 -n 32 -d D -r 1`, D = 8192 and 32768, one run each

Items 1–9 are complete on this device. Item 9 was run without
`INFR_SEAM_NO_REPLAY=1`, so the decode (`tg32`) runs carry no per-op profile:
decode replays a tape without timestamps. The prefill runs do carry one.

`decode_gemv_bw` (item 3) ignored `INFR_DEV` in that build and always ran on the
default device, this card. So the three runs logged under Vulkan1 in that
session are RX 9060 XT runs too, and there is no iGPU figure for item 3. It now
opens the device `INFR_DEV` names. It skipped an integrated GPU then, whose hang
watchdog its one-submit rep loop ran past; it now runs there through the
segmented bench runner (`infr_vulkan::bench::run`).

Each figure below is run 1, then the mean and range over the runs (n=3 unless
stated). The Q4_K `decode_gemv_bw` rows' "SG8 / tree" labels are not separate
kernels: in that bench every Q4_K column dispatches `native_q4k_rm2_reg`, so the
two figures are two samples of one kernel (backlog B-AMDWIN-Q4K-GEMV). Values
are taken from the first matching line of each run's log.

| Item | Figure                                                                   | Run 1         | Mean          | Range                     |
| ---- | ------------------------------------------------------------------------ | ------------- | ------------- | ------------------------- |
| 1    | `bw_scan` best, GB/s                                                     | 311.3         | 311.4         | 311.3–311.5               |
| 2    | `gemm_bench` MoE `avg~128` routing-default, TFLOP/s useful               | 22.71         | 22.61         | 22.44–22.71               |
| 2    | `gemm_bench` MoE `avg~256(pp8000)` routing-default, TFLOP/s useful (n=1) | 22.68         | 22.68         | –                         |
| 2    | `gemm_bench` `n128_ag gate_up` m=32 default, TFLOP/s                     | 13.00         | 13.43         | 13.00–13.69               |
| 3    | `decode_gemv_bw` Q4_K `q` in4096 out4096, SG8 / tree, GB/s               | 137 / 131     | 129.3 / 121.3 | 114–137 / 104–131         |
| 3    | `decode_gemv_bw` Q4_K `down-q4` in12288 out4096, SG8 / tree              | 97 / 88       | 95 / 86.7     | 93–97 / 85–88             |
| 3    | `decode_gemv_bw` Q4_K `gate+up` out24576, SG8 / tree                     | 198 / 180     | 198.3 / 182   | 194–203 / 180–184         |
| 3    | `decode_gemv_bw` Q6_K `down-q6`, SG8 / tree                              | 170 / 106     | 190.7 / 118.3 | 170–231 / 105–144         |
| 3    | `decode_gemv_bw` Q6_K `v-q6` out1024, SG8 / tree                         | 88 / 152      | 88 / 152.7    | 85–91 / 150–156           |
| 3    | `decode_gemv_bw` Q6_K `lm_head` out151936, SG8 / tree                    | 301 / 289     | 301 / 288.7   | 301–301 / 288–289         |
| 4    | `float_gemv_bw` `inp_gate` F32 `linear_f32`, GB/s                        | 398           | 391.3         | 382–398                   |
| 4    | `float_gemv_bw` `per_layer_model_proj` `linear_bf16`, GB/s               | 295           | 292.7         | 291–295                   |
| 5    | `small_m_bench` first m=2 line, mrow µs                                  | 122.8         | 101.1         | 90.0–122.8                |
| 6    | `kq_fma_gemv` `down q4` m=1, `quant_q8+mrow` GB/s                        | 256           | 269.7         | 256–277                   |
| 6    | `kq_fma_gemv` `down q4` m=8, int8-mrow / kq_fma-mrow GB/s                | 166.0 / 55.9  | 179.7 / 60.9  | 166.0–186.6 / 55.9–63.9   |
| 7    | `mmv_q4k_meta` Q4K 1024x8192, packed / scalar GB/s (first lines)         | 204.8 / 213.7 | 243.8 / 248.6 | 204.8–263.6 / 213.7–268.1 |
| 8    | `attn_ktile_probe` reference `mean_us` (n=2)                             | 63.7          | 63.8          | 63.7–63.8                 |
| 8    | `attn_ktile_probe` `w64` `mean_us` (n=2)                                 | 145.8         | 145.7         | 145.7–145.8               |
| 8    | `attn_dsplit_probe` first complete `mean_us` (n=2)                       | 63.1          | 63.3          | 63.1–63.5                 |

Which kernel each Q4_K decode site takes: `small_m_bench` lists the kernels a
backend has dispatched so far, and the list accumulates over the shapes it runs.
So only its first shape is attributable: `qkv` m=1 GEMV took
`native_q4k_rm2_reg` (on both devices of that session). The later sites (`o`,
`gate+up`, `down`) need a decode profile with `INFR_SEAM_NO_REPLAY=1`, which was
not run.

The mid-size Q4_K decode GEMVs reach 30–45% of the measured DRAM peak, while the
large Q6_K head reaches it. This is the biggest gap the list shows on this card
(backlog B-AMDWIN-Q4K-GEMV).

#### Item 9: Qwen3-1.7B at depth

Qwen3-1.7B Q4_K_M, ubatch 1024, kv f16, one run each:

| Cell           | t/s    |
| -------------- | ------ |
| pp512 @ d8192  | 4502.3 |
| pp512 @ d32768 | 1801.2 |
| tg32 @ d8192   | 135.6  |
| tg32 @ d32768  | 59.4   |

Per-op profile of the timed pp512 (the exit `== per-op device report`):

- d8192, device total 108.8 ms: `attn_flash_warp_bm32` 55.1% (2.1 ms × 28),
  `native_gemm_warp_q4k_n128_ag` 25.3% (280.9 µs × 98),
  `native_gemm_warp_q6k_n128_ag` 4.7%, `silu_mul_fused` 3.5%.
- d32768, device total 279.6 ms: `attn_flash_warp_bm32` 81.8% (8.2 ms × 28),
  `native_gemm_warp_q4k_n128_ag` 9.8% (279.8 µs × 98),
  `native_gemm_warp_q6k_n128_ag` 1.8%, `attn_flash_combine` 1.6%.
- Only attention grows with depth: 2.1 to 8.2 ms per dispatch for 4x the depth.
  The GEMMs stay flat.

For the d8192 profile, the same kernel source under RADV takes about 40% longer
per dispatch. See [`rx9060xt-radv.md`](rx9060xt-radv.md) for the RADV column.

#### Open items from the bring-up

In `docs/backlog.md`: B-AMDWIN-Q4K-GEMV (the Q4_K decode GEMVs far below the
card's bandwidth), B-BENCH-DEPTH-REFILL (the bench refills the depth on every
rep) and B-RDNA4-I8CM-LAYOUT (the int8 coopmat GEMMs on gfx12's layout, which
still owe their check on this driver).
