# RX 9060 XT (RDNA4, 16 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                 |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 9060 XT, RDNA4 (gfx1200, Navi 44), 32 CUs                                                                                                               |
| Device memory        | 16 GB GDDR6 (16304 MiB VRAM per `amdgpu` dmesg `VRAM RAM=16304M`); Resizable BAR on (`BAR=16384M`)                                                                    |
| Host                 | AMD Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s, dual channel, 32 GB                                                                                      |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; earlier entries were on Mesa 25.3.5 and say so                                     |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07 (6.18.9 before)                                                                                                     |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                                                            |
| Last full sweep      | 2026-12-13 at `b97fc69c` (release); llama.cpp `db11654` (`llama-bench -ngl 999 -dev Vulkan0 -fa auto -r 3 -o json`, no `-ub`); Mesa RADV 26.3.1, kernel 7.3.7-arch1-1 |

Performance figures recorded on this device. Each entry names its metric, the
model or shape, the driver version and the date, and keeps the raw number beside
any ratio (AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Summary table

The 2026-12-13 sweep: `infr compare --sweep` for `pp512`, `tg128`, `tg64@d4096`
and `pp4@d4096`, and `infr compare --ctx 16384,32768` for the rest (the `@d0`
short turns, `load`, `tg256`, `@16k`/`@32k` and `turn` rows), `-r 3`, one infr
tree (`b97fc69c`, release) against `llama-bench` `db11654`, Mesa RADV 26.3.1,
`Vulkan0`. Three dense models, all `Q4_K_M`: the 8B is `Q4_K_M` here (the RX
7900 XTX page's 8B is `Q6_K`, so the two pages' 8B rows are different files).
Setup, the load at each run and the caveats are in the 2026-12-13 section below;
the `Qwen3-30B-A3B` offload row is its own table there, since its two sides are
not the same placement. The `diff` column is `(infr / llama.cpp - 1)` taken from
the ratio `infr compare` prints (two decimals), so it can differ by a point from
the ratio of the rounded `t/s` shown. Do not diff a ratio here against another
device's page or an earlier snapshot: the tree, the oracle build and the load
all differ; run an infr-vs-infr A/B instead.

| Model      | Quant  | Shape               |   infr | llama.cpp |  diff |
| ---------- | ------ | ------------------- | -----: | --------: | ----: |
| Qwen3-0.6B | Q4_K_M | pp512               | 18,093 |    17,057 |   +6% |
| Qwen3-0.6B | Q4_K_M | tg128               |    467 |       429 |   +9% |
| Qwen3-0.6B | Q4_K_M | tg64@d4096          |    279 |       256 |   +9% |
| Qwen3-0.6B | Q4_K_M | pp4@d4096           |    563 |       550 |   +2% |
| Qwen3-0.6B | Q4_K_M | pp2@d0              |    724 |       744 |   -3% |
| Qwen3-0.6B | Q4_K_M | pp4@d0              |    949 |     1,239 |  -23% |
| Qwen3-0.6B | Q4_K_M | pp8@d0              |  1,231 |     1,814 |  -32% |
| Qwen3-0.6B | Q4_K_M | pp16@d0             |  2,178 |     2,543 |  -14% |
| Qwen3-0.6B | Q4_K_M | load@16k            | 11,495 |    12,348 |   -7% |
| Qwen3-0.6B | Q4_K_M | load@32k            |  7,261 |     7,749 |   -6% |
| Qwen3-0.6B | Q4_K_M | tg256@16k           |    123 |       125 |   -1% |
| Qwen3-0.6B | Q4_K_M | tg256@32k           |     66 |        72 |   -8% |
| Qwen3-0.6B | Q4_K_M | pp2@16k             |    123 |       198 |  -38% |
| Qwen3-0.6B | Q4_K_M | pp4@16k             |    143 |       277 |  -48% |
| Qwen3-0.6B | Q4_K_M | pp8@16k             |    722 |       396 |  +82% |
| Qwen3-0.6B | Q4_K_M | pp16@16k            |  1,198 |     1,248 |   -4% |
| Qwen3-0.6B | Q4_K_M | pp2@32k             |     65 |       115 |  -43% |
| Qwen3-0.6B | Q4_K_M | pp4@32k             |     74 |       183 |  -60% |
| Qwen3-0.6B | Q4_K_M | pp8@32k             |    456 |       209 | +119% |
| Qwen3-0.6B | Q4_K_M | pp16@32k            |    807 |       783 |   +3% |
| Qwen3-0.6B | Q4_K_M | turn pg2048,256@16k |    885 |       916 |   -3% |
| Qwen3-0.6B | Q4_K_M | turn pg2048,256@32k |    486 |       543 |  -11% |
| Qwen3-0.6B | Q4_K_M | turn pg8192,512@16k |  1,200 |     1,261 |   -5% |
| Qwen3-0.6B | Q4_K_M | turn pg8192,512@32k |    735 |       810 |   -9% |
| Qwen3-1.7B | Q4_K_M | pp512               |  8,589 |     7,199 |  +19% |
| Qwen3-1.7B | Q4_K_M | tg128               |    227 |       225 |   +1% |
| Qwen3-1.7B | Q4_K_M | tg64@d4096          |    171 |       168 |   +2% |
| Qwen3-1.7B | Q4_K_M | pp4@d4096           |    426 |       384 |  +11% |
| Qwen3-1.7B | Q4_K_M | pp2@d0              |    333 |       400 |  -17% |
| Qwen3-1.7B | Q4_K_M | pp4@d0              |    618 |       630 |   -2% |
| Qwen3-1.7B | Q4_K_M | pp8@d0              |    868 |       975 |  -11% |
| Qwen3-1.7B | Q4_K_M | pp16@d0             |  1,300 |     1,252 |   +4% |
| Qwen3-1.7B | Q4_K_M | load@16k            |  6,766 |     7,287 |   -7% |
| Qwen3-1.7B | Q4_K_M | load@32k            |  5,041 |     5,393 |   -7% |
| Qwen3-1.7B | Q4_K_M | tg256@16k           |     94 |        97 |   -3% |
| Qwen3-1.7B | Q4_K_M | tg256@32k           |     57 |        61 |   -7% |
| Qwen3-1.7B | Q4_K_M | pp2@16k             |    105 |       161 |  -35% |
| Qwen3-1.7B | Q4_K_M | pp4@16k             |    132 |       278 |  -52% |
| Qwen3-1.7B | Q4_K_M | pp8@16k             |    584 |       347 |  +68% |
| Qwen3-1.7B | Q4_K_M | pp16@16k            |  1,023 |       902 |  +13% |
| Qwen3-1.7B | Q4_K_M | pp2@32k             |     60 |       100 |  -40% |
| Qwen3-1.7B | Q4_K_M | pp4@32k             |     71 |       156 |  -55% |
| Qwen3-1.7B | Q4_K_M | pp8@32k             |    400 |       193 | +107% |
| Qwen3-1.7B | Q4_K_M | pp16@32k            |    716 |       573 |  +25% |
| Qwen3-1.7B | Q4_K_M | turn pg2048,256@16k |    690 |       716 |   -4% |
| Qwen3-1.7B | Q4_K_M | turn pg2048,256@32k |    422 |       465 |   -9% |
| Qwen3-1.7B | Q4_K_M | turn pg8192,512@16k |    975 |     1,020 |   -4% |
| Qwen3-1.7B | Q4_K_M | turn pg8192,512@32k |    645 |       703 |   -8% |
| Qwen3-8B   | Q4_K_M | pp512               |  2,052 |     2,468 |  -17% |
| Qwen3-8B   | Q4_K_M | tg128               |     61 |        63 |   -3% |
| Qwen3-8B   | Q4_K_M | tg64@d4096          |     53 |        55 |   -4% |
| Qwen3-8B   | Q4_K_M | pp4@d4096           |    150 |       190 |  -21% |
| Qwen3-8B   | Q4_K_M | pp2@d0              |     83 |       118 |  -29% |
| Qwen3-8B   | Q4_K_M | pp4@d0              |    202 |       191 |   +6% |
| Qwen3-8B   | Q4_K_M | pp8@d0              |    317 |       300 |   +6% |
| Qwen3-8B   | Q4_K_M | pp16@d0             |    396 |       373 |   +6% |
| Qwen3-8B   | Q4_K_M | load@16k            |  1,584 |     1,919 |  -17% |
| Qwen3-8B   | Q4_K_M | load@32k            |  1,320 |     1,557 |  -15% |
| Qwen3-8B   | Q4_K_M | tg256@16k           |     39 |        42 |   -7% |
| Qwen3-8B   | Q4_K_M | tg256@32k           |     27 |        32 |  -15% |
| Qwen3-8B   | Q4_K_M | pp2@16k             |     52 |        75 |  -30% |
| Qwen3-8B   | Q4_K_M | pp4@16k             |     69 |       135 |  -49% |
| Qwen3-8B   | Q4_K_M | pp8@16k             |    220 |       186 |  +18% |
| Qwen3-8B   | Q4_K_M | pp16@16k            |    366 |       348 |   +5% |
| Qwen3-8B   | Q4_K_M | pp2@32k             |     34 |        55 |  -38% |
| Qwen3-8B   | Q4_K_M | pp4@32k             |     41 |        74 |  -44% |
| Qwen3-8B   | Q4_K_M | pp8@32k             |    159 |       121 |  +32% |
| Qwen3-8B   | Q4_K_M | pp16@32k            |    275 |       259 |   +6% |
| Qwen3-8B   | Q4_K_M | turn pg2048,256@16k |    271 |       300 |  -10% |
| Qwen3-8B   | Q4_K_M | turn pg2048,256@32k |    193 |       227 |  -15% |
| Qwen3-8B   | Q4_K_M | turn pg8192,512@16k |    404 |       436 |   -7% |
| Qwen3-8B   | Q4_K_M | turn pg8192,512@32k |    230 |       337 |  -32% |

## What the table says

- **Shallow, the 0.6B and 1.7B are ahead**: `pp512` +6% and +19%, `tg128` +9%
  and +1%, `tg64@d4096` +9% and +2%, `pp4@d4096` +2% and +11%. The 8B trails on
  prefill: `pp512` -17% and `pp4@d4096` -21%; its decode is -3% (`tg128`) and
  -4% (`tg64@d4096`).
- **Context loads at 16k and 32k** are behind on all three models, at 0.83x to
  0.94x of llama.cpp (-17% to -6%; the 8B is the low end, -17% and -15%).
- **Decode replies at depth** are at 0.85x to 0.99x: `tg256@16k` -1% to -7% and
  `tg256@32k` -7% to -15% (0.6B -8%, 1.7B -7%, 8B -15%).
- **The biggest depth gap is the short turn of 2 and 4 rows at 16k and 32k**:
  `pp2` and `pp4` at both depths, on all three models, are 0.40x to 0.70x (-60%
  to -30%), with `pp4` the lowest on each model (0.40x at `pp4@32k` on the 0.6B,
  0.45x at `pp4@32k` on the 1.7B, 0.51x at `pp4@16k` on the 8B). `pp8` at the
  same depths is 1.18x to 2.19x (+18% to +119%), and `pp16` is 0.96x to 1.25x.
  The pattern is rows 2 to 4 falling behind at 16k and 32k (0.6B `pp4`: 0.77x at
  d0, 1.02x at d4096, 0.52x at 16k, 0.40x at 32k; the d4096 figure is from the
  separate `--sweep` run) while `pp8` at depth is well ahead; the cause is not
  yet diagnosed. (The 2026-12-14 section below changes this for 3 and 4 rows:
  the row `radv-rdna4-mrows-min-rows` was written after this sweep, which the
  table does not include.)
- **Shallow short turns** (`@d0`) are mixed: `pp2` is -3% (0.6B), -17% (1.7B)
  and -29% (8B); `pp4` and `pp8` are -23% and -32% on the 0.6B, -2% and -11% on
  the 1.7B, and +6% and +6% on the 8B.
- **Whole turns** are 0.89x to 0.97x on the 0.6B and 1.7B, and 0.85x to 0.93x on
  the 8B except `pg8192,512@32k`, the low point at 0.68x (230 vs 337 t/s).
- **The `Qwen3-30B-A3B` offload row** (a 16 GB card cannot hold the 18.55 GB
  model): infr's automatic expert paging against `llama-bench -ncmoe 12`, two
  different offload strategies. As measured, at a 1-minute load above 1 for most
  runs (0.68 to 1.49), round 2 `pp512` is 939.9 vs 891.73 t/s and decode is
  0.76x to 0.86x; see the 2026-12-13 section.

Earlier analysis of the depth kernels (not this sweep's measurements) is in
[`../vulkan-long-context.md`](../vulkan-long-context.md); the memory-path
figures are in [`../vulkan-uma-memory.md`](../vulkan-uma-memory.md).

## Dated sweeps and A/Bs

### `attn_mrows.min_rows = 3` on RDNA4 under RADV (2026-12-14)

The 2026-12-13 sweep above left 2- to 4-row turns at 16k and 32k at 0.40x to
0.70x of llama.cpp. A per-op profile of Qwen3-1.7B at depth 16384 put 78 to 84%
of device time in `attn_partial_bda`, whose time grows with the row count (496
µs per layer at 2 rows, 881 µs at 4), where 8 rows take `attn_flash_sg` at 240
µs per layer. The rows-batched split-K tier (`attn_partial_mrows_c256`) serves
those shapes once `attn_mrows.min_rows` admits them, and its default is 12.
`attn_flash.min_rows = 2` changed nothing. The row `radv-rdna4-mrows-min-rows`
(`crates/infr-vulkan/src/tuning/table.toml`) sets `attn_mrows.min_rows = 3` on
AMD RDNA4 under Mesa RADV; `attn_mrows.min_kv` stays at 8192.

**Setup.** RX 9060 XT, Mesa RADV 26.3.1, kernel 7.3.7, `Vulkan0`. infr release
build of `b97fc69c`, `--config` an empty file;
`infr bench <model> -p P -n 0 -d D -r 3` with `INFR_TUNE` unset or set, the arms
alternated over two rounds, under `gatr perf`, started at a 1-minute load below
one. Qwen3-0.6B, 1.7B and 8B, all `Q4_K_M`, f16 KV. Each cell below is the two
rounds' t/s. The `min_rows = 3` arm is a separate run of the same setup (release
binary sha256 prefix `9299a815d2c4`, not recorded against a commit), so each
table has its own default column.

**Depth 0 and 4096.** `min_kv` 8192 gates the tier below 8192 keys, so the row
should move nothing there. The first run (`min_rows = 2` against the default)
read within -0.9% (1.7B pp2 at d0) to +1.8% (1.7B pp6 at d4096) on every pp2,
pp3, pp4 and pp6 cell, but its raw cells were not kept and it did not run the
`min_rows = 3` arm. The cells below are a later run of that arm, `-r 3` in the
order default, 3, 3, default (the two default runs, then the two `min_rows = 3`
runs, of each cell), under `gatr perf` started at a 1-minute load of 1.10 (above
the 1.0 the setup asks for), on the tree with the row: the means differ by -1.4%
(1.7B pp3 at d4096) to +3.8% (8B pp3 at d4096), the size of the run-to-run
spread (0.6B pp2 at d4096 reads 364.68 and 393.37 in its two default runs).

| Model      | Depth | Shape | default (t/s)     | min_rows 3 (t/s) |
| ---------- | ----: | ----- | ----------------- | ---------------- |
| Qwen3-0.6B |     0 | pp2   | 651.38 / 646.16   | 3 / 647.78       |
| Qwen3-0.6B |     0 | pp3   | 868.31 / 859.01   | 3 / 868.02       |
| Qwen3-0.6B |     0 | pp4   | 1027.98 / 1019.66 | 3 / 1018.55      |
| Qwen3-0.6B |     0 | pp6   | 1203.71 / 1239.86 | 3 / 1228.84      |
| Qwen3-0.6B |  4096 | pp2   | 364.68 / 393.37   | 3 / 386.72       |
| Qwen3-0.6B |  4096 | pp3   | 501.97 / 498.66   | 3 / 495.75       |
| Qwen3-0.6B |  4096 | pp4   | 550.24 / 556.92   | 3 / 553.77       |
| Qwen3-0.6B |  4096 | pp6   | 651.19 / 647.25   | 3 / 642.48       |
| Qwen3-1.7B |     0 | pp2   | 348.72 / 351.47   | 3 / 349.43       |
| Qwen3-1.7B |     0 | pp3   | 538.25 / 545.58   | 3 / 543.62       |
| Qwen3-1.7B |     0 | pp4   | 651.28 / 650.4    | 3 / 654.95       |
| Qwen3-1.7B |     0 | pp6   | 816.05 / 816.9    | 3 / 811.47       |
| Qwen3-1.7B |  4096 | pp2   | 272.01 / 271.58   | 3 / 268.61       |
| Qwen3-1.7B |  4096 | pp3   | 375.23 / 367.78   | 3 / 365.68       |
| Qwen3-1.7B |  4096 | pp4   | 425.72 / 424.79   | 3 / 423.43       |
| Qwen3-1.7B |  4096 | pp6   | 520.59 / 527.55   | 3 / 507.52       |
| Qwen3-8B   |     0 | pp2   | 91.18 / 90.51     | 3 / 90.69        |
| Qwen3-8B   |     0 | pp3   | 166.19 / 166.46   | 3 / 164.58       |
| Qwen3-8B   |     0 | pp4   | 208.36 / 207.25   | 3 / 208.68       |
| Qwen3-8B   |     0 | pp6   | 283.27 / 281.39   | 3 / 280.17       |
| Qwen3-8B   |  4096 | pp2   | 90.12 / 89.6      | 3 / 89.09        |
| Qwen3-8B   |  4096 | pp3   | 122.52 / 123.9    | 3 / 124.91       |
| Qwen3-8B   |  4096 | pp4   | 155.04 / 151.61   | 3 / 151.83       |
| Qwen3-8B   |  4096 | pp6   | 197.37 / 195.48   | 3 / 194.84       |

**Default against `attn_mrows.min_rows = 2`.** The 2-token turns split by model:
the 0.6B and 1.7B gain 4 to 19% at 8k to 32k, and the 8B loses 6 to 9% (8192:
72.6/72.1 to 67.5/67.8; 16384: 52.3/53.2 to 48.0/48.0; 32768: 34.7/34.4 to
31.6/31.6 t/s). The Xe1 row stopped at 4 for the same kind of 2-token loss.

| Model      | Depth | Shape | default (t/s) | min_rows 2 (t/s) |
| ---------- | ----: | ----- | ------------- | ---------------- |
| Qwen3-0.6B |  8192 | pp2   | 254.5 / 254.0 | 265.0 / 263.2    |
| Qwen3-0.6B |  8192 | pp3   | 322.8 / 321.1 | 381.2 / 379.3    |
| Qwen3-0.6B |  8192 | pp4   | 354.5 / 350.9 | 486.3 / 485.5    |
| Qwen3-0.6B |  8192 | pp6   | 408.2 / 416.4 | 450.5 / 448.3    |
| Qwen3-0.6B | 16384 | pp2   | 121.1 / 122.2 | 144.3 / 145.6    |
| Qwen3-0.6B | 16384 | pp3   | 135.9 / 136.0 | 209.3 / 212.3    |
| Qwen3-0.6B | 16384 | pp4   | 142.8 / 142.8 | 278.2 / 277.9    |
| Qwen3-0.6B | 16384 | pp6   | 146.9 / 147.5 | 240.6 / 239.9    |
| Qwen3-0.6B | 32768 | pp2   | 65.5 / 65.5   | 75.2 / 74.9      |
| Qwen3-0.6B | 32768 | pp3   | 71.7 / 71.6   | 109.6 / 109.0    |
| Qwen3-0.6B | 32768 | pp4   | 74.2 / 73.9   | 142.8 / 143.3    |
| Qwen3-0.6B | 32768 | pp6   | 75.5 / 75.4   | 119.2 / 119.1    |
| Qwen3-1.7B |  8192 | pp2   | 194.2 / 192.9 | 203.5 / 198.4    |
| Qwen3-1.7B |  8192 | pp3   | 258.2 / 255.4 | 295.3 / 295.2    |
| Qwen3-1.7B |  8192 | pp4   | 294.4 / 281.8 | 384.0 / 384.7    |
| Qwen3-1.7B |  8192 | pp6   | 347.0 / 351.5 | 380.4 / 382.4    |
| Qwen3-1.7B | 16384 | pp2   | 105.7 / 107.3 | 123.0 / 125.0    |
| Qwen3-1.7B | 16384 | pp3   | 123.4 / 123.0 | 182.6 / 184.9    |
| Qwen3-1.7B | 16384 | pp4   | 132.5 / 130.7 | 238.3 / 239.1    |
| Qwen3-1.7B | 16384 | pp6   | 138.4 / 138.6 | 220.6 / 218.7    |
| Qwen3-1.7B | 32768 | pp2   | 60.8 / 60.8   | 69.1 / 68.4      |
| Qwen3-1.7B | 32768 | pp3   | 68.1 / 67.9   | 100.8 / 100.8    |
| Qwen3-1.7B | 32768 | pp4   | 70.7 / 70.5   | 131.8 / 131.8    |
| Qwen3-1.7B | 32768 | pp6   | 73.0 / 73.0   | 114.0 / 113.9    |
| Qwen3-8B   |  8192 | pp2   | 72.6 / 72.1   | 67.5 / 67.8      |
| Qwen3-8B   |  8192 | pp3   | 95.4 / 97.4   | 99.3 / 99.4      |
| Qwen3-8B   |  8192 | pp4   | 112.0 / 110.9 | 130.9 / 130.5    |
| Qwen3-8B   |  8192 | pp6   | 135.9 / 135.9 | 140.2 / 141.2    |
| Qwen3-8B   | 16384 | pp2   | 52.3 / 53.2   | 48.0 / 48.0      |
| Qwen3-8B   | 16384 | pp3   | 63.4 / 62.5   | 71.0 / 70.5      |
| Qwen3-8B   | 16384 | pp4   | 69.4 / 68.8   | 91.7 / 91.8      |
| Qwen3-8B   | 16384 | pp6   | 77.5 / 77.7   | 91.6 / 91.2      |
| Qwen3-8B   | 32768 | pp2   | 34.7 / 34.4   | 31.6 / 31.6      |
| Qwen3-8B   | 32768 | pp3   | 39.1 / 39.0   | 46.2 / 46.2      |
| Qwen3-8B   | 32768 | pp4   | 41.3 / 41.3   | 60.2 / 60.5      |
| Qwen3-8B   | 32768 | pp6   | 44.7 / 44.8   | 54.2 / 54.1      |

**Default against `attn_mrows.min_rows = 3`.** pp2 stays on the default route
(-0.8% to +1.6% of the default over the nine pp2 cells, means of the two
rounds), and pp3 and pp4 take the win: at 16384 and 32768 +12% (8B pp3@16384) to
+94% (0.6B pp4@32768). Depth on the bigger model outweighs the small models'
2-token gain, so 3 and not 2.

| Model      | Depth | Shape | default (t/s) | min_rows 3 (t/s) |
| ---------- | ----: | ----- | ------------- | ---------------- |
| Qwen3-0.6B |  8192 | pp2   | 255.3 / 256.0 | 256.5 / 253.5    |
| Qwen3-0.6B |  8192 | pp3   | 325.3 / 326.2 | 372.7 / 378.6    |
| Qwen3-0.6B |  8192 | pp4   | 354.4 / 357.0 | 486.2 / 479.4    |
| Qwen3-0.6B | 16384 | pp2   | 123.5 / 122.7 | 122.3 / 123.1    |
| Qwen3-0.6B | 16384 | pp3   | 137.3 / 135.8 | 213.8 / 213.9    |
| Qwen3-0.6B | 16384 | pp4   | 143.4 / 143.3 | 277.2 / 277.0    |
| Qwen3-0.6B | 32768 | pp2   | 65.8 / 65.5   | 65.8 / 65.5      |
| Qwen3-0.6B | 32768 | pp3   | 72.0 / 71.8   | 109.0 / 109.0    |
| Qwen3-0.6B | 32768 | pp4   | 73.6 / 73.7   | 143.5 / 142.8    |
| Qwen3-1.7B |  8192 | pp2   | 191.1 / 193.0 | 187.9 / 193.1    |
| Qwen3-1.7B |  8192 | pp3   | 256.1 / 253.2 | 289.6 / 295.9    |
| Qwen3-1.7B |  8192 | pp4   | 288.5 / 294.6 | 388.5 / 387.0    |
| Qwen3-1.7B | 16384 | pp2   | 106.2 / 106.3 | 104.3 / 107.6    |
| Qwen3-1.7B | 16384 | pp3   | 123.4 / 121.6 | 182.6 / 183.2    |
| Qwen3-1.7B | 16384 | pp4   | 131.5 / 132.0 | 239.5 / 241.6    |
| Qwen3-1.7B | 32768 | pp2   | 60.8 / 60.9   | 60.5 / 60.8      |
| Qwen3-1.7B | 32768 | pp3   | 68.0 / 67.8   | 100.3 / 100.4    |
| Qwen3-1.7B | 32768 | pp4   | 70.7 / 70.8   | 130.9 / 130.9    |
| Qwen3-8B   |  8192 | pp2   | 73.4 / 72.1   | 73.6 / 74.2      |
| Qwen3-8B   |  8192 | pp3   | 94.2 / 95.4   | 99.5 / 99.5      |
| Qwen3-8B   |  8192 | pp4   | 110.9 / 112.1 | 129.7 / 129.4    |
| Qwen3-8B   | 16384 | pp2   | 51.9 / 52.0   | 52.6 / 51.9      |
| Qwen3-8B   | 16384 | pp3   | 62.8 / 62.6   | 70.3 / 70.3      |
| Qwen3-8B   | 16384 | pp4   | 68.8 / 69.4   | 92.1 / 91.7      |
| Qwen3-8B   | 32768 | pp2   | 34.4 / 34.4   | 34.4 / 34.4      |
| Qwen3-8B   | 32768 | pp3   | 39.1 / 38.9   | 46.2 / 46.1      |
| Qwen3-8B   | 32768 | pp4   | 41.3 / 41.3   | 60.3 / 60.0      |

**Which kernel ran.**
`INFR_UBATCH=4 INFR_PROF_OPS=1 infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M -p 64 -n 0 -d 8192 -r 1`
on `Vulkan0` ran 16 forwards of 4 rows. With the row, the run's total line reads
`76.6ms 67.89% 448 171.1us attn_partial_mrows_c256_bda` (device time, share of
device time, dispatches, mean per dispatch: 28 a forward over 16 forwards, one
per-forward line each); with `INFR_TUNE_DISABLE=radv-rdna4-mrows-min-rows`,
`124.4ms 77.09% 448 277.7us attn_partial_bda`. Profiling slows a run, so these
are not throughput figures.

On Qwen3 (8 kv heads, hd 128) 8 or more rows take `attn_flash` at that depth
(`rows * nkv >= attn_flash.min_head_rows` at `kv >= attn_flash.min_kv_deep`), so
the row moves 3 to 7 rows there; 8 to 11 rows reach the tier only on shapes
flash does not take.

**Accuracy, the model.** `gate_deep` (`gpu_deep_tolerance_qwen3`) has no
chunk-height knob: its GPU runs prefill in chunks of 1024 rows (`gpu`,
`gpu-float`) or 32 (`gpu-float-ub32`), so it never takes the tier at 3 to 11
rows. `measure_gpu_tolerance` can run the deep prompt at a small chunk height:

```text
INFR_DEV=Vulkan0 INFR_TOL_MODELS=qwen3-0.6b INFR_TOL_DEPTH=16384 INFR_TOL_UBATCH=4 \
INFR_TOL_ONLY=gpu,gpu-float INFR_TOL_ROWS=1 cargo nextest run -p infr-llama --release \
  --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture \
  -E 'test(=measure_gpu_tolerance)'
```

once with the row and once with `INFR_TUNE_DISABLE=radv-rdna4-mrows-min-rows`,
each under `gatr job`, serially, on `Vulkan0`. It is a measurement, not a gate:
the values below are compared with the `DEEP_TABLE` rows of Qwen3-0.6B by hand.
It does not read the reference cache (`INFR_TOL_REFCACHE=on` was set and had no
effect), so each arm recomputed the 16449-token CPU reference (879.1 s and 874.5
s); the GPU runs took 41.7 s (`gpu`) and 57.4 s (`gpu-float`) with the row, 63.7
s and 80.1 s without it.

That the chunks were 4 rows: the `KERNELS` line of the row arm lists
`attn_partial_mrows_c256_bda`, and the other arm's lists none, and that kernel
is built only by a 3- to 11-row chunk over 8192 or more keys (decode takes
`attn_decode_g2_dynac`); and every KL below differs from the 1024-row run of the
same model on this tree (`gpu-float` prefill worst 7.55e-05 there).

Worst KL, mean KL, minimum cosine and worst logit deviation over the scored tail
(128 prefill rows) and decode (32 rows), with the row, then without it; top-1
agreed on every scored row in all four runs:

| Run, phase          | with the row                              | without the row                           |
| ------------------- | ----------------------------------------- | ----------------------------------------- |
| `gpu` prefill       | 8.93e-05 / 3.02e-06 / 0.999977 / 1.10e-03 | 3.42e-05 / 3.34e-06 / 0.999975 / 9.15e-04 |
| `gpu` decode        | 1.03e-03 / 8.86e-05 / 0.999582 / 5.85e-03 | 1.12e-03 / 9.67e-05 / 0.999694 / 6.87e-03 |
| `gpu-float` prefill | 4.98e-05 / 3.90e-06 / 0.999966 / 1.01e-03 | 8.38e-05 / 4.82e-06 / 0.999942 / 1.09e-03 |
| `gpu-float` decode  | 2.06e-04 / 1.12e-05 / 0.999807 / 1.62e-03 | 5.50e-05 / 5.54e-06 / 0.999945 / 1.51e-03 |
| `DEEP_TABLE` Int8   | 4.0e-02 / 2.4e-03 / 0.9514 / 2.9e-02      | (the same row)                            |
| `DEEP_TABLE` Float  | 2.0e-04 / 1.4e-05 / 0.9998 / 2.5e-03      | (the same row)                            |

Every cell is inside its row except one: `gpu-float` decode with the row reads a
worst KL of 2.06e-04 against the Float row's 2.0e-04 (its mean 1.12e-05 and
every other measure are inside). Its worst position is 16461 in both arms, where
the arm without the row reads 5.50e-05. One run per arm, not repeated, and the
cells move in both directions between the arms (the row's prefill is lower in
`gpu-float` and higher in `gpu`), so this does not say whether the kernel or
rounding noise at a bound the 1024-row run also nears (1.54e-04 at decode) put
it over. It is open: `docs/backlog.md`, `B-MROWS-MIN-ROWS-DEFAULT`.

**Accuracy, the kernel.** The test
`attn_partial_mrows_small_rows_deep_matches_host_reference`
(`crates/infr-vulkan/src/attn_mrows_tests.rs`, `#[ignore]`, run with
`INFR_DEV=Vulkan0`) holds the kernel alone. It runs 3, 4, 8 and 11 rows over
8192 and 8269 keys (the second not a multiple of the 256-key chunk), on hd 128
with 16/8 and 32/8 heads (Qwen3's shapes, 2 and 4 q-heads per kv head) and hd 64
with 8/2 heads, through the rows-batched bound build, its pointer build (what
the adapter dispatches) and the per-row `attn_partial_bda` that those row counts
take without the row. All three are compared with an f64 host reference over the
same f16 inputs, each under a bound derived from its own chunk and combine
summation depths and the score's dot product (3.36e-04 to 4.32e-03 over the
cases), and the test asserts that the route's kernel is the only pass-1 kernel
dispatched. It exercises the kernels, not the adapter's routing decision, which
the profile above shows and `batched_attn_ok`'s unit tests hold. Each row's own
newest key is a dominant key whose K and V differ per kv head, so the rows see
different numbers of dominant keys and the heads see different values.

| Route                         | worst max_err over all 24 cases |
| ----------------------------- | ------------------------------: |
| `attn_partial_mrows_c256`     |                        3.01e-06 |
| `attn_partial_mrows_c256_bda` |                        3.01e-06 |
| `attn_partial_bda` (per row)  |                        3.01e-06 |

Shown to fail, each by perturbing the host reference, at rows=3, kv=8192,
16/8/128 over a bound of 2.99e-03: the mask one position long (max_err 1.18),
the scale 1% off (1.57e-01) and the head mapping `h % nkv` (3.26); all three
reverted. A wrong single non-dominant key, or a dropped chunk of them, is not
claimed.

The row's landing is held by `attn_mrows_thresholds_default_and_override`
(`crates/infr-vulkan/src/tuning/tests.rs`), which expects `(3, 8192)` with the
row's id as source on `rx9060xt-radv` and the generic `(12, 8192)` on every
other fixture. Narrowed to another driver it fails on `rx9060xt-radv`; widened
to every RADV device it fails on `rx7900xtx-radv`. The four parity tests of the
Xe1 and MX550 rows (`attn_partial_mrows_bda_matches_bound`,
`attention_prefill_nc_fa_gqa_is_bit_identical`,
`attention_prefill_nc_fa_matches_cpu`, `attn_kv_split_mrows_masked_nonfinite_v`)
pass on `Vulkan0`.

**What this leaves.** 2-token turns at depth still trail llama.cpp (1.7B pp2@16k
106 against 161 t/s in the 2026-12-13 sweep) and are the next diagnosis on this
card; `docs/backlog.md` (`B-MROWS-MIN-ROWS-DEFAULT`). The sweep table above
predates the row.

### 2026-12-13 sweep: setup, load and caveats

Raw files (not in the repository): `~/infr-logs/sweep/` on this machine:
`sweep.txt` (the shallow rows), `deep-<model>-Q4_K_M.txt` (the depth rows, one
per model), `meta.txt` (shas, times and loads), `run.sh` and `moe.sh` (the exact
commands), `moe.txt` with `moe-infr.err` (the offload row and infr's placement
log).

- **Builds:** infr release at `b97fc69c`; `llama-bench` from `ref/llama.cpp` at
  `db11654` (`ref/llama.cpp/build-vulkan/bin/llama-bench`, Vulkan, static).
- **Driver and device:** Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `--dev Vulkan0`
  (RX 9060 XT; `Vulkan1` is the Raphael iGPU and is not used).
- **Models:** `unsloth/Qwen3-0.6B-GGUF`, `unsloth/Qwen3-1.7B-GGUF` and
  `unsloth/Qwen3-8B-GGUF`, all `Q4_K_M`, from the HF cache; the offload row uses
  `unsloth/Qwen3-30B-A3B-GGUF` `Q4_K_M`.
- **Commands**, `-r 3`, `--config` pointing at an empty toml, `$LB` the
  `llama-bench` path above; the shallow sweep once over all three models, then
  one depth run per model:

  ```sh
  infr --config <empty.toml> compare --sweep --dev Vulkan0 -r 3 --llama-bench $LB <0.6B> <1.7B> <8B>
  infr --config <empty.toml> compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench $LB <model>
  ```

- **Load.** Run under `gatr perf`, started once the 1-minute load was below 1.
  `/proc/loadavg` (1-, 5- and 15-minute) was read by the script at each stage;
  times are +08:00. The 5- and 15-minute loads at the start were high (10.61 and
  13.39) while the 1-minute load was 0.80, so the machine had been busy shortly
  before. The load during each run was not logged, only at the stage starts:

  | Stage                     | Time     | 1 min | 5 min | 15 min |
  | ------------------------- | -------- | ----: | ----: | -----: |
  | Shallow sweep start       | 20:06:32 |  0.80 | 10.61 |  13.39 |
  | Shallow sweep end         | 20:10:44 |  0.61 |  5.02 |  10.40 |
  | 0.6B depth run start      | 20:10:44 |  0.61 |  5.02 |  10.40 |
  | 1.7B depth run start      | 20:19:10 |  0.28 |  1.24 |   6.20 |
  | 8B depth run start        | 20:30:28 |  0.29 |  0.38 |   3.12 |
  | Everything done (no load) | 21:06:16 |     - |     - |      - |

  The 1-minute load was below 1 at every stage start. The `compare` tables print
  one figure per cell and not the reps' spread, and no cell was re-run, so the
  single-cell noise is not measured; the `pp2` to `pp8` rows at depth are the
  cells to re-run before any conclusion rests on them.

### 2026-12-13: Qwen3-30B-A3B offload on the 16 GB card

The model (18.55 GB, `Q4_K_M`) does not fit the 16 GB card, so it is offloaded.
This table is separate from the summary because **the two sides are not the same
configuration**: infr pages experts over PCIe into a VRAM cache, while llama.cpp
computes twelve layers' experts on the CPU. The ratio compares two offload
strategies, not one placement.

- **infr:** the default automatic expert paging
  (`infr --config <empty.toml> bench <model> <shape> -r 3`, `INFR_DEV=Vulkan0`).
  Its log says "MoE placement: the device stayed short for ... ms (16.75 GB
  allocatable); paging every expert layer" (1008 ms to 1012 ms across the runs)
  and "MoE pager: 48/48 expert layers PAGED". The VRAM expert budget it logs is
  10.95 GB (`ctx=528`, the `pp512` runs), 11.22 GB (`ctx=145`, the `tg128` runs)
  and 10.41 GB (`ctx=4177`, the `d4096` runs); the automatically sized host tier
  is 15.58 GB to 15.64 GB of about 31.2 GB available host memory.
- **llama-bench:** `-ngl 99 -ncmoe 12 -dev Vulkan0 -r 3`, so twelve layers'
  experts stay on the CPU. N = 12 was chosen to leave headroom on the 16 GB
  card. Probes at `-ncmoe` 4 to 16 all ran (unlogged), so running is no proof of
  fit: RADV may spill to host memory silently.
- **Lock:** run under `gatr perf`.
- **Rounds:** two alternated rounds of `-r 3` per shape (infr, llama, infr,
  llama); each figure is that round's mean. The 1-minute load read before each
  run was 0.68 to 1.49, above the 1.0 start rule for most of the run.

| Shape      | Round | infr (t/s) | infr reps (t/s, spread) | load | llama.cpp (t/s) | load | infr / llama.cpp |
| ---------- | ----: | ---------: | ----------------------- | ---: | --------------: | ---: | ---------------: |
| pp512      |     1 |      675.3 | 91.5 to 971.6, 130.3%   | 0.68 |   899.31 ± 1.41 | 1.23 |            0.751 |
| pp512      |     2 |      939.9 | 925.0 to 948.0, 2.5%    | 1.21 |   891.73 ± 6.23 | 1.18 |            1.054 |
| tg128      |     1 |       51.1 | 46.1 to 54.0, 15.6%     | 1.17 |    66.49 ± 0.23 | 0.91 |            0.769 |
| tg128      |     2 |       50.4 | 45.5 to 53.1, 15.0%     | 0.84 |    66.67 ± 0.40 | 0.96 |            0.756 |
| tg64@d4096 |     1 |       51.0 | 50.9 to 51.1, 0.3%      | 1.44 |    59.03 ± 0.29 | 1.31 |            0.864 |
| tg64@d4096 |     2 |       50.0 | 48.6 to 51.0, 4.6%      | 1.49 |    59.74 ± 0.55 | 1.43 |            0.837 |

The ratio column is the quotient of the two printed means, computed here, not
printed by a tool. **The round-1 infr `pp512` of 675.3 t/s is not
representative**: its spread is 130.3% because one rep ran cold at 91.5 t/s (the
best rep reached 971.6), so the mean is dragged down; round 2 (925.0 to 948.0)
is the figure to read. The runs were at a load above the start rule, so
re-measure them at a load below 1 before quoting them.

### Decode GQA grouping on Mesa 26.3.1: the ladder `2@0;4@4` (2026-12-07)

`attn_split.decode_gqa_heads` was measured here on Mesa 25.3.5 (the 2026-12-02
sweep in [`../vulkan-decode.md`](../vulkan-decode.md), "RX 9060 XT under RADV"),
which left the card on the default `2`. After the driver update it was measured
again, with a ladder as a third candidate. Decision: the row
`radv-rx9060xt-decode-gqa-ladder` sets `attn_split.decode_gqa_heads` to
`2@0;4@4` on this card under RADV. Only Qwen3-8B at d32768 gains, +2.7% over
`2`; every other cell is within its spread, so the row costs nothing shallow.

Setup, both runs: release build of `main` at `7fca4085`, Vulkan0 (the RX 9060
XT, Mesa RADV 26.3.1, kernel 7.3.7-arch1-1), under `agent-lock perf`, models
`unsloth/Qwen3-1.7B-GGUF` and `unsloth/Qwen3-8B-GGUF`, both `Q4_K_M`. Each run:

```sh
INFR_TUNE=attn_split.decode_gqa_heads=<arm> infr --config <empty file> bench <model> -p 0 -n N -d D -r 3 --dev Vulkan0 --json
```

with `N` = 128 at d0 and 64 at depth, the default `llama-bench` workload, `-r 3`
with the warm-up rep kept (not dropped). Before every run the script waited for
the 1-minute load below 1.0, VRAM in use below 1 GiB, the junction below 50 °C
and the CPU Tctl below 60 °C. Each figure is one run's `avg_ts`, in run order;
"rep range" is the lowest to highest of all the runs' reps. The ratio is the
arm's mean over `2`'s mean. The junction and Tctl columns are the card's
junction and the CPU's Tctl at the start and the end of the cell's runs.

**Run 1, `1`, `2`, `4` and `auto`** (`~/infr-logs/remeasure/step2.sh`,
2026-12-07 11:24 to 14:41 +08:00, the `dgqa` part). Two rounds per cell, the
second in reverse arm order (Qwen3-1.7B: `1 2 auto` then `auto 2 1`; Qwen3-8B:
`1 2 4 auto` then `auto 4 2 1`; `4` is not run on Qwen3-1.7B, which has two
query heads per kv head and takes the `2` build for `4`).

| Cell                   | Arm    | t/s per run     |   mean |   vs 2 | rep range        | load at start | junction start → end (°C) | Tctl start → end (°C) |
| ---------------------- | ------ | --------------- | -----: | -----: | ---------------- | ------------- | ------------------------- | --------------------- |
| Qwen3-1.7B tg128 d0    | `1`    | 226.67 / 229.19 | 227.93 |  +0.0% | 226.10 to 229.43 | 0.54 to 0.85  | 48 to 49 → 60 to 64       | 57 to 59 → 58 to 59   |
| Qwen3-1.7B tg128 d0    | `2`    | 226.89 / 228.75 | 227.82 |      — | 225.52 to 229.10 | 0.64 to 0.72  | 49 → 62 to 63             | 58 → 58 to 59         |
| Qwen3-1.7B tg128 d0    | `auto` | 228.57 / 229.80 | 229.19 |  +0.6% | 227.16 to 230.20 | 0.77 to 0.78  | 48 to 49 → 63 to 64       | 58 → 58               |
| Qwen3-8B tg128 d0      | `1`    | 60.93 / 60.94   |  60.94 |  −0.0% | 60.89 to 61.00   | 0.38 to 0.57  | 48 to 49 → 71             | 56 to 57 → 57 to 58   |
| Qwen3-8B tg128 d0      | `2`    | 61.05 / 60.85   |  60.95 |      — | 60.82 to 61.25   | 0.28 to 1.03  | 49 → 71                   | 55 to 57 → 57 to 58   |
| Qwen3-8B tg128 d0      | `4`    | 60.67 / 60.57   |  60.62 |  −0.5% | 60.49 to 60.92   | 0.34 to 0.34  | 49 → 71                   | 56 to 59 → 57 to 58   |
| Qwen3-8B tg128 d0      | `auto` | 61.36 / 61.02   |  61.19 |  +0.4% | 60.97 to 61.41   | 0.17 to 0.21  | 48 to 49 → 71             | 56 to 58 → 57 to 58   |
| Qwen3-1.7B tg64 d4096  | `1`    | 169.25 / 168.70 | 168.97 |  −0.8% | 168.60 to 169.34 | 0.11 to 0.54  | 49 → 67                   | 56 → 56 to 57         |
| Qwen3-1.7B tg64 d4096  | `2`    | 170.56 / 170.24 | 170.40 |      — | 170.11 to 170.59 | 0.15 to 0.39  | 49 → 67                   | 55 → 56               |
| Qwen3-1.7B tg64 d4096  | `auto` | 169.32 / 167.88 | 168.60 |  −1.1% | 167.01 to 169.39 | 0.20 to 0.28  | 49 → 67                   | 55 → 56               |
| Qwen3-8B tg64 d4096    | `1`    | 53.90 / 53.91   |  53.91 |  +1.2% | 53.82 to 53.95   | 0.22 to 0.64  | 49 → 75                   | 55 to 56 → 56 to 57   |
| Qwen3-8B tg64 d4096    | `2`    | 53.28 / 53.29   |  53.28 |      — | 53.25 to 53.32   | 0.10 to 0.15  | 49 → 75                   | 55 → 56 to 57         |
| Qwen3-8B tg64 d4096    | `4`    | 52.78 / 52.64   |  52.71 |  −1.1% | 52.53 to 52.80   | 0.05 to 0.26  | 49 to 50 → 75             | 55 → 57               |
| Qwen3-8B tg64 d4096    | `auto` | 53.85 / 53.90   |  53.88 |  +1.1% | 53.78 to 53.99   | 0.08 to 0.18  | 49 → 75                   | 55 → 57               |
| Qwen3-1.7B tg64 d16384 | `1`    | 93.45 / 94.04   |  93.75 |  −0.8% | 93.01 to 94.56   | 0.33 to 0.36  | 49 → 75                   | 55 to 56 → 56 to 57   |
| Qwen3-1.7B tg64 d16384 | `2`    | 94.32 / 94.63   |  94.47 |      — | 94.15 to 95.04   | 0.07 to 0.17  | 49 → 75                   | 55 → 56 to 57         |
| Qwen3-1.7B tg64 d16384 | `auto` | 94.59 / 94.62   |  94.61 |  +0.1% | 94.39 to 94.88   | 0.14 to 0.31  | 49 → 75                   | 55 to 56 → 56 to 57   |
| Qwen3-8B tg64 d16384   | `1`    | 40.65 / 40.62   |  40.63 |  +4.1% | 40.59 to 40.68   | 0.14 to 0.17  | 49 → 83                   | 55 to 56 → 57 to 58   |
| Qwen3-8B tg64 d16384   | `2`    | 39.03 / 39.07   |  39.05 |      — | 39.02 to 39.10   | 0.09 to 0.77  | 49 → 83                   | 56 → 58               |
| Qwen3-8B tg64 d16384   | `4`    | 38.09 / 38.10   |  38.09 |  −2.4% | 38.05 to 38.15   | 0.05 to 0.35  | 49 → 83                   | 56 → 58               |
| Qwen3-8B tg64 d16384   | `auto` | 39.08 / 39.08   |  39.08 |  +0.1% | 39.07 to 39.09   | 0.10 to 0.34  | 49 → 83                   | 56 → 58               |
| Qwen3-1.7B tg64 d32768 | `1`    | 58.09 / 58.05   |  58.07 |  +1.9% | 57.98 to 58.16   | 0.09 to 0.11  | 49 to 50 → 81             | 56 → 57 to 58         |
| Qwen3-1.7B tg64 d32768 | `2`    | 56.98 / 56.94   |  56.96 |      — | 56.85 to 57.12   | 0.10 to 0.25  | 49 → 81                   | 56 → 57               |
| Qwen3-1.7B tg64 d32768 | `auto` | 56.99 / 57.00   |  57.00 |  +0.1% | 56.90 to 57.13   | 0.08 to 0.29  | 49 → 81                   | 56 → 57               |
| Qwen3-8B tg64 d32768   | `1`    | 20.95 / 20.96   |  20.95 | −20.5% | 20.94 to 20.97   | 0.09 to 0.26  | 49 → 85                   | 56 → 59               |
| Qwen3-8B tg64 d32768   | `2`    | 26.37 / 26.36   |  26.37 |      — | 26.36 to 26.39   | 0.25 to 0.37  | 49 → 86                   | 56 to 57 → 59         |
| Qwen3-8B tg64 d32768   | `4`    | 27.08 / 27.07   |  27.07 |  +2.7% | 27.07 to 27.09   | 0.04 to 0.11  | 49 to 50 → 86             | 56 → 59               |
| Qwen3-8B tg64 d32768   | `auto` | 27.07 / 27.08   |  27.07 |  +2.7% | 27.05 to 27.10   | 0.11 to 0.13  | 49 → 86                   | 56 → 59               |

**Run 2, `2`, `auto` and `2@0;4@4`** (`~/infr-logs/remeasure/dgqa2.sh`,
2026-12-07 14:54 to 16:09 +08:00). Three rounds per cell, in the orders
`2 auto 2@0;4@4`, `2@0;4@4 auto 2` and `auto 2@0;4@4 2`. The script's start line
reads load 17.70, taken before `agent-lock perf` had drained the other jobs;
every run line carries its own load, read after the script waited for it to fall
below 1.0.

| Cell                   | Arm       | t/s per run              |   mean |  vs 2 | rep range        | load at start | junction start → end (°C) | Tctl start → end (°C) |
| ---------------------- | --------- | ------------------------ | -----: | ----: | ---------------- | ------------- | ------------------------- | --------------------- |
| Qwen3-1.7B tg128 d0    | `2`       | 227.27 / 225.09 / 228.11 | 226.82 |     — | 224.78 to 228.33 | 0.34 to 0.99  | 48 to 49 → 61 to 65       | 56 → 57 to 58         |
| Qwen3-1.7B tg128 d0    | `auto`    | 228.58 / 229.36 / 227.92 | 228.62 | +0.8% | 226.52 to 230.05 | 0.35 to 0.84  | 49 → 62 to 64             | 56 → 57 to 58         |
| Qwen3-1.7B tg128 d0    | `2@0;4@4` | 227.48 / 228.63 / 227.14 | 227.75 | +0.4% | 225.02 to 229.07 | 0.27 to 0.87  | 49 → 63 to 64             | 56 to 57 → 57 to 58   |
| Qwen3-8B tg128 d0      | `2`       | 60.88 / 60.89 / 60.75    |  60.84 |     — | 60.72 to 60.93   | 0.13 to 0.95  | 48 to 50 → 70 to 72       | 56 → 57               |
| Qwen3-8B tg128 d0      | `auto`    | 61.27 / 60.92 / 60.87    |  61.02 | +0.3% | 60.82 to 61.37   | 0.22 to 0.62  | 49 to 50 → 71 to 72       | 56 → 57               |
| Qwen3-8B tg128 d0      | `2@0;4@4` | 60.78 / 60.76 / 60.88    |  60.81 | −0.1% | 60.70 to 60.97   | 0.24 to 0.46  | 49 → 71 to 72             | 56 → 57               |
| Qwen3-1.7B tg64 d4096  | `2`       | 170.45 / 170.58 / 170.39 | 170.47 |     — | 170.15 to 170.65 | 0.06 to 0.17  | 49 → 67                   | 55 to 56 → 57         |
| Qwen3-1.7B tg64 d4096  | `auto`    | 168.76 / 169.29 / 169.05 | 169.03 | −0.8% | 168.63 to 169.35 | 0.04 to 0.23  | 49 → 67                   | 55 to 56 → 57         |
| Qwen3-1.7B tg64 d4096  | `2@0;4@4` | 170.46 / 169.15 / 170.54 | 170.05 | −0.2% | 168.34 to 170.55 | 0.11 to 0.23  | 49 → 66 to 67             | 55 to 56 → 57         |
| Qwen3-8B tg64 d4096    | `2`       | 53.32 / 53.22 / 53.27    |  53.27 |     — | 53.16 to 53.32   | 0.07 to 0.13  | 49 → 75                   | 55 to 56 → 57         |
| Qwen3-8B tg64 d4096    | `auto`    | 53.88 / 53.86 / 53.82    |  53.85 | +1.1% | 53.73 to 53.96   | 0.04 to 0.21  | 49 → 75 to 76             | 55 to 56 → 57         |
| Qwen3-8B tg64 d4096    | `2@0;4@4` | 53.30 / 53.25 / 53.23    |  53.26 | −0.0% | 53.19 to 53.32   | 0.13 to 0.29  | 49 → 75 to 76             | 55 to 56 → 57         |
| Qwen3-1.7B tg64 d16384 | `2`       | 94.51 / 96.43 / 94.72    |  95.22 |     — | 94.23 to 96.53   | 0.11 to 0.33  | 49 → 75                   | 56 → 57               |
| Qwen3-1.7B tg64 d16384 | `auto`    | 96.05 / 95.34 / 95.72    |  95.70 | +0.5% | 94.57 to 96.79   | 0.06 to 0.14  | 49 → 75                   | 55 → 57               |
| Qwen3-1.7B tg64 d16384 | `2@0;4@4` | 94.42 / 94.66 / 95.06    |  94.71 | −0.5% | 94.15 to 96.83   | 0.05 to 0.13  | 49 → 75                   | 56 → 57               |
| Qwen3-8B tg64 d16384   | `2`       | 39.04 / 39.05 / 39.07    |  39.05 |     — | 39.02 to 39.09   | 0.06 to 0.15  | 49 → 83                   | 55 to 56 → 57 to 58   |
| Qwen3-8B tg64 d16384   | `auto`    | 39.06 / 39.06 / 39.07    |  39.06 | +0.0% | 39.03 to 39.12   | 0.07 to 0.20  | 49 to 50 → 83             | 56 → 57 to 58         |
| Qwen3-8B tg64 d16384   | `2@0;4@4` | 39.04 / 39.05 / 39.09    |  39.06 | +0.0% | 39.02 to 39.10   | 0.15 to 0.37  | 49 to 50 → 83             | 55 to 56 → 57 to 58   |
| Qwen3-1.7B tg64 d32768 | `2`       | 56.90 / 56.90 / 56.86    |  56.89 |     — | 56.75 to 56.97   | 0.03 to 0.14  | 49 → 81                   | 55 to 56 → 57         |
| Qwen3-1.7B tg64 d32768 | `auto`    | 56.86 / 56.98 / 56.89    |  56.91 | +0.0% | 56.80 to 57.13   | 0.15 to 0.23  | 49 to 50 → 81             | 55 → 57               |
| Qwen3-1.7B tg64 d32768 | `2@0;4@4` | 56.89 / 56.94 / 56.83    |  56.89 | +0.0% | 56.73 to 56.96   | 0.07 to 0.20  | 49 → 81                   | 55 → 57               |
| Qwen3-8B tg64 d32768   | `2`       | 26.36 / 26.38 / 26.37    |  26.37 |     — | 26.35 to 26.40   | 0.19 to 0.32  | 49 to 50 → 85             | 55 to 56 → 58         |
| Qwen3-8B tg64 d32768   | `auto`    | 27.07 / 27.09 / 27.09    |  27.08 | +2.7% | 27.05 to 27.10   | 0.08 to 0.12  | 49 → 85                   | 55 to 56 → 58         |
| Qwen3-8B tg64 d32768   | `2@0;4@4` | 27.08 / 27.11 / 27.09    |  27.09 | +2.7% | 27.07 to 27.14   | 0.04 to 0.26  | 49 → 85                   | 55 to 56 → 58         |

What the two runs say:

- **Qwen3-8B tg64 d32768 is the one clear win.** `2` 26.37 t/s (reps 26.35 to
  26.40) against `2@0;4@4` 27.09 (27.07 to 27.14), +2.7%, ranges not
  overlapping; `4` in run 1 gave 27.07 (+2.7%) and `1` gave 20.95 (−20.5%). The
  other `2@0;4@4` cells are inside their spread of `2`: Qwen3-8B tg128 d0 −0.1%,
  d4096 0.0%, d16384 0.0%; Qwen3-1.7B tg128 d0 +0.4%, d4096 −0.2%, d16384 −0.5%,
  d32768 0.0%.
- **The ladder is `2` until 4 caches, then `4`.** The steps are in units of
  `device.llc_bytes` (32 MiB here, row `radv-rx9060xt-llc`) against the layer's
  K and V bytes, so `4@4` starts at 128 MiB, which Qwen3-8B's 134 MB layer (8 kv
  heads x 128 x 32768 x 2 x 2 bytes) reaches at d32768 and its 67 MB layer at
  d16384 does not. A profile with `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1`
  (`infr bench <Qwen3-8B> --dev Vulkan0 -p 0 -n 8 -d D -r 1`, one run each, in
  `dgqa2.sh`) shows the ladder running `attn_decode_g2_dynac` at d16384 and
  `attn_decode_g4_dynac` at d32768. On Qwen3-1.7B, whose two query heads per kv
  head clamp every step to `2`, it runs what `2` runs:
  `INFR_PROF_OPS=1 INFR_SEAM_NO_REPLAY=1 ... -p 0 -n 16 -d D -r 1` (`probe3.sh`,
  11:18 to 11:23) put `1` on `attn_decode_dynac` and `2` and `4` on
  `attn_decode_g2_dynac` at d4096 and d16384; on Qwen3-8B it put `1` on
  `attn_decode_dynac`, `2` on `attn_decode_g2_dynac` and `4` on
  `attn_decode_g4_dynac` at both depths.
- **`auto` was rejected.** It matches the ladder at Qwen3-8B d32768 (27.08 t/s,
  +2.7%), but it takes the one-head build at d4096 (`attn_decode_dynac` in both
  models' probes) and loses Qwen3-1.7B tg64 d4096 past the spread: 170.47 →
  169.03 (−0.8%) in run 2, 170.40 → 168.60 (−1.1%) in run 1, with ranges that do
  not overlap in run 2 (168.63 to 169.35 against 170.15 to 170.65).
- **`1` beat `2` at Qwen3-8B d16384 in run 1** (40.63 against 39.05, +4.1%,
  ranges 40.59 to 40.68 and 39.02 to 39.10) and by 1.2% at d4096 (53.91 against
  53.28), and lost 20.5% at d32768. The ladder keeps `2` there. A ladder with a
  `1` step below `2` was not measured (`docs/backlog.md`,
  B-RX9060XT-GQA-LADDER-OTHER-RDNA4).

Accuracy of `2@0;4@4`, at `b183f3de` on Vulkan0, under `agent-lock job`, with
the reference cache on (`INFR_TOL_REFCACHE=on`), from `~/infr-logs/dgqa-acc/`:

- `attn_decode_gqa_heads_are_bit_identical` passed
  (`INFR_DEV=Vulkan0 cargo test --release -p infr-vulkan --test attn_decode_parity attn_decode_gqa_heads_are_bit_identical -- --ignored`):
  `attn_decode_g2` and `attn_decode_g4` equal `attn_decode` on raw f32 bits, on
  the 10 shapes the table held then, through the static and the replay call
  paths. That run predates the Qwen3-8B shape below.
- The amended test, with Qwen3-8B's decode shape at depth added (kv 32768, 32
  heads over 8 kv heads, head dim 128, chunk 512):
  `attn_decode_gqa_heads_are_bit_identical` passed on 2026-12-07 on Vulkan0 and
  on Vulkan1 (the Ryzen 5 7600 iGPU), release build of `e08c6040` plus this
  change, `INFR_DEV=Vulkan0` (then `Vulkan1`)
  `cargo test --release -p infr-vulkan --test attn_decode_parity -- --ignored --nocapture`.
  Both runs printed
  `attn_decode_g2/_g4 == attn_decode bit-for-bit across 11 shapes x 2 call paths`
  and
  `test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 1 filtered out`
  (0.91 s and 1.09 s). The test also runs that shape alone on its own backend
  with `decode_gqa_heads=4` and asserts `attn_decode_g4` and
  `attn_decode_g4_dynac` were built, so the shape itself dispatched them; with
  the setting changed to `2` that assertion fails.
- `gpu_seam_tolerance` with `INFR_TUNE=attn_split.decode_gqa_heads=2@0;4@4`
  (`cargo nextest run -p infr-llama --release --test gpu_tolerance --run-ignored all --test-threads 1 --no-capture -E 'test(gpu_seam_tolerance)'`):
  `Summary [330.235s] 22/23 tests run: 21 passed (2 slow), 1 failed, 25 skipped`.
  The one failure, `gpu_seam_tolerance_synthetic_f32`, is not this row's: it
  fails the same way on the RX 7900 XTX with the reference cache verifying, and
  was bisected to `0dd0ad6a`'s KV row alignment. The same test with
  `attn_split.decode_gqa_heads=4` gave
  `22/23 tests run: 21 passed (6 slow), 1 failed, 25 skipped`, the same failure.

One card. The ladder is in units of `device.llc_bytes`, so it may carry to other
RDNA4 cards under RADV (the 9070 class); that is unmeasured and the row matches
`device_id = "0x7590"` only (`docs/backlog.md`,
B-RX9060XT-GQA-LADDER-OTHER-RDNA4).

### Three RDNA4 RADV tuning rows re-measured on Mesa 26.3.1 (2026-12-07)

The rows `radv-rdna4-flash-sg-rows`, `radv-rdna4-flash-bm32` and
`radv-rdna4-q4k-decode-float` were measured on Mesa 25.3.5; after the driver
update each was A/B'd again. All three hold: no parameter, default or match
changed, and the rows' `source` now cites this run.

Setup, all three: release build of `main` at `7fca4085` (built from a checkout
with no `crates/` diff), Vulkan0, Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, under
`agent-lock perf`, 2026-12-07 10:15 to 11:10 (+08:00). Models
`unsloth/Qwen3-1.7B-GGUF`, `unsloth/Qwen3-8B-GGUF` and
`unsloth/Llama-3.2-1B-Instruct-GGUF`, all `Q4_K_M`. Each arm is set by
`INFR_TUNE`, on the default `llama-bench` workload:

```sh
INFR_TUNE=<arm> infr --config <empty file> bench <model> <cell> --dev Vulkan0 --json
```

Before every run the script waited until the 1-minute load read below 1.0, VRAM
in use below 1 GiB and the junction below 50 °C. Each figure below is one run's
mean over its reps (`avg_ts`), in run order; a cell's mean is over its runs.

**`attn_flash.sg_rows`** (`radv-rdna4-flash-sg-rows`, `false` =
`attn_flash_warp_bm32`, `true` = `attn_flash_sg`). `-p 512 -n 0 -d D -r 3`,
three rounds ordered false,true / true,false / false,true. Load 0.07 to 0.98 and
junction 47 to 49 °C at the starts; 49 to 89 °C at the ends (82 to 89 °C after
the d32768 runs).

| Model      | Depth | `false` t/s, per run        | mean    | `true` t/s, per run         | mean    | true/false |
| ---------- | ----- | --------------------------- | ------- | --------------------------- | ------- | ---------- |
| Qwen3-1.7B | 0     | 8415.36 / 7219.53 / 7204.54 | 7613.14 | 7402.54 / 7383.45 / 7379.17 | 7388.39 | −3.0%      |
| Qwen3-1.7B | 8192  | 4622.09 / 4611.99 / 4607.96 | 4614.01 | 6538.99 / 6530.11 / 6533.61 | 6534.24 | +41.6%     |
| Qwen3-1.7B | 32768 | 1861.81 / 1860.45 / 1860.02 | 1860.76 | 3297.12 / 3297.26 / 3299.10 | 3297.83 | +77.2%     |
| Qwen3-8B   | 0     | 1997.31 / 1996.28 / 1999.14 | 1997.58 | 2025.03 / 2022.51 / 2023.87 | 2023.80 | +1.3%      |
| Qwen3-8B   | 8192  | 1244.11 / 1243.80 / 1244.00 | 1243.97 | 1601.89 / 1601.93 / 1599.77 | 1601.20 | +28.7%     |
| Qwen3-8B   | 32768 | 616.70 / 616.78 / 616.75    | 616.74  | 997.36 / 997.36 / 996.67    | 997.13  | +61.7%     |

The Qwen3-1.7B d0 cell's first `false` run, the session's first run, is
unexplained: it ran faster than every later run of the cell (even its slowest
rep, 8044.90, beats them), its reps rising within the run (8044.90, 8439.73,
8761.46). sclk read after each of that cell's six runs was 1201 to 1418 MHz, and
the 1-minute load read 0.98 at each of their starts. Without that run `false`
averages 7212.035 (7219.53, 7204.54) and true/false is +2.4%. The row's case
rests on depth, where every round agrees. At Qwen3-8B d32768 the JSON's
`submit_cap` reads 121 on the `false` runs and 191 on the `true` runs (0 on
every other run of the session).

**`attn_flash.force_bm32`** (`radv-rdna4-flash-bm32`, `false` = the 64-row
`attn_flash_warp`, `true` = `attn_flash_warp_bm32`). Qwen3-1.7B,
`-p 512 -n 0 -d D -r 2`, three alternated pairs (false,true / true,false /
false,true). Both arms set `attn_flash.sg_rows=false`: with it on, this card's
default through the row above, the hd-128 f16 prefill takes `attn_flash_sg`
whatever tile is picked, and the tile `force_bm32` chooses is never dispatched.
Load 0.06 to 0.25 and junction 49 °C at every start; 73 °C at the end of the
d8192 runs, 86 to 88 °C at d32768.

| Depth | `false` t/s, per run        | mean    | `true` t/s, per run         | mean    | true/false |
| ----- | --------------------------- | ------- | --------------------------- | ------- | ---------- |
| 8192  | 4370.14 / 4377.89 / 4373.18 | 4373.74 | 4612.73 / 4604.92 / 4610.29 | 4609.31 | +5.4%      |
| 32768 | 1732.61 / 1729.62 / 1729.83 | 1730.69 | 1861.35 / 1860.68 / 1860.24 | 1860.76 | +7.5%      |

The `true` arm is the configuration the `sg_rows` A/B's `false` arm ran, and the
two agree (4609.31 against 4614.01 at d8192, 1860.76 against 1860.76 at d32768).

**`mmv_mw.decode_int8@q4_k`** (`radv-rdna4-q4k-decode-float`, `true` = int8 Q4_K
decode, `false` = float). `-p 0 -n 256 -d D -r 3`, order A B B A A B B A with A
= `true`. Load 0.05 to 0.58 and junction 49 to 50 °C at the starts; 61 to 72 °C
at the ends. sclk was read after each run, and 10 of the 32 readings are idle (0
to 36 MHz), so they do not compare the arms' clocks.

| Model        | Depth | `true` (int8) t/s, per run        | mean   | `false` (float) t/s, per run      | mean   | false/true |
| ------------ | ----- | --------------------------------- | ------ | --------------------------------- | ------ | ---------- |
| Qwen3-1.7B   | 0     | 219.93 / 222.35 / 222.43 / 222.39 | 221.78 | 226.06 / 227.33 / 227.37 / 226.44 | 226.80 | +2.3%      |
| Qwen3-1.7B   | 4096  | 167.84 / 168.10 / 167.81 / 168.12 | 167.97 | 170.46 / 169.66 / 170.96 / 170.96 | 170.51 | +1.5%      |
| Llama-3.2-1B | 0     | 286.96 / 286.99 / 288.90 / 287.67 | 287.63 | 294.64 / 292.98 / 292.31 / 289.56 | 292.37 | +1.6%      |
| Llama-3.2-1B | 4096  | 202.35 / 202.56 / 202.20 / 202.39 | 202.38 | 205.34 / 203.57 / 205.47 / 204.99 | 204.84 | +1.2%      |

In every cell the slowest float run is faster than the fastest int8 run. The
margin is smaller than the row's first measurement (+2.4% to +5.0%, Mesa 25.3.5,
`main` at `5ac0d13f`), where both arms were slower; that comparison crosses both
the driver and the build (`5ac0d13f` against `7fca4085`), so the difference
cannot be put down to the driver alone.

No run here was profiled, so the kernels each arm took are inferred from the
setting, not confirmed. The Mesa 25.3.5 measurements are in `CHANGELOG.md`
(`radv-rdna4-flash-bm32` under 0.4.0, the other two under 0.5.0) and, for the
flash rows, [`../vulkan-long-context.md`](../vulkan-long-context.md). Raw
record: `~/infr-logs/remeasure/rows-results.txt` on this box, from
`~/infr-logs/remeasure/rows.sh`.

### Flash score-scale input on Bonsai-1.7B Q1_0 (2026-12-07)

A = `8915c110`, B = `47a42c3b` ("perf(vulkan)!: give flash prefill a score-scale
input"). Model `prism-ml/Bonsai-1.7B-gguf` `Bonsai-1.7B-Q1_0.gguf` (snapshot
`210a9e99`), Vulkan0, Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, under
`agent-lock perf`; VRAM settled below 1 GiB before each run. Command, the
default `llama-bench` workload at ubatch 1024:

```sh
infr bench <model> --dev Vulkan0 --ctx 33536 -r R --json -p 512 -n 0 -d D
```

Order A B B A A B at each depth. d16384 and d32768 ran with `-r 1`, 2026-12-07
09:41 to 09:47. d0 ran with `-r 3`, re-taken once the 1-minute load was under 1
(0.94 at the start, 0.86 throughout), 2026-12-07 09:54:50 to 09:54:56.

| Depth | A pp512 t/s (mean) | B pp512 t/s (mean) | B/A    |
| ----- | -----------------: | -----------------: | ------ |
| 0     |            3147.66 |            3264.60 | +3.7%  |
| 16384 |            1331.75 |            2402.06 | +80.4% |
| 32768 |             627.92 |            1914.89 | +205%  |

Raw t/s per run, in run order, with the 1-minute load read beside each:

- **d0** (`-r 3`; each run's mean, then its reps):
  - A 3093.74 (2920.33, 3175.87, 3185.03), load 0.86
  - B 3271.63 (3260.01, 3267.01, 3287.87), load 0.86
  - B 3272.39 (3259.29, 3278.69, 3279.20), load 0.86
  - A 3177.97 (3186.85, 3173.20, 3173.86), load 0.86
  - A 3171.28 (3170.50, 3165.22, 3178.12), load 0.86
  - B 3249.77 (3248.00, 3253.66, 3247.65), load 0.86
- **d16384** (`-r 1`): A 1335.40 (load 2.46), B 2406.19 (2.08), B 2402.92
  (1.69), A 1333.84 (1.21), A 1326.00 (1.09), B 2397.08 (0.91).
- **d32768** (`-r 1`): A 627.78 (load 0.41), B 1915.18 (0.27), B 1915.78 (0.29),
  A 627.18 (0.37), A 628.81 (0.40), B 1913.72 (0.24). The JSON's `submit_cap`
  reads 73 on A's three runs at this depth and 0 on B's (0 on every other run).

At d0, A's first rep of the sequence's first run read 2920.33; A's other eight
reps read 3165.22 to 3186.85. Without that rep A's mean is 3176.08, and B/A
+2.8%.

Checks run for that change on this card (tree `7772c0f1`, Mesa 26.3.1):

```sh
INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --lib flash -- --ignored --test-threads=1
INFR_DEV=Vulkan0 INFR_TOL_REFCACHE=on cargo nextest run --release -p infr-llama --test gpu_tolerance --run-ignored only -E 'test(=gpu_seam_tolerance_bonsai_q1_0)' --no-capture
```

- The flash tests: 11 passed, 1 failed.
  `attention_prefill_flash_takes_any_score_scale` passed. The failure was
  `attention_prefill_flash_gqa_fold_matches_cpu` at q=6 ("folded and unfolded
  outputs are bit-identical; the fold did not run"): both builds took 4 splits
  there, and `7fca4085` changed the test to check the fold by its dispatch.
- `gpu_seam_tolerance_bonsai_q1_0` passed (reference cache `on`, greedy check
  included). Worst over the Float configurations: KL 4.684168e-6 (mean
  4.719524e-7), logit deviation 4.560187e-4 (`gpu-ub32`, prompt 2, prefill). The
  `gpu` and `gpu-float-static` configurations' own worst: KL 2.686190e-6 (mean
  3.794613e-7), logit deviation 4.264863e-4 (prompt 2, prefill). On prompt 2 the
  top-1 token agrees 2 of 2 (first), 147 of 147 (prefill) and 25 of 25 (decode)
  above a 0.25-nat margin, in every configuration; the greedy check took the
  reference's token 116 of 116.

### Decode logits on device, `8915c110` against `abdda370` (2026-12-07)

A = `abdda370`, B = `8915c110` ("perf(llama): write the decode logits on
device"). Model `unsloth/Qwen3-0.6B-GGUF` `Qwen3-0.6B-Q4_K_M.gguf`, Vulkan0,
Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, under `agent-lock perf`, 2026-12-07
09:26:17 to 09:27:57; VRAM settled below 1 GiB before each run. Command, the
default `llama-bench` workload at ubatch 1024, one run of one rep per arm, order
A B B A A B per cell:

```sh
infr bench <model> --dev Vulkan0 --ctx 33536 -r 1 --json <cell>
```

| Cell                  | A t/s (mean) | B t/s (mean) | B/A   |
| --------------------- | -----------: | -----------: | ----- |
| `-p 512 -n 0 -d 0`    |     17294.79 |     17131.03 | −0.9% |
| `-p 0 -n 128 -d 0`    |       421.47 |       424.18 | +0.6% |
| `-p 0 -n 64 -d 16384` |       124.65 |       123.85 | −0.6% |
| `-p 0 -n 64 -d 32768` |        65.77 |        65.67 | −0.2% |

Raw t/s per run, in run order, with the 1-minute load:

- **pp512 d0:** A 17635.99, B 17110.35, B 17070.97, A 17022.94, A 17225.43, B
  17211.76; load 1.15 throughout.
- **tg128 d0:** A 386.05 (load 1.15), B 397.12 (1.22), B 411.82 (1.22), A 426.28
  (1.22), A 452.09 (1.22), B 463.59 (1.22). The six runs climb in run order for
  both builds, so this cell cannot call a difference.
- **tg64 d16384:** A 124.50 (load 1.12), B 124.10 (1.03), B 123.62 (1.03), A
  124.87 (0.95), A 124.58 (0.87), B 123.82 (0.87).
- **tg64 d32768:** A 65.75 (load 0.68), B 65.70 (0.65), B 65.67 (0.71), A 65.81
  (0.67), A 65.76 (0.59), B 65.64 (0.50).

### Float GEMMs: coopmat against the fma GEMM, `gemm.float_coopmat` (2026-12-12)

The row `radv-rdna4-float-coopmat-off` sets `gemm.float_coopmat = false` on this
card under RADV: F16 and BF16 prefill Linears take the fma GEMM
(`native_gemm_fma_f16`, `native_gemm_fma_bf16`) instead of the coopmat GEMMs,
whose accumulate floors every term toward minus infinity (a one-signed bias,
`B-RDNA4-COOPMAT-ACCUM`). It was the owner's choice of accuracy over speed.
Every figure here is from F16 models; BF16 takes the same route and is
unmeasured.

Setup: RX 9060 XT (RADV GFX1200, Mesa 26.3.1, kernel 7.3.7-arch1-1), `Vulkan0`,
release build of `c5ea4e31`, `--config` an empty file,
`INFR_TUNE=gemm.float_coopmat=true|false`, runs alternated ON OFF OFF ON,
`infr bench <model> -p P -n 0 [-d D] -r 3 (-r 2 at depth) --dev Vulkan0 --json`,
1-minute load 0.28 to 0.93 at the start, 2026-12-12. The two ERNIE ON runs at
pp512 and pp2048 spread widely, so those ratios are loose. One-row decode is
unchanged (it takes the GEMV path), but multi-row F16 Linears (such as an MTP
verify, `m` of 2 or more) take the fma GEMM too; for BF16, small `m` takes the
multi-row arm first. Decode throughput was not measured.

Prefill t/s per run, ON (coopmat, the old default) against OFF (fma, the row):

| Model, cell                        | ON (coopmat) t/s   | OFF (fma) t/s    | Mean ON  | Mean OFF | OFF / ON |
| ---------------------------------- | ------------------ | ---------------- | -------- | -------- | -------- |
| LFM3-1.7B-F16 pp512                | 2401.22, 2200.45   | 1520.39, 1522.39 | 2300.84  | 1521.39  | 0.661    |
| LFM3-1.7B-F16 pp2048               | 2346.78, 2344.69   | 1602.11, 1600.81 | 2345.74  | 1601.46  | 0.683    |
| LFM3-1.7B-F16 pp512@d16384         | 2326.55, 2322.58   | 1532.42, 1534.70 | 2324.57  | 1533.56  | 0.660    |
| ERNIE-4.5-0.3B-PT-F16 pp512        | 12841.42, 10658.61 | 6238.98, 6066.02 | 11750.01 | 6152.50  | 0.524    |
| ERNIE-4.5-0.3B-PT-F16 pp2048       | 13080.50, 16475.12 | 8595.00, 9219.51 | 14777.81 | 8907.26  | 0.603    |
| ERNIE-4.5-0.3B-PT-F16 pp512@d16384 | 7124.33, 7092.72   | 5388.13, 5373.61 | 7108.52  | 5380.87  | 0.757    |

Prefill falls by a quarter to a half on these F16 models.

Accuracy, GPU against the plain f32 reference, max KL over positions, config
`gpu` (the tolerance harness; `gpu-float-static` reads the same, `gpu-ub32`
differs only at prompt 2), ON then OFF per phase:

| Model, prompt            | First, ON | First, OFF | Prefill, ON | Prefill, OFF |
| ------------------------ | --------- | ---------- | ----------- | ------------ |
| LFM3-1.7B-F16 p0         | 1.3794e-4 | 3.8309e-7  | 2.8058e-5   | 3.4986e-7    |
| LFM3-1.7B-F16 p1         | 1.9099e-4 | 6.6130e-7  | 1.0537e-5   | 7.2119e-7    |
| LFM3-1.7B-F16 p2         | 5.3191e-5 | 1.2305e-7  | 2.5402e-5   | 1.6784e-6    |
| ERNIE-4.5-0.3B-PT-F16 p0 | 2.8803e-6 | 7.9442e-7  | 3.4242e-6   | 1.8385e-6    |
| ERNIE-4.5-0.3B-PT-F16 p1 | 1.2655e-5 | 1.0156e-6  | 1.8213e-5   | 4.6233e-6    |
| ERNIE-4.5-0.3B-PT-F16 p2 | 9.2532e-5 | 6.3805e-7  | 1.6033e-5   | 3.3368e-5    |

Five of six ERNIE-F16 cells and all six LFM3-F16 cells improve, by 14x to 432x
on LFM3-F16; ERNIE-F16 prompt 2 prefill worsens 2.1x. The Q4_K_M LFM3 and ERNIE
models' KL is equal to the digits shown (`gemm.float_coopmat` does not reroute
K-quant dtypes). Mitigation and flip-back criteria: `docs/backlog.md`
`B-LFM3-F16-COOPMAT-PREFILL-FIRST`.

### K-quant coopmat GEMMs with fresh accumulators, `gemm.coopmat_fresh_acc` (2026-12-13)

The row `radv-rdna4-coopmat-fresh-acc` sets `gemm.coopmat_fresh_acc = true` on
this card under RADV: each BK k-tile of a coopmat GEMM accumulates into zeroed
accumulators that are added into the running f32 ones, so the one-signed
accumulate bias (`B-RDNA4-COOPMAT-ACCUM`) no longer compounds over the whole K.
With `gemm.float_coopmat` off here (`radv-rdna4-float-coopmat-off`) it reaches
the K-quant GEMMs only (the `_fa` stems of `native_gemm_warp_q*k*`); F16 and
BF16 take the fma GEMM, which has no twin.

Setup: RX 9060 XT (RADV GFX1200, Mesa 26.3.1, kernel 7.3.7-arch1-1), `Vulkan0`,
release build of `fa312854`, `--config` an empty file, runs alternated A B C D D
C B A (`~/infr-logs/fa/speed.sh`, run as one `gatr perf` command; the
`~/infr-logs` paths here are on the linux-9060xt machine, not in the repo), A
the default tuning, C
`INFR_TUNE=gemm.float_coopmat=true,gemm.coopmat_fresh_acc=true`; K-quant dtypes
ignore `gemm.float_coopmat`, so C against A on them is this parameter alone.
`infr bench <model> -p P -n 0 [-d D] --json`, `-r 3` at d0 and `-r 2` at depth,
1-minute load at the start of every run at most 0.97, 2026-12-13.

Prefill t/s per run in run order, A against C:

| Model, cell                   | A t/s            | C t/s            | Mean A | Mean C | C / A   |
| ----------------------------- | ---------------- | ---------------- | ------ | ------ | ------- |
| LFM3-1.7B-Q4_K_M pp512        | 8703.76, 6841.75 | 6727.53, 8890.65 | 7772.8 | 7809.1 | 1.005 ‡ |
| LFM3-1.7B-Q4_K_M pp2048       | 8432.27, 9018.38 | 9337.13, 9335.01 | 8725.3 | 9336.1 | 1.070 † |
| LFM3-1.7B-Q4_K_M pp512@d16384 | 7249.84, 7275.09 | 7452.36, 7436.82 | 7262.5 | 7444.6 | 1.025   |
| LFM3-1.7B-Q4_K_M pp512@d32768 | 6307.30, 6283.05 | 6445.02, 6406.05 | 6295.2 | 6425.5 | 1.021   |
| Qwen3-1.7B-Q6_K pp512         | 6587.47, 5956.16 | 6211.87, 6969.83 | 6271.8 | 6590.9 | 1.051 ‡ |
| Qwen3-1.7B-Q6_K pp2048        | 6421.13, 6649.66 | 7053.05, 7053.52 | 6535.4 | 7053.3 | 1.079 † |
| Qwen3-1.7B-Q6_K pp512@d16384  | 4132.40, 4134.17 | 4262.61, 4271.54 | 4133.3 | 4267.1 | 1.032   |
| Qwen3-1.7B-Q6_K pp512@d32768  | 2951.77, 2946.64 | 3011.57, 3014.20 | 2949.2 | 3012.9 | 1.022   |

† A runs first in each cell (A B C D D C B A), so its first run carries the
warm-up (first reps 7396.04 and 5984.09 at pp2048); against the second A run
alone the ratios are 1.035 (9336.1 / 9018.38) and 1.061 (7053.3 / 6649.66).

‡ The pp512 runs spread widely (the A runs of LFM3-Q4 read 8703.76 and 6841.75,
those of Qwen3-Q6_K 6587.47 and 5956.16), so the shallow gain is not resolved.

Lead with the deep cells: their runs agree within 1% and read +2.1% to +3.2%.
The row costs no speed in any cell.

**Decode.** One-row K-quant decode takes the GEMV and is unaffected. Small-`m`
K-quant Linears take the multi-row GEMV bands first (`mrow_arm`, ahead of
`gemm_ok` in `adapter.rs`); only shapes that reach the coopmat GEMM take the
`_fa` twins. Only that routing order was read, not the tile choice per `m`, and
decode throughput was not measured.

**Accuracy**, all on this card, logs on the linux-9060xt machine, not in the
repo.

- S7 shadow gate at `fa312854`, 26 tests per arm, default tuning against
  `INFR_TUNE=gemm.coopmat_fresh_acc=true` standing in for the row
  (`~/infr-logs/s7/shadow-default.log`, `shadow-freshacc.log`). In both arms
  four failures were missing models (`bonsai2`, `bonsai2_pq2_0`,
  `bonsai2_ptq1_0`, `exl3_qwen3`, not in the HF cache then); the fifth was
  `gpu_seam_tolerance_qwen3_1_7b` in the default arm (the row miss below) and
  `gpu_seam_tolerance_lfm3` in the fresh-acc arm, which panicked on the three
  stale known-defect entries after lfm3-q4, so lfm3-f16 never ran there.
- The four models were then pulled and rerun in both arms
  (`shadow4-default.log`, `shadow4-freshacc.log`, `summary4.txt`): the three
  Bonsai2 tests pass in both, `exl3_qwen3` fails in both on
  `exl3-qwen3-gpu-ub32-tail-conflict`, an entry stale under the default tuning
  too and not this row's, and the shadow verdicts of the two arms are identical
  (45 `UNEXPECTED` in each, the same cells, from the Bonsai2 and ub32
  conflicted-ops cells; the Bonsai2 op-4 refusal, "the emulated GPU run filed no
  Linear at Prefill op 4", is not this card's: `docs/backlog.md`
  `B-MX550-BONSAI2-UB32-DECODE` records it for `gpu_seam_tolerance_bonsai2` from
  the MX550 (NVIDIA) run, a `GraphShape` / `gated_rmsnorm` mismatch (Vulkan
  emits `Op::GatedRmsNorm`, the CPU `Op::QkNorm` + `Op::GatedAct`); the ub32
  conflicted-ops cells are not shown to be device-independent here).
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
  `gpu_seam_tolerance_lfm3` and `gpu_seam_tolerance_qwen3_1_7b`,
  `~/infr-logs/s7/shadow-row.log`, `summary-row.txt`):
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

The open finding that stays is LFM3-F16 under float coopmat, not this row's:
`docs/backlog.md` `B-LFM3-F16-COOPMAT-PREFILL-FIRST`.

## Earlier point measurements

All on Mesa RADV 25.3.5.

### Figures kept in the long-context topic doc

These live in [`../vulkan-long-context.md`](../vulkan-long-context.md) (Mesa
25.3.5, 2026-12-01 unless the section says otherwise); this page points at them
rather than repeating them.

- **Prefill against llama.cpp at depth:** "RX 9060 XT" — prefill and decode at
  each depth, with the raw t/s.
- **ERNIE re-measured:** "ERNIE re-measured".
- **Decode attention:** "Where the time goes (RX 9060 XT)", item 3.
- **Flash split and tile:** "The split count and the tile".
- **Skipping the O rescale:** "Skipping the rescale when no row's max moved".

### Flash prefill per-op profile

Mesa RADV 25.3.5, `main` at `07f85355`, recorded 2026-11-30, Qwen3-1.7B Q4_K_M,
pp512 at d8192, Vulkan0, default config (the 64-row tile;
`prof_pp512_d8192.run1.log`); the bm32 figure is the A/B that landed the row
(release at `14549709`; between runs the junction read 63 to 85 °C at d8192,
below the card's 91 °C limit, which the d32768 runs reached).

| Metric                         | Value                                                    |
| ------------------------------ | -------------------------------------------------------- |
| pp512 @ d8192                  | 3444.8 t/s                                               |
| device total                   | 146.0 ms                                                 |
| flash                          | bm64 `attn_flash_warp` 3.3 ms × 28 (63.9%); bm32 2.97 ms |
| `native_gemm_warp_q4k_n128_ag` | 298.8 µs × 98                                            |
