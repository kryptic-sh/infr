# Intel Xe1 (RPL-U iGPU, Xe-LP, 11.48 GiB unified) — Mesa ANV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                              |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Intel Graphics (RPL-U), Xe-LP, PCI id `0xa721` (the closed plan 19; see [`intel-igpu-performance`](../../backlog/intel-igpu-performance.md)); EU count not recorded (the driver reports none, and the id ships in 80 and 96 EU parts)                                                                                                                                              |
| Device memory        | carve-out not recorded; device-local heap 11.48 GiB, shared with the host (`vulkaninfo`; `infr devices` reports 11.5 GiB device-local)                                                                                                                                                                                                                                             |
| Host                 | 13th Gen Intel Core i7-1355U; 15 GiB total memory (`free -g`); memory type, configured speed and channel count not recorded                                                                                                                                                                                                                                                        |
| Driver               | Mesa ANV 26.3.1 (`vulkaninfo` `driverInfo` `Mesa 26.3.1-arch1.3` on 2026-12-07; `INFR_DEV=Vulkan0`); an entry below that names no version did not record it                                                                                                                                                                                                                        |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 on 2026-12-07 (`uname -r`); the 2026-12-05 sweep ran on `7.3.6-arch1-2`                                                                                                                                                                                                                                                                           |
| Owner                | `office-infr`                                                                                                                                                                                                                                                                                                                                                                      |
| Last full sweep      | 2026-12-05 at `e723a3e3` (`tune:59ed822e`, `ubatch=256`), with rows marked in the table re-measured at `706a435c` and on 2026-12-07; llama.cpp `d8c5a344f` (`-DGGML_VULKAN=ON`, release), `llama-bench` flags not recorded; and Ternary-Bonsai-1.7B, -4B, -8B and -2.5-27B `Q2_0_g64` at `706a435c` (baseline `dcf4d07a`, `tune:301d1221`), 2026-12-05, against the same llama.cpp |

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

## Summary table

**2026-12-05 sweep** (`infr` release base at `e723a3e3`, `tune:59ed822e`,
`ubatch=256`, with the seven `Qwen3-1.7B` and `gemma-3-1b-it` `pp8`/`pp16` rows
marked `†` re-measured at `706a435c` after Slice 12 raised
`mmv_mrow.wide_out_f_max` and `mmv_mrow.m16_wide_out_f_max` to `65536` (two more
re-measured then, `gemma-3-1b-it` `pp8@8k` and `pp8@16k`, were measured again on
2026-12-07 and are marked `§`); `--config` empty file, f16 KV, under
`agent-lock perf`; **39 wins, 0 ties, 16 losses across all 55 measured
Qwen3/Gemma3 rows**, the `§` rows included, up from 35/0/20 at `e723a3e3`, with
all 6/6 shallow decode cells and all 5/5 depth decode cells at 8k–16k beating
`llama.cpp`; the other 46 rows remain from `e723a3e3` and were not re-run at
`706a435c`). **Shallow rows** (`pp512`, `tg128`, `tg64@d4096`, `pp4@d4096`) are
`infr compare --sweep --dev Vulkan0 -r 3`. **Depth rows** are
`infr compare --dev Vulkan0 --reps 1` at the contexts practical on this 15 W
iGPU: `8192` (`--turn 2048,256`) on all three models, plus `16384` on
`gemma-3-1b-it` (whose 5:1 sliding-window KV keeps attention cost near-constant
with depth) and `load@16k` (150.59 vs 102.75 t/s), `load@32k` (75.31 vs 52.82
t/s), and `tg256@16k` (8.88 vs 8.80 t/s) on `Qwen3-0.6B`. Larger Q4_K_M models
(`Qwen3-8B` and above) are omitted as too slow at depth on this 15 W part.

| Model         | Quant  | Shape               |  infr | llama.cpp |   diff |
| ------------- | ------ | ------------------- | ----: | --------: | -----: |
| Qwen3-0.6B    | Q4_K_M | pp512               |   930 |     1,135 |   -18% |
| Qwen3-0.6B    | Q4_K_M | tg128               |    43 |        40 |    +9% |
| Qwen3-0.6B    | Q4_K_M | tg64@d4096          |    22 |        21 |    +5% |
| Qwen3-0.6B    | Q4_K_M | pp4@d4096           |    45 |        70 |   -35% |
| Qwen3-0.6B    | Q4_K_M | pp2@d0              |    88 |        77 |   +14% |
| Qwen3-0.6B    | Q4_K_M | pp4@d0              |   156 |       139 |   +12% |
| Qwen3-0.6B    | Q4_K_M | pp8@d0              |   195 |       197 |    -1% |
| Qwen3-0.6B    | Q4_K_M | pp16@d0             |   376 |       243 |   +55% |
| Qwen3-0.6B    | Q4_K_M | load@8k             |   274 |       198 |   +38% |
| Qwen3-0.6B    | Q4_K_M | load@16k            |   151 |       103 |   +47% |
| Qwen3-0.6B    | Q4_K_M | load@32k            |    75 |        53 |   +43% |
| Qwen3-0.6B    | Q4_K_M | tg256@8k            |    15 |        14 |    +2% |
| Qwen3-0.6B    | Q4_K_M | tg256@16k           |     9 |         9 |    +1% |
| Qwen3-0.6B    | Q4_K_M | pp2@8k              |    16 |        27 |   -39% |
| Qwen3-0.6B    | Q4_K_M | pp4@8k              |    27 |        45 |   -41% |
| Qwen3-0.6B    | Q4_K_M | pp8@8k              |    43 |        57 |   -24% |
| Qwen3-0.6B    | Q4_K_M | pp16@8k             |    85 |        61 |   +39% |
| Qwen3-0.6B    | Q4_K_M | turn pg2048,256@8k  |    66 |        54 |   +23% |
| Qwen3-1.7B    | Q4_K_M | pp512               |   365 |       544 |   -33% |
| Qwen3-1.7B    | Q4_K_M | tg128               |    17 |        16 |    +4% |
| Qwen3-1.7B    | Q4_K_M | tg64@d4096          |    12 |        12 |    +3% |
| Qwen3-1.7B    | Q4_K_M | pp4@d4096           |    32 |        42 |   -24% |
| Qwen3-1.7B    | Q4_K_M | pp2@d0              |    41 |        31 |   +32% |
| Qwen3-1.7B    | Q4_K_M | pp4@d0              |    66 |        62 |    +8% |
| Qwen3-1.7B    | Q4_K_M | pp8@d0 †            |  91.4 |        84 |  +8.8% |
| Qwen3-1.7B    | Q4_K_M | pp16@d0 †           | 156.4 |       106 | +47.5% |
| Qwen3-1.7B    | Q4_K_M | load@8k             |   188 |       167 |   +12% |
| Qwen3-1.7B    | Q4_K_M | tg256@8k            |     9 |         9 |    +1% |
| Qwen3-1.7B    | Q4_K_M | pp2@8k              |    14 |        18 |   -25% |
| Qwen3-1.7B    | Q4_K_M | pp4@8k              |    22 |        33 |   -35% |
| Qwen3-1.7B    | Q4_K_M | pp8@8k †            |  35.7 |        41 | -12.9% |
| Qwen3-1.7B    | Q4_K_M | pp16@8k †           |  67.7 |        46 | +47.2% |
| Qwen3-1.7B    | Q4_K_M | turn pg2048,256@8k  |    48 |        42 |   +14% |
| gemma-3-1b-it | Q4_K_M | pp512               |   681 |       835 |   -19% |
| gemma-3-1b-it | Q4_K_M | tg128               |    21 |        20 |    +4% |
| gemma-3-1b-it | Q4_K_M | tg64@d4096          |    20 |        20 |    +3% |
| gemma-3-1b-it | Q4_K_M | pp4@d4096           |    72 |        66 |    +8% |
| gemma-3-1b-it | Q4_K_M | pp2@d0              |    57 |        39 |   +48% |
| gemma-3-1b-it | Q4_K_M | pp4@d0              |    87 |        73 |   +20% |
| gemma-3-1b-it | Q4_K_M | pp8@d0 †            | 139.4 |       109 | +27.9% |
| gemma-3-1b-it | Q4_K_M | pp16@d0 †           | 268.6 |       154 | +74.4% |
| gemma-3-1b-it | Q4_K_M | load@8k             |   572 |       561 |    +2% |
| gemma-3-1b-it | Q4_K_M | load@16k            |   465 |       499 |    -7% |
| gemma-3-1b-it | Q4_K_M | tg256@8k            |    20 |        19 |    +4% |
| gemma-3-1b-it | Q4_K_M | tg256@16k           |    19 |        19 |    +3% |
| gemma-3-1b-it | Q4_K_M | pp2@8k              |    45 |        34 |   +31% |
| gemma-3-1b-it | Q4_K_M | pp4@8k              |    65 |        61 |    +7% |
| gemma-3-1b-it | Q4_K_M | pp8@8k §            |  94.3 |        92 |  +2.5% |
| gemma-3-1b-it | Q4_K_M | pp16@8k †           | 135.7 |       124 |  +9.4% |
| gemma-3-1b-it | Q4_K_M | pp2@16k             |    39 |        33 |   +21% |
| gemma-3-1b-it | Q4_K_M | pp4@16k             |    52 |        59 |   -11% |
| gemma-3-1b-it | Q4_K_M | pp8@16k §           |  70.8 |        85 | -16.7% |
| gemma-3-1b-it | Q4_K_M | pp16@16k            |    92 |       111 |   -17% |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@8k  |   134 |       130 |    +3% |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@16k |   117 |       110 |    +6% |

`§` Re-measured on 2026-12-07 after Slice 14A; the runs are in
[2026-12-07: `attn_nc_fa.min_head_rows`](#2026-12-07-attn_nc_famin_head_rows).

`†` Re-measured at `706a435c` (`infr bench --dev Vulkan0`, cold `pp8`/`pp16`
`r=3`, depth `r=1`, f16 KV) after Slice 12 raised both `mmv_mrow.wide_out_f_max`
and `mmv_mrow.m16_wide_out_f_max` to `65536` (first through the
`intel-xe-lp-anv-integrated-mrow-wide-out-f` row, which `9c47268e` removed
before this re-measure when both ceilings became the `65536` defaults), against
the `e723a3e3` sweep's `llama.cpp` `d8c5a344f` numbers; the `e723a3e3` baseline
values were `Qwen3-1.7B` `pp8@d0` `57` (`-32%`), `pp16@d0` `112` (`+5%`),
`pp8@8k` `28` (`-32%`), `pp16@8k` `55` (`+19%`), and `gemma-3-1b-it` `pp8@d0`
`108` (`-1%`), `pp16@d0` `220` (`+43%`), `pp8@8k` `61` (`-34%`), `pp16@8k` `123`
(`-1%`), `pp8@16k` `46` (`-46%`). All unmarked rows are from `e723a3e3`.

Not recorded for the sweep: the spread between rounds.

## What the table says

The `Ternary-Bonsai` figures below read that model's latest full sweep,
[2026-12-05: Ternary-Bonsai `Q2_0` sweep](#2026-12-05-ternary-bonsai-q2_0-sweep-dcf4d07a--706a435c)
under "Dated sweeps and A/Bs", not the summary table.

- **Every Qwen3/Gemma3 decode cell, every whole turn, every 8k–32k Qwen3 context
  load, and now cold `pp8`/`pp16` on `Qwen3-1.7B` and `gemma-3-1b-it` plus
  `pp16@8k` across all three models beat `llama.cpp` (39W / 0T / 16L)**: all 6/6
  shallow decode cells (`tg128` +4% to +9%, `tg64@d4096` +3% to +5%) and all 5/5
  depth decode cells (`tg256@8k` +1% to +4%, `tg256@16k` +1% / +3%) win across
  `Qwen3-0.6B`, `Qwen3-1.7B`, and `gemma-3-1b-it`; whole turns win across all
  three models (`pg2048,256@8k` +23% / +14% / +3%, `gemma-3-1b-it` `@16k` +6%);
  `Qwen3-0.6B` leads `load@8k` (+38%), `load@16k` (+47%), and `load@32k` (+43%);
  `Qwen3-1.7B` leads `load@8k` (+12%); `gemma-3-1b-it` leads `load@8k` (+2%);
  and Slice 12 (`wide_out_f_max = m16_wide_out_f_max = 65536`) flipped three
  more cells into wins (`Qwen3-1.7B` `pp8@d0` `57 → 91.4` vs 84 t/s +8.8%,
  `gemma-3-1b-it` `pp8@d0` `108 → 139.4` vs 109 t/s +27.9%, `gemma-3-1b-it`
  `pp16@8k` `123 → 135.7` vs 124 t/s +9.4%), and Slice 14A's
  `attn_nc_fa.min_head_rows` flipped a fourth (`gemma-3-1b-it` `pp8@8k` 94.3 vs
  92 t/s, +2.5%), while Slice 12 also expanded `pp16@d0` (`Qwen3-1.7B` +47.5%,
  `gemma-3-1b-it` +74.4%) and `Qwen3-1.7B` `pp16@8k` (+47.2%).
- **Ternary-Bonsai `Q2_0_g64` decode and `pp8`/`pp16` gaps are closed and
  prefill jumped +77% to +86%**: Slices 11, 12, and 13 pushed `infr` ahead of
  `llama.cpp` on **every single re-measured Bonsai decode cell (5/5 across all
  four models)** — `1.7B` `tg128` `27 → 38.0` vs 35 t/s (+8.6%) and `tg64@d4096`
  `17 → 21.1` vs 20 t/s (+5.5%), `4B` `tg128` `14 → 16.8` vs 15 t/s (+12.0%),
  `8B` `tg128` `8 → 9.2` vs 8 t/s (+15.0%), and `2.5-27B` `tg32` `2.17 → 2.5` vs
  1.84 t/s (+35.9%) — as well as `1.7B` `load@8k` (`143 → 199.3` vs 161 t/s,
  +23.8%), `1.7B` `pp16@d0` (`93 → 172.7` vs 94 t/s, +83.7%), `1.7B` `pp16@8k`
  (`51 → 66.5` vs 44 t/s, +51.1%), and `2.5-27B` `pp512` (`14.43 → 26.5` vs
  25.92 t/s, +2.2%). Prefill single-pass `native_gemm_mmq_wide_q2_0_128x64_lo`
  closed most of the remaining prefill gap (`1.7B` `pp512` `227 → 402.2` vs 488
  t/s -17.6%, `4B` `89 → 162.8` vs 182 t/s -10.5%, `8B` `50 → 92.5` vs 109 t/s
  -15.1%, `2.5-27B` `pp128` `14.46 → 26.9` vs 28.38 t/s -5.2%), and Slice 12
  eliminated the `pp8` cliff (`1.7B` `pp8@d0` `47 → 99.2` t/s +111.1%, `pp8@8k`
  `26 → 35.6` t/s +36.9%; `4B` `pp8` `39.0`, `pp16` `71.9` t/s).
- **Remaining gaps**:
  - **Two-code `-DACT_LO` `pp512` tax (`gemm.mmq_lo = true` on `Q4_K_M`)**:
    shallow `pp512` trails -33% to -18% on `Q4_K_M` (`Qwen3-0.6B` 930 vs 1,135,
    `Qwen3-1.7B` 365 vs 544, `gemma-3-1b-it` 681 vs 835 t/s) because
    `gemm.mmq_lo = true` runs two int8 activation codes per prefill matmul to
    maintain `gemma-3` Intel ANV accuracy
    ([`gemma3-dp4a-int8-left`](../../backlog/gemma3-dp4a-int8-left.md)). `Q2_0`
    and `PQ2_0` now disable it via `intel-xe-lp-anv-integrated-mmq-lo-q2-off`
    (see the 2026-12-18 A/B below: `Bonsai-1.7B`/`4B`/`8B` `Q2_0_g64` and
    `Bonsai-2-2B` `PQ2_0` `pp512` `+41.6%` to `+50.5%`, `598.51` / `241.86` /
    `137.81` / `561.94` t/s).
  - **Short-turn `pp2`/`pp4@8k` (`attn_partial_mrows`) and residual
    `pp8@depth`**: `pp2`/`pp4` at depth still trail -49.1% to -24% on Qwen3 and
    Bonsai (`Qwen3-0.6B` `pp4@8k` 27 vs 45 t/s -41%, `Bonsai-1.7B` `pp4@8k` 22.4
    vs 44 t/s -49.1%), where lowering `attn_flash.min_rows` to `2` or `4` was
    verified slower than `attn_partial_mrows`; `pp8@depth` narrowed under Slice
    12 (`Qwen3-1.7B` `pp8@8k` `-32% → -12.9%`, `gemma-3-1b-it` `pp8@8k`
    `-34% → -24.5%`, `pp8@16k` `-46% → -40.5%`, `Bonsai-1.7B` `pp8@8k`
    `-51% → -31.5%`), and Slice 14A took `gemma-3-1b-it` further: `pp8@8k` to
    +2.5% (94.3 vs 92 t/s), a win, and `pp8@16k` to -16.7% (70.8 vs 85 t/s).

## Dated sweeps and A/Bs

### 2026-12-23: streamed K-quant decode on the fp32 GEMVs

- **Setup:** 2026-12-23, release builds of the refactor branch without and with
  "give streamed weights the fp32 GEMVs" (streamed `Q4_K` and `Q6_K` weights
  take `gemv.kq_warp` and `gemv.kq_fma`, as resident ones do; before, the int8
  GEMV), `cmp` verified distinct, `Vulkan0` (Intel RPL-U iGPU), Mesa ANV 26.3.1;
  unsloth `Qwen3-1.7B-Q4_K_M.gguf`, f16 KV, default `llama-bench` workload;
  `INFR_DEV=Vulkan0 INFR_CACHE=<cache> infr bench <model> -p 0 -n N -d D -r 3 --ctx 8192`;
  a `500m` cache evicts and re-uploads, `1g` holds every block; order
  `old new new old` per cell, 2 runs per arm, under `gatr perf`, 1-minute load
  `0.86` at the start of the sweep of both cards, `0.49` at the end; no
  llama.cpp involved.

| Model        | Quant  | Cache  | Cell         | old runs t/s | new runs t/s |
| ------------ | ------ | ------ | ------------ | ------------ | ------------ |
| `Qwen3-1.7B` | Q4_K_M | `500m` | `tg32@d0`    | 4.4 / 4.4    | 4.4 / 4.4    |
| `Qwen3-1.7B` | Q4_K_M | `1g`   | `tg128@d0`   | 12.1 / 12.1  | 12.1 / 12.1  |
| `Qwen3-1.7B` | Q4_K_M | `1g`   | `tg64@d4096` | 9.3 / 9.3    | 9.3 / 9.3    |

**Verdict:** no difference in any cell.

### 2026-12-21: `mmv_mrow.untiled_int8` `false` against `true`

- **Setup:** 2026-12-21, 04:21:35 to 06:22:00 +08:00 (both cards, `Vulkan0`
  first), release build of `intel/mrow-untiled-int8` (built from an unpushed
  pre-rebase commit whose tree differs from 4d7aa504 only in docs/backlog.md,
  the MX550 row (table.toml, its snapshot and test) and the wording of
  CHANGELOG.md, infr.example.toml, kernel-tuning.md and the families.rs rule
  string; both arms set the parameter explicitly), clean tree, `Vulkan0`
  (Intel(R) Graphics (RPL-U), Xe-LP integrated), Mesa `26.3.1` ANV (`vulkaninfo`
  driverInfo `Mesa 26.3.1-arch1.3`, package `vulkan-intel 1:26.3.1-3`), `i915`;
  unsloth `Qwen3.5-0.8B-Q4_K_M.gguf`, f16 KV, default `llama-bench` workload;
  `INFR_TUNE=mmv_mrow.untiled_int8=true|false infr --config /dev/null bench --dev Vulkan0 <model> -p P -n N -d D -r 3 --ctx 34816 --json`
  (`avg_ts`; the bench's own untimed warmup precedes the 3 reps); ABBA per cell
  (`true false false true`), 2 runs per arm, cells in table order, under
  `gatr perf`, 1-minute load `0.92` at start (5-minute `5.17`, 15-minute
  `13.40`), `0.01` to `0.92` per run (highest on the first Xe1 runs: `0.92`,
  `0.85`, `0.78`), `0.19` at end; no llama.cpp involved. Decode never takes the
  route, so `tg128` is the control.

| Model          | Quant  | Cell                 | `false` runs (mean) t/s  | `true` runs (mean) t/s   | `true/false` |
| -------------- | ------ | -------------------- | ------------------------ | ------------------------ | -----------: |
| `Qwen3.5-0.8B` | Q4_K_M | `pp33@d0`            | 323.83 / 323.81 (323.82) | 323.11 / 323.33 (323.22) |        0.998 |
| `Qwen3.5-0.8B` | Q4_K_M | `pp512@d0`           | 766.95 / 767.36 (767.15) | 777.62 / 777.63 (777.62) |        1.014 |
| `Qwen3.5-0.8B` | Q4_K_M | `pp2048@d0`          | 731.46 / 729.51 (730.49) | 737.41 / 736.97 (737.19) |        1.009 |
| `Qwen3.5-0.8B` | Q4_K_M | `tg128@d0` (control) | 30.80 / 30.70 (30.75)    | 30.77 / 30.02 (30.39)    |        0.988 |
| `Qwen3.5-0.8B` | Q4_K_M | `pp512@d16384`       | 310.99 / 310.72 (310.86) | 312.40 / 313.09 (312.75) |        1.006 |
| `Qwen3.5-0.8B` | Q4_K_M | `pp2048@d16384`      | 267.07 / 267.27 (267.17) | 268.60 / 268.54 (268.57) |        1.005 |
| `Qwen3.5-0.8B` | Q4_K_M | `pp512@d32768`       | 195.45 / 195.46 (195.45) | 196.23 / 196.42 (196.32) |        1.004 |
| `Qwen3.5-0.8B` | Q4_K_M | `pp2048@d32768`      | 186.52 / 186.56 (186.54) | 187.19 / 187.22 (187.20) |        1.004 |

**Verdict:** `true` wins 6/7 prefill cells (`+0.4%` to `+1.4%`, every depth) and
loses `pp33@d0` by `-0.2%`, with one low `true` `tg128` run (`30.02` against
about `30.7`); backs `intel-xe-lp-anv-integrated-mrow-untiled-int8`
([`docs/kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-18: `gemm.mmq_lo` per-dtype (`@q2_0`/`@pq2_0 = false`) on `pp512`

- **Setup:** 2026-12-18, release build of `main` `5d113811`, `Vulkan0` (Intel
  Xe1), Mesa ANV `26.3.1-arch1.3`, `i915`, `ubatch 256`, f16 KV, default
  `llama-bench` workload;
  `INFR_TUNE=gemm.mmq_lo=true|false infr bench <model> --dev Vulkan0 -p 512 -n 0 -r 3 --json`;
  ABBA (`true false false true`), 2 rounds per arm, `-r 3`, under `gatr perf`,
  1-minute load `0.41` to `0.68` (`Q2_0_g64` and `Q4_K_M`) and `0.14` to `0.10`
  (`Ternary-Bonsai-2-2B` `PQ2_0`). Tolerance on `Vulkan0`
  (`INFR_TOL_REFCACHE=on`): `gpu_seam_tolerance_bonsai2` (with
  `INFR_TUNE=gemm.mmq_lo=false`) and `gpu_seam_tolerance_bonsai2_pq2_0` (with
  `intel-xe-lp-anv-integrated-mmq-lo-q2-off` active by default) both PASS (`gpu`
  Int8 prompt 0 prefill KL max `1.2809e-4` / mean `4.0574e-5`, decode KL max
  `1.2244e-4` / mean `3.1330e-5`; prompt 2 180-tok prefill KL max `4.9926e-4` /
  mean `1.0107e-4`, decode KL max `2.0018e-3` / mean `1.0255e-4`, top-k cos min
  `0.999408`; `gpu-ub32` prompt 2 prefill KL max `1.1747e-3` / mean `1.2576e-4`,
  decode KL max `4.9080e-4` / mean `9.4309e-5`; greedy 74/74 `gpu`, 89/89
  `gpu-float`, 69/69 `gpu-kv-q8-float`); `gpu_seam_tolerance_qwen3` PASS;
  `gpu_seam_tolerance_gemma3` FAIL (`gpu`/`gpu-ub32` prompt 1 prefill KL max
  `6.1987e-1 > 5.2000e-1`, mean `7.3308e-2 > 2.7000e-2`, top-k cos
  `0.675951 < 0.710600`, decode mean `5.2849e-2 > 2.7000e-2`).

| Model                 | Quant    | Cell    | `true` runs (mean) t/s   | `false` runs (mean) t/s     | `false/true` |
| --------------------- | -------- | ------- | ------------------------ | --------------------------- | -----------: |
| `Ternary-Bonsai-1.7B` | Q2_0_g64 | `pp512` | 412.75 / 412.08 (412.42) | 598.87 / 598.15 (598.51)    |        1.451 |
| `Ternary-Bonsai-4B`   | Q2_0_g64 | `pp512` | 163.90 / 164.04 (163.97) | 242.24 / 241.48 (241.86)    |        1.475 |
| `Ternary-Bonsai-8B`   | Q2_0_g64 | `pp512` | 91.60 / 91.56 (91.58)    | 137.71 / 137.91 (137.81)    |        1.505 |
| `Ternary-Bonsai-2-2B` | PQ2_0    | `pp512` | 396.89 / 396.94 (396.92) | 561.88 / 561.99 (561.94)    |        1.416 |
| `Qwen3-0.6B`          | Q4_K_M   | `pp512` | 985.53 / 989.90 (987.72) | 1389.81 / 1388.00 (1388.91) |        1.406 |
| `Qwen3-1.7B`          | Q4_K_M   | `pp512` | 373.67 / 373.36 (373.52) | 556.63 / 555.87 (556.25)    |        1.489 |

**Verdict:** Single-code `Q2_0`/`PQ2_0` wins 4/4 Bonsai cells by `+41.6%` to
`+50.5%` and passes both `gpu_seam_tolerance_bonsai2` and
`gpu_seam_tolerance_bonsai2_pq2_0`, while `Q4_K_M` stays on `gemm.mmq_lo = true`
(despite `+40.6%` / `+48.9%` on `Qwen3-0.6B`/`1.7B`) because
`gpu_seam_tolerance_gemma3` fails single-code; backs
`intel-xe-lp-anv-integrated-mmq-lo-q2-off`
([`docs/kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-17: `attn_mrows.min_rows` 4 against 2

- **Setup:** 2026-12-17, release build of `main` `c9cab89e` (with
  `intel-xe-lp-anv-integrated-mrows-sg16`, `attn_mrows.subgroup = 16`,
  `attn_split.rows_x = false`), `Vulkan0` (Intel Xe1), Mesa ANV
  `26.3.1-arch1.3`, `i915`;
  `INFR_TUNE=attn_mrows.min_rows=4|2 infr bench <model> --dev Vulkan0 -p 2 -n 0 -d D -r 3 --json`
  (`Qwen3-0.6B` `Q4_K_M`, `Ternary-Bonsai-1.7B` `Q2_0_g64`, f16 KV); ABBA
  (`4 2 2 4`), 2 rounds per arm, `-r 3`, under `gatr perf`, 1-minute load `0.16`
  to `0.02`. Accuracy on `Vulkan0` with `INFR_TUNE=attn_mrows.min_rows=2`: 7/7
  `attn_mrows` GPU tests PASS
  (`attn_partial_mrows_sg16_small_rows_deep_matches_host_reference`,
  `attn_mrows_matches_its_emulation`), `gpu_deep_tolerance_qwen3`
  (`INFR_TOL_DEPTH=4096 INFR_TOL_DEEP_EMULATE=1 INFR_TOL_REFCACHE=on`) PASS
  (`gpu` prefill `kl_max=1.4486e-5`, decode `8.3529e-6`; `gpu-float-ub32`
  prefill `2.5155e-5` inside bound `5.0112e-5` / floor `6.2956e-5`, decode
  `1.1894e-5`; `gpu-kv-q8-float` prefill `1.3495e-2`, decode `4.5056e-3`;
  `gpu-float` pre-existing shadow FAIL `7.6298e-5`).

| Model                 | Quant    | Cell        | `4` runs (mean) t/s    | `2` runs (mean) t/s   | `2/4` |
| --------------------- | -------- | ----------- | ---------------------- | --------------------- | ----: |
| `Qwen3-0.6B`          | Q4_K_M   | `pp2@d2048` | 44.90 / 44.49 (44.70)  | 55.93 / 55.67 (55.80) | 1.248 |
| `Qwen3-0.6B`          | Q4_K_M   | `pp2@d8192` | 15.96 / 15.92 (15.94)  | 24.44 / 24.42 (24.43) | 1.533 |
| `Ternary-Bonsai-1.7B` | Q2_0_g64 | `pp2@d8192` | 14.20 / 12.17 (13.18)¹ | 20.66 / 20.60 (20.63) | 1.565 |

¹ Round-2 `min_rows=4` rep 2 dipped to `11.11` t/s; against round-1 `14.20` t/s,
`20.63` t/s is `1.453` (`+45.3%`).

**Verdict:** `min_rows = 2` wins 3/3 cells by `+24.8%` to `+56.5%` over `4`;
backs lowering `attn_mrows.min_rows` from `4` to `2` in
`intel-xe-lp-anv-integrated-attn-depth-short`
([`docs/kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-17: `attn_split.rows_x=true` against `attn_mrows.min_rows=2`

- **Setup:** 2026-12-17, release build of `main` `c9cab89e` (with
  `attn_mrows.subgroup = 16`), `Vulkan0` (Intel Xe1), Mesa ANV `26.3.1-arch1.3`,
  `i915`; `INFR_TUNE=attn_mrows.min_rows=4,attn_split.rows_x=true` against
  `INFR_TUNE=attn_mrows.min_rows=2,attn_split.rows_x=false`,
  `infr bench <model> --dev Vulkan0 -p 2 -n 0 -d D -r 3 --json` (`Qwen3-0.6B`
  `Q4_K_M`, `Ternary-Bonsai-1.7B` `Q2_0_g64`, f16 KV); ABBA
  (`rows_x mrows2 mrows2 rows_x`), 2 rounds per arm, `-r 3`, under `gatr perf`,
  1-minute load `0.22` to `0.23`.

| Model                 | Quant    | Cell         | `min_rows=4, rows_x=true` (mean) t/s | `min_rows=2, rows_x=false` (mean) t/s | `mrows2/rows_x` |
| --------------------- | -------- | ------------ | ------------------------------------ | ------------------------------------- | --------------: |
| `Qwen3-0.6B`          | Q4_K_M   | `pp2@d8192`  | 18.73 / 18.63 (18.68)                | 25.44 / 25.33 (25.38)                 |           1.359 |
| `Qwen3-0.6B`          | Q4_K_M   | `pp2@d16384` | 10.47 / 10.37 (10.42)                | 14.20 / 14.35 (14.27)                 |           1.370 |
| `Ternary-Bonsai-1.7B` | Q2_0_g64 | `pp2@d8192`  | 16.08 / 16.18 (16.13)                | 20.65 / 20.53 (20.59)                 |           1.277 |

**Verdict:** `attn_mrows.min_rows = 2` with `subgroup = 16` beats
`rows_x = true` by `+27.7%` to `+37.0%` on `hd = 128` `pp2`; backs lowering
`intel-xe-lp-anv-integrated-attn-depth-short` to `2` and keeping
`attn_split.rows_x = false` ([`docs/kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-17: `attn_split.rows_x` `false` against `true`

- **Setup:** 2026-12-17, release build of `main` `c9cab89e` (before lowering
  `attn_mrows.min_rows` to `2`), `Vulkan0` (Intel Xe1), Mesa ANV
  `26.3.1-arch1.3`, `i915`;
  `INFR_TUNE=attn_split.rows_x=false|true infr bench <model> --dev Vulkan0 -p P -n 0 -d D -r 3 --json`
  (`Qwen3-0.6B` `Q4_K_M`, `Ternary-Bonsai-1.7B` `Q2_0_g64`, `gemma-3-1b-it`
  `Q4_K_M`, f16 KV); ABBA (`false true true false`), 2 rounds per arm, `-r 3`,
  under `gatr perf`, 1-minute load `0.41` to `0.41` (Qwen3) and `0.14` to `0.32`
  (Bonsai/gemma3); parity: bit-identical (`attn_partial_rows_x_matches_bitwise`
  PASS on `Vulkan0`, `0.63s`).

| Model                 | Quant    | Cell         | `false` runs (mean) t/s | `true` runs (mean) t/s | `true/false` |
| --------------------- | -------- | ------------ | ----------------------- | ---------------------- | -----------: |
| `Qwen3-0.6B`          | Q4_K_M   | `pp2@d8192`  | 16.62 / 16.65 (16.63)   | 18.69 / 18.67 (18.68)  |        1.123 |
| `Qwen3-0.6B`          | Q4_K_M   | `pp2@d16384` | 9.04 / 8.79 (8.91)      | 10.63 / 10.62 (10.62)  |        1.192 |
| `Ternary-Bonsai-1.7B` | Q2_0_g64 | `pp2@d8192`  | 14.71 / 14.82 (14.77)   | 16.41 / 16.18 (16.30)  |        1.104 |
| `gemma-3-1b-it`       | Q4_K_M   | `pp4@d16384` | 56.45 / 56.22 (56.34)   | 54.87 / 55.04 (54.95)  |        0.976 |
| `gemma-3-1b-it`       | Q4_K_M   | `pp8@d16384` | 72.29 / 72.07 (72.18)   | 70.10 / 70.30 (70.20)  |        0.973 |

**Verdict:** Kept `false` on Intel Xe1 ANV — once `attn_mrows.min_rows = 2`
routes `hd <= 128` `pp2`/`pp3` to `attn_mrows` at `kv >= 2048`, deep
`attn_partial` mainly serves `hd = 256` (`gemma-3-1b-it`), where `rows_x = true`
regresses `-2.4%` to `-2.7%`
([`docs/kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-15: `attn_mrows.subgroup` 32 against 16

- **Setup:** 2026-12-15 (row landed 2026-12-17 after `d4096` deep shadow gate on
  `bbf05063`), same release binary (builds landed in `f703113e`), Intel Xe1
  (`Vulkan0`), Mesa ANV `26.3.1-arch1.3`;
  `infr bench <model> -p P -n 0 -d D -r 3` with
  `INFR_TUNE=attn_mrows.subgroup=32` against `=16`, `unsloth` `Q4_K_M`, f16 KV;
  ABBA, 2 rounds per arm, under `gatr perf`, 1-minute load `0.02` to `0.72`.

| Model        | Cell         | 32 lanes t/s (2 rounds) |  Mean | 16 lanes t/s (2 rounds) |  Mean | 16 / 32 |
| ------------ | ------------ | ----------------------- | ----: | ----------------------- | ----: | ------: |
| `Qwen3-0.6B` | `pp4@d8192`  | 26.16, 26.18            | 26.17 | 46.81, 46.99            | 46.90 |  1.792x |
| `Qwen3-0.6B` | `pp8@d8192`  | 44.51, 44.13            | 44.32 | 44.11, 43.96            | 44.04 |  0.994x |
| `Qwen3-0.6B` | `pp4@d16384` | 15.33, 15.31            | 15.32 | 27.83, 27.91            | 27.87 |  1.819x |
| `Qwen3-0.6B` | `pp8@d16384` | 24.84, 24.70            | 24.77 | 24.82, 24.63            | 24.73 |  0.998x |
| `Qwen3-1.7B` | `pp4@d8192`  | 21.78, 21.74            | 21.76 | 34.55, 34.60            | 34.58 |  1.589x |
| `Qwen3-1.7B` | `pp8@d8192`  | 34.14, 34.02            | 34.08 | 34.33, 34.40            | 34.37 |  1.008x |

**Verdict:** Backs `intel-xe-lp-anv-integrated-mrows-sg16`
(`attn_mrows.subgroup = 16`, `+59%` to `+82%` on deep `pp4`, `pp8` flat); ANV
spill counts and the `d4096` `TableWithShadow` + S9 order-floor accuracy verdict
are in [`docs/kernel-tuning.md`](../../kernel-tuning.md).

### 2026-12-14: `attn_nc_fa` f16 K/V staging

Measured 2026-12-14 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`), release builds,
under `gatr perf` (1-minute load 0.81 at the start, 0.57 at the end). Base is
`17dd0ca0` (`main`, the P·V reorder tip); new is that plus the change (tested as
`a2615032`, landed on `main` as `e3157fa9`): `attn_nc_fa.comp` stages K, V and Q
in shared memory as raw 16-bit pairs (`uvec2`) and widens them to f32 where they
are read, and the hd=128 and hd=512 builds stage the tile's whole Q once instead
of a chunk per key block. The builds were alternated base/new for 2 rounds, one
process per figure: `infr bench <model> -p P -n 0 [-d D] -r 3 --json`, the
`llama-bench` random-id workload, `unsloth` `Qwen3-0.6B` `Q4_K_M`.

Each figure is the mean of 3 timed reps after `infr bench`'s own untimed warmup
(`Llama::warmup`, `docs/perf/benchmarking.md`); no rep was dropped. The table
lists each round's figure.

Output is bit-identical to base: the per-tile dump over every `attn_nc_fa` build
(`G` 1, 2, 4, `_pvfull` on and off, rows 32 and 64) compared 55,976,960 words in
each of two input sets, on both devices: the standard inputs, and inputs with a
third of the elements of Q, K and V scaled by 2^-18 into the f16 subnormal
range. 0 words differed in each set, on this device and on the MX550. The seven
`attn_nc_fa` GPU tests pass on both devices (7 of 7). Bit-identity over all 20
shapes and subnormal/signed-zero f16 inputs was also confirmed on AMD RADV (RX
7900 XTX and Raphael iGPU) before landing as `e3157fa9`.

| Cell           | base t/s (2 rounds) |   Mean | new t/s (2 rounds) |   Mean | new / base |
| -------------- | ------------------- | -----: | ------------------ | -----: | ---------: |
| `pp512`        | 869.88, 876.99      | 873.44 | 884.25, 903.36     | 893.81 |      +2.3% |
| `pp4096`       | 490.26, 492.14      | 491.20 | 566.52, 571.13     | 568.83 |     +15.8% |
| `pp512@d16384` | 88.14, 87.87        |  88.01 | 111.04, 111.07     | 111.06 |     +26.2% |
| `pp512@d32768` | 38.99, 39.01        |  39.00 | 52.05, 52.05       |  52.05 |     +33.5% |

No `llama.cpp` column in this run: its `d16384` figure came from an earlier run,
and its `d32768` run was killed for host memory.

Not measured for throughput: AMD devices on the non-coopmat flash prefill path
(RADV GCN, RDNA, and AMD Windows), though the change reaches every device that
takes it; no `hd256` build, no `hd512` build (`Q_ONCE` at 16 query rows) and no
`_r64` build. The `_r64` build is not measured because `attn_nc_fa.rows`
defaults to 32. Only `Qwen3-0.6B` was measured on this device; it is head dim
128, so the run exercised the `hd128` build with `Q_ONCE` (whole Q staged once)
alone.

**Verdict:** Landed as the default `attn_nc_fa` staging path (`e3157fa9`; +2.3%
`pp512`, +15.8% `pp4096`, +26.2% at `d16384`, +33.5% at `d32768`,
bit-identical).

### 2026-12-14: deep prefill against llama.cpp (`pp512@d16384`, `pp512@d32768`)

Measured 2026-12-14 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`, `-dev Vulkan0`),
release builds, under `gatr perf`, one process per figure, `infr` and
`llama.cpp` one at a time: a baseline of deep prefill against `llama.cpp`. The
figures come from two measurement runs, and the table names each one's run:

- Run A, 07:41 to 08:19 UTC (1-minute load 0.89 at the start): `infr` build
  `567b3746`, the `attn_nc_fa` P·V reorder on its pre-rebase base (it later
  landed as `5def4309` on a newer `main`).
- Run B, 09:42 to 12:18 UTC (load 0.81 at the start, 0.57 at the end): `infr`
  build `17dd0ca0` (`main`, which includes the P·V reorder).

`infr` is `infr bench <gguf> -p 512 -n 0 -d D -r 3 --json`, the `llama-bench`
random-id workload, `unsloth` `Q4_K_M` models: each figure is the mean of 3
timed reps after the bench's own untimed warmup, with the reps listed.
`llama.cpp` is `d8c5a344f` (`ref/llama.cpp`, Vulkan), run as
`llama-bench -m <gguf> -ngl 99 -dev Vulkan0 -fa auto -r 3 -o json -p 512 -n 0 -d D`;
its figure is the mean of the 3 samples listed. This is the base arm, before the
f16 K/V staging (tested as `a2615032` and landed on `main` as `e3157fa9`; see
"2026-12-14: `attn_nc_fa` f16 K/V staging" above).

| Model        | Cell           | Run | `infr` t/s (3 reps)         | `llama.cpp` t/s (3 samples)       | `infr` / `llama.cpp` |
| ------------ | -------------- | --- | --------------------------- | --------------------------------- | -------------------: |
| `Qwen3-0.6B` | `pp512@d16384` | A   | 87.67 (87.86, 87.29, 87.86) | 51.82 (51.7607, 51.6904, 51.9992) |                1.692 |
| `Qwen3-0.6B` | `pp512@d32768` | A   | 38.98 (39.01, 38.99, 38.96) | not measured: run stopped         |                    - |
| `Qwen3-1.7B` | `pp512@d16384` | B   | 76.87 (77.05, 76.88, 76.68) | 49.26 (49.214, 49.2067, 49.3459)  |                1.561 |
| `Qwen3-1.7B` | `pp512@d32768` | -   | not run: memory             | not run: memory                   |                    - |
| `Qwen3-8B`   | both depths    | -   | not run: memory             | not run: memory                   |                    - |

The ratios are derived from the two mean columns. `gemma-3-1b-it` was not run on
this device for this baseline (not run: reduced plan).

`Qwen3-0.6B` `pp512@d32768` on `llama.cpp`: the session stopped the run,
reporting host memory pressure (the laptop's 15 GiB of RAM is shared with other
work), as that cell started, and nothing was measured. It was not retried. The
`Qwen3-1.7B` `d32768` cell and `Qwen3-8B` were not run for lack of memory.

Run B also measured `Qwen3-0.6B` at `17dd0ca0` on this device as the base arm of
the f16 K/V staging A/B (tested as `a2615032`, landed on `main` as `e3157fa9`):
88.01 t/s at `d16384` and 39.00 t/s at `d32768` (means of 2 rounds), against
111.06 and 52.05 with the staging ("2026-12-14: `attn_nc_fa` f16 K/V staging"
above).

### 2026-12-14: `attn_nc_fa` P·V reorder

Measured 2026-12-14 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`), release builds,
under `gatr perf` (1-minute load 0.92 at the start, 0.05 at the end). Base is
`79e645a9` (the `office/nc-fa-nonfinite` tip); new is that plus the change: the
P·V loop of `attn_nc_fa.comp` runs keys outside and a thread's query rows
inside, so each V row read from shared memory serves every row the thread owns,
and P is read as one vec4 per row per four keys. The builds were alternated
base/new for 3 rounds, one process per figure:
`infr bench <model> -p P -n 0 [-d D] -r 1 --json`, the `llama-bench` random-id
workload, `unsloth` `Qwen3-0.6B` `Q4_K_M`.

Each figure is one `-r 1` rep after `infr bench`'s own untimed warmup
(`Llama::warmup`, `docs/perf/benchmarking.md`), the three alternated rounds
standing in for repetitions; no timed rep was dropped.

Output is bit-identical to base: the per-tile dump over every `attn_nc_fa` build
(`G` 1, 2, 4, `_pvfull` on and off, rows 32 and 64) compared 55,976,960 words,
equal on this device and on the MX550.

| Cell           | base t/s (3 rounds)    |   Mean | new t/s (3 rounds)     |   Mean | new / base |
| -------------- | ---------------------- | -----: | ---------------------- | -----: | ---------: |
| `pp512`        | 923.47, 919.35, 916.97 | 919.93 | 942.44, 940.22, 937.77 | 940.14 |      +2.2% |
| `pp4096`       | 448.39, 447.63, 447.15 | 447.72 | 492.68, 491.77, 491.62 | 492.02 |      +9.9% |
| `pp512@d16384` | 79.02, 79.05, 78.99    |  79.02 | 88.07, 87.92, 87.88    |  87.96 |     +11.3% |
| `pp512@d32768` | 36.99, 37.01, 37.02    |  37.01 | 38.95, 38.98, 39.01    |  38.98 |      +5.3% |

Not measured: no AMD device on the non-coopmat flash prefill path (RADV GCN,
where the register spill `PV_UNROLL` exists for was seen; RDNA; and AMD
Windows), though the change reaches every device that takes it; the `_r64`
builds hold more per-thread registers (`part` and `p4` arrays at `RO` 4).

### 2026-12-10: `device.llc_bytes` sweep and `attn_split.decode_gqa_heads` ladder

Measured 2026-12-10 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`, Intel(R) Graphics
RPL-U, i7-1355U 12 MiB CPU L3 + Xe-LP L3), release build of `3054550f`, under
`gatr perf` (1-minute load < 0.5).

#### `device.llc_bytes` bandwidth sweep (`llc::tests::llc_sweep`)

Command:
`INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --lib llc::tests::llc_sweep -- --ignored --nocapture`
(5 runs; each run executes `be.llc()` then `be.sweep_llc()`, 57 sizes from 0.06
to 1024.00 MiB, `Caps { fixed: 1073741824, live: ~2.0 GiB }`, `full = true`).

| Run | `be.llc()` knee | `be.llc()` cache / mem | `sweep_llc()` knee | `sweep_llc()` cache / mem | Wall (`sweep_llc`) |
| --: | --------------: | ---------------------: | -----------------: | ------------------------: | -----------------: |
|   1 |       32.10 MiB |          219 / 23 GB/s |          29.32 MiB |             314 / 23 GB/s |             1.64 s |
|   2 |       30.37 MiB |          265 / 23 GB/s |          29.23 MiB |             319 / 23 GB/s |             1.64 s |
|   3 |       29.46 MiB |          315 / 23 GB/s |          28.38 MiB |             332 / 23 GB/s |             1.65 s |
|   4 |       29.64 MiB |          267 / 23 GB/s |          29.19 MiB |             292 / 23 GB/s |             1.63 s |
|   5 |       29.52 MiB |          306 / 23 GB/s |          28.51 MiB |             319 / 23 GB/s |             1.64 s |

Bandwidth stays flat at ~334–357 GB/s through 13.45 MiB, rolls off starting at
16.00 MiB, and settles to the 23.0 GB/s shared-memory plateau from 256.00 MiB
through 1024.00 MiB (~29.3 MiB typical knee). Post-`FIXED_HEAP_SHARE = 5` check
confirmed `full = true` (57 sizes, 0.06–1024.00 MiB, `be.llc()` 35.63 MiB at
178/23 GB/s, `sweep_llc()` 28.70 MiB at 340/23 GB/s, 1.62 s).

#### `attn_split.decode_gqa_heads` A/B (`1`, `2`, `4`, `auto`)

Command:
`infr bench --dev Vulkan0 <model> -p 0 -n N -d D --ctx C -r R --json --set kernels.vulkan.tune.attn_split.decode_gqa_heads=1|2|4|auto`
(f16 KV, default `llama-bench` workload, 3 alternated rounds per cell under
`gatr perf`; `tg32@d32768` ran 1 full round + round 2 for arms `1` and `2`).
Output is bit-identical across `1`, `2`, and `4`
(`attn_decode_gqa_heads_are_bit_identical` PASS on `Vulkan0`, 11 shapes × 2 call
paths).

| Model (GQA, hd)              | Cell (`ctx`, reps)           | `1` mean [min..max] (t/s) | `2` mean [min..max] (t/s) | `4` mean [min..max] (t/s) | `auto` mean [min..max] (t/s) |
| ---------------------------- | ---------------------------- | ------------------------: | ------------------------: | ------------------------: | ---------------------------: |
| Qwen3-0.6B Q4_K_M (2:1, 128) | `tg128@d0` (1024, `r=3`)     |      47.40 [47.29..47.49] |      45.87 [45.39..46.13] |                         — |         47.55 [47.53..47.59] |
| Qwen3-0.6B Q4_K_M (2:1, 128) | `tg64@d16384` (16640, `r=1`) |         8.22 [8.15..8.34] |         9.53 [9.49..9.55] |                         — |            9.55 [9.54..9.55] |
| Bonsai-4B Q2_0_g64 (4:1,128) | `tg128@d0` (1024, `r=3`)     |      17.37 [17.24..17.60] |      16.97 [16.95..16.99] |      15.09 [15.04..15.14] |         17.26 [17.24..17.27] |
| Bonsai-4B Q2_0_g64 (4:1,128) | `tg64@d16384` (16640, `r=1`) |         5.36 [5.35..5.38] |         5.51 [5.51..5.51] |         1.97 [1.97..1.97] |            5.52 [5.51..5.52] |
| Bonsai-4B Q2_0_g64 (4:1,128) | `tg32@d32768` (33024, `r=1`) |               3.27 / 3.27 |               3.41 / 3.38 |                      1.12 |                         3.41 |

At `d0`, `1` beats `2` (+3.3% on Qwen3-0.6B, `auto` +3.7%; +2.4% on Bonsai-4B,
`auto` +1.7%), and at depth `2` beats `1` (+15.9% on Qwen3-0.6B `d16384`, `auto`
+16.2%; +2.8% on Bonsai-4B `d16384`; on `d32768`, r1 `3.41` vs `3.27` is +4.3%
and the 2-round mean `3.395` vs `3.27` is +3.8%). `4` loses catastrophically
(-64% at `d16384`, -67% at `d32768`), and with a freshly swept ~29.3 MiB LLC,
`auto` (`1@0;2@1;4@4`) would step to `4` once layer KV reaches 4× LLC (128 MiB
at `d32768`). Row `intel-xe-lp-anv-integrated-decode-gqa-ladder` therefore sets
`attn_split.decode_gqa_heads = "1@0;2@1"`, keeping the `d0` and deep wins while
dropping the `4@4` step.

### 2026-12-07: CPU math against std (`63bc16f1`)

Release build of `63bc16f1` (`main`), 3 runs, all in one script under
`gatr perf` that started at a 1-minute load of 0.12 and ended at 3.76, which was
not explained: nothing else was recorded running. Run 1 rebuilt its crate inside
the lock before timing, since the binary built beforehand had different feature
unification; runs 2 and 3 rebuilt nothing.

`infr_core::math` against std
([docs/internals/math.md](../../internals/math.md)) on this machine's CPU, an
i7-1355U (2 P-cores, 8 E-cores, one thread, not pinned), Linux 7.3.7,
compiled-in features `sse4.2 avx avx2 fma`, slice tiers `baseline` and `avx2`,
`cargo nextest run -p infr-core --release --locked --run-ignored all --no-capture -E 'test(=measure_math_against_std)'`,
with the test's default size (65536 inputs per case, 15 timed reps per arm after
one warm-up each, arms alternated), the check "all 29 cases agree with their
baselines" passing in every run. Each figure is the median ns per call (per
element for a slice function) of its run. Run 1 came straight after a rebuild
inside the lock and is slower in both arms; its ratios agree with runs 2 and 3:

| Case                                            | `infr_core::math` ns (runs 1/2/3) | Baseline ns (runs 1/2/3) | Ratio (runs 1/2/3) |
| ----------------------------------------------- | --------------------------------- | ------------------------ | ------------------ |
| exp (softmax, -20..0)                           | 4.08 / 3.60 / 3.60                | 2.44 / 2.15 / 2.15       | 1.67 / 1.68 / 1.67 |
| ln (1e-6..4)                                    | 8.34 / 7.55 / 7.52                | 2.31 / 2.05 / 2.05       | 3.61 / 3.68 / 3.67 |
| ln_1p (-0.9..4)                                 | 22.04 / 20.56 / 20.04             | 3.62 / 3.31 / 3.27       | 6.09 / 6.21 / 6.12 |
| tanh (-6..6)                                    | 6.71 / 5.85 / 6.04                | 4.48 / 3.87 / 4.02       | 1.50 / 1.51 / 1.50 |
| sin (RoPE angles)                               | 12.59 / 11.22 / 11.19             | 3.43 / 3.01 / 3.02       | 3.67 / 3.72 / 3.71 |
| cos (RoPE angles)                               | 12.58 / 11.19 / 11.25             | 3.80 / 3.34 / 3.40       | 3.31 / 3.35 / 3.31 |
| sin_cos (RoPE angles; two calls)                | 11.99 / 10.92 / 10.73             | 6.17 / 5.63 / 5.52       | 1.94 / 1.94 / 1.95 |
| powf (RoPE theta^e)                             | 30.02 / 27.10 / 27.38             | 4.75 / 4.25 / 4.32       | 6.32 / 6.38 / 6.34 |
| powf (0.01..100 ^ -8..8)                        | 33.25 / 30.23 / 30.22             | 4.82 / 4.38 / 4.38       | 6.90 / 6.90 / 6.90 |
| sigmoid (-6..6)                                 | 5.53 / 5.01 / 4.81                | 2.38 / 2.17 / 2.11       | 2.32 / 2.31 / 2.28 |
| silu (-6..6)                                    | 5.78 / 5.26 / 5.39                | 2.42 / 2.33 / 2.33       | 2.39 / 2.26 / 2.31 |
| gelu_tanh (-6..6)                               | 9.70 / 8.65 / 8.71                | 5.81 / 5.17 / 5.17       | 1.67 / 1.67 / 1.68 |
| softplus (-20..20)                              | 16.45 / 14.95 / 15.02             | 6.23 / 5.69 / 5.76       | 2.64 / 2.63 / 2.61 |
| rope_sin_cos (pos, freq, divisor; two calls)    | 7.04 / 6.40 / 6.39                | 4.05 / 3.67 / 3.64       | 1.74 / 1.74 / 1.76 |
| rope_freqs (theta, rope_dim 128; per row of 64) | 1945.71 / 1764.60 / 1755.82       | 328.02 / 301.49 / 300.91 | 5.93 / 5.85 / 5.83 |
| exp_slice (-20..0) [baseline]                   | 1.23 / 1.13 / 1.11                | 2.00 / 1.83 / 1.79       | 0.61 / 0.61 / 0.62 |
| exp_slice_to (-20..0) [baseline]                | 1.38 / 1.11 / 1.20                | 2.28 / 1.86 / 2.00       | 0.61 / 0.60 / 0.60 |
| exp_sub_slice (-10..10, m = 3) [baseline]       | 1.48 / 1.23 / 1.23                | 2.44 / 2.12 / 2.01       | 0.61 / 0.58 / 0.62 |
| tanh_slice (-6..6) [baseline]                   | 1.93 / 1.73 / 1.69                | 4.38 / 3.93 / 3.86       | 0.44 / 0.44 / 0.44 |
| sigmoid_slice (-6..6) [baseline]                | 1.43 / 1.30 / 1.30                | 2.12 / 1.92 / 1.83       | 0.67 / 0.68 / 0.71 |
| silu_slice (-6..6) [baseline]                   | 1.52 / 1.37 / 1.37                | 2.25 / 1.88 / 1.92       | 0.68 / 0.73 / 0.72 |
| gelu_tanh_slice (-6..6) [baseline]              | 2.28 / 1.96 / 2.05                | 6.15 / 5.29 / 5.44       | 0.37 / 0.37 / 0.38 |
| exp_slice (-20..0) [avx2]                       | 1.12 / 1.04 / 1.04                | 1.90 / 1.71 / 1.75       | 0.59 / 0.61 / 0.60 |
| exp_slice_to (-20..0) [avx2]                    | 1.21 / 1.09 / 1.16                | 2.03 / 1.84 / 1.98       | 0.60 / 0.59 / 0.58 |
| exp_sub_slice (-10..10, m = 3) [avx2]           | 1.38 / 1.14 / 1.22                | 2.35 / 1.96 / 2.05       | 0.59 / 0.58 / 0.59 |
| tanh_slice (-6..6) [avx2]                       | 2.02 / 1.78 / 1.78                | 4.27 / 3.84 / 3.84       | 0.47 / 0.46 / 0.46 |
| sigmoid_slice (-6..6) [avx2]                    | 1.48 / 1.33 / 1.31                | 2.07 / 1.83 / 1.83       | 0.72 / 0.73 / 0.72 |
| silu_slice (-6..6) [avx2]                       | 1.44 / 1.30 / 1.27                | 2.18 / 1.89 / 1.83       | 0.66 / 0.69 / 0.69 |
| gelu_tanh_slice (-6..6) [avx2]                  | 2.22 / 1.96 / 1.99                | 5.85 / 5.20 / 5.26       | 0.38 / 0.38 / 0.38 |

### 2026-12-07: `attn_nc_fa.min_head_rows`

Re-measured on 2026-12-07, for the rows marked `§` in the summary table, after
Slice 14A gave `attn_nc_fa` its own `attn_nc_fa.min_head_rows` (`16` here, row
`intel-xe-lp-anv-integrated-nc-fa-head-rows`):
`infr bench --dev Vulkan0 -p 8 -n 0 -d D -r 1`, 3 rounds interleaved with
`--set kernels.vulkan.tune.attn_nc_fa.min_head_rows=1` (the routing before),
`pp8@8k` `93.9/94.7/94.3` against `69.5/69.4/69.4` t/s (`+35.8%`), `pp8@16k`
`71.0/70.8/70.7` against `50.6/50.5/50.8` t/s (`+39.9%`), under
`agent-lock perf`, against the same `llama.cpp` `d8c5a344f` numbers. The 8k cell
began at a 1-minute load average of 14.3, still decaying from a build that ended
as the lock was taken (0.5 at its end).

The generic default is now `24`; the row stays at `16`. Release build of
`8915c110`, Mesa 26.3.1 ANV, `--dev Vulkan0 -p P -n 0 -d D -r 1`, mean of 3
alternated rounds, `min_head_rows` `1` / `16` / `32`: `pp24@8k` `139.9` /
`139.8` / `124.1` t/s, `pp28@8k` `162.9` / `162.8` / `135.4`, `pp24@16k` `112.0`
/ `112.1` / `88.1`, `pp28@16k` `130.4` / `130.4` / `93.0`.

Not recorded: the `infr` sha of the build behind the `§` rows (the change landed
as `3f5d49d4`). Their driver is Mesa ANV 26.3.1: `vulkan-intel` has been 26.3.1
since 2026-11-25, with no upgrade before the `§` runs, per the machine's package
log. The tuning row's own evidence records a run of the same floor under its
earlier name (`attn_flash.min_head_rows`, on the `wip` build `1aa072d6`, which
is on no branch or tag, so no clone has it) with `pp8@d16384` figures within a
few tenths of these, so which run produced which record is not known.

The re-run that settles the figures: a release build of `63bc16f1` (`main`),
Mesa ANV 26.3.1, `infr tune show --dev Vulkan0` showing the `16` row,
`infr bench gemma-3-1b-it-Q4_K_M.gguf --dev Vulkan0 -p 8 -n 0 -d D -r 3` with
`--set kernels.vulkan.tune.attn_nc_fa.min_head_rows=1` or `=16`, 3 rounds per
cell in the order 1,16 / 16,1 / 1,16, the whole script under `gatr perf`. It
started at a 1-minute load of 0.88 (the 5-minute average still 13.8, decaying
from a release build) and ended at 0.12. Each figure is one process's mean of 3
reps (spread 0.0% to 0.7%), every run at `ubatch 256`:

| Cell         | `16` t/s (3 rounds) | Mean | `1` t/s (3 rounds) | Mean | `16` / `1` |
| ------------ | ------------------- | ---: | ------------------ | ---: | ---------: |
| `pp8@d8192`  | 95.0, 95.0, 95.0    | 95.0 | 69.8, 69.7, 69.8   | 69.8 |     +36.2% |
| `pp8@d16384` | 71.2, 71.1, 70.9    | 71.1 | 50.6, 50.5, 50.6   | 50.6 |     +40.5% |

It agrees with the run it replaces, taken on an undated binary (+35.6% /
+40.9%), and with the earlier records (page +35.8% / +39.9%, tuning row +40.0%
at 16k) to within 1% per cell, so the `16` row holds on `main`.

### 2026-12-05: Ternary-Bonsai `Q2_0` sweep (`dcf4d07a` → `706a435c`)

Post-Slices 11/12/13 shipped-default sweep at `706a435c` (adding
`native_gemm_mmq_wide` `FMT_Q2_0` `128x64` `-DACT_LO`, `mmv_mrow.wide_out_f_max`
and `m16_wide_out_f_max = 65536`, `mmv_mw.q2_warp = nr2`, and branchless
`NW`/`NW2` + `ARM_NO_MIN` in `native_mmv_mrow`; `--config` empty file, f16 KV,
under `agent-lock perf`) across all four models resident in 11.48 GiB unified
RAM, compared against the same `llama-bench` (`d8c5a344f`) reference numbers
captured alongside the `dcf4d07a` baseline (`tune:301d1221`,
`mmv_mw.decode_int8@q2_0 = true`). `1.7B` shallow cells are `r=3` and depth
cells `r=1`; `4B` shallow cells are `r=2`; `8B` and `2.5-27B` are `r=1`. Rows
marked `‡` were not re-run at `706a435c` and retain their `dcf4d07a`
measurements. Across all 26 compared Bonsai rows, Intel Xe1 moved from **5 wins,
0 ties, 21 losses** at `dcf4d07a` to **11 wins, 0 ties, 15 losses** (**9 wins, 0
ties, 9 losses** across the 18 re-measured `706a435c` compared rows) — now
**beating `llama.cpp` on every single re-measured Bonsai decode cell (5/5 across
`1.7B`, `4B`, `8B`, and `2.5-27B`) as well as `1.7B` `load@8k`, `1.7B`
`pp16@d0`/`pp16@8k`, and `2.5-27B` `pp512`**.

| Model                  | Quant    | Shape                | `dcf4d07a` | `706a435c` | llama.cpp |   diff |
| ---------------------- | -------- | -------------------- | ---------: | ---------: | --------: | -----: |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp128                |          — |      421.8 |         — |      — |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp512                |        227 |      402.2 |       488 | -17.6% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg128                |         27 |       38.0 |        35 |  +8.6% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg64@d4096           |         17 |       21.1 |        20 |  +5.5% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp4@d4096 ‡          |         34 |          — |        62 | -45% ‡ |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp2@d0               |         53 |       58.7 |        66 | -11.1% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp4@d0               |         72 |       76.1 |       113 | -32.7% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp8@d0               |         47 |       99.2 |       148 | -33.0% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp16@d0              |         93 |      172.7 |        94 | +83.7% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | load@4k              |          — |      277.2 |         — |      — |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | load@8k              |        143 |      199.3 |       161 | +23.8% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg256@8k ‡           |         12 |          — |        14 | -11% ‡ |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp2@8k ‡             |         15 |          — |        26 | -44% ‡ |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp4@8k               |         22 |       22.4 |        44 | -49.1% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp8@8k               |         26 |       35.6 |        52 | -31.5% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | pp16@8k              |         51 |       66.5 |        44 | +51.1% |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | turn pg2048,256@8k ‡ |         51 |          — |        50 |  +2% ‡ |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp8@d0               |          — |       39.0 |         — |      — |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp16@d0              |          — |       71.9 |         — |      — |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp128                |          — |      170.6 |         — |      — |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp512                |         89 |      162.8 |       182 | -10.5% |
| Ternary-Bonsai-4B      | Q2_0_g64 | tg128                |         14 |       16.8 |        15 | +12.0% |
| Ternary-Bonsai-4B      | Q2_0_g64 | tg64@d4096 ‡         |          9 |          — |        10 |  -7% ‡ |
| Ternary-Bonsai-4B      | Q2_0_g64 | pp4@d4096 ‡          |         14 |          — |        19 | -28% ‡ |
| Ternary-Bonsai-8B      | Q2_0_g64 | pp128                |          — |       94.6 |         — |      — |
| Ternary-Bonsai-8B      | Q2_0_g64 | pp512                |         50 |       92.5 |       109 | -15.1% |
| Ternary-Bonsai-8B      | Q2_0_g64 | tg128                |          8 |        9.2 |         8 | +15.0% |
| Ternary-Bonsai-8B      | Q2_0_g64 | tg64@d4096 ‡         |          6 |          — |         6 |  +4% ‡ |
| Ternary-Bonsai-8B      | Q2_0_g64 | pp4@d4096 ‡          |         11 |          — |        18 | -39% ‡ |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | pp128                |      14.46 |       26.9 |     28.38 |  -5.2% |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | pp512                |      14.43 |       26.5 |     25.92 |  +2.2% |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | tg32                 |       2.17 |        2.5 |      1.84 | +35.9% |

`‡` Retained from `dcf4d07a` (not re-run at `706a435c`). `1.7B` `pp128` /
`load@4k`, `4B` `pp8@d0` / `pp16@d0` / `pp128`, and `8B` `pp128` have no
`llama-bench` `d8c5a344f` reference captured in the `dcf4d07a` sweep (`4B` Slice
12 A/B `8192 → 65536` below measured `pp8` `18.99 → 37.31` and `pp16`
`37.26 → 69.99` t/s). `llama.cpp` integers on `1.7B`/`4B`/`8B` are the rounded
oracle values reported by `infr compare` at `dcf4d07a` (`8B tg128` reported
`1.10×` at `dcf4d07a`, so `9.2` t/s exceeds `llama.cpp` by more than the
`+15.0%` calculated against rounded `8`).

Not recorded: the exact command line, and the spread between rounds.

### 2026-12-05: `mmv_mw.q2_warp` (`off` vs `nr2`)

Measured 2026-12-05 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`, `--config` empty
file, f16 KV, 3-round ABBAAB under `agent-lock perf`) at `706a435c` comparing
`mmv_mw.q2_warp=off` (on top of branchless `NW`/`NW2` + `ARM_NO_MIN`
`native_mmv_mrow`) against `nr2` (`native_mmv_q2_warp.comp` 1-warp `Q2_0` `dp4a`
decode GEMV, active by default via `intel-xe-lp-anv-integrated-mmv-q2-warp`).
Parity verified by `mmv_q2_warp_and_mrow_parity` on `Vulkan0` (including under
`VK_LAYER_KHRONOS_validation`, 0 errors; `0.00e0`–`4.85e-8` vs host f64, 100%
decode/verify bit-exact) with identical greedy generation across 5 prompts on
`Ternary-Bonsai-1.7B-Q2_0_g64.gguf`.

| Model                  | Quant    | Shape           | `off` (mean, t/s) | `nr2` (mean, t/s) |   diff | Rounds (`off` → `nr2`)              |
| ---------------------- | -------- | --------------- | ----------------: | ----------------: | -----: | ----------------------------------- |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg128 (`r=3`)   |             29.77 |             36.30 | +21.9% | `29.9/29.7/29.7` → `36.4/36.3/36.2` |
| Ternary-Bonsai-1.7B    | Q2_0_g64 | tg64@4k (`r=1`) |             18.07 |             20.57 | +13.8% | `17.9/18.1/18.2` → `20.3/20.6/20.8` |
| Ternary-Bonsai-4B      | Q2_0_g64 | tg128 (`r=2`)   |             14.90 |             16.77 | +12.5% | `14.9/14.9/14.9` → `16.8/16.8/16.7` |
| Ternary-Bonsai-8B      | Q2_0_g64 | tg128 (`r=1`)   |              8.80 |              9.30 |  +5.7% | `8.8/8.8/8.8` → `9.3/9.3/9.3`       |
| Ternary-Bonsai-2.5-27B | Q2_0_g64 | tg32 (`r=1`)    |              2.40 |              2.50 |  +4.2% | `2.4/2.4/2.4` → `2.5/2.5/2.5`       |

Command (the `intel-xe-lp-anv-integrated-mmv-q2-warp` row's `command` in
`crates/infr-vulkan/src/tuning/table.toml`):
`infr --config <empty> bench --dev Vulkan0 <model> -p 0 -n N [-d D] -r R --set kernels.vulkan.tune.mmv_mw.q2_warp=off|nr2`
(3 alternated rounds, round 2 flipped, under `agent-lock perf`, f16 KV, default
`llama-bench` workload).

### 2026-12-05: `mmv_mrow.wide_out_f_max` & `mmv_mrow.m16_wide_out_f_max` (`8192` vs `65536`)

Measured 2026-12-05 on Mesa ANV 26.3.1 (`INFR_DEV=Vulkan0`, `--config` empty
file, f16 KV, 3-round ABBAAB under `agent-lock perf`) raising the multi-row GEMV
wide-output ceiling from `8192` to `65536` (the
`intel-xe-lp-anv-integrated-mrow-wide-out-f` row set both
`mmv_mrow.wide_out_f_max = 65536` and `mmv_mrow.m16_wide_out_f_max = 65536`; it
was removed in `9c47268e` when both ceilings became the `65536` defaults, so Xe1
now takes `65536` from the defaults), keeping fused `gate+up` projections
(`out_f = 12288` on `Bonsai-1.7B`/`Qwen3-1.7B`, `out_f = 13824` on
`gemma-3-1b-it`) on `native_mmv_mrow` at `pp8` and `pp16` instead of falling
onto 64×64 `native_gemm_mmq`. `infr tune check --dev Vulkan0` PASS on both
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

Command and build (the `intel-xe-lp-anv-integrated-mrow-wide-out-f` row's
`command`, since removed from `crates/infr-vulkan/src/tuning/table.toml`; read
with `git show 060d2ed5:crates/infr-vulkan/src/tuning/table.toml`):
`infr --config <empty> bench --dev Vulkan0 <model> -p P -n 0 [-d D] -r R --set kernels.vulkan.tune.mmv_mrow.wide_out_f_max=8192|65536`
(3 alternated ABBAAB rounds under `agent-lock perf`, f16 KV, default
`llama-bench` workload), on the pre-split prototype of `59698205`, where
`mmv_mrow.wide_out_f_max` gated both bands. The prototype's own sha is not
recorded.

### 2026-12-05: `native_gemm_mmq_wide` `FMT_Q2_0` (`gemm.mmq_wide=off` vs `128x64`)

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

The A/B is `59698205`'s: its commit message carries these figures. Not recorded:
the exact command line.

## Earlier point measurements

Pre-sweep measurements referenced from the backlog and kept here until their
topics absorb them.

### Baseline against llama.cpp

2026-11-28; Mesa ANV, version not stated in the source. llama.cpp `9fa7a33cb`
(`ref/llama.cpp`, Vulkan backend, `-ngl 99`) against infr `53d15f19`, all three
models Q4_K_M, `-r 3`, alternated over two rounds in a quiet window at load
average 0.08 to 1.19; `llama-bench -p 512 -n 0` and `-p 0 -n 128`, and the same
flags to `infr bench --dev Vulkan0 --json`. "infr i8" is one more round of infr
with the int8 dot on over that class row (`INFR_TUNE=device.i8_dot=true`, the
tuning parameter plan 10's S13k has since deleted: the row no longer turns the
dot off); load under 1.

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
`--set kernels.vulkan.tune.device.i8_dot=true` (the tuning parameter since
deleted, see above), quiet machine, builds alternated. gemma-3-1b-it Q4_K_M
tg128 went from 15.2 to 18.2 t/s (`infr bench -p 0 -n 128 -r 3`, two rounds
each); the build before the RoPE work ran at 15.0. Exec time per token went from
65.4 to 54.3 ms. In prefill, `qk_norm_rope` went from about 20 µs to 8 µs a
dispatch.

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

Measured 2026-11-27; Mesa ANV, version not stated in the source. With the dot on
over that class row (`INFR_TUNE=device.i8_dot=true`, since deleted), `-r 3`,
alternated, load under 1.6:

- Qwen3-1.7B Q4_K_M tg128: 10.18/10.20 → 19.14/19.18 t/s.
- gemma-3-1b tg128: 9.13/9.12 → 9.58/9.59 t/s.

### `attn_nc_fa.gqa_heads` prefill A/B

2026-11-30; Mesa ANV 26.3.1.
`infr bench <gguf> --dev D -p 512 -n 0 -d DEPTH -r REPS`,
`INFR_TUNE=attn_nc_fa.gqa_heads=G`, G = 1 and 2 in three rounds ordered 1 2 / 2
1 / 1 2; 128-row prefill chunks; pp reps 3 / 2 / 1 at d0 / d8192 / d32768.
Qwen3-1.7B (16/8 heads) pp512: d0 296.8 → 287.4 (−3.2%), d8192 114.1 → 115.1
(+0.9%), d32768 34.1 → 34.5 (+1.1%); tg64 d0 and d8192 +0.0% and +0.3%.

### 2026-12-10: Ternary-Bonsai-2-2B `PQ2_0` full int8 `dp4a` Vulkan tier

Measured 2026-12-10 on Intel(R) Graphics (RPL-U, `Vulkan0`, Mesa 26.3.1 ANV,
`tune:6770e633`, `ubatch 256`, f16 KV, `--config /dev/null`, default
`llama-bench` workload, under `gatr perf`, start 1-minute load `0.75`, end
`0.31`) for `Ternary-Bonsai-2-2B-PQ2_0.gguf` (`prism-ml`, group-128 ternary,
`34 B/128 elems`) after adding the full int8 `dp4a` Vulkan tier (`PQ2_0` builds
of `native_mmv_q2_warp`, `native_mmv_q2_warp_mrow`, `native_mmv_mrow`,
`native_gemm_mmq_q2_0`, `native_gemm_mmq_wide`, and `native_gemm_i8cm_kq` via
`-DQ2_0_QK=128u`, `mmv_mw.decode_int8@pq2_0 = true`, active rows
`mmv_mw.q2_warp = nr2`, `gemm.mmq_wide = 128x64`, `gemm.mmq_lo = true`).

Alternated AB / BA comparing the new int8 default against the float-only path
(`--set kernels.vulkan.i8_dot=false`, matching pre-tier behavior), plus a
single-round check of `--set kernels.vulkan.tune.mmv_mw.decode_int8@pq2_0=false`
and same-binary `Ternary-Bonsai-2-2B-Q2_0.gguf` default (`r=3`):

| Shape  | Float (`i8_dot=false`, t/s) | Float mean | Int8 default (t/s, `r=3`) | Int8 mean | Speedup | Same-binary `Q2_0` (`r=3`) |
| ------ | --------------------------- | ---------: | ------------------------- | --------: | ------: | -------------------------: |
| pp512  | `14.55`, `16.05` (`r=1`)    |      15.30 | `338.58`, `393.79`        |    366.19 |   23.9× |                     393.91 |
| pp2048 | `16.30` (`r=1`)             |      16.30 | `375.74`, `376.52`        |    376.13 |   23.1× |                     375.60 |
| tg128  | `8.71`, `8.15` (`r=3`)      |       8.43 | `30.77`, `25.87`          |     28.32 |   3.36× |                      29.38 |

`--set kernels.vulkan.tune.mmv_mw.decode_int8@pq2_0=false` measured `8.53 t/s`
(`r=3`, `[8.12, 9.36, 8.12]`) on `tg128`. Accuracy:
`gpu_seam_tolerance_bonsai2_pq2_0` (`INFR_TOL_REFCACHE=on`) PASS across all 6
configurations (`gpu`, `gpu-ub32`, `gpu-float`, `gpu-float-ub32`,
`gpu-float-static`, `gpu-kv-q8-float`) and the greedy check;
`mmv_mrow_q2_0_matches_host_reference`, `mmv_q2_warp_and_mrow_parity`,
`mmv_row1_bit_identical`, `moe_mmq_q2_0_parity`, `nc_gemm_parity`,
`mmq_wide_matches_mmq_and_decomposition_across_all_20_builds`, and all 16
`kernel_precision::int8` tests PASS on `Vulkan0`.

Command:
`infr --config /dev/null bench --dev Vulkan0 <PQ2_0.gguf> -p P -n N -r R --json [--set kernels.vulkan.i8_dot=false]`
