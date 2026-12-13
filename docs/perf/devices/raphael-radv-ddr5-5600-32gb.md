# Ryzen 5 7600 iGPU (Raphael, RDNA2, DDR5-5600 32 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                                                            |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Ryzen 5 7600 integrated GPU (Raphael, RDNA2, `RADV RAPHAEL_MENDOCINO`), 2 CUs                                                                                                                                |
| Device memory        | carve-out 512 MiB (`amdgpu` dmesg `VRAM RAM=512M`); Vulkan device-local heap 10.49 GiB (`vulkaninfo` memoryHeaps[1], 11259473920 B, `MEMORY_HEAP_DEVICE_LOCAL_BIT`); the non-device-local heap 5.24 GiB (heap 0) |
| Host                 | Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s (rated 5600; `dmidecode -t 17`), dual channel, 32 GB                                                                                                     |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; each entry below names its version (25.3.5) or says it is not stated                                                          |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07                                                                                                                                                                |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                                                                                                       |
| Last full sweep      | none yet                                                                                                                                                                                                         |

Performance figures recorded on this device. Each entry names its metric, the
model or shape, the driver version and the date, and keeps the raw number beside
any ratio (AGENTS.md, "Performance claims"). It is Vulkan1 on its machine,
beside the RX 9060 XT ([`rx9060xt-radv.md`](rx9060xt-radv.md)).

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Summary table

No full sweep has been run here yet, so there is no table.

## What the table says

Nothing yet; see the summary table.

## Dated sweeps and A/Bs

### 2026-12-08: CPU math against std (`816ad00a`)

Release build of `816ad00a`, 3 runs under `gatr perf`, each run the last of a
round in one script (`~/infr-logs/mathbench/bench.sh`) that also ran GPU
benchmarks. Before every run the script waited for the 1-minute load below 1.0,
the RX 9060 XT junction below 50 C and the CPU Tctl below 60 C; that check ran
before the run, and in round 1 the cpu run built after the check, before its
timed test (one `Compiling` line, 5.86 s, in `cpu-r1.log`). Linux 7.3.7-arch1-1.
All 3 runs exited 0 and passed (`1 passed`).

Per-run 1-minute load, at the start and end of the run (from
`~/infr-logs/mathbench/summary.txt`): round 1 0.97 and 1.69, round 2 0.79 and
0.79, round 3 0.63 and 0.63. The round 1 end-load of 1.69 is likely that run's
own rebuild (the load average is not read inside the test).

`infr_core::math` against std
([docs/internals/math.md](../../internals/math.md)) on this machine's CPU, an
AMD Ryzen 5 7600 (6 cores, one thread), Linux 7.3.7, compiled-in features
`sse4.2 avx avx2 fma avx512f avx512dq avx512vl avx512bw`, slice tiers
`baseline`, `avx2` and `avx512`,
`cargo nextest run -p infr-core --release --locked --run-ignored all --no-capture -E 'test(=measure_math_against_std)'`,
with the test's default size (65536 inputs per case, 15 timed reps per arm after
one warm-up each, arms alternated, one thread), the check "all 36 cases agree
with their baselines" passing in every run. Each figure is the median ns per
call (per element for a slice function) of its run; each cell lists runs 1/2/3.
Run 1's `infr_core::math` ns are 0.82 to 0.94 times run 2's across the rows
(3.13 against 3.79 ns for `exp`, whose baseline is 2.14 against 2.59 ns) while
the ratios agree; the cause is not found.

| Case                                            | `infr_core::math` ns (runs 1/2/3) | Baseline ns (runs 1/2/3) | Ratio (runs 1/2/3)    |
| ----------------------------------------------- | --------------------------------- | ------------------------ | --------------------- |
| exp (softmax, -20..0)                           | 3.13 / 3.79 / 3.79                | 2.14 / 2.59 / 2.61       | 1.46 / 1.46 / 1.45    |
| ln (1e-6..4)                                    | 7.15 / 8.69 / 8.69                | 2.14 / 2.60 / 2.61       | 3.34 / 3.35 / 3.33    |
| ln_1p (-0.9..4)                                 | 7.81 / 9.47 / 9.47                | 3.19 / 3.87 / 3.88       | 2.45 / 2.45 / 2.44    |
| tanh (-6..6)                                    | 5.71 / 6.69 / 6.66                | 4.01 / 4.67 / 4.68       | 1.43 / 1.43 / 1.42    |
| sin (RoPE angles)                               | 9.18 / 11.11 / 11.13              | 2.52 / 3.05 / 3.07       | 3.64 / 3.64 / 3.63    |
| cos (RoPE angles)                               | 9.20 / 11.15 / 11.17              | 2.85 / 3.42 / 3.43       | 3.23 / 3.26 / 3.26    |
| sin_cos (RoPE angles; two calls)                | 9.30 / 11.28 / 11.27              | 5.53 / 6.72 / 6.72       | 1.68 / 1.68 / 1.68    |
| powf (RoPE theta^e)                             | 32.85 / 38.26 / 38.29             | 3.93 / 4.58 / 4.57       | 8.37 / 8.35 / 8.37    |
| powf (0.01..100 ^ -8..8)                        | 33.92 / 39.49 / 39.50             | 3.97 / 4.64 / 4.63       | 8.55 / 8.52 / 8.54    |
| sigmoid (-6..6)                                 | 3.78 / 4.59 / 4.58                | 2.18 / 2.65 / 2.64       | 1.74 / 1.73 / 1.74    |
| silu (-6..6)                                    | 3.99 / 4.87 / 4.84                | 2.21 / 2.67 / 2.67       | 1.80 / 1.82 / 1.81    |
| gelu_tanh (-6..6)                               | 8.48 / 9.88 / 9.87                | 5.49 / 6.41 / 6.40       | 1.54 / 1.54 / 1.54    |
| softplus (-20..20)                              | 13.29 / 16.13 / 16.10             | 4.89 / 5.95 / 5.90       | 2.72 / 2.71 / 2.73    |
| rope_sin_cos (pos, freq, divisor; two calls)    | 5.15 / 6.27 / 6.24                | 3.00 / 3.65 / 3.63       | 1.72 / 1.72 / 1.72    |
| rope_freqs (theta, rope_dim 128; per row of 64) | 2090.67 / 2445.86 / 2444.88       | 203.09 / 236.60 / 236.54 | 10.29 / 10.34 / 10.34 |
| exp_slice (-20..0) [baseline]                   | 0.89 / 1.09 / 1.09                | 1.85 / 2.24 / 2.24       | 0.48 / 0.49 / 0.48    |
| exp_slice_to (-20..0) [baseline]                | 0.90 / 1.09 / 1.09                | 1.84 / 2.23 / 2.23       | 0.49 / 0.49 / 0.49    |
| exp_sub_slice (-10..10, m = 3) [baseline]       | 0.94 / 1.15 / 1.14                | 1.84 / 2.23 / 2.23       | 0.51 / 0.52 / 0.51    |
| tanh_slice (-6..6) [baseline]                   | 1.28 / 1.53 / 1.55                | 3.10 / 3.71 / 3.71       | 0.41 / 0.41 / 0.42    |
| sigmoid_slice (-6..6) [baseline]                | 1.12 / 1.31 / 1.30                | 1.91 / 2.23 / 2.23       | 0.59 / 0.59 / 0.58    |
| silu_slice (-6..6) [baseline]                   | 1.11 / 1.35 / 1.35                | 1.87 / 2.27 / 2.27       | 0.59 / 0.60 / 0.59    |
| gelu_tanh_slice (-6..6) [baseline]              | 1.77 / 2.07 / 2.06                | 4.53 / 5.28 / 5.28       | 0.39 / 0.39 / 0.39    |
| exp_slice (-20..0) [avx2]                       | 0.90 / 1.08 / 1.08                | 1.85 / 2.24 / 2.24       | 0.49 / 0.48 / 0.48    |
| exp_slice_to (-20..0) [avx2]                    | 0.90 / 1.09 / 1.08                | 1.84 / 2.23 / 2.23       | 0.49 / 0.49 / 0.49    |
| exp_sub_slice (-10..10, m = 3) [avx2]           | 0.94 / 1.14 / 1.14                | 1.84 / 2.23 / 2.23       | 0.51 / 0.51 / 0.51    |
| tanh_slice (-6..6) [avx2]                       | 1.21 / 1.48 / 1.45                | 3.06 / 3.71 / 3.71       | 0.39 / 0.40 / 0.39    |
| sigmoid_slice (-6..6) [avx2]                    | 1.06 / 1.23 / 1.22                | 1.91 / 2.23 / 2.23       | 0.55 / 0.55 / 0.55    |
| silu_slice (-6..6) [avx2]                       | 1.02 / 1.23 / 1.23                | 1.87 / 2.27 / 2.27       | 0.54 / 0.54 / 0.54    |
| gelu_tanh_slice (-6..6) [avx2]                  | 1.43 / 1.68 / 1.68                | 4.55 / 5.30 / 5.30       | 0.32 / 0.32 / 0.32    |
| exp_slice (-20..0) [avx512]                     | 0.93 / 1.08 / 1.08                | 1.92 / 2.24 / 2.24       | 0.48 / 0.48 / 0.48    |
| exp_slice_to (-20..0) [avx512]                  | 0.89 / 1.08 / 1.08                | 1.84 / 2.23 / 2.23       | 0.49 / 0.49 / 0.49    |
| exp_sub_slice (-10..10, m = 3) [avx512]         | 0.94 / 1.12 / 1.14                | 1.84 / 2.20 / 2.23       | 0.51 / 0.51 / 0.51    |
| tanh_slice (-6..6) [avx512]                     | 1.19 / 1.42 / 1.45                | 3.06 / 3.59 / 3.69       | 0.39 / 0.40 / 0.39    |
| sigmoid_slice (-6..6) [avx512]                  | 1.06 / 1.20 / 1.19                | 1.91 / 2.11 / 2.17       | 0.55 / 0.57 / 0.55    |
| silu_slice (-6..6) [avx512]                     | 1.02 / 1.18 / 1.18                | 1.87 / 2.12 / 2.18       | 0.54 / 0.56 / 0.54    |
| gelu_tanh_slice (-6..6) [avx512]                | 1.44 / 1.54 / 1.57                | 4.55 / 4.87 / 5.00       | 0.32 / 0.32 / 0.32    |

### Flash row floor and `attn_nc_fa` GQA grouping on Mesa 26.3.1 (2026-12-07)

Two tuning decisions on this iGPU (Vulkan1 on the RX 9060 XT box), both from one
script run on 2026-12-07 (`~/infr-logs/remeasure/step2.sh`, the `ncfa` and
`minrows` parts, between 11:24 and 14:41 +08:00). Decisions: the row
`radv-igpu-flash-min-rows` (`attn_flash.min_rows` = 24 on every RADV iGPU) was
deleted (`d09859d6`), so the default 8-row floor applies; `attn_nc_fa.gqa_heads`
gets no row.

Setup: release build of `main` at `7fca4085`, `--dev Vulkan1` (the Ryzen 5 7600
iGPU, Mesa RADV 26.3.1, kernel 7.3.7-arch1-1), under `agent-lock perf`,
`unsloth/Qwen3-1.7B-GGUF` and `unsloth/Qwen3-8B-GGUF`, both `Q4_K_M`, the
default `llama-bench` workload. Each run:

```sh
INFR_TUNE=<param>=<value> infr --config <empty file> bench <model> <cell> --dev Vulkan1 --json
```

Before every run the script waited for the 1-minute load below 1.0, VRAM in use
below 1 GiB (read from the RX 9060 XT), the RX 9060 XT's junction below 50 °C
and the CPU Tctl below 60 °C. The junction column is therefore the idle discrete
card's, beside this iGPU's runs; Tctl is the CPU's, the die the iGPU shares.
Each figure is one run's `avg_ts`, in run order; "rep range" is the lowest to
highest of all that cell's reps.

**`attn_flash.min_rows`** (`24` is what the deleted row set, `8` the default).
`-p P -n 0 -d 8192 -r 3` at P = 8 and 16 on Qwen3-1.7B, three alternated pairs
per shape in the orders `24 8`, `8 24`, `24 8`, with the warm-up rep kept. The
ratio is `8` over `24`.

| Cell                  | Arm  | t/s per run           |  mean |  vs 24 | rep range      | load at start | junction start → end (°C) | Tctl start → end (°C) |
| --------------------- | ---- | --------------------- | ----: | -----: | -------------- | ------------- | ------------------------- | --------------------- |
| Qwen3-1.7B pp8 d8192  | `24` | 11.97 / 12.14 / 12.25 | 12.12 |      — | 11.78 to 12.29 | 0.04 to 0.13  | 40 to 41 → 40 to 41       | 58 to 59 → 59 to 60   |
| Qwen3-1.7B pp8 d8192  | `8`  | 13.40 / 13.32 / 13.13 | 13.28 |  +9.6% | 13.00 to 13.51 | 0.04 to 0.24  | 40 → 40                   | 59 → 59 to 60         |
| Qwen3-1.7B pp16 d8192 | `24` | 26.44 / 26.40 / 26.90 | 26.58 |      — | 26.36 to 26.95 | 0.06 to 0.20  | 40 to 41 → 41             | 58 to 59 → 59 to 60   |
| Qwen3-1.7B pp16 d8192 | `8`  | 33.40 / 33.50 / 33.71 | 33.54 | +26.2% | 33.32 to 33.76 | 0.15 to 0.23  | 40 to 41 → 41             | 58 to 59 → 59         |

The ranges do not overlap at either shape. A profile of Qwen3-1.7B pp16 at d8192
(`INFR_PROF_OPS=1`, `-r 1`, `probe2.sh`) confirmed the dispatches: `24` ran
`attn_partial_mrows_c256_bda` and `attn_combine` (12 each), `8` ran
`attn_nc_fa_hd128_g2` (12). The row's own evidence (2026-12-03, `7a706517`, one
pair per shape, before `attn_nc_fa`'s two-head build) read the other way, pp8
14.7 → 10.6 and pp16 31.6 → 24.4 t/s for 8 against 24, and no longer holds. The
9950X3D iGPU gives the same answer
([`raphael-radv-ddr5-6000-64gb.md`](raphael-radv-ddr5-6000-64gb.md)). The
decision follows the two iGPUs measured: 8 wins on both, so the row is gone and
the default stands for every RADV iGPU.

**`attn_nc_fa.gqa_heads`** (default `2`, the `_g2` build; `1` is
`attn_nc_fa_hd128` and `4` the `_g4` build, and every arm was pinned with
`INFR_TUNE`, `4` runs `_g2` on a model with two query heads per kv head, as
probed on Qwen3-0.6B). `-p 512 -n 0 -d D -r 2` at d0 and d4096, two rounds per
cell, the second in reverse arm order (Qwen3-1.7B: `1 2` then `2 1`; Qwen3-8B:
`1 2 4` then `4 2 1`). The ratio is the arm's mean over the pinned `1` arm's
mean, the one-head baseline; `2` is what the default runs.

| Cell                   | Arm | t/s per run     |   mean |  vs 1 | rep range        | load at start | junction start → end (°C) | Tctl start → end (°C) |
| ---------------------- | --- | --------------- | -----: | ----: | ---------------- | ------------- | ------------------------- | --------------------- |
| Qwen3-1.7B pp512 d0    | `1` | 211.10 / 212.50 | 211.80 |     — | 210.92 to 212.59 | 0.11 to 0.16  | 48 to 49 → 49             | 56 to 59 → 58 to 59   |
| Qwen3-1.7B pp512 d0    | `2` | 211.35 / 203.93 | 207.64 | −2.0% | 203.83 to 211.44 | 0.13 to 0.14  | 49 → 49                   | 58 to 59 → 59         |
| Qwen3-8B pp512 d0      | `1` | 44.07 / 44.14   |  44.11 |     — | 44.04 to 44.17   | 0.10 to 0.20  | 43 to 49 → 43 to 48       | 58 to 59 → 60         |
| Qwen3-8B pp512 d0      | `2` | 44.29 / 44.28   |  44.28 | +0.4% | 44.27 to 44.30   | 0.09 to 0.50  | 44 to 47 → 44 to 46       | 58 → 60               |
| Qwen3-8B pp512 d0      | `4` | 44.03 / 44.11   |  44.07 | −0.1% | 44.01 to 44.11   | 0.18 to 0.38  | 45 → 44 to 45             | 58 to 59 → 60         |
| Qwen3-1.7B pp512 d4096 | `1` | 84.34 / 83.78   |  84.06 |     — | 83.72 to 84.35   | 0.43 to 0.59  | 41 to 43 → 41 to 42       | 59 → 59 to 60         |
| Qwen3-1.7B pp512 d4096 | `2` | 82.91 / 83.79   |  83.35 | −0.8% | 82.90 to 83.87   | 0.12 to 0.14  | 41 to 42 → 41             | 59 → 59               |
| Qwen3-8B pp512 d4096   | `1` | 24.65 / 24.75   |  24.70 |     — | 24.65 to 24.76   | 0.15 to 0.92  | 41 → 40 to 41             | 58 to 59 → 60         |
| Qwen3-8B pp512 d4096   | `2` | 24.79 / 24.77   |  24.78 | +0.3% | 24.76 to 24.79   | 0.03 to 0.24  | 40 → 40                   | 58 → 60               |
| Qwen3-8B pp512 d4096   | `4` | 24.55 / 24.60   |  24.58 | −0.5% | 24.54 to 24.60   | 0.22 to 0.33  | 40 to 41 → 40             | 58 → 60               |

Flat: every cell is within 0.8% of `1` except Qwen3-1.7B pp512 d0, where `2`
reads −2.0% from one slow run (203.93 t/s, against 211.35 in its other round)
and its rep range (203.83 to 211.44) overlaps `1`'s (210.92 to 212.59). Qwen3-8B
does not move (−0.5% to +0.4%). Dispatches (`probe2.sh` and `probe3.sh`,
`INFR_PROF_OPS=1`, `-p 512 -n 0 -d 0 -r 1`): `1` runs `attn_nc_fa_hd128`, `2`
and (on Qwen3-0.6B) `4` run `attn_nc_fa_hd128_g2`, and on Qwen3-8B `4` runs
`attn_nc_fa_hd128_g4` (73 dispatches). The default `2` stays, since `1`, `2` and
`4` are level here, and no row is added; `4` stays behind `attn_nc_fa.gqa_heads`
under the keep-a-correct-kernel rule.

## Earlier point measurements

### Attention at depth against llama.cpp (2026-12-01)

Moved from [`../vulkan-long-context.md`](../vulkan-long-context.md), whose
"Setup" this run shares: Mesa RADV 25.3.5, Arch Linux; infr a release build at
`cf9a274b`, llama.cpp's `llama-bench` built with Vulkan at `db11654`; each tool
with its own defaults:

- infr, prefill and decode run separately:
  `infr --config <empty file> bench --dev Vulkan1 MODEL -p 512 -n 0 -d D -r 3`
  and
  `infr --config <empty file> bench --dev Vulkan1 MODEL -p 0 -n 64 -d D -r 3`
  (f16 KV; decode on the model's own tokens at this build, the same work as
  random ids for a dense model);
- llama.cpp: `llama-bench -m GGUF -dev Vulkan1 -ngl 99 -p 512 -n 64 -d D -r 3`
  (ubatch 512, f16 KV, `-fa` auto).

`-r 1` at d32768 (below). Runs were serialized by hand, with no `agent-lock` on
this box; clocks and temperatures were not recorded.

Qwen3-1.7B Q4_K_M only. The Ryzen 5 7600's iGPU (RDNA2, 2 CUs, no usable
cooperative matrix) as Vulkan1, under the same driver and builds. It ran three
alternated rounds at d0 and d8192; each cell there is the mean of the three
rounds' 3-rep averages, in t/s, with the range across rounds.

d32768 ran one round of one rep per tool. infr fills the cache at about 12 t/s
here, so each infr run took about 45 minutes (47.6 for pp, 46.5 for tg, from the
logs' timestamps). llama-bench's whole d32768 cell, fill, pp512 and tg64
together, took 9.5 minutes. So on this device infr's depth fill is at least
about five times slower than llama.cpp's, a gap of its own beside the timed
cells.

| Depth | pp512 infr          | pp512 llama.cpp     | infr/llama | tg64 infr        | tg64 llama.cpp   | infr/llama |
| ----- | ------------------- | ------------------- | ---------- | ---------------- | ---------------- | ---------- |
| 0     | 219.0 (218.4–219.4) | 233.6 (233.5–233.6) | −6.3%      | 21.6 (21.5–21.7) | 23.5 (23.5–23.5) | −8.2%      |
| 8192  | 49.7 (49.1–50.3)    | 97.4 (97.4–97.4)    | −49.0%     | 11.4 (11.3–11.4) | 14.4 (14.4–14.4) | −21.1%     |
| 32768 | 11.5                | 33.3                | −65.5%     | 4.5              | 6.7              | −32.8%     |

At d0 and d8192 llama.cpp was ahead in all three rounds.

**The prefill chunk differs, by design.** infr prefilled in 128-row chunks at
every depth, d0 included; `llama-bench` used its 512-row default.

- 128 rows is infr's default chunk on an integrated GPU (`default_ubatch_rows`
  in `infr-llama`'s seam). It keeps each command buffer under the GPU watchdog's
  timeout, rather than being a clamp at depth.
- The pp cells are therefore infr as it runs on this device, not the same chunk
  as llama.cpp's.
- A forced `-ub 512` row at d32768 would compare the same chunk. It was not run:
  it needs another 45-minute fill, and it risks the watchdog this default
  avoids. At d8192 it was run, and the chunk height does not matter there (see
  "The chunk height", below).
- The submit splitter was armed throughout: 128, 50 to 54 and 16 dispatches a
  submit at d0, d8192 and d32768.

**Where the time goes at d32768** (the profile commands of
[`../vulkan-long-context.md`](../vulkan-long-context.md), "Where the time goes
(RX 9060 XT)", on Vulkan1):

- **Prefill:** 44.3 s of device time. `attn_nc_fa_hd128` takes 95.2% of it, at
  377 ms a dispatch over 112 dispatches (4 chunks × 28 layers). That matches the
  figure in B-LONG-CONTEXT-AUDIT item 2: the non-coopmat flash kernel accounts
  for the gap here, since infr's other prefill work is 2.1 s against llama.cpp's
  15.4 s total. Part of its time may come from the 128-row chunk rather than the
  kernel alone: each chunk re-reads the whole 32K K/V prefix, four times for 512
  rows, where llama.cpp reads it once. At d8192 a `-ub 512` row separated the
  two: the chunk height does not matter, the kernel does (see "The chunk
  height", below); d32768 was not run.
- **Decode:** 14.0 s for 64 tokens, which is 219 ms a token. That run, profiled
  and with replay off, timed 4.1 t/s (244 ms); the unprofiled run above timed
  222 ms. `attn_decode` takes 77.3%, at 6.0 ms a layer per token. That is about
  22 GB/s for one layer's 134 MB of K and V. Over 28 layers it is 168 ms a
  token, more than llama.cpp's whole token (150 ms; 6.65 t/s from its jsonl).
  Whether the per-query-head read seen on the 9060 XT (2 query heads per KV head
  here) is the cause is an inference, not shown: 22 GB/s is well below the
  memory bandwidth this iGPU shares with the CPU. A fix that shares the read
  across a KV group would reach this path too.

### The chunk height (2026-12-01)

Moved from [`../vulkan-long-context.md`](../vulkan-long-context.md), "Flash
prefill at depth: what limits the kernel", whose release build (`440c828e`),
driver (Mesa RADV 25.3.5), model (Qwen3-1.7B Q4_K_M pp512) and command this
shares, on Vulkan1. The default arm, then the 512-row arm (the source names it
by `INFR_UBATCH=512` on the same command):

```sh
INFR_PROF_OPS=1 infr --config <empty file> bench --dev Vulkan1 \
  unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d 8192 -r 1
INFR_PROF_OPS=1 INFR_UBATCH=512 infr --config <empty file> bench --dev Vulkan1 \
  unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d 8192 -r 1
```

At d8192, the iGPU's default 128-row chunk against `INFR_UBATCH=512`, one run of
one rep each (not the two passes the topic doc's RX 9060 XT figures took):
`attn_nc_fa_hd128` took 8.09 s over 112 dispatches against 8.24 s over 28, and
pp512 49.7 against 48.4 t/s. Re-reading the K/V prefix once per 128-row chunk
costs nothing measurable there; the kernel's own rate is the gap. With one run
each, a difference of a few percent would not show. d32768 was not run.

### Memory placement and upload mode (2026-12-02)

Moved from [`../vulkan-uma-memory.md`](../vulkan-uma-memory.md), whose "The
probe" says what each arm does.

The Ryzen 5 7600's iGPU under RADV (Mesa 25.3.5, Arch Linux), as Vulkan1.
`INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib uma_probe -- --ignored --nocapture`
was run at `93f4ce23` on an idle card, 512 MiB per arm, and the figures are
medians over 5 timed rounds after one warm-up.

The memory types differ from the AMD Windows driver's in one way that matters.
The device-local host-visible type covers the whole 10.49 GiB device-local heap,
where the Windows driver has a 256 MiB window. gpu-allocator puts weights in
type 0 and the staging ring (`CpuToGpu`) in type 3.

| Type | Flags                                                          | Heap                         |
| ---- | -------------------------------------------------------------- | ---------------------------- |
| 0, 1 | `DEVICE_LOCAL`                                                 | 1: 10.49 GiB, `DEVICE_LOCAL` |
| 2    | `HOST_VISIBLE \| HOST_COHERENT`                                | 0: 5.24 GiB                  |
| 3, 4 | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`                | 1: 10.49 GiB, `DEVICE_LOCAL` |
| 5, 6 | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED`                 | 0: 5.24 GiB                  |
| 7–10 | the AMD device-coherent / uncached variants of the types above | as above                     |

The first arm's checksum read is 54 to 57 GB/s at 64 to 4096 workgroups.

| Arm                         | Type, heap | Fill GB/s | Read GB/s (spread) | int8 GEMV µs: 4096², up, down | f32 GEMV µs: 4096², up, down | Integrity |
| --------------------------- | ---------- | --------: | -----------------: | ----------------------------- | ---------------------------- | --------- |
| `device_local/staged_today` | 0 (ring 3) |     13.05 |          49.0 (4%) | 364.0, 968.1, 1622.7          | 1760.1, 5261.1, 5526.4       | ok        |
| `device_local/staged`       | 0 (ring 2) |     13.23 |          50.9 (4%) | 370.0, 970.9, 1609.4          | 1767.7, 5227.5, 5534.5       | ok        |
| `device_local/direct`       | 3, heap 1  |     19.65 |          53.7 (2%) | 368.9, 978.9, 1604.1          | 1774.5, 5237.9, 5522.1       | ok        |
| `system/uncached`           | 2, heap 0  |     28.24 |          54.3 (3%) | 363.1, 962.0, 1603.3          | 1755.3, 5239.6, 5518.9       | ok        |
| `system/cached`             | 5, heap 0  |     19.67 |          54.0 (3%) | 366.8, 968.4, 1614.1          | 1768.4, 5243.5, 5526.8       | ok        |
| `system/import_anon_t5`     | 5, heap 0  |   11.20 ¹ |          50.8 (4%) | 399.1, 1101.3, 1734.2         | 1825.6, 5403.0, 5746.8       | ok        |

¹ One fill: allocation and memcpy took 45 ms, the import 3.3 ms.

Integrity:

- Every arm's checksum read matched, 5 of 5.
- Every GEMV was bit-identical to `device_local/staged_today`.
- The one-shot 40 MiB upload round trip came back right 20 of 20
  (B-IGPU-STAGED-UPLOAD-CORRUPT).

`system/import_file` was skipped. Importing the read-only file map and the
copy-on-write map failed with "allocate_memory(import, type 5): An unknown error
has occurred", and the foreign-pointer import failed with
`ERROR_INVALID_EXTERNAL_HANDLE`.

**Under RADV, placing weights in system memory costs the iGPU nothing.**
`system/uncached` and `system/cached` read at 54 GB/s, within the spread of the
device-local arms (49 to 54). Every GEMV is within about 1% of the device-local
reference. The imported allocation is the exception: it is 3 to 4% slower on the
f32 GEMVs and 7 to 14% slower on the int8 ones.

That is unlike the AMD Windows driver on the same iGPU model, a separate machine
([`../vulkan-uma-memory.md`](../vulkan-uma-memory.md), "Raphael iGPU, AMD
Windows driver"). There, system memory read at 23 to 35 GB/s against 62.6
device-local, and the int8 GEMVs were 1.6 to 3.4 times slower. RADV's
device-local reads (49 to 54 GB/s) are themselves below the Windows driver's
62.6.

So under RADV plan 25 S4's `system` placement costs no speed, and it fills
faster (28.2 GB/s against 13.1 through today's ring). It has two limits on this
box:

- **Size.** The system heap is heap 0, 5.24 GiB, half the device-local heap, so
  a `system` default caps the weights it can hold. The heap sizes follow the RAM
  and the carveout; [`docs/backends/igpu.md`](../../backends/igpu.md)'s table
  came from another configuration.
- **No zero copy.** Importing a file mapping, which plan 25 S5's zero-copy load
  needs, is refused under RADV, both read-only and copy-on-write. Only an
  anonymous allocation imports, and that is 3 to 14% slower.

So `system` could be RADV's default for weights that fit heap 0, with
`device_local` past it. Under the AMD Windows driver it stays off. Only this one
RADV iGPU was measured.

### `infr bench -d` refill cost (`backlog.md` B-BENCH-DEPTH-REFILL, 2026-11-30)

Copied from the backlog entry, which stays there; driver version not stated in
the source. `main` at `4d1ec6f5`, Qwen3-1.7B Q4_K_M, `-p 512 -n 0 -d 8192`, two
alternated pairs: `-r 1` took 210.5 and 211.0 s, `-r 2` 315.7 and 316.3 s, one
rep about 105 s.

### Backend-drop usage lag (`backlog.md` B-SHARED-VK-FOLLOWUPS, 2026-11-30)

Copied from the backlog entry, which stays there; Mesa RADV 25.3.5. With the
shared `VkInstance`, the dropped backend's 52 MiB was still counted at the next
backend's first reading in 4 of 5 runs, gone 100 ms later, against one 4 MiB
blip in 5 runs on `main`. With `fill_to` settling the room it sizes on,
`a_pooled_buffer_in_an_open_block_is_admitted_below_its_size` passed 11 of 11
isolated runs, and the settle saw a first reading 64 to 70 MiB below the settled
room in 9 of them.
