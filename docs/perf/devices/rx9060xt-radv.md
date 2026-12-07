# RX 9060 XT (RDNA4, 16 GB) — Mesa RADV

| Row                  | Value                                                                                                                             |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 9060 XT, RDNA4 (gfx1200, Navi 44), 32 CUs                                                                           |
| Device memory        | 16 GB GDDR6 (16304 MiB VRAM per `amdgpu` dmesg `VRAM RAM=16304M`); Resizable BAR on (`BAR=16384M`)                                |
| Host                 | AMD Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s, dual channel, 32 GB                                                  |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; earlier entries were on Mesa 25.3.5 and say so |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07 (6.18.9 before)                                                                 |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                        |
| Last full sweep      | none yet                                                                                                                          |

Performance figures recorded on this device. Each entry names its metric, the
model or shape, the driver version and the date, and keeps the raw number beside
any ratio (AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Summary table

No full sweep has been run here yet, so there is no table.

## What the table says

Nothing yet; see the summary table.

## Dated sweeps and A/Bs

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
