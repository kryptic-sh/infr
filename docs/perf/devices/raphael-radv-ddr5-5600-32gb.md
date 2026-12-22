# Ryzen 5 7600 iGPU (Raphael, RDNA2, DDR5-5600 32 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                                                            |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Ryzen 5 7600 integrated GPU (Raphael, RDNA2, `RADV RAPHAEL_MENDOCINO`), 2 CUs                                                                                                                                |
| Device memory        | carve-out 512 MiB (`amdgpu` dmesg `VRAM RAM=512M`); Vulkan device-local heap 10.49 GiB (`vulkaninfo` memoryHeaps[1], 11259473920 B, `MEMORY_HEAP_DEVICE_LOCAL_BIT`); the non-device-local heap 5.24 GiB (heap 0) |
| Host                 | Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s (rated 5600; `dmidecode -t 17`), dual channel, 32 GB                                                                                                     |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; each entry below names its version (25.3.5) or says it is not stated                                                          |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07                                                                                                                                                                |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                                                                                                       |
| Last full sweep      | none yet; Qwen3-1.7B `Q4_K_M` `pp512` and `tg64` at d0, d8192 and d32768 only, 2026-12-01 at `cf9a274b` (Mesa RADV 25.3.5); llama.cpp `db11654`                                                                  |

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md). It is Vulkan1
on its machine, beside the RX 9060 XT ([`rx9060xt-radv.md`](rx9060xt-radv.md)).

## Summary table

No full sweep has been run here yet. The table holds the one run there is, on
Mesa 25.3.5, before the driver update the header names; `owed` is a shape with
no run on this iGPU. Run 1's `infr/llama` column is the source's
`infr/llama - 1`, in percent, not a ratio (the raw output was not kept).

| Model             | Quant  | Shape                      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ----------------- | ------ | -------------------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B        | Q4_K_M | every required shape       |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp512@d0                   |    219.0 |         233.6 |      −6.3% | 1   |
| Qwen3-1.7B        | Q4_K_M | tg64@d0                    |     21.6 |          23.5 |      −8.2% | 1   |
| Qwen3-1.7B        | Q4_K_M | pp512@d8k                  |     49.7 |          97.4 |     −49.0% | 1   |
| Qwen3-1.7B        | Q4_K_M | tg64@d8k                   |     11.4 |          14.4 |     −21.1% | 1   |
| Qwen3-1.7B        | Q4_K_M | pp512@d32k                 |     11.5 |          33.3 |     −65.5% | 1   |
| Qwen3-1.7B        | Q4_K_M | tg64@d32k                  |      4.5 |           6.7 |     −32.8% | 1   |
| Qwen3-1.7B        | Q4_K_M | every other required shape |     owed |          owed |       owed | —   |
| ERNIE-4.5-0.3B-PT | F16    | every required shape       |     owed |          owed |       owed | —   |

### Runs

1. **2026-12-01, attention at depth, Qwen3-1.7B `Q4_K_M` only.** Raw file: not
   recorded. The mean of three alternated rounds' 3-rep averages at d0 and
   d8192; one round of one rep per tool at d32768.
   - infr: a release build at `cf9a274b`.
   - llama.cpp: `llama-bench` built with Vulkan at `db11654` (build type not
     recorded); each tool with its own defaults.
   - Driver and device: Mesa RADV 25.3.5, Arch Linux (kernel not recorded),
     `Vulkan1` (the Ryzen 5 7600's iGPU, RDNA2, 2 CUs, no usable cooperative
     matrix).
   - Commands: infr prefill and decode run separately,
     `infr --config <empty file> bench --dev Vulkan1 MODEL -p 512 -n 0 -d D -r 3`
     and
     `infr --config <empty file> bench --dev Vulkan1 MODEL -p 0 -n 64 -d D -r 3`
     (f16 KV; decode on the model's own tokens at this build); llama.cpp,
     `llama-bench -m GGUF -dev Vulkan1 -ngl 99 -p 512 -n 64 -d D -r 3` (f16 KV,
     `-fa` auto). `-r 1` at d32768.
   - Arm order: three alternated rounds at d0 and d8192; one round at d32768.
   - Ubatch: infr 128 rows at every depth (its default on an integrated GPU),
     llama-bench its 512-row default; the submit splitter was armed throughout,
     at 128, 50 to 54 and 16 dispatches a submit at d0, d8192 and d32768.
   - Load: runs serialized by hand, with no `agent-lock` on the box; clocks and
     temperatures were not recorded.

   | Depth | pp512 infr          | pp512 llama.cpp     | infr/llama | tg64 infr        | tg64 llama.cpp   | infr/llama |
   | ----- | ------------------- | ------------------- | ---------- | ---------------- | ---------------- | ---------- |
   | 0     | 219.0 (218.4–219.4) | 233.6 (233.5–233.6) | −6.3%      | 21.6 (21.5–21.7) | 23.5 (23.5–23.5) | −8.2%      |
   | 8192  | 49.7 (49.1–50.3)    | 97.4 (97.4–97.4)    | −49.0%     | 11.4 (11.3–11.4) | 14.4 (14.4–14.4) | −21.1%     |
   | 32768 | 11.5                | 33.3                | −65.5%     | 4.5              | 6.7              | −32.8%     |

   Cells are the mean of the three rounds with the range across rounds; the
   d32768 cells are one round of one rep.

   Reading (the chunk, the d32768 profile and the fill time):
   [`../vulkan-long-context.md`](../vulkan-long-context.md), "Attention at depth
   against llama.cpp".

## Dated A/Bs

### 2026-12-07: `attn_nc_fa.gqa_heads`, `1`, `2` and `4`

- Tree: release build of `main` at `7fca4085`.
- Device and driver: `--dev Vulkan1` (the Ryzen 5 7600 iGPU, Mesa RADV 26.3.1,
  kernel 7.3.7-arch1-1); models `unsloth/Qwen3-1.7B-GGUF` and
  `unsloth/Qwen3-8B-GGUF`, both `Q4_K_M`.
- Command:
  `INFR_TUNE=attn_nc_fa.gqa_heads=<value> infr --config <empty file> bench <model> -p 512 -n 0 -d D -r 2 --dev Vulkan1 --json`
  at d0 and d4096; every arm was pinned with `INFR_TUNE` (default `2`, the `_g2`
  build; `1` is `attn_nc_fa_hd128`, `4` the `_g4` build).
- Arm order: two rounds per cell, the second in reverse arm order (Qwen3-1.7B:
  `1 2` then `2 1`; Qwen3-8B: `1 2 4` then `4 2 1`), under `agent-lock perf`.
  One run from 2026-12-07 11:24 to 14:41 +08:00 made this A/B, the
  `attn_flash.min_rows` one below and the RX 9060 XT's
  `attn_split.decode_gqa_heads` one.
- Load: before every run the script waited for the 1-minute load below 1.0, VRAM
  in use below 1 GiB (read from the RX 9060 XT), the RX 9060 XT's junction below
  50 °C and the CPU Tctl below 60 °C; the junction column is the idle discrete
  card's, Tctl the CPU's. Each figure is one run's `avg_ts`, in run order; "rep
  range" is the lowest to highest of all that cell's reps; the ratio is the
  arm's mean over the pinned `1` arm's mean.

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

Verdict: flat, every cell within 0.8% of `1` bar one slow run; backs the default
`attn_nc_fa.gqa_heads` = 2 with no row.

### 2026-12-07: `attn_flash.min_rows`, `24` against `8`

- Tree, device, driver, models, `INFR_TUNE` form and load rules as in the A/B
  above, and part of the same run.
- Command: `-p P -n 0 -d 8192 -r 3` at P = 8 and 16 on Qwen3-1.7B; `24` is what
  the deleted row `radv-igpu-flash-min-rows` set, `8` the default.
- Arm order: three alternated pairs per shape, `24 8`, `8 24`, `24 8`, with the
  warm-up rep kept.

| Cell                  | Arm  | t/s per run           |  mean |  vs 24 | rep range      | load at start | junction start → end (°C) | Tctl start → end (°C) |
| --------------------- | ---- | --------------------- | ----: | -----: | -------------- | ------------- | ------------------------- | --------------------- |
| Qwen3-1.7B pp8 d8192  | `24` | 11.97 / 12.14 / 12.25 | 12.12 |      — | 11.78 to 12.29 | 0.04 to 0.13  | 40 to 41 → 40 to 41       | 58 to 59 → 59 to 60   |
| Qwen3-1.7B pp8 d8192  | `8`  | 13.40 / 13.32 / 13.13 | 13.28 |  +9.6% | 13.00 to 13.51 | 0.04 to 0.24  | 40 → 40                   | 59 → 59 to 60         |
| Qwen3-1.7B pp16 d8192 | `24` | 26.44 / 26.40 / 26.90 | 26.58 |      — | 26.36 to 26.95 | 0.06 to 0.20  | 40 to 41 → 41             | 58 to 59 → 59 to 60   |
| Qwen3-1.7B pp16 d8192 | `8`  | 33.40 / 33.50 / 33.71 | 33.54 | +26.2% | 33.32 to 33.76 | 0.15 to 0.23  | 40 to 41 → 41             | 58 to 59 → 59         |

Verdict: `8` wins at both shapes, ranges not overlapping; backs the default
`attn_flash.min_rows` = 8 and the deletion of the row `radv-igpu-flash-min-rows`
(`d09859d6`).
