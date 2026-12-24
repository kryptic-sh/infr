# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — Mesa RADV

| Row                  | Value                                                                                                                                                     |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                                                                |
| Device memory        | carve-out 2048 MiB (`amdgpu` reports `VRAM RAM=2048M`); device-local heap size not recorded                                                               |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                              |
| Driver               | Mesa RADV, 26.3.2 on 2026-12-20 (`vulkaninfo --summary`); 26.3.1 installed on 2026-12-07; the version of each entry below is in the entry or not recorded |
| OS                   | Linux (Arch), kernel `7.3.9-arch1-1` (2026-12-20; `7.3.8-arch1-1` on 2026-12-17; `7.3.7-arch1-1` on 2026-12-07)                                           |
| Owner                | the 9950X3D PC, Linux                                                                                                                                     |
| Last full sweep      | partial (`Qwen3-0.6B` shallow + `@d16k`, `Qwen3-1.7B` shallow), 2026-12-17 at `d05d32ad` (release); llama.cpp `1579b02545` (`-ngl 99 -fa 1`)              |

## Summary table

| Model             | Quant  | Shape                                                                     | infr t/s | llama.cpp t/s | infr/llama | Run |
| ----------------- | ------ | ------------------------------------------------------------------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B        | Q4_K_M | pp512@d0                                                                  |      622 |           640 |       0.97 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg128@d0                                                                  |       85 |            67 |       1.27 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp2@d0                                                                    |      203 |           119 |       1.71 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d0                                                                    |      285 |           165 |       1.72 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp8@d0                                                                    |      355 |           202 |       1.76 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp16@d0                                                                   |      281 |           282 |       1.00 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg64@d4k                                                                  |       43 |            41 |       1.04 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d4k                                                                   |       64 |            92 |       0.69 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp512@d16k                                                                |       61 |            79 |       0.77 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg128@d16k                                                                |       18 |            17 |       1.05 | 1   |
| Qwen3-0.6B        | Q4_K_M | every other required shape (first prompt, remaining `@d16k`, `@d32k`)     |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp512@d0                                                                  |      243 |           251 |       0.97 | 1   |
| Qwen3-1.7B        | Q4_K_M | tg128@d0                                                                  |       34 |            30 |       1.14 | 1   |
| Qwen3-1.7B        | Q4_K_M | tg64@d4k                                                                  |       24 |            23 |       1.04 | 1   |
| Qwen3-1.7B        | Q4_K_M | pp4@d4k                                                                   |       46 |            49 |       0.94 | 1   |
| Qwen3-1.7B        | Q4_K_M | every other required shape (`pp2`–`pp16@d0`, first prompt, `@d16k`/`32k`) |     owed |          owed |       owed | —   |
| ERNIE-4.5-0.3B-PT | F16    | every required shape                                                      |     owed |          owed |       owed | —   |

### Runs

1. **2026-12-17, ABBA sweep, Qwen3-0.6B (shallow + `@d16k`) and Qwen3-1.7B
   (shallow).**
   - infr: release at `d05d32ad`.
   - llama.cpp: `1579b02545`, `/usr/bin/llama-bench` (Arch system Vulkan build,
     `-ngl 99 -fa 1`).
   - Driver: Mesa RADV 26.3.1, `--dev Vulkan1` (Ryzen 9 9950X3D iGPU); kernel
     `7.3.8-arch1-1`.
   - Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` and
     `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`.
   - Command: `infr bench <model> --dev Vulkan1 -p P -n N -d D -r 3 --json` vs
     `llama-bench -m <file> -dev Vulkan1 -ngl 99 -fa 1 -p P -n N -d D -r 3 -o json`.
   - Arm order: ABBA (`infr`, `llama-bench`, `llama-bench`, `infr`, 2 rounds per
     arm per cell). Reps: `-r 3` each.
   - Load: under `gatr perf`, 1-minute load 0.28 at start to 0.35 at end.
   - Ubatch: `infr` `ubatch=128` on all cells (`submit_cap=128`, except `66` on
     `pp512@d16k` and `68` on `tg128@d16k`); `llama-bench` `n_ubatch=512`,
     `n_batch=2048`.
   - KV dtype: `kv_k: f16, kv_v: f16` on all cells.

   | Cell                  | infr rounds (t/s) | llama.cpp rounds (t/s) | ratio |
   | --------------------- | ----------------- | ---------------------- | ----: |
   | Qwen3-0.6B pp512@d0   | 620.76 / 622.26   | 640.23 / 640.18        | 0.971 |
   | Qwen3-0.6B tg128@d0   | 84.91 / 85.06     | 66.84 / 66.85          | 1.271 |
   | Qwen3-0.6B pp2@d0     | 207.24 / 198.89   | 118.93 / 119.11        | 1.706 |
   | Qwen3-0.6B pp4@d0     | 285.02 / 285.15   | 165.31 / 165.44        | 1.724 |
   | Qwen3-0.6B pp8@d0     | 355.36 / 355.18   | 202.75 / 202.08        | 1.755 |
   | Qwen3-0.6B pp16@d0    | 280.88 / 281.14   | 281.67 / 282.09        | 0.997 |
   | Qwen3-0.6B tg64@d4k   | 42.49 / 42.51     | 40.93 / 40.93          | 1.038 |
   | Qwen3-0.6B pp4@d4k    | 63.91 / 63.79     | 92.02 / 92.24          | 0.693 |
   | Qwen3-0.6B pp512@d16k | 60.77 / 60.85     | 78.56 / 78.58          | 0.774 |
   | Qwen3-0.6B tg128@d16k | 18.26 / 18.23     | 17.41 / 17.46          | 1.046 |
   | Qwen3-1.7B pp512@d0   | 242.53 / 242.53   | 251.08 / 251.22        | 0.966 |
   | Qwen3-1.7B tg128@d0   | 34.13 / 34.16     | 30.03 / 30.03          | 1.137 |
   | Qwen3-1.7B tg64@d4k   | 24.34 / 24.33     | 23.33 / 23.33          | 1.043 |
   | Qwen3-1.7B pp4@d4k    | 45.82 / 45.91     | 48.69 / 48.84          | 0.941 |

The cells still owed:
[`tunable-shape-cells-behind`](../../backlog/tunable-shape-cells-behind.md).

## Dated A/Bs

### 2026-12-20: `attn_mrows.min_rows` A/B (Qwen3-0.6B, partial)

- Tree: release build of `c9230ca6`.
- Device and driver: `Vulkan1` (2 CUs), Mesa 26.3.2 RADV
  (`vulkaninfo --summary`), kernel `7.3.9-arch1-1`.
- Model: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.
- Command:
  `infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev Vulkan1 -p P -d D -r 3 --ctx 33280 --json --set kernels.vulkan.tune.attn_mrows.min_rows=N`,
  `N` in {12, 2}, `attn_mrows.min_kv` at its default 8192.
- Arms: at pp2 to pp4, `12` never admits the batched tier and `2` always does,
  so this is the per-row route against the batched tier.
- Arm order: `12, 2, 2, 12` per cell.
- Reps: `-r 3`; each reading is the 3-rep mean. Ubatch 128.
- Load: under `gatr perf`, 1-minute load 0.93 at start and 0.23 at end.
- Partial: stopped after 20 of 48 planned runs. Not run: `pp4@d32768` on
  Qwen3-0.6B, and all of Qwen3-1.7B.
- Raw file: none in the repository.

| Model (Q4_K_M) | Shape      | 12 (default) runs (mean) t/s | 2 runs (mean) t/s     | 2/12  |
| -------------- | ---------- | ---------------------------- | --------------------- | ----- |
| Qwen3-0.6B     | pp2@d16384 | 17.07 / 17.18 (17.12)        | 12.76 / 12.74 (12.75) | 0.745 |
| Qwen3-0.6B     | pp3@d16384 | 17.38 / 17.50 (17.44)        | 18.87 / 18.78 (18.83) | 1.079 |
| Qwen3-0.6B     | pp4@d16384 | 17.31 / 17.28 (17.30)        | 24.55 / 24.57 (24.56) | 1.420 |
| Qwen3-0.6B     | pp2@d32768 | 6.74 / 6.75 (6.75)           | 5.44 / 5.44 (5.44)    | 0.807 |
| Qwen3-0.6B     | pp3@d32768 | 7.35 / 7.37 (7.36)           | 8.07 / 8.08 (8.07)    | 1.097 |

Verdict: the batched tier loses at pp2 (0.745, 0.807) and wins at pp3 (1.079,
1.097) and pp4@d16384 (1.420), which points at `min_rows = 3` (`3` runs `12`'s
route at pp2 and `2`'s at pp3 and up; not run as an arm); the default `12`
stands, no row yet (partial)
([`../../kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-17: `attn_split.rows_x` A/B

- Tree: `main` (`0c578d35`) + Plan 27 S6 (`attn_split.rows_x`), release build.
- Device and driver: `Vulkan1` (2 CUs), Mesa RADV 26.3.1.
- Model: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.
- Command:
  `INFR_TUNE=attn_split.rows_x=false|true infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev Vulkan1 -p P -n 0 -d D -r 3 --json`.
- Arm order: ABBA (`false true true false`, 2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.43 at start to 0.00 at end.
- Parity: bit-identical on `attn_partial_rows_x_matches_bitwise`.

| Cell                  | `false` runs (mean) t/s | `true` runs (mean) t/s | `true/false` |
| --------------------- | ----------------------- | ---------------------- | -----------: |
| Qwen3-0.6B pp2@d4096  | 48.83 / 48.78 (48.81)   | 55.93 / 55.87 (55.90)  |        1.145 |
| Qwen3-0.6B pp4@d4096  | 52.58 / 52.55 (52.57)   | 63.68 / 63.66 (63.67)  |        1.211 |
| Qwen3-0.6B pp8@d4096  | 54.77 / 54.92 (54.85)   | 71.36 / 71.25 (71.31)  |        1.300 |
| Qwen3-0.6B pp4@d16384 | 16.36 / 16.27 (16.32)   | 17.15 / 17.08 (17.12)  |        1.049 |

Verdict: `true` wins 4/4 cells by `+4.9%` to `+30.0%`; backs
`radv-rdna2-integrated-attn-split-rows-x`
([`../../kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-17: `mmv_mrow.min_elems` and `mmv_mrow.min_m` A/B

- Tree: release build of `4318159e`.
- Device and driver: `Vulkan1` (2 CUs), Mesa 26.3.1 RADV.
- Models: `Qwen3-0.6B` and `Qwen3-1.7B` (`Q4_K_M`).
- Command: `INFR_TUNE=mmv_mrow.min_elems=8388608,mmv_mrow.min_m=3` against
  `INFR_TUNE=mmv_mrow.min_elems=0,mmv_mrow.min_m=2` with
  `infr bench <model> --dev Vulkan1 -p P -n 0 [-d D] -r 3 --json`.
- Arm order: ABBA (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.64 at start.

| Cell                 | `8M / 3` runs (mean) t/s | `0 / 2` runs (mean) t/s  | `new/old` |
| -------------------- | ------------------------ | ------------------------ | --------: |
| Qwen3-0.6B pp2@d0    | 36.57 / 36.52 (36.55)    | 207.50 / 207.85 (207.68) |     5.683 |
| Qwen3-1.7B pp2@d0    | 10.78 / 10.74 (10.76)    | 75.01 / 75.04 (75.03)    |     6.973 |
| Qwen3-0.6B pp4@d0    | 37.35 / 37.37 (37.36)    | 283.32 / 283.14 (283.23) |     7.581 |
| Qwen3-1.7B pp4@d0    | 33.83 / 33.76 (33.80)    | 103.48 / 103.42 (103.45) |     3.061 |
| Qwen3-0.6B pp8@d0    | 37.52 / 37.52 (37.52)    | 355.60 / 354.64 (355.12) |     9.465 |
| Qwen3-1.7B pp8@d0    | 36.94 / 36.95 (36.95)    | 132.05 / 131.94 (132.00) |     3.573 |
| Qwen3-0.6B pp4@d4096 | 23.62 / 23.64 (23.63)    | 52.59 / 52.60 (52.59)    |     2.226 |
| Qwen3-0.6B pp8@d4096 | 23.78 / 23.76 (23.77)    | 54.84 / 54.87 (54.86)    |     2.308 |

Verdict: `0 / 2` wins 8/8 cells by 2.23x to 9.47x (+122.6% to +846.5%); backs
promoting `mmv_mrow.min_elems = 0` and `mmv_mrow.min_m = 2` to cross-tier
defaults.

### 2026-12-17: `mmv_mw.min_elems` A/B

- Tree: release build of `4318159e`.
- Device and driver: `Vulkan1` (2 CUs), Mesa 26.3.1 RADV.
- Models: `Qwen3-0.6B`, `gemma-3-1b-it`, and `Qwen3-1.7B` (`Q4_K_M`).
- Command:
  `INFR_TUNE=mmv_mw.min_elems=2097152|0 infr bench <model> --dev Vulkan1 -p 0 -n 128 -r 3 --json`.
- Arm order: ABBA (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.64 at start.

| Cell                | `min_elems=2097152` runs (mean) t/s | `min_elems=0` runs (mean) t/s | `0/2M` |
| ------------------- | ----------------------------------- | ----------------------------- | -----: |
| Qwen3-0.6B tg128    | 68.93 / 68.98 (68.96)               | 85.08 / 84.91 (85.00)         |  1.233 |
| gemma-3-1b-it tg128 | 32.28 / 32.24 (32.26)               | 37.39 / 37.41 (37.40)         |  1.159 |
| Qwen3-1.7B tg128    | 34.12 / 34.07 (34.09)               | 34.06 / 34.12 (34.09)         |  1.000 |

Verdict: `+23.3%` on `Qwen3-0.6B` and `+15.9%` on `gemma-3-1b-it` (flat on
`Qwen3-1.7B`); backs promoting `mmv_mw.min_elems = 0` to the cross-tier default.

### 2026-12-10: `exl3_mmv.fuse_had`, `false` against `true`

- Tree: not recorded (the switch was added by `b6092a70`).
- Device and driver: `Vulkan1` (2 CUs), Mesa 26.3.1 RADV.
- Model: `Qwen3-0.6B-exl3` (3.0 bpw).
- Command: not recorded; the switch is
  `--set kernels.vulkan.tune.exl3_mmv.fuse_had=false|true`.
- Arm order: two ABBA blocks (`false, true, true, false` twice), so 4 runs per
  arm per cell.
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.44 at the start and 0.31 at the end.

Means, with [min to max], `t/s`; the ratio is `true / false`:

| Cell             | `fuse_had=false` | `fuse_had=true`  | `true/false` |
| ---------------- | ---------------- | ---------------- | ------------ |
| EXL3 tg128       | 8.66 [8.66-8.67] | 7.62 [7.61-7.62] | 0.879        |
| EXL3 tg128@d4096 | 7.85 [7.85-7.86] | 6.97 [6.97-6.97] | 0.888        |

Verdict: `true` loses decode here; backs the default `false` (only the row
`radv-rdna3-exl3-fuse-had`, for discrete RDNA3, sets `true`).

### 2026-12-07: `attn_flash.min_rows`, 24 against 8

- Tree: release build of `06b9254d` (`main` plus chat-only changes).
- Device and driver: `Vulkan1` = Ryzen 9 9950X3D iGPU (`RAPHAEL_MENDOCINO`),
  Mesa 26.3.1 RADV, kernel 7.3.7.
- Model: `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`.
- Command, with `P` in {8, 16}:
  `INFR_DEV=Vulkan1 INFR_TUNE=attn_flash.min_rows={24,8} infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p P -n 0 -d 8192 -r 3 --json`.
- Arm order: three alternated pairs per shape, `24 8`, `8 24`, `24 8`.
- Reps: `-r 3`; each figure is one run's `avg_ts`.
- Load: under `agent-lock perf` at load 0.03 to 0.62.
- Dispatch, profile-checked: `24` runs `attn_partial_bda` and `attn_combine`,
  `8` runs `attn_nc_fa_hd128_g2`.
- Raw file: none in the repository (measured by this page's session and reported
  to the session that made the change).

The ratio is `8` over `24`:

| Cell       | `24` t/s per run      | mean  | `8` t/s per run       | mean  | `8` vs `24` |
| ---------- | --------------------- | ----- | --------------------- | ----- | ----------- |
| pp8 d8192  | 17.49 / 17.47 / 17.55 | 17.50 | 17.91 / 17.90 / 17.93 | 17.91 | +2.3%       |
| pp16 d8192 | 35.92 / 35.83 / 36.03 | 35.93 | 42.45 / 42.34 / 42.42 | 42.40 | +18.0%      |

Verdict: 8 wins at both shapes; backs the default `attn_flash.min_rows` = 8 and
the deletion of the row `radv-igpu-flash-min-rows` (history:
[`../vulkan-long-context.md`](../vulkan-long-context.md)).
