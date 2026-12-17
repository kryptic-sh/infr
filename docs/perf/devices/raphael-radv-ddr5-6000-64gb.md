# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — Mesa RADV

| Row                  | Value                                                                                                      |
| -------------------- | ---------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                 |
| Device memory        | carve-out 2048 MiB (`amdgpu` reports `VRAM RAM=2048M`); device-local heap size not recorded                |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB               |
| Driver               | Mesa RADV, 26.3.1 installed on 2026-12-07; the version of each entry below is in the entry or not recorded |
| OS                   | Linux (Arch), kernel 7.3.7-arch1-1 on 2026-12-07                                                           |
| Owner                | the 9950X3D PC, Linux                                                                                      |
| Last full sweep      | none; `Qwen3-0.6B` shallow cells only, 2026-12-12 at `c3367895`; llama.cpp `89a6a470`                      |

## Summary table

| Model             | Quant  | Shape                                                       | infr t/s | llama.cpp t/s | infr/llama | Run |
| ----------------- | ------ | ----------------------------------------------------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B        | Q4_K_M | pp512@d0                                                    |      555 |           640 |       0.87 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg128@d0                                                    |       69 |            67 |       1.03 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp2@d0                                                      |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp4@d0                                                      |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp8@d0                                                      |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp16@d0                                                     |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | tg64@d4k                                                    |       38 |            41 |       0.93 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d4k                                                     |       24 |            91 |       0.26 | 1   |
| Qwen3-0.6B        | Q4_K_M | every other required shape (first prompt, `@d16k`, `@d32k`) |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | every required shape                                        |     owed |          owed |       owed | —   |
| ERNIE-4.5-0.3B-PT | F16    | every required shape                                        |     owed |          owed |       owed | —   |

### Runs

1. **2026-12-12, shallow sweep, Qwen3-0.6B.** Raw file (not in the repository):
   `~/.cache/infr-sweep-2026-12-12/out/Vulkan1-q06.sweep.txt` on this machine;
   the ratio is the one `infr compare` printed there (two decimals).
   - infr: release at `c3367895`.
   - llama.cpp: `89a6a470` (Vulkan, static); build type not recorded.
   - Driver: Mesa 26.3.1-arch1.3 RADV, `--dev Vulkan1` (Ryzen 9 9950X3D iGPU);
     kernel at the run not recorded.
   - Model: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`, `sha256` checked.
   - Command:
     `infr compare --sweep --dev Vulkan1 -r 3 --llama-bench <llama-bench> unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.
   - Arm order: not recorded. Reps: `-r 3`.
   - Load: under one `gatr perf` lock; 1-minute load 0.73 at the start of the
     run, 0.81 after it.
   - Ubatch: not recorded.

The cells still owed, and why the rest of that run did not start:
`docs/backlog.md`, `B-TUNABLE-KERNEL-SHAPES`.

## Dated A/Bs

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
- Command:
  `INFR_TUNE=mmv_mrow.min_elems=8388608,mmv_mrow.min_m=3` against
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
