# RX 7900 XTX (RDNA3, 24 GB) — Vulkan / RADV

| Row                  | Value                                                                                                                               |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 7900 XTX, RDNA3, 96 CUs                                                                                               |
| Device memory        | 24 GB VRAM; device-local heap size under RADV not recorded                                                                          |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                        |
| Driver               | Mesa RADV 26.3.2 (`vulkaninfo --summary`)                                                                                           |
| OS                   | Linux (Arch); kernel `7.3.9-arch1-1` (2026-12-20; kernel at runs 1–3 not recorded)                                                  |
| Owner                | the 9950X3D PC, Linux                                                                                                               |
| Last full sweep      | 2026-12-12 at `c3367895` (llama.cpp `89a6a470`); deep-cell rerun 2026-12-17 at `d05d32ad` (llama.cpp `1579b02545`, `-ngl 99 -fa 1`) |

## Summary table

| Model               | Quant  | Shape                | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------------- | ------ | -------------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B          | Q4_K_M | pp512@d0             |   36,355 |        23,042 |       1.58 | 1   |
| Qwen3-0.6B          | Q4_K_M | tg128@d0             |      665 |           734 |       0.91 | 1   |
| Qwen3-0.6B          | Q4_K_M | pp2@d0               |      742 |           820 |       0.90 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp4@d0               |    1,247 |         1,466 |       0.85 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp8@d0               |    1,880 |         2,161 |       0.87 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp16@d0              |    2,490 |         2,566 |       0.97 | 3   |
| Qwen3-0.6B          | Q4_K_M | tg64@d4k             |      508 |           471 |       1.08 | 1   |
| Qwen3-0.6B          | Q4_K_M | pp4@d4k              |    1,163 |           911 |       1.28 | 1   |
| Qwen3-0.6B          | Q4_K_M | pp8k@d0              |     owed |          owed |       owed | —   |
| Qwen3-0.6B          | Q4_K_M | pp16k@d0             |   11,380 |         9,768 |       1.16 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp32k@d0             |    6,537 |         5,692 |       1.15 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp512@d16k           |    9,012 |         4,882 |       1.85 | 4   |
| Qwen3-0.6B          | Q4_K_M | pp512@d32k           |    4,625 |         2,796 |       1.65 | 4   |
| Qwen3-0.6B          | Q4_K_M | pp4k@d16k            |     owed |          owed |       owed | —   |
| Qwen3-0.6B          | Q4_K_M | pp4k@d32k            |     owed |          owed |       owed | —   |
| Qwen3-0.6B          | Q4_K_M | pp2@d16k             |      455 |           301 |       1.51 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp4@d16k             |      574 |           602 |       0.95 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp8@d16k             |      716 |           892 |       0.80 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp16@d16k            |    1,244 |         1,088 |       1.14 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp2@d32k             |      292 |           191 |       1.53 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp4@d32k             |      323 |           366 |       0.88 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp8@d32k             |      402 |           657 |       0.61 | 3   |
| Qwen3-0.6B          | Q4_K_M | pp16@d32k            |      732 |           826 |       0.89 | 3   |
| Qwen3-0.6B          | Q4_K_M | tg128@d16k           |      281 |           276 |       1.02 | 4   |
| Qwen3-0.6B          | Q4_K_M | tg128@d32k           |      177 |           174 |       1.02 | 4   |
| Qwen3-0.6B          | Q4_K_M | tg256@d16k           |      278 |           276 |       1.01 | 3   |
| Qwen3-0.6B          | Q4_K_M | tg256@d32k           |      175 |           174 |       1.00 | 3   |
| Qwen3-0.6B          | Q4_K_M | pg2048,256@d16k      |    1,753 |         1,635 |       1.07 | 3   |
| Qwen3-0.6B          | Q4_K_M | pg2048,256@d32k      |    1,073 |         1,021 |       1.05 | 3   |
| Qwen3-0.6B          | Q4_K_M | pg8192,512@d16k      |    2,225 |         2,067 |       1.08 | 3   |
| Qwen3-0.6B          | Q4_K_M | pg8192,512@d32k      |    1,425 |         1,320 |       1.08 | 3   |
| Qwen3-1.7B          | Q4_K_M | pp512@d0             |   15,270 |        11,792 |       1.29 | 1   |
| Qwen3-1.7B          | Q4_K_M | tg128@d0             |      439 |           454 |       0.97 | 1   |
| Qwen3-1.7B          | Q4_K_M | pp2@d0               |      479 |           583 |       0.82 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp4@d0               |      982 |           938 |       1.05 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp8@d0               |    1,513 |         1,579 |       0.96 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp16@d0              |    1,962 |         1,494 |       1.31 | 2   |
| Qwen3-1.7B          | Q4_K_M | tg64@d4k             |      361 |           341 |       1.06 | 1   |
| Qwen3-1.7B          | Q4_K_M | pp4@d4k              |      851 |           667 |       1.28 | 1   |
| Qwen3-1.7B          | Q4_K_M | pp8k@d0              |     owed |          owed |       owed | —   |
| Qwen3-1.7B          | Q4_K_M | pp16k@d0             |    8,305 |         6,855 |       1.21 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp32k@d0             |    5,394 |         4,566 |       1.18 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp512@d16k           |     owed |          owed |       owed | —   |
| Qwen3-1.7B          | Q4_K_M | pp512@d32k           |     owed |          owed |       owed | —   |
| Qwen3-1.7B          | Q4_K_M | pp4k@d16k            |     owed |          owed |       owed | —   |
| Qwen3-1.7B          | Q4_K_M | pp4k@d32k            |     owed |          owed |       owed | —   |
| Qwen3-1.7B          | Q4_K_M | pp2@d16k             |      354 |           236 |       1.50 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp4@d16k             |      514 |           445 |       1.16 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp8@d16k             |      619 |           774 |       0.80 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp16@d16k            |    1,077 |           780 |       1.38 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp2@d32k             |      253 |           179 |       1.42 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp4@d32k             |      300 |           332 |       0.90 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp8@d32k             |      376 |           575 |       0.65 | 2   |
| Qwen3-1.7B          | Q4_K_M | pp16@d32k            |      678 |           637 |       1.06 | 2   |
| Qwen3-1.7B          | Q4_K_M | tg256@d16k           |      226 |           224 |       1.01 | 2   |
| Qwen3-1.7B          | Q4_K_M | tg256@d32k           |      154 |           136 |       1.14 | 2   |
| Qwen3-1.7B          | Q4_K_M | pg2048,256@d16k      |    1,452 |         1,342 |       1.08 | 2   |
| Qwen3-1.7B          | Q4_K_M | pg2048,256@d32k      |      958 |           827 |       1.16 | 2   |
| Qwen3-1.7B          | Q4_K_M | pg8192,512@d16k      |    1,907 |         1,671 |       1.14 | 2   |
| Qwen3-1.7B          | Q4_K_M | pg8192,512@d32k      |    1,289 |         1,112 |       1.16 | 2   |
| Qwen3-8B            | Q4_K_M | every required shape |     owed |          owed |       owed | —   |
| ERNIE-4.5-0.3B-PT   | F16    | every required shape |     owed |          owed |       owed | —   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512@d0             |    3,883 |         4,149 |       0.94 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128@d0             |      214 |           242 |       0.88 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d0               |      224 |           284 |       0.79 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d0               |      277 |           440 |       0.63 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d0               |      435 |           548 |       0.79 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d0              |      480 |           433 |       1.11 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg64@d4k             |      182 |           200 |       0.91 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d4k              |      269 |           260 |       1.03 | 1   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16k@d0             |    2,294 |         2,494 |       0.92 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp32k@d0             |    1,517 |         1,728 |       0.88 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512@d16k           |    1,767 |         1,643 |       1.08 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp512@d32k           |    1,090 |         1,020 |       1.07 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d16k             |      131 |           156 |       0.84 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d16k             |      159 |           208 |       0.76 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d16k             |      213 |           283 |       0.75 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d16k            |      258 |           287 |       0.90 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp2@d32k             |       84 |           131 |       0.65 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp4@d32k             |      103 |           169 |       0.61 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp8@d32k             |      135 |           244 |       0.55 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pp16@d32k            |      177 |           246 |       0.72 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128@d16k           |      120 |           151 |       0.80 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg128@d32k           |       83 |           117 |       0.71 | 4   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@d16k           |      120 |           153 |       0.78 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | tg256@d32k           |       79 |           119 |       0.67 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pg2048,256@d16k      |      637 |           774 |       0.82 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pg2048,256@d32k      |      411 |           536 |       0.77 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pg8192,512@d16k      |      783 |           928 |       0.84 | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M | pg8192,512@d32k      |      469 |           653 |       0.72 | 2   |
| Qwen3-8B            | Q6_K   | pp512@d0             |    3,251 |         3,092 |       1.05 | 1   |
| Qwen3-8B            | Q6_K   | tg128@d0             |      121 |           118 |       1.02 | 1   |
| Qwen3-8B            | Q6_K   | pp2@d0               |      165 |           197 |       0.83 | 2   |
| Qwen3-8B            | Q6_K   | pp4@d0               |      398 |           362 |       1.10 | 2   |
| Qwen3-8B            | Q6_K   | pp8@d0               |      681 |           506 |       1.34 | 2   |
| Qwen3-8B            | Q6_K   | pp16@d0              |    1,078 |           504 |       2.14 | 2   |
| Qwen3-8B            | Q6_K   | tg64@d4k             |      111 |           108 |       1.03 | 1   |
| Qwen3-8B            | Q6_K   | pp4@d4k              |      297 |           230 |       1.29 | 1   |
| Qwen3-8B            | Q6_K   | pp16k@d0             |    2,109 |         2,218 |       0.95 | 2   |
| Qwen3-8B            | Q6_K   | pp32k@d0             |    1,544 |         1,688 |       0.91 | 2   |
| Qwen3-8B            | Q6_K   | pp2@d16k             |      111 |           120 |       0.92 | 2   |
| Qwen3-8B            | Q6_K   | pp4@d16k             |      188 |           206 |       0.91 | 2   |
| Qwen3-8B            | Q6_K   | pp8@d16k             |      247 |           272 |       0.91 | 2   |
| Qwen3-8B            | Q6_K   | pp16@d16k            |      440 |           271 |       1.62 | 2   |
| Qwen3-8B            | Q6_K   | pp2@d32k             |       81 |           102 |       0.79 | 2   |
| Qwen3-8B            | Q6_K   | pp4@d32k             |      107 |           176 |       0.61 | 2   |
| Qwen3-8B            | Q6_K   | pp8@d32k             |      136 |           241 |       0.56 | 2   |
| Qwen3-8B            | Q6_K   | pp16@d32k            |      285 |           240 |       1.19 | 2   |
| Qwen3-8B            | Q6_K   | tg256@d16k           |       88 |            89 |       0.99 | 2   |
| Qwen3-8B            | Q6_K   | tg256@d32k           |       60 |            72 |       0.84 | 2   |
| Qwen3-8B            | Q6_K   | pg2048,256@d16k      |      526 |           539 |       0.98 | 2   |
| Qwen3-8B            | Q6_K   | pg2048,256@d32k      |      325 |           417 |       0.78 | 2   |
| Qwen3-8B            | Q6_K   | pg8192,512@d16k      |      699 |           729 |       0.96 | 2   |
| Qwen3-8B            | Q6_K   | pg8192,512@d32k      |      429 |           551 |       0.78 | 2   |

### Runs

Raw files (not in the repository) for runs 1 to 3:
`~/.cache/infr-sweep-2026-12-12/out/` on this machine, per model
`Vulkan0-<m>.sweep.txt` (run 1), `.deep.txt` (runs 2 and 3) and `.cells.txt`,
where `m` is `q06` (Qwen3-0.6B), `q17` (1.7B), `q8` (8B) and `q30` (30B-A3B),
plus `Vulkan0-q06deep.*`, the 0.6B depth rerun (run 3) that supersedes
`Vulkan0-q06.deep.txt` (that run failed at once: it passed two model specs to a
single-model `compare`). Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`,
`unsloth/Qwen3-1.7B-GGUF:Q4_K_M`, `unsloth/Qwen3-8B-GGUF:Q6_K` and
`unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`, blobs checked against their `sha256` names.
The ratio is the one `infr compare` printed (two decimals), copied from the raw
files.

1. **2026-12-12, shallow sweep, all four models.**
   - infr: release at `c3367895`.
   - llama.cpp: `89a6a470`, `ref/llama.cpp/build-vulkan/bin/llama-bench`
     (`-DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=OFF`, release, static).
   - Driver: Mesa 26.3.1-arch1.3 RADV, `--dev Vulkan0`; kernel not recorded.
   - Command:
     `infr compare --sweep --dev Vulkan0 -r 3 --llama-bench <llama-bench> <model>`.
   - Arm order: not recorded. Reps: `-r 3`.
   - Load: each model's runs under one `gatr perf` lock; 1-minute load at the
     start in the table under run 3.
   - Ubatch: not recorded.
2. **2026-12-12, depth run, Qwen3-1.7B, Qwen3-8B Q6_K and Qwen3-30B-A3B.** Same
   builds, driver and reps as run 1; each model's runs under one `gatr perf`
   lock.
   - Command:
     `infr compare <model> --dev Vulkan0 -r 3 --gen 256 --turn 2048,256 --turn 8192,512 --llama-bench <llama-bench> --ctx 16384,32768`.
   - Arm order: not recorded.
   - Load: in the table under run 3.
   - Ubatch: each tool's default (the raw output prints `ubatch: tool-default`).
3. **2026-12-12, depth rerun, Qwen3-0.6B, taken under load and to be
   re-measured.** Same builds, driver, command, reps and ubatch as run 2, under
   its own `gatr perf` lock. It started at a 1-minute load of 9.95, which fell
   to 1.10 by the end. Its own shallow sweep (`Vulkan0-q06deep.sweep.txt`, load
   16.40 at the start and 9.95 at the end) is not used in the table: `pp512`
   35,920 vs 20,828, `tg128` 659 vs 740, `tg64@d4096` 502 vs 478, `pp4@d4096`
   1,152 vs 878 t/s. Rerun at a load below 1 (`docs/backlog.md`,
   `B-TUNABLE-KERNEL-SHAPES`).

   The 1-minute load (`/proc/loadavg`, read by the harness script before and
   after each run), runs 1 to 3:

   | Model       | Shallow sweep start (run 1) | Depth run start (runs 2, 3) | Depth run end |
   | ----------- | --------------------------: | --------------------------: | ------------: |
   | 0.6B        |                        2.52 |                        9.95 |          1.10 |
   | 1.7B        |                        1.22 |                        0.80 |          0.57 |
   | 8B Q6_K     |                        0.37 |                        0.89 |          0.32 |
   | 30B-A3B MoE |                        0.68 |                        2.17 |          0.27 |

4. **2026-12-17, deep-cell ABBA sweep, Qwen3-0.6B and Qwen3-30B-A3B.**
   - infr: release at `d05d32ad`.
   - llama.cpp: `1579b02545`, `/usr/bin/llama-bench` (Arch system Vulkan build,
     `-ngl 99 -fa 1`).
   - Driver: Mesa RADV 26.3.1, `--dev Vulkan0`; kernel `7.3.8-arch1-1`.
   - Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` and
     `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`.
   - Command: `infr bench <model> --dev Vulkan0 -p P -n N -d D -r 3 --json` vs
     `llama-bench -m <file> -dev Vulkan0 -ngl 99 -fa 1 -p P -n N -d D -r 3 -o json`.
   - Arm order: ABBA (`infr`, `llama-bench`, `llama-bench`, `infr`, 2 rounds per
     arm per cell). Reps: `-r 3` each.
   - Load: under `gatr perf`, 1-minute load 0.24 at start to 0.38 at end.
   - Ubatch: `infr` `ubatch=1024` on `Qwen3-0.6B` and `Qwen3-30B-A3B`
     (`pp512@d16k`, `pp512@d32k`, `tg128@d32k`, `pp8@d32k`), `ubatch=256` on
     `Qwen3-30B-A3B` `tg128@d16k`; `llama-bench` `n_ubatch=512`, `n_batch=2048`.
   - Placement and KV dtype: `kv_k: f16, kv_v: f16` on all cells;
     `experts_paged: 0/48` (resident in VRAM at both 16k and 32k) on all 5
     `Qwen3-30B-A3B` cells.

   | Cell                     | infr rounds (t/s) | llama.cpp rounds (t/s) | ratio |
   | ------------------------ | ----------------- | ---------------------- | ----: |
   | Qwen3-0.6B pp512@d16k    | 9054.08 / 8970.40 | 4896.04 / 4868.84      | 1.846 |
   | Qwen3-0.6B tg128@d16k    | 281.52 / 281.30   | 275.94 / 277.01        | 1.018 |
   | Qwen3-0.6B pp512@d32k    | 4639.72 / 4610.06 | 2791.66 / 2799.91      | 1.654 |
   | Qwen3-0.6B tg128@d32k    | 177.17 / 177.11   | 173.74 / 173.72        | 1.020 |
   | Qwen3-30B-A3B pp512@d16k | 1768.89 / 1765.17 | 1643.46 / 1641.70      | 1.076 |
   | Qwen3-30B-A3B tg128@d16k | 120.53 / 120.41   | 151.01 / 151.38        | 0.797 |
   | Qwen3-30B-A3B pp512@d32k | 1090.04 / 1089.89 | 1019.61 / 1019.69      | 1.069 |
   | Qwen3-30B-A3B tg128@d32k | 82.60 / 82.62     | 116.93 / 117.29        | 0.705 |
   | Qwen3-30B-A3B pp8@d32k   | 134.85 / 135.84   | 245.71 / 242.81        | 0.554 |

How far single short-turn cells reproduce, from the `.cells.txt` re-runs:
[`../benchmarking.md`](../benchmarking.md), "Short-turn cells re-run one at a
time (2026-12-12)". The analysis behind the depth rows:
[`../vulkan-long-context.md`](../vulkan-long-context.md).

## Dated A/Bs

### 2026-12-20: `attn_mrows.min_rows` A/B (Qwen3)

- Tree: release build of `c9230ca6`.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.2 (`vulkaninfo --summary`),
  kernel `7.3.9-arch1-1`.
- Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`, `unsloth/Qwen3-1.7B-GGUF:Q4_K_M` and
  `unsloth/Qwen3-8B-GGUF:Q4_K_M`.
- Command:
  `infr bench <model> --dev Vulkan0 -p P -d D -r 5 --ctx 33280 --json --set kernels.vulkan.tune.attn_mrows.min_rows=N`;
  `min_kv` stays at its default `8192`.
- Arm order: `12 4 3 2 2 3 4 12` per cell (each arm twice, mirrored); the cells
  below list each arm's two readings, first order then mirrored order.
- Paths: the tier is admitted at `kv_len >= min_kv` and `rows >= min_rows`
  (`batched_attn_ok` in `crates/infr-vulkan/src/adapter.rs`, read from the
  code), so at d0 no arm reaches the tier, at pp2 only `2` changes path (`4` and
  `3` run what `12` runs), and at pp4 arms `4`, `3` and `2` all take the same
  batched path.
- Reps: `-r 5` each; a reading is the mean of its 5 reps. Ubatch 1024.
- Load: under `gatr perf`, 1-minute load 0.93 at start to 0.60 at end.

| Model (Q4_K_M) | Shape      | `12` (default) runs (mean) t/s | `4` runs (mean) t/s      | `3` runs (mean) t/s      | `2` runs (mean) t/s      | `4/12` | `3/12` | `2/12` |
| -------------- | ---------- | ------------------------------ | ------------------------ | ------------------------ | ------------------------ | ------ | ------ | ------ |
| Qwen3-0.6B     | pp2@d0     | 679.0 / 720.8 (699.9)          | 714.6 / 722.4 (718.5)    | 716.4 / 702.6 (709.5)    | 719.0 / 718.0 (718.5)    | 1.027  | 1.014  | 1.027  |
| Qwen3-0.6B     | pp4@d0     | 1252.1 / 1349.8 (1300.9)       | 1357.1 / 1251.2 (1304.1) | 1322.5 / 1344.9 (1333.7) | 1315.7 / 1335.5 (1325.6) | 1.002  | 1.025  | 1.019  |
| Qwen3-0.6B     | pp2@d16384 | 359.4 / 375.9 (367.6)          | 341.3 / 373.5 (357.4)    | 361.4 / 313.0 (337.2)    | 228.2 / 251.2 (239.7)    | 0.972  | 0.917  | 0.652  |
| Qwen3-0.6B     | pp4@d16384 | 568.1 / 531.9 (550.0)          | 537.6 / 494.9 (516.3)    | 495.2 / 499.0 (497.1)    | 535.4 / 470.0 (502.7)    | 0.939  | 0.904  | 0.914  |
| Qwen3-0.6B     | pp2@d32768 | 261.2 / 257.5 (259.4)          | 247.7 / 279.9 (263.8)    | 228.3 / 263.7 (246.0)    | 133.7 / 133.2 (133.4)    | 1.017  | 0.949  | 0.514  |
| Qwen3-0.6B     | pp4@d32768 | 311.0 / 296.5 (303.7)          | 264.1 / 264.0 (264.0)    | 262.1 / 260.1 (261.1)    | 258.6 / 262.1 (260.3)    | 0.869  | 0.860  | 0.857  |
| Qwen3-1.7B     | pp2@d0     | 530.6 / 550.1 (540.4)          | 578.5 / 579.4 (578.9)    | 583.6 / 581.6 (582.6)    | 571.6 / 562.5 (567.1)    | 1.071  | 1.078  | 1.049  |
| Qwen3-1.7B     | pp4@d0     | 1047.1 / 1044.5 (1045.8)       | 1039.0 / 988.3 (1013.7)  | 1031.0 / 1069.9 (1050.5) | 1052.0 / 1057.2 (1054.6) | 0.969  | 1.004  | 1.008  |
| Qwen3-1.7B     | pp2@d16384 | 312.0 / 339.6 (325.8)          | 335.1 / 335.4 (335.2)    | 342.3 / 313.7 (328.0)    | 232.6 / 236.1 (234.4)    | 1.029  | 1.007  | 0.719  |
| Qwen3-1.7B     | pp4@d16384 | 469.9 / 526.9 (498.4)          | 486.9 / 453.9 (470.4)    | 404.2 / 401.7 (402.9)    | 456.8 / 424.6 (440.7)    | 0.944  | 0.808  | 0.884  |
| Qwen3-1.7B     | pp2@d32768 | 225.8 / 247.5 (236.7)          | 209.8 / 221.5 (215.7)    | 246.1 / 244.2 (245.2)    | 129.6 / 127.6 (128.6)    | 0.911  | 1.036  | 0.543  |
| Qwen3-1.7B     | pp4@d32768 | 294.4 / 288.0 (291.2)          | 243.4 / 249.8 (246.6)    | 251.1 / 251.4 (251.3)    | 252.3 / 249.6 (251.0)    | 0.847  | 0.863  | 0.862  |
| Qwen3-8B       | pp2@d0     | 243.9 / 244.0 (243.9)          | 247.9 / 244.9 (246.4)    | 246.3 / 245.2 (245.8)    | 245.4 / 244.8 (245.1)    | 1.010  | 1.007  | 1.005  |
| Qwen3-8B       | pp4@d0     | 458.6 / 445.4 (452.0)          | 459.4 / 458.5 (459.0)    | 457.1 / 441.8 (449.5)    | 458.1 / 448.2 (453.1)    | 1.015  | 0.994  | 1.002  |
| Qwen3-8B       | pp2@d16384 | 142.5 / 142.8 (142.6)          | 142.4 / 144.6 (143.5)    | 134.2 / 144.9 (139.6)    | 113.4 / 110.8 (112.1)    | 1.006  | 0.979  | 0.786  |
| Qwen3-8B       | pp4@d16384 | 204.1 / 208.8 (206.5)          | 208.5 / 209.4 (208.9)    | 208.3 / 207.9 (208.1)    | 212.8 / 211.5 (212.2)    | 1.012  | 1.008  | 1.028  |
| Qwen3-8B       | pp2@d32768 | 94.6 / 94.6 (94.6)             | 94.3 / 94.5 (94.4)       | 95.2 / 94.5 (94.8)       | 57.8 / 58.0 (57.9)       | 0.998  | 1.002  | 0.612  |
| Qwen3-8B       | pp4@d32768 | 114.0 / 114.2 (114.1)          | 109.4 / 108.6 (109.0)    | 109.8 / 109.9 (109.9)    | 109.7 / 109.4 (109.6)    | 0.956  | 0.963  | 0.961  |

Verdict: at pp2 only `2` takes the batched path and costs 21% to 49% at d16384
and d32768; at pp4 the batched path (arms `4`, `3` and `2` pooled) costs 14% at
d32768 on 0.6B and 1.7B (0.862 and 0.857) and 4% on 8B (0.960), costs 8% and 12%
at d16384 on 0.6B and 1.7B (0.919 and 0.879) and gains 2% on 8B (1.016), so the
default stays `12` on this card
([`../../kernel-tuning.md`](../../kernel-tuning.md)).

### 2026-12-20: `attn_decode.enabled` A/B (gemma-3-12b)

- Tree: release build of `b506b08d`.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.2, kernel `7.3.9-arch1-1`.
- Model: `unsloth/gemma-3-12b-it-GGUF:Q4_K_M`.
- Command:
  `infr bench <model> --dev Vulkan0 -p 0 -n 128 -d D -r 3 --ctx 33280 --json`;
  the `OFF` arm adds `--set kernels.vulkan.tune.attn_decode.enabled=false`
  (`infr tune show` confirmed it), the `ON` arm is the default.
- Arm order: ABBA per cell (`ON OFF OFF ON ON OFF OFF ON`, 4 runs per arm per
  cell).
- Reps: `-r 3` each; a run is the mean of its 3 reps.
- Load: under `gatr perf`, 1-minute load 3.26 at start (left over from the
  release build just before) to 0.38 at end.

| Cell                     | `OFF` runs (mean) t/s                 | `ON` runs (mean) t/s                  | `ON/OFF` |
| ------------------------ | ------------------------------------- | ------------------------------------- | -------: |
| gemma-3-12b tg128@d16384 | 81.63 / 81.57 / 81.56 / 81.37 (81.53) | 82.45 / 82.26 / 82.26 / 82.08 (82.26) |    1.009 |
| gemma-3-12b tg128@d32768 | 72.92 / 72.98 / 72.85 / 72.86 (72.90) | 72.95 / 72.64 / 72.94 / 73.06 (72.90) |    1.000 |

Verdict: `attn_decode` (`ON`) is `+0.9%` at d16384 and level at d32768
(`1.000x`), so the 2026-08-02 loss of 1.5% at d32768 is gone; the default stays
on ([`../vulkan-long-context.md`](../vulkan-long-context.md)).

### 2026-12-17: `attn_flash.gqa_fold` A/B

- Tree: release build of `d05d32ad` (with `radv-rdna3-flash-sg-rows` active).
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1, kernel `7.3.8-arch1-1`.
- Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`, `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`,
  and `unsloth/Qwen3-8B-GGUF:Q6_K`.
- Command:
  `INFR_TUNE=attn_flash.gqa_fold=false|true infr bench <model> --dev Vulkan0 -p P -n 0 -d D -r 3 --json`.
- Arm order: ABBA (`false true true false`, 2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.35 at start to 0.20 at end.

| Cell                       | `false` runs (mean) t/s        | `true` runs (mean) t/s         | `true/false` |
| -------------------------- | ------------------------------ | ------------------------------ | -----------: |
| Qwen3-0.6B pp512@d0        | 33231.61 / 34052.81 (33642.21) | 33325.97 / 33328.61 (33327.29) |        0.991 |
| Qwen3-0.6B pp512@d16384    | 8906.48 / 8768.96 (8837.72)    | 8784.71 / 8982.28 (8883.50)    |        1.005 |
| Qwen3-0.6B pp8@d16384      | 762.50 / 759.54 (761.02)       | 1378.30 / 1168.35 (1273.33)    |        1.673 |
| Qwen3-0.6B pp16@d16384     | 1358.60 / 1378.48 (1368.54)    | 2232.04 / 1931.12 (2081.58)    |        1.521 |
| Qwen3-0.6B pp8@d32768      | 436.25 / 425.61 (430.93)       | 963.11 / 930.45 (946.78)       |        2.197 |
| Qwen3-0.6B pp16@d32768     | 793.87 / 787.44 (790.66)       | 1313.19 / 1515.09 (1414.14)    |        1.789 |
| Qwen3-1.7B pp512@d0        | 15522.81 / 15596.24 (15559.53) | 15445.59 / 15521.56 (15483.58) |        0.995 |
| Qwen3-1.7B pp512@d16384    | 6732.91 / 6740.92 (6736.92)    | 6744.78 / 6761.60 (6753.19)    |        1.002 |
| Qwen3-1.7B pp8@d16384      | 674.94 / 679.41 (677.18)       | 1039.26 / 988.41 (1013.84)     |        1.497 |
| Qwen3-1.7B pp16@d16384     | 1119.74 / 1217.83 (1168.79)    | 1747.62 / 1648.71 (1698.17)    |        1.453 |
| Qwen3-1.7B pp8@d32768      | 404.98 / 400.69 (402.84)       | 821.68 / 880.10 (850.89)       |        2.112 |
| Qwen3-1.7B pp16@d32768     | 747.12 / 732.80 (739.96)       | 1358.13 / 1342.39 (1350.26)    |        1.825 |
| Qwen3-8B Q6_K pp512@d0     | 3277.35 / 3363.52 (3320.44)    | 3330.29 / 3286.91 (3308.60)    |        0.996 |
| Qwen3-8B Q6_K pp512@d16384 | 1812.44 / 1799.11 (1805.78)    | 1832.58 / 1817.66 (1825.12)    |        1.011 |
| Qwen3-8B Q6_K pp8@d16384   | 299.74 / 296.35 (298.05)       | 471.23 / 473.93 (472.58)       |        1.586 |
| Qwen3-8B Q6_K pp16@d16384  | 519.51 / 516.73 (518.12)       | 626.34 / 622.02 (624.18)       |        1.205 |
| Qwen3-8B Q6_K pp8@d32768   | 158.12 / 159.46 (158.79)       | 379.27 / 380.40 (379.84)       |        2.392 |
| Qwen3-8B Q6_K pp16@d32768  | 329.62 / 331.01 (330.32)       | 490.32 / 489.55 (489.94)       |        1.483 |

Verdict: `true` wins all 12 deep short-turn cells by +20.5% to +139.2% while
keeping `pp512` flat (`0.991x`–`1.011x`), and passes `gpu_deep_tolerance_*` and
`gpu_seam_tolerance_gemma3`; backs `radv-rdna3-flash-gqa-fold`
([`../vulkan-long-context.md`](../vulkan-long-context.md)).

### 2026-12-17: `attn_split.rows_x` A/B

- Tree: `main` (`0c578d35`) + Plan 27 S6 (`attn_split.rows_x`), release build.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1.
- Models: `unsloth/Qwen3-8B-GGUF:Q6_K`, `unsloth/Qwen3-30B-A3B-GGUF:Q4_K_M`
  (`experts_paged=0/48`), and `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.
- Command:
  `INFR_TUNE=attn_split.rows_x=false|true infr bench <model> --dev Vulkan0 -p P -n 0 -d D -r 3 --json`.
- Arm order: ABBA (`false true true false`, 2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.88 at start to 0.51 at end.
- Dispatch, profile-checked (`INFR_PROF_OPS=1`): `attn_partial_bda_rx` on
  `Qwen3-8B pp4@d32768` (76.1% of device time); bit-identical on
  `attn_partial_rows_x_matches_bitwise`.

| Cell                     | `false` runs (mean) t/s  | `true` runs (mean) t/s   | `true/false` |
| ------------------------ | ------------------------ | ------------------------ | -----------: |
| Qwen3-8B pp2@d32768      | 93.37 / 92.19 (92.78)    | 93.96 / 94.90 (94.43)    |        1.018 |
| Qwen3-8B pp4@d32768      | 113.01 / 111.81 (112.41) | 119.98 / 119.64 (119.81) |        1.066 |
| Qwen3-30B-A3B pp4@d32768 | 101.63 / 101.14 (101.39) | 95.65 / 95.54 (95.60)    |        0.943 |
| Qwen3-30B-A3B pp8@d32768 | 138.28 / 137.01 (137.65) | 138.03 / 137.14 (137.59) |        1.000 |
| Qwen3-0.6B pp4@d16384    | 553.80 / 556.68 (555.24) | 535.31 / 538.86 (537.09) |        0.967 |

Verdict: mixed (`+1.8%` to `+6.6%` on 8B, `-5.7%` on 30B-A3B `pp4`, `-3.3%` on
0.6B); keeps `attn_split.rows_x = false` on RX 7900 XTX.

### 2026-12-17: `gemm.float_coopmat` A/B (LFM3-1.7B-F16)

- Tree: release build of `3afff3b0`.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1.
- Model: `LFM3-1.7B-F16.gguf`.
- Command:
  `INFR_TUNE=gemm.float_coopmat=true|false infr bench LFM3-1.7B-F16.gguf --dev Vulkan0 -p 512 -n 0 [-d 16384 --ctx 17408] -r 3 --json`.
- Arm order: ABBA (`true false false true`, 2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`.

| Cell                       | `true` runs (mean) t/s      | `false` runs (mean) t/s     | `false/true` |
| -------------------------- | --------------------------- | --------------------------- | -----------: |
| LFM3-1.7B-F16 pp512@d0     | 5328.45 / 5315.79 (5322.12) | 4208.24 / 4203.48 (4205.86) |        0.790 |
| LFM3-1.7B-F16 pp512@d16384 | 4789.57 / 4760.68 (4775.13) | 3811.76 / 3803.05 (3807.41) |        0.797 |

Verdict: `false` costs 20.3–21.0% F16 prefill (K-quant unaffected) and clears
all 9 `lfm3-f16` shadow cells on `gpu_seam_tolerance_lfm3` (321x lower first-pos
KL); backs `radv-rdna3-float-coopmat-off`
([`../kernel-tuning.md`](../kernel-tuning.md), `docs/backlog.md`
`B-LFM3-F16-COOPMAT-PREFILL-FIRST`).

### 2026-12-17: `mmv_mrow.min_elems` and `mmv_mrow.min_m` A/B

- Tree: release build of `4318159e`.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `Qwen3-0.6B`, `Qwen3-1.7B`, and `Qwen3-8B` (`Q4_K_M`).
- Command: `INFR_TUNE=mmv_mrow.min_elems=8388608,mmv_mrow.min_m=3` against
  `INFR_TUNE=mmv_mrow.min_elems=0,mmv_mrow.min_m=2` with
  `infr bench <model> --dev Vulkan0 -p P -n 0 [-d D] -r 3 --json`.
- Arm order: ABBA (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.64 at start.

| Cell                 | `8M / 3` runs (mean) t/s    | `0 / 2` runs (mean) t/s     | `new/old` |
| -------------------- | --------------------------- | --------------------------- | --------: |
| Qwen3-0.6B pp2@d0    | 697.64 / 765.65 (731.64)    | 701.95 / 724.14 (713.05)    |     0.975 |
| Qwen3-1.7B pp2@d0    | 543.95 / 523.47 (533.71)    | 574.29 / 577.13 (575.71)    |     1.079 |
| Qwen3-0.6B pp4@d0    | 1289.77 / 1311.12 (1300.44) | 1354.02 / 1387.29 (1370.65) |     1.054 |
| Qwen3-1.7B pp4@d0    | 979.99 / 1014.37 (997.18)   | 1060.30 / 1112.97 (1086.63) |     1.090 |
| Qwen3-0.6B pp8@d0    | 1959.84 / 2020.19 (1990.01) | 2348.52 / 2361.82 (2355.17) |     1.183 |
| Qwen3-1.7B pp8@d0    | 1516.27 / 1536.80 (1526.53) | 1783.80 / 1637.62 (1710.71) |     1.121 |
| Qwen3-0.6B pp4@d4096 | 1135.92 / 1119.37 (1127.64) | 1098.06 / 1125.63 (1111.85) |     0.986 |
| Qwen3-0.6B pp8@d4096 | 1554.78 / 1573.74 (1564.26) | 1688.00 / 1704.07 (1696.03) |     1.084 |
| Qwen3-8B pp2@d0      | 213.43 / 219.72 (216.57)    | 242.97 / 240.58 (241.78)    |     1.116 |
| Qwen3-8B pp4@d0      | 445.59 / 442.78 (444.18)    | 458.90 / 460.86 (459.88)    |     1.035 |
| Qwen3-8B pp8@d0      | 742.12 / 722.24 (732.18)    | 785.09 / 778.67 (781.88)    |     1.068 |

Verdict: `0 / 2` wins 9/11 cells (+3.5% to +18.3%, two small-0.6B cells within
spread); backs promoting `mmv_mrow.min_elems = 0` and `mmv_mrow.min_m = 2` to
cross-tier defaults.

### 2026-12-17: `mmv_mw.min_elems` A/B

- Tree: release build of `4318159e`.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `Qwen3-0.6B`, `Qwen3-1.7B`, and `gemma-3-1b-it` (`Q4_K_M`).
- Command:
  `INFR_TUNE=mmv_mw.min_elems=2097152|0 infr bench <model> --dev Vulkan0 -p 0 -n 128 -r 3 --json`.
- Arm order: ABBA (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.64 at start.

| Cell                | `min_elems=2097152` runs (mean) t/s | `min_elems=0` runs (mean) t/s | `0/2M` |
| ------------------- | ----------------------------------- | ----------------------------- | -----: |
| Qwen3-0.6B tg128    | 662.49 / 659.78 (661.13)            | 671.88 / 666.99 (669.43)      |  1.013 |
| Qwen3-1.7B tg128    | 435.23 / 434.38 (434.81)            | 435.95 / 435.34 (435.64)      |  1.002 |
| gemma-3-1b-it tg128 | 426.86 / 427.15 (427.00)            | 422.36 / 423.45 (422.90)      |  0.990 |

Verdict: `+1.3%` on `Qwen3-0.6B`, flat on `Qwen3-1.7B`, `-1.0%` on
`gemma-3-1b-it`; backs promoting `mmv_mw.min_elems = 0` to the cross-tier
default.

### 2026-12-17: attn_flash.sg_rows A/B

- Tree: release build of `bf49abc7`.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` and `unsloth/Qwen3-8B-GGUF:Q4_K_M`.
- Command:
  `INFR_TUNE=attn_flash.sg_rows=false|true infr bench <model> --dev Vulkan0 --ctx 34000 -p P -n 0 -d D -r R --json`
  (against `attn_flash.row_own=true`).
- Arm order: ABBA (`false true true false`, 2 rounds per arm per cell).
- Reps: `-r 3` (`-r 2` for `pp32000`).
- Load: under `gatr perf`, 1-minute load 2.19 at start, 0.36 at end.

| Cell                    | `sg_rows=false` runs (mean) t/s | `sg_rows=true` runs (mean) t/s | `true/false` |
| ----------------------- | ------------------------------- | ------------------------------ | -----------: |
| Qwen3-0.6B pp2048@d0    | 31984.26 / 31965.01 (31974.63)  | 36369.61 / 36460.66 (36415.14) |        1.139 |
| Qwen3-0.6B pp512@d16384 | 6206.75 / 6180.10 (6193.43)     | 8954.82 / 8942.97 (8948.90)    |        1.445 |
| Qwen3-0.6B pp512@d32768 | 3427.88 / 3410.90 (3419.39)     | 4582.90 / 4576.11 (4579.50)    |        1.339 |
| Qwen3-0.6B pp8@d16384   | 715.10 / 713.90 (714.50)        | 686.13 / 693.78 (689.95)       |        0.966 |
| Qwen3-0.6B pp16@d16384  | 1248.67 / 1230.79 (1239.73)     | 1239.30 / 1229.42 (1234.36)    |        0.996 |
| Qwen3-0.6B pp16@d32768  | 732.08 / 728.58 (730.33)        | 732.06 / 739.48 (735.77)       |        1.007 |
| Qwen3-0.6B pp32000@d0   | 6585.52 / 6586.65 (6586.09)     | 8758.58 / 8768.85 (8763.72)    |        1.331 |
| Qwen3-8B pp2048@d0      | 3701.82 / 3692.62 (3697.22)     | 3790.12 / 3796.02 (3793.07)    |        1.026 |
| Qwen3-8B pp512@d16384   | 1663.12 / 1662.23 (1662.67)     | 2021.19 / 2023.33 (2022.26)    |        1.216 |
| Qwen3-8B pp512@d32768   | 1076.94 / 1078.43 (1077.68)     | 1284.35 / 1283.95 (1284.15)    |        1.192 |
| Qwen3-8B pp16@d16384    | 433.08 / 440.63 (436.86)        | 500.68 / 504.95 (502.81)       |        1.151 |
| Qwen3-8B pp16@d32768    | 278.95 / 279.66 (279.31)        | 328.40 / 326.59 (327.50)       |        1.173 |
| Qwen3-8B pp32000@d0     | 1731.31 / 1729.86 (1730.59)     | 1954.41 / 1952.63 (1953.52)    |        1.129 |

Verdict: `true` is bit-identical (`attn_flash_sg_matches_warp_bitwise`, 9 shapes
pass) and wins prompt-heavy and deep prefill by +12.9% to +44.5% (-3.4% on 0.6B
pp8@d16384); backs the row `radv-rdna3-flash-sg-rows`
([`../vulkan-long-context.md`](../vulkan-long-context.md)).

### 2026-12-17: nonfa f32 scores A/B (Qwen3.5-0.8B)

- Trees: `main` (`e3157fa9`, f16 scores), `fix` (`e3157fa9` + rebased
  `7744b422`, f32 scores with f16 P in place), `full_f32` (f32 scores and f32 P
  in place). Release builds.
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Models: `unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M` (non-flash coopmat tier) and
  `unsloth/Qwen3-0.6B-GGUF:Q4_K_M` (flash tier sanity check).
- Command: `infr bench <model> --dev Vulkan0 --ctx 34000 -r 3 -p P -n 0 -d D`.
- Arm order: `M F U U F M` (2 rounds per arm per cell).
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.70 at start, 0.25 at end.

| Cell                      | `main` runs (mean) t/s         | `fix` runs (mean) t/s          | `fix/main` | `full_f32` runs (mean) t/s     | `full_f32/main` |
| ------------------------- | ------------------------------ | ------------------------------ | ---------: | ------------------------------ | --------------: |
| Qwen3.5-0.8B pp512@d0     | 27699.07 / 28605.62 (28152.35) | 26264.47 / 28542.05 (27403.26) |      0.973 | 27706.74 / 28312.27 (28009.51) |           0.995 |
| Qwen3.5-0.8B pp512@d16384 | 15453.70 / 15464.76 (15459.23) | 14201.32 / 14342.93 (14272.13) |      0.923 | 13515.63 / 13393.71 (13454.67) |           0.870 |
| Qwen3.5-0.8B pp512@d32768 | 10376.60 / 10171.71 (10274.16) | 9031.79 / 9116.25 (9074.02)    |      0.883 | 8508.00 / 8570.61 (8539.31)    |           0.831 |
| Qwen3.5-0.8B pp64@d16384  | 7884.71 / 7851.33 (7868.02)    | 7476.10 / 7504.06 (7490.08)    |      0.952 | 7261.84 / 7622.01 (7441.93)    |           0.946 |
| Qwen3-0.6B pp512@d16384   | 6143.66 / 6138.22 (6140.94)    | 6127.33 / 6141.35 (6134.34)    |      0.999 | 6129.70 / 6117.32 (6123.51)    |           0.997 |

Verdict: `fix` passes `gpu_deep_tolerance_qwen35` on this card (`5.123e-4`
against `1.3e-3`, down from `1.3912e-3` on `main`), beats `full_f32` at depth,
and lands as the default non-flash path at a 5–12% deep-prefill cost.

### 2026-12-10: `exl3_mmv.fuse_had`, `false` against `true`

- Tree: not recorded (the switch was added by `b6092a70`).
- Device and driver: `Vulkan0`, Mesa 26.3.1 RADV.
- Model: `Qwen3-0.6B-exl3` (3.0 bpw).
- Command (the row `radv-rdna3-exl3-fuse-had`'s `command` in `table.toml`):
  `infr bench <Qwen3-0.6B-exl3 3.0bpw> --dev Vulkan0 -p 0 -n 128 [-d 4096|-d 16384] -r 3 --ctx 20480 --json --set kernels.vulkan.tune.exl3_mmv.fuse_had=false|true`
  (plus a `-p 512 -n 0` sanity check).
- Arm order: two ABBA blocks (`false, true, true, false` twice), so 4 runs per
  arm per cell.
- Reps: `-r 3` each.
- Load: under `gatr perf`, 1-minute load 0.51 at the start and 0.44 at the end.

Means, with [min to max], `t/s`; the ratio is `true / false`:

| Cell              | `fuse_had=false`          | `fuse_had=true`           | `true/false` |
| ----------------- | ------------------------- | ------------------------- | ------------ |
| EXL3 tg128        | 124.14 [123.99-124.23]    | 131.71 [131.69-131.75]    | 1.061        |
| EXL3 tg128@d4096  | 117.14 [116.97-117.25]    | 123.83 [123.74-123.96]    | 1.057        |
| EXL3 tg128@d16384 | 98.72 [98.55-98.87]       | 103.30 [103.21-103.40]    | 1.046        |
| EXL3 pp512        | 8637.85 [8586.99-8699.95] | 8643.45 [8619.37-8684.88] | 1.001        |

Verdict: `true` wins decode on this card; backs the row
`radv-rdna3-exl3-fuse-had` (discrete RDNA3 under RADV) over the default `false`.

### 2026-12-07: `logits.decode_row`, auto against direct

- Trees: A is `631b91d3` (docs-only on top of `4e0a17e2`) with no device row, so
  the LM head writes a device-local buffer (`HostLogits`, `8915c110`); B is that
  tree plus the `logits.decode_row` change and the row
  `radv-rx7900xtx-logits-direct`. C is `abdda370`, the parent of `8915c110`, on
  `tg128` only. Release builds.
- Device and driver: `Vulkan0`, Mesa RADV 26.3.1.
- Model: `Qwen3-0.6B` `Q4_K_M` from the unsloth `Qwen3-0.6B-GGUF` cache.
- Command:
  `infr bench Qwen3-0.6B-Q4_K_M.gguf --dev Vulkan0 --ctx 33536 -r 1 --json -p P -n N -d D`
  (`-p 512 -n 0 -d 0`; `-p 0 -n 128 -d 0`; `-p 0 -n 64 -d 16384`;
  `-p 0 -n 64 -d 32768`), no `--config`, no env knobs.
- Arm order: `A B B A A B` per cell (`tg128` d0 also had C, as
  `A B C C B A A B C C B A`), one run each.
- Load: under `agent-lock perf`, nothing else on the machine.
- C runs on `tg128` d0: 653.18 652.73 654.17 653.74, mean 653.45 t/s.

| cell        | A runs (t/s)                | B runs (t/s)                | A mean   | B mean   | B / A |
| ----------- | --------------------------- | --------------------------- | -------- | -------- | ----- |
| tg128 d0    | 617.93 618.92 619.25 618.91 | 655.09 653.35 653.81 653.60 | 618.75   | 653.96   | +5.7% |
| pp512       | 28508.83 28948.28 27743.51  | 28804.40 28407.40 28230.45  | 28400.21 | 28480.75 | +0.3% |
| tg64 d16384 | 272.38 271.56 272.01        | 277.59 278.21 277.17        | 271.98   | 277.66   | +2.1% |
| tg64 d32768 | 171.62 171.56 171.53        | 174.00 174.11 174.45        | 171.57   | 174.19   | +1.5% |

Verdict: `direct` wins decode and is within 0.1% of C; backs the row
`radv-rx7900xtx-logits-direct` (the cause is open: `docs/backlog.md`,
`B-LM-HEAD-VRAM-WRITE-REPLAY`).
