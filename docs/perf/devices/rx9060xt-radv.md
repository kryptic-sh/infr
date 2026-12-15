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

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Summary table

Latest figure per (model, quant, shape). `infr t/s` and `llama.cpp t/s` are as
the run printed them; Qwen3-8B is `Q4_K_M` here (the RX 7900 XTX page's 8B is
`Q6_K`, so the two pages' 8B rows are different files). `owed` is a shape with
no run on this card yet; for the 0.6B `pp512@d32k` llama.cpp's two rounds
(3482.72 and 4330.57 t/s) disagree, so the cell says so and has no ratio (§, the
note under Run 2's detail table). Run 3 (`Qwen3-30B-A3B`) compares two offload
strategies, not one placement: infr's automatic expert paging against
`llama-bench -ncmoe 12`.

| Model                        | Quant  | Shape                | infr t/s |     llama.cpp t/s | infr/llama | Run |
| ---------------------------- | ------ | -------------------- | -------: | ----------------: | ---------: | --- |
| Qwen3-0.6B                   | Q4_K_M | pp512@d0             |   18,093 |            17,057 |       1.06 | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg128@d0             |      467 |               429 |       1.09 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp2@d0               |      724 |               744 |       0.97 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d0               |      949 |             1,239 |       0.77 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp8@d0               |    1,231 |             1,814 |       0.68 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp16@d0              |    2,178 |             2,543 |       0.86 | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg64@d4k             |      279 |               256 |       1.09 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d4k              |      563 |               550 |       1.02 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp8k@d0              |     owed |              owed |       owed | —   |
| Qwen3-0.6B                   | Q4_K_M | pp16k@d0             |   11,495 |            12,348 |       0.93 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp32k@d0             |    7,261 |             7,749 |       0.94 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp512@d16k           |  6,874.4 |           7,319.8 |      0.939 | 2   |
| Qwen3-0.6B                   | Q4_K_M | pp512@d32k           |  4,088.6 | rounds disagree § | no ratio § | 2   |
| Qwen3-0.6B                   | Q4_K_M | pp4k@d16k            |     owed |              owed |       owed | —   |
| Qwen3-0.6B                   | Q4_K_M | pp4k@d32k            |     owed |              owed |       owed | —   |
| Qwen3-0.6B                   | Q4_K_M | pp2@d16k             |      123 |               198 |       0.62 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d16k             |      143 |               277 |       0.52 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp8@d16k             |      722 |               396 |       1.82 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp16@d16k            |    1,198 |             1,248 |       0.96 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp2@d32k             |       65 |               115 |       0.57 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d32k             |       74 |               183 |       0.40 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp8@d32k             |      456 |               209 |       2.19 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp16@d32k            |      807 |               783 |       1.03 | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg256@d16k           |      123 |               125 |       0.99 | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg256@d32k           |       66 |                72 |       0.92 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg2048,256@d16k      |      885 |               916 |       0.97 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg2048,256@d32k      |      486 |               543 |       0.89 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg8192,512@d16k      |    1,200 |             1,261 |       0.95 | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg8192,512@d32k      |      735 |               810 |       0.91 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp512@d0             |    8,589 |             7,199 |       1.19 | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg128@d0             |      227 |               225 |       1.01 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp2@d0               |      333 |               400 |       0.83 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d0               |      618 |               630 |       0.98 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp8@d0               |      868 |               975 |       0.89 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp16@d0              |    1,300 |             1,252 |       1.04 | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg64@d4k             |      171 |               168 |       1.02 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d4k              |      426 |               384 |       1.11 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp8k@d0              |     owed |              owed |       owed | —   |
| Qwen3-1.7B                   | Q4_K_M | pp16k@d0             |    6,766 |             7,287 |       0.93 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp32k@d0             |    5,041 |             5,393 |       0.93 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp512@d16k           |  4,916.0 |           5,228.6 |      0.940 | 2   |
| Qwen3-1.7B                   | Q4_K_M | pp512@d32k           |  3,309.1 |           3,473.3 |      0.953 | 2   |
| Qwen3-1.7B                   | Q4_K_M | pp4k@d16k            |     owed |              owed |       owed | —   |
| Qwen3-1.7B                   | Q4_K_M | pp4k@d32k            |     owed |              owed |       owed | —   |
| Qwen3-1.7B                   | Q4_K_M | pp2@d16k             |      105 |               161 |       0.65 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d16k             |      132 |               278 |       0.48 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp8@d16k             |      584 |               347 |       1.68 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp16@d16k            |    1,023 |               902 |       1.13 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp2@d32k             |       60 |               100 |       0.60 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d32k             |       71 |               156 |       0.45 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp8@d32k             |      400 |               193 |       2.07 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp16@d32k            |      716 |               573 |       1.25 | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg256@d16k           |       94 |                97 |       0.97 | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg256@d32k           |       57 |                61 |       0.93 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg2048,256@d16k      |      690 |               716 |       0.96 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg2048,256@d32k      |      422 |               465 |       0.91 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg8192,512@d16k      |      975 |             1,020 |       0.96 | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg8192,512@d32k      |      645 |               703 |       0.92 | 1   |
| Qwen3-8B                     | Q4_K_M | pp512@d0             |    2,052 |             2,468 |       0.83 | 1   |
| Qwen3-8B                     | Q4_K_M | tg128@d0             |       61 |                63 |       0.97 | 1   |
| Qwen3-8B                     | Q4_K_M | pp2@d0               |       83 |               118 |       0.71 | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d0               |      202 |               191 |       1.06 | 1   |
| Qwen3-8B                     | Q4_K_M | pp8@d0               |      317 |               300 |       1.06 | 1   |
| Qwen3-8B                     | Q4_K_M | pp16@d0              |      396 |               373 |       1.06 | 1   |
| Qwen3-8B                     | Q4_K_M | tg64@d4k             |       53 |                55 |       0.96 | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d4k              |      150 |               190 |       0.79 | 1   |
| Qwen3-8B                     | Q4_K_M | pp8k@d0              |     owed |              owed |       owed | —   |
| Qwen3-8B                     | Q4_K_M | pp16k@d0             |    1,584 |             1,919 |       0.83 | 1   |
| Qwen3-8B                     | Q4_K_M | pp32k@d0             |    1,320 |             1,557 |       0.85 | 1   |
| Qwen3-8B                     | Q4_K_M | pp512@d16k           |  1,331.2 |           1,542.7 |      0.863 | 2   |
| Qwen3-8B                     | Q4_K_M | pp512@d32k           |  1,002.5 |           1,111.3 |      0.902 | 2   |
| Qwen3-8B                     | Q4_K_M | pp4k@d16k            |     owed |              owed |       owed | —   |
| Qwen3-8B                     | Q4_K_M | pp4k@d32k            |     owed |              owed |       owed | —   |
| Qwen3-8B                     | Q4_K_M | pp2@d16k             |       52 |                75 |       0.70 | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d16k             |       69 |               135 |       0.51 | 1   |
| Qwen3-8B                     | Q4_K_M | pp8@d16k             |      220 |               186 |       1.18 | 1   |
| Qwen3-8B                     | Q4_K_M | pp16@d16k            |      366 |               348 |       1.05 | 1   |
| Qwen3-8B                     | Q4_K_M | pp2@d32k             |       34 |                55 |       0.62 | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d32k             |       41 |                74 |       0.56 | 1   |
| Qwen3-8B                     | Q4_K_M | pp8@d32k             |      159 |               121 |       1.32 | 1   |
| Qwen3-8B                     | Q4_K_M | pp16@d32k            |      275 |               259 |       1.06 | 1   |
| Qwen3-8B                     | Q4_K_M | tg256@d16k           |       39 |                42 |       0.93 | 1   |
| Qwen3-8B                     | Q4_K_M | tg256@d32k           |       27 |                32 |       0.85 | 1   |
| Qwen3-8B                     | Q4_K_M | pg2048,256@d16k      |      271 |               300 |       0.90 | 1   |
| Qwen3-8B                     | Q4_K_M | pg2048,256@d32k      |      193 |               227 |       0.85 | 1   |
| Qwen3-8B                     | Q4_K_M | pg8192,512@d16k      |      404 |               436 |       0.93 | 1   |
| Qwen3-8B                     | Q4_K_M | pg8192,512@d32k      |      230 |               337 |       0.68 | 1   |
| ERNIE-4.5-0.3B-PT            | F16    | every required shape |     owed |              owed |       owed | —   |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M | pp512@d0             |    939.9 |            891.73 |      1.054 | 3   |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M | tg128@d0             |     50.4 |             66.67 |      0.756 | 3   |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M | tg64@d4k             |     50.0 |             59.74 |      0.837 | 3   |

### Runs

1. **2026-12-13, sweep, Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B.** Shallow cells
   from `infr compare --sweep` (`pp512@d0`, `tg128@d0`, `tg64@d4k`, `pp4@d4k`),
   everything else from `infr compare --ctx 16384,32768`. The ratio is the one
   `infr compare` printed (two decimals); `load@16k` and `load@32k` are
   `pp16k@d0` and `pp32k@d0`. Raw files (not in the repository):
   `~/infr-logs/sweep/` on this machine: `sweep.txt` (the shallow rows),
   `deep-<model>-Q4_K_M.txt` (the depth rows, one per model), `meta.txt` (shas,
   times and loads), `run.sh` (the exact commands).
   - infr: release at `b97fc69c`.
   - llama.cpp: `db11654` (`ref/llama.cpp/build-vulkan/bin/llama-bench`, Vulkan,
     static); build type not recorded.
   - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `--dev Vulkan0`
     (RX 9060 XT; `Vulkan1` is the Raphael iGPU and is not used).
   - Models: `unsloth/Qwen3-0.6B-GGUF`, `unsloth/Qwen3-1.7B-GGUF` and
     `unsloth/Qwen3-8B-GGUF`, all `Q4_K_M`, from the HF cache.
   - Commands, `-r 3`, `--config` pointing at an empty toml, `$LB` the
     `llama-bench` path above; the shallow sweep once over all three models,
     then one depth run per model:

     ```sh
     infr --config <empty.toml> compare --sweep --dev Vulkan0 -r 3 --llama-bench $LB <0.6B> <1.7B> <8B>
     infr --config <empty.toml> compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench $LB <model>
     ```

   - Arm order: not recorded. Reps: `-r 3`. Ubatch: each tool's default (the raw
     output prints `ubatch: tool-default`).
   - Load: run under `gatr perf`, started once the 1-minute load was below 1.
     `/proc/loadavg` (1-, 5- and 15-minute) was read by the script at each
     stage, times +08:00; the load during each run was not logged, only at the
     stage starts. Spread: not recorded (the `compare` tables print one figure
     per cell, and no cell was re-run).

   | Stage                     | Time     | 1 min | 5 min | 15 min |
   | ------------------------- | -------- | ----: | ----: | -----: |
   | Shallow sweep start       | 20:06:32 |  0.80 | 10.61 |  13.39 |
   | Shallow sweep end         | 20:10:44 |  0.61 |  5.02 |  10.40 |
   | 0.6B depth run start      | 20:10:44 |  0.61 |  5.02 |  10.40 |
   | 1.7B depth run start      | 20:19:10 |  0.28 |  1.24 |   6.20 |
   | 8B depth run start        | 20:30:28 |  0.29 |  0.38 |   3.12 |
   | Everything done (no load) | 21:06:16 |     - |     - |      - |

2. **2026-12-14, `pp512@d16k` and `pp512@d32k`, v0.8.0, Qwen3-0.6B, Qwen3-1.7B
   and Qwen3-8B.** Raw JSON, `.err` logs and `load.txt` (not in the repository):
   `~/.cache/infr-deep-pp512/v080/` on this machine (script
   `~/.cache/infr-deep-pp512/v080.sh`). Ratios are the mean infr over the mean
   llama.cpp of the two rounds' `avg_ts`, at three decimals, from the kept raw
   output; the table's means are those round averages to one decimal.
   - infr: release build of v0.8.0 (`435af2cb`), exported with `git archive` and
     built outside the checkout, default tuning, no config.
   - llama.cpp: `ref/llama.cpp` at `db11654` (2026-11-29), Vulkan build
     `ref/llama.cpp/build/bin/llama-bench` (not the `build-vulkan` path of Run
     1); build type not recorded; flash attention at its default (auto).
   - Driver and device: Mesa 26.3.1, kernel 7.3.7-arch1-1, RADV GFX1200,
     `Vulkan0`.
   - Models: `unsloth` Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B, all `Q4_K_M`.
   - Commands:
     `INFR_DEV=Vulkan0 infr bench <gguf> -p 512 -n 0 -d D -r 3 --ctx 34000 --json`
     and
     `llama-bench -m <gguf> -p 512 -n 0 -d D -r 3 -ngl 99 -dev Vulkan0 -o json`,
     all in one command:
     `gatr perf --what "pp512 d16k/d32k on v0.8.0, ABBA vs llama.cpp" --expires 60 -- ~/.cache/infr-deep-pp512/v080.sh`.
   - Arm order: infr, llama.cpp, llama.cpp, infr (ABBA) in each cell; round 1 is
     the first run of each tool, round 2 the second. Reps: `-r 3`.
   - Ubatch: no `-ub` passed to either tool; infr's JSON reports `ubatch` 1024,
     llama-bench's reports `n_ubatch` 512 and `n_batch` 2048.
   - Load: the script waits for the 1-minute load to fall below 1.0 before each
     run; the load at the start of each run was 0.22 to 0.81 (`load.txt`; the
     5-minute load fell from 1.95 to 0.70 over the window). The first run
     started at 14:20:14 (`load.txt`) and the last output, the 8B d32768 round 2
     `infr` JSON, was written at 14:29:34 (file mtime). Times are +08:00.
   - `Qwen3-8B` d32768, infr: both `infr-8B-d32768-1.err` and
     `infr-8B-d32768-2.err` log `submit splitter ARMED` (1009 ms over 793
     dispatches at 14:25:41 and 1008 ms at 14:28:16); no other `.err` file has
     the line.

   `t/s` is each round's `avg_ts`, rounds 1 and 2 (the infr and llama.cpp means
   are the means of the two round averages):

   | Model, cell                    | infr t/s, rounds 1, 2 | llama.cpp t/s, rounds 1, 2 | Mean infr | Mean llama.cpp | infr / llama.cpp |
   | ------------------------------ | --------------------- | -------------------------- | --------: | -------------: | ---------------: |
   | Qwen3-0.6B Q4_K_M pp512@d16384 | 6885.96, 6862.78      | 7433.87, 7205.77           |    6874.4 |         7319.8 |            0.939 |
   | Qwen3-0.6B Q4_K_M pp512@d32768 | 4088.58, 4088.54      | 3482.72, 4330.57 §         |    4088.6 |            - § |              - § |
   | Qwen3-1.7B Q4_K_M pp512@d16384 | 4903.01, 4928.93      | 5192.22, 5265.07           |    4916.0 |         5228.6 |            0.940 |
   | Qwen3-1.7B Q4_K_M pp512@d32768 | 3308.14, 3310.05      | 3476.56, 3470.05           |    3309.1 |         3473.3 |            0.953 |
   | Qwen3-8B Q4_K_M pp512@d16384   | 1331.00, 1331.44      | 1541.22, 1544.14           |    1331.2 |         1542.7 |            0.863 |
   | Qwen3-8B Q4_K_M pp512@d32768   | 1002.70, 1002.38      | 1116.28, 1106.31           |    1002.5 |         1111.3 |            0.902 |

   Per-rep t/s (`reps_ts` for infr, `samples_ts` for llama.cpp), rounds 1 and 2:

   | Model, cell                    | infr round 1              | infr round 2              | llama.cpp round 1         | llama.cpp round 2         |
   | ------------------------------ | ------------------------- | ------------------------- | ------------------------- | ------------------------- |
   | Qwen3-0.6B Q4_K_M pp512@d16384 | 6887.34, 6879.56, 6890.99 | 6874.59, 6878.20, 6835.54 | 7346.16, 7474.49, 7480.96 | 7474.12, 7123.72, 7019.47 |
   | Qwen3-0.6B Q4_K_M pp512@d32768 | 4092.60, 4087.92, 4085.21 | 4086.95, 4093.53, 4085.16 | 3363.01, 3397.08, 3688.08 | 4270.22, 4315.21, 4406.29 |
   | Qwen3-1.7B Q4_K_M pp512@d16384 | 4906.32, 4896.59, 4906.12 | 4920.92, 4936.89, 4928.97 | 5155.57, 5218.32, 5202.76 | 5211.04, 5298.30, 5285.86 |
   | Qwen3-1.7B Q4_K_M pp512@d32768 | 3308.83, 3312.22, 3303.36 | 3313.58, 3306.93, 3309.64 | 3443.67, 3487.29, 3498.71 | 3428.41, 3476.45, 3505.31 |
   | Qwen3-8B Q4_K_M pp512@d16384   | 1329.99, 1333.54, 1329.47 | 1331.45, 1331.63, 1331.23 | 1534.94, 1546.92, 1541.81 | 1538.13, 1548.34, 1545.96 |
   | Qwen3-8B Q4_K_M pp512@d32768   | 1002.50, 1003.70, 1001.89 | 1003.81, 1001.05, 1002.29 | 1098.88, 1125.05, 1124.90 | 1066.69, 1126.02, 1126.24 |

   § **Qwen3-0.6B pp512@d32768: no ratio.** llama.cpp's round 1 averaged 3482.72
   t/s and round 2 4330.57, a difference larger than the spread inside either
   round; an earlier run the same day, outside this window, read an average of
   3099.34 (`~/.cache/infr-deep-pp512/llama-0.6B-d32768.json`).

3. **2026-12-13, Qwen3-30B-A3B offload, 16 GB card.** The model (18.55 GB,
   `Q4_K_M`, `unsloth/Qwen3-30B-A3B-GGUF`) does not fit the 16 GB card. Raw
   files (not in the repository): `~/infr-logs/sweep/moe.sh`, `moe.txt` and
   `moe-infr.err` (infr's placement log) on this machine.
   - infr: the default automatic expert paging
     (`infr --config <empty.toml> bench <model> <shape> -r 3`,
     `INFR_DEV=Vulkan0`); tree not recorded for this run (Run 1's sweep, in the
     same directory, was at `b97fc69c`). Its log says "MoE placement: the device
     stayed short for ... ms (16.75 GB allocatable); paging every expert layer"
     (1008 ms to 1012 ms across the runs) and "MoE pager: 48/48 expert layers
     PAGED". The VRAM expert budget it logs is 10.95 GB (`ctx=528`, the `pp512`
     runs), 11.22 GB (`ctx=145`, the `tg128` runs) and 10.41 GB (`ctx=4177`, the
     `d4096` runs); the automatically sized host tier is 15.58 GB to 15.64 GB of
     about 31.2 GB available host memory.
   - llama.cpp: `db11654` (`build: db11654 (1)`),
     `llama-bench -ngl 99 -ncmoe 12 -dev Vulkan0 -r 3`, so twelve layers'
     experts stay on the CPU. N = 12 was chosen to leave headroom on the 16 GB
     card. Probes at `-ncmoe` 4 to 16 all ran (unlogged), so running is no proof
     of fit: RADV may spill to host memory silently. The `-ncmoe 20` arm (28 of
     48 layers resident) was added on 2026-12-14 from `docs/backlog.md`, same
     setup and two rounds; its loads and raw file are not recorded.
   - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `Vulkan0`.
   - Arm order and reps: two alternated rounds of `-r 3` per shape (infr,
     llama.cpp, infr, llama.cpp); each figure is that round's mean. Ubatch: infr
     1024 (the raw output prints it); llama-bench's not recorded.
   - Load: under `gatr perf`; the 1-minute load read before each run was 0.68 to
     1.49, above the 1.0 start rule for most of the run, so re-measure at a load
     below 1 before quoting.

   The ratio column is the quotient of the two printed means, computed here, not
   printed by a tool. **The round-1 infr `pp512` of 675.3 t/s is not
   representative**: its spread is 130.3% because one rep ran cold at 91.5 t/s
   (the best rep reached 971.6), so the mean is dragged down; round 2 (925.0 to
   948.0) is the figure to read. The runs were at a load above the start rule,
   so re-measure them at a load below 1 before quoting them.

   | Shape      | Round | infr (t/s) | infr reps (t/s, spread) | load | llama.cpp `-ncmoe 12` (t/s) | load | llama.cpp `-ncmoe 20` (t/s) | infr / llama.cpp `-ncmoe 12` |
   | ---------- | ----: | ---------: | ----------------------- | ---: | --------------------------: | ---: | --------------------------: | ---------------------------: |
   | pp512      |     1 |      675.3 | 91.5 to 971.6, 130.3%   | 0.68 |               899.31 ± 1.41 | 1.23 |                      674.14 |                        0.751 |
   | pp512      |     2 |      939.9 | 925.0 to 948.0, 2.5%    | 1.21 |               891.73 ± 6.23 | 1.18 |                      670.11 |                        1.054 |
   | tg128      |     1 |       51.1 | 46.1 to 54.0, 15.6%     | 1.17 |                66.49 ± 0.23 | 0.91 |                       52.59 |                        0.769 |
   | tg128      |     2 |       50.4 | 45.5 to 53.1, 15.0%     | 0.84 |                66.67 ± 0.40 | 0.96 |                       52.51 |                        0.756 |
   | tg64@d4096 |     1 |       51.0 | 50.9 to 51.1, 0.3%      | 1.44 |                59.03 ± 0.29 | 1.31 |                       48.50 |                        0.864 |
   | tg64@d4096 |     2 |       50.0 | 48.6 to 51.0, 4.6%      | 1.49 |                59.74 ± 0.55 | 1.43 |                       49.05 |                        0.837 |

   Analysis of the table (the share match, what infr's placement is):
   [`../../internals/disk-streaming.md`](../../internals/disk-streaming.md),
   "Qwen3-30B-A3B offload on the 16 GB card, measured".

Where each run's reading is written down:
[`../vulkan-long-context.md`](../vulkan-long-context.md), "RX 9060 XT RADV: the
2026-12-13 sweep and the 2026-12-14 deep prefill, read".

## Dated A/Bs

### 2026-12-14: `attn_mrows.min_rows`, default against 3

- Tree: release binary with sha256 prefix `9299a815d2c4`, not recorded against a
  commit. Held row, not landed: `docs/backlog.md`,
  `B-RDNA4-RADV-MROWS-MIN-ROWS`.
- Device and driver: RX 9060 XT, Mesa RADV 26.3.1, kernel 7.3.7, `Vulkan0`.
- Command: `infr --config <empty file> bench <model> -p P -n 0 -d D -r 3`, with
  `INFR_TUNE` unset (default, `attn_mrows.min_rows` 12) or
  `INFR_TUNE=attn_mrows.min_rows=3`, Qwen3 `Q4_K_M` throughout.
- Arm order: alternated over two rounds. Reps: `-r 3`.
- Load: under `gatr perf`, started at a 1-minute load below 1. Date: the backlog
  entry's (2026-12-14); the run's own date is not recorded.
- Each cell is the two rounds' t/s; the means and the ratio are not recorded.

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

Verdict: `min_rows = 3` wins pp3 and pp4 on all three models at 8192 to 32768
and leaves pp2 on the default route; backs the row `radv-rdna4-mrows-min-rows`,
written and held on `rdna4-linux/mrows-min-rows-3-wip` (`027d722d`), not in
`table.toml`.

### 2026-12-14: `attn_mrows.min_rows`, default against 2

- Tree: release build of `b97fc69c`. Device, driver, command, arm order, reps
  and load as in the A/B above, with `INFR_TUNE=attn_mrows.min_rows=2` as the
  second arm.
- At depth 0 and 4096 `min_rows = 2` moved nothing (`min_kv` 8192 gates it):
  every pp2, pp3, pp4 and pp6 cell of the three models stayed within -0.9% (1.7B
  pp2 at d0) to +1.8% (1.7B pp6 at d4096) of the default.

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

Verdict: `min_rows = 2` wins on the 0.6B and 1.7B and loses on the 8B at pp2
(8192: 72.6 / 72.1 to 67.5 / 67.8 t/s), which is why the held row
`radv-rdna4-mrows-min-rows` sets 3 (`B-RDNA4-RADV-MROWS-MIN-ROWS`).

### 2026-12-13: `gemm.coopmat_fresh_acc`, default against `true`

- Tree: release build of `fa312854`.
- Device and driver: RX 9060 XT (RADV GFX1200, Mesa 26.3.1, kernel
  7.3.7-arch1-1), `Vulkan0`.
- Command: `infr bench <model> -p P -n 0 [-d D] --json`, `--config` an empty
  file, `-r 3` at d0 and `-r 2` at depth. A is the default tuning, C is
  `INFR_TUNE=gemm.float_coopmat=true,gemm.coopmat_fresh_acc=true`; K-quant
  dtypes ignore `gemm.float_coopmat`, so C against A on them is this parameter
  alone. B and D are other arms of the same script and are not tabled.
- Arm order: A B C D D C B A, as one `gatr perf` command
  (`~/infr-logs/fa/speed.sh` on the linux-9060xt machine, not in the repo).
- Load: 1-minute load at the start of every run at most 0.97, 2026-12-13.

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

Verdict: C is +2.1% to +3.2% at depth (runs within 1%) and costs no speed in any
cell; backs the row `radv-rdna4-coopmat-fresh-acc`.

### Float GEMMs: coopmat against the fma GEMM, `gemm.float_coopmat` (2026-12-12)

Kept under this title because `rx9060xt-amdwin.md` cites it
(`B-AMDWIN-PAGE-RADV-CITERS`); it is the A/B of `gemm.float_coopmat`, ON against
OFF.

- Tree: release build of `c5ea4e31`.
- Device and driver: RX 9060 XT (RADV GFX1200, Mesa 26.3.1, kernel
  7.3.7-arch1-1), `Vulkan0`.
- Command:
  `infr --config <empty file> bench <model> -p P -n 0 [-d D] -r 3 --dev Vulkan0 --json`
  with `INFR_TUNE=gemm.float_coopmat=true|false` (`-r 2` at depth); F16 models
  only (BF16 takes the same route and is unmeasured; decode not measured).
- Arm order: ON OFF OFF ON.
- Load: 1-minute load 0.28 to 0.93 at the start, 2026-12-12. The two ERNIE ON
  runs at pp512 and pp2048 spread widely, so those ratios are loose.

Prefill t/s per run, ON (coopmat, the old default) against OFF (fma, the row):

| Model, cell                        | ON (coopmat) t/s   | OFF (fma) t/s    | Mean ON  | Mean OFF | OFF / ON |
| ---------------------------------- | ------------------ | ---------------- | -------- | -------- | -------- |
| LFM3-1.7B-F16 pp512                | 2401.22, 2200.45   | 1520.39, 1522.39 | 2300.84  | 1521.39  | 0.661    |
| LFM3-1.7B-F16 pp2048               | 2346.78, 2344.69   | 1602.11, 1600.81 | 2345.74  | 1601.46  | 0.683    |
| LFM3-1.7B-F16 pp512@d16384         | 2326.55, 2322.58   | 1532.42, 1534.70 | 2324.57  | 1533.56  | 0.660    |
| ERNIE-4.5-0.3B-PT-F16 pp512        | 12841.42, 10658.61 | 6238.98, 6066.02 | 11750.01 | 6152.50  | 0.524    |
| ERNIE-4.5-0.3B-PT-F16 pp2048       | 13080.50, 16475.12 | 8595.00, 9219.51 | 14777.81 | 8907.26  | 0.603    |
| ERNIE-4.5-0.3B-PT-F16 pp512@d16384 | 7124.33, 7092.72   | 5388.13, 5373.61 | 7108.52  | 5380.87  | 0.757    |

Verdict: prefill falls to 0.52x to 0.76x with OFF; backs the row
`radv-rdna4-float-coopmat-off`, taken for accuracy (the KL table:
`docs/kernel-tuning.md`, `gemm.float_coopmat`).

### 2026-12-07: `attn_split.decode_gqa_heads`, `2`, `auto` and `2@0;4@4`

- Tree: release build of `main` at `7fca4085`.
- Device and driver: `Vulkan0` (RX 9060 XT, Mesa RADV 26.3.1, kernel
  7.3.7-arch1-1); models `unsloth/Qwen3-1.7B-GGUF` and `unsloth/Qwen3-8B-GGUF`,
  both `Q4_K_M`.
- Command:
  `INFR_TUNE=attn_split.decode_gqa_heads=<arm> infr --config <empty file> bench <model> -p 0 -n N -d D -r 3 --dev Vulkan0 --json`,
  `N` = 128 at d0 and 64 at depth, the default `llama-bench` workload, the
  warm-up rep kept.
- Arm order: three rounds per cell, `2 auto 2@0;4@4`, `2@0;4@4 auto 2` and
  `auto 2@0;4@4 2`. Script: `~/infr-logs/remeasure/dgqa2.sh`, 2026-12-07 14:54
  to 16:09 +08:00, under `agent-lock perf`.
- Load: the script's start line reads load 17.70, taken before `agent-lock perf`
  had drained the other jobs; every run line carries its own load, read after
  the script waited for it to fall below 1.0, VRAM in use below 1 GiB, the
  junction below 50 °C and the CPU Tctl below 60 °C.
- Each figure is one run's `avg_ts`, in run order; "rep range" is the lowest to
  highest of all the runs' reps; the ratio is the arm's mean over `2`'s mean;
  the junction and Tctl columns are the card's and the CPU's, at the start and
  the end of the cell's runs.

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

Verdict: Qwen3-8B d32768 gains +2.7% and every other cell is within its spread;
backs the row `radv-rx9060xt-decode-gqa-ladder` (`2@0;4@4`); `auto` loses
Qwen3-1.7B tg64 d4096 by 0.8%.

### 2026-12-07: `attn_split.decode_gqa_heads`, `1`, `2`, `4` and `auto`

- Tree, device, driver, models, command and load rules as in the A/B above.
- Arm order: two rounds per cell, the second in reverse arm order (Qwen3-1.7B:
  `1 2 auto` then `auto 2 1`; Qwen3-8B: `1 2 4 auto` then `auto 4 2 1`); `4` is
  not run on Qwen3-1.7B, which has two query heads per kv head and takes the `2`
  build for `4`. Script: `~/infr-logs/remeasure/step2.sh`, the `dgqa` part,
  2026-12-07 11:24 to 14:41 +08:00.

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

Verdict: `1` loses 20.5% at Qwen3-8B d32768 while `4` and `auto` gain 2.7%
there; the figures the row `radv-rx9060xt-decode-gqa-ladder` was chosen from.

### 2026-12-07: `attn_flash.sg_rows`, `false` against `true`

- Tree: release build of `main` at `7fca4085` (from a checkout with no `crates/`
  diff).
- Device and driver: `Vulkan0` (RX 9060 XT, Mesa RADV 26.3.1, kernel
  7.3.7-arch1-1); models `unsloth/Qwen3-1.7B-GGUF` and `unsloth/Qwen3-8B-GGUF`,
  both `Q4_K_M`.
- Command:
  `INFR_TUNE=attn_flash.sg_rows=false|true infr --config <empty file> bench <model> -p 512 -n 0 -d D -r 3 --dev Vulkan0 --json`,
  the default `llama-bench` workload; `false` is `attn_flash_warp_bm32`, `true`
  is `attn_flash_sg`.
- Arm order: three rounds, false,true / true,false / false,true, under
  `agent-lock perf`, 2026-12-07 10:15 to 11:10 (+08:00).
- Load: before every run the script waited for the 1-minute load below 1.0, VRAM
  in use below 1 GiB and the junction below 50 °C; load 0.07 to 0.98 and
  junction 47 to 49 °C at the starts, 49 to 89 °C at the ends (82 to 89 °C after
  the d32768 runs). Raw record: `~/infr-logs/remeasure/rows-results.txt` from
  `~/infr-logs/remeasure/rows.sh`.
- Each figure is one run's mean over its reps (`avg_ts`), in run order.

| Model      | Depth | `false` t/s, per run        | mean    | `true` t/s, per run         | mean    | true/false |
| ---------- | ----- | --------------------------- | ------- | --------------------------- | ------- | ---------- |
| Qwen3-1.7B | 0     | 8415.36 / 7219.53 / 7204.54 | 7613.14 | 7402.54 / 7383.45 / 7379.17 | 7388.39 | −3.0%      |
| Qwen3-1.7B | 8192  | 4622.09 / 4611.99 / 4607.96 | 4614.01 | 6538.99 / 6530.11 / 6533.61 | 6534.24 | +41.6%     |
| Qwen3-1.7B | 32768 | 1861.81 / 1860.45 / 1860.02 | 1860.76 | 3297.12 / 3297.26 / 3299.10 | 3297.83 | +77.2%     |
| Qwen3-8B   | 0     | 1997.31 / 1996.28 / 1999.14 | 1997.58 | 2025.03 / 2022.51 / 2023.87 | 2023.80 | +1.3%      |
| Qwen3-8B   | 8192  | 1244.11 / 1243.80 / 1244.00 | 1243.97 | 1601.89 / 1601.93 / 1599.77 | 1601.20 | +28.7%     |
| Qwen3-8B   | 32768 | 616.70 / 616.78 / 616.75    | 616.74  | 997.36 / 997.36 / 996.67    | 997.13  | +61.7%     |

Verdict: `true` wins at depth in every round (+41.6% and +77.2% on Qwen3-1.7B at
d8192 and d32768, +28.7% and +61.7% on Qwen3-8B); backs the row
`radv-rdna4-flash-sg-rows`.

### 2026-12-07: `attn_flash.force_bm32`, `false` against `true`

- Tree, device, driver, load rules and `INFR_TUNE` form as in the A/B above;
  model Qwen3-1.7B only.
- Command: `-p 512 -n 0 -d D -r 2` at d8192 and d32768; `false` is the 64-row
  `attn_flash_warp`, `true` is `attn_flash_warp_bm32`. Both arms set
  `attn_flash.sg_rows=false`: with it on, this card's default through the row
  above, the hd-128 f16 prefill takes `attn_flash_sg` whatever tile is picked,
  and the tile `force_bm32` chooses is never dispatched.
- Arm order: three alternated pairs, false,true / true,false / false,true.
- Load: 0.06 to 0.25 and junction 49 °C at every start; 73 °C at the end of the
  d8192 runs, 86 to 88 °C at d32768.

| Depth | `false` t/s, per run        | mean    | `true` t/s, per run         | mean    | true/false |
| ----- | --------------------------- | ------- | --------------------------- | ------- | ---------- |
| 8192  | 4370.14 / 4377.89 / 4373.18 | 4373.74 | 4612.73 / 4604.92 / 4610.29 | 4609.31 | +5.4%      |
| 32768 | 1732.61 / 1729.62 / 1729.83 | 1730.69 | 1861.35 / 1860.68 / 1860.24 | 1860.76 | +7.5%      |

Verdict: the 32-row tile wins by 5.4% and 7.5%; backs the row
`radv-rdna4-flash-bm32`.

### 2026-12-07: `mmv_mw.decode_int8@q4_k`, `true` against `false`

- Tree, device, driver and load rules as in the `sg_rows` A/B above; models
  Qwen3-1.7B and `unsloth/Llama-3.2-1B-Instruct-GGUF`, both `Q4_K_M`.
- Command:
  `INFR_TUNE=mmv_mw.decode_int8@q4_k=true|false infr --config <empty file> bench <model> -p 0 -n 256 -d D -r 3 --dev Vulkan0 --json`;
  `true` is int8 Q4_K decode, `false` float.
- Arm order: A B B A A B B A with A = `true`.
- Load: 0.05 to 0.58 and junction 49 to 50 °C at the starts; 61 to 72 °C at the
  ends. sclk was read after each run, and 10 of the 32 readings are idle (0 to
  36 MHz), so they do not compare the arms' clocks.

| Model        | Depth | `true` (int8) t/s, per run        | mean   | `false` (float) t/s, per run      | mean   | false/true |
| ------------ | ----- | --------------------------------- | ------ | --------------------------------- | ------ | ---------- |
| Qwen3-1.7B   | 0     | 219.93 / 222.35 / 222.43 / 222.39 | 221.78 | 226.06 / 227.33 / 227.37 / 226.44 | 226.80 | +2.3%      |
| Qwen3-1.7B   | 4096  | 167.84 / 168.10 / 167.81 / 168.12 | 167.97 | 170.46 / 169.66 / 170.96 / 170.96 | 170.51 | +1.5%      |
| Llama-3.2-1B | 0     | 286.96 / 286.99 / 288.90 / 287.67 | 287.63 | 294.64 / 292.98 / 292.31 / 289.56 | 292.37 | +1.6%      |
| Llama-3.2-1B | 4096  | 202.35 / 202.56 / 202.20 / 202.39 | 202.38 | 205.34 / 203.57 / 205.47 / 204.99 | 204.84 | +1.2%      |

Verdict: float wins by 1.2% to 2.3% and in every cell its slowest run beats the
fastest int8 run; backs the row `radv-rdna4-q4k-decode-float`.

### Flash prefill per-op profile (2026-11-30)

Kept on this page because `rx9060xt-amdwin.md` cites it
(`B-AMDWIN-PAGE-RADV-CITERS`); `../vulkan-long-context.md`, "Flash prefill
per-op profile, Mesa 25.3.5 (2026-11-30)" holds the same text, and this entry
goes when the owner repoints.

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
