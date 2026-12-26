# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — Mesa RADV

| Row                  | Value                                                                                                                                                                                                                                                                                        |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                                                                                                                                                                                                   |
| Device memory        | carve-out 2048 MiB (`amdgpu` reports `VRAM RAM=2048M`); device-local heap size not recorded                                                                                                                                                                                                  |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                                                                                                                                                                 |
| Driver               | Mesa RADV, 26.3.3 on 2026-12-26 (`vulkaninfo --summary`); 26.3.2 on 2026-12-20; 26.3.1 installed on 2026-12-07; the version of each entry below is in the entry or not recorded                                                                                                              |
| OS                   | Linux (Arch), kernel `7.3.10-arch1-1` (2026-12-26; `7.3.9-arch1-1` on 2026-12-20; `7.3.8-arch1-1` on 2026-12-17; `7.3.7-arch1-1` on 2026-12-07)                                                                                                                                              |
| Owner                | the 9950X3D PC, Linux                                                                                                                                                                                                                                                                        |
| Last full sweep      | 2026-12-26 at `4f919cdc` (`--standard --ctx 4096` for `Qwen3-0.6B` `Q4_K_M`, `Qwen3-1.7B` `Q4_K_M` and `ERNIE-4.5-0.3B-PT` `F16` against llama.cpp `7b923e60af`, build 13368); `Qwen3-0.6B` `pp512@d16k` and `tg128@d16k` 2026-12-17 at `d05d32ad` (llama.cpp `1579b02545`, `-ngl 99 -fa 1`) |

## Lagging (infr/llama < 1.0)

| Model             | Quant  | Shape          | infr t/s | llama.cpp t/s | infr/llama | Run |
| ----------------- | ------ | -------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B        | Q4_K_M | pp512@d0       |      639 |           640 |      0.998 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp16@d0        |      277 |           281 |      0.984 | 2   |
| Qwen3-0.6B        | Q4_K_M | tg64@d4k       |     40.5 |          40.9 |      0.990 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp4@d4k        |     61.3 |          92.4 |      0.664 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp4k@d0        |      318 |           371 |      0.857 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp8k@d0        |      202 |           246 |      0.821 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp512@d4k      |      193 |           237 |      0.815 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp4k@d4k       |      148 |           184 |      0.804 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp8@d4k        |     69.3 |           114 |      0.608 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp16@d4k       |     69.5 |           146 |      0.476 | 2   |
| Qwen3-0.6B        | Q4_K_M | tg256@d4k      |     40.1 |          40.6 |      0.988 | 2   |
| Qwen3-0.6B        | Q4_K_M | pg2048,256@d4k |      118 |           134 |      0.876 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp512@d16k     |       61 |            79 |       0.77 | 1   |
| Qwen3-1.7B        | Q4_K_M | pp512@d0       |      248 |           251 |      0.986 | 2   |
| Qwen3-1.7B        | Q4_K_M | tg64@d4k       |     22.4 |          23.4 |      0.956 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp4@d4k        |     42.6 |          48.8 |      0.873 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp4k@d0        |      178 |           196 |      0.910 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp8k@d0        |      134 |           154 |      0.871 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp512@d4k      |      131 |           151 |      0.869 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp4k@d4k       |      108 |           127 |      0.849 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp8@d4k        |     49.7 |          61.7 |      0.806 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp16@d4k       |     57.4 |          76.9 |      0.746 | 2   |
| Qwen3-1.7B        | Q4_K_M | tg256@d4k      |     22.3 |          23.3 |      0.956 | 2   |
| Qwen3-1.7B        | Q4_K_M | pg2048,256@d4k |     77.3 |          85.8 |      0.901 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp512@d0       |      636 |         1,078 |      0.590 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp4@d0         |      191 |           237 |      0.806 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp8@d0         |      207 |           310 |      0.669 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp16@d0        |      221 |           540 |      0.409 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | tg64@d4k       |     58.4 |          67.8 |      0.861 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp4@d4k        |     82.3 |           140 |      0.587 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp4k@d0        |      388 |           621 |      0.625 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp8k@d0        |      269 |           411 |      0.653 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp512@d4k      |      259 |           394 |      0.657 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp4k@d4k       |      206 |           307 |      0.669 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp2@d4k        |     75.4 |          95.7 |      0.788 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp8@d4k        |     87.2 |           148 |      0.589 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp16@d4k       |     90.7 |           272 |      0.334 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | tg256@d4k      |     57.8 |          67.8 |      0.852 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pg2048,256@d4k |      167 |           233 |      0.719 | 2   |

## Winning (infr/llama >= 1.0)

| Model             | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ----------------- | ------ | ---------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B        | Q4_K_M | tg128@d0   |     78.4 |          66.9 |      1.173 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp2@d0     |      176 |           119 |      1.477 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp4@d0     |      255 |           165 |      1.538 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp8@d0     |      323 |           203 |      1.595 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp2@d4k    |     52.9 |          51.9 |      1.020 | 2   |
| Qwen3-0.6B        | Q4_K_M | tg128@d16k |       18 |            17 |       1.05 | 1   |
| Qwen3-1.7B        | Q4_K_M | tg128@d0   |     30.4 |          30.0 |      1.014 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp2@d0     |     62.7 |          46.0 |      1.363 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp4@d0     |     88.9 |          64.1 |      1.388 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp8@d0     |      114 |          77.3 |      1.471 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp16@d0    |      150 |          99.7 |      1.505 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp2@d4k    |     34.2 |          32.2 |      1.063 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | tg128@d0   |     81.8 |          81.7 |      1.001 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | pp2@d0     |      166 |           152 |      1.094 | 2   |

The cells still owed:
[`tunable-shape-cells-behind`](../../backlog/tunable-shape-cells-behind.md).

### Runs

- **Run 1 — 2026-12-17, ABBA sweep, Qwen3-0.6B (shallow + `@d16k`) and
  Qwen3-1.7B (shallow); only the `Qwen3-0.6B` `pp512@d16k` and `tg128@d16k` rows
  remain, the rest were superseded by Run 2.**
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
  - Not run: `@d16k` and `@d32k` cells remain unmeasured on all three models
    except `Qwen3-0.6B` `pp512@d16k` and `tg128@d16k` (`Run 2` measured the
    shallow, `pp4k@d0` and `@d4k` cells).
- **Run 2 — 2026-12-26, `--standard --ctx 4096` sweep, `Qwen3-0.6B` and
  `Qwen3-1.7B` (`Q4_K_M`) and `ERNIE-4.5-0.3B-PT` (`F16`).**
  - infr: release at `4f919cdc`, ubatch 128.
  - llama.cpp: build commit `7b923e60af`, build 13368, `llama-bench` on `PATH`,
    ubatch 512 (`llama-bench` does not report its build type).
  - Driver: Mesa RADV 26.3.3, `--dev Vulkan1` (Ryzen 9 9950X3D iGPU); kernel
    `7.3.10-arch1-1`.
  - Models: `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`, `unsloth/Qwen3-1.7B-GGUF:Q4_K_M`
    and `unsloth/ERNIE-4.5-0.3B-PT-GGUF:F16`; KV `f16/f16`.
  - Command:
    `infr compare --standard --ctx 4096 --dev Vulkan1 -r 3 --llama-bench <llama-bench> <models>`.
  - Arm order: ABBA, 2 rounds per cell. Reps: `-r 3` after each tool's warm-up.
  - Load: 1-minute load at cell start 0.11 to 4.71 on `Qwen3-0.6B`, 0.08 to 0.42
    on `Qwen3-1.7B`, and 0.14 to 0.43 on `ERNIE-4.5-0.3B-PT`.
  - Not run: `@d16k` and `@d32k` cells on all three models; only the retained
    `Qwen3-0.6B` `pp512@d16k` and `tg128@d16k` from Run 1 were measured at those
    depths.
  - Ratios are the three-decimal ones `infr compare` printed.
