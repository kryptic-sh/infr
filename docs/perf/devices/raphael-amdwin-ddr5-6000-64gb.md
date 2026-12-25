# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                                    |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                                                                                                                                                                                               |
| Device memory        | carve-out 2048 MiB (BIOS setting, as on the Linux page); device-local heap 31.56 GiB plus a 256 MiB device-local host-visible heap (`../vulkan-uma-memory.md`)                                                                                                                           |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB                                                                                                                                                                                             |
| Driver               | AMD Software 25.10.42 (Vulkan driverVersion 2.0.353, driver package 32.0.21042.62), installed 2026-10-22 (`AMD_PROPRIETARY`, `driver_version=0x800161`, `INFR_DEV=Vulkan1`). Figures recorded before that date as 2.0.353 may be from 25.10.36, which has the same Vulkan driver version |
| OS                   | Windows 11 (`../cpu.md` names it for this host); build not recorded                                                                                                                                                                                                                      |
| Owner                | the 9950X3D PC, Windows install                                                                                                                                                                                                                                                          |
| Last full sweep      | 2026-12-05 at `9c47268e` (1.7B Q4_K_M / Q8_0, Ternary-Bonsai) and `4c3febe3` (0.6B, 8B, 30B-A3B); llama.cpp `5676dfbe0`                                                                                                                                                                  |

## Lagging (infr/llama < 1.0)

| Model               | Quant    | Shape              | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------------- | -------- | ------------------ | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B          | Q4_K_M   | tg64@d4096         | 34       | 35            | 0.971      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d4096          | 21       | 58            | 0.362      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d0             | 36       | 81            | 0.444      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d0             | 38       | 125           | 0.304      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d0             | 38       | 148           | 0.257      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d0            | 161      | 217           | 0.742      | 2   |
| Qwen3-0.6B          | Q4_K_M   | load@8k            | 117      | 134           | 0.873      | 2   |
| Qwen3-0.6B          | Q4_K_M   | load@16k           | 64       | 78            | 0.821      | 2   |
| Qwen3-0.6B          | Q4_K_M   | tg256@8k           | 24       | 25            | 0.960      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp2@8k             | 14       | 31            | 0.452      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp4@8k             | 15       | 37            | 0.405      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp8@8k             | 12       | 39            | 0.308      | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp16@8k            | 29       | 33            | 0.879      | 2   |
| Qwen3-0.6B          | Q4_K_M   | turn pg2048,256@8k | 48       | 57            | 0.842      | 2   |
| Qwen3-1.7B          | Q4_K_M   | load@8k            | 88       | 94            | 0.936      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp2@8k             | 18       | 20            | 0.900      | 1   |
| Qwen3-1.7B          | Q4_K_M   | turn pg2048,256@8k | 39       | 41            | 0.951      | 1   |
| Qwen3-1.7B          | Q8_0     | tg128              | 20       | 20            | 0.980      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg128              | 37       | 40            | 0.925      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg64@d4096         | 25       | 27            | 0.926      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | load@8k            | 88       | 94            | 0.936      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg256@8k           | 19       | 21            | 0.905      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@8k             | 18       | 27            | 0.667      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@8k             | 31       | 32            | 0.969      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@8k             | 27       | 34            | 0.794      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | turn pg2048,256@8k | 41       | 47            | 0.872      | 1   |
| Qwen3-8B            | Q6_K     | tg128              | 3        | 3             | 0.980      | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512              | 39       | 51            | 0.765      | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128              | 3        | 4             | 0.750      | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg64@d4096         | 3        | 3             | 0.770      | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d4096          | 4        | 6             | 0.667      | 2   |

## Winning (infr/llama >= 1.0)

| Model               | Quant    | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------------- | -------- | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B          | Q4_K_M   | pp512      | 524      | 449           | 1.167      | 2   |
| Qwen3-0.6B          | Q4_K_M   | tg128      | 61       | 58            | 1.052      | 2   |
| Qwen3-0.6B          | Q4_K_M   | tg256@16k  | 16       | 15            | 1.067      | 2   |
| Qwen3-1.7B          | Q4_K_M   | pp512      | 211      | 187           | 1.128      | 1   |
| Qwen3-1.7B          | Q4_K_M   | tg128      | 32       | 25            | 1.280      | 1   |
| Qwen3-1.7B          | Q4_K_M   | tg64@d4096 | 23       | 20            | 1.150      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d4096  | 47       | 34            | 1.382      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d0     | 73       | 38            | 1.921      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d0     | 103      | 51            | 2.020      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d0     | 127      | 52            | 2.442      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d0    | 111      | 81            | 1.370      | 1   |
| Qwen3-1.7B          | Q4_K_M   | tg256@8k   | 18       | 15            | 1.200      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp4@8k     | 30       | 25            | 1.200      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp8@8k     | 26       | 25            | 1.040      | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp16@8k    | 42       | 38            | 1.105      | 1   |
| Qwen3-1.7B          | Q8_0     | pp512      | 220      | 191           | 1.152      | 1   |
| Qwen3-1.7B          | Q8_0     | tg64@d4096 | 15       | 13            | 1.154      | 1   |
| Qwen3-1.7B          | Q8_0     | pp4@d4096  | 37       | 29            | 1.276      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512      | 226      | 186           | 1.215      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d4096  | 48       | 45            | 1.067      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d0     | 73       | 59            | 1.237      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d0     | 106      | 79            | 1.342      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d0     | 134      | 91            | 1.473      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d0    | 121      | 81            | 1.494      | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@8k    | 44       | 40            | 1.100      | 1   |
| Qwen3-8B            | Q6_K     | pp512      | 45       | 30            | 1.500      | 2   |
| Qwen3-8B            | Q6_K     | tg64@d4096 | 3        | 2             | 1.500      | 2   |
| Qwen3-8B            | Q6_K     | pp4@d4096  | 6        | 4             | 1.500      | 2   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the decode
analysis is [`../vulkan-decode.md`](../vulkan-decode.md).

### Runs

- **Run 1 — 2026-12-05 sweep, `Qwen3-1.7B` `Q4_K_M` and `Q8_0` and
  `Ternary-Bonsai-1.7B` `Q2_0_g64`.**
  - infr: release at `9c47268e`, with
    `mmv_mrow.{wide_out_f_max,m16_wide_out_f_max} = 65536` defaults and
    `amd-proprietary-rdna2-integrated-mmq-wide` `128x64` active; `--config`
    empty file, f16 KV, `ubatch 128`, submit split/128 default for 2-CU
    integrated parts.
  - llama.cpp: native `llama-bench.exe` built from `ref/llama.cpp` (`5676dfbe0`,
    `-DGGML_VULKAN=ON`, release).
  - Driver: AMD Software 25.10.42 (Vulkan driverVersion 2.0.353, driver package
    32.0.21042.62), `AMD_PROPRIETARY`, `driver_version=0x800161`,
    `INFR_DEV=Vulkan1`, Ryzen 9 9950X3D host, 64 GB DDR5-6000 MT/s unified
    memory, 2 CUs, 32 KB compute shared memory, `f16cm:n`, `i8dot:y`,
    `tune:3854f17c`.
  - Commands: shallow rows `infr compare --sweep --dev Vulkan1` (`r=3`); depth
    rows `infr compare --dev Vulkan1 --ctx 8192 --turn 2048,256 --reps 1` on
    `Qwen3-0.6B`, `Qwen3-1.7B`, and `Ternary-Bonsai-1.7B`, plus `load@16k` and
    `tg256@16k` on `Qwen3-0.6B`.
  - Arm order: not recorded. Reps: `-r 3` shallow, `--reps 1` depth. Load: not
    recorded. Spread: not recorded.
  - Ratio precision: where the printed integer t/s are equal, the ratio is
    derived from the source's recorded diff.
- **Run 2 — 2026-12-05 sweep rows retained from `4c3febe3`, `Qwen3-0.6B`
  `Q4_K_M`, `Qwen3-8B` `Q6_K` and `Qwen3-30B-A3B (MoE)` `Q4_K_M`.**
  - infr: release at `4c3febe3`; same sweep conditions, oracle (`5676dfbe0`),
    driver and commands as Run 1.
  - Ratio precision: where the printed integer t/s are equal, the ratio is
    derived from the source's recorded diff.
