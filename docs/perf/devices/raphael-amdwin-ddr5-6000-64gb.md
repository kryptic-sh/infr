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

## Lagging (diff < 0%)

| Model               | Quant    | Shape              | infr | llama.cpp | diff | Run |
| ------------------- | -------- | ------------------ | ---- | --------- | ---- | --- |
| Qwen3-0.6B          | Q4_K_M   | tg64@d4096         | 34   | 35        | -4%  | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d4096          | 21   | 58        | -64% | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp2@d0             | 36   | 81        | -55% | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp4@d0             | 38   | 125       | -70% | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp8@d0             | 38   | 148       | -74% | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp16@d0            | 161  | 217       | -26% | 2   |
| Qwen3-0.6B          | Q4_K_M   | load@8k            | 117  | 134       | -12% | 2   |
| Qwen3-0.6B          | Q4_K_M   | load@16k           | 64   | 78        | -19% | 2   |
| Qwen3-0.6B          | Q4_K_M   | tg256@8k           | 24   | 25        | -4%  | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp2@8k             | 14   | 31        | -54% | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp4@8k             | 15   | 37        | -60% | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp8@8k             | 12   | 39        | -69% | 2   |
| Qwen3-0.6B          | Q4_K_M   | pp16@8k            | 29   | 33        | -13% | 2   |
| Qwen3-0.6B          | Q4_K_M   | turn pg2048,256@8k | 48   | 57        | -15% | 2   |
| Qwen3-1.7B          | Q4_K_M   | load@8k            | 88   | 94        | -7%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp2@8k             | 18   | 20        | -12% | 1   |
| Qwen3-1.7B          | Q4_K_M   | turn pg2048,256@8k | 39   | 41        | -4%  | 1   |
| Qwen3-1.7B          | Q8_0     | tg128              | 20   | 20        | -2%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg128              | 37   | 40        | -6%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg64@d4096         | 25   | 27        | -8%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | load@8k            | 88   | 94        | -6%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | tg256@8k           | 19   | 21        | -8%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@8k             | 18   | 27        | -33% | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@8k             | 31   | 32        | -2%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@8k             | 27   | 34        | -20% | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | turn pg2048,256@8k | 41   | 47        | -13% | 1   |
| Qwen3-8B            | Q6_K     | tg128              | 3    | 3         | -2%  | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp512              | 39   | 51        | -25% | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg128              | 3    | 4         | -29% | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | tg64@d4096         | 3    | 3         | -23% | 2   |
| Qwen3-30B-A3B (MoE) | Q4_K_M   | pp4@d4096          | 4    | 6         | -41% | 2   |

## Winning (diff >= 0%)

| Model               | Quant    | Shape      | infr | llama.cpp | diff  | Run |
| ------------------- | -------- | ---------- | ---- | --------- | ----- | --- |
| Qwen3-0.6B          | Q4_K_M   | pp512      | 524  | 449       | +17%  | 2   |
| Qwen3-0.6B          | Q4_K_M   | tg128      | 61   | 58        | +4%   | 2   |
| Qwen3-0.6B          | Q4_K_M   | tg256@16k  | 16   | 15        | +4%   | 2   |
| Qwen3-1.7B          | Q4_K_M   | pp512      | 211  | 187       | +13%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | tg128      | 32   | 25        | +27%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | tg64@d4096 | 23   | 20        | +15%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d4096  | 47   | 34        | +37%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp2@d0     | 73   | 38        | +93%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp4@d0     | 103  | 51        | +103% | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp8@d0     | 127  | 52        | +146% | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp16@d0    | 111  | 81        | +38%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | tg256@8k   | 18   | 15        | +21%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp4@8k     | 30   | 25        | +22%  | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp8@8k     | 26   | 25        | +4%   | 1   |
| Qwen3-1.7B          | Q4_K_M   | pp16@8k    | 42   | 38        | +12%  | 1   |
| Qwen3-1.7B          | Q8_0     | pp512      | 220  | 191       | +15%  | 1   |
| Qwen3-1.7B          | Q8_0     | tg64@d4096 | 15   | 13        | +15%  | 1   |
| Qwen3-1.7B          | Q8_0     | pp4@d4096  | 37   | 29        | +27%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp512      | 226  | 186       | +21%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d4096  | 48   | 45        | +5%   | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp2@d0     | 73   | 59        | +24%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp4@d0     | 106  | 79        | +34%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp8@d0     | 134  | 91        | +47%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@d0    | 121  | 81        | +49%  | 1   |
| Ternary-Bonsai-1.7B | Q2_0_g64 | pp16@8k    | 44   | 40        | +10%  | 1   |
| Qwen3-8B            | Q6_K     | pp512      | 45   | 30        | +50%  | 2   |
| Qwen3-8B            | Q6_K     | tg64@d4096 | 3    | 2         | +20%  | 2   |
| Qwen3-8B            | Q6_K     | pp4@d4096  | 6    | 4         | +35%  | 2   |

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
- **Run 2 — 2026-12-05 sweep rows retained from `4c3febe3`, `Qwen3-0.6B`
  `Q4_K_M`, `Qwen3-8B` `Q6_K` and `Qwen3-30B-A3B (MoE)` `Q4_K_M`.**
  - infr: release at `4c3febe3`; same sweep conditions, oracle (`5676dfbe0`),
    driver and commands as Run 1.
