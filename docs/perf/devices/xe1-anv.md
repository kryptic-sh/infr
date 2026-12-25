# Intel Xe1 (RPL-U iGPU, Xe-LP, 11.48 GiB unified) — Mesa ANV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                              |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Intel Graphics (RPL-U), Xe-LP, PCI id `0xa721` (the closed plan 19; see [`intel-igpu-performance`](../../backlog/intel-igpu-performance.md)); EU count not recorded (the driver reports none, and the id ships in 80 and 96 EU parts)                                                                                                                                              |
| Device memory        | carve-out not recorded; device-local heap 11.48 GiB, shared with the host (`vulkaninfo`; `infr devices` reports 11.5 GiB device-local)                                                                                                                                                                                                                                             |
| Host                 | 13th Gen Intel Core i7-1355U; 15 GiB total memory (`free -g`); memory type, configured speed and channel count not recorded                                                                                                                                                                                                                                                        |
| Driver               | Mesa ANV 26.3.1 (`vulkaninfo` `driverInfo` `Mesa 26.3.1-arch1.3` on 2026-12-07; `INFR_DEV=Vulkan0`); an entry below that names no version did not record it                                                                                                                                                                                                                        |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 on 2026-12-07 (`uname -r`); the 2026-12-05 sweep ran on `7.3.6-arch1-2`                                                                                                                                                                                                                                                                           |
| Owner                | `office-infr`                                                                                                                                                                                                                                                                                                                                                                      |
| Last full sweep      | 2026-12-05 at `e723a3e3` (`tune:59ed822e`, `ubatch=256`), with rows marked in the table re-measured at `706a435c` and on 2026-12-07; llama.cpp `d8c5a344f` (`-DGGML_VULKAN=ON`, release), `llama-bench` flags not recorded; and Ternary-Bonsai-1.7B, -4B, -8B and -2.5-27B `Q2_0_g64` at `706a435c` (baseline `dcf4d07a`, `tune:301d1221`), 2026-12-05, against the same llama.cpp |

## Lagging (diff < 0%)

| Model         | Quant  | Shape     | infr | llama.cpp | diff   | Run |
| ------------- | ------ | --------- | ---- | --------- | ------ | --- |
| Qwen3-0.6B    | Q4_K_M | pp512     | 930  | 1,135     | -18%   | 1   |
| Qwen3-0.6B    | Q4_K_M | pp4@d4096 | 45   | 70        | -35%   | 1   |
| Qwen3-0.6B    | Q4_K_M | pp8@d0    | 195  | 197       | -1%    | 1   |
| Qwen3-0.6B    | Q4_K_M | pp2@8k    | 16   | 27        | -39%   | 1   |
| Qwen3-0.6B    | Q4_K_M | pp4@8k    | 27   | 45        | -41%   | 1   |
| Qwen3-0.6B    | Q4_K_M | pp8@8k    | 43   | 57        | -24%   | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512     | 365  | 544       | -33%   | 1   |
| Qwen3-1.7B    | Q4_K_M | pp4@d4096 | 32   | 42        | -24%   | 1   |
| Qwen3-1.7B    | Q4_K_M | pp2@8k    | 14   | 18        | -25%   | 1   |
| Qwen3-1.7B    | Q4_K_M | pp4@8k    | 22   | 33        | -35%   | 1   |
| Qwen3-1.7B    | Q4_K_M | pp8@8k    | 35.7 | 41        | -12.9% | 2   |
| gemma-3-1b-it | Q4_K_M | pp512     | 681  | 835       | -19%   | 1   |
| gemma-3-1b-it | Q4_K_M | load@16k  | 465  | 499       | -7%    | 1   |
| gemma-3-1b-it | Q4_K_M | pp4@16k   | 52   | 59        | -11%   | 1   |
| gemma-3-1b-it | Q4_K_M | pp8@16k   | 70.8 | 85        | -16.7% | 3   |
| gemma-3-1b-it | Q4_K_M | pp16@16k  | 92   | 111       | -17%   | 1   |

## Winning (diff >= 0%)

| Model         | Quant  | Shape               | infr  | llama.cpp | diff   | Run |
| ------------- | ------ | ------------------- | ----- | --------- | ------ | --- |
| Qwen3-0.6B    | Q4_K_M | tg128               | 43    | 40        | +9%    | 1   |
| Qwen3-0.6B    | Q4_K_M | tg64@d4096          | 22    | 21        | +5%    | 1   |
| Qwen3-0.6B    | Q4_K_M | pp2@d0              | 88    | 77        | +14%   | 1   |
| Qwen3-0.6B    | Q4_K_M | pp4@d0              | 156   | 139       | +12%   | 1   |
| Qwen3-0.6B    | Q4_K_M | pp16@d0             | 376   | 243       | +55%   | 1   |
| Qwen3-0.6B    | Q4_K_M | load@8k             | 274   | 198       | +38%   | 1   |
| Qwen3-0.6B    | Q4_K_M | load@16k            | 151   | 103       | +47%   | 1   |
| Qwen3-0.6B    | Q4_K_M | load@32k            | 75    | 53        | +43%   | 1   |
| Qwen3-0.6B    | Q4_K_M | tg256@8k            | 15    | 14        | +2%    | 1   |
| Qwen3-0.6B    | Q4_K_M | tg256@16k           | 9     | 9         | +1%    | 1   |
| Qwen3-0.6B    | Q4_K_M | pp16@8k             | 85    | 61        | +39%   | 1   |
| Qwen3-0.6B    | Q4_K_M | turn pg2048,256@8k  | 66    | 54        | +23%   | 1   |
| Qwen3-1.7B    | Q4_K_M | tg128               | 17    | 16        | +4%    | 1   |
| Qwen3-1.7B    | Q4_K_M | tg64@d4096          | 12    | 12        | +3%    | 1   |
| Qwen3-1.7B    | Q4_K_M | pp2@d0              | 41    | 31        | +32%   | 1   |
| Qwen3-1.7B    | Q4_K_M | pp4@d0              | 66    | 62        | +8%    | 1   |
| Qwen3-1.7B    | Q4_K_M | pp8@d0              | 91.4  | 84        | +8.8%  | 2   |
| Qwen3-1.7B    | Q4_K_M | pp16@d0             | 156.4 | 106       | +47.5% | 2   |
| Qwen3-1.7B    | Q4_K_M | load@8k             | 188   | 167       | +12%   | 1   |
| Qwen3-1.7B    | Q4_K_M | tg256@8k            | 9     | 9         | +1%    | 1   |
| Qwen3-1.7B    | Q4_K_M | pp16@8k             | 67.7  | 46        | +47.2% | 2   |
| Qwen3-1.7B    | Q4_K_M | turn pg2048,256@8k  | 48    | 42        | +14%   | 1   |
| gemma-3-1b-it | Q4_K_M | tg128               | 21    | 20        | +4%    | 1   |
| gemma-3-1b-it | Q4_K_M | tg64@d4096          | 20    | 20        | +3%    | 1   |
| gemma-3-1b-it | Q4_K_M | pp4@d4096           | 72    | 66        | +8%    | 1   |
| gemma-3-1b-it | Q4_K_M | pp2@d0              | 57    | 39        | +48%   | 1   |
| gemma-3-1b-it | Q4_K_M | pp4@d0              | 87    | 73        | +20%   | 1   |
| gemma-3-1b-it | Q4_K_M | pp8@d0              | 139.4 | 109       | +27.9% | 2   |
| gemma-3-1b-it | Q4_K_M | pp16@d0             | 268.6 | 154       | +74.4% | 2   |
| gemma-3-1b-it | Q4_K_M | load@8k             | 572   | 561       | +2%    | 1   |
| gemma-3-1b-it | Q4_K_M | tg256@8k            | 20    | 19        | +4%    | 1   |
| gemma-3-1b-it | Q4_K_M | tg256@16k           | 19    | 19        | +3%    | 1   |
| gemma-3-1b-it | Q4_K_M | pp2@8k              | 45    | 34        | +31%   | 1   |
| gemma-3-1b-it | Q4_K_M | pp4@8k              | 65    | 61        | +7%    | 1   |
| gemma-3-1b-it | Q4_K_M | pp8@8k              | 94.3  | 92        | +2.5%  | 3   |
| gemma-3-1b-it | Q4_K_M | pp16@8k             | 135.7 | 124       | +9.4%  | 2   |
| gemma-3-1b-it | Q4_K_M | pp2@16k             | 39    | 33        | +21%   | 1   |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@8k  | 134   | 130       | +3%    | 1   |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@16k | 117   | 110       | +6%    | 1   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the decode
analysis is [`../vulkan-decode.md`](../vulkan-decode.md).

### Runs

- **Run 1 — 2026-12-05 sweep, `Qwen3-0.6B`, `Qwen3-1.7B` and `gemma-3-1b-it`
  (`Q4_K_M`).**
  - infr: release base at `e723a3e3`, `tune:59ed822e`, `ubatch=256`, with
    `--config` empty file and f16 KV.
  - llama.cpp: `d8c5a344f` built from `ref/llama.cpp` (`-DGGML_VULKAN=ON`,
    release); `llama-bench` flags not recorded.
  - Driver: Mesa ANV 26.3.1 (`INTEL_OPEN_SOURCE_MESA`,
    `driver_version=0x6803001`), `INFR_DEV=Vulkan0`, 13th Gen Intel Core
    i7-1355U host, kernel `7.3.6-arch1-2`, 11.48 GiB unified device-local RAM,
    48 KB shared memory, subgroup 8–32, preferred 16.
  - Commands: shallow rows `infr compare --sweep --dev Vulkan0 -r 3`; depth rows
    `infr compare --dev Vulkan0 --reps 1` at `8192` (`--turn 2048,256`) on all
    three models, plus `16384` on `gemma-3-1b-it` and `load@16k`, `load@32k` and
    `tg256@16k` on `Qwen3-0.6B`.
  - Arm order: not recorded. Reps: `-r 3` shallow, `--reps 1` depth. Spread
    between rounds: not recorded.
  - Load: under `agent-lock perf`; load values not recorded.
  - Ubatch: `256`.
- **Run 2 — 2026-12-07, `Qwen3-1.7B` and `gemma-3-1b-it` `pp8`/`pp16` rows
  re-measured at `706a435c` after Slice 12.**
  - infr: `706a435c` (`infr bench --dev Vulkan0`, cold `pp8`/`pp16` `r=3`, depth
    `r=1`, f16 KV) after Slice 12 raised `mmv_mrow.wide_out_f_max` and
    `mmv_mrow.m16_wide_out_f_max` to `65536`.
  - llama.cpp: `d8c5a344f` numbers from the `e723a3e3` sweep.
  - Driver: Mesa ANV 26.3.1 (header, 2026-12-07); kernel `7.3.7-arch1-1`.
  - Arm order: not recorded. Reps: `-r 3` cold, `-r 1` depth. Load: not
    recorded. Ubatch: not recorded.
- **Run 3 — 2026-12-07, `gemma-3-1b-it` `pp8@8k` and `pp8@16k` re-measured after
  Slice 14A.**
  - infr: sha not recorded (the change landed as `3f5d49d4`);
    `infr bench --dev Vulkan0 -p 8 -n 0 -d D -r 1`, 3 rounds interleaved with
    `--set kernels.vulkan.tune.attn_nc_fa.min_head_rows=1` (the routing before).
  - llama.cpp: `d8c5a344f` numbers from the `e723a3e3` sweep.
  - Driver: Mesa ANV 26.3.1.
  - Arm order: 3 interleaved rounds. Reps: `-r 1` per round. Load: under
    `agent-lock perf`; the 8k cell began at a 1-minute load average of 14.3, 0.5
    at its end. Ubatch: not recorded.
