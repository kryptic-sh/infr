# Ryzen 5 7600 iGPU (Raphael, RDNA2, DDR5-5600 32 GB) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon(TM) Graphics, Raphael iGPU, RDNA2, 2 CUs, device ID 0x164e; `infr` classifies it `AmdRdna2`                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Device memory        | carve-out 512 MiB (dedicated; `HardwareInformation.qwMemorySize` = 536870912 under the same display-driver registry key as the Driver row); Vulkan device-local heap 10.54 GiB, and a second heap of 5.27 GiB, both read from full `vulkaninfo` output (`memoryHeaps` and `memoryTypes`) on 2026-12-07                                                                                                                                                                                                                        |
| Host                 | AMD Ryzen 5 7600 6-Core Processor; DDR5, 2 x 16 GB (F5-5600J2834F16G) at a configured 5600 MT/s, dual channel (P0 CHANNEL A DIMM 1, P0 CHANNEL B DIMM 1), 32 GiB                                                                                                                                                                                                                                                                                                                                                              |
| Driver               | AMD Software 26.11.2 (Vulkan driverVersion 2.0.353, driver package 32.0.21045.29003), read on this machine 2026-12-07: driverVersion and driverInfo "26.11.2 (AMD proprietary shader compiler)" with `vulkaninfo --summary` (Vulkan SDK 1.4.363.0); the driver package from the registry value `DriverVersion` under `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\<adapter>`, with `DriverDate` 11-17-2026. The 2026-11-28/29 bring-up figures were measured on the same driverVersion |
| OS                   | Windows 11 Home 10.0.26300 (the 26H2 feature update; the build read from the System event log, EventLog event 6009 at 10:46:55 +08:00, and the install time from event 19 "Installation Successful" at 2026-12-07 10:49:05 +08:00)                                                                                                                                                                                                                                                                                            |
| Owner                | `windows-9060xt-infr`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Last full sweep      | none; partial sweep 2026-12-08 at `a26f2606` (release): the shallow cells of three models and the `Qwen3-0.6B` depth cells up to `pp8@d0`; llama.cpp `b3dceab` (Release)                                                                                                                                                                                                                                                                                                                                                      |

## Summary table

| Model             | Quant  | Shape                      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ----------------- | ------ | -------------------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B        | Q4_K_M | pp512@d0                   |      481 |           437 |       1.10 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg128@d0                   |       43 |            25 |       1.70 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp2@d0                     |       98 |            40 |       2.47 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d0                     |      150 |            69 |       2.16 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp8@d0                     |      225 |           106 |       2.13 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg64@d4k                   |       23 |            16 |       1.47 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d4k                    |       53 |            35 |       1.53 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp16k@d0                   |       56 |            72 |       0.77 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp32k@d0                   |       28 |            39 |       0.70 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp2@d16k                   |        6 |             4 |       1.28 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d16k                   |       12 |            11 |       1.08 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp2@d32k                   |        2 |             2 |       0.98 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d32k                   |        5 |             5 |       1.12 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg256@d16k                 |        7 |             7 |       1.08 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg256@d32k                 |        4 |             4 |       0.95 | 1   |
| Qwen3-0.6B        | Q4_K_M | every other required shape |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp512@d0                   |      201 |           182 |       1.10 | 1   |
| Qwen3-1.7B        | Q4_K_M | tg128@d0                   |       16 |            11 |       1.42 | 1   |
| Qwen3-1.7B        | Q4_K_M | tg64@d4k                   |       12 |             9 |       1.35 | 1   |
| Qwen3-1.7B        | Q4_K_M | pp4@d4k                    |       32 |            23 |       1.40 | 1   |
| Qwen3-1.7B        | Q4_K_M | every other required shape |     owed |          owed |       owed | —   |
| ERNIE-4.5-0.3B-PT | F16    | every required shape       |     owed |          owed |       owed | —   |
| Qwen3-8B          | Q6_K   | pp512@d0                   |       40 |            29 |       1.39 | 1   |
| Qwen3-8B          | Q6_K   | tg128@d0                   |        2 |             3 |       0.90 | 1   |
| Qwen3-8B          | Q6_K   | tg64@d4k                   |        2 |             2 |       1.18 | 1   |
| Qwen3-8B          | Q6_K   | pp4@d4k                    |        6 |             5 |       1.44 | 1   |

### Runs

The ratio is the one `infr compare` printed (two decimals).

1. **2026-12-08, partial sweep, `Qwen3-0.6B` and `Qwen3-1.7B` `Q4_K_M`,
   `Qwen3-8B` `Q6_K`.** The integer t/s at these rates hide the ratio's
   precision on the 8B and the deep cells: a ratio from 2 / 3 or 4 / 4 t/s can
   move by tens of percent with the rounding alone, so read those as orders of
   magnitude.
   - infr: release at `a26f2606` (code identical to `039f68a2`), `--config` an
     empty file.
   - llama.cpp: `b3dceab` (2026-12-07), Vulkan; build type Release.
   - Driver: AMD Software 26.11.2, Vulkan driverVersion 2.0.353, `Vulkan1`
     (Raphael, RDNA2). The tuning fixture dump from the 2026-11-28/29 bring-up
     build `d82a7611`, not from this run:
     [`../rdna4-amdwin/tune-show-Vulkan1.json`](../rdna4-amdwin/tune-show-Vulkan1.json).
   - Commands: shallow cells
     `infr compare --sweep --dev Vulkan1 -r 3 --config <empty.toml> --llama-bench <llama-bench> unsloth/Qwen3-0.6B-GGUF:Q4_K_M unsloth/Qwen3-1.7B-GGUF:Q4_K_M unsloth/Qwen3-8B-GGUF:Q6_K`;
     depth cells, once per model in that order,
     `infr compare --dev Vulkan1 --ctx 16384 --ctx 32768 --reps 1 --config <empty.toml> --llama-bench <llama-bench> <model>`.
   - Arm order: not recorded. Reps: `-r 3` shallow, `--reps 1` depth.
   - Load: under `gatr perf`, started 2026-12-08 22:29 +08:00, agent jobs
     drained; desktop load not recorded. The depth run was stopped at the
     wrap-up partway through `Qwen3-0.6B`, after about 5 hours, so the shallow
     cells are complete and the depth cells are those listed in the table.
   - Ubatch: tool-default at depth (the depth outputs print
     `ubatch: tool-default`); the shallow output prints none.

## Dated A/Bs

### 2026-12-22: the run decode of `Q1_0` and `PTQ1_0`, before against after

Setup:

- Trees: old is `e179c15e`; new is `e179c15e` plus the 32-element run decode in
  `native_decode.glsl` ([`../../models/bonsai.md`](../../models/bonsai.md)).
  Release builds.
- Device and driver: Vulkan1, AMD Windows 26.11.2.
- Models: `prism-ml/Bonsai-1.7B-gguf:Q1_0` and
  `prism-ml/Ternary-Bonsai-2-2B-gguf:PTQ1_0`.
- Command:
  `infr --config <empty file> bench <model> <shape> --dev Vulkan1 --json`, where
  `<shape>` is `-p 512 -n 0 -r 1` (`pp512@d0`), `-p 0 -n 32 -r 2` (`tg32@d0`) or
  `-p 512 -n 0 -d 2048 -r 1` (`pp512@d2048`). Default ubatch (128), `f16` KV.
- Arm order: old, new, new, old per cell, under `gatr perf`. The second old run
  of `PTQ1_0` `pp512@d2048` was not taken (about 20 minutes a run), so that
  cell's old figure is one run. No llama.cpp arm.

| Model     | Shape       | old 1 | new 1 | new 2 |   old 2 |     old mean | new mean | new/old |
| --------- | ----------- | ----: | ----: | ----: | ------: | -----------: | -------: | ------: |
| Q1_0 1.7B | pp512@d0    |  5.64 | 11.58 | 11.58 |    5.65 |         5.64 |    11.58 |    2.05 |
| Q1_0 1.7B | tg32@d0     |  4.46 |  8.71 |  8.77 |    4.46 |         4.46 |     8.74 |    1.96 |
| Q1_0 1.7B | pp512@d2048 |  5.59 | 11.34 | 11.34 |    5.59 |         5.59 |    11.34 |    2.03 |
| PTQ1_0 2B | pp512@d0    |  2.40 | 11.35 | 11.34 |    2.40 |         2.40 |    11.35 |    4.73 |
| PTQ1_0 2B | tg32@d0     |  1.66 |  7.28 |  7.29 |    1.68 |         1.67 |     7.29 |    4.37 |
| PTQ1_0 2B | pp512@d2048 |  2.39 | 11.29 | 11.29 | not run | 2.39 (1 run) |    11.29 |    4.72 |

Verdict: every new run is above every old run, 1.96x to 4.73x; backs the run
decode, which has no tuning parameter.

The 2026-12-13 WDDM video-memory budget probe is in
`docs/perf/vulkan-uma-memory.md` ("The WDDM video-memory budget probe"); the
2026-11-28/29 bring-up measurements are in `docs/backends/igpu.md` ("Tuning rows
the Ryzen 5 7600 iGPU matches under the AMD Windows driver"),
`docs/testing/gpu-tolerance.md` ("windows-9060xt-infr: the 2026-11-28/29
bring-up gate runs"), `docs/perf/vulkan-decode.md` ("Microbenchmarks at the AMD
Windows bring-up") and `docs/perf/vulkan-long-context.md` ("The AMD Windows
driver at depth").
