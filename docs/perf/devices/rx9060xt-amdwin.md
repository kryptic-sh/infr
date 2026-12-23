# RX 9060 XT (RDNA4, 16 GB) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 9060 XT, RDNA4 (GFX1200), 32 CUs, device ID 0x7590; `infr` classifies it `AmdRdna4` (the float8 rule)                                                                                                                                                                                                                                                                                                                                                                            |
| Device memory        | 15.92 GiB VRAM; Resizable BAR on (memory type 2 is `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` on the 15.92 GiB heap); the heap size and memory-type flags read from full `vulkaninfo` output (`memoryHeaps` and `memoryTypes`) on 2026-12-07, and the 15.92 GiB also as the display driver registry key's `HardwareInformation.qwMemorySize` = 17095983104 (see the Driver row)                                                                                                           |
| Host                 | AMD Ryzen 5 7600 6-Core Processor; DDR5, 2 x 16 GB (F5-5600J2834F16G) at a configured 5600 MT/s, dual channel (P0 CHANNEL A DIMM 1, P0 CHANNEL B DIMM 1), 32 GiB                                                                                                                                                                                                                                                                                                                               |
| Driver               | AMD Software 26.11.2 (Vulkan driverVersion 2.0.416, driver package 32.0.32029.2010), read on this machine 2026-12-07: driverVersion and driverInfo "26.11.2 (LLPC)" with `vulkaninfo --summary` (Vulkan SDK 1.4.363.0); the driver package from the registry value `DriverVersion` under `HKLM\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}\<adapter>`, with `DriverDate` 11-18-2026. The 2026-11-28/29 figures below were measured on the same driverVersion |
| OS                   | Windows 11 Home 10.0.26300 (the 26H2 feature update; the build read from the System event log, EventLog event 6009 at 10:46:55 +08:00, and the install time from event 19 "Installation Successful" at 2026-12-07 10:49:05 +08:00)                                                                                                                                                                                                                                                             |
| Owner                | `windows-9060xt-infr`                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| Last full sweep      | 2026-12-14 at `633b548e` (release); llama.cpp `b3dceab` (MSVC 19.44, x64, Vulkan, shared library; build type not recorded); `Qwen3-8B` `Q6_K` from 2026-12-08 at `a26f2606`                                                                                                                                                                                                                                                                                                                    |

## Summary table

| Model             | Quant  | Shape                | infr t/s | llama.cpp t/s | infr/llama | Run |
| ----------------- | ------ | -------------------- | -------: | ------------: | ---------: | --- |
| Qwen3-0.6B        | Q4_K_M | pp512@d0             |   22,575 |        25,561 |       0.88 | 1   |
| Qwen3-0.6B        | Q4_K_M | tg128@d0             |      423 |           481 |       0.88 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp2@d0               |      585 |           880 |       0.67 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp4@d0               |    1,343 |         1,526 |       0.88 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp8@d0               |    1,805 |         2,272 |       0.79 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp16@d0              |    3,030 |         3,396 |       0.89 | 2   |
| Qwen3-0.6B        | Q4_K_M | tg64@d4k             |      264 |           270 |       0.98 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp4@d4k              |      559 |           683 |       0.82 | 1   |
| Qwen3-0.6B        | Q4_K_M | pp8k@d0              |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp16k@d0             |    7,155 |         8,367 |       0.86 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp32k@d0             |    4,129 |         4,893 |       0.84 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp512@d16k           |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp512@d32k           |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp4k@d16k            |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp4k@d32k            |     owed |          owed |       owed | —   |
| Qwen3-0.6B        | Q4_K_M | pp2@d16k             |      122 |           196 |       0.62 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp4@d16k             |      143 |           401 |       0.36 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp8@d16k             |      448 |           581 |       0.77 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp16@d16k            |      828 |         1,122 |       0.74 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp2@d32k             |       66 |           124 |       0.53 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp4@d32k             |       74 |           239 |       0.31 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp8@d32k             |      262 |           434 |       0.60 | 2   |
| Qwen3-0.6B        | Q4_K_M | pp16@d32k            |      502 |           853 |       0.59 | 2   |
| Qwen3-0.6B        | Q4_K_M | tg256@d16k           |      120 |           123 |       0.97 | 2   |
| Qwen3-0.6B        | Q4_K_M | tg256@d32k           |       66 |            71 |       0.93 | 2   |
| Qwen3-0.6B        | Q4_K_M | pg2048,256@d16k      |      804 |           848 |       0.95 | 2   |
| Qwen3-0.6B        | Q4_K_M | pg2048,256@d32k      |      452 |           502 |       0.90 | 2   |
| Qwen3-0.6B        | Q4_K_M | pg8192,512@d16k      |    1,041 |         1,128 |       0.92 | 2   |
| Qwen3-0.6B        | Q4_K_M | pg8192,512@d32k      |      637 |           716 |       0.89 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp512@d0             |    9,411 |        10,628 |       0.89 | 1   |
| Qwen3-1.7B        | Q4_K_M | tg128@d0             |      221 |           227 |       0.97 | 1   |
| Qwen3-1.7B        | Q4_K_M | pp2@d0               |      435 |           429 |       1.01 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp4@d0               |      813 |           741 |       1.10 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp8@d0               |    1,112 |         1,221 |       0.91 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp16@d0              |    1,832 |         1,892 |       0.97 | 2   |
| Qwen3-1.7B        | Q4_K_M | tg64@d4k             |      166 |           167 |       0.99 | 1   |
| Qwen3-1.7B        | Q4_K_M | pp4@d4k              |      445 |           370 |       1.20 | 1   |
| Qwen3-1.7B        | Q4_K_M | pp8k@d0              |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp16k@d0             |    4,884 |         5,683 |       0.86 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp32k@d0             |    3,260 |         3,834 |       0.85 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp512@d16k           |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp512@d32k           |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp4k@d16k            |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp4k@d32k            |     owed |          owed |       owed | —   |
| Qwen3-1.7B        | Q4_K_M | pp2@d16k             |      110 |           160 |       0.68 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp4@d16k             |      133 |           306 |       0.44 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp8@d16k             |      392 |           545 |       0.72 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp16@d16k            |      732 |           946 |       0.77 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp2@d32k             |       62 |           110 |       0.57 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp4@d32k             |       72 |           207 |       0.35 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp8@d32k             |      242 |           382 |       0.63 | 2   |
| Qwen3-1.7B        | Q4_K_M | pp16@d32k            |      464 |           662 |       0.70 | 2   |
| Qwen3-1.7B        | Q4_K_M | tg256@d16k           |       95 |            96 |       0.99 | 2   |
| Qwen3-1.7B        | Q4_K_M | tg256@d32k           |       58 |            61 |       0.95 | 2   |
| Qwen3-1.7B        | Q4_K_M | pg2048,256@d16k      |      647 |           674 |       0.96 | 2   |
| Qwen3-1.7B        | Q4_K_M | pg2048,256@d32k      |      398 |           435 |       0.91 | 2   |
| Qwen3-1.7B        | Q4_K_M | pg8192,512@d16k      |      870 |           929 |       0.94 | 2   |
| Qwen3-1.7B        | Q4_K_M | pg8192,512@d32k      |      569 |           630 |       0.90 | 2   |
| Qwen3-8B          | Q4_K_M | pp512@d0             |    2,015 |         2,412 |       0.84 | 1   |
| Qwen3-8B          | Q4_K_M | tg128@d0             |       62 |            62 |       1.00 | 1   |
| Qwen3-8B          | Q4_K_M | pp2@d0               |      106 |           119 |       0.89 | 2   |
| Qwen3-8B          | Q4_K_M | pp4@d0               |      231 |           220 |       1.05 | 2   |
| Qwen3-8B          | Q4_K_M | pp8@d0               |      389 |           344 |       1.13 | 2   |
| Qwen3-8B          | Q4_K_M | pp16@d0              |      576 |           517 |       1.12 | 2   |
| Qwen3-8B          | Q4_K_M | tg64@d4k             |       54 |            55 |       0.98 | 1   |
| Qwen3-8B          | Q4_K_M | pp4@d4k              |      157 |           170 |       0.92 | 1   |
| Qwen3-8B          | Q4_K_M | pp8k@d0              |     owed |          owed |       owed | —   |
| Qwen3-8B          | Q4_K_M | pp16k@d0             |    1,281 |         1,613 |       0.79 | 2   |
| Qwen3-8B          | Q4_K_M | pp32k@d0             |      967 |         1,200 |       0.81 | 2   |
| Qwen3-8B          | Q4_K_M | pp512@d16k           |     owed |          owed |       owed | —   |
| Qwen3-8B          | Q4_K_M | pp512@d32k           |     owed |          owed |       owed | —   |
| Qwen3-8B          | Q4_K_M | pp4k@d16k            |     owed |          owed |       owed | —   |
| Qwen3-8B          | Q4_K_M | pp4k@d32k            |     owed |          owed |       owed | —   |
| Qwen3-8B          | Q4_K_M | pp2@d16k             |       50 |            75 |       0.67 | 2   |
| Qwen3-8B          | Q4_K_M | pp4@d16k             |       70 |           135 |       0.52 | 2   |
| Qwen3-8B          | Q4_K_M | pp8@d16k             |      149 |           237 |       0.63 | 2   |
| Qwen3-8B          | Q4_K_M | pp16@d16k            |      264 |           329 |       0.80 | 2   |
| Qwen3-8B          | Q4_K_M | pp2@d32k             |       33 |            58 |       0.57 | 2   |
| Qwen3-8B          | Q4_K_M | pp4@d32k             |       41 |           109 |       0.38 | 2   |
| Qwen3-8B          | Q4_K_M | pp8@d32k             |       94 |           187 |       0.50 | 2   |
| Qwen3-8B          | Q4_K_M | pp16@d32k            |      175 |           276 |       0.63 | 2   |
| Qwen3-8B          | Q4_K_M | tg256@d16k           |       40 |            42 |       0.95 | 2   |
| Qwen3-8B          | Q4_K_M | tg256@d32k           |       27 |            32 |       0.84 | 2   |
| Qwen3-8B          | Q4_K_M | pg2048,256@d16k      |      253 |           283 |       0.90 | 2   |
| Qwen3-8B          | Q4_K_M | pg2048,256@d32k      |      172 |           210 |       0.82 | 2   |
| Qwen3-8B          | Q4_K_M | pg8192,512@d16k      |      361 |           397 |       0.91 | 2   |
| Qwen3-8B          | Q4_K_M | pg8192,512@d32k      |      206 |           297 |       0.69 | 2   |
| ERNIE-4.5-0.3B-PT | F16    | every required shape |     owed |          owed |       owed | —   |
| Qwen3-8B          | Q6_K   | pp512@d0             |    1,365 |         1,804 |       0.76 | 3   |
| Qwen3-8B          | Q6_K   | tg128@d0             |       47 |            48 |       0.99 | 3   |
| Qwen3-8B          | Q6_K   | pp2@d0               |       93 |            92 |       1.01 | 3   |
| Qwen3-8B          | Q6_K   | pp4@d0               |      185 |           177 |       1.04 | 3   |
| Qwen3-8B          | Q6_K   | pp8@d0               |      340 |           223 |       1.52 | 3   |
| Qwen3-8B          | Q6_K   | pp16@d0              |      539 |           255 |       2.11 | 3   |
| Qwen3-8B          | Q6_K   | tg64@d4k             |       42 |            43 |       0.98 | 3   |
| Qwen3-8B          | Q6_K   | pp4@d4k              |      134 |           149 |       0.90 | 3   |
| Qwen3-8B          | Q6_K   | pp16k@d0             |      976 |         1,318 |       0.74 | 3   |
| Qwen3-8B          | Q6_K   | pp32k@d0             |      783 |         1,031 |       0.76 | 3   |
| Qwen3-8B          | Q6_K   | pp2@d16k             |       48 |            59 |       0.80 | 3   |
| Qwen3-8B          | Q6_K   | pp4@d16k             |       64 |           106 |       0.61 | 3   |
| Qwen3-8B          | Q6_K   | pp8@d16k             |      142 |           145 |       0.98 | 3   |
| Qwen3-8B          | Q6_K   | pp16@d16k            |      257 |           190 |       1.36 | 3   |
| Qwen3-8B          | Q6_K   | pp2@d32k             |       32 |            48 |       0.67 | 3   |
| Qwen3-8B          | Q6_K   | pp4@d32k             |       39 |            90 |       0.43 | 3   |
| Qwen3-8B          | Q6_K   | pp8@d32k             |       91 |           135 |       0.67 | 3   |
| Qwen3-8B          | Q6_K   | pp16@d32k            |      172 |           181 |       0.95 | 3   |
| Qwen3-8B          | Q6_K   | tg256@d16k           |       33 |            35 |       0.96 | 3   |
| Qwen3-8B          | Q6_K   | tg256@d32k           |       23 |            27 |       0.85 | 3   |
| Qwen3-8B          | Q6_K   | pg2048,256@d16k      |      211 |           238 |       0.89 | 3   |
| Qwen3-8B          | Q6_K   | pg2048,256@d32k      |      152 |           185 |       0.82 | 3   |
| Qwen3-8B          | Q6_K   | pg8192,512@d16k      |      304 |           341 |       0.89 | 3   |
| Qwen3-8B          | Q6_K   | pg8192,512@d32k      |      186 |           265 |       0.70 | 3   |

### Runs

The ratio is the one `infr compare` printed (two decimals). The output runs 1
and 2 printed is not repeated here: every cell of it is in the summary table
above, and `docs/perf/devices/rx9060xt-amdwin.md` at `90540239` has it verbatim.

1. **2026-12-14, `--sweep` run, `Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-8B`, all
   `Q4_K_M`.**
   - infr: release at `633b548e`, `--config` an empty file. It predates the
     `float_coopmat` row (`12e9887a`), which reroutes only F16 and BF16 prefill,
     so these `Q4_K_M` cells are unaffected.
   - llama.cpp: `b3dceab`, built with MSVC 19.44 for x64 with Vulkan from
     `ref/llama.cpp`, a shared-library build; build type not recorded. It is a
     different build from the RADV page's `db11654`.
   - Driver: AMD Software 26.11.2, Vulkan driverVersion 2.0.416, `Vulkan0`.
   - Models: `unsloth` `Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-8B`, all `Q4_K_M`.
     The 8B was pulled on 2026-12-14; its blob's `sha256sum`
     (`120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4`)
     matches its file name.
   - Command (`$LB` is the `llama-bench` above), `-r 3`:
     `infr --config <empty.toml> compare --sweep --dev Vulkan0 -r 3 --llama-bench $LB <0.6B> <1.7B> <8B>`.
   - Arm order: not recorded. Reps: `-r 3`.
   - Load: one `gatr perf` command with run 2, 2026-12-13 18:35Z to 19:55Z
     (2026-12-14 02:35 to 03:55 +08:00); this run 18:35 to 18:40. No other agent
     jobs were registered. Windows has no load average. The desktop session was
     idle; desktop load was not measured.
   - Ubatch: not recorded.
   - The `mtp128` rows printed `-` for both tools and are left out of the table.
     The run's own "BIGGEST GAPS" list is the same rows sorted by ratio and is
     not repeated.

2. **2026-12-14, depth runs, the same three models.**
   - Builds, driver and models as run 1.
   - Command, once per model, `-r 3`:
     `infr --config <empty.toml> compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench $LB <model>`.
   - Arm order: not recorded. Reps: `-r 3`.
   - Load: the same `gatr perf` command as run 1: the 0.6B ran to 18:52, the
     1.7B to 19:07 and the 8B to 19:55 (UTC).
   - Ubatch: tool-default for both (the raw output prints
     `ubatch: tool-default`).

3. **2026-12-08, sweep, `Qwen3-8B` `Q6_K` only.** The run also covered the
   `Qwen3-0.6B` and `Qwen3-1.7B` `Q4_K_M` models; their cells are superseded by
   runs 1 and 2 and are not on this page.
   - infr: release at `a26f2606` (code identical to `039f68a2`), `--config` an
     empty file.
   - llama.cpp: `b3dceab` (2026-12-07), Vulkan; build type Release.
   - Driver: AMD Software 26.11.2, Vulkan driverVersion 2.0.416, `Vulkan0`.
   - Commands: shallow cells
     `infr compare --sweep --dev Vulkan0 -r 3 --config <empty.toml> --llama-bench <llama-bench> unsloth/Qwen3-0.6B-GGUF:Q4_K_M unsloth/Qwen3-1.7B-GGUF:Q4_K_M unsloth/Qwen3-8B-GGUF:Q6_K`;
     depth cells, once per model in that order,
     `infr compare --dev Vulkan0 --ctx 16384 --ctx 32768 --reps 1 --config <empty.toml> --llama-bench <llama-bench> <model>`.
   - Arm order: not recorded. Reps: `-r 3` shallow, `--reps 1` depth.
   - Load: under `gatr perf`, 2026-12-08 21:35 to 22:29 +08:00, agent jobs
     drained; desktop load not recorded.
   - Ubatch: tool-default at depth (the depth outputs print
     `ubatch: tool-default`); the shallow output prints none.
   - `Qwen3-30B-A3B` was left out: it needs 18.56 GB and `C:` had about 27 GB
     free (orchestrator-agreed).

## Dated A/Bs

### 2026-12-22: the run decode of `Q1_0` and `PTQ1_0`, before against after

Setup:

- Trees: old is `e179c15e`; new is `e179c15e` plus the 32-element run decode in
  `native_decode.glsl` ([`../../models/bonsai.md`](../../models/bonsai.md)).
  Release builds.
- Device and driver: Vulkan0, AMD Windows 26.11.2.
- Models: `prism-ml/Bonsai-1.7B-gguf:Q1_0` and
  `prism-ml/Ternary-Bonsai-2-2B-gguf:PTQ1_0`.
- Command:
  `infr --config <empty file> bench <model> <shape> --dev Vulkan0 --json`, where
  `<shape>` is `-p 512 -n 0 -r 5` (`pp512@d0`), `-p 0 -n 128 -r 3` (`tg128@d0`),
  `-p 4096 -n 0 -d 16384 -r 2` (`pp4k@d16k`) or `-p 0 -n 128 -d 16384 -r 2`
  (`tg128@d16k`). Default ubatch (1024), `f16` KV.
- Arm order: old, new, new, old per cell, in one `gatr perf` window. No
  llama.cpp arm in the first table.
- Second table, run 2026-12-23, the same two builds: `pp512` at depth, infr
  `bench <model> -p 512 -n 0 -d D -r 3` (default ubatch, 1024), the fork's
  `llama-bench` (`PrismML-Eng/llama.cpp` `ba8becbe`, Release build, MSVC,
  Vulkan) `-p 512 -n 0 -d D -r 3 -ub 512 -ngl 99`, `D` = 16384 or 32768, `f16`
  KV. Arm order per cell: fork, old, new, new, old, fork, in one `gatr perf`
  window after a warm-up run. `Q1_0` `pp512@d32k`: not run: context (the cell
  needs 33280 tokens, the model is trained for 32768).

| Model     | Shape      |   old 1 |   new 1 |   new 2 |   old 2 | old mean | new mean | new/old |
| --------- | ---------- | ------: | ------: | ------: | ------: | -------: | -------: | ------: |
| Q1_0 1.7B | pp512@d0   |  619.60 | 5093.74 | 5073.28 |  624.13 |   621.87 |  5083.51 |    8.17 |
| Q1_0 1.7B | tg128@d0   |  114.31 |  274.81 |  276.18 |  113.39 |   113.85 |   275.50 |    2.42 |
| Q1_0 1.7B | pp4k@d16k  |  492.30 | 2289.83 | 2286.85 |  490.03 |   491.16 |  2288.34 |    4.66 |
| Q1_0 1.7B | tg128@d16k |   69.95 |  105.67 |  106.17 |   69.99 |    69.97 |   105.92 |    1.51 |
| PTQ1_0 2B | pp512@d0   | 1398.64 | 4345.26 | 4357.36 | 1406.54 |  1402.59 |  4351.31 |    3.10 |
| PTQ1_0 2B | tg128@d0   |   54.20 |  199.03 |  198.62 |   54.05 |    54.12 |   198.82 |    3.67 |
| PTQ1_0 2B | pp4k@d16k  | 1146.52 | 2682.71 | 2682.94 | 1142.87 |  1144.69 |  2682.82 |    2.34 |
| PTQ1_0 2B | tg128@d16k |   52.04 |  173.73 |  174.29 |   51.97 |    52.00 |   174.01 |    3.35 |

| Model     | Shape      |  fork 1 |   old 1 |   new 1 |   new 2 |   old 2 |  fork 2 | old mean | new mean | fork mean | new/old | old/fork | new/fork |
| --------- | ---------- | ------: | ------: | ------: | ------: | ------: | ------: | -------: | -------: | --------: | ------: | -------: | -------: |
| Q1_0 1.7B | pp512@d16k | 3573.73 |  527.34 | 2459.19 | 2454.94 |  524.15 | 3513.77 |   525.75 |  2457.07 |   3543.75 |    4.67 |    0.148 |    0.693 |
| PTQ1_0 2B | pp512@d16k | 3389.35 | 1263.51 | 2875.29 | 2888.93 | 1267.14 | 3356.48 |  1265.33 |  2882.11 |   3372.92 |    2.28 |    0.375 |    0.854 |
| PTQ1_0 2B | pp512@d32k | 2958.77 | 1061.34 | 2021.17 | 2025.88 | 1060.05 | 2923.05 |  1060.70 |  2023.53 |   2940.91 |    1.91 |    0.361 |    0.688 |

Verdict: every new run is above every old run, 1.51x to 8.17x, and at depth
`pp512` is still below the fork (0.688 to 0.854); backs the run decode, which
has no tuning parameter.

### 2026-12-13: `gemm.float_coopmat`, `true` against `false`

The row `amd-proprietary-rdna4-float-coopmat-off` sets
`gemm.float_coopmat = false` on this device (`vendor = amd`, `arch = AmdRdna4`,
`driver = AMD_PROPRIETARY`), the RADV row's counterpart
([`rx9060xt-radv.md`](rx9060xt-radv.md), "2026-12-12: `gemm.float_coopmat`, ON
against OFF"). Decision: accuracy first (the owner's rule for RDNA4), so the
float coopmat GEMMs are off by default; `gemm.float_coopmat=true` restores them.
Every figure is from F16 models; BF16 takes the same route and is unmeasured.
One-row decode takes the GEMV path, which this setting does not route, and was
not measured.

- Build: release build of `main` at `3760c705`, `--config` an empty file.
- Device: `Vulkan0`, RX 9060 XT, AMD Software Adrenalin 26.11.2, Vulkan
  driverVersion 2.0.416 (`AMD_PROPRIETARY`).
- Speed command:
  `INFR_DEV=Vulkan0 INFR_TUNE=gemm.float_coopmat=true|false infr --config <empty file> bench <model> -p P -n 0 -d D -r R --json`,
  `-r 3` at d0 and `-r 2` at depth, arms alternated ON OFF OFF ON per cell, the
  whole script run as one `gatr perf` command. Windows has no load average, and
  no other agent jobs were registered.
- Accuracy command: `gpu_seam_tolerance_lfm3` and `gpu_seam_tolerance_ernie` on
  `Vulkan0` with `INFR_TOL_REFCACHE=on`, `INFR_TUNE=gemm.float_coopmat=true`
  then `false`.

Prefill t/s per run in run order (ON1, OFF1, OFF2, ON2), then the means, ON
(coopmat) to OFF (fma):

| Model, cell                        | ON1      | OFF1    | OFF2    | ON2      | Mean ON  | Mean OFF | OFF / ON | Change |
| ---------------------------------- | -------- | ------- | ------- | -------- | -------- | -------- | -------- | ------ |
| LFM3-1.7B-F16 pp512                | 2009.95  | 1497.65 | 1499.51 | 1997.68  | 2003.82  | 1498.58  | 0.748    | -25.2% |
| LFM3-1.7B-F16 pp2048               | 2285.72  | 1496.83 | 1488.07 | 2301.42  | 2293.57  | 1492.45  | 0.651    | -34.9% |
| LFM3-1.7B-F16 pp512@d16384         | 1828.19  | 1415.48 | 1422.44 | 1817.74  | 1822.97  | 1418.96  | 0.778    | -22.2% |
| LFM3-1.7B-F16 pp512@d32768         | 1724.07  | 1341.69 | 1343.52 | 1734.47  | 1729.27  | 1342.61  | 0.776    | -22.4% |
| ERNIE-4.5-0.3B-PT-F16 pp512        | 15903.29 | 8289.97 | 8310.76 | 16007.83 | 15955.56 | 8300.37  | 0.520    | -48.0% |
| ERNIE-4.5-0.3B-PT-F16 pp2048       | 15487.88 | 8364.45 | 8362.23 | 15471.26 | 15479.57 | 8363.34  | 0.540    | -46.0% |
| ERNIE-4.5-0.3B-PT-F16 pp512@d16384 | 5218.45  | 3988.25 | 3990.47 | 5220.32  | 5219.39  | 3989.36  | 0.764    | -23.6% |
| ERNIE-4.5-0.3B-PT-F16 pp512@d32768 | 3174.84  | 2684.74 | 2680.88 | 3175.27  | 3175.06  | 2682.81  | 0.845    | -15.5% |

Accuracy, GPU against the plain f32 reference, config `gpu`, max KL over
positions, ON then OFF per phase:

| Model, prompt            | First, ON | First, OFF | Prefill, ON | Prefill, OFF | Decode, ON | Decode, OFF |
| ------------------------ | --------- | ---------- | ----------- | ------------ | ---------- | ----------- |
| LFM3-1.7B-F16 p0         | 2.1543e-5 | 3.8276e-7  | 1.4758e-5   | 5.8885e-7    | 2.2567e-6  | 2.7101e-7   |
| LFM3-1.7B-F16 p1         | 2.9733e-4 | 6.8992e-7  | 4.3599e-5   | 1.5795e-6    | 8.6995e-6  | 2.4483e-6   |
| LFM3-1.7B-F16 p2         | 4.1926e-5 | 1.1104e-7  | 1.4450e-5   | 1.4614e-6    | 2.4482e-6  | 2.3309e-6   |
| ERNIE-4.5-0.3B-PT-F16 p0 | 3.3447e-6 | 7.2857e-7  | 4.4279e-6   | 1.3670e-6    | 2.3068e-6  | 5.6496e-6   |
| ERNIE-4.5-0.3B-PT-F16 p1 | 1.2604e-5 | 9.5074e-7  | 6.7815e-6   | 3.7349e-6    | 5.5794e-6  | 7.2244e-6   |
| ERNIE-4.5-0.3B-PT-F16 p2 | 9.2532e-5 | 3.3447e-7  | 1.7221e-5   | 2.1195e-5    | 1.0703e-5  | 1.0966e-5   |

Accuracy prose (both arms' gate result, the `gpu-ub32` cells, and where OFF is
worse): `docs/testing/gpu-tolerance.md`, "windows-9060xt-infr:
`gemm.float_coopmat`, accuracy (2026-12-13)". The Q4_K_M models are unaffected:
K-quant dtypes do not take this setting.

Verdict: `false` (the fma GEMM) loses prefill speed in every cell above and wins
the first-token KL; backs the row `amd-proprietary-rdna4-float-coopmat-off`.

### 2026-12-08: `memory.wddm_budget_pct`, 90 against 85

Commit `f8e3fa2d` made the Windows WDDM device-local budget cap a tuning
parameter, `memory.wddm_budget_pct` (default 85). The `table.toml` row
`amd-proprietary-rdna4-wddm-budget-90` sets it to 90 on RDNA4 under the AMD
proprietary driver. This entry checks what that row buys on this card.

- Build: release `infr-cli` of `f8e3fa2d`. Device: Vulkan0, AMD Radeon RX 9060
  XT, AMD Windows driver 26.11.2 (Vulkan 2.0.416).
- `infr tune show --dev Vulkan0` printed
  `memory.wddm_budget_pct 90 row amd-proprietary-rdna4-wddm-budget-90`. The
  startup info log read "device-local memory budget held at 90% of each heap,
  below the driver's idle budget (memory.wddm_budget_pct; 100 turns the cap
  off)".
- Model: `unsloth/Qwen3-14B-GGUF`, `Q6_K`, 11.52 GiB of weights loaded.

**Context fit.** Command:
`INFR_PROF_VRAM=1 RUST_LOG=info,infr_vulkan=debug infr run <Qwen3-14B-Q6_K.gguf> "Say hi." --dev Vulkan0 --max-new 16 --temp 0 --seed 1 --no-think`.
The 85% and 100% rows are the 2026-12-07 evidence runs of the same command: 85%
was the old fixed cap, 100% a throwaway probe build.

| Cap                     | Ceiling on the 16304 MiB heap (bytes) | Default ctx 40960 clamped to (estimate) | Then (measured) | End-of-run usage / driver budget (MiB) |
| ----------------------- | ------------------------------------: | --------------------------------------: | --------------: | -------------------------------------: |
| 85% (before `f8e3fa2d`) |                           14531585638 |                                    7424 |            5376 |                      13314.9 / 15075.5 |
| 90% (`f8e3fa2d`, row)   |                           15386384793 |                                   13056 |           10752 |                      13866.9 / 15069.9 |
| 100% (probe build)      |                           17095983104 |                                   17408 |           13056 |                      14514.9 / 15082.8 |

**Sustained decode at the 90% row.** Command, under `gatr perf --expires 120`:
`infr bench <model> --dev Vulkan0 --ctx 10752 -r 5 -p 0 -n 128 -d 9984`, three
timed runs; depth 9984 fills the fitted 10752 context. The bench line read
`[ubatch 128, kv f16, submit unlimited] [workload llama-bench]`. Window
2026-12-08 17:48:00 to 17:55:20 +08:00; the perf lock drained all agent jobs,
and the desktop load was not recorded.

| Run | `tg128` at d9984 (t/s) | Min–max over 5 reps |
| --- | ---------------------: | ------------------: |
| 1   |                   22.1 |           22.1–22.2 |
| 2   |                   22.1 |           22.1–22.2 |
| 3   |                   22.1 |           22.1–22.1 |

Spread 0.2%. One further untimed run of the same bench logged usage against the
driver budget at every checkpoint; those figures and what the run shows are in
`docs/perf/vulkan-uma-memory.md`, "The budget cap at 90% on the RX 9060 XT
(2026-12-08)".

Verdict: at 90% the fitted context doubles against 85% (10752 against 5376
tokens) and usage stays below the driver's budget at every checkpoint; backs the
row `amd-proprietary-rdna4-wddm-budget-90`.

### 2026-12-07: `logits.decode_row`, `auto` against `direct`

A/B of the tuning parameter `logits.decode_row` (values `auto`, the default, and
`direct`): A is `auto` with no override, B is `direct` through
`--set kernels.vulkan.tune.logits.decode_row=direct`. One binary for both arms,
built from `fbbf2f56` code (`infr 0.4.0`). No oracle: `infr` against `infr`.

- Model: `unsloth/Qwen3-0.6B-GGUF`, `Q4_K_M`.
- Command, per run:
  `infr bench <Qwen3-0.6B-Q4_K_M.gguf> --dev Vulkan0 --ctx 33536 -r 1 --json <cell>`,
  with B adding the `--set` above. Nothing else set: no `--config`, no other
  `--set`, no `INFR_*` variable. One process per run.
- Order A B B A A B within each cell, so three runs per arm per cell; all 24
  runs as one `agent-lock perf` command, 2026-12-07 16:48:33 to 16:51:25 +08:00.
- Load: `agent-lock` mode normal with 0 jobs. Measured just before the run: CPU
  1.9% and disk 0.4% averaged over 10 s (Windows performance counters, 5 × 2 s
  samples). No other agents measuring or building.
- OS: Windows 11 Home 10.0.26300 (after the 26H2 update).
- Driver: AMD Software 26.11.2 (Vulkan driverVersion 2.0.416). Every run
  reported ubatch 1024.
- The override took effect: the GPU info line in each run's stderr ends with a
  tuning fingerprint, `tune:3e6fe083` in the A runs and `tune:018959bb` in the B
  runs.
  `infr tune show --dev Vulkan0 --set kernels.vulkan.tune.logits.decode_row=direct`
  reports
  `logits.decode_row direct cli --set kernels.vulkan.tune.logits.decode_row`.
- Warm-up: each `infr bench` process runs an untimed pipeline warm-up, then one
  discarded warm rep, before the single timed rep (`-r 1`)
  (`SeamModel::bench_vulkan` in `crates/infr-llama/src/seam/model.rs`). Each
  figure is that one timed rep.

Raw `avg_ts` (t/s) per run, in run order, then the mean of each arm and B
against A:

| Cell                  |  A run 1 |  B run 1 |  B run 2 |  A run 2 |  A run 3 |  B run 3 |   A mean |   B mean |  B / A |
| --------------------- | -------: | -------: | -------: | -------: | -------: | -------: | -------: | -------: | -----: |
| `-p 512 -n 0 -d 0`    | 22539.08 | 22723.04 | 22876.24 | 22771.44 | 22957.99 | 22757.38 | 22756.17 | 22785.55 | +0.13% |
| `-p 0 -n 128 -d 0`    |   428.67 |   429.45 |   433.39 |   425.43 |   432.42 |   432.96 |   428.84 |   431.93 | +0.72% |
| `-p 0 -n 64 -d 16384` |   120.27 |   119.77 |   120.38 |   120.20 |   119.78 |   119.58 |   120.08 |   119.91 | -0.14% |
| `-p 0 -n 64 -d 32768` |    65.77 |    65.83 |    65.70 |    65.44 |    65.69 |    66.13 |    65.63 |    65.89 | +0.39% |

Verdict: no cell moves beyond the run-to-run spread, and the signs split (B's
mean is above A's in three cells and below it at `tg64` d16384); the default
`auto` stands on RDNA4 under the AMD Windows driver and no `direct` row is
added. Decision, by the orchestrator on 2026-12-07: the rule for adding a
`direct` row on this card was that `direct` must win every decode cell beyond
the spread.

### 2026-12-07: flash prefill score-scale input, `8915c110` against `47a42c3b`

A/B of `8915c110` (P, the parent) against `47a42c3b` (N, "give flash prefill a
score-scale input"): with it, YaRN files such as Bonsai take the flash prefill
path. No oracle: `infr` against `infr`.

- Model: `prism-ml/Bonsai-1.7B-gguf`, `Q1_0` (`Bonsai-1.7B-Q1_0.gguf`, blob
  sha256 `3d7c6c90dd98717a203adb22d5eacd2581850e40aa5327e144b97766cae5f7e3`).
- Command, per run:
  `infr bench <Bonsai-1.7B-Q1_0.gguf> --dev Vulkan0 --ctx 33536 -r 1 --json -p 512 -n 0 -d D`,
  D = 0, 16384 and 32768, exactly as shown: none set, no `--config`, `--set` or
  `INFR_*` variable. Release builds in separate worktrees, one process per run.
- Order P N N P P N within each depth, so three runs per arm per depth; all 18
  runs as one `agent-lock perf` command, 2026-12-07 16:12:26 to 16:33:56 +08:00.
- Load: `agent-lock` mode normal with 0 jobs. Measured just before the run: CPU
  2.9% and disk 4.9% averaged over 10 s (Windows performance counters, 5 × 2 s
  samples). The Windows Update installer processes had exited. Background
  processes: Defender (MsMpEng), the search indexer, AMD's AUEPMaster and
  AMDRSServ, Chrome, and this agent session. No other agents.
- OS: Windows 11 Home 10.0.26300 (after the 26H2 update).
- Driver: AMD Software 26.11.2 (Vulkan driverVersion 2.0.416). Every run
  reported ubatch 1024.
- Warm-up: each `infr bench` process runs an untimed pipeline warm-up, then one
  discarded warm rep, before the single timed rep (`-r 1`)
  (`SeamModel::bench_vulkan` in `crates/infr-llama/src/seam/model.rs`). Each
  figure is that one timed rep.

Raw `avg_ts` (t/s) per run, in run order, then the mean of each arm and N
against P:

| Cell           | P run 1 | N run 1 | N run 2 | P run 2 | P run 3 | N run 3 | P mean | N mean |   N / P |
| -------------- | ------: | ------: | ------: | ------: | ------: | ------: | -----: | -----: | ------: |
| pp512 @ d0     |  628.25 |  615.64 |  623.21 |  640.00 |  625.04 |  620.18 | 631.10 | 619.68 |  -1.81% |
| pp512 @ d16384 |  454.24 |  529.40 |  524.53 |  447.03 |  451.91 |  525.66 | 451.06 | 526.53 | +16.73% |
| pp512 @ d32768 |  326.56 |  470.67 |  469.49 |  326.61 |  327.87 |  467.18 | 327.01 | 469.11 | +43.45% |

Accuracy: `docs/testing/gpu-tolerance.md`, "windows-9060xt-infr: the flash
prefill score-scale input, accuracy (2026-12-07)".

Verdict: every N run is below every P run at d0 (a shallow cost of 1.81%,
accepted by the depth rule) and above every P run at d16384 and d32768; backs
`47a42c3b`, which lets YaRN files such as Bonsai take the flash prefill path.

### 2026-11-28/29 — bring-up at `d82a7611`

Copied from the bring-up record of the `windows-9060xt-infr` session, the first
run of infr on the AMD proprietary Windows driver on RDNA4. The iGPU's tuning
rows, gate run, microbenchmarks and depth profile from the same session are in
`docs/backends/igpu.md`, `docs/testing/gpu-tolerance.md`,
`docs/perf/vulkan-decode.md` and `docs/perf/vulkan-long-context.md`; its page is
[`raphael-amdwin-ddr5-5600-32gb.md`](raphael-amdwin-ddr5-5600-32gb.md).

- Every run is at `main` `d82a7611`, release build, before RDNA4 had its own
  architecture class, so it describes that build, not the current one: the card
  ran as `AmdRdna3`.
- Device: Vulkan0, AMD proprietary 26.11.2 (LLPC), driverVersion 2.0.416, Vulkan
  1.4.359, 15.9 GiB.
- Toolchain: rustup stable-x86_64-pc-windows-msvc, Visual Studio 2022 Build
  Tools (C++ workload), Vulkan SDK 1.4.363.0 (`glslc` shaderc v2026.4, on `PATH`
  as `/c/VulkanSDK/1.4.363.0/Bin`), cargo-nextest 0.9.152. Windows 11 Home
  10.0.26200, Git Bash.
- Load: not under `agent-lock`, which did not exist on this box then (it was
  installed here on 2026-12-07, from the owner's dotfiles via krypt); the owner
  allowed running without it because only this session used the machine. No
  other agent job ran during any measurement; desktop load was not recorded.
  These figures are owed a re-measurement under `agent-lock perf` on the current
  build.
- No oracle: no llama.cpp figure was taken.

#### `infr tune show`

The card was classified `AmdRdna3` (match:
`vendor=amd arch=AmdRdna3 driver=AMD_PROPRIETARY integrated=false device_id=0x7590 cu=32 subgroup=32-64 driver_version=0x8001a0`).
It reports `VK_EXT_shader_float8` with `shaderFloat8 = true` and
`shaderFloat8CooperativeMatrix = true`, the RDNA4 signal llama.cpp uses. RDNA4
has been its own class, `AmdRdna4`, since "feat(vulkan): classify RDNA4 as its
own architecture", so the current build classifies this card differently. The
dump is
[`../rdna4-amdwin/tune-show-Vulkan0.json`](../rdna4-amdwin/tune-show-Vulkan0.json)
(`infr tune show --json` from that build), the source of the `rx9060xt-amdwin`
tuning fixture.

The int8 coopmat layout probe refuses on this card:

```text
int8 coopmat REFUSED: accumulator element (1,0) read back as 129, expected 17 — this driver does not lay a 16x16 SINT32 accumulator fragment out as (2*i + (lane>>4), lane&15)
```

RADV (Mesa 25.3.5) refuses the same way, so the layout is the hardware's. The
readback on RADV fits the gfx12 layout exactly: element `i` of lane `L` is
`(8*(L>>4) + i, L&15)`. Rows matching the card: `amd-proprietary-split-k` and
`amd-proprietary-i8cm-kq` (inert here, since the probe refuses int8 coopmat).

The tolerance-gate run, the microbenchmarks and the Qwen3-1.7B depth profile of
this session are in `docs/testing/gpu-tolerance.md` ("windows-9060xt-infr: the
2026-11-28/29 bring-up gate runs"), `docs/perf/vulkan-decode.md`
("Microbenchmarks at the AMD Windows bring-up") and
`docs/perf/vulkan-long-context.md` ("The AMD Windows driver at depth").
