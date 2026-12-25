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

## Lagging (infr/llama < 1.0)

| Model      | Quant  | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------- | ------ | --------------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B | Q4_K_M | pp512@d0        | 22,575   | 25,561        | 0.88       | 1   |
| Qwen3-0.6B | Q4_K_M | tg128@d0        | 423      | 481           | 0.88       | 1   |
| Qwen3-0.6B | Q4_K_M | pp2@d0          | 585      | 880           | 0.67       | 2   |
| Qwen3-0.6B | Q4_K_M | pp4@d0          | 1,343    | 1,526         | 0.88       | 2   |
| Qwen3-0.6B | Q4_K_M | pp8@d0          | 1,805    | 2,272         | 0.79       | 2   |
| Qwen3-0.6B | Q4_K_M | pp16@d0         | 3,030    | 3,396         | 0.89       | 2   |
| Qwen3-0.6B | Q4_K_M | tg64@d4k        | 264      | 270           | 0.98       | 1   |
| Qwen3-0.6B | Q4_K_M | pp4@d4k         | 559      | 683           | 0.82       | 1   |
| Qwen3-0.6B | Q4_K_M | pp16k@d0        | 7,155    | 8,367         | 0.86       | 2   |
| Qwen3-0.6B | Q4_K_M | pp32k@d0        | 4,129    | 4,893         | 0.84       | 2   |
| Qwen3-0.6B | Q4_K_M | pp2@d16k        | 122      | 196           | 0.62       | 2   |
| Qwen3-0.6B | Q4_K_M | pp4@d16k        | 143      | 401           | 0.36       | 2   |
| Qwen3-0.6B | Q4_K_M | pp8@d16k        | 448      | 581           | 0.77       | 2   |
| Qwen3-0.6B | Q4_K_M | pp16@d16k       | 828      | 1,122         | 0.74       | 2   |
| Qwen3-0.6B | Q4_K_M | pp2@d32k        | 66       | 124           | 0.53       | 2   |
| Qwen3-0.6B | Q4_K_M | pp4@d32k        | 74       | 239           | 0.31       | 2   |
| Qwen3-0.6B | Q4_K_M | pp8@d32k        | 262      | 434           | 0.60       | 2   |
| Qwen3-0.6B | Q4_K_M | pp16@d32k       | 502      | 853           | 0.59       | 2   |
| Qwen3-0.6B | Q4_K_M | tg256@d16k      | 120      | 123           | 0.97       | 2   |
| Qwen3-0.6B | Q4_K_M | tg256@d32k      | 66       | 71            | 0.93       | 2   |
| Qwen3-0.6B | Q4_K_M | pg2048,256@d16k | 804      | 848           | 0.95       | 2   |
| Qwen3-0.6B | Q4_K_M | pg2048,256@d32k | 452      | 502           | 0.90       | 2   |
| Qwen3-0.6B | Q4_K_M | pg8192,512@d16k | 1,041    | 1,128         | 0.92       | 2   |
| Qwen3-0.6B | Q4_K_M | pg8192,512@d32k | 637      | 716           | 0.89       | 2   |
| Qwen3-1.7B | Q4_K_M | pp512@d0        | 9,411    | 10,628        | 0.89       | 1   |
| Qwen3-1.7B | Q4_K_M | tg128@d0        | 221      | 227           | 0.97       | 1   |
| Qwen3-1.7B | Q4_K_M | pp8@d0          | 1,112    | 1,221         | 0.91       | 2   |
| Qwen3-1.7B | Q4_K_M | pp16@d0         | 1,832    | 1,892         | 0.97       | 2   |
| Qwen3-1.7B | Q4_K_M | tg64@d4k        | 166      | 167           | 0.99       | 1   |
| Qwen3-1.7B | Q4_K_M | pp16k@d0        | 4,884    | 5,683         | 0.86       | 2   |
| Qwen3-1.7B | Q4_K_M | pp32k@d0        | 3,260    | 3,834         | 0.85       | 2   |
| Qwen3-1.7B | Q4_K_M | pp2@d16k        | 110      | 160           | 0.68       | 2   |
| Qwen3-1.7B | Q4_K_M | pp4@d16k        | 133      | 306           | 0.44       | 2   |
| Qwen3-1.7B | Q4_K_M | pp8@d16k        | 392      | 545           | 0.72       | 2   |
| Qwen3-1.7B | Q4_K_M | pp16@d16k       | 732      | 946           | 0.77       | 2   |
| Qwen3-1.7B | Q4_K_M | pp2@d32k        | 62       | 110           | 0.57       | 2   |
| Qwen3-1.7B | Q4_K_M | pp4@d32k        | 72       | 207           | 0.35       | 2   |
| Qwen3-1.7B | Q4_K_M | pp8@d32k        | 242      | 382           | 0.63       | 2   |
| Qwen3-1.7B | Q4_K_M | pp16@d32k       | 464      | 662           | 0.70       | 2   |
| Qwen3-1.7B | Q4_K_M | tg256@d16k      | 95       | 96            | 0.99       | 2   |
| Qwen3-1.7B | Q4_K_M | tg256@d32k      | 58       | 61            | 0.95       | 2   |
| Qwen3-1.7B | Q4_K_M | pg2048,256@d16k | 647      | 674           | 0.96       | 2   |
| Qwen3-1.7B | Q4_K_M | pg2048,256@d32k | 398      | 435           | 0.91       | 2   |
| Qwen3-1.7B | Q4_K_M | pg8192,512@d16k | 870      | 929           | 0.94       | 2   |
| Qwen3-1.7B | Q4_K_M | pg8192,512@d32k | 569      | 630           | 0.90       | 2   |
| Qwen3-8B   | Q4_K_M | pp512@d0        | 2,015    | 2,412         | 0.84       | 1   |
| Qwen3-8B   | Q4_K_M | pp2@d0          | 106      | 119           | 0.89       | 2   |
| Qwen3-8B   | Q4_K_M | tg64@d4k        | 54       | 55            | 0.98       | 1   |
| Qwen3-8B   | Q4_K_M | pp4@d4k         | 157      | 170           | 0.92       | 1   |
| Qwen3-8B   | Q4_K_M | pp16k@d0        | 1,281    | 1,613         | 0.79       | 2   |
| Qwen3-8B   | Q4_K_M | pp32k@d0        | 967      | 1,200         | 0.81       | 2   |
| Qwen3-8B   | Q4_K_M | pp2@d16k        | 50       | 75            | 0.67       | 2   |
| Qwen3-8B   | Q4_K_M | pp4@d16k        | 70       | 135           | 0.52       | 2   |
| Qwen3-8B   | Q4_K_M | pp8@d16k        | 149      | 237           | 0.63       | 2   |
| Qwen3-8B   | Q4_K_M | pp16@d16k       | 264      | 329           | 0.80       | 2   |
| Qwen3-8B   | Q4_K_M | pp2@d32k        | 33       | 58            | 0.57       | 2   |
| Qwen3-8B   | Q4_K_M | pp4@d32k        | 41       | 109           | 0.38       | 2   |
| Qwen3-8B   | Q4_K_M | pp8@d32k        | 94       | 187           | 0.50       | 2   |
| Qwen3-8B   | Q4_K_M | pp16@d32k       | 175      | 276           | 0.63       | 2   |
| Qwen3-8B   | Q4_K_M | tg256@d16k      | 40       | 42            | 0.95       | 2   |
| Qwen3-8B   | Q4_K_M | tg256@d32k      | 27       | 32            | 0.84       | 2   |
| Qwen3-8B   | Q4_K_M | pg2048,256@d16k | 253      | 283           | 0.90       | 2   |
| Qwen3-8B   | Q4_K_M | pg2048,256@d32k | 172      | 210           | 0.82       | 2   |
| Qwen3-8B   | Q4_K_M | pg8192,512@d16k | 361      | 397           | 0.91       | 2   |
| Qwen3-8B   | Q4_K_M | pg8192,512@d32k | 206      | 297           | 0.69       | 2   |
| Qwen3-8B   | Q6_K   | pp512@d0        | 1,365    | 1,804         | 0.76       | 3   |
| Qwen3-8B   | Q6_K   | tg128@d0        | 47       | 48            | 0.99       | 3   |
| Qwen3-8B   | Q6_K   | tg64@d4k        | 42       | 43            | 0.98       | 3   |
| Qwen3-8B   | Q6_K   | pp4@d4k         | 134      | 149           | 0.90       | 3   |
| Qwen3-8B   | Q6_K   | pp16k@d0        | 976      | 1,318         | 0.74       | 3   |
| Qwen3-8B   | Q6_K   | pp32k@d0        | 783      | 1,031         | 0.76       | 3   |
| Qwen3-8B   | Q6_K   | pp2@d16k        | 48       | 59            | 0.80       | 3   |
| Qwen3-8B   | Q6_K   | pp4@d16k        | 64       | 106           | 0.61       | 3   |
| Qwen3-8B   | Q6_K   | pp8@d16k        | 142      | 145           | 0.98       | 3   |
| Qwen3-8B   | Q6_K   | pp2@d32k        | 32       | 48            | 0.67       | 3   |
| Qwen3-8B   | Q6_K   | pp4@d32k        | 39       | 90            | 0.43       | 3   |
| Qwen3-8B   | Q6_K   | pp8@d32k        | 91       | 135           | 0.67       | 3   |
| Qwen3-8B   | Q6_K   | pp16@d32k       | 172      | 181           | 0.95       | 3   |
| Qwen3-8B   | Q6_K   | tg256@d16k      | 33       | 35            | 0.96       | 3   |
| Qwen3-8B   | Q6_K   | tg256@d32k      | 23       | 27            | 0.85       | 3   |
| Qwen3-8B   | Q6_K   | pg2048,256@d16k | 211      | 238           | 0.89       | 3   |
| Qwen3-8B   | Q6_K   | pg2048,256@d32k | 152      | 185           | 0.82       | 3   |
| Qwen3-8B   | Q6_K   | pg8192,512@d16k | 304      | 341           | 0.89       | 3   |
| Qwen3-8B   | Q6_K   | pg8192,512@d32k | 186      | 265           | 0.70       | 3   |

## Winning (infr/llama >= 1.0)

| Model      | Quant  | Shape     | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------- | ------ | --------- | -------- | ------------- | ---------- | --- |
| Qwen3-1.7B | Q4_K_M | pp2@d0    | 435      | 429           | 1.01       | 2   |
| Qwen3-1.7B | Q4_K_M | pp4@d0    | 813      | 741           | 1.10       | 2   |
| Qwen3-1.7B | Q4_K_M | pp4@d4k   | 445      | 370           | 1.20       | 1   |
| Qwen3-8B   | Q4_K_M | tg128@d0  | 62       | 62            | 1.00       | 1   |
| Qwen3-8B   | Q4_K_M | pp4@d0    | 231      | 220           | 1.05       | 2   |
| Qwen3-8B   | Q4_K_M | pp8@d0    | 389      | 344           | 1.13       | 2   |
| Qwen3-8B   | Q4_K_M | pp16@d0   | 576      | 517           | 1.12       | 2   |
| Qwen3-8B   | Q6_K   | pp2@d0    | 93       | 92            | 1.01       | 3   |
| Qwen3-8B   | Q6_K   | pp4@d0    | 185      | 177           | 1.04       | 3   |
| Qwen3-8B   | Q6_K   | pp8@d0    | 340      | 223           | 1.52       | 3   |
| Qwen3-8B   | Q6_K   | pp16@d0   | 539      | 255           | 2.11       | 3   |
| Qwen3-8B   | Q6_K   | pp16@d16k | 257      | 190           | 1.36       | 3   |

### Runs

- **Run 1 — 2026-12-14, `--sweep` run, `Qwen3-0.6B`, `Qwen3-1.7B` and
  `Qwen3-8B`, all `Q4_K_M`.**
  - infr: release at `633b548e`, `--config` an empty file. It predates the
    `float_coopmat` row (`12e9887a`), which reroutes only F16 and BF16 prefill,
    so these `Q4_K_M` cells are unaffected.
  - llama.cpp: `b3dceab`, built with MSVC 19.44 for x64 with Vulkan from
    `ref/llama.cpp`, a shared-library build; build type not recorded. It is a
    different build from the RADV page's `db11654`.
  - Driver: AMD Software 26.11.2, Vulkan driverVersion 2.0.416, `Vulkan0`.
  - Models: `unsloth` `Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-8B`, all `Q4_K_M`.
    The 8B was pulled on 2026-12-14; its blob's `sha256sum`
    (`120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4`) matches
    its file name.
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
  - Not run: `Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-8B` (`Q4_K_M`) `pp8k@d0`,
    `pp512@d16k`, `pp512@d32k`, `pp4k@d16k` and `pp4k@d32k`, and
    `ERNIE-4.5-0.3B-PT` `F16` every required shape — still owed (not yet
    measured).

- **Run 2 — 2026-12-14, depth runs, the same three models.**
  - Builds, driver and models as run 1.
  - Command, once per model, `-r 3`:
    `infr --config <empty.toml> compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench $LB <model>`.
  - Arm order: not recorded. Reps: `-r 3`.
  - Load: the same `gatr perf` command as run 1: the 0.6B ran to 18:52, the 1.7B
    to 19:07 and the 8B to 19:55 (UTC).
  - Ubatch: tool-default for both (the raw output prints
    `ubatch: tool-default`).

- **Run 3 — 2026-12-08, sweep, `Qwen3-8B` `Q6_K` only.** The run also covered
  the `Qwen3-0.6B` and `Qwen3-1.7B` `Q4_K_M` models; their cells are superseded
  by runs 1 and 2 and are not on this page.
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
