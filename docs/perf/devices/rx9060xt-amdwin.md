# RX 9060 XT (RDNA4, 16 GB) — AMD Windows driver

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| GPU and architecture | AMD Radeon RX 9060 XT, RDNA4 (GFX1200), 32 CUs, device ID 0x7590; `infr` classifies it `AmdRdna4` (the float8 rule)                                                                                                                                                                                                                                                                  |
| Device memory        | 15.92 GiB VRAM; Resizable BAR on (memory type 2 is `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` on the 15.92 GiB heap); the heap size and memory-type flags read from full `vulkaninfo` output (`memoryHeaps` and `memoryTypes`) on 2026-12-07, and the 15.92 GiB also as the display driver registry key's `HardwareInformation.qwMemorySize` = 17095983104 (see the Driver row) |
| Host                 | AMD Ryzen 5 7600 6-Core Processor; DDR5, 2 x 16 GB (F5-5600J2834F16G) at a configured 5600 MT/s, dual channel (P0 CHANNEL A DIMM 1, P0 CHANNEL B DIMM 1), 32 GiB                                                                                                                                                                                                                     |
| Driver               | AMD Software 26.12.1 (Vulkan driverVersion 2.0.424, `vulkaninfo --summary`; `infr` prints `0x8001a8`) since 2026-12-23. Runs 1 to 3 are on 26.11.2 (driverVersion 2.0.416), under which long prompts ran faster ([known issue](../../known-issues.md#amds-windows-driver-26121-slows-a-coopmat-attention-shader))                                                                    |
| OS                   | Windows 11 Home 10.0.26300 (the 26H2 feature update; the build read from the System event log, EventLog event 6009 at 10:46:55 +08:00, and the install time from event 19 "Installation Successful" at 2026-12-07 10:49:05 +08:00)                                                                                                                                                   |
| Owner                | `windows-9060xt-infr`                                                                                                                                                                                                                                                                                                                                                                |
| Last full sweep      | `Qwen3-8B` `Q6_K` 2026-12-08 at `a26f2606` and `Qwen3-1.7B` `Q4_K_M` 2026-12-14 at `633b548e`, llama.cpp `b3dceab`; `Qwen3-0.6B` and `Qwen3-8B` `Q4_K_M` 2027-01-02 at `52f1da56e` (release), `infr compare --standard`, llama.cpp `89a6a470` (Release, Vulkan)                                                                                                                      |

## Lagging (infr/llama < 1.0)

| Model      | Quant  | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------- | ------ | --------------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B | Q4_K_M | pp512@d0        | 24,749   | 25,250        | 0.980      | 5   |
| Qwen3-0.6B | Q4_K_M | tg128@d0        | 435      | 490           | 0.888      | 5   |
| Qwen3-0.6B | Q4_K_M | pp2@d0          | 821      | 927           | 0.885      | 5   |
| Qwen3-0.6B | Q4_K_M | pp4@d0          | 1,549    | 1,659         | 0.934      | 5   |
| Qwen3-0.6B | Q4_K_M | pp16@d0         | 3,508    | 4,038         | 0.869      | 5   |
| Qwen3-0.6B | Q4_K_M | tg64@d4k        | 263      | 270           | 0.974      | 5   |
| Qwen3-0.6B | Q4_K_M | pp4@d4k         | 503      | 699           | 0.719      | 5   |
| Qwen3-0.6B | Q4_K_M | pp8k@d0         | 10,411   | 12,854        | 0.810      | 5   |
| Qwen3-0.6B | Q4_K_M | pp16k@d0        | 6,299    | 8,338         | 0.755      | 5   |
| Qwen3-0.6B | Q4_K_M | pp32k@d0        | 3,593    | 4,876         | 0.737      | 5   |
| Qwen3-0.6B | Q4_K_M | pp512@d16k      | 3,238    | 4,566         | 0.709      | 5   |
| Qwen3-0.6B | Q4_K_M | pp4k@d16k       | 3,178    | 4,412         | 0.720      | 5   |
| Qwen3-0.6B | Q4_K_M | pp2@d16k        | 114      | 202           | 0.562      | 5   |
| Qwen3-0.6B | Q4_K_M | pp4@d16k        | 143      | 363           | 0.394      | 5   |
| Qwen3-0.6B | Q4_K_M | pp8@d16k        | 362      | 693           | 0.522      | 5   |
| Qwen3-0.6B | Q4_K_M | pp16@d16k       | 647      | 1,081         | 0.598      | 5   |
| Qwen3-0.6B | Q4_K_M | tg256@d16k      | 120      | 122           | 0.988      | 5   |
| Qwen3-0.6B | Q4_K_M | pg2048,256@d16k | 782      | 838           | 0.934      | 5   |
| Qwen3-0.6B | Q4_K_M | pg8192,512@d16k | 997      | 1,114         | 0.895      | 5   |
| Qwen3-0.6B | Q4_K_M | pp512@d32k      | 1,849    | 2,597         | 0.712      | 5   |
| Qwen3-0.6B | Q4_K_M | pp4k@d32k       | 1,856    | 2,527         | 0.735      | 5   |
| Qwen3-0.6B | Q4_K_M | pp2@d32k        | 63.8     | 130           | 0.489      | 5   |
| Qwen3-0.6B | Q4_K_M | pp4@d32k        | 74.1     | 243           | 0.304      | 5   |
| Qwen3-0.6B | Q4_K_M | pp8@d32k        | 210      | 457           | 0.460      | 5   |
| Qwen3-0.6B | Q4_K_M | pp16@d32k       | 400      | 809           | 0.494      | 5   |
| Qwen3-0.6B | Q4_K_M | tg256@d32k      | 65.9     | 70.3          | 0.938      | 5   |
| Qwen3-0.6B | Q4_K_M | pg2048,256@d32k | 440      | 498           | 0.883      | 5   |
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
| Qwen3-8B   | Q4_K_M | pp512@d0        | 2,412    | 2,425         | 0.995      | 6   |
| Qwen3-8B   | Q4_K_M | tg128@d0        | 61.6     | 62.1          | 0.992      | 6   |
| Qwen3-8B   | Q4_K_M | pp2@d0          | 121      | 122           | 0.992      | 6   |
| Qwen3-8B   | Q4_K_M | pp4@d0          | 231      | 236           | 0.977      | 6   |
| Qwen3-8B   | Q4_K_M | tg64@d4k        | 53.7     | 54.8          | 0.979      | 6   |
| Qwen3-8B   | Q4_K_M | pp4@d4k         | 145      | 199           | 0.730      | 6   |
| Qwen3-8B   | Q4_K_M | pp8k@d0         | 1,770    | 1,962         | 0.902      | 6   |
| Qwen3-8B   | Q4_K_M | pp16k@d0        | 1,393    | 1,616         | 0.862      | 6   |
| Qwen3-8B   | Q4_K_M | pp32k@d0        | 1,000    | 1,207         | 0.828      | 6   |
| Qwen3-8B   | Q4_K_M | pp512@d16k      | 946      | 1,186         | 0.797      | 6   |
| Qwen3-8B   | Q4_K_M | pp4k@d16k       | 929      | 1,135         | 0.819      | 6   |
| Qwen3-8B   | Q4_K_M | pp2@d16k        | 48.8     | 78.1          | 0.625      | 6   |
| Qwen3-8B   | Q4_K_M | pp4@d16k        | 66.8     | 153           | 0.436      | 6   |
| Qwen3-8B   | Q4_K_M | pp8@d16k        | 124      | 214           | 0.579      | 6   |
| Qwen3-8B   | Q4_K_M | pp16@d16k       | 220      | 344           | 0.640      | 6   |
| Qwen3-8B   | Q4_K_M | tg256@d16k      | 39.6     | 41.7          | 0.949      | 6   |
| Qwen3-8B   | Q4_K_M | pg2048,256@d16k | 253      | 283           | 0.897      | 6   |
| Qwen3-8B   | Q4_K_M | pg8192,512@d16k | 362      | 396           | 0.913      | 6   |
| Qwen3-8B   | Q4_K_M | pp512@d32k      | 622      | 793           | 0.785      | 6   |
| Qwen3-8B   | Q4_K_M | pp4k@d32k       | 610      | 768           | 0.794      | 6   |
| Qwen3-8B   | Q4_K_M | pp2@d32k        | 32.9     | 60.2          | 0.547      | 6   |
| Qwen3-8B   | Q4_K_M | pp4@d32k        | 40.1     | 116           | 0.347      | 6   |
| Qwen3-8B   | Q4_K_M | pp8@d32k        | 80.1     | 180           | 0.446      | 6   |
| Qwen3-8B   | Q4_K_M | pp16@d32k       | 147      | 277           | 0.529      | 6   |
| Qwen3-8B   | Q4_K_M | tg256@d32k      | 26.4     | 31.5          | 0.838      | 6   |
| Qwen3-8B   | Q4_K_M | pg2048,256@d32k | 171      | 210           | 0.816      | 6   |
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
| Qwen3-8B   | Q4_K_M | pp8@d0    | 389      | 311           | 1.250      | 6   |
| Qwen3-8B   | Q4_K_M | pp16@d0   | 529      | 520           | 1.017      | 6   |
| Qwen3-8B   | Q6_K   | pp2@d0    | 93       | 92            | 1.01       | 3   |
| Qwen3-8B   | Q6_K   | pp4@d0    | 185      | 177           | 1.04       | 3   |
| Qwen3-8B   | Q6_K   | pp8@d0    | 340      | 223           | 1.52       | 3   |
| Qwen3-8B   | Q6_K   | pp16@d0   | 539      | 255           | 2.11       | 3   |
| Qwen3-8B   | Q6_K   | pp16@d16k | 257      | 190           | 1.36       | 3   |
| Qwen3-0.6B | Q4_K_M | pp8@d0    | 2,746    | 2,699         | 1.018      | 5   |

### Runs

- **Run 1 — 2026-12-14, `--sweep` run, `Qwen3-1.7B` `Q4_K_M`.** The run also
  covered `Qwen3-0.6B` and `Qwen3-8B`, now in runs 5 and 6.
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
  - Not run: `Qwen3-1.7B` (`Q4_K_M`) `pp8k@d0`, `pp512@d16k`, `pp512@d32k`,
    `pp4k@d16k` and `pp4k@d32k`, and `ERNIE-4.5-0.3B-PT` `F16` every required
    shape — still owed (not yet measured).

- **Run 2 — 2026-12-14, depth runs, the same model.** The run also covered the
  0.6B and 8B, now in runs 5 and 6. No rep pause is recorded for its depth
  cells.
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
  by runs 1, 2 and 5 and are not on this page.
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

- **Run 5 — 2027-01-02, `--standard`, `Qwen3-0.6B` `Q4_K_M`**, both tools.
  - infr: release at `52f1da56e` (v0.12.0 and later changes), `--config` an
    empty file, ubatch 1024, f16 KV.
  - llama.cpp: `89a6a470`, build 114, Release, Vulkan, ubatch 512, f16 KV.
  - Driver: AMD Software 26.12.1, Vulkan driverVersion 2.0.424, `Vulkan0`.
  - Command:
    `infr --config <empty.toml> compare --standard --dev Vulkan0 -r 3 --turn 2048,256 --turn 8192,512 --llama-build-type Release --llama-bench <llama-bench> unsloth/Qwen3-0.6B-GGUF:Q4_K_M`.
  - Arm order: ABBA, llama.cpp first at depth; two rounds of at least 3 counted
    reps after the warm-up.
  - Rep pauses (ms): `tg64@d4k` 16.0, `pp4@d4k` 20.6; at 16k `pp512` 65.6,
    `pp4k` 64.5, `pp2` 71.9, `pp4` 70.5, `pp8` 69.8, `pp16` 80.6, `tg256` 64.5,
    `pg2048,256` 65.3, `pg8192,512` 65.2; at 32k `pp512` 129.3, `pp4k` 130.0,
    `pp2` 152.1, `pp4` 153.5, `pp8` 152.5, `pp16` 153.4, `tg256` 129.2,
    `pg2048,256` 129.2.
  - Load: under `gatr perf`, 04:26 to 04:48 UTC; CPU 1% at the start and at the
    end, no driver fault reported by Windows.
  - Unsteady: infr's `pp2@d0`, the halves of whose reps differ by more than 2%.
  - Not run: `pg8192,512@d32k` (context: 41,472 tokens of 40,960; the 2026-12-14
    figure is dropped for the same reason).

- **Run 6 — 2027-01-02, `--standard`, `Qwen3-8B` `Q4_K_M`**, both tools.
  - Builds, driver, command, arm order and ubatch as run 5, with
    `unsloth/Qwen3-8B-GGUF:Q4_K_M`.
  - Rep pauses (ms): `tg64@d4k` 20.9, `pp4@d4k` 20.7; at 16k `pp512` 81.7,
    `pp4k` 82.4, `pp2` 113.5, `pp4` 115.4, `pp8` 115.5, `pp16` 116.2, `tg256`
    82.3, `pg2048,256` 82.5, `pg8192,512` 82.8; at 32k `pp512` 164.2, `pp4k`
    166.1, `pp2` 234.4, `pp4` 227.8, `pp8` 221.3, `pp16` 223.6, `tg256` 164.8,
    `pg2048,256` 165.1.
  - Load: under `gatr perf`, 05:03 to 06:26 UTC; CPU 3% at the start and 0% at
    the end, no driver fault reported by Windows.
  - Not run: `pg8192,512@d32k` (context, as in run 5; the 2026-12-14 figure is
    dropped).
