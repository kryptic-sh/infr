# Intel Xe1 (RPL-U iGPU, Xe-LP, 11.48 GiB unified) — Mesa ANV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Intel Graphics (RPL-U), Xe-LP, PCI id `0xa721` (the closed Intel iGPU work; see [`intel-igpu-performance`](../../backlog/intel-igpu-performance.md)); EU count not recorded (the driver reports none, and the id ships in 80 and 96 EU parts)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Device memory        | carve-out not recorded; device-local heap 11.48 GiB, shared with the host (`vulkaninfo`; `infr devices` reports 11.5 GiB device-local)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| Host                 | 13th Gen Intel Core i7-1355U; 15 GiB total memory (`free -g`); memory type, configured speed and channel count not recorded                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Driver               | Mesa ANV 26.3.1 (`vulkaninfo` `driverInfo` `Mesa 26.3.1-arch1.3` on 2026-12-07; `INFR_DEV=Vulkan0`); an entry below that names no version did not record it                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 on 2026-12-07 (`uname -r`); the 2026-12-05 sweep ran on `7.3.6-arch1-2`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| Owner                | `office-infr`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             |
| Last full sweep      | 2026-12-05 at `e723a3e3` (`tune:59ed822e`, `ubatch=256`), with rows marked in the table re-measured at `706a435c` and on 2026-12-07; llama.cpp `d8c5a344f` (`-DGGML_VULKAN=ON`, release), `llama-bench` flags not recorded; and Ternary-Bonsai-1.7B, -4B, -8B and -2.5-27B `Q2_0_g64` at `706a435c` (baseline `dcf4d07a`, `tune:301d1221`), 2026-12-05, against the same llama.cpp; `Qwen3-0.6B` `Q4_K_M` and `Q4_0` on 2026-12-28 at `5aa099387` (Runs 4 and 5), llama.cpp `89a6a470` (b12940), Release, `GGML_VULKAN=ON`; on 2027-01-02 at `91554a7c8`, against the same llama.cpp: cells of `Qwen3-0.6B` `Q4_K_M` and `Q4_0` (Runs 6 and 7, the latter infr alone), `Qwen3-1.7B` `Q4_K_M` (Run 8) and `gemma-3-1b-it` `Q4_K_M` (Run 9) |

## Lagging (infr/llama < 1.0)

| Model         | Quant  | Shape     | infr t/s | llama.cpp t/s | infr/llama | Run      |
| ------------- | ------ | --------- | -------- | ------------- | ---------- | -------- |
| Qwen3-0.6B    | Q4_K_M | pp512@d0  | 1,036    | 1,141         | 0.908      | 6, ref 4 |
| Qwen3-0.6B    | Q4_K_M | pp2@d4k   | 41.1     | 42.6          | 0.963      | 6        |
| Qwen3-0.6B    | Q4_K_M | pp2@d8k   | 27.1     | 28.4          | 0.954      | 6        |
| Qwen3-0.6B    | Q4_0   | pp512@d0  | 1,136    | 1,163         | 0.977      | 7, ref 5 |
| Qwen3-0.6B    | Q4_0   | pp16@d0   | 343      | 353           | 0.973      | 7, ref 5 |
| Qwen3-0.6B    | Q4_0   | tg64@d4k  | 21.9     | 22.0          | 0.993      | 7, ref 5 |
| Qwen3-0.6B    | Q4_0   | pp2@d4k   | 40.5     | 41.5          | 0.976      | 7, ref 5 |
| Qwen3-0.6B    | Q4_0   | tg64@d16k | 8.9      | 9.0           | 0.990      | 7, ref 5 |
| Qwen3-1.7B    | Q4_K_M | pp512@d0  | 384      | 538           | 0.713      | 8        |
| gemma-3-1b-it | Q4_K_M | pp512@d0  | 713      | 728           | 0.980      | 9        |
| gemma-3-1b-it | Q4_K_M | pp4@d16k  | 57.0     | 59.2          | 0.963      | 9        |
| gemma-3-1b-it | Q4_K_M | pp8@d16k  | 69.1     | 85.9          | 0.804      | 9        |

## Winning (infr/llama >= 1.0)

| Model         | Quant  | Shape              | infr t/s | llama.cpp t/s | infr/llama | Run      |
| ------------- | ------ | ------------------ | -------- | ------------- | ---------- | -------- |
| Qwen3-0.6B    | Q4_K_M | tg128@d0           | 44.9     | 40.3          | 1.116      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp2@d0             | 98.4     | 77.5          | 1.270      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp4@d0             | 163      | 137           | 1.194      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp8@d0             | 215      | 199           | 1.084      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp16@d0            | 301      | 241           | 1.253      | 6, ref 4 |
| Qwen3-0.6B    | Q4_K_M | tg64@d4k           | 22.5     | 21.4          | 1.050      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp4@d4k            | 72.6     | 70.7          | 1.027      | 6        |
| Qwen3-0.6B    | Q4_K_M | pp8k@d0            | 375      | 195           | 1.923      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp4k@d0            | 579      | 378           | 1.531      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp512@d4k          | 370      | 183           | 2.025      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp4k@d4k           | 278      | 133           | 2.086      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp8@d4k            | 90.8     | 87.8          | 1.035      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp16@d4k           | 153      | 97.9          | 1.560      | 4        |
| Qwen3-0.6B    | Q4_K_M | tg256@d4k          | 22.3     | 21.2          | 1.050      | 4        |
| Qwen3-0.6B    | Q4_K_M | pg2048,256@d4k     | 111      | 81.5          | 1.359      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp512@d16k         | 112      | 51.7          | 2.163      | 4        |
| Qwen3-0.6B    | Q4_K_M | tg64@d16k          | 8.9      | 8.9           | 1.006      | 4        |
| Qwen3-0.6B    | Q4_K_M | pp512@d32k         | 51.9     | 26.4          | 1.966      | 4        |
| Qwen3-0.6B    | Q4_K_M | load@16k           | 151      | 103           | 1.466      | 1        |
| Qwen3-0.6B    | Q4_K_M | load@32k           | 75       | 53            | 1.415      | 1        |
| Qwen3-0.6B    | Q4_K_M | pp4@d8k            | 49.9     | 47.7          | 1.046      | 6        |
| Qwen3-0.6B    | Q4_K_M | pp8@d8k            | 57.6     | 57.3          | 1.005      | 6        |
| Qwen3-0.6B    | Q4_K_M | tg256@8k           | 15       | 14            | 1.071      | 1        |
| Qwen3-0.6B    | Q4_K_M | tg256@16k          | 9        | 9             | 1.010      | 1        |
| Qwen3-0.6B    | Q4_K_M | pp16@d8k           | 103      | 61.5          | 1.681      | 6        |
| Qwen3-0.6B    | Q4_K_M | turn pg2048,256@8k | 66       | 54            | 1.222      | 1        |
| Qwen3-0.6B    | Q4_0   | tg128@d0           | 42.5     | 42.3          | 1.006      | 5        |
| Qwen3-0.6B    | Q4_0   | pp2@d0             | 102      | 74.6          | 1.365      | 5        |
| Qwen3-0.6B    | Q4_0   | pp4@d0             | 165      | 131           | 1.257      | 5        |
| Qwen3-0.6B    | Q4_0   | pp8@d0             | 239      | 200           | 1.195      | 5        |
| Qwen3-0.6B    | Q4_0   | pp4@d4k            | 68.7     | 66.8          | 1.029      | 5        |
| Qwen3-0.6B    | Q4_0   | pp8k@d0            | 367      | 202           | 1.817      | 5        |
| Qwen3-0.6B    | Q4_0   | pp4k@d0            | 561      | 397           | 1.412      | 5        |
| Qwen3-0.6B    | Q4_0   | pp512@d4k          | 363      | 183           | 1.982      | 5        |
| Qwen3-0.6B    | Q4_0   | pp4k@d4k           | 274      | 134           | 2.040      | 5        |
| Qwen3-0.6B    | Q4_0   | pp8@d4k            | 94.9     | 87.8          | 1.081      | 5        |
| Qwen3-0.6B    | Q4_0   | pp16@d4k           | 163      | 112           | 1.450      | 5        |
| Qwen3-0.6B    | Q4_0   | tg256@d4k          | 22.1     | 21.8          | 1.013      | 7, ref 5 |
| Qwen3-0.6B    | Q4_0   | pg2048,256@d4k     | 108      | 82.0          | 1.314      | 5        |
| Qwen3-0.6B    | Q4_0   | pp512@d16k         | 111      | 52.1          | 2.131      | 5        |
| Qwen3-1.7B    | Q4_K_M | tg128@d0           | 16.7     | 16.1          | 1.040      | 8        |
| Qwen3-1.7B    | Q4_K_M | tg64@d4k           | 12.3     | 11.9          | 1.028      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp2@d0             | 42.2     | 31.1          | 1.357      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp4@d0             | 72.8     | 59.1          | 1.233      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp8@d0             | 86.8     | 84.2          | 1.031      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp16@d0            | 144      | 106           | 1.363      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp4@d4k            | 46.6     | 41.2          | 1.131      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp8k@d0            | 233      | 166           | 1.403      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp4k@d0            | 292      | 274           | 1.068      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp512@d4k          | 228      | 151           | 1.504      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp4k@d4k           | 192      | 118           | 1.634      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp2@d4k            | 26.4     | 23.1          | 1.144      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp8@d4k            | 56.0     | 54.3          | 1.032      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp16@d4k           | 99.0     | 63.6          | 1.558      | 8        |
| Qwen3-1.7B    | Q4_K_M | tg256@d4k          | 12.2     | 11.9          | 1.029      | 8        |
| Qwen3-1.7B    | Q4_K_M | pg2048,256@d4k     | 68.7     | 58.1          | 1.183      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp2@d8k            | 19.4     | 18.0          | 1.078      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp4@d8k            | 35.3     | 32.1          | 1.098      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp8@d8k            | 41.2     | 40.6          | 1.016      | 8        |
| Qwen3-1.7B    | Q4_K_M | tg256@d8k          | 9.4      | 9.4           | 1.003      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp16@d8k           | 75.2     | 45.5          | 1.652      | 8        |
| Qwen3-1.7B    | Q4_K_M | turn pg2048,256@8k | 48       | 42            | 1.143      | 1        |
| Qwen3-1.7B    | Q4_K_M | tg64@d16k          | 6.7      | 6.7           | 1.007      | 8        |
| Qwen3-1.7B    | Q4_K_M | pp512@d16k         | 95.2     | 49.2          | 1.933      | 8        |
| gemma-3-1b-it | Q4_K_M | tg128@d0           | 21.6     | 20.4          | 1.061      | 9        |
| gemma-3-1b-it | Q4_K_M | tg64@d4k           | 20.7     | 19.9          | 1.040      | 9        |
| gemma-3-1b-it | Q4_K_M | pp4@d4k            | 83.0     | 65.0          | 1.277      | 9        |
| gemma-3-1b-it | Q4_K_M | pp2@d0             | 62.4     | 38.6          | 1.615      | 9        |
| gemma-3-1b-it | Q4_K_M | pp4@d0             | 110      | 71.0          | 1.548      | 9        |
| gemma-3-1b-it | Q4_K_M | pp8@d0             | 142      | 108           | 1.324      | 9        |
| gemma-3-1b-it | Q4_K_M | pp16@d0            | 233      | 152           | 1.535      | 9        |
| gemma-3-1b-it | Q4_K_M | pp8k@d0            | 631      | 563           | 1.121      | 9        |
| gemma-3-1b-it | Q4_K_M | pp16k@d0           | 552      | 443           | 1.247      | 9        |
| gemma-3-1b-it | Q4_K_M | tg256@8k           | 20       | 19            | 1.053      | 1        |
| gemma-3-1b-it | Q4_K_M | tg256@d16k         | 19.4     | 18.8          | 1.034      | 9        |
| gemma-3-1b-it | Q4_K_M | pp2@8k             | 45       | 34            | 1.324      | 1        |
| gemma-3-1b-it | Q4_K_M | pp4@8k             | 65       | 61            | 1.066      | 1        |
| gemma-3-1b-it | Q4_K_M | pp8@8k             | 94.3     | 92            | 1.025      | 3        |
| gemma-3-1b-it | Q4_K_M | pp16@8k            | 135.7    | 124           | 1.094      | 2        |
| gemma-3-1b-it | Q4_K_M | pp2@d16k           | 40.3     | 33.9          | 1.190      | 9        |
| gemma-3-1b-it | Q4_K_M | turn pg2048,256@8k | 134      | 130           | 1.031      | 1        |
| gemma-3-1b-it | Q4_K_M | pp512@d16k         | 426      | 314           | 1.357      | 9        |
| gemma-3-1b-it | Q4_K_M | pp4k@d16k          | 409      | 300           | 1.365      | 9        |
| gemma-3-1b-it | Q4_K_M | pp16@d16k          | 121      | 112           | 1.080      | 9        |
| gemma-3-1b-it | Q4_K_M | pg2048,256@d16k    | 127      | 114           | 1.116      | 9        |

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
  - Commands: depth rows `infr compare --dev Vulkan0 --reps 1` at `8192`
    (`--turn 2048,256`) on all three models, plus `load@16k`, `load@32k` and
    `tg256@16k` on `Qwen3-0.6B`.
  - Arm order: not recorded. Reps: `--reps 1`. Spread between rounds: not
    recorded.
  - Load: under `agent-lock perf`; load values not recorded.
  - Ubatch: `256`.
  - Ratio precision: where the printed integer t/s are equal, the ratio is
    derived from the source's recorded diff.
- **Run 2 — 2026-12-07, `gemma-3-1b-it` `pp16@8k` re-measured at `706a435c`
  after Slice 12.**
  - infr: `706a435c` (`infr bench --dev Vulkan0`, `pp16` at depth `r=1`, f16 KV)
    after Slice 12 raised `mmv_mrow.wide_out_f_max` and
    `mmv_mrow.m16_wide_out_f_max` to `65536`.
  - llama.cpp: `d8c5a344f` numbers from the `e723a3e3` sweep.
  - Driver: Mesa ANV 26.3.1 (header, 2026-12-07); kernel `7.3.7-arch1-1`.
  - Arm order: not recorded. Reps: `-r 1`. Load: not recorded. Ubatch: not
    recorded.
- **Run 3 — 2026-12-07, `gemma-3-1b-it` `pp8@8k` re-measured after Slice 14A.**
  - infr: sha not recorded (the change landed as `3f5d49d4`);
    `infr bench --dev Vulkan0 -p 8 -n 0 -d D -r 1`, 3 rounds interleaved with
    `--set kernels.vulkan.tune.attn_nc_fa.min_head_rows=1` (the routing before).
  - llama.cpp: `d8c5a344f` numbers from the `e723a3e3` sweep.
  - Driver: Mesa ANV 26.3.1.
  - Arm order: 3 interleaved rounds. Reps: `-r 1` per round. Load: under
    `agent-lock perf`; the 8k cell began at a 1-minute load average of 14.3, 0.5
    at its end. Ubatch: not recorded.
- **Run 4 — 2026-12-28, `--standard` sweep of `Qwen3-0.6B Q4_K_M`.**
  - infr: release build at `5aa099387`, ubatch 256, KV `f16/f16`.
  - llama.cpp: `89a6a470` (b12940), Release, `GGML_VULKAN=ON`, ubatch 512.
  - Model: `unsloth/Qwen3-0.6B-GGUF`.
  - Driver: Mesa ANV 26.3.1, `--dev Vulkan0`, kernel `7.3.7-arch1-1`.
  - Commands, each with an empty `--config` file:
    - `infr compare --standard <gguf> --dev Vulkan0 -r 3 --ctx 4096 --llama-bench <llama-bench> --config <empty file> --json`;
    - `pp512@d16k`, `tg64@d16k` and `pp512@d32k` as single cells, `-r 4`
      (`pp512@d32k` `-r 2`):
      `llama-bench -m <gguf> -ngl 999 -dev Vulkan0 -fa auto <shape> -d <depth> -r <r> -o json --progress`
      and
      `infr bench <gguf> --dev Vulkan0 <shape> -d <depth> -r <r> --json --config <empty file> --rep-pause-ms <ms>`,
      `<shape>` being `-p 512 -n 0` or `-p 0 -n 64`.
  - Arm order: ABBA, 2 rounds per cell, llama.cpp first at depth. Reps: `-r 3`,
    at least 3 counted; at depth 0 after a 1 s warm-up, at depth the first rep
    left out.
  - `pp512@d32k` is **one counted rep of one round**, llama.cpp then infr: 51.9
    against 26.4 t/s.
  - Load: under `gatr perf`, one lock for the sweep, one for the 16k cells and
    one for the 32k cell; 1-minute load 0.10 to 0.95 (sweep), 0.15 to 0.95
    (16k), 0.50 at the start and 0.09 at the end (32k).
  - infr's rep pause (llama.cpp's restore time), ms: `@d4k` 46.5 to 50.1,
    `pp512@d16k` 185.6, `tg64@d16k` 189.3, `pp512@d32k` 372.4.
  - `pp16` here runs under the 16-row subgroup width pin, which costs it speed:
    [`xe1-16-row-prefill-width`](../../backlog/xe1-16-row-prefill-width.md).
  - Not run: `pp16k@d0`, `pp32k@d0`; at d16k `pp4k`, `pp2`, `pp4`, `pp8`,
    `pp16`, `tg256`, `pg2048,256`; every `@d32k` cell but `pp512`: not
    attempted, time.
- **Run 5 — 2026-12-28, `--standard` sweep of `Qwen3-0.6B Q4_0`.**
  - infr, llama.cpp, driver, commands, arm order and reps as Run 4, without
    `pp512@d32k`.
  - `pp512@d0`: llama.cpp's two rounds read 1,058 and 1,267 t/s, each steady, so
    its figure is a mean.
  - Load: under `gatr perf`, one lock for the sweep and one for the 16k cells;
    1-minute load 0.11 to 0.92 (sweep), 0.23 to 0.96 (16k).
  - infr's rep pause, ms: `@d4k` 46.6 to 50.5, `pp512@d16k` 187.7, `tg64@d16k`
    192.4.
  - `pp16` turns: the pin's cost
    ([`xe1-16-row-prefill-width`](../../backlog/xe1-16-row-prefill-width.md))
    was measured on `Q4_K_M` only.
  - Not run: `pp512@d32k`, not attempted, time; the other cells Run 4 lists as
    not run.
- **Run 6 — 2027-01-02, cells of `Qwen3-0.6B Q4_K_M`.**
  - infr: release build at `91554a7c8` (v0.12.0), `tune:7e2bae2b`, ubatch 256,
    KV `f16/f16`.
  - llama.cpp: `89a6a470` (b12940), Release, `GGML_VULKAN=ON`, ubatch 512;
    `pp512@d0` and `pp16@d0` not run again (Run 4's figures).
  - Model: `unsloth/Qwen3-0.6B-GGUF`.
  - Driver: Mesa ANV 26.3.1, `--dev Vulkan0`, kernel `7.3.7-arch1-1`.
  - Commands:
    - `pp2@d4k`, `pp4@d4k` and `pp2`/`pp4`/`pp8`/`pp16@d8k`, both tools, each
      with an empty `--config` file:
      `llama-bench -m <gguf> -ngl 999 -dev Vulkan0 -fa auto <shape> -d <depth> -r 4 -o json --progress`
      and
      `infr bench <gguf> --dev Vulkan0 <shape> -d <depth> -r 4 --json --config <empty file> --rep-pause-ms <ms>`,
      `<shape>` being `-p <P> -n 0`;
    - `pp512@d0` and `pp16@d0`, infr alone:
      `infr bench <gguf> --dev Vulkan0 -p <P> -n 0 -d 0 -r <r> --json --config <empty file>`,
      `<r>` being 5 for `pp512` and 40 for `pp16`.
  - Arm order: at depth ABBA, 2 rounds per cell, llama.cpp first, the first rep
    of each run left out. At `@d0`, two rounds, `Q4_K_M` and `Q4_0` and the two
    shapes interleaved, the figure being the mean of the two rounds' means over
    all reps.
  - Load: under `gatr perf`; 1-minute load 0.17 to 0.90 (depth cells); the depth
    0 cells 0.95 at the start, 0.62 at the end and 0.62 to 0.87 after the cells.
  - infr's rep pause, ms: `@d4k` 46.6 to 47.3, `@d8k` 93.2 to 94.2.
- **Run 7 — 2027-01-02, infr alone on cells of `Qwen3-0.6B Q4_0`.**
  - infr: release build at `91554a7c8` (v0.12.0), `tune:7e2bae2b`, ubatch 256,
    KV `f16/f16`.
  - llama.cpp: not run; Run 5's figures.
  - Model: `unsloth/Qwen3-0.6B-GGUF`.
  - Driver: Mesa ANV 26.3.1, `--dev Vulkan0`, kernel `7.3.7-arch1-1`.
  - Commands:
    - `pp2@d4k`, `tg64@d4k`, `tg256@d4k` and `tg64@d16k`, with an empty
      `--config` file:
      `infr bench <gguf> --dev Vulkan0 -p <P> -n <G> -d <depth> -r 4 --json --config <empty file> --rep-pause-ms <ms>`,
      `<ms>` being one pause of 48.5 for the three `@d4k` cells, about the
      middle of Run 5's 46.6 to 50.5 (its own: `pp2` 46.9, `tg64` 50.5, `tg256`
      49.7), and 192.4 at `@d16k`, as Run 5;
    - `pp512@d0` and `pp16@d0`:
      `infr bench <gguf> --dev Vulkan0 -p <P> -n 0 -d 0 -r <r> --json --config <empty file>`,
      `<r>` being 5 for `pp512` and 40 for `pp16`.
  - Arm order: at depth 2 rounds per cell, the first rep of each left out, the
    figure being the mean of the two rounds' means. At `@d0`, two rounds,
    `Q4_K_M` and `Q4_0` and the two shapes interleaved, the figure being the
    mean of the two rounds' means over all reps.
  - `pp512@d0`: against Run 5's two llama.cpp rounds (1,058 and 1,267 t/s) the
    cell's 0.977 is a mean and the ratio lies between **0.90 and 1.07**.
  - `tg64@d4k`: infr's two rounds read 21.48 and 22.24 t/s; the cell's 0.993 is
    a mean and the ratio lies between **0.975 and 1.010**.
  - Load: under `gatr perf`; 1-minute load 0.72 at the start of the depth cells
    and 0.01 to 0.72 over them; the depth 0 cells 0.95 at the start, 0.62 at the
    end and 0.62 to 0.87 after the cells.
- **Run 8 — 2027-01-02, `--standard` sweep and depth cells of
  `Qwen3-1.7B Q4_K_M`.**
  - infr: release build at `91554a7c8` (v0.12.0), `tune:7e2bae2b`, ubatch 256,
    KV `f16/f16`.
  - llama.cpp: `89a6a470` (b12940), Release, `GGML_VULKAN=ON`, ubatch 512.
  - Model: `unsloth/Qwen3-1.7B-GGUF`.
  - Driver: Mesa ANV 26.3.1, `--dev Vulkan0`, kernel `7.3.7-arch1-1`.
  - Commands, each with an empty `--config` file:
    - `infr compare --standard <gguf> --dev Vulkan0 -r 3 --ctx 4096 --llama-bench <llama-bench> --config <empty file>`;
    - `pp512@d16k`, `tg64@d16k`, `pp2`/`pp4`/`pp8`/`pp16@d8k` and `tg256@d8k` as
      single cells:
      `llama-bench -m <gguf> -ngl 999 -dev Vulkan0 -fa auto <shape> -d <depth> -r 4 -o json --progress`
      and
      `infr bench <gguf> --dev Vulkan0 <shape> -d <depth> -r 4 --json --config <empty file> --rep-pause-ms <ms>`,
      `<shape>` being `-p <P> -n 0` or `-p 0 -n <G>`.
  - Arm order: ABBA, 2 rounds per cell, llama.cpp first at depth. Reps: the
    sweep `-r 3`, at depth 0 after a 1 s warm-up, at depth the first rep left
    out; the single cells `-r 4`, the first rep left out.
  - Load: under `gatr perf`; 1-minute load 0.97 at the start and 0.30 at the end
    of the sweep, 0.03 to 1.54 at its cells' starts, 0.22 to 0.96 (d16k), 0.02
    to 0.51 (d8k).
  - infr's rep pause, ms: `@d4k` 47.4 to 50.1, `@d8k` 99.1 to 100.0,
    `pp512@d16k` 187.2, `tg64@d16k` 200.0.
  - `pp16` here runs under the 16-row subgroup width pin, which costs it speed:
    [`xe1-16-row-prefill-width`](../../backlog/xe1-16-row-prefill-width.md).
  - Not run: `pp16k@d0`, `pp32k@d0`; at d16k `pp4k`, `pp2`, `pp4`, `pp8`,
    `pp16`, `tg256`, `pg2048,256`; every `@d32k` cell: not attempted, time.
- **Run 9 — 2027-01-02, `--standard` sweep of `gemma-3-1b-it Q4_K_M`.**
  - infr: release build at `91554a7c8` (v0.12.0), `tune:7e2bae2b`, ubatch 256,
    KV `f16/f16`.
  - llama.cpp: `89a6a470` (b12940), Release, `GGML_VULKAN=ON`, ubatch 512.
  - Model: `unsloth/gemma-3-1b-it-GGUF`.
  - Driver: Mesa ANV 26.3.1, `--dev Vulkan0`, kernel `7.3.7-arch1-1`.
  - Command, with an empty `--config` file:
    `infr compare --standard <gguf> --dev Vulkan0 -r 3 --ctx 16384 --llama-bench <llama-bench> --config <empty file>`.
  - Arm order: ABBA, 2 rounds per cell, llama.cpp first at depth. Reps: `-r 3`,
    at depth 0 after a 1 s warm-up, at depth the first rep left out.
  - Cells where llama.cpp's two rounds differ by about 5% or more, infr's being
    steady:
    - `pp512@d0`: llama.cpp's two rounds read 637 and 818 t/s; the cell's 0.980
      is a mean and the ratio lies between **0.87 and 1.12**.
    - `pp8k@d0`: llama.cpp's two rounds read 499 and 628 t/s; the cell's 1.121
      is a mean and the ratio lies between **1.01 and 1.27**.
    - `pp16k@d0`: llama.cpp's two rounds read 408 and 478 t/s; the cell's 1.247
      is a mean and the ratio lies between **1.16 and 1.35**.
    - `pp512@d16k`: llama.cpp's two rounds read 297 and 330 t/s; the cell's
      1.357 is a mean and the ratio lies between **1.29 and 1.43**.
    - `pp4k@d16k`: llama.cpp's two rounds read 293 and 307 t/s; the cell's 1.365
      is a mean and the ratio lies between **1.33 and 1.40**.
  - Load: under `gatr perf`; 1-minute load 0.97 at the start and 0.26 at the
    end, 0.03 to 0.97 at the cells' starts.
  - infr's rep pause, ms: `@d4k` 5.1, `@d16k` 11.2 to 11.8.
  - `pp16` here runs under the 16-row subgroup width pin, which costs it speed:
    [`xe1-16-row-prefill-width`](../../backlog/xe1-16-row-prefill-width.md).
  - Not run: every `@d32k` cell: the model's trained context is 32768.
    `pp32k@d0`: not attempted, time.
