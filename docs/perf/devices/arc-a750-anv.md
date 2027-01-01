# Intel Arc A750 (DG2, Xe1, 8 GB) — Mesa ANV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                    |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Intel(R) Arc(tm) A750 Graphics (DG2), `IntelXe1`, PCI id `8086:56a1`, subsystem id `8086:1021`, 28 Xe-cores (`infr tune show --json`); 48 KB shared memory, subgroup 8–32, no 16×16×16 cooperative matrix; int8 dot accelerated; maximum GPU clock 2,400 MHz and power limit 190 W, read 2026-12-26                                      |
| Device memory        | 8,522,825,728 B (7.94 GiB) device-local, not unified (`infr tune show --json`); 8 GiB PCI BAR window, Resizable BAR on; PCIe 4.0 x16 link width at the card's upstream port (16.0 GT/s x16; the GPU function behind the card's own switch reports 2.5 GT/s x1, normal for DG2; read 2026-12-26)                                          |
| Host                 | AMD Ryzen 9 3900X 12-Core Processor, 24 threads (`lscpu`); CPU governor `performance`; 24 GiB RAM, 512 MiB swap (`free -h`) given to a Linux container; memory type, configured speed and channel count not recorded                                                                                                                     |
| Driver               | Mesa ANV 26.3.3 (`vulkan-intel 1:26.3.3-1`, `pacman -Q`; `INTEL_OPEN_SOURCE_MESA`, `driverVersion 0x6803003`, i915; `infr tune show --json`, cross-checked with `vulkaninfo`); Vulkan loader 1.4.370 (`vulkan-icd-loader 1.4.370.0-1`)                                                                                                   |
| OS                   | Arch Linux (rolling), kernel 7.0.14 (`uname -r`), i915, Linux container                                                                                                                                                                                                                                                                  |
| Owner                | the Arc A750 box                                                                                                                                                                                                                                                                                                                         |
| Last full sweep      | 2027-01-01 partial: 6 cells of Qwen3.5-0.8B `Q4_K_M` at `9d8a10876`; 2026-12-31 partial: `pp512` and `tg64` at `4b6542248`, 4 `Q4_K_M` models; the other cells 2026-12-26 to 28 at commits on the contributor's fork; llama.cpp `5090ef2882aa8c665218b633b840ef48afd186c0` (CMake Release, `GGML_VULKAN=ON`, `GGML_NATIVE=ON`); see Runs |

## Lagging (infr/llama < 1.0)

| Model         | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B    | Q4_K_M | pp64@d0    | 2,327    | 2,959         | 0.786      | 3   |
| Qwen3-0.6B    | Q4_K_M | pp512@d0   | 6,250    | 7,347         | 0.851      | 6   |
| Qwen3-0.6B    | Q4_K_M | pp2048@d0  | 5,414    | 6,002         | 0.902      | 1   |
| Qwen3-0.6B    | Q4_0   | pp512@d0   | 6,430    | 9,056         | 0.710      | 4   |
| Qwen3-0.6B    | Q4_0   | pp2048@d0  | 5,343    | 6,773         | 0.789      | 4   |
| Qwen3-0.6B    | Q4_0   | pp512@d16k | 813      | 942           | 0.863      | 4   |
| Qwen3-0.6B    | Q4_0   | pp512@d32k | 376      | 496           | 0.758      | 5   |
| Qwen3-0.6B    | IQ4_XS | pp512@d0   | 6,061    | 6,139         | 0.987      | 5   |
| Qwen3-0.6B    | IQ4_XS | pp512@d16k | 797      | 890           | 0.896      | 5   |
| Qwen3-0.6B    | IQ4_XS | pp512@d32k | 373      | 481           | 0.774      | 5   |
| Qwen3-0.6B    | Q8_0   | pp512@d16k | 814      | 884           | 0.921      | 3   |
| Qwen3-1.7B    | Q4_K_M | pp64@d0    | 1,312    | 1,468         | 0.893      | 3   |
| Qwen3-1.7B    | Q4_K_M | pp512@d0   | 2,676    | 3,561         | 0.751      | 6   |
| Qwen3-1.7B    | Q4_K_M | pp2048@d0  | 2,425    | 3,265         | 0.743      | 1   |
| Qwen3-1.7B    | Q4_K_M | tg64@d32k  | 41.3     | 43.4          | 0.950      | 6   |
| Qwen3-8B      | Q4_K_M | pp512@d0   | 599      | 903           | 0.663      | 6   |
| Qwen3-8B      | Q4_K_M | pp512@d16k | 291      | 378           | 0.771      | 6   |
| Qwen3-8B      | Q4_K_M | tg64@d4k   | 40.2     | 41.0          | 0.980      | 6   |
| Qwen3-8B      | Q4_K_M | tg64@d16k  | 24.6     | 27.0          | 0.911      | 6   |
| gemma-3-1b-it | Q4_K_M | pp512@d0   | 4,526    | 5,134         | 0.882      | 6   |
| Qwen3.5-0.8B  | Q4_K_M | pp512@d0   | 5,095    | 5,701         | 0.894      | 7   |
| Qwen3.5-0.8B  | Q4_K_M | pp2048@d0  | 5,122    | 5,189         | 0.987      | 7   |

## Winning (infr/llama >= 1.0)

| Model         | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B    | Q4_K_M | pp32@d0    | 1,149    | 905           | 1.270      | 3   |
| Qwen3-0.6B    | Q4_K_M | pp512@d16k | 1,035    | 922           | 1.123      | 6   |
| Qwen3-0.6B    | Q4_K_M | pp512@d32k | 559      | 493           | 1.134      | 6   |
| Qwen3-0.6B    | Q4_K_M | tg64@d0    | 263      | 175           | 1.502      | 6   |
| Qwen3-0.6B    | Q4_K_M | tg64@d4k   | 169      | 128           | 1.318      | 6   |
| Qwen3-0.6B    | Q4_K_M | tg64@d16k  | 83.4     | 71.1          | 1.174      | 6   |
| Qwen3-0.6B    | Q4_K_M | tg64@d32k  | 46.6     | 45.5          | 1.024      | 6   |
| Qwen3-0.6B    | IQ4_XS | pp2048@d0  | 5,091    | 5,011         | 1.016      | 5   |
| Qwen3-0.6B    | Q8_0   | pp512@d0   | 6,808    | 6,135         | 1.110      | 3   |
| Qwen3-0.6B    | Q8_0   | pp2048@d0  | 5,986    | 4,888         | 1.225      | 3   |
| Qwen3-1.7B    | Q4_K_M | pp32@d0    | 663      | 583           | 1.139      | 3   |
| Qwen3-1.7B    | Q4_K_M | pp512@d16k | 862      | 821           | 1.049      | 6   |
| Qwen3-1.7B    | Q4_K_M | pp512@d32k | 504      | 460           | 1.095      | 6   |
| Qwen3-1.7B    | Q4_K_M | tg64@d0    | 148      | 145           | 1.022      | 6   |
| Qwen3-1.7B    | Q4_K_M | tg64@d4k   | 114      | 112           | 1.017      | 6   |
| Qwen3-1.7B    | Q4_K_M | tg64@d16k  | 67.2     | 66.6          | 1.008      | 6   |
| Qwen3-8B      | Q4_K_M | tg64@d0    | 51.3     | 49.7          | 1.033      | 6   |
| gemma-3-1b-it | Q4_K_M | pp2048@d0  | 5,098    | 4,623         | 1.103      | 1   |
| gemma-3-1b-it | Q4_K_M | pp512@d16k | 3,173    | 2,817         | 1.126      | 6   |
| gemma-3-1b-it | Q4_K_M | pp512@d32k | 2,493    | 1,946         | 1.281      | 6   |
| gemma-3-1b-it | Q4_K_M | tg64@d0    | 167      | 117           | 1.426      | 6   |
| gemma-3-1b-it | Q4_K_M | tg64@d4k   | 140      | 114           | 1.227      | 6   |
| gemma-3-1b-it | Q4_K_M | tg64@d16k  | 118      | 108           | 1.101      | 6   |
| gemma-3-1b-it | Q4_K_M | tg64@d32k  | 111      | 96.9          | 1.151      | 6   |
| Qwen3.5-0.8B  | Q4_K_M | pp33@d0    | 1,414    | 964           | 1.467      | 7   |
| Qwen3.5-0.8B  | Q4_K_M | pp512@d16k | 2,435    | 1,681         | 1.449      | 7   |
| Qwen3.5-0.8B  | Q4_K_M | pp512@d32k | 1,598    | 986           | 1.620      | 7   |
| Qwen3.5-0.8B  | Q4_K_M | tg64@d0    | 239      | 141           | 1.698      | 7   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the decode
analysis is [`../vulkan-decode.md`](../vulkan-decode.md).

### Runs

- **Run 1 — 2026-12-26, Qwen3-0.6B, Qwen3-1.7B and gemma-3-1b-it `Q4_K_M`
  `pp2048@d0` with `gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=true`.**
  - infr: release build at `58d5205a`, a commit on the contributor's fork, not
    in this repo (`cargo build --release --locked -p infr-cli`, rustc 1.101.0,
    shaderc 2026.5), the default config, which selects the three shipped rows
    (`gemm.dp4a_kq=false`, `gemm.mmq_wide=128x64`, `gemm.mmq_lo=true`), f16 KV,
    default llama-bench workload. Each prefill cell ran the ten infr runs in the
    order A B C D E E D C B A after a discarded `-r 1` warm-up of arms A and D
    (arms as in the row `intel-xe1-discrete-no-dp4a-kq` in
    `crates/infr-vulkan/src/tuning/table.toml`); the two D runs back the table
    cell.
  - llama.cpp: `5090ef2882aa8c665218b633b840ef48afd186c0`, CMake Release,
    `GGML_VULKAN=ON`, `GGML_NATIVE=ON`, gcc 16.2.1, tree clean
    (`ref/llama.cpp/build/bin/llama-bench`), flags
    `-ngl 999 -dev Vulkan0 -fa auto -o json`, same cells; before and after the
    infr runs of each cell.
  - Driver and device: Mesa ANV 26.3.3 (`INTEL_OPEN_SOURCE_MESA`,
    `driverVersion 0x6803003`, `vulkan-intel 1:26.3.3-1`), i915, kernel 7.0.14,
    `Vulkan0` (Arc A750).
  - Models: `unsloth/Qwen3-0.6B-GGUF` revision
    `50968a4468ef4233ed78cd7c3de230dd1d61a56b`, `Qwen3-0.6B-Q4_K_M.gguf`, sha256
    `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`;
    `unsloth/Qwen3-1.7B-GGUF` revision
    `d7f544eead698dbd1f15126ef60b45a1e1933222`, `Qwen3-1.7B-Q4_K_M.gguf`, sha256
    `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`;
    `unsloth/gemma-3-1b-it-GGUF` revision
    `f0b45be0aac41bd6a100a4b5734cad5f67255bfb`, `gemma-3-1b-it-Q4_K_M.gguf`,
    sha256 `8270790f3ab69fdfe860b7b64008d9a19986d8df7e407bb018184caa08798ebd`.
  - Commands:
    `INFR_DEV=Vulkan0 infr bench unsloth/<model>-GGUF:Q4_K_M --dev Vulkan0 -p P -n 0 -d D -r R --json`
    and
    `llama-bench -m <file>.gguf -dev Vulkan0 -ngl 999 -fa auto -p P -n N -d D -r R -o json`
    with `<file>.gguf` = `Qwen3-0.6B-Q4_K_M.gguf`, `Qwen3-1.7B-Q4_K_M.gguf` or
    `gemma-3-1b-it-Q4_K_M.gguf`. The cell ran at `-r 6` (5 counted after the
    first is dropped). llama.cpp ran before and after at the same `-r`. Both
    tools ran one repetition more than counted and the first repetition of each
    run is dropped in the means.
  - Ubatch: infr 1024 rows; llama-bench its 512-row default (neither tool's
    flags override it). Load: three `gatr perf` locks, one per model: Qwen3-0.6B
    2026-12-26 08:58:09–09:19:46 UTC; Qwen3-1.7B 2026-12-26 09:36:39–10:03:43
    UTC; gemma-3-1b-it 2026-12-26 10:27:55–10:47:43 UTC; 1-minute load 0.46 to
    1.96 across the runs.
  - Ratios are quotients of the unrounded means of the kept repetitions; the
    table's t/s are rounded per the table layout (one decimal below 100, whole
    numbers at or above 100).

- **Run 3 — 2026-12-27, the `Q8_0` cells on Qwen3-0.6B and the `Q4_K_M` `pp32`
  and `pp64` cells on Qwen3-0.6B and Qwen3-1.7B.** D is the rows (no
  `INFR_TUNE`); A is the previous defaults
  `INFR_TUNE=gemm.dp4a_kq=true,gemm.mmq_wide=off,gemm.mmq_lo=false`.
  - infr: release build at `6d0264b2d`, a commit on the contributor's fork, not
    in this repo (sha256
    `cc48b1c5b3472686d013f8174e9512a3459731196668c2ce78a8c9bebe98563e`), f16 KV,
    default llama-bench workload. Warm-up of A and D (`-r 1`, discarded) per
    cell; order A D D A, llama.cpp before and after. `-r 9` for `pp512@d0`,
    `-r 6` for `pp2048@d0`, `-r 4` for `pp512@d16k` (8, 5 and 3 counted after
    the first is dropped), dropping the first repetition. A cell ran once more
    if either arm's two rounds or llama.cpp's before/after rounds differed by
    more than 3%. The four `Q4_K_M` `pp32`/`pp64` cells were repeated at `-r 40`
    counting the last 20 because llama.cpp (and on Qwen3-0.6B D) started low;
    all repeat cells' counted halves lie within 2%. Two `gatr perf` locks:
    2026-12-27 15:11:29–15:22:00 and 15:55:59–16:04:13 UTC; 1-minute load 0.83
    to 3.23.
  - llama.cpp: `5090ef2882aa8c665218b633b840ef48afd186c0`, `llama-bench` sha256
    `4770eea3671a0e326b6b6e0079c0bc60279e772ae14174a7e3cf9f7ea7088d42`, CMake
    Release, `GGML_VULKAN=ON`, `GGML_NATIVE=ON`; flags
    `-ngl 999 -dev Vulkan0 -fa auto -o json`, same cells and `-r`, before and
    after the infr runs.
  - Driver and device: Mesa ANV 26.3.3 (`INTEL_OPEN_SOURCE_MESA`,
    `driverVersion 0x6803003`), i915, kernel 7.0.14, `Vulkan0` (Arc A750).
  - Models: Qwen3-0.6B and Qwen3-1.7B as in Run 1, plus `Qwen3-0.6B-Q8_0.gguf`
    sha256 `e150ed544dfe6016930c026a93913a5e3184181ebfe6ab2223ae01dd0491784c`.
  - Commands:
    `INFR_DEV=Vulkan0 infr bench <file>.gguf --dev Vulkan0 -p P -n 0 -d D -r R --json`
    and
    `llama-bench -m <file>.gguf -ngl 999 -dev Vulkan0 -fa auto -o json -p P -n 0 -d D -r R`.
  - Ubatch: infr 1024 rows; llama-bench its 512-row default. Ratios are
    quotients of the unrounded means of the kept repetitions; t/s are rounded
    per the table layout.
  - infr's reps did not pause at depth, so the `Q8_0` `pp512@d16k` ratio
    compares a warm `infr` with a cold llama.cpp
    ([depth cells](../benchmarking.md#depth-cells-start-from-an-idle-card)).
  - Not run: other models, and every shape not listed above for these files
    (time; 64k: context).

- **Run 4 — 2026-12-27, Qwen3-0.6B `Q4_0` `pp512@d0`, `pp2048@d0` and
  `pp512@d16k`: fused build against llama.cpp.** C is the release build at
  `4e794b7c2`, a commit on the contributor's fork (`measured/act-lo-q4_0`, not
  in this repo; sha256
  `fd3d1a610de7bf01fdea43af5e6027e665e0c2a68984af6af5ad4069231f42d1`), f16 KV,
  default llama-bench workload.
  - C ran twice per cell, after a discarded `-r 1` warm-up, with llama.cpp
    before and after; the full arm order is in `kernel-tuning.md`. `-r 41` for
    `pp512@d0`, `-r 21` for `pp2048@d0`, `-r 9` for `pp512@d16k` (40, 20 and 8
    counted after dropping the first repetition); `pp512@d0` and `pp512@d16k`
    repeated once at `-r 81` and `-r 17` (80 and 16 counted) because counted
    halves of the first attempts were over 2% (llama.cpp 7.048% at d0, the
    two-pass arm B 2.207% at d16k); all chosen halves are within 2%. One
    `gatr perf` lock: 2026-12-27 23:16:04–23:28:46 UTC; 1-minute load 0.92 to
    2.79 over the counted attempts.
  - llama.cpp: `5090ef2882aa8c665218b633b840ef48afd186c0`, `llama-bench` sha256
    `4770eea3671a0e326b6b6e0079c0bc60279e772ae14174a7e3cf9f7ea7088d42`, CMake
    Release, `GGML_VULKAN=ON`, `GGML_NATIVE=ON`; flags
    `-ngl 999 -dev Vulkan0 -fa auto -o json`, same cells and `-r`, before and
    after the infr runs.
  - Driver and device: Mesa ANV 26.3.3 (`INTEL_OPEN_SOURCE_MESA`,
    `driverVersion 0x6803003`), i915, kernel 7.0.14, `Vulkan0` (Arc A750).
  - Model: Qwen3-0.6B `Q4_0`, sha256
    `33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb`.
  - infr's reps did not pause at depth (no `--rep-pause-ms`), so the
    `pp512@d16k` ratio compares a warm `infr` with a cold llama.cpp
    ([depth cells](../benchmarking.md#depth-cells-start-from-an-idle-card)).
  - The raw `t/s` of both tools, and why llama.cpp's `pp512@d0` mean is low, are
    under `gemm.mmq_lo` in [`kernel-tuning.md`](../../kernel-tuning.md).
  - Commands:
    `INFR_DEV=Vulkan0 infr bench <file>.gguf --dev Vulkan0 -p P -n 0 -d D -r R --json`
    and
    `llama-bench -m <file>.gguf -ngl 999 -dev Vulkan0 -fa auto -o json -p P -n 0 -d D -r R`.
  - Ubatch: infr 1024 rows; llama-bench its 512-row default. Ratios are
    quotients of the unrounded means of the kept repetitions; t/s rounded per
    the table layout.
  - Not run: every other model and shape (time).

- **Run 5 — 2026-12-28, Qwen3-0.6B `Q4_0` `pp512@d32768` and `IQ4_XS`
  `pp512@d0`, `pp2048@d0`, `pp512@d16k`, `pp512@d32768`: fused build against
  llama.cpp.** C is the release build at `ae6d2411d`, a commit on the
  contributor's fork (`measured/act-lo-iq4_xs`, not in this repo; sha256
  `b537f5e6db1fe187287d27519272b71250b86c558652dfe3df173c2a238ca221`), f16 KV,
  default llama-bench workload.
  - C ran twice per cell after a discarded `-r 1` warm-up, with llama.cpp before
    and after; the full arm order is in `kernel-tuning.md`. `-r 41` for
    `pp512@d0`, `-r 21` for `pp2048@d0` and `-r 9` for the depth cells (40, 20,
    8 and 8 counted after dropping the first repetition); `IQ4_XS` `pp512@d0`
    repeated once at `-r 81` (80 counted) after first-attempt counted halves
    were over 2%; all chosen halves are within 2%. One `gatr perf` lock:
    2026-12-28 00:51:08–01:19:51 UTC; 1-minute load 0.77 to 2.43 over the
    counted attempts.
  - llama.cpp and driver: as Run 4. Models: `Qwen3-0.6B-Q4_0.gguf` sha256
    `33bcc57074ec7b6eada5a90651ee546ec0c2b271002c22baf9f1b2dd1e8f75cb` and
    `Qwen3-0.6B-IQ4_XS.gguf` sha256
    `dacc1fe1dc6f4799f366ac3385299f71c7e02c58b8702448a174f14d91b1c64d`.
  - infr's reps did not pause at depth (no `--rep-pause-ms`), so the `Q4_0`
    `pp512@d32k` and the `IQ4_XS` `pp512@d16k` and `pp512@d32k` ratios compare a
    warm `infr` with a cold llama.cpp
    ([depth cells](../benchmarking.md#depth-cells-start-from-an-idle-card)).
  - The raw `t/s` of both tools, and why llama.cpp's `IQ4_XS` `pp512@d0` mean is
    low, are under `gemm.mmq_lo` in
    [`kernel-tuning.md`](../../kernel-tuning.md).
  - Commands, ubatch and ratio rounding as Run 4. Not run: every other model and
    shape (time).

- **Run 6 — 2026-12-31, `Q4_K_M` `pp512` and `tg64` from d0 to d32k on
  Qwen3-0.6B, Qwen3-1.7B, Qwen3-8B and gemma-3-1b-it: both tools cold at
  depth.**
  - infr: release build of `4b6542248` (sha256
    `3ba5162590cd62080ba617f9fd2238b4bbfec85693ae2b0f45948f8707577230`;
    `cargo build --release --locked -p infr-cli`), default config, which selects
    this card's rows, f16 KV, default llama-bench workload.
  - llama.cpp: `5090ef2882aa8c665218b633b840ef48afd186c0`, `llama-bench` sha256
    `4770eea3671a0e326b6b6e0079c0bc60279e772ae14174a7e3cf9f7ea7088d42`, CMake
    Release, `GGML_VULKAN=ON`, `GGML_NATIVE=ON`.
  - Commands:
    `INFR_DEV=Vulkan0 infr bench <file>.gguf --dev Vulkan0 -p P -n N -d D -r R --json`,
    with `--rep-pause-ms` at depth, and
    `llama-bench -m <file>.gguf -ngl 999 -dev Vulkan0 -fa auto -p P -n N -d D -r R -o json --progress`;
    `P,N` = `512,0` or `0,64`.
  - Order: infr, llama.cpp, llama.cpp, infr at d0; llama.cpp, infr, infr,
    llama.cpp at depth. A figure is the mean of its two rounds' means. A round
    leaves out its first repetition, and at d0 its leading repetitions up to one
    second of timed work.
  - Repetitions: `-r 4` at depth; at d0 (`pp512`, `tg64`) 36 and 12 for
    Qwen3-0.6B and gemma-3-1b-it, 30 and 10 for Qwen3-1.7B, 8 and 5 for
    Qwen3-8B; the cells measured again `-r 9` at depth and `-r 101` at d0.
  - Rep pauses: infr waits before each repetition at depth as long as
    llama-bench's restore took in that cell's first round, 3.1 to 272.1 ms
    ([depth cells](../benchmarking.md#depth-cells-start-from-an-idle-card)).
  - Measured again: the nine cells where the halves of a llama.cpp round
    differed by more than 2%; the table has the second measurement. Ratios
    before and after: Qwen3-0.6B `pp512@d0` 0.861, now 0.851; Qwen3-0.6B
    `pp512@d16k` 1.127, now 1.123; Qwen3-0.6B `pp512@d32k` 1.136, now 1.134;
    Qwen3-1.7B `pp512@d0` 0.750, now 0.751; Qwen3-1.7B `pp512@d16k` 1.057, now
    1.049; Qwen3-1.7B `tg64@d16k` 1.016, now 1.008; Qwen3-8B `tg64@d16k` 0.918,
    now 0.911; gemma-3-1b-it `pp512@d0` 0.912, now 0.882; gemma-3-1b-it
    `pp512@d32k` 1.257, now 1.281. Halves still over 2% in: Qwen3-0.6B
    `pp512@d0` (llama.cpp 4.93%, llama.cpp 5.01%); Qwen3-0.6B `pp512@d16k`
    (llama.cpp 2.41%); Qwen3-1.7B `pp512@d0` (llama.cpp 2.19%). Rounds of one
    tool over 3% apart: Qwen3-0.6B `pp512@d0` (llama.cpp 7570.78/7122.62);
    gemma-3-1b-it `pp512@d32k` (llama.cpp 1902.13/1990.81).
  - Qwen3-0.6B, round means as infr against llama.cpp: `pp512@d0`
    6254.69/6245.57 against 7570.78/7122.62; `pp512@d16k` 1035.85/1034.81
    against 919.36/924.49; `pp512@d32k` 557.91/559.85 against 490.66/495.04;
    `tg64@d0` 262.41/262.75 against 174.78/174.76; `tg64@d4k` 168.82/169.15
    against 128.24/128.23; `tg64@d16k` 83.36/83.43 against 71.01/71.10;
    `tg64@d32k` 46.75/46.41 against 45.57/45.42.
  - Qwen3-1.7B, round means as infr against llama.cpp: `pp512@d0`
    2685.66/2665.50 against 3571.99/3549.12; `pp512@d16k` 861.08/862.50 against
    823.16/819.45; `pp512@d32k` 502.32/505.06 against 460.77/459.27; `tg64@d0`
    148.36/148.33 against 145.16/145.15; `tg64@d4k` 113.91/113.82 against
    112.09/111.92; `tg64@d16k` 67.21/67.12 against 66.59/66.64; `tg64@d32k`
    41.16/41.39 against 43.37/43.50.
  - Qwen3-8B, round means as infr against llama.cpp: `pp512@d0` 600.33/598.39
    against 904.30/902.51; `pp512@d16k` 289.97/292.69 against 377.75/378.32;
    `tg64@d0` 51.30/51.34 against 49.69/49.70; `tg64@d4k` 40.19/40.21 against
    41.06/40.95; `tg64@d16k` 24.54/24.58 against 26.96/26.97.
  - gemma-3-1b-it, round means as infr against llama.cpp: `pp512@d0`
    4525.54/4526.28 against 5135.03/5133.58; `pp512@d16k` 3180.57/3165.22
    against 2819.78/2815.14; `pp512@d32k` 2491.78/2494.41 against
    1902.13/1990.81; `tg64@d0` 166.83/166.54 against 116.93/116.81; `tg64@d4k`
    139.92/140.39 against 114.25/114.16; `tg64@d16k` 118.62/118.36 against
    107.73/107.61; `tg64@d32k` 111.38/111.55 against 97.10/96.62.
  - Driver and device: Mesa ANV 26.3.3 (`INTEL_OPEN_SOURCE_MESA`,
    `vulkan-intel 1:26.3.3-1`), i915, kernel 7.0.14, `Vulkan0` (Arc A750).
    Models: the files of Run 1; plus `unsloth/Qwen3-8B-GGUF` revision
    `a6adef130ffb23ddaf1a62fec9dced968c9bc482`, `Qwen3-8B-Q4_K_M.gguf`, sha256
    `120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4`.
  - Ubatch: infr 1024 rows, Qwen3-8B at d16k included (`infr bench` reports the
    rows it used, and its KV cache stayed in VRAM there); llama-bench its
    512-row default. Load: one `gatr perf` lock per model and measurement,
    between 2026-12-31 21:16:32 and 22:36:59 UTC; 1-minute load 0.75 to 5.95.
  - Not run: Qwen3-8B at d32k (memory); every other shape and quant of these
    files, and every other model (time; 64k: context).

- **Run 7 — 2027-01-01, Qwen3.5-0.8B `Q4_K_M` with `mmv_mrow.untiled_int8=true`,
  the card's default since.**
  - infr: release build at `9d8a10876`, a commit on the contributor's fork
    (`measured/untiled8-2`, not in this repo; sha256
    `5183e6c8618cfc0db50ff6ba7b3e620356050f5c3e745adc07d710cb768c1b3a`), f16 KV,
    default llama-bench workload. Order per cell: off, on, llama.cpp, llama.cpp,
    on, off after a discarded `-r 1` run of on and of llama.cpp. `-r 25` for
    `pp33`, `-r 11` for `pp512` and `pp2048` at d0 and `-r 6` for the depth
    cells and `tg64` (24, 10 and 5 counted after the first is dropped). The off
    arm is under `mmv_mrow.untiled_int8` in
    [`kernel-tuning/gemv.md`](../../kernel-tuning/gemv.md). One `gatr perf` lock
    per cell, between 2027-01-01 03:01:55 and 03:40:14 UTC; 1-minute load 0.80
    to 1.49 at the cells' starts and ends.
  - llama.cpp: `5090ef2882aa8c665218b633b840ef48afd186c0`, `llama-bench` sha256
    `4770eea3671a0e326b6b6e0079c0bc60279e772ae14174a7e3cf9f7ea7088d42`, built as
    in Run 3; same cells and `-r`. Driver and device as Run 3.
  - Model: `unsloth/Qwen3.5-0.8B-GGUF` revision
    `6ab461498e2023f6e3c1baea90a8f0fe38ab64d0`, `Qwen3.5-0.8B-Q4_K_M.gguf`,
    sha256 `bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517`.
  - Round means as infr against llama.cpp: `pp33@d0` 1413.81/1413.28 against
    965.19/962.07; `pp512@d0` 5095.75/5094.87 against 5727.24/5674.95;
    `pp2048@d0` 5127.47/5115.55 against 5132.76/5244.98; `pp512@d16384`
    2438.66/2431.77 against 1680.71/1681.19; `pp512@d32768` 1598.48/1596.64
    against 988.37/983.74; `tg64@d0` 239.13/239.85 against 141.04/141.08.
  - Measured again: `pp512@d0`, whose two llama.cpp rounds were 11% apart
    (5709.43/5144.17, against infr 5095.29/5089.72; infr/llama 0.938); the table
    has the second measurement.
  - infr's reps did not pause at depth (no `--rep-pause-ms`), so the depth
    ratios compare a warm `infr` with a cold llama.cpp
    ([depth cells](../benchmarking.md#depth-cells-start-from-an-idle-card)).
  - Commands:
    `INFR_DEV=Vulkan0 INFR_TUNE=mmv_mrow.untiled_int8=true infr bench <file>.gguf -p P -n N -d D -r R --json`
    and
    `llama-bench -m <file>.gguf -ngl 999 -dev Vulkan0 -fa auto -o json -p P -n N -d D -r R`.
  - Ubatch: infr 1024 rows; llama-bench its 512-row default. Ratios and rounding
    as Run 3. Not run: every other shape (time).
