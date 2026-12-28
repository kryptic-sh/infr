# Intel Arc A750 (DG2, Xe1, 8 GB) — Mesa ANV

| Row                  | Value                                                                                                                                                                                                                                                                                               |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Intel(R) Arc(tm) A750 Graphics (DG2), `IntelXe1`, PCI id `8086:56a1`, subsystem id `8086:1021`, 28 Xe-cores (`infr tune show --json`); 48 KB shared memory, subgroup 8–32, no 16×16×16 cooperative matrix; int8 dot accelerated; maximum GPU clock 2,400 MHz and power limit 190 W, read 2026-12-26 |
| Device memory        | 8,522,825,728 B (7.94 GiB) device-local, not unified (`infr tune show --json`); 8 GiB PCI BAR window, Resizable BAR on; PCIe 4.0 x16 link width at the card's upstream port (16.0 GT/s x16; the GPU function behind the card's own switch reports 2.5 GT/s x1, normal for DG2; read 2026-12-26)     |
| Host                 | AMD Ryzen 9 3900X 12-Core Processor, 24 threads (`lscpu`); CPU governor `performance`; 24 GiB RAM, 512 MiB swap (`free -h`) given to a Linux container; memory type, configured speed and channel count not recorded                                                                                |
| Driver               | Mesa ANV 26.3.3 (`vulkan-intel 1:26.3.3-1`, `pacman -Q`; `INTEL_OPEN_SOURCE_MESA`, `driverVersion 0x6803003`, i915; `infr tune show --json`, cross-checked with `vulkaninfo`); Vulkan loader 1.4.370 (`vulkan-icd-loader 1.4.370.0-1`)                                                              |
| OS                   | Arch Linux (rolling), kernel 7.0.14 (`uname -r`), i915, Linux container                                                                                                                                                                                                                             |
| Owner                | the Arc A750 box                                                                                                                                                                                                                                                                                    |
| Last full sweep      | 2026-12-26 partial: prefill `58d5205a` and `tg64` `8c92028a` (PR 194), each a commit on the contributor's fork, not in this repo; 4 `Q4_K_M` models; llama.cpp `5090ef2882aa8c665218b633b840ef48afd186c0` (CMake Release, `GGML_VULKAN=ON`, `GGML_NATIVE=ON`); see Runs                             |

## Lagging (infr/llama < 1.0)

| Model         | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B    | Q4_K_M | pp512@d0   | 5,580    | 7,768         | 0.718      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp2048@d0  | 5,414    | 6,002         | 0.902      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp512@d16k | 808      | 922           | 0.877      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp512@d32k | 372      | 492           | 0.756      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp64@d0    | 2,327    | 2,959         | 0.786      | 3   |
| Qwen3-0.6B    | Q4_K_M | tg64@d32k  | 44.9     | 45.5          | 0.987      | 2   |
| Qwen3-0.6B    | Q4_0   | pp512@d0   | 6,430    | 9,056         | 0.710      | 4   |
| Qwen3-0.6B    | Q4_0   | pp2048@d0  | 5,343    | 6,773         | 0.789      | 4   |
| Qwen3-0.6B    | Q4_0   | pp512@d16k | 813      | 942           | 0.863      | 4   |
| Qwen3-0.6B    | Q4_0   | pp512@d32k | 376      | 496           | 0.758      | 5   |
| Qwen3-0.6B    | IQ4_XS | pp512@d0   | 6,061    | 6,139         | 0.987      | 5   |
| Qwen3-0.6B    | IQ4_XS | pp512@d16k | 797      | 890           | 0.896      | 5   |
| Qwen3-0.6B    | IQ4_XS | pp512@d32k | 373      | 481           | 0.774      | 5   |
| Qwen3-0.6B    | Q8_0   | pp512@d16k | 814      | 884           | 0.921      | 3   |
| Qwen3-1.7B    | Q4_K_M | pp512@d0   | 2,474    | 3,675         | 0.673      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp2048@d0  | 2,425    | 3,265         | 0.743      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512@d16k | 669      | 793           | 0.844      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512@d32k | 356      | 457           | 0.779      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp64@d0    | 1,312    | 1,468         | 0.893      | 3   |
| Qwen3-1.7B    | Q4_K_M | tg64@d0    | 132      | 145           | 0.912      | 2   |
| Qwen3-1.7B    | Q4_K_M | tg64@d4k   | 103      | 112           | 0.924      | 2   |
| Qwen3-1.7B    | Q4_K_M | tg64@d16k  | 62.3     | 66.3          | 0.940      | 2   |
| Qwen3-1.7B    | Q4_K_M | tg64@d32k  | 39.1     | 43.5          | 0.899      | 2   |
| Qwen3-8B      | Q4_K_M | tg64@d0    | 47.7     | 49.6          | 0.962      | 2   |
| Qwen3-8B      | Q4_K_M | tg64@d4k   | 37.1     | 41.0          | 0.905      | 2   |
| Qwen3-8B      | Q4_K_M | tg64@d16k  | 23.7     | 26.9          | 0.882      | 2   |
| gemma-3-1b-it | Q4_K_M | pp512@d0   | 4,110    | 5,100         | 0.806      | 1   |
| gemma-3-1b-it | Q4_K_M | pp512@d16k | 2,253    | 2,814         | 0.801      | 1   |
| gemma-3-1b-it | Q4_K_M | pp512@d32k | 1,583    | 1,998         | 0.792      | 1   |

## Winning (infr/llama >= 1.0)

| Model         | Quant  | Shape     | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------- | ------ | --------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B    | Q4_K_M | pp32@d0   | 1,149    | 905           | 1.270      | 3   |
| Qwen3-0.6B    | Q4_K_M | tg64@d0   | 243      | 175           | 1.388      | 2   |
| Qwen3-0.6B    | Q4_K_M | tg64@d4k  | 158      | 129           | 1.228      | 2   |
| Qwen3-0.6B    | Q4_K_M | tg64@d16k | 79.5     | 71.1          | 1.118      | 2   |
| Qwen3-0.6B    | Q8_0   | pp512@d0  | 6,808    | 6,135         | 1.110      | 3   |
| Qwen3-0.6B    | Q8_0   | pp2048@d0 | 5,986    | 4,888         | 1.225      | 3   |
| Qwen3-0.6B    | IQ4_XS | pp2048@d0 | 5,091    | 5,011         | 1.016      | 5   |
| Qwen3-1.7B    | Q4_K_M | pp32@d0   | 663      | 583           | 1.139      | 3   |
| gemma-3-1b-it | Q4_K_M | pp2048@d0 | 5,098    | 4,623         | 1.103      | 1   |
| gemma-3-1b-it | Q4_K_M | tg64@d0   | 155      | 117           | 1.330      | 2   |
| gemma-3-1b-it | Q4_K_M | tg64@d4k  | 131      | 114           | 1.147      | 2   |
| gemma-3-1b-it | Q4_K_M | tg64@d16k | 112      | 107           | 1.041      | 2   |
| gemma-3-1b-it | Q4_K_M | tg64@d32k | 106      | 96.9          | 1.089      | 2   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the decode
analysis is [`../vulkan-decode.md`](../vulkan-decode.md).

### Runs

- **Run 1 — 2026-12-26, Qwen3-0.6B, Qwen3-1.7B and gemma-3-1b-it `Q4_K_M`;
  prefill with `gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=true`.**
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
    `gemma-3-1b-it-Q4_K_M.gguf`. The runs were at `-r 9` for `pp512@d0`, `-r 6`
    for `pp2048@d0`, `-r 4` for `pp512@d16k` and `-r 3` for `pp512@d32k` (8, 5,
    3 and 2 counted after the first is dropped); the `(P,D,R)` tuples were
    `(512,0,9)`, `(2048,0,6)`, `(512,16384,4)` and `(512,32768,3)`. llama.cpp
    ran before and after at the same `-r`. Both tools ran one repetition more
    than counted and the first repetition of each run is dropped in the means.
  - Repeated cell: Qwen3-1.7B `pp512@d16384` was measured twice because its
    rounds disagreed by more than 3% (llama.cpp 3.09% and the one-code arm C (as
    in that row) 3.17% even in the repeat); its infr/llama.cpp ratio is 0.837x
    in the first measurement and 0.844x in the repeat, so its ratios carry that
    uncertainty.
  - Ubatch: infr 1024 rows; llama-bench its 512-row default (neither tool's
    flags override it). Load: three `gatr perf` locks, one per model: Qwen3-0.6B
    2026-12-26 08:58:09–09:19:46 UTC; Qwen3-1.7B 2026-12-26 09:36:39–10:03:43
    UTC; gemma-3-1b-it 2026-12-26 10:27:55–10:47:43 UTC; 1-minute load 0.46 to
    1.96 across the runs.
  - Ratios are quotients of the unrounded means of the kept repetitions; the
    table's t/s are rounded per the table layout (one decimal below 100, whole
    numbers at or above 100).
  - infr's reps did not pause at depth, so the `pp512@d16k` and `pp512@d32k`
    ratios compare a warm `infr` with a cold llama.cpp
    ([depth cells](../benchmarking.md#depth-cells-start-from-an-idle-card)).
  - Not run: `Qwen3-8B` `Q4_K_M`, `Qwen3-30B-A3B` `Q4_K_M`, `ERNIE-4.5-0.3B-PT`
    `F16` and the `Ternary-Bonsai` models every required shape (time: the
    partial baseline covered three models); `Qwen3-0.6B`, `Qwen3-1.7B` and
    `gemma-3-1b-it` `Q4_K_M` every required shape not listed above
    (`pp2`/`pp4`/`pp8`/`pp16` at d0 and depths, `pp8k`/`pp16k`/`pp32k@d0`,
    `tg128@d0`, `tg256@dD`, `pg...`: time; 64k: context).
- **Run 2 — 2026-12-26, `tg64` at d0, d4k, d16k and d32k with the short decode
  pipeline (`attn_decode.short_pipeline = hd128`) for Qwen3-0.6B, Qwen3-1.7B and
  Qwen3-8B `Q4_K_M`, and the default decode pipeline for gemma-3-1b-it
  `Q4_K_M`.**
  - infr: release build at `8c92028a`, a commit on the contributor's fork, not
    in this repo (branch `measured/decode-short-pipeline`, pull request 194),
    f16 KV, default llama-bench workload. Commands:
    `INFR_DEV=Vulkan0 INFR_TUNE=attn_decode.short_pipeline=<off|hd128|all> infr bench unsloth/<model>-GGUF:Q4_K_M --dev Vulkan0 -p 0 -n 64 -d D -r R --json`,
    arms in order off, short, short, off after a discarded warm-up of both arms;
    `(D,R)` tuples were `(0,6)`, `(4096,6)`, `(16384,4)` and `(32768,4)` (5 and
    3 counted after the first is dropped); llama.cpp ran
    `llama-bench -m <model>.gguf -dev Vulkan0 -ngl 999 -fa auto -p 0 -n 64 -d D -r R -o json`.
    The table uses the short arm at head dim 128 for Qwen3 and the off arm at
    head dim 256 for gemma-3-1b-it (gemma-3's head dim 256 ignores `hd128`, so
    its short arm was run as `all`).
  - llama.cpp: release build `5090ef2882aa8c665218b633b840ef48afd186c0`, same
    Release options as Run 1, flags
    `-ngl 999 -dev Vulkan0 -fa auto -p 0 -n 64 -d D -r R -o json`, before and
    after each cell at the same `-r`; first repetition dropped in the mean.
  - Driver and device: Mesa ANV 26.3.3 (`INTEL_OPEN_SOURCE_MESA`,
    `driverVersion 0x6803003`), i915, kernel 7.0.14, `Vulkan0` (Arc A750);
    1-minute load 0.65 to 4.6 at the runs' starts.
  - Models: the three models and files of Run 1; plus `unsloth/Qwen3-8B-GGUF`
    revision `a6adef130ffb23ddaf1a62fec9dced968c9bc482`, `Qwen3-8B-Q4_K_M.gguf`,
    sha256 `120307ba529eb2439d6c430d94104dabd578497bc7bfe7e322b5d9933b449bd4`.
    At d16384 Qwen3-8B ran at a 128-row chunk.
  - Ubatch: infr 1024 rows (Qwen3-8B d16384 at the 128-row chunk above);
    llama-bench its 512-row default. Ratios are quotients of the unrounded means
    of the kept repetitions; t/s are rounded per the table layout.
  - infr's reps did not pause at depth, so the `tg64@d4k`, `tg64@d16k` and
    `tg64@d32k` ratios compare a warm `infr` with a cold llama.cpp
    ([depth cells](../benchmarking.md#depth-cells-start-from-an-idle-card)).
  - Not run: `tg64@d32768` for Qwen3-8B (memory); `tg64@d8k` (time) and
    `tg64@d64k` (context); head dim 256 on the short arm (it is slower and the
    row leaves it off).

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
