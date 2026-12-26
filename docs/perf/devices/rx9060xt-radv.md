# RX 9060 XT (RDNA4, 16 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                 |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Radeon RX 9060 XT, RDNA4 (gfx1200, Navi 44), 32 CUs                                                                                                               |
| Device memory        | 16 GB GDDR6 (16304 MiB VRAM per `amdgpu` dmesg `VRAM RAM=16304M`); Resizable BAR on (`BAR=16384M`)                                                                    |
| Host                 | AMD Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s, dual channel, 32 GB                                                                                      |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; earlier entries were on Mesa 25.3.5 and say so                                     |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07 (6.18.9 before)                                                                                                     |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                                                            |
| Last full sweep      | 2026-12-13 at `b97fc69c` (release); llama.cpp `db11654` (`llama-bench -ngl 999 -dev Vulkan0 -fa auto -r 3 -o json`, no `-ub`); Mesa RADV 26.3.1, kernel 7.3.7-arch1-1 |

## Lagging (infr/llama < 1.0)

| Model                        | Quant  | Shape           | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------------------------- | ------ | --------------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B                   | Q4_K_M | pp2@d0          | 724      | 744           | 0.97       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d0          | 949      | 1,239         | 0.77       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp8@d0          | 1,231    | 1,814         | 0.68       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp16@d0         | 2,178    | 2,543         | 0.86       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp16k@d0        | 11,495   | 12,348        | 0.93       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp32k@d0        | 7,261    | 7,749         | 0.94       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp512@d16k      | 6,874.4  | 7,319.8       | 0.939      | 2   |
| Qwen3-0.6B                   | Q4_K_M | pp2@d16k        | 123      | 198           | 0.62       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d16k        | 143      | 277           | 0.52       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp16@d16k       | 1,198    | 1,248         | 0.96       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp2@d32k        | 65       | 115           | 0.57       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d32k        | 74       | 183           | 0.40       | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg256@d16k      | 123      | 125           | 0.99       | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg256@d32k      | 66       | 72            | 0.92       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg2048,256@d16k | 885      | 916           | 0.97       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg2048,256@d32k | 486      | 543           | 0.89       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg8192,512@d16k | 1,200    | 1,261         | 0.95       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pg8192,512@d32k | 735      | 810           | 0.91       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp2@d0          | 333      | 400           | 0.83       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d0          | 618      | 630           | 0.98       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp8@d0          | 868      | 975           | 0.89       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp16k@d0        | 6,766    | 7,287         | 0.93       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp32k@d0        | 5,041    | 5,393         | 0.93       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp512@d16k      | 4,916.0  | 5,228.6       | 0.940      | 2   |
| Qwen3-1.7B                   | Q4_K_M | pp512@d32k      | 3,309.1  | 3,473.3       | 0.953      | 2   |
| Qwen3-1.7B                   | Q4_K_M | pp2@d16k        | 105      | 161           | 0.65       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d16k        | 132      | 278           | 0.48       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp2@d32k        | 60       | 100           | 0.60       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d32k        | 71       | 156           | 0.45       | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg256@d16k      | 94       | 97            | 0.97       | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg256@d32k      | 57       | 61            | 0.93       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg2048,256@d16k | 690      | 716           | 0.96       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg2048,256@d32k | 422      | 465           | 0.91       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg8192,512@d16k | 975      | 1,020         | 0.96       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pg8192,512@d32k | 645      | 703           | 0.92       | 1   |
| Qwen3-8B                     | Q4_K_M | pp512@d0        | 2,052    | 2,468         | 0.83       | 1   |
| Qwen3-8B                     | Q4_K_M | tg128@d0        | 61       | 63            | 0.97       | 1   |
| Qwen3-8B                     | Q4_K_M | pp2@d0          | 83       | 118           | 0.71       | 1   |
| Qwen3-8B                     | Q4_K_M | tg64@d4k        | 53       | 55            | 0.96       | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d4k         | 150      | 190           | 0.79       | 1   |
| Qwen3-8B                     | Q4_K_M | pp16k@d0        | 1,584    | 1,919         | 0.83       | 1   |
| Qwen3-8B                     | Q4_K_M | pp32k@d0        | 1,320    | 1,557         | 0.85       | 1   |
| Qwen3-8B                     | Q4_K_M | pp512@d16k      | 1,331.2  | 1,542.7       | 0.863      | 2   |
| Qwen3-8B                     | Q4_K_M | pp512@d32k      | 1,002.5  | 1,111.3       | 0.902      | 2   |
| Qwen3-8B                     | Q4_K_M | pp2@d16k        | 52       | 75            | 0.70       | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d16k        | 69       | 135           | 0.51       | 1   |
| Qwen3-8B                     | Q4_K_M | pp2@d32k        | 34       | 55            | 0.62       | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d32k        | 41       | 74            | 0.56       | 1   |
| Qwen3-8B                     | Q4_K_M | tg256@d16k      | 39       | 42            | 0.93       | 1   |
| Qwen3-8B                     | Q4_K_M | tg256@d32k      | 27       | 32            | 0.85       | 1   |
| Qwen3-8B                     | Q4_K_M | pg2048,256@d16k | 271      | 300           | 0.90       | 1   |
| Qwen3-8B                     | Q4_K_M | pg2048,256@d32k | 193      | 227           | 0.85       | 1   |
| Qwen3-8B                     | Q4_K_M | pg8192,512@d16k | 404      | 436           | 0.93       | 1   |
| Qwen3-8B                     | Q4_K_M | pg8192,512@d32k | 230      | 337           | 0.68       | 1   |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M | tg128@d0        | 50.4     | 66.67         | 0.756      | 3   |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M | tg64@d4k        | 50.0     | 59.74         | 0.837      | 3   |
| GLM-4.7-Flash (MoE)          | Q2_K   | pp512@d0        | 65.15    | 1,906.48      | 0.034      | 4   |
| GLM-4.7-Flash (MoE)          | Q2_K   | pp2k@d0         | 91.49    | 1,898.87      | 0.048      | 4   |
| GLM-4.7-Flash (MoE)          | Q2_K   | tg128@d0        | 52.59    | 116.44        | 0.45       | 4   |
| GLM-4.7-Flash (MoE)          | Q2_K   | pp512@d16k      | 7.21     | 621.97        | 0.012      | 4   |

## Winning (infr/llama >= 1.0)

| Model                        | Quant  | Shape     | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------------------------- | ------ | --------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B                   | Q4_K_M | pp512@d0  | 18,093   | 17,057        | 1.06       | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg128@d0  | 467      | 429           | 1.09       | 1   |
| Qwen3-0.6B                   | Q4_K_M | tg64@d4k  | 279      | 256           | 1.09       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp4@d4k   | 563      | 550           | 1.02       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp8@d16k  | 722      | 396           | 1.82       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp8@d32k  | 456      | 209           | 2.19       | 1   |
| Qwen3-0.6B                   | Q4_K_M | pp16@d32k | 807      | 783           | 1.03       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp512@d0  | 8,589    | 7,199         | 1.19       | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg128@d0  | 227      | 225           | 1.01       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp16@d0   | 1,300    | 1,252         | 1.04       | 1   |
| Qwen3-1.7B                   | Q4_K_M | tg64@d4k  | 171      | 168           | 1.02       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp4@d4k   | 426      | 384           | 1.11       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp8@d16k  | 584      | 347           | 1.68       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp16@d16k | 1,023    | 902           | 1.13       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp8@d32k  | 400      | 193           | 2.07       | 1   |
| Qwen3-1.7B                   | Q4_K_M | pp16@d32k | 716      | 573           | 1.25       | 1   |
| Qwen3-8B                     | Q4_K_M | pp4@d0    | 202      | 191           | 1.06       | 1   |
| Qwen3-8B                     | Q4_K_M | pp8@d0    | 317      | 300           | 1.06       | 1   |
| Qwen3-8B                     | Q4_K_M | pp16@d0   | 396      | 373           | 1.06       | 1   |
| Qwen3-8B                     | Q4_K_M | pp8@d16k  | 220      | 186           | 1.18       | 1   |
| Qwen3-8B                     | Q4_K_M | pp16@d16k | 366      | 348           | 1.05       | 1   |
| Qwen3-8B                     | Q4_K_M | pp8@d32k  | 159      | 121           | 1.32       | 1   |
| Qwen3-8B                     | Q4_K_M | pp16@d32k | 275      | 259           | 1.06       | 1   |
| Qwen3-30B-A3B (MoE, offload) | Q4_K_M | pp512@d0  | 939.9    | 891.73        | 1.054      | 3   |

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

Analysis of the table (the share match, what infr's placement is):
[`../../internals/disk-streaming.md`](../../internals/disk-streaming.md),
"Qwen3-30B-A3B offload on the 16 GB card, measured".

Where each run's reading is written down:
[`../vulkan-long-context.md`](../vulkan-long-context.md), "RX 9060 XT RADV: the
2026-12-13 sweep and the 2026-12-14 deep prefill, read".

### Runs

- **Run 1 — 2026-12-13, sweep, Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B.** Shallow
  cells from `infr compare --sweep` (`pp512@d0`, `tg128@d0`, `tg64@d4k`,
  `pp4@d4k`), everything else from `infr compare --ctx 16384,32768`. The ratio
  is the one `infr compare` printed (two decimals); `load@16k` and `load@32k`
  are `pp16k@d0` and `pp32k@d0`.
  - infr: release at `b97fc69c`.
  - llama.cpp: `db11654` (`ref/llama.cpp/build-vulkan/bin/llama-bench`, Vulkan,
    static); build type not recorded.
  - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `--dev Vulkan0`
    (RX 9060 XT; `Vulkan1` is the Raphael iGPU and is not used).
  - Models: `unsloth/Qwen3-0.6B-GGUF`, `unsloth/Qwen3-1.7B-GGUF` and
    `unsloth/Qwen3-8B-GGUF`, all `Q4_K_M`, from the HF cache.
  - Commands, `-r 3`, `--config` pointing at an empty toml, `$LB` the
    `llama-bench` path above; the shallow sweep once over all three models, then
    one depth run per model:
    `infr --config <empty.toml> compare --sweep --dev Vulkan0 -r 3 --llama-bench $LB <0.6B> <1.7B> <8B>`;
    `infr --config <empty.toml> compare --dev Vulkan0 -r 3 --ctx 16384,32768 --llama-bench $LB <model>`.
  - Arm order: not recorded. Reps: `-r 3`. Ubatch: each tool's default (the raw
    output prints `ubatch: tool-default`).
  - Load: run under `gatr perf`, started once the 1-minute load was below 1.
    `/proc/loadavg` (1-, 5- and 15-minute) was read by the script at each stage,
    times +08:00; the 1-minute load at stage starts was 0.80 (shallow sweep) to
    0.28 (1.7B depth run), 0.61 at shallow sweep end, 0.29 at the 8B depth run
    start, and everything finished at 21:06:16. The load during each run was not
    logged, only at the stage starts. Spread: not recorded (the `compare` tables
    print one figure per cell, and no cell was re-run).
  - Not run: `Qwen3-0.6B`, `Qwen3-1.7B` and `Qwen3-8B` (`Q4_K_M`) `pp8k@d0`,
    `pp4k@d16k` and `pp4k@d32k`, and `ERNIE-4.5-0.3B-PT` `F16` every required
    shape — still owed (not yet measured).
- **Run 2 — 2026-12-14, `pp512@d16k` and `pp512@d32k`, v0.8.0, Qwen3-0.6B,
  Qwen3-1.7B and Qwen3-8B.** Ratios are the mean infr over the mean llama.cpp of
  the two rounds' `avg_ts`, at three decimals; the table's means are those round
  averages to one decimal.
  - infr: release build of v0.8.0 (`435af2cb`), exported with `git archive` and
    built outside the checkout, default tuning, no config.
  - llama.cpp: `ref/llama.cpp` at `db11654` (2026-11-29), Vulkan build
    `ref/llama.cpp/build/bin/llama-bench` (not the `build-vulkan` path of Run
    1); build type not recorded; flash attention at its default (auto).
  - Driver and device: Mesa 26.3.1, kernel 7.3.7-arch1-1, RADV GFX1200,
    `Vulkan0`.
  - Models: `unsloth` Qwen3-0.6B, Qwen3-1.7B and Qwen3-8B, all `Q4_K_M`.
  - Commands:
    `INFR_DEV=Vulkan0 infr bench <gguf> -p 512 -n 0 -d D -r 3 --ctx 34000 --json`
    and
    `llama-bench -m <gguf> -p 512 -n 0 -d D -r 3 -ngl 99 -dev Vulkan0 -o json`,
    all inside one
    `gatr perf --what "pp512 d16k/d32k on v0.8.0, ABBA vs llama.cpp" --expires 60`
    call, models in the order 0.6B, 1.7B, 8B and d16384 before d32768.
  - Arm order: infr, llama.cpp, llama.cpp, infr (ABBA) in each cell; round 1 is
    the first run of each tool, round 2 the second. Reps: `-r 3`.
  - Ubatch: no `-ub` passed to either tool; infr's JSON reports `ubatch` 1024,
    llama-bench's reports `n_ubatch` 512 and `n_batch` 2048.
  - Load: the script waits for the 1-minute load to fall below 1.0 before each
    run; the load at the start of each run was 0.22 to 0.81 (the 5-minute load
    fell from 1.95 to 0.70 over the window). The first run started at 14:20:14
    and the last output, the 8B d32768 round 2 `infr` run, was written at
    14:29:34. Times are +08:00.
  - `Qwen3-8B` d32768, infr: the stderr of both rounds logs
    `submit splitter ARMED` (1009 ms over 793 dispatches at 14:25:41 and 1008 ms
    at 14:28:16); no other run's stderr has the line.
  - No oracle: `Qwen3-0.6B` `pp512@d32768` — rounds disagree, no ratio.
    llama.cpp's round 1 averaged 3482.72 t/s and round 2 4330.57, a difference
    larger than the spread inside either round; an earlier run the same day,
    outside this window, read an average of 3099.34.
- **Run 3 — 2026-12-13, Qwen3-30B-A3B offload, 16 GB card.** The model (18.55
  GB, `Q4_K_M`, `unsloth/Qwen3-30B-A3B-GGUF`) does not fit the 16 GB card.
  - infr: the default automatic expert paging
    (`infr --config <empty.toml> bench <model> <shape> -r 3`,
    `INFR_DEV=Vulkan0`); tree not recorded for this run (Run 1's sweep, the same
    day, was at `b97fc69c`). infr's stderr says "MoE placement: the device
    stayed short for ... ms (16.75 GB allocatable); paging every expert layer"
    (1008 ms to 1012 ms across the runs) and "MoE pager: 48/48 expert layers
    PAGED". The VRAM expert budget it logs is 10.95 GB (`ctx=528`, the `pp512`
    runs), 11.22 GB (`ctx=145`, the `tg128` runs) and 10.41 GB (`ctx=4177`, the
    `d4096` runs); the automatically sized host tier is 15.58 GB to 15.64 GB of
    about 31.2 GB available host memory.
  - llama.cpp: `db11654` (`build: db11654 (1)`),
    `llama-bench -ngl 99 -ncmoe 12 -dev Vulkan0 -r 3`, so twelve layers' experts
    stay on the CPU. N = 12 was chosen to leave headroom on the 16 GB card.
    Probes at `-ncmoe` 4 to 16 all ran (unlogged), so running is no proof of
    fit: RADV may spill to host memory silently. The `-ncmoe 20` arm (28 of 48
    layers resident) was added on 2026-12-14 from `docs/backlog.md`, same setup
    and two rounds; its loads and raw file are not recorded.
  - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `Vulkan0`.
  - Arm order and reps: two alternated rounds of `-r 3` per shape (infr,
    llama.cpp, infr, llama.cpp); each figure is that round's mean. Ubatch: infr
    1024 (the raw output prints it); llama-bench's not recorded.
  - Load: under `gatr perf`; the 1-minute load read before each run was 0.68 to
    1.49, above the 1.0 start rule for most of the run, so re-measure at a load
    below 1 before quoting.
  - The table's `infr` and llama.cpp `-ncmoe 12` figures are round 2; round-1
    `infr` `pp512` was 675.3 t/s, not representative (one rep ran cold at 91.5
    t/s, spread 130.3%, best rep 971.6), so round 2 (925.0 to 948.0) is the
    figure to read. The ratio column is the quotient of the two printed means,
    computed here, not printed by a tool.
- **Run 4 — 2026-12-27, GLM-4.7-Flash, after the slice that bounds latent
  attention's submits.** The model's first cells here (`unsloth`, `Q2_K`, 11.3
  GB, resident). Before that slice the default `pp512` reset the card.
  - infr: `36863a1bf`, measured before that slice was rebased to land, so
    without the slices that landed just before it;
    `infr bench <gguf> --dev Vulkan0 <cell>`.
  - llama.cpp: `db11654`, `llama-bench -ngl 99 -dev Vulkan0 <cell>`.
  - Driver and device: Mesa RADV 26.3.1, kernel 7.3.7-arch1-1, `Vulkan0`.
  - Depth 0: infr, llama.cpp, infr, llama.cpp in each cell, `-r 3`; the table
    has the mean of each tool's two runs (infr 65.29 and 65.01, 91.45 and 91.52,
    52.44 and 52.73). `pp512@d16k`: one run a tool, llama.cpp `-r 3`, infr
    `-r 1` (831 s, most of it the untimed fill).
  - Ubatch: each tool's default (infr 1024, llama-bench 512).
  - Load: under `gatr perf`, 1-minute load 0.14 to 0.86 at the start of each
    depth-0 run, 0.97 and 0.76 at the deep ones.
  - Not run: `pp512@d32k`, whose untimed fill takes about an hour in infr.
