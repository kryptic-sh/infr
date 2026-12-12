# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — Mesa RADV

| Row                  | Value                                                                                                      |
| -------------------- | ---------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                 |
| Device memory        | carve-out 2048 MiB (`amdgpu` reports `VRAM RAM=2048M`); device-local heap size not recorded                |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB               |
| Driver               | Mesa RADV, 26.3.1 installed on 2026-12-07; the version of each entry below is in the entry or not recorded |
| OS                   | Linux (Arch), kernel 7.3.7-arch1-1 on 2026-12-07                                                           |
| Owner                | the 9950X3D PC, Linux                                                                                      |
| Last full sweep      | none; `Qwen3-0.6B` shallow cells only, 2026-12-12 at `c3367895`; llama.cpp `89a6a470`                      |

Performance figures recorded on this device. No full sweep has been run here yet
(the 2026-12-12 attempt measured only the `Qwen3-0.6B` shallow cells), so this
file carries the individual measurements that exist: kernel and tuning A/Bs,
depth-shaped runs, and the rows copied out of the backlog where the figure was
first recorded. Each entry names its metric, the model or shape, the driver
version and the date, and keeps the raw number beside any ratio (AGENTS.md,
"Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Summary table

Not a full sweep: the 2026-12-12 run measured one model and the shallow cells
only (`infr compare --sweep --dev Vulkan1 -r 3`, infr release at `c3367895`,
llama-bench `89a6a470`, Mesa 26.3.1 RADV; the 1-minute load was 0.73 at the
start and 0.81 after). The `diff` column is `(infr / llama.cpp - 1)` from the
ratio `infr compare` prints (two decimals). **Not measured: `Qwen3-1.7B`,
`Qwen3-8B` and `Qwen3-30B-A3B`, and every depth cell (`@16k`, `@32k`, context
loads, replies at depth, short turns, whole turns) for all four models.** The
rest of the run could not start; see the 2026-12-12 section.

| Model      | Quant  | Shape      | infr | llama.cpp | diff |
| ---------- | ------ | ---------- | ---: | --------: | ---: |
| Qwen3-0.6B | Q4_K_M | pp512      |  555 |       640 | -13% |
| Qwen3-0.6B | Q4_K_M | tg128      |   69 |        67 |  +3% |
| Qwen3-0.6B | Q4_K_M | tg64@d4096 |   38 |        41 |  -7% |
| Qwen3-0.6B | Q4_K_M | pp4@d4096  |   24 |        91 | -74% |

## What the table says

- **`pp4@d4096`, the multi-turn ingest, is the large gap**: 24 against 91 t/s
  (-74%), where the other three cells are within -13% to +3%.
- Decode is at parity (`tg128` +3%, `tg64@d4096` -7%) and `pp512` is -13%.
- Four cells on one model say nothing about the other models or about depth.

## Dated sweeps and A/Bs

### 2026-12-12 sweep: `Qwen3-0.6B` shallow cells

Raw file (not in the repository):
`~/.cache/infr-sweep-2026-12-12/out/Vulkan1-q06.sweep.txt` on this machine.

- **Builds:** infr release at `c3367895`; `llama-bench` from `ref/llama.cpp` at
  `89a6a470` (Vulkan, static).
- **Device and driver:** `--dev Vulkan1` (Ryzen 9 9950X3D iGPU), Mesa
  26.3.1-arch1.3 RADV; kernel at the run not recorded.
- **Model:** `unsloth/Qwen3-0.6B-GGUF:Q4_K_M`, `sha256` checked.
- **Command**, `-r 3`, under one `gatr perf` lock:

  ```sh
  infr compare --sweep --dev Vulkan1 -r 3 --llama-bench <llama-bench> \
    unsloth/Qwen3-0.6B-GGUF:Q4_K_M
  ```

- **Load:** 1-minute load 0.73 at the start of the run, 0.81 after it.
- **Table:** the summary table above, copied from that file: `pp512` 555 vs 640
  t/s (0.87x), `tg128` 69 vs 67 (1.03x), `tg64@d4096` 38 vs 41 (0.93x),
  `pp4@d4096` 24 vs 91 (0.26x), infr against llama.cpp.
- **Not measured, and why.** The `Qwen3-0.6B` depth run, the `Qwen3-1.7B`
  shallow and depth runs and the `Qwen3-8B` shallow run were queued after this
  one and each gave up waiting for the `gatr perf` lock to drain (exit 4, other
  sessions' jobs still running), so none of them ran; `Qwen3-30B-A3B` was never
  queued. The queue log ends there; the session that ran it says it was stopped
  for low compute mode, which the logs do not show. What remains is in
  `docs/backlog.md`, `B-TUNABLE-KERNEL-SHAPES`: the three other models, and the
  0.6B depth cells at 16k with `-r 1` (a 32k run is reported to have timed out
  on this iGPU).

### 2026-12-10: `exl3_mmv.fuse_had` on this device (switch added in `b6092a70`)

Copied from `docs/backlog.md`, `B-EXL3-NATIVE-SPEED`. `Qwen3-0.6B-exl3` (3.0
bpw), switch `--set kernels.vulkan.tune.exl3_mmv.fuse_had=false|true` (added by
`b6092a70`; the build the A/B ran on is not recorded), two ABBA blocks
(`false, true, true, false` twice, so 4 runs per arm per cell), `-r 3` each,
under `gatr perf`, 1-minute load 0.51 at the start and 0.31 at the end, Mesa
26.3.1 RADV, `Vulkan1` (2 CUs). The entry does not record the exact `infr bench`
command line. Means, with [min to max], `t/s`; the ratio is `true / false`:

| Cell             | `fuse_had=false` | `fuse_had=true`  | `true/false` |
| ---------------- | ---------------- | ---------------- | ------------ |
| EXL3 tg128       | 8.66 [8.66-8.67] | 7.62 [7.61-7.62] | 0.879        |
| EXL3 tg128@d4096 | 7.85 [7.85-7.86] | 6.97 [6.97-6.97] | 0.888        |

The fold loses 11% to 12% of decode here, so the switch stays `false` on this
device (it is the default; the only row that sets `true` is
`radv-rdna3-exl3-fuse-had`, for discrete RDNA3). The RX 7900 XTX's figures,
which win, are on [`rx7900xtx-radv.md`](rx7900xtx-radv.md).

### Flash row floor `attn_flash.min_rows`, 24 against 8 (2026-12-07)

The row `radv-igpu-flash-min-rows` (`attn_flash.min_rows` = 24 on every RADV
iGPU) was deleted on 2026-12-07: 8, the default, wins on this iGPU and on the
Ryzen 5 7600's
([`raphael-radv-ddr5-5600-32gb.md`](raphael-radv-ddr5-5600-32gb.md)). The
figures below were measured by the session that owns this page and reported to
the session that made the change; there is no raw file in the repository.

Setup: release build of `06b9254d` (`main` plus chat-only changes), Mesa 26.3.1
RADV, kernel 7.3.7, Vulkan1 = Ryzen 9 9950X3D iGPU (`RAPHAEL_MENDOCINO`), under
`agent-lock perf` at load 0.03 to 0.62. Command, with `P` in {8, 16}:

```sh
INFR_DEV=Vulkan1 INFR_TUNE=attn_flash.min_rows={24,8} infr bench unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p P -n 0 -d 8192 -r 3 --json
```

Three alternated pairs per shape, in the orders `24 8`, `8 24`, `24 8`. Dispatch
profile-checked: `24` runs `attn_partial_bda` and `attn_combine`, `8` runs
`attn_nc_fa_hd128_g2`. Each figure is one run's `avg_ts`; the ratio is `8` over
`24`.

| Cell       | `24` t/s per run      | mean  | `8` t/s per run       | mean  | `8` vs `24` |
| ---------- | --------------------- | ----- | --------------------- | ----- | ----------- |
| pp8 d8192  | 17.49 / 17.47 / 17.55 | 17.50 | 17.91 / 17.90 / 17.93 | 17.91 | +2.3%       |
| pp16 d8192 | 35.92 / 35.83 / 36.03 | 35.93 | 42.45 / 42.34 / 42.42 | 42.40 | +18.0%      |

The ranges do not overlap at either shape. The row's own evidence (2026-12-03,
`7a706517`, one pair per shape, before `attn_nc_fa`'s two-head build: pp8 14.7 →
10.6 and pp16 31.6 → 24.4 t/s for 8 against 24) no longer holds.

## Earlier point measurements

### Streaming under `INFR_VRAM_LIMIT`

Measured 2026-12-02 under Mesa RADV 26.3.1 (commit `a38dcb82`), Qwen3-8B Q6_K at
`INFR_VRAM_LIMIT=3g`, no `--ctx`: the default context opened at 3592 tokens,
streaming, and four tokens decoded (before the fix the run was refused).

### LLC sweep

Measured 2026-12-02; Mesa RADV, driver version not stated in the source.

- `device.llc_bytes`: 463,621 bytes.
- Knee at 0.44 MiB (six runs 0.33 to 0.41 MiB); it moves within its shallow step
  between 0.25 and 0.6 MiB.
- 198 GB/s in cache against 64 GB/s from memory.
- 57 sizes from 0.06 to 1024 MiB in 0.90 s.
- Two-step curve: about 190 GB/s up to 0.25 MiB, then about 85 to 90 GB/s from
  0.7 to 1.4 MiB, then 63 GB/s from 2.8 MiB. The knee rule takes the first drop.

### Streamed quantised decode

Entry dated 2026-11-15; driver not stated in the source. Qwen3-1.7B Q4_K_M on
`Vulkan1`: streamed decode went from 9.3 to 26.9 t/s, against 27.5 t/s resident.

### No-coopmat prefill tier

iGPU campaign figure, not re-measured since 2026-11-10; driver not stated in the
source. Prefill on the iGPU reads pp 11–200 tok/s against thousands on the dGPU.
