# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — Mesa RADV

| Row                  | Value                                                                                                      |
| -------------------- | ---------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Raphael iGPU, RDNA2, 2 CUs                                                                                 |
| Device memory        | carve-out 2048 MiB (`amdgpu` reports `VRAM RAM=2048M`); device-local heap size not recorded                |
| Host                 | Ryzen 9 9950X3D; DDR5, 2 x 32 GB at a configured 6000 MT/s (rated 4800), dual channel, 64 GB               |
| Driver               | Mesa RADV, 26.3.1 installed on 2026-12-07; the version of each entry below is in the entry or not recorded |
| OS                   | Linux (Arch), kernel 7.3.7-arch1-1 on 2026-12-07                                                           |
| Owner                | the 9950X3D PC, Linux                                                                                      |
| Last full sweep      | none                                                                                                       |

Performance figures recorded on this device. No full sweep has been run here
yet, so this file carries the individual measurements that exist: kernel and
tuning A/Bs, depth-shaped runs, and the rows copied out of the backlog where the
figure was first recorded. Each entry names its metric, the model or shape, the
driver version and the date, and keeps the raw number beside any ratio
(AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Summary table

No full sweep has been run here yet, so there is no table.

## What the table says

Nothing yet; see the summary table.

## Dated sweeps and A/Bs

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
