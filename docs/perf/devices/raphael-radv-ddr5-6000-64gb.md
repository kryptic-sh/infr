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

None recorded on this page.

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
