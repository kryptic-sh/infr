# Ryzen 9 9950X3D iGPU (Raphael, RDNA2, 2 CU) — Mesa RADV

Performance figures recorded on this device. No full sweep has been run here
yet, so this file carries the individual measurements that exist: kernel and
tuning A/Bs, depth-shaped runs, and the rows copied out of the backlog where the
figure was first recorded. Each entry names its metric, the model or shape, the
driver version and the date, and keeps the raw number beside any ratio
(AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Measurements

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
