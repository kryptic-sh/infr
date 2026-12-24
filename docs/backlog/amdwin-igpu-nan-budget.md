# NaN logits on the Ryzen 9 9950X3D's iGPU after the budget probe: never explained

2026-11-28.

Under the AMD Windows driver every run on that iGPU gave NaN once `0467360f`
added the memory-budget probe (bisected with `infr tune check` on ERNIE-4.5-0.3B
Q4_K_M). The probe only made three 64 MiB allocations and freed them. It now
runs on Mesa ANV with unified memory only (`budget_probe_applies`), so the
trigger is gone; the cause is not known.

The Ryzen 5 7600's iGPU, same driver version number (2.0.353), did not reproduce
it on 2026-12-08, with the probe forced on and with `INFR_POISON_UNINIT=1`.

Open: run the same check on the 9950X3D's iGPU, on current `main` and with the
probe forced on. Record the driver package: 25.10.42 is on record there, 26.11.2
on the 7600. If it is clean, delete this item. If not, it is a driver or
allocation defect that other allocation patterns could reach.
