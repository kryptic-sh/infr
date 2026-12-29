# Values can now be tuned per architecture; a per-kernel subgroup width only for converted kernels

2026-11-17.

**Tag:** vulkan · detection · tuning · **Blocked on:**
[tunable-kernels](../plan/tunable-kernels.md)'s S6 onwards for per-kernel pins;
measurements for everything else

The architecture bucket (`caps::DeviceArch`, see
[`coopmat-vendor-rules-unrun`](coopmat-vendor-rules-unrun.md)) now has a second
consumer: the tuning table (`crates/infr-vulkan/src/tuning/`,
[tunable-kernels](../plan/tunable-kernels.md) S1). A row can match `vendor`,
`arch`, `driver`, `integrated`, the subgroup range, a compute-unit range or PCI
ids, and set any HOST or VARIANT parameter for that class — split counts, size
bands, rows per workgroup, which build runs. `infr tune list` names every
parameter; `infr tune show` prints which value a device runs with and why. What
a bucket was meant to buy is therefore representable for those values. Still
absent:

- **A per-kernel subgroup width.** Only the dense subgroup GEMV has a width of
  its own (`gemv_sg.width`, on the spec-constant mechanism); the curated decode
  family shares `device.sg_pref`, and every other subgroup kernel pins 32,
  `MLA_SG_WIDTH` (reported as `mla.sg_width`, fixed) or the driver's choice.
  Each conversion adds its width, which is the per-architecture table upstream
  has (`gpu_pipeline_configs`). Queued:
  [tunable-kernels](../plan/tunable-kernels.md), "Every subgroup width".
- **One threshold not yet migrated:** `MMV_MIN_ELEMS` in `adapter/choose.rs` (48
  Mi weight elements, the size gate of the m>=3 small-m prefill mrow path, below
  which the int8 GEMV's extra `quant_q8` dispatch costs more than the kernel
  saves), still a constant with no tuning parameter. It becomes one when a
  measurement on some device wants a different value. The other thresholds this
  entry listed are parameters now (`7e755dd1`): `mmv_mw.min_elems`,
  `gemm_warp.wide_min_grid`, `gemm_warp.bm32_max_m` / `bm16_max_m` (the dense
  small-tile bands), `gemm.dp4a_kq_min_rows` and `split_k.max_splits`.
- **Wave64-only hardware runs through an emulation, not a per-op table**: a
  device that cannot run its pipelines at 32 but can at 64 (AMD GCN) takes the
  wave64 path, which is decided from the subgroup range (`caps::subgroup_mode`),
  not from the bucket. See [`wave64-gcn-unverified`](wave64-gcn-unverified.md)
  for what is and is not verified.
