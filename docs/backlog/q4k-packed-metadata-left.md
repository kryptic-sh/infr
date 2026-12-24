# What the packed Q4_K header load left

2026-11-28.

**Kind:** coverage gaps and scoped-out work from plan 12's S6 (PR 121;
`kernel-tuning.md`, "The RX 580 fork's contributions").

`mmv_mrow.q4k_packed_meta` selects the packed-metadata twin of the Q4_K
four-output int8 decode GEMV (`native_mmv_mrow_q4k_o4`, `_o4_m4`, `_o4_m4_res`).
It has been default `true` on every Vulkan device since 2026-12-05. The device
figures, the maintainer reproduction on the Raphael iGPU under RADV and the
discrete-GPU results are in `docs/perf/vulkan-q4k-packed-meta.md`.

- **Not yet measured.** AMD integrated architectures other than RDNA2 (e.g.
  Ryzen AI parts) inherit the packed default unmeasured; an opt-out row only
  needs an alternated A/B (`INFR_TUNE=mmv_mrow.q4k_packed_meta=true|false`) if a
  device regresses.
- **Builds without a twin.** The FUSE_QUANT builds (`mmv_mw.fuse_quant`, off by
  default), the two-output builds and the rows-past-8 `_m16` build read the
  header as before. Q5_K shares the six-bit scale layout (`wb_k4()` serves both)
  and has no twin either. Each would need its own bit-identity check and a
  measurement on a device it reaches.
