# What the packed Q4_K header load left

2026-11-28.

**Kind:** coverage gaps and scoped-out work from the closed low-capability
Vulkan plan's S6 (PR 121; `kernel-tuning/gemv.md`, `mmv_mrow.q4k_packed_meta`).

`mmv_mrow.q4k_packed_meta` selects the packed-metadata twin across every Q4_K
and Q5_K `native_mmv_mrow` build (two-output, four-output, `_m4`, `_res`,
`_m16`, and `FUSE_QUANT`). It has been default `true` on every Vulkan device
since 2026-12-05, and bit-identity across all Q4_K and Q5_K builds is held by
`mmv_q4k_meta`. The device figures, the maintainer reproduction on the Raphael
iGPU under RADV and the discrete-GPU results are in
`docs/perf/vulkan-q4k-packed-meta.md`.

- **Not yet measured.** AMD integrated architectures other than RDNA2 (e.g.
  Ryzen AI parts) inherit the packed default unmeasured; an opt-out row only
  needs an alternated A/B (`INFR_TUNE=mmv_mrow.q4k_packed_meta=true|false`) if a
  device regresses.
