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

- **A per-kernel subgroup width for remaining unconverted/fixed kernels.**
  `gemv_sg.width`, `attn_mrows.subgroup`, and the `params.glsl` converted
  families now specialize over native subgroup width (`026213273` removed
  `wave64.glsl` emulation completely, so wave64-only AMD GCN cards run natively
  at `P_SG = 64`); `attn_split.*`, `mla.sg_width`, and `quant_q8.blocks_per_wg`
  are still reported as `fixed` rather than per-family tunable parameters.
- **One threshold not yet migrated:** `MMV_MIN_ELEMS` in `adapter/choose.rs` (48
  Mi weight elements, the size gate of the m>=3 small-m prefill mrow path, below
  which the int8 GEMV's extra `quant_q8` dispatch costs more than the kernel
  saves), still a constant with no tuning parameter. It becomes one when a
  measurement on some device wants a different value. The other thresholds this
  entry listed are parameters now (`7e755dd1`): `mmv_mw.min_elems`,
  `gemm_warp.wide_min_grid`, `gemm_warp.bm32_max_m` / `bm16_max_m` (the dense
  small-tile bands), `gemm.dp4a_kq_min_rows` and `split_k.max_splits`.
