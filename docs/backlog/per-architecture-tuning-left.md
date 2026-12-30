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
  `gemv_sg.width`, `attn_mrows.subgroup`, `mla.sg_width`, and the `params.glsl`
  converted families now specialize over native subgroup width (`026213273`
  removed `wave64.glsl` emulation completely, so wave64-only AMD GCN cards run
  natively at `P_SG = 64`). Still reported as `fixed` rather than per-family
  tunable parameters: `attn_split.target_chunks` (`32`, hardcoded in
  `attn_live.comp`), `attn_split.min_chunk` (`64`, host prefill chunk floor),
  `attn_split.max_chunk` (`1024`, `attn_partial.comp` stage bound),
  `attn_decode.dsw` / `attn_decode.wg` (`32` / `64`, `attn_decode.comp` —
  already specialized at `native_sg` on dispatch, fixed in the report),
  `quant_q8.blocks_per_wg` (`8`, `quant_q8.comp`), and `deltanet_seq.ncol` (`2`,
  compile-time `NCOL` in `deltanet_seq.comp`).

No threshold from this entry remains unmigrated (`MMV_MIN_ELEMS` is now
`mmv_decode.min_elems`, joining `mmv_mrow.min_elems`, `mmv_mw.min_elems`,
`gemm_warp.wide_min_grid`, `gemm_warp.bm32_max_m` / `bm16_max_m`,
`gemm.dp4a_kq_min_rows`, and `split_k.max_splits`); only measurements for tuning
rows remain open.
