# Multi-GPU wrappers and shader bodies, 2026-11-12: fixed, refused and left

2026-11-12.

`tp.rs`, `tp_allreduce.rs`, `tp_sem.rs`, `p2p.rs`, `ep.rs`, `pipeline.rs`,
`linear.rs`, `vkext.rs` and the non-test part of `caps.rs` were read in full for
the first time, and every in-shader weight decoder was compared with
`ggml-quants.c` (all match; the i-quant grids and sign tables were compared by
script). Refused or left:

- Pipeline refuses a second KV set (a `fork`, the MTP checkpoint) when the world
  has more than one device: an allocation cannot say which layer it belongs to.
- `INFR_F8_COOPMAT`'s GEMM casts dequantised weights to E4M3 unscaled, so most
  weights land in the format's subnormal range. It is opt-in, never validated on
  hardware, and now says so in a warning; a per-column scale undone in the
  epilogue would fix it.
- Eleven shader variants are built and never selected (`attn_partial_mrows`
  base, several `native_mmv_mw_*_sg16`), so subgroup-16 devices fall back for
  those shapes. Performance only.
- **Kernel families with no host-parity test:** the int8-activation arms of
  `native_mmv.comp` / `native_mmv_mrow.comp` for Q4_K, Q6_K and IQ4_XS; the
  `f8cm` GEMM; turbo quant / dequant on the GPU against `turbo.rs`; `quant_kv`
  against a host quantiser; `lightning_indexer`; `moe_topk` grouping.
- To measure in a quiet window: the sampler's added single-lane sort per stage-1
  workgroup (estimated at microseconds per token, not measured).
- `build.rs`'s list was checked by script (no duplicate output, no missing
  source, every referenced variant built), not read entry by entry.
- **Multi-GPU tests, 2026-11-13.** The RX 7900 XTX run on the Windows box
  included `expert_parallel_*`, `tensor_parallel_*`,
  `pipeline_matches_single_device` and `two_models_two_devices_concurrent` and
  reported them ok; whether each executed or returned early (they return early
  without enough devices) was not checked.
- **Never run:** the `copy_kv_prefix` overrides in `tp.rs`, `ep.rs` and
  `pipeline.rs` compile and were read, but running them needs a multi-GPU
  session.
