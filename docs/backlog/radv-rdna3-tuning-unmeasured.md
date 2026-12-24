# RADV on RDNA3: two parameters unmeasured

2026-11-23.

On the RX 7900 XTX under RADV, `split_k.scale_by_cu` and the grouping of
`attn_split.decode_gqa_heads` run on generic defaults. Both were measured on
that card only under the AMD Windows driver (`docs/perf/vulkan-long-context.md`,
"Split-K window and tile defaults"; `docs/perf/vulkan-decode.md`).

- **The run:** pp512 and tg128, and the 16k and 32k cells, each value forced
  both ways with `INFR_TUNE`, interleaved, under `gatr perf`; then the tolerance
  gate with the winners, and a RADV row where one wins.
- **Coverage:** no model run on this driver takes `native_gemm_i8cm_kq`
  (declined there: `docs/kernel-tuning.md`), so the Int8 rows score int8 decode
  only.
