# Turn `gemm.kq_fma` on for GCN cards

2026-12-29.

A GCN card has no packed int8 dot and no cooperative matrix, so with
`gemm.kq_fma` off its K-quant prefill falls to the one-row GEMV (`native_q4k`,
`native_q6k`). Measured by the reporter of issue #207 on a Renoir (Vega 7, RADV,
Mesa 25.0.7, build `617cbb4`), pp512 in t/s, off to on:

| Model                        | Off  | On   | Reps |
| ---------------------------- | ---- | ---- | ---- |
| gemma-4-E4B `Q4_K_M`         | 9.8  | 91.7 | 3    |
| gemma-4-26B-A4B UD-`Q4_K_XL` | 12.0 | 20.4 | 2    |

The replies read right with it on, which is no accuracy check. `gemv.kq_fma` is
already on there by its default rule.

**Next:** the tolerance gate on `kernels.vulkan.force_wave64` with
`kernels.vulkan.i8_dot` off, gemma-3 included: its FloatNoCoopmat row reopened
with the tile's earlier sum over k, and the current order has no recorded full
gate. Then a row in `table.toml`, and word on the issue.

**After that:** in the 26B-A4B profile with it on, the expert kernel
`native_idm_q4_0` takes 83.3% of the device time. It has no fast float build for
cards without int8 dot.
