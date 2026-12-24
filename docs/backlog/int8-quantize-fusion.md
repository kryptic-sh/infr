# Fuse the int8 activation quantize into its producer

2026-12-21 (updated 2026-12-24).

Owner's priority (2026-12-21): ahead of the F16 (ERNIE) gap. Shallow decode on
the XTX is bound by per-dispatch cost: 511 dispatches and 399 barriers per
Qwen3-0.6B token, `quant_q8` alone 112 of them at about 15% of device time
(`docs/perf/vulkan-decode.md`, "Where shallow decode time goes").

- **Landed (Vulkan, RMSNorm):** `rmsnorm_q8` and `rmsnorm_wide_q8` fuse
  `quant_q8` into decode `rmsnorm` (`m == 1`, `dim % 32 == 0`) with bit-for-bit
  identical `y`, `qa`, `dact` and `sact`, gated by `rmsnorm.fuse_q8` (default
  `true`) and `rmsnorm.fuse_q8_max_dim` (default `1024`, where `rmsnorm_wide_q8`
  runs one `exact_div` iteration per thread; past 1024 a single workgroup loops
  `exact_div` serially and loses to parallel `quant_q8`, see
  `docs/perf/vulkan-decode.md`, "Fused decode RMSNorm + Q8 quantize"). Cuts
  Qwen3-0.6B from 482 to 425 dispatches and 371 to 314 barriers per token
  (+2.1% `tg128@d0` on XTX, level on Raphael).
- **Still open:**
  - Fuse `quant_q8` into the remaining producers (residual add, `silu_mul_fused`
    / gated activations) and check whether any input is still quantized more
    than once.
  - Extend `rmsnorm_q8` to `dim > 1024` if `exact_div` can be made cheap enough
    for multi-iteration single-workgroup execution (or gated on devices whose
    native division is exact).
  - Fuse `rmsnorm` into the GEMV prologue if warranted, and bring the same
    fusions to Metal.
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; tuning-table exposure if not a
  pure win.
