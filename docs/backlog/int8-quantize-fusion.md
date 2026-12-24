# Fuse the int8 activation quantize into its producer

2026-12-21.

Owner's priority (2026-12-21): ahead of the F16 (ERNIE) gap. Shallow decode on
the XTX is bound by per-dispatch cost: 511 dispatches and 399 barriers per
Qwen3-0.6B token, `quant_q8` alone 112 of them at about 15% of device time
(`docs/perf/vulkan-decode.md`, "Where shallow decode time goes").

- **The work:** have the kernel that produces a GEMV's input (the RMSNorm, the
  residual add) also write its int8 blocks and scales, so the separate
  `quant_q8` dispatch and its barrier go; check whether any input is still
  quantized more than once. Then the same for `rmsnorm` into the GEMV prologue
  if the first lands.
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; on Vulkan and Metal, with the
  tuning-table exposure AGENTS.md asks for if it is not a pure win.
- **Measure:** `tg128@d0` and `tg256@d16k/d32k` on Qwen3-0.6B and 8B, XTX and
  Raphael, ABBA under `gatr perf`, dispatch count before and after.
