# Fuse the int8 activation quantize into its producer

2026-12-21 (updated 2026-12-26).

Owner's priority (2026-12-21): ahead of the F16 (ERNIE) gap. Shallow decode on
the XTX was bound by per-dispatch cost
([`vulkan-decode.md`](../perf/vulkan-decode.md), "Where shallow decode time
goes"). The Vulkan decode producers are fused; which, and what they measured, is
in the same page's "Fused decode RMSNorm + Q8 quantize" and "Producer-Q8 fusion"
sections.

- **Still open:**
  - The wide Q8 rmsnorm build changes `y` bits against the unfused route
    ([`rmsnorm-q8-wide-sum-order`](rmsnorm-q8-wide-sum-order.md)).
  - `rmsnorm.fuse_q8_max_dim` stays `1024`: run `rmsnorm_q8_parity`,
    `add_rmsnorm_parity` and the full-model tolerance gates on `Vulkan1` (iGPU),
    and ABBA under `gatr perf` there, to decide whether to raise it past 1024.
    The sharded wide builds are measured on `Vulkan0` only.
  - Fuse `-DQ8` into multi-row `m > 1` `Attention`/`Mla` where measured
    beneficial.
  - Optionally fuse `rmsnorm` into the GEMV prologue if warranted, and bring the
    same fusions to Metal.
  - Run full ABBA `gatr perf` verification on Raphael and Qwen3-8B.
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; tuning-table exposure if not a
  pure win.
