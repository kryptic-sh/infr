# Fuse the int8 activation quantize into its producer

2026-12-21 (updated 2026-12-30).

Owner's priority (2026-12-21): ahead of the F16 (ERNIE) gap. Shallow decode on
the XTX was bound by per-dispatch cost
([`vulkan-decode.md`](../perf/vulkan-decode.md), "Where shallow decode time
goes"). The Vulkan decode producers are fused; which, and what they measured, is
in the same page's "Fused decode RMSNorm + Q8 quantize" and "Producer-Q8 fusion"
sections.

- **Still open:**
  - `rmsnorm.fuse_q8_max_dim` is `8192` (`601b33682`); `rmsnorm_q8_parity`
    (4/4), `add_rmsnorm_parity` (2/2), and `rmsnorm.fuse_q8_max_dim` (`1024` vs
    `8192`) ABBA passed on `Vulkan1` (Raphael iGPU). Still open: full-model
    tolerance gates on `Vulkan1` (iGPU), and deciding whether multi-row
    (`m > 1`) `rmsnorm_q8` on discrete cards (`Vulkan0` `pp16` −0.9% to −2.7%
    from the 256-thread non-wide `exact_div` loop) should shard or gate off
    above `m = 1` on discrete GPUs (while remaining +0.3% to +0.7% on 2-CU
    `Vulkan1`).
  - Fuse `-DQ8` into multi-row `m > 1` `Attention`/`Mla` where measured
    beneficial.
  - Optionally fuse `rmsnorm` into the GEMV prologue if warranted, and bring the
    same fusions to Metal.
  - Run full ABBA `gatr perf` verification on Raphael and Qwen3-8B
    (`rmsnorm.fuse_q8` `pp16`/`pp64`/`pp512`/`tg128` ABBA on `Vulkan0` and
    `Vulkan1` Qwen3-1.7B is recorded in
    [`vulkan-decode.md`](../perf/vulkan-decode.md); remaining `Vulkan1` Qwen3-8B
    `rmsnorm.fuse_q8` `pp64`/`pp512`/`tg128` and full multi-producer ABBA if
    warranted).
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; tuning-table exposure if not a
  pure win.
