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
    `8192`) ABBA passed on `Vulkan1` (Raphael iGPU). Discrete RDNA3 under RADV
    now gates multi-row `rmsnorm_q8` off via `rmsnorm.fuse_q8_max_rows = 1`
    (`radv-rdna3-rmsnorm-fuse-q8-max-rows`, +1.9% to +9.6% across `pp2`..`pp16`
    on `Vulkan0`, while 2-CU `Vulkan1` keeps the `max` default). Still open:
    full-model tolerance gates on `Vulkan1` (iGPU), and measuring
    `rmsnorm.fuse_q8_max_rows` on other discrete GPUs (RDNA4, Arc, NVIDIA).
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
