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
  - **S4 `m > 1` `-DQ8` ABBA benchmarks:** `silu_mul_q8`, `silu_mul_fused_q8`,
    `gelu_mul_fused_q8`, `rmsnorm_q8`, `rmsnorm_gate_q8`, and
    `hadamard_s128_q8`/`hadamard_q8` already fuse `-DQ8` into multi-row
    (`m > 1`) int8 `Linear` consumers (`mrow`, `q2_warp`, `kq_warp` `ExpInt8`,
    `untiled_int8_chunk`, `i8cm_kq`, `mmq_q4k`, and plain `!gemm_mmq_lo`
    `NcGemm::Mmq`). Bit-identity GPU parity (`m = 1, 7, 16, 64` across
    `256, 512, 1024`, plus adapter `mrow` and `!gemm.mmq_lo` `NcGemm::Mmq`
    graphs) is verified on RX 7900 XTX (`Vulkan0`) in `fused_q8_lo_parity`; only
    ABBA benchmarks remain owed.
  - Fuse `-DQ8` into multi-row `m > 1` `Attention`/`Mla` where measured
    beneficial.
  - Optionally fuse `rmsnorm` into the GEMV prologue if warranted, and bring the
    same fusions to Metal.
  - Run full ABBA `gatr perf` verification on Raphael and Qwen3-8B.
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; tuning-table exposure if not a
  pure win.
