# Fuse the int8 activation quantize into its producer

2026-12-21 (updated 2026-12-25).

Owner's priority (2026-12-21): ahead of the F16 (ERNIE) gap. Shallow decode on
the XTX was bound by per-dispatch cost: 511 dispatches and 399 barriers per
Qwen3-0.6B token, `quant_q8` alone 112 of them at about 15% of device time
(`docs/perf/vulkan-decode.md`, "Where shallow decode time goes").

- **Landed (Vulkan decode, bit-identity verified on RX 7900 XTX `Vulkan0` and
  Raphael `Vulkan1`):**
  - `rmsnorm_q8` / `rmsnorm_wide_q8` (`39b73ec9`), gated by `rmsnorm.fuse_q8`
    (default `true`) and `rmsnorm.fuse_q8_max_dim` (default `1024`).
  - `silu_mul_q8`, `silu_mul_fused_q8`, and `gelu_mul_fused_q8` (`4d9416aa`).
  - `attn_combine_q8` and `attn_combine_live_q8` (`c227d836`).
  - Together these lifted Qwen3-0.6B Q4_K_M `tg128@d0` on RX 7900 XTX
    (`Vulkan0`, RADV Mesa `26.3.3`, `5be63609`) to **757.4 t/s** (756.2–758.3,
    `-r 5`, spread 0.3%, beating `llama.cpp`'s 746 t/s; see
    `docs/perf/vulkan-decode.md`).
- **Still open:**
  - Fuse `-DQ8` into `rmsnorm_add` / `rmsnorm_gate`, `hadamard`, and multi-row
    `m > 1` where measured beneficial.
  - Extend `rmsnorm_q8` past `dim = 1024` if `exact_div` can be made cheap
    enough for multi-iteration single-workgroup execution (or gated on devices
    with exact native division).
  - Optionally fuse `rmsnorm` into the GEMV prologue if warranted, and bring the
    same fusions to Metal.
  - Run full ABBA `gatr perf` verification on Raphael and Qwen3-8B.
- **Must hold:** bit identity of the int8 blocks and scales against `quant_q8`
  (same rounding), so no tolerance row moves; tuning-table exposure if not a
  pure win.
