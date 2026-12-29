# F16 weights: order model, large prefill and attention follow-up

2026-12-21 (trimmed 2026-12-29).

F16 decode and `m=2..16` run the native GEMV builds
(`docs/perf/vulkan-decode.md`, "F16 weights on the RX 7900 XTX"), and `m >= 17`
on discrete RDNA3 RADV now takes `FmaWide` via `radv-rdna3-fma-wide-min-m`
(`docs/kernel-tuning/gemm.md`, `gemm.fma_wide_min_m`; `m <= 16` stays on
`native_mrow_f16*`, which beats `FmaWide` 2.0x–3.7x on both RX 7900 XTX and
Raphael). Left: S3, the order-model note, and the attention follow-up below.

- **Order model, low priority:** model RADV's order for the two-chunk multi-row
  step (k > 512), which `Order::Dot8Rows` does not match bit for bit
  (`docs/testing/gpu-tolerance/findings.md`, "F16 GEMV per-kernel cases"). First
  guess to try, untested: one chain over both chunks in `DOT8_CHUNK_ORDER`'s
  element order.
- **S3, large prefill:** win `pp512` back without the coopmat accuracy loss the
  RDNA3 row avoids: either a coopmat GEMM that keeps the activations' low bits
  (unproven guess at the cause, needs the tolerance harness first), or a better
  FMA tile (wide weight loads, larger BK).
- **Also:** `attn_kv_dyn_bda` took 9.2 us per F16 decode call
  ([`vulkan-decode.md`](../perf/vulkan-decode.md), "F16 weights on the RX 7900
  XTX"), and has not been looked at.
