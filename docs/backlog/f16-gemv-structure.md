# F16 weights above 16 rows run fallback kernels

2026-12-21.

F16 decode and `m=2..16` now run the native GEMV builds; what they measured is
in `docs/perf/vulkan-decode.md`, "F16 weights on the RX 7900 XTX". Left: S3,
the order-model note, the `m>16` crossover, and the RoPE/attn follow-up below.

- **Crossover above 16 rows, not measured:** `m=17` and up still take the FMA
  tile; where a wider band would stop winning against it is unknown.

- **Order model, low priority, does not block the routing:** model RADV's order
  for the two-chunk multi-row step (k > 512), which `Order::Dot8Rows` does not
  match bit for bit (`docs/testing/gpu-tolerance.md`, "F16 GEMV per-kernel
  cases"). First guess to try, untested: one chain over both chunks in
  `DOT8_CHUNK_ORDER`'s element order.
- **S3, large prefill:** win `pp512` back without the coopmat accuracy loss the
  RDNA3 row avoids: either a coopmat GEMM that keeps the activations' low bits
  (unproven guess at the cause, needs the tolerance harness first), or a better
  FMA tile (wide weight loads, larger BK).
- **Also:** `rope_f16_dyn_bda` at 13.6 us and `attn_kv_dyn_bda` at 9.2 us per
  decode call, against about 3.4 us for the quantized models' fused norm+RoPE;
  look now that S1 has landed.
