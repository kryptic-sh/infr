# F16 weights run fallback kernels at every m

2026-12-21.

ERNIE F16 on the XTX is 0.17-0.46x llama.cpp at `pp2` to `pp16`, 0.52x at
`tg128@d0` and 0.45x at `pp512@d0` (2026-12-21 standard sweep); the profile and
the routing are in `docs/perf/vulkan-decode.md`, "F16 weights on the RX 7900
XTX". Owner's order (2026-12-22): S1 before
[`int8-quantize-fusion`](int8-quantize-fusion.md), S2 and S3 after it. S1
(routing F16 decode and `m=2..8` to `native_f16*` / `native_mrow_f16*` with
pinned >=8-lane subgroups, keeping `gemv.f16_rows = 1`) has landed, leaving S2,
S3, the order-model note, and the RoPE/attn follow-up below.

- **Order model, low priority, does not block the routing:** model RADV's order
  for the two-chunk multi-row step (k > 512), which `Order::Dot8Rows` does not
  match bit for bit (`docs/testing/gpu-tolerance.md`, "F16 GEMV per-kernel
  cases"). First guess to try, untested: one chain over both chunks in
  `DOT8_CHUNK_ORDER`'s element order.
- **S2, m=9..16:** an `MR=16` band, its crossover against the FMA tile measured
  on the XTX.
- **S3, large prefill:** win `pp512` back without the coopmat accuracy loss the
  RDNA3 row avoids: either a coopmat GEMM that keeps the activations' low bits
  (unproven guess at the cause, needs the tolerance harness first), or a better
  FMA tile (wide weight loads, larger BK).
- **Also:** `rope_f16_dyn_bda` at 13.6 us and `attn_kv_dyn_bda` at 9.2 us per
  decode call, against about 3.4 us for the quantized models' fused norm+RoPE;
  look now that S1 has landed.
