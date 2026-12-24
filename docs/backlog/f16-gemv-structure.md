# F16 weights run fallback kernels at every m

2026-12-21.

ERNIE F16 on the XTX is 0.17-0.46x llama.cpp at `pp2` to `pp16`, 0.52x at
`tg128@d0` and 0.45x at `pp512@d0` (2026-12-21 standard sweep); the profile and
the routing are in `docs/perf/vulkan-decode.md`, "F16 weights on the RX 7900
XTX". Owner's order (2026-12-22): S1 before
[`int8-quantize-fusion`](int8-quantize-fusion.md), S2 and S3 after it.

- **S1, routing (decode and m=2..8):** the F16 builds of `native_gemv_bf16.comp`
  (`native_f16*`, `native_mrow_f16*`, widths from `gemv.f16_rows`) exist and
  nothing in a model run selects them. Route F16 from `float_linear` to
  `linear_native_at`, `linear_add_native_at` (m=1) and `linear_native_mrow_at`
  (m=2..8). The route must keep the old kernels where `in_f` is not a multiple
  of 32, which the recorder refuses. It must also pin these pipelines, BF16's
  included, to 8 lanes or more (32 always works on the native path), or take
  plan 10 S3's width mechanism: `native_gemv_bf16.comp` sizes `part` by `MAX_SG`
  for subgroups of 8 lanes or more, so a device that offers 4 to 32 and picks 4
  would overrun it. The BF16 cases then need a rerun. Math stays f32 but the sum
  order changes, so the F16 models' tolerance rows (ERNIE, LFM3) must hold. Then
  measure `gemv.f16_rows` 1, 2 and 4; no speed is claimed yet. Owed before that:
  the `f16_gemv_matches_its_emulation` and `chunked_f16_gemv_matches_unchunked`
  GPU tests on the XTX.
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
  look once S1 lands.
