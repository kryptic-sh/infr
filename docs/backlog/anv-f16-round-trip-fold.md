# Mesa folds an f16 round trip back to f32

2026-11-29.

**Kind:** findings left by the fix, not fixed.

Mesa's NIR treats `f2f32(f2f16(x))` as foldable to `x` unless the conversions
are marked exact, and on ANV it does fold it. GLSL has no way to mark a
conversion exact (`precise` decorates the arithmetic, not `OpFConvert`). That
broke the two-code quantizer's block-sum remainder (fixed in `edd85852`:
`quant_q8.comp`'s `-DLO` build now rounds with `f16_round`, on the bits). Seen
in an `INTEL_DEBUG=cs` NIR dump on the Raptor Lake-U iGPU; a variant with only
those two `OpFConvert`s decorated `NoContraction` kept them. Left:

- **`mlround` in `attn_partial.comp`.** It rounds the inline dequant through
  `f16vec4` so that it matches the f16 prepass bit for bit, and its comment says
  that round survives. In the NIR dump of the inline Q4_0 `attn_partial` build
  on ANV there is no `f2f16` after `d*(nib-8)`, so the round is folded there and
  the inline path can differ from the prepass (inferred, not observed). Not an
  accuracy defect: the folded value is closer to the exact dequant. No test
  shows it on that device: `attn_partial_mainline_matches_prepass` uses blocks
  with `d = 1.0`, where every value is exact in f16; `kv_addr_parity` is the
  byte-identity check that would. Fixing it means bit-op rounding in the decode
  attention loop, which needs a perf measurement and a test with non-trivial
  scales.
- **A driver that flushes f16 denormals.** `f16_round` keeps an f16 subnormal
  block sum (under 2^-14) that such a driver's `sact` store or read could flush
  to 0, so `sact + slo` would then miss it, by at most 6.1e-5 absolute.
  Theoretical: the devices that run `gemm.mmq_lo` keep f16 denormals, and a
  flushing device would flush a subnormal `dact` too.

Known issue:
[Mesa folds an f16 round trip back to f32](../known-issues.md#mesa-folds-an-f16-round-trip-back-to-f32).
