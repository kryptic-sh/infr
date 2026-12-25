# CPU kernels not built: native f16/bf16 dots and wider fusion

2026-11-10.

Each is a slice of its own.

- **AVX-512-FP16 and BF16 dots** for f16 and bf16 weights, which are widened and
  summed in f32 today. Helps prefill. Changes the summation precision, so it
  needs tolerance parity.
- **Op fusion beyond `GatedActFused` and `RmsNormAdd`:** norm into linear, and
  residual chains, so activations do not go back to DRAM. Bit-identical if the
  order of values is kept.
