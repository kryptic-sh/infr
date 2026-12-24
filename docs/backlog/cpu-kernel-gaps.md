# CPU kernels not built: native f16/bf16 dots, wider fusion, VNNI for IQ4_XS

2026-11-10.

Each is a slice of its own.

- **AVX-512-FP16 and BF16 dots** for f16 and bf16 weights, which are widened and
  summed in f32 today. Helps prefill. Changes the summation precision, so it
  needs tolerance parity.
- **Op fusion beyond `GatedActFused` and `RmsNormAdd`:** norm into linear, and
  residual chains, so activations do not go back to DRAM. Bit-identical if the
  order of values is kept.
- **A VNNI tier for IQ4_XS** (`kernels/iq4xs.rs` stops at AVX-512BW). The
  9950X3D has VNNI and can test it.
