# Where the fitted RDNA3 coopmat accumulate is untested

2026-12-09.

The fit and its figures are in `docs/testing/gpu-tolerance/findings.md`, "The
RDNA3 cooperative-matrix accumulate". `CoopmatUnit::of` applies it to every
`AmdRdna3` device, but it was fitted on the RX 7900 XTX under RADV (Mesa 26.3.1)
only. Not tested:

- **Drivers and devices:** AMD's proprietary driver, an RDNA3 iGPU. Whether the
  rule is the hardware's or comes from RADV's lowering is unknown.
- **Tiles without a case:** `native_gemm_warp_f16`, `native_gemm_ab_f16`,
  `native_gemm_warp_ab_f16`, `native_gemm_warp_bf16cm` and the staged K-quant
  `native_gemm_*`. They are assumed to share the unit's accumulate.
- **Ranges:** the fits used exponents from -22 to 10. f16 overflow, operands
  near the ends of f16's range and an f32-subnormal accumulator were not probed
  (`coopmat_rdna3_dot` asserts there is none).
- **Zeros:** no operand of -0 was measured, so its sign rule is inferred.
  Whether a zero operand's exponent (read as -14) counts toward the alignment is
  unknown; it would show only for a zero beside a large partner with a small
  accumulator.

What it would take: the missing tiles as cases in `kernel_precision.rs`, and a
run of the existing ones under AMD Windows. `radv-rdna3-float-coopmat-off` keeps
float weights off these GEMMs under RADV, so F16-operand K-quant prefill is what
depends on it there.
