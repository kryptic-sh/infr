# aarch64: host Apple Silicon checks and `i8mm` tier

2026-11-18, updated 2026-12-30.

`a424f38bd` (`Q4_K` 2- and 8-row NEON `dotprod` multi-row tiles, `Q5_K`, and
`block32` batch family) and `3cb209d67` (remaining `Q3_K`, `Q2_K`, `IQ4_XS`,
`MXFP4`/`NVFP4`, all seven `IQ1`/`IQ2`/`IQ3` grid formats, ternary/Bonsai
formats, and ARMv8.0-A NEON 8-lane `f32`/`f16`/`bf16` dots) implemented NEON
coverage across all 49 quantized families and float dots, verified bit-identical
under `qemu-aarch64-static -cpu max`.

Open:

- **Quiet-Mac host checks** (issue 100's owner has the commands):
  - Measure `b0dbceea`'s scale hoist before and after in one process: the `Q8_0`
    batch ratio fell from 1.68 to 1.27 across two noisy CI runs, which cannot be
    attributed.
  - Run `measure_math_against_std` (`crates/infr-core/tests/math_bench.rs`) on
    macOS against Apple's `libm`.
  - Profile aarch64 prefill on host Apple Silicon to verify whether a packed
    GEMM layout is still needed after `a424f38bd`, and record before/after
    prefill and decode numbers in `docs/perf/cpu.md`.
- **Toolchain-blocked `i8mm` tier** (`crates/infr-cpu/src/simd.rs`,
  `crates/infr-cpu/src/kernels/neon.rs`): `vmmlaq_s32` is still unstable in Rust
  `stdarch`; once stabilized, verify tier parity and benchmark prefill/decode on
  `i8mm`-capable ARM64 hardware.

Dense prefill does not use the multi-row tiles yet (`q4k_tiles` in
`linear_prefill`). [cpu-packed-prefill](../plan/cpu-packed-prefill.md) plans
that and the packed layout.
