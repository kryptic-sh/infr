# aarch64: most weight formats have no NEON kernel

2026-11-18.

The `dotprod` tier covers Q4_K, Q6_K and Q8_0. Figures: `docs/perf/cpu.md`,
"aarch64 `dotprod` against scalar". In this order:

1. **A packed or tiled GEMM for prefill.** That prefill time goes there is
   inferred from its low gain (1.9 times, decode 8.5), not profiled.
2. **NEON kernels**, by use: Q5_K; the 32-element batch family (Q4_0, Q4_1,
   Q5_0, Q5_1, narrow Q8_0, IQ4_NL, MXFP4, NVFP4); Q3_K; Q2_K; IQ4_XS; the grid
   and ternary formats; the f32, f16 and bf16 dots.
3. **The Q4_K 2- and 8-row tiles**, which run the batch kernel row by row.
4. **An `i8mm` tier**, once `vmmlaq_s32` is stable Rust (still unstable in
   1.100).

Owed on a quiet Mac (issue 100's owner has the commands):

- `b0dbceea`'s scale hoist, before and after in one process: the Q8_0 batch
  ratio fell from 1.68 to 1.27 across two CI runs, which cannot be attributed.
- `measure_math_against_std`, for the math slices against Apple's libm.
