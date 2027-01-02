# The float prefill tile's five new formats: one gate miss and the order A/B

2026-12-22 (updated 2026-12-26).

The `native_gemm_kq_fma` builds for `Q5_0`, `Q8_0`, `Q4_1`, `Q5_1` and `IQ4_NL`
landed (`60b4e837a`, [float-lineup](../plan/float-lineup.md)'s S3), and
`gemm.kq_fma` is on by default without an accelerated int8 dot (`924ea8822`),
before the gate miss below was looked at. infr-linux-9060xt owns what is left.

- **One miss on the RX 9060 XT under RADV**, seen on the tile before it landed
  (`60b4e837a`), 2026-12-22: gemma-3-1b, `gpu-float-nocoopmat-ub32` prompt 2
  prefill, kl_max 1.1535e-4 at position 115 over 1.0666e-4 (Raphael read 6.56e-5
  there). Every emulated verdict passed on Raphael, and the kernel tests passed
  on both. Not diagnosed, and not re-run on the landed commit.
- **A timed A/B of the two summation orders** (one running sum against the
  32-element runs the tile now sums); the register cost is in
  [`kernel-tuning.md`](../kernel-tuning.md), `gemm.kq_fma`.
