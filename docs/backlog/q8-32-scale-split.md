# The 32-element activation path is not split

2026-11-18.

**Tag:** cpu · accuracy · **Kind:** open

`quantize_q8_32` (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, MXFP4, NVFP4, Q2_0, and Q8_0
at a width that is not a multiple of 256) has one scale per 32 elements and no
split. Its blocks are small enough that the first token's outliers cost less
(gemma-3-1b's position 0 is at KL 2e-4 to 7e-4), but its row-0 local error is
still about twice the other rows' (gemma's Q5_0 projections: 1.6e-2 against
8e-3). The same split would apply (a one-block `Q8x32` part per split block).
Not measured on a model whose 32-block weights meet a large first-token outlier.
