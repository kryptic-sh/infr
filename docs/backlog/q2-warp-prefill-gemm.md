# A warp prefill GEMM for `Q2_0` is parked

2026-12-26.

**Tag:** vulkan · speed · amd · bonsai

`Q2_0` and `PQ2_0` prefill takes the 64x64 `native_gemm_*` tile. The branch
`windows-9060xt/q2-warp-gemm` (`80dbc9bd3`) gives them `native_gemm_warp` tiles
behind `gemm.q2_warp@<format>`, with fresh-accumulator twins, accuracy tests and
a row `amd-proprietary-rdna4-q2-warp` for `Q2_0`.

RX 9060 XT, AMD Windows 26.11.2, Ternary-Bonsai-8B `Q2_0_g64`, 2026-12-23,
measured with a prototype of the change on `75d7209b`; final figures on the
change itself are owed:

| Cell (t/s)   | 64x64 tile | warp  | warp, fresh accumulators |
| ------------ | ---------- | ----- | ------------------------ |
| pp512@d0     | 942        | 2,576 | 2,383                    |
| pp512@d16384 | 627        | 1,079 | 1,044                    |
| pp512@d32768 | 479        | 702   | 687                      |

Prefill KL max against the CPU reference is 3.70e-5 on the 64x64 tile and the
plain warp tile, and 1.08e-5 with fresh accumulators, which is what the row
selects.

**Left:**

- Port it: the branch is from before the refactor. It changes no shader source,
  so this is host code, the build list, tuning and docs.
- The tolerance gate with the row on.
- A second review.
- Measure `PQ2_0`, speed with and without fresh accumulators.
- It could land off by default without the AMD Windows machine.
