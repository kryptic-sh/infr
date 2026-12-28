# The warp prefill GEMM for `Q2_0` is off on every device

2026-12-26.

**Tag:** vulkan · speed · amd · bonsai

`gemm.q2_warp@<format>` gives `Q2_0` and `PQ2_0` prefill the `native_gemm_warp`
tiles, and is `false` everywhere
([`docs/kernel-tuning.md`](../kernel-tuning.md), `gemm.q2_warp`, has the
prototype's figures). The GPU tests of the code as it landed
(`q2_gemm_coopmat_matches_its_emulation`,
`a_planted_q2_warp_tile_offset_or_dropped_k_block_exceeds_the_bound`,
`q2_warp_switch_flips_the_dispatched_q2_gemm`, `every_fresh_acc_twin_builds`)
have not run on any device.

**Left:**

- The row for RDNA4 under AMD Windows, `Q2_0` only, with fresh accumulators, its
  final figures and the tolerance gate with it on. `gemm.coopmat_fresh_acc` has
  no per-format qualifier, and K-quant and float weights are unmeasured with it
  on under that driver: the row needs the qualifier (the parked branch
  `windows-9060xt/q2-warp-gemm`, `80dbc9bd3`, has one), or those measured too.
- Measure speed and accuracy on the RX 7900 XTX and the RX 9060 XT under RADV.
- Measure `PQ2_0` speed, with and without fresh accumulators.
- A residual build, so that `Linear+Add` fuses, if a row turns the tiles on.
