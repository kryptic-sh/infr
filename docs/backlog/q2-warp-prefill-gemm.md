# The warp prefill GEMM for `Q2_0` is on for RDNA3 under RADV only

2026-12-26, updated 2026-12-29.

**Tag:** vulkan · speed · amd · bonsai

`gemm.q2_warp@<format>` gives `Q2_0` and `PQ2_0` prefill the `native_gemm_warp`
tiles (now including `-DUSE_RES` fused residual epilogue builds). On discrete
RDNA3 under Mesa RADV (`radv-rdna3-q2-warp`, 2026-12-29), both `@q2_0` and
`@pq2_0` are enabled after passing `q2_gemm_coopmat_matches_its_emulation` (48
cases, 1.00× floor), `bonsai_warp_prefill_plain_and_fused_res_match_cpu`, and
`gpu_seam_tolerance_bonsai2` / `gpu_seam_tolerance_bonsai2_pq2_0` with
2.27×–2.58× `pp512@d0` gains on RX 7900 XTX.

**Left:**

- The row for RDNA4 under AMD Windows, `Q2_0` only, with fresh accumulators, its
  final figures and the tolerance gate with it on. `gemm.coopmat_fresh_acc` has
  no per-format qualifier, and K-quant and float weights are unmeasured with it
  on under that driver: the row needs the qualifier (the parked branch
  `windows-9060xt/q2-warp-gemm`, `80dbc9bd3`, has one), or those measured too.
- Measure speed and accuracy on the RX 9060 XT under RADV (and `PQ2_0` with
  fresh accumulators on RDNA4).
