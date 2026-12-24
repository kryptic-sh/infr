# The float prefill tile's five new formats are written, not finished

2026-12-22.

Branch `rdna4-linux/float-tile-32` (`81f8dc06`), to be rebased onto `main`;
infr-linux-9060xt finishes it. It is plan 16's S3: `native_gemm_kq_fma` builds
for `Q5_0`, `Q8_0`, `Q4_1`, `Q5_1` and `IQ4_NL`, inner widths that are a
multiple of 32 for the 32-element formats, and one change of summation order for
every format: 32-element partials added in order instead of one running sum over
`k`. `gemm.kq_fma` stays off by default.

With the parameter on, gemma-3-1b on the Raphael iGPU (RADV),
`gpu-float-nocoopmat`:

- one running sum: prompt 1 prefill KL 3.0716e-3 and decode 2.2785e-3 over the
  row's 1.8e-3, and prompt 2's first token 1.3613e-5 mean over the emulated
  bound of 1.0e-5;
- 32-element partials: 6.8732e-4 and 3.8060e-4, and every emulated verdict
  reached passes. That run was stopped in its last configuration.

At `81f8dc06` the gates of gemma-3-1b and Qwen3-0.6B ran on Raphael and the RX
9060 XT (2026-12-22, RADV): every emulated verdict passes on Raphael, and on the
RX 9060 XT gemma-3 misses one, `gpu-float-nocoopmat-ub32` prompt 2 prefill,
kl_max 1.1535e-4 at position 115 over 1.0666e-4 (Raphael 6.56e-5 there). The
kernel tests pass on both. **Left:** diagnose that miss; the rebase and the full
gate; a timed A/B of the two orders. On RADV the `q4k_t128` build goes from 128
to 192 VGPRs and from 3002 to 3065 instructions, which matters most on GCN,
where fewer waves then fit.
