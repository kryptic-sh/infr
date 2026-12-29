# Vulkan float prefill: remaining crossovers and the wide `lm_head`

2026-12-26 (trimmed 2026-12-29).

`F32` weights with `gemm.float_coopmat = false` now route to `NcGemm::Fma` /
`NcGemm::FmaWide` past `m = 8` (`f32_small_mrow_ok`), and `gemm.fma_wide_min_m`
(`radv-rdna3-fma-wide-min-m = 9` on discrete RDNA3 RADV; default `65` kept for
small-CU iGPUs like Raphael) closes the `F16` `m = 17..64` and `F32` `m = 9..64`
crossovers on the RX 7900 XTX (`docs/kernel-tuning/gemm.md`,
`gemm.fma_wide_min_m`). What remains:

- **Float crossovers on other cards and BF16.** `gemm.fma_wide_min_m` is
  unmeasured on RX 9060 XT (RDNA4, RADV and AMDWin), Intel Xe1, and NVIDIA
  MX550, and `BF16` has no sweep.
- **A vocabulary-wide quantized `lm_head` at 2 to 4 rows** (speculative verify)
  takes the multi-row GEMV: `mmv_mrow.max_out_f` keeps it off int8, but the
  narrow band ignores the output ceiling, so the dequant GEMV runs. Metal gained
  8% by sending it to GEMM. See also
  [`mrow-tail-mixed-phase`](mrow-tail-mixed-phase.md).

What it would take: the RX 9060 XT (and Xe1 / MX550 for `gemm.fma_wide_min_m`),
plus the RX 7900 XTX for the quantized `lm_head` A/B.
