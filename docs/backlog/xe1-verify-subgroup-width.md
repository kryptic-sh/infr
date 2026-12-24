# On the Xe1 the 8-row Q4_K verify kernel is compiled at another subgroup width than decode

2026-12-24.

**Tag:** vulkan · accuracy · intel · **Waits for:** the refactor on `main`, then
a check on the four AMD devices

`packed_metadata_matches_scalar_exact` (`tests/mmv_q4k_meta.rs`) fails on the
Xe1 (ANV): with `mmv_o4` off and `mmv_m4` on, row 0 of 5 or 8 rows
(`native_mmv_mrow_q4k`) differs in the last bit from the same row in a run of up
to 4 (`_m4`). The MX550 passes.

- **Cause:** `linear_mmv_mrow_rows_at` and `linear_mmv_mrow_fuseq_at` build
  their pipelines with `be.kernel`, so the driver picks the width. ANV fails to
  allocate registers for the 8-row build at SIMD16 and compiles it at SIMD8,
  while `_m4` stays at SIMD16; the partial sums are added in another order.
- **Shown by:** `INTEL_DEBUG=cs`, and the test passing with both call sites on
  `kernel_sg(.., self.sgp())`.
- **Fix to make:** that pin for the builds of up to 8 rows. The test exempts
  more rows, and on the Xe1 the pin makes `_m16` 20 to 29% slower.
- **Cost at up to 8 rows** (Q4_K, 1536 and 2048 wide, 1024 outputs, two runs
  under `gatr perf`): Xe1 8-row two-output build -3% to +18% time, all others
  level; MX550 level. An integrated GPU does not take that build by default.
- **Unchecked:** the 8-row builds of the other formats, the fused-quant call
  site, AMD (where the pin may change the width, and so the sums that
  `int8_mmv_reproduces_its_order_bit_for_bit` measures), and an Arc card, which
  takes the two-output builds by default from 2048 wide.

The exact bits are the test's claim, because verify must pick the token decode
would: don't loosen it.
