# Large activations still overflow on Metal and in coopmat GEMMs

2026-12-26.

**Tag:** accuracy · **Blocked on:** nothing for the GEMM; a Mac for Metal

The Vulkan int8 quantizers store a block's sum as an integer (the fix, tests
`linear_large_activations_on_vulkan` and `moe_large_activations_on_vulkan` in
`seam_op_parity`). Left:

- **Metal** has no int8 activation quantizer — its decode/GEMV and row-tiled
  paths (`linear_*_body`, `GEMV_KERNEL`, `RT_KERNEL`, `MOE_WRAP`) read `f32`
  activations directly and stay safe from half overflow. Overflow past 65504 is
  limited to the four `half`-cast prefill GEMM paths: `MOE_CMM_KERNEL`
  (`linear_q4k_cmm_id*`, `linear_q6k_cmm_id*`), `CMM_KERNEL` (`linear_*_cmm` for
  quantized formats), `CMMKS_KERNEL` (`linear_*_cmm_ks`), and `HGEMM_KERNEL`
  (`linear_*_hmm`, pre-cast by `cast_f32_f16`). `CMM_F16_KERNEL`,
  `CMM_BF16_KERNEL`, and `CMM_F32_KERNEL` already stage activations as `float`
  (`simdgroup_float8x8`). None of Metal's float casts were run on hardware;
  row-level power-of-two scaling (or `float` staging) and Metal twins of the
  large-activation tests are left.
- **The cooperative-matrix GEMMs** (`native_gemm`, `native_gemm_warp`, Vulkan
  prefill) read their activations as f16, so an element past 65504 reads inf and
  the outputs NaN. The pre-cast `native_gemm_warp_*_ag` path (`store_f16` into
  `lin_a16`, where `out_f` is a multiple of 128) now has opt-in row-level
  power-of-two scaling behind `gemm.act_scale = row` (verified by
  `linear_large_activations_act_scale_row_on_vulkan`). The builds that cast in
  their own staging (`native_gemm` tiles, direct/staged warp paths, `_f16`
  builds) and flipping `gemm.act_scale` to `row` by default are still open (see
  [`coopmat-activation-scale`](../plan/coopmat-activation-scale.md)). Under
  AMD's Windows driver below RDNA4 the default is the int8 cooperative-matrix
  GEMM (`gemm_i8cm_kq`), where the shape fits its tile; it reads the integer sum
  and does not cast. `linear_large_activations_on_vulkan` (1e5 every 32nd
  element) asserts that the cells which dispatched an unscaled f16 GEMM come out
  non-finite; `F16` and `BF16` take float FMA kernels.

**Not known:** whether any real model reaches it. llama.cpp's commit `0a8b29a6`
reports activations of about 1e5 at a Mistral Small 4 expert down projection.
