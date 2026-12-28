# Large activations still overflow on Metal and in coopmat GEMMs

2026-12-26.

**Tag:** accuracy · **Blocked on:** nothing for the GEMM; a Mac for Metal

The Vulkan int8 quantizers store a block's sum as an integer (the fix, tests
`linear_large_activations_on_vulkan` and `moe_large_activations_on_vulkan` in
`seam_op_parity`). Left:

- **Metal** stores each block's `sum(d*q)` in half, inf from about 65520, and
  readers subtract `mm` times it, so inf or NaN spreads (read from the shaders;
  no run shows it). Its grouped expert GEMM (`Q4_K` and `Q6_K`) also casts
  activations to `half`. A Vulkan-style integer sum and twins of the two tests
  are the way.
- **The cooperative-matrix GEMMs** (`native_gemm`, `native_gemm_warp`, Vulkan
  prefill) read their activations as f16, so an element past 65504 reads inf and
  the outputs NaN. The cast is made by a `store_f16` pass into the scratch
  `lin_a16`, which the GEMM then reads, where the output count is a multiple of
  128 (`native_warp_gemm`'s `A_GLOBAL` route); the builds that take f32
  activations (the `native_gemm` tile, the direct ones) cast in their own
  staging. `Q4_K`, the most used quant, is one of them: it takes `mmq_q4k_gemm`
  only where the output count is not a multiple of 128, and a real projection's
  is, so the XTX's default prefill under RADV runs `native_gemm_warp_q4k` and
  still overflows. Under AMD's Windows driver below RDNA4 the default is the
  int8 cooperative-matrix GEMM (`gemm_i8cm_kq`), where the shape fits its tile;
  it reads the integer sum and does not cast.
  `linear_large_activations_on_vulkan` (1e5 every 32nd element) asserts that the
  cells which dispatched an f16 GEMM come out non-finite; where none of the int8
  GEMMs is taken those are, at 64 and 512 rows, `Q5_K`, `Q4_1`, `Q5_1` and
  `Q8_0` at 64 and 128 outputs and `Q4_K` at 128. `Q4_0` through
  `native_gemm_warp` read all NaN too; rows of 3000 stay finite, and `F16` and
  `BF16` take float FMA kernels. The `_f16` builds cast too (read from the
  source). A clamp in `store_f16` for that pass, and on the cast in the staging
  of the f32 builds, would be cheap but hands on a wrong value; a right answer
  needs scaled operands (from `store_f16` and the staging) or f32 ones, which is
  a new kernel build to verify and time. Metal's float casts were not run.

**Not known:** whether any real model reaches it. llama.cpp's commit `0a8b29a6`
reports activations of about 1e5 at a Mistral Small 4 expert down projection.
