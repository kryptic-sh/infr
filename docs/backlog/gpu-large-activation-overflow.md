# GPU kernels overflow f16 on large activations

2026-12-26.

**Tag:** accuracy · **Blocked on:** nothing

A defect of the Vulkan and Metal kernels, not of one model. `quant_q8.comp` and
the fused `-DQ8` producers store a 32-element block's `sum(d*q)` in f16, which
is inf from about 65520: a same-sign block averaging about 2048, or one lone
value of that size. Readers compute `- mm*sact`, so inf or NaN spreads.

The paths below come from reading the shaders; no GPU run has shown the
overflow.

- **Affected:** batched resident experts (`Q4_K` dense blocks; `Q5_K`, `Q4_1`,
  `Q5_1` dense and lone), paged batched experts (all four; `paged_moe.rs` uses
  the plain quantizer, never the outlier build), `native_mmv_id_multi` (`Q4_K`
  only), and dense int8 GEMV/GEMM for formats with a block minimum.
- **Safe from the block sum:** one-row resident expert decode, `Q8_0`, `Q6_K`
  and `Q4_0`. Not safe otherwise: `Q6_K` experts still take Metal's grouped
  `half` GEMM, and dense prefill can take the f16 cast below.
- **Separate:** `native_gemm_warp` casts prefill activations to f16, and Metal's
  grouped expert GEMM (`Q4_K` and `Q6_K`) to `half`.

Preferred fix: store the integer code sum as `int16_t` (same buffer size; f16 is
exact only to 2048) and have the reader compute `dact*(dl*dp - mm*sum)`, with
care for the `-DHI` sign bit and `-DLO`'s `slo`. It moves output bits, so the
tolerance rows rerun.

Tests to start from: `moe_large_activations_on_the_cpu` (`seam_op_parity`) holds
the CPU path; its Vulkan and Metal twins come with the fix.

**Not known:** whether any real model reaches it. llama.cpp's commit `0a8b29a6`
reports activations of about 1e5 at a Mistral Small 4 expert down projection.
