# Vulkan streamed prefill and the default decode GEMV, 2026-11-13 read

2026-11-13.

A read-only pass over the Vulkan code the coverage list had as unread
(`streamed_prefill_gemm`, since folded into `quant_linear`
(`adapter/linear_route/quantized.rs`), `native_sg_choice`, `native_rm_choice`,
the `native_gemm_fma.comp` body, the mmq shader headers). Nothing was built or
run by it. The `native_gemv_rm_v2` finding was re-read at its site afterwards;
the rest is the reviewer's account.

- **Streamed quantised Linear routing: what is still unverified.** Since
  2026-11-15 resident and streamed quantised Linears share `quant_linear` (plan
  08 step 4), so the earlier divergences (`INFR_NO_GEMM_WARP`, the per-row GEMV
  at small m) are gone; the opt-in tiers a streamed slot skips are in
  [`float-dense-streaming-left`](float-dense-streaming-left.md). Verified on
  `Vulkan0` and `Vulkan1` by `tests/streamed_nc_gemm.rs`. Not verified: Intel
  Arc; a device without int8 dot (the fma arm only); a whole streamed model with
  bf16 weights. A non-coopmat grid past the x limit no longer leaves the tiled
  GEMM (the closed plan 13 S9: it takes `dispatch_wide`'s split, covered by
  `nc_gemm_split_grid_matches_unsplit` at a lowered split point); no grid past
  the real limit has been dispatched on a GPU.
- **Correctness, conditional, confirmed by re-reading:
  `native_gemv_rm_v2.comp`'s `VARIANT_REG` sizes `reg_part` for subgroups of at
  least 16** (`THREADS / 16u` slots, written by `gl_SubgroupID`), and
  `Recorder::linear_native_rm_v2_at` builds it with `VulkanBackend::kernel`,
  which pins no subgroup size. `gemv.variant` defaults to `reg`, so this is the
  default single-row Q4_K decode GEMV. On a device whose default subgroup size
  is below 16 the write is out of bounds. No such device is known to pass
  backend init (which demands a pinnable 32), so this is a latent assumption,
  and the kernel also ignores `caps.sg_pref`. Building it with
  `kernel_sg(..., self.sgp())` changes the subgroup size the default decode
  kernel runs at on AMD, so it needs a decode measurement first.
- **Suspected, not established:** `native_rm_choice`'s doc says large GEMVs stay
  on RM=1, while `rm_maxout` defaults to `usize::MAX`; the RM kernel is
  described as bit-identical, so this is a performance question at most.
  `native_gemm_mmq_nvfp4.comp`'s `ue4m3` uses `exp2()`, which GLSL does not
  require to be exact.
- **Tests that cover no production code** (reviewer's account):
  `deltanet_shared_capacity_boundaries`, the `routing_rejects_*` tests and most
  of `integrated_routing_and_bank_layout` in `tests/gemm_bench.rs`;
  `selected_profile_invariants` and `required_timing_rejects_incomplete_samples`
  in `tests/moe_id_gemv_real_dims.rs`. Nothing unit-tests the decisions of
  `native_sg_choice` or `native_rm_choice`, and the recorder's ignored GPU tests
  that need f16 coopmat print `skip:` and pass on a device without it.
- Read with nothing found: `streamed_prefill_gemm` (since removed),
  `native_sg_choice`, `native_rm_choice`, the `native_gemm_fma.comp` body, and
  the header blocks of the mmq shaders (not diffed against a llama.cpp
  checkout). Not reached: `matmul_native_off`, `matmul_native_splitk`,
  `matmul_native_f16a`, `matmul_native_f32a`, `dispatch_gemv_chunked`, and the
  ignored GPU test bodies in `recorder/recorder_tests/`.
