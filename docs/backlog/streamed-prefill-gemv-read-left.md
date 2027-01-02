# Left by a read of streamed prefill and the default decode GEMV

2026-11-13, updated 2027-01-02.

- **Streamed quantized Linear routing** goes through `quant_linear` like the
  resident one, and is verified on the RX 7900 XTX and the Raphael by
  `tests/streamed_nc_gemm.rs`. Not verified: Intel Arc; a device without int8
  dot (the fma arm only); a whole streamed model with bf16 weights; a
  non-coopmat grid past a device's real x limit (only a lowered split point, in
  `nc_gemm_split_grid_matches_unsplit`). The tiers a streamed slot skips are in
  [`float-dense-streaming-left`](float-dense-streaming-left.md).
- **`native_gemv_rm_v2.comp` ignores `caps.sg_pref`** in every variant but `reg`
  and `sg`: `Recorder::linear_native_rm_v2_at` builds the others with
  `VulkanBackend::kernel`, which pins no subgroup size. Pinning one changes the
  size they run at on AMD, so it needs a decode measurement first.
- **`native_gemm_mmq_nvfp4.comp`'s `ue4m3` uses `exp2()`**, which GLSL does not
  require to be exact.
- **Tests that cover no production code:**
  `deltanet_shared_capacity_boundaries`, the `routing_rejects_*` tests and most
  of `integrated_routing_and_bank_layout` in `tests/gemm_bench.rs`;
  `selected_profile_invariants` and `required_timing_rejects_incomplete_samples`
  in `tests/moe_id_gemv_real_dims.rs`. Nothing unit-tests the decisions of
  `native_sg_choice` or `native_rm_choice`.
