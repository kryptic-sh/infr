# Per-kernel GEMV and GEMM cases left

2026-12-09.

- The dequantizing GEMVs other than the Q4_K and Q6_K `native_gemv_kq_*` builds
  have no per-kernel case yet, and the GEMM's route tests in
  `adapter/adapter_tests/gemm_dispatch.rs` (`KQ_FMA_BOUND`) stay as they are.
  The fp32 K-quant prefill GEMM (`native_gemm_kq_`) and `splitk_reduce` are now
  covered by `kernel_precision::kq_fma_gemm_matches_its_emulation`
  ([tolerance-by-data-type](../plan/tolerance-by-data-type.md) S10, 2026-12-11),
  retiring `nc_kq_fma_gemm_is_as_accurate_as_the_gemv` and
  `nc_kq_fma_splitk_is_as_accurate_as_the_gemv`.

  The retired `nc_kq_fma_*` tests were also the only comparison of the tile
  against the per-row GEMV; the S5d case holds the tile to its own emulation
  (`Order::SequentialFma`), so the accuracy evidence for the removal is the S7
  shadow runs, not this case.

- The `kq_gemv` cases replace the four exact tests of `tests/kq_fma_gemv.rs`
  only once they have passed on every driver those tests guard, with a planted
  fault seen to fail ([retire-exact-tests](../plan/retire-exact-tests.md), B3).
- Float GEMV variants no case reaches: `native_gemv_f16_anyk_res`,
  `native_gemv_f16_anyk_noext`, `native_gemv_f32`, `native_gemv_f32_mrow8`,
  `native_bf16_res`, the expert GEMVs on float weights (`native_idm_f16`,
  `native_idm_f16_paged`, `native_idm_bf16*`, `native_idm_f32*` and the float
  builds under `native_id_`) and the fused `e2b_*`; and `native_gemm_ab_f32`,
  `native_gemm_ab_f16` and `native_gemm_warp_ab_f16`, which are dispatched only
  by eager `one_shot` helpers outside the recorder (`matmul.rs`,
  `kernels/gemm_eager.rs`).
- GEMM builds no case reaches: the F16-operand coopmat pair
  (`native_gemm_warp_f16`, `native_gemm_warp_f16_fa`), the dense quantized and
  bf16 builds of `native_gemm_*`, `native_gemm_warp_bf16cm`, the warp quantized
  and bf16 builds; the `Q2_0` and `PQ2_0` ones, dense and warp, have cases
  (`kernel_precision::q2_gemm`). `precision_table/table.rs` lists the stems.
- A case checks that exactly one dispatch carrying math has the expected stem,
  but not that the output buffer it reads came from that dispatch; a
  `prec: None` dispatch (a split-K reduce) is not tied to the output.
- The `Dot8` order model (`DOT8_CHUNK_ORDER`, `adjacent_tree`) is RADV Mesa
  26.3.1's measured order; `measure_reduction_orders` matches it bit for bit on
  the XTX, the Raphael iGPU and Intel Xe1 (`Vulkan0`, Mesa ANV), and differs on
  NVIDIA MX550 (`Vulkan1`, proprietary 620.85.02: 50/128 outputs differ at
  k=512, 42/128 at k=4096; `float_gemv` passes there at worst 0.0029 of the
  bound, RMS 1.093x floor).
- The all-zero-block case (`Σ|t| = 0`) is never produced by the cases (the zero
  blocks are 32 wide), so that path is untested.
- The cases pin `gemv.kq_fma` and the opt-in GEMV variants (`bfab1ad7`), so a
  device's own route is judged only where a case pins that route:
  `native_gemv_f32_mo` and `native_gemv_bf16_anyk` at one shape each (512 wide),
  and the `gemv.bf16_dot`, `gemv.subgroup_rotate` and `gemv.coopvec` kernels not
  at all.
