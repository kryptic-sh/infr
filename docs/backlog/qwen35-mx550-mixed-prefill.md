# Qwen3.5-0.8B prefill mixes F32 `native_q8_0` with int8 on the MX550

2026-12-21.

On the MX550, Qwen3.5-0.8B prefill mixes F32 `native_q8_0` with Int8/b32
`gemm_mmq` on prompts 1 and 2, for `gpu` and `gpu-ub32`, with
`gemv.kq_warp_act = f32` (the default, so this is what ships). It is log-only
under `TableWithShadow`. Only the `ub32` prefill-mixed `-mx550` entry covers
part of it; `gpu` has no entry. Evidence: `gpu_seam_tolerance_qwen35` with
`INFR_TOL_REFCACHE=on` on the office-infr machine's MX550 (`Vulkan1`, NVIDIA
proprietary), 2026-12-21, passed its table and printed for `gpu` prompt 1
`FAIL: prefill [Int8]: mixed Linear data types (F32 Int8/b32; kernels: native_q8_0=F32, native_gemm_mmq_q4k_streamed=Int8/b32, native_gemm_mmq_q5k=Int8/b32, native_gemm_mmq_q6k_streamed=Int8/b32)`,
on a pre-rename build whose kernel sources equal those of the commit that added
the `exp_native_gemv_kq_warp_*` kernels, apart from the `exp_` rename and
comment-only edits.

Open: diagnose why the `q8_0` tensors take the F32 `native_q8_0` GEMV in
prefill, then route them int8 or add the entry.
