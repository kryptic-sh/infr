# The Raphael iGPU's float prefill is about 19× slower than its int8 prefill, cause not found

2026-12-11.

**Kind:** open performance finding; nothing broken.

On the Raphael iGPU (`Vulkan1`, RADV with Mesa 26.3.1), gemma-3-1b-it Q4_K_M
with int8 and coopmat masked (`INFR_I8_DOT=0 INFR_COOPMAT=0`, the fp32 K-quant
tile on through `INFR_TUNE=gemm.kq_fma=true`) runs pp512 at about 24 t/s,
against about 457 t/s with the int8 dot on. The `native_gemm_kq_fma` tiles are
only about 2-4% of that run's time (the
[tolerance-by-data-type](../plan/tolerance-by-data-type.md) S10 A/B in
`docs/testing/gpu-tolerance/findings.md`, "The fp32 K-quant prefill GEMM in the
float runs"), so they do not explain the gap, and what does is not identified
yet. Owed: a read of an `INFR_PROF_OPS=1` profile of that run, including its
rows printed in seconds, to name the dominant kernels; then whether the float
lineup ([float-lineup](../plan/float-lineup.md)) has a faster kernel for them.
