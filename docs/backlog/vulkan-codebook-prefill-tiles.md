# Without cooperative matrices, IQ2_XXS, IQ2_XS and IQ3_XXS prefill row by row

2026-12-26.

On a device without cooperative matrices (Intel Xe1, NVIDIA MX550, the Raphael
iGPU) a Linear in one of these formats has no tiled prefill GEMM
(`native_gemm_mmq_dense_spv` covers only IQ2_S and IQ3_S of the IQ2/IQ3 family)
and no multi-row GEMV (`native_mrow_spv` has no IQ1, IQ2 or IQ3 build), so every
row count runs the one-row GEMV per row. Found by reading; nothing was timed.
The IQ1 formats lack both builds too.

What it would take: multi-row or tiled builds, and IQ2_XXS and IQ3_XXS prefill
timings on those three devices. See
[`iq1-gemv-slow-mx550`](iq1-gemv-slow-mx550.md).
