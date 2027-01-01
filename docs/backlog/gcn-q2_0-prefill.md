# Q2_0 prefill on a GPU without the int8 dot runs the 64x64 `native_gemm_q2_0` tile

2027-01-02.

**Tag:** vulkan · perf · amd

`Q2_0`/`PQ2_0` prefill has three tiers on Vulkan: the dp4a `native_gemm_mmq*`
tiles (need the accelerated int8 dot), the `native_gemm_warp` Q2_0 tiles
(`gemm.q2_warp@q2_0` with `gemm_warp.enabled`, no dp4a in
`native_gemm_warp.comp`, built-in row only on RDNA3 RADV), and the 64x64
`native_gemm_q2_0`/`native_gemm_pq2_0` tile. `native_gemm_kq_fma` (the fp32
K-quant tile that defaults on where `!dot_accelerated`) does not cover `Q2_0`.
On a GPU without the int8 dot, every `Q2_0` prefill therefore runs the 64x64
tile.

Issue #248 (`@netkid4ever`, Vega 7 `RADV RENOIR`, `i8dot:n`, `main` `8990958`,
`ubatch 512`): `Ternary-Bonsai-2-2B-Q2_0` `pp2048` is `31.60` t/s against `tg64`
`21.43`, with `native_q2_0` (`130.8 s`, `68.6%`) + `native_q2_0_res` (`57.3 s`,
`30.0%`) at `98.6%` of prefill.

What it would take: add `Q2_0`/`PQ2_0` to the `native_gemm_kq_fma` coverage. The
`gemm.q2_warp@q2_0=true` option is closed: measured on the reporter's Vega 7
(`main` `8c3ff2a`), `gemm_warp.enabled=true` + `gemm.q2_warp@q2_0=true` against
`gemm.kq_fma=true` on `Ternary-Bonsai-2-2B-Q2_0` at `ub=512` was a no-op
(`pp512` `32.29` vs `32.28`, `pp2048` `32.22` vs `32.22`, `tg64` `21.49` both,
`tg64_d2048` `20.79` vs `20.78`), so a warp row is not the fix and the fp32
K-quant tile must grow `Q2_0`.
