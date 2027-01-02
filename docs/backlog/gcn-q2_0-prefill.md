# Time `Q2_0` prefill on the fp32 tile on a GPU without the int8 dot

2027-01-02.

**Tag:** vulkan · perf · amd

`native_gemm_kq_fma` has `Q2_0`/`PQ2_0` builds, so they take it where the
K-quants do (`gemm.kq_fma`, on by default where the int8 dot is not
accelerated). Nobody has timed it on such a GPU.

Owed from the reporter of issue #248 (`@netkid4ever`, Vega 7 `RADV RENOIR`,
`i8dot:n`): `Ternary-Bonsai-2-2B-Q2_0` `pp512` and `pp2048` at `ubatch 512`,
with a profile. The baseline (`main` `8990958`) is `pp2048` `31.60` t/s against
`tg64` `21.43`, with the per-row `native_q2_0` (`68.6%`) and `native_q2_0_res`
(`30.0%`) GEMVs at `98.6%` of prefill. The tile has no residual build, so a
`Linear+Add` there runs the tile and then the add.

No tolerance gate has run with the tile on these formats on a GCN card
([`wave64-gcn-unverified`](wave64-gcn-unverified.md)).
