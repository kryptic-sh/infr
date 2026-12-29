# gpt-oss-20b `MXFP4` MoE prefill and decode trail llama.cpp on Vulkan

2026-12-29.

**Tag:** vulkan · perf · **Blocked on:** nothing

After optimizing `native_gemm_mmq_mxfp4.comp` (`BK_BLKS=2`, 128-thread
`TM=8`/`TM=4` register-blocked tile, `uvec4` activation loads, 5-word fused
`arena_word4`+`arena_word` MXFP4 block loads, and a 256-entry `KV_MXFP4_PAIR`
byte-pair LUT) and adding `native_idm_mxfp4_sg{2,4,8}` (plus `_sg16` twins) to
`native_gemv_id_multi_sg.comp` and `native_id_sg_choice`, RX 7900 XTX (RADV
NAVI31) throughput on `ggml-org/gpt-oss-20b-GGUF:MXFP4` improved sharply:

- `pp512@d0`: `2,757` -> `4,811` t/s (+74.5%; `expert_gateup` `2.07ms` ->
  `0.97ms`, `expert_down` `2.14ms` -> `0.99ms`) vs llama.cpp `5,677` t/s
- `pp4096@d16384`: `2,373` -> `3,230` t/s (+36.1%)
- `tg64@d0`: `171.1` -> `219.5` t/s (+28.3%; `native_idm_mxfp4` `37.7us` ->
  `21.5us` on `native_idm_mxfp4_sg2`, ~820 GB/s DRAM bandwidth) vs llama.cpp
  `243` t/s

**Remaining gap:**

- **Prefill (`pp512@d0`):** `expert_gateup` (`43.1%`, `0.97ms/ea`) and
  `expert_down` (`22.0%`, `0.99ms/ea`) run on scalar `dp4a` instead of
  cooperative-matrix `EXPERT_GRID` (f16 or int8 WMMA); dense Q8_0 `o_proj`
  (`4096x2880`, `16.6%`, `748us/ea`) falls back from `native_gemm_warp_q8_0`
  because `2880` is not a multiple of `128`.
- **Decode (`tg64@d0`):** `native_idm_mxfp4_sg2` is now at the DRAM bandwidth
  floor (`21.5us/ea`); remaining decode time is in `lin_vocab_out` (`16.2%`),
  dense `gemv_streamed`, and per-token launch/sync overhead.

**Next:** consider cooperative-matrix `EXPERT_GRID` for `MXFP4` (or `BN=64` warp
GEMM for `n % 128 != 0` dense Q8_0) and re-run full ABBA `infr compare` across
the `--standard --ctx 16384` matrix.
