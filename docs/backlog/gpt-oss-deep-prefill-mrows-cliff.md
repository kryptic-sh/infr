# gpt-oss-20b deep prefill hits an `attn_partial_mrows` cliff at d16k

2026-12-29.

**Tag:** vulkan · perf · **Blocked on:** nothing

In Run 19 of [`rx7900xtx-radv.md`](../perf/devices/rx7900xtx-radv.md)
(`7c53196e`, Mesa RADV 26.3.3, `llama.cpp` `7b923e60af` build 13368,
`--standard --ctx 16384`, `ubatch = 1024`), `gpt-oss-20b` (`MXFP4`) collapses on
deep prefill:

- `pp4k@d16k`: `449` vs `3,651` t/s (`0.123×`)
- `pg2048,256@d16k`: `318` vs `1,288` t/s (`0.247×`)

**Profile (`pp4k@d16k`):** `attn_partial_mrows_c256_g4_bda` accounts for
`83.86%` of total GPU time (`7.62s` of `9.09s`, `158.8ms/ea` across 48
dispatches) instead of routing to FlashAttention (`attn_flash_sg`) on
`head_dim = 64` + `sinks` + `ubatch = 1024` at depth 16k.

**Next:** inspect attention prefill route selection
(`crates/infr-vulkan/src/adapter/lower/attention/route.rs`) for `head_dim == 64`
with `sinks` and `ubatch = 1024` at depth 16k so large prefill chunks stay on
FlashAttention, then re-verify `seam_op_parity`, `gpu_tolerance`,
`INFR_PROF_OPS=1`, and ABBA `infr compare` at `d16k`.
