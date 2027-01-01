# The MoE chunk cap fires on devices whose experts take the batched f32 arm

2027-01-02.

**Tag:** vulkan · moe · amd · perf

`moe_small_m_chunk_cap` (`crates/infr-llama/src/seam/placement.rs`) holds a
model's prefill chunk at `MOE_SMALL_M_CHUNK_MAX_ROWS` (64) whenever
`!moe_experts_int8 || !moe_expert_gemm_widths_ok(...)`, and
`moe_experts_run_int8` is `caps.i8_dot && moe.int8_experts`. On a device without
an accelerated int8 dot (`dot_accelerated: false`, GCN/Vega among them) that cap
always fires, although the batched fp32 K-quant FMA expert arm is what actually
serves the chunk: `gemm.kq_fma` defaults true where `!dot_accelerated`
(`crates/infr-vulkan/src/tuning/families/gemm.rs`), `batched_kq_fma_ok`
(`crates/infr-vulkan/src/adapter/lower/moe.rs`) admits `rows > moe.small_m` and
the arm lowers to `batched_ffn_kq_fma` → `matmul_kq_fma_experts`
(`adapter/lower/moe/batched.rs`). The cap belongs to the small-m id-GEMV arm (it
was measured at 64 rows and a full chunk through it can hang the GPU), not to
this one.

Issue #248 (`@netkid4ever`, Ryzen 5 5600G iGPU, Vega 7 `RADV RENOIR`, `i8dot:n`,
`main` `8990958`): all three MoE models he ran were capped to `ubatch=64` even
with `--set device.ubatch=512`. `LFM2-8B-A1B-Q4_K_M` ABBA (`prof.ops=false`,
`r=2`): `moe.small_m=8` (batched, the default) `pp512 = 85.78` t/s
(`85.92 / 85.65`) against `moe.small_m=64` (small-m id-GEMV) `41.37`
(`41.29 / 41.45`, `-51.8%`); with `ubatch=512` capped to 64 a 512-token prompt
streams the experts eight times, and `expert_gateup` + `expert_down` are 77% of
its prefill.

What it would take: decide the cap by the arm that will serve the chunk, not by
`i8_dot` alone — a second backend fact beside `Backend::moe_experts_int8` (e.g.
"the batched/paged expert GEMM covers this model": int8 batched or the kq_fma
batched arm, with `batched_kq_fma_ok`'s tuning, dtype-block and shared-memory
conditions), read by `moe_small_m_chunk_cap`. Tests on the placement decision
(cap kept when only the small-m arm covers the model, `None` when the kq_fma
batched arm does); the Vega 7 measurement is then the reporter's to run.

Related: `mtp-moe-verify-chunking.md` (same cap in the verify path),
`kq-fma-gemm-default.md` (the parameter it now rides).
