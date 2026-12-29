# qwen4exp: QSA row gather, decode replay, fused HC, and pp512 speed

2026-12-30.

`qwen4exp` passes synthetic CPU and Vulkan parity
(`crates/infr-llama/tests/synthetic_qwen4exp.rs`), but its hot-path
optimizations and real-file speed checks remain open
([`models/qwen4exp.md`](../models/qwen4exp.md)):

- **Gather kept QSA rows:** gather only the at most 2051 kept K/V rows
  (`indexer_top_k + compress_ratio - 1`) instead of masking across the full
  context.
- **Decode replay:** `crates/infr-vulkan/src/adapter/eligibility.rs` refuses
  record-once decode replay whenever `Op::LightningIndexer` or
  `Op::Attention::key_bias` is present, forcing static per-step recording.
- **Fused hyper-connections:** fuse the elementwise-gated HC mix/combine chain
  (`emit_q4_hc_mix`, `Op::HyperConnectPreGated`, `Op::HyperConnectPostGated`) to
  cut per-layer dispatch and residual bandwidth.
- **Benchmarks:** run `infr compare` (`pp512` at 16k and 32k against
  `llama.cpp`) on `Qwen4-35B-A3B` with accuracy bounds held.
