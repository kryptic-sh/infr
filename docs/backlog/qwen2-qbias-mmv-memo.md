# `lower_op` clears `mmv_memo` before `Op::AddBias`

2026-12-25.

**Kind:** Vulkan performance (dispatch amortization); Plan 48 S1.

In `crates/infr-vulkan/src/adapter.rs`, `lower_op` unconditionally calls
`cx.mmv_memo.take()` before matching `op`, so every non-linear op invalidates
the cached int8 quantization of the previous activation buffer. On models with
biased Q/K/V projections (such as Qwen2), the `Op::AddBias` immediately after
`wq` and `wk` clears `mmv_memo` even though it writes only to the projection
output and never aliases `norm_out`. As a result, `norm_out` is re-quantized
to Q8 three times per layer instead of once.

**To do:** preserve `mmv_memo` across ops whose output tensor cannot alias the
memoized input tensor (starting with `Op::AddBias`), and add a unit/recorder
test asserting that a biased Q/K/V block dispatches `quant_q8` once per layer.
