# Large activations still overflow in Vulkan's cooperative-matrix GEMMs at the defaults

2026-12-26, updated 2027-01-02.

**Tag:** accuracy · **Blocked on:** nothing

The Vulkan int8 quantizers store a block's sum as an integer (the fix, tests
`linear_large_activations_on_vulkan` and `moe_large_activations_on_vulkan` in
`seam_op_parity`). Metal's half-cast prefill GEMMs scale each row by a power of
two (`row_scale_f16`), and the large-activation tests of
`crates/infr-metal/tests/parity/` (`linear_large_activations_*`,
`moe_ffn_large_activations_grouped_cmm_parity`) pass in the macOS CI job. Left:

- **Vulkan cooperative-matrix GEMMs:** S1–S4 landed (`5e58f6ae6`, `7dde14264`,
  `55c07e8fb`), adding opt-in row-level power-of-two scaling behind
  `gemm.act_scale = row` (default `off`) across the pre-cast
  (`native_gemm_warp_*_ag` via `store_f16_row` / `MmvMemo`,
  `splitk_reduce_srow`, `*_srow` epilogues) and staged (`native_gemm`,
  `native_gemm_warp`, `native_gemm_f16`, `native_gemm_warp_f16` via
  `store_f16.comp -DMAX_ONLY` and `-DACT_SCALE` `_srow` twins) paths plus CPU
  emulation (`Act::F16RowScaled`). The real-model loudness check across 25
  cached dense and MoE models (`infr_cpu::linear_tap`, recorded in
  [`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md#gemmact_scale)) found no
  dense `Op::Linear` reaching `65504` (peak `17,557.9` on `Qwen3-1.7B-Q4_K_M`
  `ffn_down`; llama.cpp's `0a8b29a6` reports `~1e5` at a Mistral Small 4 expert
  down projection, which the integer block sum already covers). Remaining on
  Vulkan:
  - **S5 timing and default flip (`gemm.act_scale = row`):** RX 7900 XTX RADV
    ABBA is recorded in
    [`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md#gemmact_scale)
    (`pp2048`/`pp512@d16384`/`d32768` within `0.5%`, `pp512` `-1.16%`/`-2.17%`,
    `pp24` `-4.62%`/`-5.52%`). Remaining: benchmark RX 7900 XTX AMD Windows
    (plus an F16 model there) and RX 9060 XT (both drivers) on `Q4_K_M` 8B and a
    small model at `pp512`, `pp2048`, 17–32 tokens, and `pp512` at 16k and 32k
    (if short prompts lose too much speed, skip the pass where input is an
    RMSNorm output). Once verified, flip `gemm.act_scale` to `row` by default.
  - **Opt-in unscaled paths** (off by default): `gemm_warp.direct_a`,
    `gemm.cm8`, `gemm.float_cm8`, and `gemv.coopvec` remain unscaled.
