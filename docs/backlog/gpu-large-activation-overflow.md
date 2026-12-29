# Large activations still overflow on Metal and in coopmat GEMMs

2026-12-26, updated 2026-12-30.

**Tag:** accuracy · **Blocked on:** nothing for the GEMM; a Mac for Metal

The Vulkan int8 quantizers store a block's sum as an integer (the fix, tests
`linear_large_activations_on_vulkan` and `moe_large_activations_on_vulkan` in
`seam_op_parity`). Left:

- **Metal** has no int8 activation quantizer — its decode/GEMV and row-tiled
  paths (`linear_*_body`, `GEMV_KERNEL`, `RT_KERNEL`, `MOE_WRAP`) read `f32`
  activations directly and stay safe from half overflow. Overflow past 65504 is
  limited to the four `half`-cast prefill GEMM paths: `MOE_CMM_KERNEL`
  (`linear_q4k_cmm_id*`, `linear_q6k_cmm_id*`), `CMM_KERNEL` (`linear_*_cmm` for
  quantized formats), `CMMKS_KERNEL` (`linear_*_cmm_ks`), and `HGEMM_KERNEL`
  (`linear_*_hmm`, pre-cast by `cast_f32_f16`). `CMM_F16_KERNEL`,
  `CMM_BF16_KERNEL`, and `CMM_F32_KERNEL` already stage activations as `float`
  (`simdgroup_float8x8`). None of Metal's float casts were run on hardware;
  row-level power-of-two scaling (or `float` staging) and Metal twins of the
  large-activation tests are left.
- **Vulkan cooperative-matrix GEMMs:** S1–S4 landed (`5e58f6ae6`, `7dde14264`,
  `55c07e8fb`), adding opt-in row-level power-of-two scaling behind
  `gemm.act_scale = row` (default `off`) across the pre-cast
  (`native_gemm_warp_*_ag` via `store_f16_row` / `MmvMemo`,
  `splitk_reduce_srow`, `*_srow` epilogues) and staged (`native_gemm`,
  `native_gemm_warp`, `native_gemm_f16`, `native_gemm_warp_f16` via
  `store_f16.comp -DMAX_ONLY` and `-DACT_SCALE` `_srow` twins) paths plus CPU
  emulation (`Act::F16RowScaled`). Remaining on Vulkan:
  - **T0 real-model loudness check:** run `infr_cpu::linear_tap` on CPU for the
    largest input of each `Linear` (above all `ffn_down` and attention output)
    across Gemma 3, `gpt-oss-20b`, Qwen3, and Mistral 3 to record a table in the
    topic doc and check whether any dense `Linear` reaches `>= 65504` in
    practice (llama.cpp's `0a8b29a6` reports `~1e5` at a Mistral Small 4 expert
    down projection, which the integer block sum already covers).
  - **S5 timing and default flip (`gemm.act_scale = row`):** benchmark RX 7900
    XTX and RX 9060 XT (both drivers) on `Q4_K_M` 8B and a small model at
    `pp512`, `pp2048`, 17–32 tokens, and `pp512` at 16k and 32k, plus an F16
    model on RX 7900 XTX Windows (if short prompts lose speed, skip the pass
    where input is an RMSNorm output). Once verified, flip `gemm.act_scale` to
    `row` by default and remove `takes_coopmat_gemm` and the Vulkan part of this
    item.
  - **Opt-in unscaled paths** (off by default): `gemm_warp.direct_a`,
    `gemm.cm8`, and `gemv.coopvec` remain unscaled.
