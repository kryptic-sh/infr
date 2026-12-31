# What is left of the dense projections at m = 256

2026-12-31.

**Tag:** vulkan · tuning · DiffusionGemma

S6 of [diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md)
moved the dense q/k/v/o and FFN rows from 18.89 to 17.01 ms/step on the RX 7900
XTX (RADV): the Q5_0 dense-FFN-down weights now take the A_GLOBAL warp family
(`radv-rdna3-dense-q5-0-ag`), 3.36 → 1.33 ms/step (17 steady-step calls: 16
dense FFN down + the fused self-conditioning down). The 6.5 ms f16 floor is
still 2.6× away. What the slice measured and declined is in
[`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md), "Dense projections at
`m = 256`":

- **BM=128 row tile:** bit-identical, slower on every shape but two 3% edges
  (halves the workgroup grid, doubles the fragments a warp).
- **int8 coopmat route:** flat to worse end to end on RADV (activation quantize
  ~1 ms/step; its Q5_0 win is covered by the A_GLOBAL build).
- **Q5_0 staged vs A_GLOBAL:** fixed by the row above.
- **LM head at `m = 256` (S7):** the grid swizzle and the direct Output write
  landed (see the same section); the wide BN=256 tile and the int8 route were
  measured and declined. The LM head still runs at ~7.3 ms against its 3.1 ms
  f16 floor, dequant-bound like the dense tiles (the Q4_K LM head at the same
  shape reaches 81 TF).

Open ideas not yet measured, in rough order of expected value:

1. A k-aware split-K plan or 64-workgroup split threshold:
   [split-k-plan-ignores-k](split-k-plan-ignores-k.md), ~0.14 ms/step measured
   here.
2. The Q5_0 `dqblk` (`crates/infr-vulkan/shaders/native_decode.glsl`) loads `qs`
   one byte at a time in a 32-iteration branchy loop; a vectorized load could
   cut decode ALU for Q5_0 in every dense warp tile (Q5_0 only; Q4_K's dqblk is
   already load-packed).
3. The direct A_GLOBAL tiles reach 18–53 TF at these shapes (36–60 TF on the
   wide ones), so the in-shader dequant is still the limit; a separate
   dequant-once weight pass per shape or a larger N tile with fewer accumulator
   fragments per warp are the untried directions.
