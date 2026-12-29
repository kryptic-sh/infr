# RDNA4's cooperative-matrix accumulate: what is unmodelled and the speed to win back

2026-12-12.

The fitted rule and its evidence are in
`docs/testing/gpu-tolerance/findings.md`, "The RDNA4 cooperative-matrix
accumulate"; it is modelled as `CoopmatUnit::Rdna4`.

**Speed to win back.** The owner chose accuracy (2026-12-12): F16 and BF16 GEMMs
take the fma path on RDNA4. On the RX 9060 XT under AMD Windows that costs
LFM3-1.7B-F16 22 to 35% of its prefill and ERNIE-0.3B-F16 16 to 48%
(`docs/perf/devices/rx9060xt-amdwin.md`, "2026-12-13"; the RADV figures are on
its own page). The target is a cooperative-matrix variant, or a faster fma GEMM,
within the fma path's accuracy on both drivers. BF16 is unmeasured. What blocks
the switch back is the accuracy diagnosis under `gemm.float_coopmat` in
[`kernel-tuning.md`](../kernel-tuning.md).

**A mixed phase inside one forward** (read from the code, not reproduced).
`prefill_is_f32_only` and `kq_f32_prefill` judge one `Graph`, which is one layer
span or one multi-GPU segment. With `gemm.kq_fma` on, a span whose Linears are
all covered runs f32 while a span with an uncovered one stays int8. A short tail
chunk beside a 512-row one has the same problem. Closing it needs a signal from
the whole forward, like `Graph::part_of_routed`.

**The model:**

- One output in each of `p331_f16` and `p331_bf16` does not match: a 2^22
  product after an accumulator of −0.01068, 31 binades below `E`. The GPU
  dropped the accumulator to 0 where the rule floors it to −Q. One sample;
  perhaps a limit on the shift.
- Not probed: f16 overflow, subnormal accumulators (the model asserts none), −0
  operands, the rule bit for bit on another driver, and the tiles
  `native_gemm_warp_f16`, `native_gemm_ab_f16`, `native_gemm_warp_bf16cm` and
  the staged K-quant ones.
- The attention tiles match in mismatch counts only, with Q zero. Compare output
  bits with a non-zero Q before the attention floor, which still sums
  `attn_flash` sequentially, uses this unit
  ([gpu-order-emulation](../plan/gpu-order-emulation.md)). A cooperative-matrix
  device of any other architecture is unmodelled.

**The flash twins (`attn_flash.fresh_acc`):**

- Their small residual is unexplained. Cheapest test, on the CPU: predict it
  with `coopmat_rdna4_dot` on the test's inputs. About -1.5e-7 to -4e-7 confirms
  the P·V sum; well short of it points at the score sum, the rounding of P to
  f16, or `exp`.
- The score sum `Q·Kᵀ` is biased the same way, but shows only where V correlates
  with the score. A test with correlated V is owed.
- No twin: head widths other than 128, the `attn_flash_warp_deq_*` and
  `attn_flash_partial_stage*` builds, `attn_flash_cm2`.
- No per-kernel precision case, and the masked-V test does not reach the
  `attn_flash_own*` or fold builds.
- `bias_gate` may fail a correct twin on a larger RDNA4 card (same doc, "What
  the twin tests can see").
