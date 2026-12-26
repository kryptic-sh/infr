# Discrete Xe1: two int8 codes cost a third of the prefill speed

2026-12-29.

`intel-xe1-discrete-gemm-mmq-lo` turns `gemm.mmq_lo` on for accuracy: on an Arc
A750 `gpu_deep_tolerance_qwen3` at 8192 tokens reaches 110.6% of its
`logit_dev_max` limit with one code, and 4.2% to 6.3% with two. The reporter of
issue #208 measured the cost on an Arc A770 (v0.11.1, Mesa 26.2.4, `-r 3`),
`gemm.dp4a_kq=false` and `gemm.mmq_wide=128x64` in both arms, t/s:

| Model, shape                | One code | Two codes |
| --------------------------- | -------- | --------- |
| gemma-4-E4B `Q4_K_M`, pp512 | 1845.4   | 1100.4    |
| gemma-3-1b `Q4_K_M`, pp512  | 6994.3   | 4274.0    |
| gemma-3-1b `Q4_K_M`, pp128  | 3600.5   | 2407.2    |

By their profile 92% to 95% of the loss is the slower matmuls, the rest the
activation quantizer (two-code `*_q8_lo` producer fusion is now implemented for
`rmsnorm`, `add_rmsnorm`, `rmsnorm_gate`, and the `silu_mul*` / `gelu_mul*` /
`swiglu_oai_mul*` / `situ_mul*` gated activations).

**To try:** the joint two-code form
([`gemm.mmq_lo_joint`](../kernel-tuning/gemm.md): one integer sum and one scale
for both codes); `gemm.mmq_wide` off for short prompts with two codes (pp128 on
E4B, Mesa 25.0.7: 838.6 without it, 814.8 with it); two codes only for the
formats or layers that need them; and whether one code meets the computed bounds
once Xe1 switches to them.
