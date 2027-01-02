# Discrete Xe1: two int8 codes cost a third of the prefill speed

2026-12-29.

`intel-xe1-discrete-gemm-mmq-lo` turns `gemm.mmq_lo` on for accuracy: on an Arc
A750 `gpu_deep_tolerance_qwen3` at 8192 tokens reaches 110.6% of its
`logit_dev_max` limit with one code, and 4.2% to 6.3% with two. One code misses
the computed bounds too, in the int8 run of the deep Qwen3.5-0.8B test at the
same depth, so the row stays
([figures](../kernel-tuning/gemm.md#gemmmmq_loformat)). The reporter of issue
#208 measured the cost on an Arc A770 (v0.11.1, Mesa 26.2.4, `-r 3`),
`gemm.dp4a_kq=false` and `gemm.mmq_wide=128x64` in both arms, t/s:

| Model, shape                | One code | Two codes |
| --------------------------- | -------- | --------- |
| gemma-4-E4B `Q4_K_M`, pp512 | 1845.4   | 1100.4    |
| gemma-3-1b `Q4_K_M`, pp512  | 6994.3   | 4274.0    |
| gemma-3-1b `Q4_K_M`, pp128  | 3600.5   | 2407.2    |

Re-measured on `03b749d` (Arc A770, Mesa 26.2.4, `-r 3`; `#208`, @netkid4ever),
disabling the row with
`--set kernels.vulkan.tuning.disable=intel-xe1-discrete-gemm-mmq-lo`:
gemma-4-E2B `Q4_K_M` `pp512` `1708.0 → 2727.5 t/s` (+59.7%) and `pp2048`
`2047.3 → 3069.3` (+49.9%); Qwen3.5-0.8B `Q4_K_M` `pp512` `4437.9 → 5815.5`
(+31.0%) and `pp2048` `5092.8 → 6439.3` (+26.4%), decode within 1.2%; and 2×
A770 `expert_parallel` (gemma-4-26B-A4B `Q4_K_XL`) `pp512` `971.6 → 1090.5`
(+12.2%). The profile again puts it in the two-code matmuls
(`native_gemm_mmq_wide_q4k_128x64` `1674 → 855` ms on E2B `pp2048`).

By their profile 92% to 95% of the loss is the slower matmuls, the rest the
activation quantizer (two-code `*_q8_lo` producer fusion is now implemented for
`rmsnorm`, `add_rmsnorm`, `rmsnorm_gate`, and the `silu_mul*` / `gelu_mul*` /
`swiglu_oai_mul*` / `situ_mul*` gated activations).

**Next: a discrete Xe1 row for the joint two-code form**
([`gemm.mmq_lo_joint`](../kernel-tuning/gemm.md#gemmmmq_lo_joint): one integer
sum and one scale for both codes). It is faster on the A750, and the int8 run of
the deep Qwen3.5-0.8B test passes with it there (the float runs were not
scored). @digitaloten is running the deep gemma-3-1b and Qwen3-0.6B tests with
it. If they pass, the PR with the row was asked on #208 to bring:

- the verdicts of the three deep tests;
- `pp512` at depth 0 and 16,384 on those models, the default against the joint
  form, on one binary;
- the kernel bound test of the joint tiles on the A750.

A timing on an A770 has been asked for too. It decides whether the row covers
both cards.

**Other ideas:** `gemm.mmq_wide` off for short prompts with two codes (pp128 on
E4B, Mesa 25.0.7: 838.6 without it, 814.8 with it); two codes only for the
formats or layers that need them.
