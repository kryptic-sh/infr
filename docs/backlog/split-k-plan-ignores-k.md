# The split-K plan ignores k on the 88-workgroup shapes

2026-12-31.

**Tag:** vulkan · tuning · DiffusionGemma

`split_k_plan` splits on the plain narrow-tile grid alone (`split_k.fixed_grid`
128, `split_k.min_k` 1024): at `m = 256` every `n = 2816` shape has 88
workgroups and splits 2 ways, whether `k` is 2112 or 8192.

The per-shape timings are in
[`kernel-tuning/gemm.md`](../kernel-tuning/gemm.md), "Dense projections at
`m = 256`" (`gemm_bench dense_m256_projection_bench`, RX 7900 XTX, RADV, Mesa
26.3.3): at 88 workgroups the 2-way split wins on deep-k `4096×2816` and loses
on the shallow `2112×2816` dense-FFN-down shapes and slightly on `8192×2816`,
while the 64-workgroup `2816×2048` shapes gain from their 4-way split. On
DiffusionGemma's 26B Q4_K_M (16 Q5_0 + 14 Q8_0 dense FFN down plus the Q5_0
self-conditioning down: 17 Q5_0 + 14 Q8_0 calls a step) taking the direct
`n128_ag` tile there would save roughly 0.14 ms/step and lose nothing elsewhere
in the profile; an earlier same-shape run saw a wider split-K gap on Q8_0, so
the size of the win depends on the clock and is not settled.

What is open is the rule: make `split_k_plan` k-aware (for example require the
per-split k range to stay above some depth, or raise the grid threshold to 64
workgroups with a k floor) and measure it across the Qwen3/gemma prefill shapes
`split_k.fixed_grid` was tuned on, or add a `split-k` parameter the RDNA3 RADV
row can set. Not done in S6 of
[diffusion-gemma-beyond-vulkan](../plan/diffusion-gemma-beyond-vulkan.md), which
landed the Q5_0 A_GLOBAL family and left the split plan unchanged.
