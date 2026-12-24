# The GQA-folded flash tile: the RDNA4 A/B, and shapes under 64 `rows * nkv`

2026-12-04.

`attn_flash.gqa_fold` is on for discrete RDNA3 on both drivers
(`radv-rdna3-flash-gqa-fold`, `amd-proprietary-rdna3-flash-gqa-fold`; figures in
`docs/perf/vulkan-long-context.md`).

1. **A/B on the RX 9060 XT, once under RADV and once under AMD Windows.**
   Neither has run. Qwen3 0.6B, 1.7B and 8B Q4_K_M; pp8 and pp16 at d16384 and
   d32768, pp512 at d0 and d16384; one build, false/true/true/false per cell,
   `-r 3`, under `gatr perf`, `--ctx` of depth plus prompt plus 256, with
   `--set kernels.vulkan.tune.attn_flash.gqa_fold=<v>`. `infr bench` refills the
   depth for every rep, so the d32768 cells are slow. The parked few-rows row
   ([`rdna4-flash-few-rows-row`](rdna4-flash-few-rows-row.md)) sets
   `gqa_fold=true` with no A/B of that half.
2. **A grouped split-K kernel without coopmat for `rows * nkv < 64`.** The fold
   costs 23% on Qwen3-8B pp2 at 32k and 15% on Qwen3-30B-A3B pp8 at 16k, so
   those shapes stay on `attn_partial`. Also in
   [`xe1-mx550-beat-llama`](xe1-mx550-beat-llama.md), Slice 16.
