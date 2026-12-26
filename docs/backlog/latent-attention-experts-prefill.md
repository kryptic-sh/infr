# GLM-4.7-Flash's experts alone take longer than llama.cpp's whole prefill

2026-12-27.

**Tag:** vulkan · perf · **Blocked on:** the
[latent attention plan](../plan/latent-attention-prefill.md), whose S2 makes
this the largest cost

On the RX 9060 XT under RADV, a 512-token prefill of GLM-4.7-Flash `Q2_K` at
depth 0 spends 370 ms in `expert_gateup` (252 ms, 92 dispatches of
`native_gemm_mmq_q2_k_xp`) and `expert_down` (118 ms, 46 of
`native_gemm_mmq_q3_k_xp`); llama.cpp's whole forward takes 269 ms. With
attention free, the rest of infr's forward would give about 1140 t/s, 0.6 of
llama.cpp. The plan holds the full table and how it was measured.

**What it would take:** profile the two ops by shape once the plan's S2 is in,
since the attention hides them today, also at 1024 and 2048 rows a forward: with
4 of 64 experts a token, each expert gets 32 rows on average at 512. Then
compare the tiles they take with those of
[`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md) and
[`vulkan-moe-dead-rows`](vulkan-moe-dead-rows.md). Whether one of those two
causes is at work here is not known.
