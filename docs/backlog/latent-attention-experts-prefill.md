# GLM-4.7-Flash's experts alone take longer than llama.cpp's whole prefill

2026-12-27.

**Tag:** vulkan · perf · **Blocked on:** the
[latent attention plan](../plan/latent-attention-prefill.md), whose S2 makes
this the largest cost

On the RX 9060 XT under RADV, a 512-token prefill of GLM-4.7-Flash `Q2_K` at
depth 0 spends 370 ms in `expert_gateup` and `expert_down`; llama.cpp's whole
forward takes 269 ms. With attention free, the rest of infr's forward would give
about 1140 t/s, 0.6 of llama.cpp. The plan holds the full table and how it was
measured.

**What it would take:** profile the two ops by shape once the plan's S2 is in,
since the attention hides them today, and compare the tiles they take with those
of [`moe-gap-rx7900xtx`](moe-gap-rx7900xtx.md) and
[`vulkan-moe-dead-rows`](vulkan-moe-dead-rows.md). Whether one of those two
causes is at work here is not known.
