# Streamed VRAM fit: verify on 16 GB hardware

2026-12-30.

The resident and streamed VRAM fit fix (`weight_arena_price`,
`WeightLoadCost::arena_bytes`, `arena_fit`, and charging
`session_layer_major_bytes` in post-load re-clamp) has been rebased onto `main`.

**What is left:** measure streamed model fit on real 16 GB hardware (e.g. an RX
9060 XT 16 GB with Qwen3.8-27B `Q4_K_M`) to confirm the KV cache is charged
before the block cache across small, mid, and default contexts without spilling
or clamping below the prompt.
