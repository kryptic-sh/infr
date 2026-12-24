# The first weight opens a whole BDA block

2026-11-30.

**Kind:** gap, measured, not fixed; same ranking as
[`nvidia-backend-open-cost`](nvidia-backend-open-cost.md). The first weight
opens a 64 MiB BDA block (`BDA_BLOCK_MIN`), taken before a small model needs it.
The first 16 KiB activation used to open a whole 256 MiB pool block too; since
gpu-allocator 0.28 it opens a 4 MiB one
([`pool-growing-blocks`](pool-growing-blocks.md)). Measured on 2026-11-30 on the
MX550 with a scratch probe (`vram()` before and after each allocation), before
that change: 557 MiB in use after the backend opened, 621 MiB after 8 MiB of
weights, 877 MiB after a 16 KiB activation.
[`pooled-block-charge-left`](pooled-block-charge-left.md) declined pricing the
activation reserve in whole blocks on a 24 GB card; on a small card the question
is the BDA block size itself, for example sizing the first block to what the
model's weights ask for.

What it cost a real model before the pool change (`infr bench --dev Vulkan1`,
2026-11-30, the same MX550): Qwen3-1.7B Q4_K_M, a 1.1 GB file, logs "post-load
vram in use: 1.59 GiB of 2.24 GiB" and leaves 0.16 GiB allocatable, so it is
refused at every context (the smallest, 528 tokens at a 1024-row chunk, asks
0.58 GiB). Llama-3.2-1B Q4_K_M, 0.77 GB, leaves 0.45 GiB free after its weights
and clamps to 2048 tokens. Qwen3-0.6B Q4_K_M, 0.38 GB, reaches a 5120-token
context. Not split into this item's blocks, the backend's open cost and the
weights' own arena padding; the runs only read the totals.
