# What infr takes of a 2 GB card before a model is in

2026-11-30.

**Kind:** gap, measured, not attributed. Ranked above most small-card work, for
the standing goal of running any model on any hardware. Measured on the NVIDIA
MX550 (TU117, 2 GiB, a 2.24 GiB device-local heap by its driver, 620.73.04) with
a scratch probe that reads `vram()` before and after each allocation.

- **Opening one `VulkanBackend` takes about 205 MiB**, from 352 MiB at idle
  (which matches `nvidia-smi`) to 557 MiB. What it is has not been looked at:
  the staging ring, scratch buffers, query pools and the pipeline cache are the
  candidates. A test or tool that holds a second backend pays it again; the GPU
  tests price it (`hostroom::opened_room`), which does not remove it. To settle:
  `vram()` around each allocation `VulkanBackend::new_with` makes, on the MX550
  and on a large card.
- **The first weight opens a 64 MiB BDA block** (`BDA_BLOCK_MIN`) before a small
  model needs it. To try: size the first block to what the model's weights ask
  for. (The activation pool's first block, once 256 MiB, is 4 MiB now:
  [`pool-growing-blocks`](pool-growing-blocks.md).)

**What a real model had left** (`infr bench`, same day and card, while the first
activation still opened 256 MiB, so measure again): Qwen3-1.7B Q4_K_M was
refused at every context (0.16 GiB allocatable after the weights), Llama-3.2-1B
Q4_K_M clamped to 2048 tokens, and Qwen3-0.6B Q4_K_M reached 5120. These totals
were not split into the two costs above and the weights' own arena padding.
