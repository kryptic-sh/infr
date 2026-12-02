# RX 9060 XT (RDNA4, 16 GB) — Mesa RADV

Performance figures recorded on this device. No full sweep has been run here
yet, so this file carries the individual measurements that exist: kernel and
tuning A/Bs, depth-shaped runs, and the rows copied out of the backlog where the
figure was first recorded. Each entry names its metric, the model or shape, the
driver version and the date, and keeps the raw number beside any ratio
(AGENTS.md, "Performance claims").

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Measurements

These figures live in the long-context topic doc; this file points at them
rather than repeating them.

- **Prefill against llama.cpp at depth:** `perf/vulkan-long-context.md`, "RX
  9060 XT" — prefill and decode at each depth, with the raw t/s.
- **ERNIE re-measured:** `perf/vulkan-long-context.md`, "ERNIE re-measured".
- **Decode attention:** `perf/vulkan-long-context.md`, "Where the time goes (RX
  9060 XT)", item 3.
- **Flash split and tile:** `perf/vulkan-long-context.md`, "The split count and
  the tile".
- **Skipping the O rescale:** `perf/vulkan-long-context.md`, "Skipping the
  rescale when no row's max moved".

### Flash prefill per-op profile

Mesa RADV 25.3.5, `main` at `07f85355`, Qwen3-1.7B Q4_K_M, pp512 at d8192,
Vulkan0, default config (the 64-row tile; `prof_pp512_d8192.run1.log`); the bm32
figure is the A/B that landed the row (release at `14549709`; between runs the
junction read 63 to 85 °C at d8192, below the card's 91 °C limit, which the
d32768 runs reached).

| Metric                         | Value                                                    |
| ------------------------------ | -------------------------------------------------------- |
| pp512 @ d8192                  | 3444.8 t/s                                               |
| device total                   | 146.0 ms                                                 |
| flash                          | bm64 `attn_flash_warp` 3.3 ms × 28 (63.9%); bm32 2.97 ms |
| `native_gemm_warp_q4k_n128_ag` | 298.8 µs × 98                                            |
