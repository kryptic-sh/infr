# What the pool's growing blocks leave open

2026-12-07.

The pool (`heapr` over `heapr_vulkan`, since plan 36's S2) sizes each memory
type's next shared block from `MIN_DEVICE_BLOCK` / `MIN_HOST_BLOCK`, doubling up
to `MAX_DEVICE_BLOCK` / `MAX_HOST_BLOCK` (`crates/infr-vulkan/src/pool.rs`), the
schedule gpu-allocator 0.28 had; a block is capped at its heap, and the
activation cache that keeps the churn away is `kernels.vulkan.act_recycle_mib`
(`crates/infr-vulkan/src/recycle.rs`, `docs/config.md`). What is open here (the
growth that sizes a block past its request near the budget) is plan 36's S4
(block policy near the budget, and trimming the retained last block). S4c now
sizes a refused block-opening request to the request itself (plan 36, S4c; the
MX550 run that decides the reserve is still owed, and
[`pool-fit-request-untracked`](pool-fit-request-untracked.md) lists what it
leaves open).

Measured with `INFR_PROF_VRAM=1 infr bench <gguf> --pg 4096,64 -r 1`, Qwen3-0.6B
and gemma-3-1b-it Q4_K_M: open pool blocks went from 320 to 8 MiB on the MX550
(`Vulkan1`, NVIDIA 620.85.02) and from 384 to 12 MiB on the Xe1 (`Vulkan0`,
ANV), the sub-allocated bytes unchanged. Without the cache a forward opened and
destroyed 5 blocks on Qwen3.5-0.8B and 3 on gemma3-1b on the Xe1 (2 to 5% of
prefill).

Open:

- **Behaviour that is new and not a bug:** the pool gives a request its own
  block when it is larger than the type's current block size, so while few
  blocks are open a pooled buffer below `DEDICATED_MIN` but above the current
  block gets its own `VkDeviceMemory`, freed when it drops. The guard charges it
  as `Commit::Own` (a personal block).
- **Not measured:** the RX 7900 XTX and Raphael (where the old blocks were a far
  smaller share of the heap) and any Windows driver; and whether a workload that
  allocates many such mid-size pooled buffers at once comes near
  `maxMemoryAllocationCount` or pays for the extra allocations in time. The
  cache's throughput effect is measured on the Xe1 and the MX550 only.
- **Not covered by any test of the cache:** a buffer with an allocation of its
  own (a dedicated one, or a pooled request larger than the block its type would
  open; the cache does not hold them, since each holds a whole `VkDeviceMemory`
  and the budget is for the small transient set), and every non-`Activations`
  usage. A unified-memory spill decision with held bytes in a retained block
  (where freeing the cache returns no memory) has no test: `device_local_room`
  ignores `kernels.vulkan.max_vram`, so forcing the decision means filling the
  device-local heap. The pool's unit tests run with the cache off
  (`test_config`) so they keep counting frees; only the tests in `pool.rs`'s
  `gpu_tests` that name it run with it on.
