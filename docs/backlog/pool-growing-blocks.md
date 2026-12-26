# What the pool's growing blocks leave open

2026-12-07.

The Vulkan pool's shared blocks start small and double
([`internals/vulkan-memory.md`](../internals/vulkan-memory.md), "Shared blocks",
with the Xe1 and MX550 figures).
[`pool-fit-request-untracked`](pool-fit-request-untracked.md) lists what the
refit after a refusal leaves open.

Open:

- **Not measured:** block counts on the RX 7900 XTX and Raphael (where the old
  blocks were a far smaller share of the heap) and any Windows driver; and
  whether a workload that allocates many pooled buffers larger than the current
  block at once comes near `maxMemoryAllocationCount` or pays for the extra
  allocations in time.
- **Test gap** (`pool/gpu_tests.rs`, read 2026-12-26): no block-retention or
  trim test keeps a host-visible block.
