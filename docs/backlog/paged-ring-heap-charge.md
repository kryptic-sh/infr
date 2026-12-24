# The paged and streamed ring prices are routed; the paged load is unmeasured

2026-12-12.

**Tag:** vulkan · memory · **Blocked on:** a paged MoE model that fits 15 GiB
host

The code part landed: `staging_ring_charge_from` is the one price rule for the
weight-load ring and the seam's pager and dense-streaming rings; the predicate
reads the budget the guard reads (`min(heapBudget, ceiling)`, via
`heap_budget`); and `pager_ring_vram_over` computes the priced fixed point
rather than doubling an unpriced one — the old BAR-crossing clamp was wrong once
the price doubled. The fit and every placement carve use the same charge, and a
test pins that relation at 1x and 2x.

`memory.staging_ring` (2026-12-13) moves only the weight-load ring: the pager's
and the dense stream's rings are their own `BufferUsage::Staging` allocations
(not `VulkanShared::staging_ring`), so they stay in the BAR and keep this price.

The measurement is still owed: no paged MoE model is cached here, so nothing ran
on `Vulkan1`. The MX550's default pager ring is
`(budget / 8).clamp(256 MiB, 2 GiB)`, above its 246 MiB staging heap, so the
charge is 0 there by default; the price moves for an explicit `paging.ring` at
or below the cap, and on a Windows ReBAR card whose staging heap holds the
default ring.

Not pinned by a test: the UMA mask that keeps the ring at 1x on unified memory
(`staging_ring_doubled`'s `!caps.unified_memory`) is an argument from two code
paths, not a property a test asserts; a pure
`doubled_from(unified, properties, reading, ceiling)` would pin it. The
`max_slot`-widened ring is also not exercised at 2x.

What would settle it: a paged-model load on `Vulkan1` with an explicit
`paging.ring` at or below 246 MiB, the `max_vram_tests` set on both GPUs, and
the pure UMA-mask test above, recording that the fit's held bytes and the
placement's carve agree at the doubled price.
