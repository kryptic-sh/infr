# A unified-memory spill near the edge can wait on the driver every forward

2026-12-15.

`VulkanShared::release_reclaimable` can wait up to `RELEASE_SETTLE` for the
driver's budget to show the blocks it destroyed, and the unified-memory spill
check calls it when a buffer fits device memory only with the empty pool blocks
counted ([`internals/vulkan-memory.md`](../internals/vulkan-memory.md),
"Releasing blocks under unified memory"). A run whose device-local heap sits at
that edge can take this path on every forward: the release trims the kept
blocks, the forward reallocates them, and the next check trims again, paying the
wait each time. It is bounded, so a cost, not a hang. Not observed in a run;
inferred from the code. Under Mesa ANV's budget ceiling there is no wait.

To act on it: measure a run pinned at the edge on Raphael (`INFR_PROF_VRAM=1`'s
`opened` count per forward and the forward time). If it shows, stop trimming for
a spill decision more than once per forward, or decide the spill without the
wait. On Windows the poll sleeps far longer than `RELEASE_POLL`; if it shows on
a Windows APU, poll with a finer timer or by a count of reads.
