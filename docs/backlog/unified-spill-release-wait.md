# A unified-memory spill near the edge can wait on the driver every forward

2026-12-15.

Since the closed plan 36's S4b, `VulkanShared::release_recycled` waits for the
signed headroom (`heapBudget - heapUsage`) over the heaps the allocation guard
counts to show the blocks it destroyed (at most `RELEASE_SETTLE`, in
`recycle.rs`). The unified-memory spill check in `make_buf_ex_once` calls it
whenever a `GpuOnly` buffer fits the device-local heap only with the held
activations and empty blocks counted (`VulkanShared::reclaimable`). A run whose
device-local heap sits at that edge can take that path on every forward: the
release frees the cache and the kept blocks, the forward reallocates them, and
the next forward's spill check releases again. Each time it pays the wait: up to
`RELEASE_SETTLE` when the driver's figure lags the release, a few milliseconds
or less when it does not. The 2.6 to 3.7 ms for a whole KV allocation was
measured on the RX 7900 XTX, a discrete card that never takes this spill path,
with the earlier device-local reading, so the cost on unified memory is
unmeasured. It comes on top of the block churn, which predates S4b (the closed
plan 36, S4d). The wait is bounded, so this is a cost, not a hang. Not observed
in a run; inferred from the code. To act on it: measure a run pinned at the edge
on Raphael (`INFR_PROF_VRAM=1`'s `opened` count per forward and the forward
time), and if it shows, stop releasing for a spill decision more than once per
forward, or decide the spill without the wait.

On Windows a wait that loops costs more per poll: `thread::sleep` of
`RELEASE_POLL` (1 ms) typically sleeps about 15 ms there, the timer's resolution
(windows-9060xt, 2026-12-16). Its probe found no wait that looped on AMD Windows
at S4b or S4c, so this has not cost anything yet. If the wait above shows up on
a Windows APU, poll with a finer timer or by a count of reads.
