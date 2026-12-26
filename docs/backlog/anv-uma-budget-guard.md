# What the budget ceiling left on the Intel iGPU

2026-11-27.

**Kind:** findings left by the fix, not fixed.

Mesa ANV on the RPL-U iGPU reports `heapBudget` as `heapUsage` plus about 0.9 ×
`MemAvailable`, so an unwritten allocation did not lower the free figure. The
backend now probes this when it opens (`infr_vulkan`'s `probe_budget_ceiling`
and `budget_ceiling`: three unwritten 64 MiB allocations, `BUDGET_PROBE_BYTES`).
Only the heap the probe's memory type lives in is measured. A ceiling is set
only when every round ran and the median drop in that heap's free figure is
under `BUDGET_PROBE_THRESHOLD` (half the allocation); every reading is then held
at the per-heap budget read after the probes (`VulkanShared::budget_ceiling`,
applied in `heap_free` by `vram_info` and `device_local_room`). No ceiling is
set when the allocation is refused, when the probe heap's free figure before a
round is below `BUDGET_PROBE_MIN_FREE` (too little for the drop to show), or
without `VK_EXT_memory_budget`. With a ceiling, memory freed after the backend
opened is never seen by it. Measured with a probe on the device before the fix:
a 512 MiB allocation raised budget and usage by the same 536 870 912 bytes, the
free figure dropped only once the buffer was written, and the usage dropped on
the free at once while the free figure came back about 2 s later. Left:

- **ANV with little host memory at open is left unguarded (accepted).** On ANV
  the probe heap's free figure is about 0.9 × `MemAvailable`, so with under
  about 107 MiB available at open the probe is skipped and no ceiling is set.
  Harmless at first (the room is then below the guard's 256 MiB headroom, so the
  guard refuses anything it checks), but the backend keeps no ceiling for its
  life: if the host frees memory later, unwritten allocations are admitted again
  as before the fix. Accepted rather than probing differently, because a skip is
  what keeps an honest driver on a nearly full heap from a false ceiling.
- **Back-to-back opens.** A backend opened on ANV right after another closes
  reads its ceiling before the closed one's written pages come back (about 2 s),
  and keeps the lower room for its life. `infr bench`'s MTP arm opens a fresh
  backend per repetition (`mtp::generate_mtp_spec_vulkan_timed`), so later
  repetitions can size against less room than the first. Not measured. RADV
  shows the same lag on back-to-back opens
  ([`pooled-block-charge-left`](pooled-block-charge-left.md), "The driver's
  reported usage lags this process's frees"): on the RX 9060 XT on 2026-11-29 a
  paged ERNIE-4.5-21B-A3B run opened right after the resident one dropped was
  refused with, by the refusal's figures, about 11 to 14 GiB of freed memory
  still counted. The engine opens backends back to back too, `infr bench`'s MTP
  arm and a server model swap among them, and there a run sized during the lag
  places less resident or is refused.
- **False ceilings on honest drivers.** Unchecked, and each fails toward less
  room: another process freeing 32 MiB or more inside the probe's measurement
  window; RADV releasing freed buffers late (about half a second, per
  [`pooled-block-charge-left`](pooled-block-charge-left.md)), which could hide a
  probe's drop; and drivers whose budget updates lazily (NVIDIA, Windows).
- **Two backends on one device in one process.** This item said that on ANV they
  do not see each other's unwritten allocations, since each `VkInstance` counts
  only its own. Every backend now shares the process's one `VkInstance`
  (`SharedVk` in `crates/infr-vulkan/src/device_select.rs`), so that reason no
  longer applies; whether two backends on ANV now see each other's unwritten
  allocations is unverified since that change.
- **Verification gap.** No CPU test checks how `vram_info`'s `held` flag or
  `device_local_room` is wired to the ceiling; only the ignored pool GPU tests
  (`a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`,
  `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard`) cover it, and
  only on ANV.
- **The activations' first shared block is not priced after the load.** Under
  gpu-allocator 0.27, on the iGPU no 256 MiB device-local shared block of
  gpu-allocator's was open when `seam::reclamp_ctx_to_live_room` measured the
  room (only the 64 MiB host blocks), so the first pooled activation opened one
  and took nearly all of `POST_KV_DEVICE_RESERVE`, leaving the activation
  reserve's own bytes (about 39 MB for Qwen3-0.6B) for everything else. In
  `auto_ctx_before_the_load_is_the_ctx_after_it` the room after the KV cache was
  about 307 MB in every row, and a run whose host memory moved more than that
  slack in between was refused with "256.0 MiB requested (the new shared block a
  16.0 KiB buffer opens)" (seen at 1300, 1400, 1536 and 1600 MiB). Since 0.28
  the first device-local block is `MIN_DEVICE_BLOCK`
  ([`pool-growing-blocks`](pool-growing-blocks.md)), so the unpriced block is
  far smaller; whether the test still sees the refusal is not measured. If it
  does, either open the block before the re-clamp reads the room (gpu-allocator
  keeps a type's last block open when it empties) or price it there; both change
  the room on every device, so measure the RX 7900 XTX first.
- **On the iGPU the device room is host memory.** The live figure follows
  `MemAvailable`, so other processes, swap and this process's own host
  allocations move it by tens to hundreds of MB during a run (this box had 15.5
  GB of swap in use during the measurements). The `max_vram_tests` sweeps at
  their tightest rooms pass or fail on that; `retry_if_moved` runs a failed room
  once more and the second run can fail too.
- **`explicit_ctx_short_of_the_room_after_the_weights_is_refused` sits 16 MiB
  from its edge, and the iGPU moves more than that.** Its windows are measured
  on a probe backend at `SETTLE_SLACK` less room than the sessions get. With the
  test holding one model at a time (fixed with the ceiling), the remaining
  failures were runs where the memory in use rose 100 to 186 MB between the
  first reading and a session's (for example 5 383 145 472 to 5 568 743 424
  bytes, the second session's placement then seeing 1 340 080 128 bytes of room
  against the probe's 1 474 297 856; ceiling and driver figure within 7 MB of
  each other). Whether that is other processes or this process's freed host
  memory not going back to the system was not measured; the retry passed in that
  run, and failed in others.
- **The ceiling does not grow.** Memory the host frees after the backend opened
  (including pages a previous backend freed that the kernel had not handed back
  yet) is not room for that backend. Deliberate: the alternative follows the
  drifting host figure.
- **Not verified elsewhere.** RADV (RX 7900 XTX and the AMD iGPU), NVIDIA and
  Windows were not run, so whether their probe leaves the reading as it was is
  by construction, not by observation. A driver whose `heapUsage` does not move
  with allocations either would get a ceiling that does nothing; none is known.
- **The UMA spill is not counted against the guard's own tally.** Without
  `VK_EXT_memory_budget` on a unified-memory device the guard compares
  `device_used`, which leaves out spilled buffers (`Backing::Vram { spilled }`),
  against a total that counts every heap. Found while reading for this fix, not
  reproduced; no such device is known.

Known issue:
[ANV's memory budget ignores unwritten allocations](../known-issues.md#anvs-memory-budget-ignores-unwritten-allocations),
[ANV's free memory figure comes back late after a free](../known-issues.md#anvs-free-memory-figure-comes-back-late-after-a-free),
[RADV's memory usage figure lags a process's own frees](../known-issues.md#radvs-memory-usage-figure-lags-a-processs-own-frees).
