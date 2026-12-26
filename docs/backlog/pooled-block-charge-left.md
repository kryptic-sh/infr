# What the pooled-block charge left

2026-11-24.

**Tag:** vram guard · vram fit · **Blocked on:** nothing

`VulkanBackend::check_vram_commit` charges a device-local allocation what it
commits (`pool::Commit`): an allocation of its own its size, a pooled buffer
nothing when it fits the free space of an open block, and the whole block when
it opens one (checked even below `VRAM_GUARD_MIN_ALLOC`). `pool::Pool` holds a
heapr heap over `heapr_vulkan`'s backend behind one lock and is the only way to
reach it; the guard's check runs under that lock, from the plan the heap is
about to commit, before the allocation it admits. Left:

- **The fit reserves activations in bytes; the estimate's margin is what covers
  the blocks.** The guard charges a new shared block whole, but the context fit,
  the post-load re-clamp and placement still hold back `dense_act_reserve_at` in
  bytes. Measured only on gemma-4-12b Q4_K_M (RX 7900 XTX, RADV) plus the small
  `max_vram_tests` models: activations peaked at 153 MB with a 128-row chunk and
  1.12 GB with a 1024-row chunk, against reserves of 0.38 to 2.77 GB.
  `auto_ctx_prefills_full_chunks_on_a_large_model` with the reserve scaled down
  (a throwaway edit): the 1024-row chunk ran at 30 % of the reserve and was
  first refused by the guard at 20 % (10 500 MiB of room); the default chunk ran
  at every factor down to 10 %. So the estimate carries at least about 3.3 times
  what the 1024-row prefill needed there. Not measured on any other model,
  driver or GPU.
- **Considered and declined: pricing the reserve in whole blocks.** Recorded in
  `docs/perf/vulkan-uma-memory.md`, "The budget guard's pooled-block charge".
- **No live budget, no change.** Without `VK_EXT_memory_budget` every request is
  still charged its size against `device_used`, which counts each
  sub-allocation's size and never a block's free tail, so there the guard
  under-counts blocks. Making it count blocks whole needs a decision on the
  unified-memory spill (`device_local_room` reads it too) and a device without
  the extension to test on; none here lacks it.
- **`Pool::allocate`'s `live` argument is always `has_mem_budget`.** `charged`
  returns the request's size when it is false (the guard's fallback tally), so
  the pool could hold the flag itself instead of every caller passing it; no
  caller passes anything else.
- **The unified-memory spill still diverts a buffer that fits an open block.**
  `make_buf_ex` spills any `GpuOnly` buffer to the overflow heap once
  `device_local_room` is short of its size plus a margin, block room or not; it
  is charged its size there (the spill is decided before the guard).
- **Cost:** recorded in `docs/perf/vulkan-uma-memory.md`, "The budget guard's
  pooled-block charge".
- **The large-model run is discrete only in the gate.**
  `auto_ctx_prefills_full_chunks_on_a_large_model` (gemma-4-12b, skipped when it
  is not cached) skips on an integrated GPU: the integrated GPU here took 430 s
  for it (passing). It runs four rooms at the default chunk and at a pinned
  1024-row chunk.
- **`a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` on a
  unified-memory device.** Where the device-local heap's room is under the
  request plus `UMA_SPILL_MARGIN`, `make_buf_ex` spills the probe buffer to the
  overflow heap, charged its own size, and the test's expected refusal would not
  come. Not observed on the integrated GPU here.
- **Not checked: that RADV's reported heap usage counts a shared block in full
  from the moment it is allocated,** which the whole-block charge relies on. The
  guard tests pass on RADV, which is indirect evidence only.
- **The driver's reported usage lags this process's frees.** Measured on the RX
  7900 XTX: the first reading after gemma-4-12b's session was dropped was 4 456
  771 584 bytes, and it settled at 1 832 218 624 half a second later. A
  `max_vram_tests` limit built on the first reading left the next test gigabytes
  of extra room (the 2026-11-24 flake in
  `clamped_default_ctx_allocates_its_estimate`, and, inferred from the same
  mechanism rather than observed, a streaming-floor error in
  `explicit_ctx_short_of_the_room_after_the_weights_is_refused` after its probe
  backend was dropped); `settled_use` (now in
  `crates/infr-llama/tests/support/vram_settle.rs`) waits for the figure to
  settle, and every session's limit is built on a reading taken just before it,
  through one reader backend the test process never drops. Separately, other
  processes on the shared GPU moved the reading by 60 to 77 MB within one
  `auto_ctx_before_the_load_is_the_ctx_after_it` run (observed twice on the RX
  7900 XTX, 2026-11-24), past `AGREEMENT_SLACK`; that test now runs such a room
  once more and fails only if it fails again. Anything in the product that reads
  the room right after freeing a large session (a serve that swaps models) sees
  the same lag; not investigated.
- Not run on Windows, Metal (which has no gpu-allocator) or any driver other
  than RADV.

Known issue:
[RADV's memory usage figure lags a process's own frees](../known-issues.md#radvs-memory-usage-figure-lags-a-processs-own-frees).
