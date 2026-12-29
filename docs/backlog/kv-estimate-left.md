# What the KV estimate still misses

2026-11-24.

**Tag:** vram fit · kv · qwen35

`seam::kv_bytes_estimate_fmt` sums `seam::kv_slot_allocs`, each buffer priced by
`Backend::kv_alloc_cost` (`infr_core::KvAllocCost`), and on Vulkan every
`BufferUsage::KvCache` buffer is its own `vkAllocateMemory` (`make_alloc`), so
the estimate is what the device commits for the buffers as far as the backend
measured it. Left:

- **The refuse rung leaves the snapshot out, against the closed caps/refusals
  plan (S2)'s text.** The plan had `kv_floor_alloc_bytes` gain the snapshot
  term. It did not: the floor is documented and tested as never refusing a run
  that would have worked, and the snapshot is allocated on first use, the decode
  loop survives its refusal
  ([`qwen35-resume-ring-guard`](qwen35-resume-ring-guard.md)), and a slot that
  never snapshots never allocates it. So an explicit `--ctx` that fills the
  device is not refused over it, and the MTP path can still fail a request on
  it.
- **Extra slots are divided, not priced.** `SeamModel::vulkan_slot_ctx` gives
  each of `n_slots` a context of one slot's fit divided by `n_slots`, so every
  term that does not scale with the context is counted once for all of them:
  - A recurrent layer's state and its snapshot. On Qwen3.5-0.8B, 2 x 20 201 472
    = 40 402 944 bytes (38.5 MiB) per extra slot. 20 201 472:
    `docs/models/qwen35.md`, after "State caches (decode)".
  - The sliding-window rings, the largest. With the ring on, each slot's window
    layers hold `kv_rows_at`'s `window + chunk` rows (rounded to 64) whatever
    its context. Arithmetic from gemma-3-1b-it's GGUF metadata, not a run: 26
    layers with a period of 6 leave 22 window layers, window 512 and the
    discrete 1024-row chunk give 1536 rows, and a row of K and V at f16 is 2 x 1
    KV head x 256 x 2 bytes = 1024, so 22 x 1536 x 1024 = 34 603 008 bytes (33.0
    MiB) per extra slot.
  - A V4 layer's compressor rings.
  - Since each KV buffer is now its own allocation, also its step's rounding and
    the per-allocation overhead per buffer per extra slot (up to a page per
    buffer on the integrated GPU).
- **What the device reports taken beyond the estimate, unexplained.** Measured
  2026-11-24 on the integrated GPU (RADV, RAPHAEL_MENDOCINO) through the
  runner's `kv_committed_bytes` (the live `alloc_room` before the KV allocation
  less after): Qwen3-0.6B Q4_K_M under `INFR_VRAM_LIMIT` 2640 to 2740 MiB, 335
  872 bytes past the estimate at every limit (56 buffers, about 6.0 KB each);
  `vram_limit_tests` rooms, Qwen3-0.6B 323 584 to 335 872 (56 buffers) and
  Qwen3.5-0.8B 163 840 to 188 416 (48 buffers). The allocations themselves
  commit exactly their price: infr-vulkan's
  `kv_buffers_commit_no_more_than_their_price` reads the process heap usage
  (`VK_EXT_memory_budget`'s `heapUsage`) and finds each dedicated KV buffer, 16
  bytes to 48 MiB + 8, at its size rounded up to 4096, nothing past. So the
  remainder is memory the device's budget loses outside this process's heap
  usage while the KV cache is allocated and zero-filled; kernel page tables for
  each new mapping are a guess, not verified. A one-off throwaway read of the
  room around plain allocations, without the runner, was not usable: on the iGPU
  it fell 12 464 128 bytes less than the heap usage rose for 56 buffers of 23
  MiB, and not at all for the same allocated again (`vram_info` clamps each
  heap's free figure to the heap's size, a likely cause, not checked). Not
  priced; the spill-reserve tests allow `RESIDUAL_SLACK` (16 KiB) a buffer for
  it, and `clamped_kv_commits_no_more_than_its_buffers_price` reads the process
  heap usage, which does not show it. At about 6 KB a buffer, a 15-slot V4 serve
  (15 x 272 buffers; 272: `docs/models/deepseek-v4.md`, "Buffers and rewind")
  would lose about 24 MB, under `POST_KV_DEVICE_RESERVE` (256 MiB), which covers
  it here. Pricing it would mean measuring it somewhere other than the UMA
  budget (the probe's per-allocation overhead reads the process heap usage,
  which does not show it); decide once it is measured on the RX 7900 XTX, where
  the budget is plain VRAM.
- **`kv_alloc_cost`'s probe: the blind spots that still hold.** A driver that
  rounds only allocations larger than 2 MiB + 4 further is not seen (a probe a
  word past `DEDICATED_MIN` would see more, but on the integrated GPU the pages
  a probe frees stayed counted as in use by the live budget, about 80 MiB of
  reported room for that one, so it was dropped); a class whose step changes
  between probes; and the host-visible memory type the UMA spill and
  `INFR_KV_OVERFLOW`'s host KV allocate in, which the probe does not measure
  (`dedicated_commit` allocates in a device-local type). The probe's
  measurements and the fix on the RX 7900 XTX are in
  `docs/perf/vulkan-uma-memory.md`, "The KV allocation-cost probe"; what that
  fix leaves open is [`kv-probe-chunk-followups`](kv-probe-chunk-followups.md).
- **The allocation count.** Each KV buffer counts against
  `maxMemoryAllocationCount` (RADV reports 4 294 967 295 on both GPUs here;
  Vulkan guarantees only 4096, and a driver may report just that; none here
  does). 272: `docs/models/deepseek-v4.md`, "Buffers and rewind".
  `infr serve --parallel N` has no upper bound and allocates every slot at
  startup (`ParallelSeam::init_slots` forks them). 15 x 272 = 4 080, so against
  a limit of 4096 a V4 serve has room for 15 slots at most, fewer once the
  weights' own allocations are counted (one per arena block, a block being at
  most `maxMemoryAllocationSize`). Qwen3-0.6B's run holds 64 device memory
  allocations in all with its 56 KV buffers, and Qwen3.5-0.8B 57 with 48 (the
  `max_vram_tests` lines), so the rest of a run is a handful. `make_alloc`
  refuses a KV allocation that would pass the limit, naming the count and the
  limit (`admit_memory_allocation`, tested without a GPU). It reads the exact
  count of live blocks from the pool's heap (`Pool::blocks`, under the pool's
  lock), which holds the UMA spill and the host KV too, plus
  `raw_memory_allocations`, the ones the backend allocates outside the heap
  (every P2P export or import, `p2p.rs`, and the UMA probe's host-pointer
  import); there is no separate tally of pooled allocations. Best-effort near
  the limit: the check and the allocation are not atomic, and only KV
  allocations are admitted this way, so any other class past the limit fails
  inside the driver. Where it fires: at serve startup for `--parallel`; on a
  request for a session-pool fork (`SlotPool::pick`, which then recycles the LRU
  slot) and for a slot's first recurrent snapshot (the decode loop carries on,
  the MTP path fails the request, as for any refused snapshot). No up-front
  check that a configuration fits the count before the weights load; never
  exercised against a real 4096 limit.
- **To measure on Windows:** a session-pool fork during a request
  (`SlotPool::pick`) now makes one `vkAllocateMemory` per KV buffer of the new
  slot (bounded by `INFR_KV_SLOTS`; each already did a one-shot submit for its
  zero-fill). Not timed anywhere; the cost of an allocation on a WDDM driver is
  the question.
- **Wrappers that report no rounding make no budget decision with it.** The
  multi-device wrappers (`PipelineBackend`, `TensorParallelBackend`,
  `ExpertParallelBackend`) forward neither `kv_row_align` nor `kv_alloc_cost`.
  Their `Backend::memory` is `None` too: `reclamp_ctx_to_live_room` then returns
  the context at once, and the runner's post-load `refuse_unallocatable_kv`
  returns `Ok` without calling its fit closure (`kv_guarded_bytes` is `None`
  without a room). So through those wrappers only the `KV cache allocated` debug
  line uses the default cost; no budget decision does. Read in code. Metal keeps
  the default (`KvAllocCost::IDENTITY`); what a Metal shared buffer commits was
  not checked.
- **A split model and KV allocations past two per layer.**
  `PipelineBackend::next_kv_device` places `KvCache` allocations by pair index
  and, on more than one device, refuses any past `2 x n_layer`
  (`kv_past_the_last_layer_is_refused_across_devices`). Neither a recurrent
  snapshot nor a V4 compressed buffer reaches it today: `dense_multi_gpu_guard`
  refuses recurrent-state and MoE models (V4 is MoE) under `INFR_PIPELINE` and
  `INFR_TENSOR_PARALLEL` before anything is allocated. If those guards were
  lifted, V4's cold init would fail on its first compressed buffer
  (`alloc_dsv4_comp_bufs` runs after the pair loop), and a snapshot would be
  refused on first use: the decode loop carries on without it, MTP fails the
  request. Read in code, not run.
- **Coverage of the clamped runs.** `clamped_default_ctx_allocates_its_estimate`
  and `clamped_kv_commits_no_more_than_its_buffers_price` run Qwen3-0.6B and
  Qwen3.5-0.8B on the integrated GPU only. No qwen35moe file is cached, so its
  expert budget was not run. gemma-4-31B's documented context
  ([`memory-fit-estimates-left`](memory-fit-estimates-left.md)) was measured
  with the 64 rows and not re-measured.
- Dense `qwen35` MTP head KV and `build_embed_chain_buf` are now included in
  `kv_slot_allocs` (`mtp_head_allocs` in
  `crates/infr-llama/src/seam/kv_size.rs`), while the trunk snapshot copy
  over-count noted in [`models/mtp.md`](../models/mtp.md) remains.
