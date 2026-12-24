# What the pre-load fit still cannot price

2026-11-24.

**Tag:** vram fit · **Blocked on:** nothing (staging term resolved 2026-12-09 in
S2a; remaining items are inherent or low-priority)

On Vulkan the fit before the load (`SeamModel::preload_held`) holds back what
the post-load re-clamp (`seam::reclamp_ctx_to_live_room`) will measure: the
weights as the resident arena commits them at the least
(`seam::weight_arena_floor` over `seam::weight_upload_units`, the arena's
geometry from `VulkanBackend::weight_load_cost`) plus the pre-load tail/driver
allowance (`seam::with_preload_weight_overhead`), the upload staging past the
reserve (`seam::staging_past_reserve`, `0` today since the ring is freed and
reclaimed before the re-clamp reads the room), and `POST_KV_DEVICE_RESERVE`. The
re-clamp never keeps less than `min(MIN_SESSION_CTX, window)`: below it, it
spills at it under `kv.overflow`, and otherwise refuses (`seam::post_load_ctx`).
Left:

- **The staging ring term and post-load release (resolved 2026-12-09 in S2a).**
  Before S2a, the staging ring stayed live until after KV allocation, so the
  pre-load fit held back the full 128 MiB ring beside `POST_KV_DEVICE_RESERVE`
  (costing 108–816 tokens on integrated GPUs where the driver charged ~12.4 MB
  less than the ring's size, and refusing models on the 2 GiB MX550). The
  2026-11-24 throwaway probe had read `alloc_room` straight after the drain
  (`+0 ms`) and seen `0` returned; live 2026-12-09 measurements explained why.
  On NVIDIA MX550 (driver 620.85.02), freeing the `4 × 32 MiB` ring updates
  `VK_EXT_memory_budget` synchronously at `+0 ms` (+384 MiB immediately). On
  Intel Xe1 (Mesa 26.3.1 ANV, `i915` UMA), ANV subtracts 128 MiB from
  `heapUsage` at `+0 ms`, while `i915`'s async BO-free workqueue takes ~2 ms to
  return the `shmem` pages to `MemAvailable`, so `heapBudget` drops -128 MiB at
  `+0 ms` (net `0` returned) and rebounds +114–128 MiB at `+2 ms`. The runner
  now closes the weight-load scope before `reclamp_ctx_to_live_room`,
  `VulkanShared::drain_staging_ring` polls raw driver availability
  (`max_vram = None`, `held = false`) every 2 ms (up to 100 ms; 0 sleeps on
  synchronous drivers) until at least 3/4 of the counted ring bytes reappear,
  and pre-load fits hold back only `staging_past_reserve`.
- **Not priced, and not knowable before the load:** tails first-fit strands past
  the floor (none on the two cached models; gemma-4-31B's 2.20% tails were
  measured before the floor existed, and how much of them it covers was not),
  the driver's own memory during the load (the 0.3 MB above on the RX 7900 XTX,
  none on the integrated GPU), and memory another process takes meanwhile. Each
  makes the pre-load window larger than the re-clamp's, which cuts it as before.
- **An explicit window can still load and be refused** (medium: the refusal is
  clean and names the sizes, after a full weight load). `refuse_explicit_ctx`
  checks the cache's floor against `alloc_room` alone, and `vulkan_moe_binder`'s
  dense residency and streaming budgets price the weights at `weight_footprint`
  and hold no reserve, so an explicit f16 window between the fit and what the
  footprint leaves is placed resident and refused after the weights by
  `refuse_unallocatable_kv`
  ([`explicit-ctx-ladder-gaps`](explicit-ctx-ladder-gaps.md)'s test). Options:
  the binder prices `preload_held`'s weights and staging, so such a window
  streams instead; or `refuse_explicit_ctx` folds the weights in for a model
  placement keeps resident. Not done: the same budgets size the streaming and
  MoE tiers.
- **MoE: the paged fit and placement now hold back the same bytes, and a
  boundary room was measured.** The re-clamp's minimum and refusal reach an MoE
  session (it never had a q8_0 retry for MoE, and none remains). Its pre-load
  fit goes through `paged_load_held` (the resident weights at their arena floor,
  the pager's arenas and upload ring, the staging, `POST_KV_DEVICE_RESERVE`),
  and placement's pager budget holds back the same bytes, so the arena cannot
  consume the staging and reserve the fit left for the cache. Measured on the RX
  7900 XTX: at a room whose paged fit was 2048 tokens the clamp opened 1280 (the
  model backend's own driver memory takes the difference from the room the test
  computed), the re-clamp kept 1280 and the generation ran; at 10 GiB the fit is
  73216 and the served window is the 40960 placement want. The arena floor is a
  conservative over-estimate for a model whose embedding table is not uploaded
  (Qwen3-30B-A3B: 390 MiB here), which masked the old budget's
  staging-and-reserve overstatement at these rooms; the arithmetic regression
  test (`the_pager_grant_leaves_the_fitted_context_its_room`) prices the exact
  allocations and is what fails on the old budget.
- **Not verified:** Windows drivers, Metal (no `Backend::memory`, unchanged),
  the multi-device wrappers (they never call the pre-load fit, read in code),
  and `infr serve --parallel N`, whose per-slot window is now divided from the
  priced fit (not run).
