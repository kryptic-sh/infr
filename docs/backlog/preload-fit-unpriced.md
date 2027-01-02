# What the pre-load fit still cannot price

2026-11-24, updated 2027-01-02.

**Tag:** vram fit · **Blocked on:** nothing; what is left is inherent or
low-priority

On Vulkan the fit before the load (`SeamModel::preload_held`) holds back what
the post-load re-clamp (`seam::reclamp_ctx_to_live_room`) will measure: the
weights as the resident arena commits them (`seam::weight_arena_price` over the
upload units in the load's order, the arena's geometry from
`VulkanBackend::weight_load_cost`), the upload staging past the reserve
(`seam::staging_past_reserve`, `0` today since the ring is freed and, where the
driver's figure lags, waited for before the re-clamp reads the room:
[known issues](../known-issues.md#anvs-free-memory-figure-comes-back-late-after-a-free)),
and `POST_KV_DEVICE_RESERVE`. The re-clamp never keeps less than
`min(MIN_SESSION_CTX, window)`: below it, it spills at it under `kv.overflow`,
and otherwise refuses (`seam::post_load_ctx`). Left:

- **Not priced:** the driver's own memory during the load beyond its share of
  the allowance, and memory another process takes meanwhile. Each makes the
  pre-load window larger than the re-clamp's, which cuts it as before.
- **Priced smaller than the load allocates** (the mechanisms are in
  [`vulkan-memory.md`](../internals/vulkan-memory.md#the-resident-weight-arenas-price)):
  tensors widened to `f32` by name (norms, biases, `ssm_conv1d`,
  `shortconv.conv`, `engram_gate`, `engram_kv_b`, `engram_lookup_norm`,
  `engram_pre_gamma`, `engram_hc_scale`), expert scales broadcast or folded at
  load, the PLE conv kernel expanded to its dilated width, and the loader's own
  vectors. `qwen3next`'s `ssm_in` and `ssm_ba` and a merged `attn_qkv.bias` are
  priced as one unit and uploaded as several, which can move first-fit placement
  either way. Every streamed group and paged bank (`bind_streamed`,
  `bind_paged_expert`) also takes a 4-byte `Weights` placeholder in the arena,
  unpriced; it changed the total by nothing in two simulated hybrid layouts.
- **Upload order checked only as far as the fixtures go:** a debug build holds
  every `load_weights` to the price's key, so an architecture or a tensor form
  that no synthetic model carries is unchecked, as are the EXL3 sign vectors,
  which carry no name. Covering one takes a synthetic model that an `infr-llama`
  test loads.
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
  fit goes through `paged_load_held` (the resident weights as the arena places
  them, the pager's arenas and upload ring, the staging,
  `POST_KV_DEVICE_RESERVE`), and placement's pager budget holds back the same
  bytes, so the arena cannot consume the staging and reserve the fit left for
  the cache. Measured on the RX 7900 XTX: at a room whose paged fit was 2048
  tokens the clamp opened 1280 (the model backend's own driver memory takes the
  difference from the room the test computed), the re-clamp kept 1280 and the
  generation ran; at 10 GiB the fit is 73216 and the served window is the 40960
  placement want. The resident weights' price was then a conservative
  over-estimate for a model whose embedding table is not uploaded
  (Qwen3-30B-A3B: 390 MiB here), which masked the old budget's
  staging-and-reserve overstatement at these rooms; the arithmetic regression
  test (`the_pager_grant_leaves_the_fitted_context_its_room`) prices the exact
  allocations and is what fails on the old budget.
- **Not verified:** Windows drivers, Metal (no `Backend::memory`, unchanged),
  the multi-device wrappers (they never call the pre-load fit, read in code),
  and `infr serve --parallel N`, whose per-slot window is now divided from the
  priced fit (not run).
