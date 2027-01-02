# What the overflow spill still leaves open

2026-11-25.

**Tag:** vram · kv · **Blocked on:** nothing

The spill itself ships (`docs/config.md`, `[kv]`;
`docs/internals/disk-streaming.md` §3.8 "Placement"; the departure from the
decided order and its reasoning are in the closed caps/refusals plan, "S3 —
ladder order and the cache percentage — done 2026-11-25"). Left:

- **A decision the orchestrator made, open to the owner's veto, not measured.**
  Under `kv.overflow`, when no cache format fits beside the weights but the
  weights fit without it, placement keeps the weights resident and spills the
  cache, where the decided order streams the weights first (the closed
  caps/refusals plan, S3, which has the reasoning). No run compared the two. The
  measurement to take: decode speed of a resident-weights session with a spilled
  cache against the same model streaming its weights with the cache resident, at
  shallow and deep context (for example Qwen3-1.7B at 512 and 32768 tokens of
  depth), in a quiet window; if streaming wins at depth, the rung should choose
  by the window. The rooms to start from are the 1900 MiB (streams) and 1950 MiB
  (weights resident) rows of the window in `docs/internals/disk-streaming.md`
  §3.8 "Placement"; whether one room can run both arms is unchecked.
- **The two sides read "explicit" from different places** (read in code, not
  run). Before the load it is which entry point was called:
  `SeamModel::vulkan_session_on` and the token-count arm of
  `SeamModel::vulkan_slot_ctx` go through `fit_explicit_ctx`. After it,
  `seam::reclamp_ctx_to_live_room` reads `ec.device.ctx.is_some()`. So
  `vulkan_session(N)` on a model whose config sets no `device.ctx` (tests can do
  this) is explicit before the load and auto-sized after it: the pre-load side
  keeps N (`Spill(N)` under `kv.overflow`, `Serve(N)` without it) and the
  re-clamp cuts it to the fit. That second case predates S3. A percentage
  context goes through `vulkan_session_frac` (or `vulkan_slot_ctx`'s percentage
  arm), which has no pre-load ladder, yet the re-clamp takes it as explicit
  because `device.ctx` is set. The product path (`chat::vulkan`'s
  `ensure_session`) sets `device.ctx` exactly when it calls the explicit entry
  point, so it is consistent there. The pure ladder tests pass the same flag to
  both sides, so they cannot see this.
- **The ladder covers single-slot, auto-sized sessions only** (read in code, not
  run). `vulkan_slot_ctx` with more than one slot, or with a percentage, divides
  the fit by the slot count and floors it at `MIN_SESSION_CTX` without
  `post_load_ctx`: no refusal, and `kv.overflow` is not read before the load, so
  a slot opens at the minimum whether or not it fits. An explicit token count
  with N slots does go through the ladder (`fit_explicit_ctx` with `n_slots`),
  and under `kv.overflow` the forks spill past the one reserve the backend holds
  (`overflow_spills_a_second_slot_past_the_reserve`, RX 7900 XTX).
- **Some refusals come at the first generation, not at session open.** The
  streaming-floor refusal is before any weight is uploaded (dense placement runs
  first; `overflow_refuses_what_cannot_stream_before_the_load` checks the room
  did not move), but the session object opened, so `infr serve` reports it at
  its warmup or first request. Moving it to the open needs the streaming floor
  priced before the load: the binder's pool grouping (`vulkan_moe_binder`'s
  `pools`, `stream_floor`) factored into a function the fit before the load can
  call. The re-clamp's two spill checks (the measured room under the spill
  reserve; the spilled part past what the host may give it beside the weights'
  host tier) come after the weight upload and before any KV buffer: they catch
  what the pricing before the load cannot see, such as the driver's own memory
  and what another process takes meanwhile, so they cannot move earlier without
  pricing those.
- **The host check before the load counts no host tier.** Placement sizes one
  only for streamed weights, after the fit; it and the re-clamp check the spill
  again with the tier counted (`host_tier_bytes`). The tier is sized with half
  of what is free left alone and does not know about the spill, so a streamed
  spill can be refused where a smaller tier would have let it run; sizing the
  tier net of the spilled part would fix that.
- **The streamed spill's window is narrow.** Measured in
  `docs/internals/disk-streaming.md` §3.8 "Placement" (Qwen3-1.7B, RX 7900 XTX).
  The reserve's layer-major term is priced at the whole window, which a short
  prompt never uses (`layer_major_act_bytes` through `stream_layer_major_bytes`,
  read by `kv_spill_reserve_terms` and so by `spill_split_held`). That is
  deliberate in the code: the buffers are allocated mid-prefill, so an
  under-reserve is a VRAM-guard refusal on a long prompt. A smaller price would
  widen the window and expose that refusal; nobody has decided that trade.
- **Forks after startup are not host-checked.** `ParallelSeam::init_slots`
  checks the forks it makes at boot (`refuse_unhostable_forks`); a fork
  `SlotPool::pick` makes on demand is not, and a host allocation it cannot get
  fails the fork, which `pick` already degrades to recycling a slot. The check
  also counts the diagnostic cap (`kv.overflow_vram_mib`) from the first fork,
  where the allocation counts what the first slot placed too.
- **The fork check over-counts a touched host tier.** After the warmup
  generation part of the weights' host tier is touched and visible to the host
  probe, and `host_tier_bytes` still counts all of it (doc of
  `PlacementPins::host_tier_bytes`). Conservative; traced in code, not run.
- **The spill at the minimum keeps the session's own format.**
  `seam::post_load_ctx` never lowers the KV format (only a user-set
  `INFR_KV_TYPE_K/V` or `kv.type_k` / `kv.type_v` makes it q8_0), so an
  auto-sized window below the minimum spills f16, and more of it goes to system
  RAM than a q8_0 cache would send. Measured 2026-11-25, Qwen3-0.6B at 1188 MiB
  of room on the RX 7900 XTX: 31 MB of the f16 minimum in VRAM, 86 MB in system
  RAM. Worth deciding whether that minimum should be q8_0.
- **Multi-device sessions and MoE.** The multi-device wrappers (`tp`, `ep`,
  `pipeline`) return `None` from `Backend::memory` (no spill reserve, no room),
  so under `kv.overflow` their KV still fills each device to the guard. MoE
  placement prices the whole cache in VRAM (`moe_expert_budget`) and has no
  spill rung; the runner's reserve still applies to an MoE session's cache. Not
  run on either.
- **Not measured:** decode or prefill speed with a spilled cache (no hot path
  changed: the KV read seam was always by device address; a spilled run reads
  the spilled layers over PCIe), and the integrated GPU's behaviour under a real
  (not `INFR_MAX_VRAM`) memory shortage.
