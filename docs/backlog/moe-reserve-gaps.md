# What the MoE expert budget still does not charge

2026-12-01.

**Kind:** coverage gaps, left by the change that made `moe_expert_budget` hold
back the model's activation reserve (`dense_act_reserve_at` at the session's
context and chunk, walking the `ubatch_candidates` ladder, `moe_resident_rung`)
instead of a fixed 2 GiB.

- **The arenas' block tails are a proportion, not a measurement:** the paged fit
  and `moe_expert_budget` charge the post-KV reserve
  (`memory.post_kv_reserve_mib` on Vulkan, `POST_KV_DEVICE_RESERVE` where a
  backend reports none), the upload staging past the reserve and, since
  `14c49034`, the pre-load allowance for arena tails and driver overhead
  (`memory.weight_overhead_bp`, parts per `PRELOAD_WEIGHT_OVERHEAD_DENOM`,
  default `GENERIC_WEIGHT_OVERHEAD_BP` = 200 and 31 on the MX550 row, netted out
  by `net_of_preload_weight_overhead`). Tails first-fit strands beyond that
  allowance are still found only by the runner's post-load re-clamp, so a paged
  MoE session's context can still shrink a little after the load, and an
  explicit `--ctx` has only the alloc-time VRAM guard behind it.
- **The MoE term of `dense_act_reserve_at`** leaves out the int8 scale pools its
  own comment names, the bucket arrays (`bucket_rows`, `bucket_wts`, `inv_pos`,
  ids, weights) and the expert GEMM's row padding. A few percent of the term,
  inside `ACT_RESERVE_PAD`.
- **`moe_expert_budget`'s `None` arm** tests the resident weights, the upload
  staging past the reserve, the post-KV reserve and the cache without the
  activation reserve, so a session those fit and the reserve does not gets a
  budget of 0 and pages at the floor slot count instead of the clear error.
- **The binder's pin path has no unit test.** `moe_resident_rung` is tested on
  its own; the pin and the re-read through it live in the Vulkan MoE binder,
  which needs a device, and the MX550 runs fit at the first rung.
- **A paged session stays at the session's chunk.** When no rung keeps the
  experts resident, a shorter chunk would still leave the pager more room, the
  trade the dense streaming sweep's pick makes. Not tried.
- **The re-clamp of a streamed session does not charge its layer-major stream.**
  Unverified, read in code. The post-load re-clamp also runs for a session that
  streams its dense layers (`be.dense_paged()`), where layer-major prefill is
  the default and the streaming budget held room for its residual stream. The
  re-clamp's walk charges that stream only when it is forced
  (`forced_layer_major_bytes`), so the cache could take its room. That is rare,
  since the re-clamp only shrinks, but it could bite with an explicit `--ctx`.
  Older than this change.
- **Not re-run on hardware:** Llama 4 Scout's pager placement on a 24 GB card,
  and ERNIE-4.5-21B-A3B Q4_K_M at a 32K context on the RX 9060 XT (16 GB), which
  paged every expert layer before the change; the Linux session was asked to
  re-check it. The re-run also covers the later MoE placement and pager fixes
  `4533cc24`, `87b0ef0a`, `8bed3d6a`, `03a638c4` and `3054550f`.
