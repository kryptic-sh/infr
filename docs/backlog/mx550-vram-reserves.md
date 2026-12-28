# The 32 MiB reserve row was removed after a deep fill; the reserve is unsized

2026-12-11.

**Tag:** vulkan · memory · **Blocked on:** nothing: heapr, which replaced the
block growth the reserve pays for, is in

`memory.guard_headroom_mib` and `memory.post_kv_reserve_mib` exist (default 256
MiB); the MX550 uses the generic 256. The runs, the sizing and its decision, the
removed 32 MiB row and its deep fill, the post-S4c bisection (smallest passing
reserve in (124, 128] MiB), the spill-rung refusal and the user-set q8_0 deep
fill are in `docs/kernel-tuning/device-memory-submit.md`,
`memory.post_kv_reserve_mib`.

**Open: a post-KV reserve row.** One would need a margin above 128 MiB and a
deep fill, as the 32 MiB row did before it was removed.

**Open: the guard headroom (`memory.guard_headroom_mib`).** The 2026-12-13
reserve decision covers only the post-KV reserve. The guard headroom is still
the fixed generic 256 MiB default, owed either sizing from what it guards or an
explicit decision to keep it. The 2026-12-07 owner decision asked for both
reserves to be sized from what each guards; constraints that still apply:

- Never undercut today's margin on a large heap where it was measured necessary:
  no return of the gemma-4-31B mid-prefill failure the code's docs describe,
  re-checked with `INFR_MAX_VRAM`-tight runs.
- The budget guard and `kv_stays_in_vram` agree to the byte.

Starting point from the orchestrator's read, unconfirmed: the pool's plan
(`heapr`'s `plan`, read by `check_vram_commit`) may already charge the block
rounding exactly, which would leave the guard headroom covering only
driver-internal memory and alignment (the pool's first block is 4 MiB,
[`pool-growing-blocks`](pool-growing-blocks.md)).

One design to evaluate, possibly overtaken by heapr: where
`VK_EXT_memory_budget` is present, measure the driver's overhead live (its
reported use minus the backend's tally) after the weight load and after the
warmup, and reserve that plus a stated growth margin; keep a conservative
fallback without a live budget.

**Still owed (measurements):**

- A MoE measurement (Qwen3-30B-A3B, a paged load) before the
  `nvidia-mx550-weight-overhead` row is trusted for paged loads.
- The up-front refusals at 16k and 32k with the spill on (the `infr bench` cells
  at those depths were not run after the change).
- A check that `memory.staging_ring = auto` leaves the ring alone on a Windows
  discrete device (it keys on the raw `heapBudget` of a separate small BAR heap,
  measured on the MX550 only).

**KV fit slice, still open (2026-12-13):**

- **The retake order is tested as pure logic only.** `retake_needed` and
  `adopt_retake` (`a_resident_spill_that_passes_beats_a_streamed_serve`) are
  pinned; the retake itself (`paged_preload_fit`, `streamed_preload_fit`) is not
  exercised on a model that needs it: Qwen3-30B-A3B and gemma-4-12B are not
  cached here, and Qwen3-0.6B at the room where its f16 cache holds half the
  minimum spills at the minimum (the resident spill passes), so it never reaches
  the retake. The default context's adoption of a streamed spill is unexercised.
- **`type_k_specified` is set by the environment layer only.**
  `kv.overflow_specified` follows any layer (`PartialConfig::is_path_set`);
  `kv.type_k` / `kv.type_v` set in the TOML file or by `--set` leave their
  `*_specified` flags false, which the SWA ring gate and the no-format-set paths
  read. Whether a TOML-set format should count as specified needs checking
  against those readers.
- **`reclamp_ctx_to_live_room` returns the formats it was given.** With no q8
  rung it never changes them, so `LiveCtx::k_fmt` / `v_fmt` and the runner's
  handling of a re-pinned format are pass-through. Simplify them in a cleanup.
- **Not exercised:** the tests that skip without a model
  (`a_paged_default_context_just_above_the_minimum_generates`,
  `default_ctx_pages_a_model_past_the_limit_instead_of_refusing`,
  `default_ctx_streams_a_dense_model_past_the_limit_instead_of_refusing`,
  `auto_ctx_prefills_full_chunks_on_a_large_model`). The spill default on an MoE
  model's expert placement and on the Windows and RX 7900 XTX devices is
  unmeasured.
