# A model manager: models that load, demote and come back

**Why.** The owner asked (2026-11-26) for a server that is configured with more
models than its GPUs hold at once: it keeps the hot ones in VRAM, unloads the
cold ones, and switches between them as requests arrive, integrated with the
tiered loading the streaming plans build. The owner then named a second client:
tests reload the same model's weights for every run (built as the residency core
below), and the same component should keep a model loaded across runs in one
process. It is the next priority after the slice in progress, and the part the
tests need comes first. The file keeps its name, although its first client is
the test suite.

**Status:** in progress. Built on 2026-12-31: the residency core and its test
client (T1 `b92eccbc7`, T2 `cf9f4c89d`, T3 `ce09ad5a6`), the manager in
`infr-server` (M1 `dda0f6480`), lazy loading, parking and the model keys (M2
`bfc2e5a9f`, `9482dbb4a`) and the per-device ledger (M3 `aa1613284`, with the
gaps listed under "What is built"). Left: T0, the rest of M3, M4 to M6, D1 to
D4. Statements marked **guess** are guesses; a cost marked "not measured" names
the measurement that would give it.

The expert-placement recovery plan is closed and its file deleted: the shipped
code is `settle_vram_reading`, `pager::WeightAliases` and
`VulkanBackend::promote_moe_layer`, and its declined options are in
`docs/internals/disk-streaming.md` §3.8.

## Decided by the owner (2026-11-26)

- The manager is a **library component below the server**, in `infr-llama`
  beside `SeamModel` and `ParallelSeam`, usable from test support with no HTTP
  layer. The tolerance gate is its first client, `infr serve` its second.
- Build order: keep a loaded model alive across runs in one process, evict it
  when another model is requested, reset per-run state, and show the result
  bit-identical to an isolated run. The serve features (the budget across
  models, demotion, request queueing, config keys) follow as later slices on the
  same core.
- It joins the tiered-loading plans: 05 (streaming), 06 (eviction), 08 (streamed
  at resident speed), 14 (expert placement) and 15 (KV tiers). Decisions those
  plans took are inherited, not re-argued.

## What is built

**The residency core** (`infr_llama::residency`). `Residency::lease` keeps a
backend and its bound weights across forced runs, keyed by the model instance,
the device and the construction-time part of the configuration
(`construction_config` strips the audited per-run fields; a field nobody audited
stays in the key and costs only a reload). The capability masks, the tuning
parameters, the queue family, `device.sg_pref` and `kernels.qkv_fuse` stay in
the key, so the gate's `GPU_CONFIGS` need three Vulkan backends per device.
`ResidencyBudget` bounds residents per device and evicts unleased ones, least
recently used first. Test support reads `INFR_TOL_RESIDENT` (`off`, `on`,
`verify`): `verify` runs everything on the resident and on a fresh backend and
fails on any differing bit. It is the default under `CI`, `on` elsewhere. Metal
does not swap per-run settings on a reused backend yet. `infr tune check` still
loads per run.

**The manager** (`infr_server::ModelManager`, `manager/lifecycle.rs`,
`manager/ledger.rs`). The states are Declared, Parked, Loading, Resident and
Failed. Loads run one at a time per process on the blocking pool; a request
waits for its model before it waits for a slot, cancellable, and a load whose
waiters all left still completes. A model is parked only while the manager holds
every permit of its slot semaphore. `infr serve A B` and `[serve.models.<id>]`
declare models ([`server.md`](../server.md), [`config.md`](../config.md));
`/v1/models`, `/status` and `/metrics` report each one's state. A poisoned
backend or a timed-out park marks the device suspect, and no new model loads
there.

**Where M3 falls short of this plan**, read in the code on 2027-01-02:

- **No byte budget reaches the ledger.** `infr serve` never calls
  `ModelManager::with_device_budget`, so for models that declare a `vram` share
  only `serve.max_resident` limits how many are resident at once; their shares
  are not added up against the device.
- **Placement does not size against the share.** A model with a share is placed
  against the whole room the device has left, as before.
- **The charge is the declared share**, not what the load was measured to take
  (`with_charged_bytes` has no caller outside tests).
- **A percentage `vram` is read as no share** (`model_policy`), so that model
  claims the whole device.
- **The recorded placement holds the configured chunk and KV formats**, not the
  ones placement chose (`PlacementFingerprint` is built from `device.ubatch` and
  `kv.type_k`/`type_v`), so a reload that settles on a smaller chunk or another
  automatic format is not refused.
- **No retry back-off and no park timeout are set** by `infr serve`
  (`model_policy`), so a failed load is retried on every request and a park that
  hangs is waited for.
- **An unknown model id loads the default model** when that one is parked;
  decision 3 recommended that it never does.

These keys are read and have no effect until the slice named: `priority`,
`serve.min_resident_secs`, `serve.switch_hold_secs` (M4), `min_vram` (D3).

## Demotion along the tiers, or park and load

The owner's requirement is that a cold model moves down the tiers the weights
already have, not only on and off. The tiers, top to bottom: resident; streamed
with a slot for every block; streamed with fewer slots, the host tier holding
the rest; streamed reading the mapping only; parked (no backend). Read from the
code:

- **Resident and streamed are fixed at bind time.** The binder that
  `vulkan_moe_binder` returns decides per tensor at the cold init: a group in
  `dense_plan` gets a placeholder registered with the dense session, any other
  is uploaded into the resident arena. `SeamWeights` is then shared immutably by
  every slot. A dense session exists only when placement chose streaming. A
  model loaded resident cannot become streamed without a rebuild.
- **Resident weights cannot be given back one by one.** The BDA weight arena
  bump-allocates tensors into blocks and its doc says sub-tensors are never
  freed individually; the arena keeps each block's handle until the backend
  drops.
- **The weights' layout is the same either way.**
  `docs/internals/disk-streaming.md` §9 checked the fused QKV and gate/up
  decisions on both paths; `session_stable` does not read the placement. And on
  the default configuration a streamed model's logits are the resident ones bit
  for bit at the same prefill chunk
  (`streamed_quant_takes_the_resident_kernels`; "weights streamed, KV resident"
  row of the table in `docs/testing/gpu-tolerance/findings.md`, "Placement and
  the prefill chunk"). Streamed placement settles on a smaller chunk on its own,
  so the chunk must be pinned to the resident one.
- **A streamed model whose cache holds every block runs near resident speed.**
  `docs/internals/disk-streaming.md` §9, RX 7900 XTX, tg128: Qwen3-1.7B 469
  against 479 t/s, ERNIE-4.5-0.3B 444 against 450; prefill within noise; on the
  integrated GPU, Qwen3-1.7B 27.54 against 27.42. SmolLM3 does not replay (NoPE)
  and is unaffected.
- **A pool's slot count is fixed for the session.** `GpuPager::new` allocates
  one contiguous arena of `n_slots * slot_bytes` (`alloc_arena_bda`) per pool,
  and each pager pool is one contiguous arena that cannot grow in place. The
  pager can stop using slots (`evict` returns one to the free list) but the
  arena's memory is only freed with the pool. Nothing equivalent to
  [kv-disk-store](kv-disk-store.md) R3's shrinkable host arena exists for VRAM,
  and no plan builds one.
- **Promotion back is the pager's ordinary fill.** A dense pool fills a free
  slot on a miss (`DensePagerSession::stage`), and replay returns when every
  block holds a slot (`holds_every_block`, step 3 in
  `docs/internals/disk-streaming.md` §9). For MoE, the promotion slices A (alias
  map), P (promote a layer) and D (drop the pager) are the promotion path, and
  its fill reader already fills free slots in the background.
- **One device per model rules out one pager or one allocator across models.** A
  buffer of one `VkDevice` cannot be used by another, and each backend holds at
  most one session of each kind. A single budget across models is still
  possible, as host-side accounting in the manager's ledger over the live budget
  each device reports. Sharing one backend between models would need several
  sessions per backend and one `Config` for all of them; out of scope.
- **What streams is limited today.** Only llama-shaped projections stream (from
  the closed streaming plan, item A1: LFM3's convolution projections, about 13%
  of its parameters, stay resident; qwen35's DeltaNet projections and others are
  to confirm), and an MoE model pages its experts only, its dense part staying
  resident (`moe_expert_budget`'s doc). A fully held paged MoE model runs
  without decode replay (the closed pager-eviction plan's step 5 is unbuilt: 177
  against 186 t/s), and the closed streaming plan holds paged MoE to the
  resident path by a loose comparison, not bit for bit.

**What partial demotion buys.** Taking a cold model's slots away a few at a time
frees VRAM without a reload stall, and both models keep serving. What it costs
is decode speed once the model evicts: the evicting controls of
`docs/internals/disk-streaming.md` §9 (RX 7900 XTX; budgets 800M, 512M and 1G)
decoded Qwen3-1.7B at 58.8 t/s against 479, ERNIE-4.5-0.3B at 72.6 against 450,
SmolLM3 at 21.6 against 228, with prefill unchanged. A short reply to a long
prompt hardly notices; a long reply may cost more than reloading the model would
have. Choosing between the two needs the reload times T0 measures and the trace
M4 records.

**Conclusion.** The core design is **shares**: the ledger gives each model a
byte share of its device, the model's placement fills its share by tiers, and
demoting or promoting a model is changing its share. Parking is a share of zero.
Whole-model park and load is built first, because every ladder ends in it (a
streamed model still holds its non-streaming groups, its pools' floors, its KV
and its pipelines), it works for every kind of model (MoE, CPU, Metal, models
whose projections do not stream), and it needs no new mechanism. Partial
demotion is the refinement after it, for dense Vulkan models first, because it
needs a VRAM pool that can give slots back (slice D2 here, no plan has it),
every projection streaming (the closed streaming plan item A1) for full effect,
and for MoE the paged replay (the closed pager-eviction plan step 5), the
weight-alias promotion (`pager::WeightAliases`,
`VulkanBackend::promote_moe_layer`) and the pager drop (`retire_pager`), and a
bit-identity check of paged against resident MoE. Since shares are the interface
from M3 on, the D slices change what a model does inside its share, not the
manager.

## What a transition costs

Parked holds the `SeamModel`'s parsed metadata and tokenizer, and nothing on the
device. The f32 token table is built only by a host-gather path and is
`n_vocab * n_embd * 4` bytes once built (`SeamModel::token_embd`'s doc), so a
parked model that ever ran one must drop it. Per model: not measured.

| Transition         | Re-done                                                                                                                                                                      | Measured?                                                                                                                                                                                                                                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Declared → Parked  | parse, map, tokenizer                                                                                                                                                        | not measured: time and host bytes per model                                                                                                                                                                                                                                                                         |
| Parked → Resident  | device creation, tuning resolve, the fit, weight upload (from the mapping, or through the host tier), pipeline creation (from the pipeline cache file when warm), slot forks | the startup log prints `warmup: pipelines compiled in`; `docs/testing/gpu-tolerance/reference-cache.md` records ERNIE-21B's first GPU run at 6.4 s against 1.1 s after; `pcache.rs` records about 5 s of cold pipeline creation for a DiffusionGemma forward. Split by part, warm and cold page cache: not measured |
| Resident → Parked  | queue idle, drop: frees weights, every slot's KV (the prefix cache is lost), the host tier, pipelines; saves the pipeline cache                                              | not measured: time to drop, and the room returned against the room taken                                                                                                                                                                                                                                            |
| Demote and promote | slots evicted or filled; no rebuild (slices D1 to D3)                                                                                                                        | decode at an evicting budget is the `docs/internals/disk-streaming.md` §9 figures above; the time to give back and refill a share: not measured                                                                                                                                                                     |

## One memory budget across models

**Device memory.** Within a model, placement stays the owner and the rule stays:
the estimate equals the allocation (the closed caps/refusals plan S2,
[`kv-estimate-left`](../backlog/kv-estimate-left.md)). Across models the
manager's ledger is the single owner, through the shares. Placement sizes
against the share instead of the whole room (`alloc_room()` capped by it). A
model with no declared share gets the whole device when resident and is never
resident beside another model on that device; nothing changes for a single-model
server. `kernels.vulkan.max_vram` is not a share: it subtracts every other use
from the limit, other models included.

**Host memory.** [kv-disk-store](kv-disk-store.md) decided one `HostLedger`
(slice R1) with a fixed order of classes: live KV spill (mandatory), the
weights' host tier (elastic), cached KV blocks (elastic, lowest). This plan
inherits the ledger and the order, and extends them in two places:

- **Between models inside a class**, the elastic shares go to resident models by
  the manager's recency, the most recently used first, the same direction as
  [kv-disk-store](kv-disk-store.md)'s disk budget. A demoted model's evicted
  blocks land in its host tier under this rule.
- **Parked models' own host memory** (above) is a mandatory entry while they are
  declared; a manager-owned host copy of a parked model's weights, if ever built
  (decision 4), would be a new elastic class (decision 10).

Until R1 lands, each model's host tier is sized from the OS probe at its own
load, so the first model loaded takes half of what is available and keeps it:
the arenas cannot shrink until [kv-disk-store](kv-disk-store.md) R3. Serving
several streamed models therefore waits on R1 (pricing) and R3 (giving back).

**Where two plans would fight over the same bytes:**

| Bytes                                            | Plans                                                                                              | Owner                                                                                                                                                       |
| ------------------------------------------------ | -------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Free VRAM on a device                            | promotion at safe points (`seam::next_promotable`, `MoePromotion`)                                 | the manager: the promotion policy promotes inside its model's share, or it fills the room the manager freed to load another model                           |
| "Held by others" in `settle_vram_reading`'s wait | `settle_vram_reading`                                                                              | another model in this process is not an "other": the manager frees it. Whether one process's two devices count in each other's budget usage is **to check** |
| A spilled KV cache's host part                   | [kv-disk-store](kv-disk-store.md) R0/R1, the spill                                                 | the ledger, mandatory class, per model                                                                                                                      |
| The weights' host tier                           | streaming & eviction (`docs/internals/disk-streaming.md`); [kv-disk-store](kv-disk-store.md) R1/R3 | the ledger, elastic class, split by the manager's recency                                                                                                   |
| KV blocks on disk                                | [kv-disk-store](kv-disk-store.md) (`kv.disk_size`, LRU model first)                                | [kv-disk-store](kv-disk-store.md)'s store, unchanged: the manager does not own disk                                                                         |

Inherited and not re-argued: the declined whole re-placement
(`docs/internals/disk-streaming.md` §3.8) inside a running model (the manager
parks a model whole or changes its share; it never re-places it in place), the
"never demote" rule for experts, which holds until the D slices give demotion a
share to answer to, [kv-disk-store](kv-disk-store.md)'s same-setup-only key, and
the closed streaming plan item A4 (`--parallel N` under a tight host budget,
[`tiered-paging-phase4-5`](../backlog/tiered-paging-phase4-5.md)) applying per
model.

## Eviction

The closed pager-eviction plan (`docs/internals/disk-streaming.md` §1.5) found
that bookkeeping cost matters only with thousands of items, that recency alone
loses to a sweep or a burst of rare items, and that the policy is chosen by
replaying recorded traces against Belady's bound before building. A server has a
handful of models, so the bookkeeping is free and a miss costs a reload of
seconds; the method carries over, the data structure does not.

**Never demoted or parked:** a model with a lease (a slot permit held), a pinned
model, and a model with requests waiting for it while another has none.

**What "cold" means**, the candidates:

1. **Recency** (LRU across models): simple, and what
   [kv-disk-store](kv-disk-store.md) uses for disk. Loses when one heavy model's
   burst displaces a steady one.
2. **Recency weighted by reload cost** (GreedyDual style: value = priority plus
   the measured load time, aged): keeps the model that is expensive to bring
   back. Needs T0's load times.
3. **Frequency with aging**: protects the steady model; needs a window.

Recommended: 1 with pins and priority first, recording a trace (model, arrival,
duration, load, park and share events) from the first serve slice, and 2 or 3
only if the simulator shows a gap worth closing, as the closed pager-eviction
plan did.

**Thrashing** when the requested models do not fit together:

- **Minimum residency:** a loaded model stays for `serve.min_resident_secs`
  before it may be parked.
- **Batching per model:** when a model becomes resident, its queued requests run
  before the next switch, up to `serve.switch_hold_secs` while other models
  wait.
- **Demote instead of park** (D slices): a smaller share keeps both models
  serving, slower, with no reload stall.
- **Refuse early:** with a queue timeout set, a request that cannot be served in
  time is answered `503` with `Retry-After` instead of waiting.

## Contention, still to build

- **The next model to load** is the one whose oldest request has waited longest,
  after the running model's batching hold.
- **One load at a time per process** holds because two concurrent uploads spike
  host memory, and an integrated GPU's uploads come out of the same RAM. One at
  a time per discrete device is a later relaxation once measured.
- **Separate `StepGate`s:** two models on one device are two devices to the
  driver, and nothing arbitrates their submits.
- **Devices:** a model is declared on a device; placing one on the device with
  the most room when it loads is not built. Multi-GPU splits of one model are
  out of scope.
- **A context limit before the first load** is not known: placement re-clamps
  it. `/v1/models` leaves `context_length` out until then.

## KV state of a parked model

- **Before [kv-disk-store](kv-disk-store.md):** lost. Every slot's KV and the
  prefix cache go with the backend; the next request prefills. A demoted model
  keeps its KV: the D slices take weight slots, not KV.
- **Kept in RAM:** declined. It is [kv-disk-store](kv-disk-store.md)'s RAM block
  cache (S10) by another route, with a second format.
- **After [kv-disk-store](kv-disk-store.md) S5 and S6:** at park, the slots'
  full blocks not yet stored are captured through S5's path; a request after the
  wake finds them through S6's chain lookup like any other. No path of its own.
  Models [kv-disk-store](kv-disk-store.md) refuses (unrecoverable recurrent
  state until S9, the DeepSeek V4 compressed caches) lose their KV, logged once
  per park.

## Configuration

The keys are in [`config.md`](../config.md). M4 sets the defaults of
`serve.min_resident_secs` and `serve.switch_hold_secs` from its thrash
measurement. The model set is read at startup only (decision 13).

## Verification

Under the accuracy rule, every slice shows its output unchanged:

- **Bit identity:** runs on a reused resident are held to a fresh backend by
  `verify` mode. For serve, a model parked and loaded again answers a fixed
  prompt with the same logits row as one never parked, and a model demoted and
  promoted again the same as one never demoted. This holds only when the
  placement is the same: `docs/testing/gpu-tolerance/findings.md`, "Placement
  and the prefill chunk", records that the prefill chunk alone changes greedy
  tokens. So the first load's placement (context, chunk, KV formats) is recorded
  and kept through demotion and reload, a reload that cannot reproduce it is
  refused (decision 8), and the test asserts the placement first.
- **Stale state** (the project has shipped bugs of this class: the recurrent
  state inherited after a reset or warmup, rings recycled before a rewind,
  forked rings sized from the wrong chunk, Q8_0 seeds without scales): the first
  request after a wake equals a fresh process's on a recycled slot; a qwen35
  model and a sliding-window model reused across runs, across a park and across
  a demotion; `ForcedLogits::kernels` lists only the run's own kernels; a replay
  recorded before a demotion is not replayed after it (the placement epoch
  moves).
- **Budget:** after every transition (load, park, demote, promote, a model
  loaded beside another), the ledger's charge for each model equals what the
  device reports this process holding, read the way
  `kv_buffers_commit_no_more_than_their_price` reads heap usage; a park returns
  the room its load took and a demotion the slots' bytes (the leak
  `backend_drop_frees_device_after_moe_pager` once caught, repeated over many
  cycles). [`kv-estimate-left`](../backlog/kv-estimate-left.md)'s unexplained
  remainder past the estimate is reported, not hidden.
- **Thrash:** the policy as a pure function on a scripted clock and request
  trace (CI); end to end, two small models that do not fit together under
  `INFR_MAX_VRAM`, alternating requests, with the load count held under the
  bound minimum residency sets.
- **Failure paths** not driven yet: an allocation refused while another model is
  resident, and a shutdown during a load (whether the upload polls the latch is
  **to check**). A failed load after a park, a poisoned backend and a timed-out
  park have tests in `manager/ledger_tests.rs`.
- **Each test is seen red first:** a planted carry-over (a kernel list not
  reset, pins kept) fails the identity and stale tests.
- **Not testable without real load:** policy quality, latency and fairness under
  real traffic; contention between two resident models on one device (separate
  `StepGate`s, so nothing measured shares the GPU fairly); page cache warmth on
  reload; Metal, which reports no device room
  ([`decode-attention-kv-fit-checks`](../backlog/decode-attention-kv-fit-checks.md)'s
  first bullet) and has no hardware here.

## Slices

Each ships alone, through coder then reviewer, with a test that can fail. T0
blocks nothing.

| #   | Slice                                                                                                                                                                                                                                                               | Depends on                                                                                                                                                                                                               | Unlocks                                                            |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------ |
| T0  | Measure only: per forced run, backend creation, weight upload, pipeline creation (warm and cold pipeline cache) and the run itself, gate models, both GPUs; and the gate with the CPU-reference cache off, cold and warm, alternated in a quiet window on both GPUs | —                                                                                                                                                                                                                        | reload costs for M4 and D3                                         |
| M3  | The rest: a byte budget per device, placement sized against the share, percentage shares, the measured charge, the chosen chunk and KV formats in the recorded placement, a retry back-off and a park timeout                                                       | —                                                                                                                                                                                                                        | co-residency that adds up; expert placement Q and D read the share |
| M4  | Policy under contention: pins, priority, LRU, minimum residency, the batching hold, the queue timeout; the trace recorder and the thrash test                                                                                                                       | M3                                                                                                                                                                                                                       | the policy measurement                                             |
| M5  | Streamed models priced in the host ledger, split by recency; give back on park                                                                                                                                                                                      | M3, [kv-disk-store](kv-disk-store.md) R1 and R3                                                                                                                                                                          | several streamed models in one server                              |
| M6  | KV through the disk store at park                                                                                                                                                                                                                                   | M2, [kv-disk-store](kv-disk-store.md) S5 and S6                                                                                                                                                                          | parked conversations survive                                       |
| D1  | Load a demotable dense model streamed with a slot for every block, its chunk pinned to the resident one; bit identity against resident and decode within the figures of `docs/internals/disk-streaming.md` §9                                                       | M3, [`float-dense-streaming-left`](../backlog/float-dense-streaming-left.md) (the fusion for the last percent)                                                                                                           | the top rung of the ladder                                         |
| D2  | VRAM pools that give slots back and take more: a pool's arena in several BDA buffers, a buffer freed once its slots are evicted, a buffer added to grow; the placement epoch moves on both                                                                          | D1                                                                                                                                                                                                                       | shares that shrink and grow; also the bigger-arena fallback        |
| D3  | The manager lowers and raises shares: demote by D2, the host tier takes the blocks, promotion by the pager's fill; the policy chooses demote or park from T0's reload costs and M4's trace; `/status` gains `streamed_slots` (held of total) for a demoted model    | D2, M4, M5; the closed streaming plan item A1 for models beyond llama-shaped projections                                                                                                                                 | partial demotion for dense models                                  |
| D4  | The same for MoE expert pools                                                                                                                                                                                                                                       | D3, the closed pager-eviction plan step 5 (paged replay), the weight-alias promotion (`pager::WeightAliases`, `VulkanBackend::promote_moe_layer`) and `retire_pager`, a bit-identity check of paged against resident MoE | partial demotion for MoE models                                    |

Before [kv-disk-store](kv-disk-store.md) lands: T0, M3, M4, D1 and D2. The
promotion policy (`seam::next_promotable`, `MoePromotion`) and the pager drop
(`retire_pager`) are what must read the share once M3 exists.

## Open decisions for the owner

**Built as this plan recommended; no answer from the owner is recorded:** model
tables keyed by id (1); `infr multi` kept (2); an unknown id falls back to the
default model (3, which now also loads it); the `200` held until the slot (6);
no share means the whole device and no co-residency (7); a reload that cannot
reproduce the first placement is refused (8); each model's own sampling defaults
(9); a load whose waiters all left completes (11); the gate's configurations
outside its prompts (12); `verify` in CI (15). `serve.queue_timeout_secs`
exists, off by default (5). Still open:

- **4. A host copy of a parked model's weights.** None beyond what the OS keeps
  (free, uncounted, gone under pressure, and `paging.release_uploaded` already
  drops the mapping's pages after a resident upload), or an arena the manager
  owns (counted, survives pressure, costs host RAM the KV tiers want). With the
  D slices the host tier under a demoted model is that copy while the model is
  resident. Recommend none for parked models, until T0 measures a cold reload
  against a warm one.
- **10. Order of a manager-owned host copy** in
  [kv-disk-store](kv-disk-store.md)'s ledger, only if decision 4 builds one:
  below the weights' host tier (it saves one reload per wake, a per-burst value)
  and above cached KV blocks, recommended, or below them.
- **13. Config reload and `SIGHUP`.** Nothing by design: changing the model set
  is a restart (recommended); or re-read the model table on `SIGHUP`, adding and
  parking models. Either way `SIGHUP` should drain like `SIGTERM` instead of
  ending the process without the GPU drain, which is a fix of its own, not part
  of this plan.
- **14. Demotable models load streamed.** Under the D slices a model that may be
  demoted loads streamed from the start (within 2% of resident decode on the
  figures in `docs/internals/disk-streaming.md` §9, bit-identical at the same
  chunk), or loads resident and is parked whole when its share must shrink.
  Recommend streamed only for models with a `min_vram` set, so nothing changes
  for the rest.

## Out of scope

- Continuous batching, within or across models: within one model it is planned
  in [batched-decode](batched-decode.md).
- Multi-GPU splits of one model (pipeline, tensor and expert parallel) under the
  manager: they bypass the tiers too (the closed streaming plan item A5); a
  declared model that asks for one is refused by name.
- One backend, pager or allocator shared by several models.
- Moving a resident model between devices without a park.
- Adding models at run time through the API; the set is declared.
- Rate limits per client (declined, `docs/server.md` "Rate limiting"), and
  sharing residents between processes.
- Metal beyond a model count: it reports no device room to budget against.
