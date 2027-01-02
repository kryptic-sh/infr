# Models that share a card's memory

**Status:** reviewed 2027-01-02, not started; the owner approved the goal and
decided the open questions the same day. No code yet. It is built on its own
branch, `mxaddict-pc/model-memory`, and each slice lands on `main` alone.

It replaces the demotion slices D1 to D4 of the
[model manager](serve-model-manager.md) and its decision 14: a model does not
have to be loaded streamed to shrink later.

## Goal

A resident model can give up layers to make room and take them back, and a model
that has all its layers on the card loses no speed. `min_vram` is the optional
smallest share of a model. Its floor is what never moves (globals, the staying
weights of each layer, the KV cache) and what moving needs (the landing slots
and the staging ring).

Not every model can: EXL3 models, MoE models before S6, Metal, and a model with
one of the four kernel settings below switched on are parked whole.

## What the code does today

- **Weights have memory of their own.** Weight blocks, pager arenas and KV
  buffers are dedicated allocations (`PoolUse::Dedicated` in `bda_weight_alloc`,
  `alloc_arena_bda`, `make_alloc`). A freed block goes back to the driver, where
  another device of the process can take it, so shrinking needs no device shared
  between models.
- **`BdaWeightArena` keeps every block** through its own `Arc` until the backend
  drops, and packs tensors first-fit without knowing their layer:
  `Backend::alloc` gets a size and a use. Only the binder (`MoeBinder::bind`)
  and `WeightLayout::layers` know the layer.
- **No epoch covers a resident model.** `current_replay` returns early unless
  `dense_paged()`, and `placement_epoch` belongs to `DensePagerSession`. A
  recording holds addresses and descriptors. `WeightAliases` has a revision, for
  promoted MoE layers.
- **Resident and streamed weights share their kernels** (`quant_linear`,
  `float_linear`) on the default settings. They differ with four settings that
  no row of `table.toml` turns on, `gemm.cm8`, `gemm_f8cm.enabled`,
  `gemm.i8_coopmat_q8` and `gemm_bf16cm.enabled`, and perhaps in
  `lower_e2b_gate`.
- **A crash marks every Vulkan model failed.** `SeamGenerator` and
  `ParallelGenerator` ask `any_backend_poisoned()`, which is one flag for the
  process and is never reset, although the poisoning itself is per
  `VulkanShared`.

## Slices

S1 does not wait for S0. S5 needs the manager plan's M3 and M4, which are built
there.

- **S0, measure.** The manager plan's T0 (load, drop, reload; warm and cold),
  and, per driver (RADV, ANV, NVIDIA, AMD's Windows driver): freeing a layer's
  block, allocating it again and the wait until the live budget shows it
  (`RELEASE_SETTLE`); and for one, two and three open devices the time to open
  one, its driver memory and its pipelines with a warm cache file.
- **S1a, a crash stays with its backend.** Each engine gets a cloneable handle
  to its own backend's poison state, since a running generation holds the
  model's lock, and asks that instead of `any_backend_poisoned()`. `/health`
  keeps its empty body and answers 503 while any model needs a restart;
  `/status` and `/v1/models`, which ask for the key where one is set, name the
  failed model. Tests: in `infr-vulkan`, one of two backends is poisoned through
  `set_gpu_wait_timeout_ms` (a test-only function there) and the other still
  runs a graph; in `infr-server`, with stub generators, the other model still
  answers.
- **S1b, load it again after a lost device.** After `ERROR_DEVICE_LOST` the
  engine is dropped and its model loaded again; the manager lifts `suspect` and
  `Failed`. After a timeout the work may still run and its memory stays taken,
  so loads on that card are refused and a restart is asked for. Every path that
  skips freeing once `poisoned()` is set (`VulkanShared::drop`,
  `release_stamp_query_pool`, `drain_staging_ring` and the others) has to tell
  the two apart, since a device may be destroyed only after its children. Test:
  a planted "lost" on an idle device; the device is destroyed, its memory comes
  back and the model answers. `/health` goes back to 200 once the model is
  loaded, and stays 503 after a timeout; `docs/server.md` ("a restart is the
  only remedy") follows.
- **S2, weights by layer.** The binder sets a layer scope, a method of `Backend`
  that does nothing by default. Each layer has two groups: the **movable**
  weights (what `dense_stream_groups` lists) in a dedicated block of exact size,
  or several where `max_mem_alloc_size` asks for it; and the **staying** ones,
  packed with the globals as today. Staying are weights rewritten at load (NEOX
  permutation, the `bailingmoe3` M-RoPE weights, `qwen3next`'s split `ssm_in`
  and `ssm_ba`), weights read by other ops than `Op::Linear`, streamed F32
  weights that `lower_e2b_gate` skips, and weights imported under
  `memory.placement=system` (`Backing::Imported`). Expert banks get a group of
  their own for S6. Allocations outside a layer scope (`upload_resident_layer`,
  the MTP head) keep today's first fit. `weight_arena_price` and `arena_fit`
  change in the same slice.
- **S3, one table of weight locations.** The table owns the movable blocks;
  `SeamWeights::wbufs` keeps a stand-in for each movable weight, since a buffer
  there would hold its block for every slot. The table has a revision, which
  replay and chained decode check, and an entry can say "missing".
  `WeightAliases` merges into it. Ops take a location, which is a buffer or an
  address. Every forward that is not replayed now looks weights up, so this
  slice is also timed at `pp4` on a 0.6B model. Test: a whole layer is moved to
  a new block and the old one freed, with equal bits; seen red without the
  revision check.
- **S4a, a streaming session beside a resident model.** `DensePagerSession` is
  built at load today, with pools of its own. This slice builds one later, with
  just the landing slots and the staging ring. Both are allocated before
  anything is dropped, and a refusal leaves the model whole.
- **S4b, drop a layer,** at the safe point `moe_promote` uses, under the gate
  and after a drain. The layer is then staged on every pass, by S4a's session,
  from the mapped file, since a model loaded resident has no host tier. The
  prefill chunk stays pinned. A shrunk model runs chunk by chunk, not
  layer-major, unless that memory (`stream_layer_major_bytes`) was reserved too.
  Only tests call it until S5.
- **S4c, load it back,** and replay returns. Only tests call it until S5.
- **S5, the manager moves shares,** in three slices: shrink for a load that
  waits; grow back; choose between shrinking and parking. It replaces the built
  rule that a model without a share owns the card (`prepare_device_for_load`,
  decision 7 of the manager plan) by decision 3 below. A draft model is charged
  with its target. A shrink does not change the disk store's identity key.
  `/status` shows for a shrunk model how many of its layers are on the card, of
  how many. Where several shrunk models need RAM,
  [kv-disk-store](kv-disk-store.md)'s host ledger comes first.
- **S6, MoE expert pools** on the same table: the reverse of
  `promote_moe_layer`, with a `MoePagerSession` built later as in S4a. Until
  then MoE models are only parked, and dense streaming and expert paging are not
  combined. The GPU picks the experts, so a paged MoE model decodes without
  replay until all layers are resident. Cut into slices once S4 is in.
- **S7, streamed loading moves over,** in two slices: a model too large for the
  card starts with missing layers; then the dense pools, `DensePlan`, the
  placeholders and `StreamedSlots` go. The host tier, the staging ring and
  layer-major prefill stay. The reason is one path instead of two: replay for a
  model that evicts is worth about 0.45 ms a token, at most 2.6% on the recorded
  cases, and the bus sets the rest.
- **S8, Metal,** in a plan of its own. Its device is shared already, its memory
  is the system's, and each weight has a buffer of its own, so S2 may not be
  needed there. The gain is a model larger than memory. It needs a Mac to
  measure on; until then Metal models are only parked.
- **S9, one device for the models of a card,** only if S0 shows that a device of
  their own costs too much. Below.

The CPU backend is not part of this: the OS pages its mapped weights.

## S9: one shared device, if it is built

It would share compiled pipelines, the driver's memory per device and one count
of used memory. It needs first:

- **`VulkanShared` split** in slices that each land on `main`: counters and the
  precision log; submit caps and clocks; memory accounting and `max_vram`; the
  load's staging ring and progress bar (`weight_pb`, so that one model's load
  cannot catch another's upload); tuning and masked capabilities.
- **Synchronisation:** a command pool and a wait fence per model, every submit
  through `submit_queue`'s lock (`upload_staged_ring` and `tp_submit_wait_free`
  go around it), and a rule for barriers between models. One gate per device is
  not the answer: a resident model would stop while another loads.
- **Lifetime:** a registry of `Weak` references, since a device that never
  closes never saves its pipeline cache nor disarms the crash marker
  (`PcachePersist::finish`).
- **Pipeline keys** with the whole `Shape`, `wave64`, the descriptor layout and
  the SPIR-V hash.
- **Sharing only between equal settings.** Everything fixed when the device is
  made (queue family, masked features, `gemm.cm8`, `gemm.float_cm8`,
  `attn_flash.cm8`, the tuning file, `memory.*`, the wait timeout) has to match;
  otherwise the model gets a device of its own, as tests and the trial import
  do.

## How it is tested

- **Speed, ABBA against the branch's merge base** (the owner, 2027-01-02), in
  one quiet window: load time, pp512 and pp2048 at depth 0, 4k and 16k, tg128 at
  0 and 16k, on a small, a large and a MoE model. A whole model may not be
  slower, beyond the spread between two runs of one binary. Each machine runs it
  on its own cards, an integrated GPU among them.
- **Same bits** as the merge base for a whole model, while shrunk at the pinned
  chunk, and after growing back.
- **Two models with different tuning:** alternating requests, and a load during
  a decode, give each model the logits, kernel list, caps and counters it has
  alone **at the same placement**, since with less room a model may get another
  chunk or KV format, which changes bits. A planted leak is seen first.
- **Memory:** the second model loads into the freed room, over many cycles of
  layers of different sizes; the driver's own figure falls by what was freed. On
  an integrated GPU the system's available memory is read instead, and under
  Windows the live budget after the wait, with another program holding memory.

**When it stops:** if S2, S3 or S4 costs a whole model speed that cannot be won
back, that slice stays off `main` and the owner gets the figures.

## Decided by the owner (2027-01-02)

1. One device for the models of a card (S9): decided after S0's figures.
2. After a crash, infr loads the models again by itself when the driver reports
   the card as lost; after a timeout it asks for a restart.
3. A model with no declared limit may be shrunk, unless it is pinned.
4. Shrink or park: whichever costs less time, from the measured load times.
   Shrink where a reload would take longer than the slower reply.
5. Models too large for the card move to the same path (S7), as the last step
   before Metal.

## Not in this plan

- Two models running on the card at the same moment: they still take turns.
- Sharing between processes and between cards; models split over several GPUs.
