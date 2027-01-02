# Models that share a card's memory

**Status:** draft 2027-01-02, in review; the owner approved the goal the same
day. No code yet. It is built on its own branch, `mxaddict-pc/model-memory`, and
each slice lands on `main` alone.

It replaces the demotion slices D1 to D4 of the
[model manager](serve-model-manager.md) and its decision 14: a model does not
have to be loaded streamed to shrink later.

## Goal

Any resident model can give up layers to make room and take them back, and a
model that has all its layers on the card loses no speed. `min_vram` is the
optional smallest share of a model. Its floor is what never moves: globals,
weights that do not stream, the KV cache and the staging ring.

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
  `float_linear`) on the default settings. They differ with `gemm.cm8`,
  `gemm_f8cm.enabled`, `gemm.i8_coopmat_q8` and `gemm_bf16cm.enabled`, and
  perhaps in `lower_e2b_gate`.
- **A crash marks every Vulkan model failed.** `SeamGenerator` and
  `ParallelGenerator` ask `any_backend_poisoned()`, which is one flag for the
  process and is never reset, although the poisoning itself is per
  `VulkanShared`.

## Slices

1. **S0, measure.** The manager plan's T0 (load, drop, reload; warm and cold),
   and, per driver (RADV, ANV, NVIDIA, AMD's Windows driver): freeing a layer's
   block, allocating it again and the wait until the live budget shows it
   (`RELEASE_SETTLE`); and for one, two and three open devices the time to open
   one, its driver memory and its pipelines with a warm cache file.
2. **S1, a crash stays with its backend.** Each engine asks its own backend.
   After `ERROR_DEVICE_LOST` the engine is dropped and the model loaded again.
   After a timeout the work may still run and its memory stays taken, so loads
   there are refused and a restart is asked for. `Drop` leaks in both cases
   today and has to tell them apart. Two slices: the flag, then the reload.
3. **S2, weights by layer.** The binder sets a layer scope; one dedicated block
   of exact size per layer, several where `max_mem_alloc_size` asks for it, and
   a group for embeddings, the head and other globals. `weight_arena_price` and
   `arena_fit` change in the same slice.
4. **S3, one table of weight locations** with a revision that replay and chained
   decode check, grown from `WeightAliases`. An entry can say "missing". The
   compiled multi-row plans (`DenoiseCache`) check it too. Nothing moves yet.
5. **S4a, drop a layer,** at the safe point `moe_promote` uses, under the gate
   and after a drain. The layer is then staged by `DensePagerSession`'s own
   staging, not by a second one. What stays: weights rewritten at load (NEOX
   permutation, the `bailingmoe3` M-RoPE weights, `qwen3next`'s split `ssm_in`
   and `ssm_ba`), weights read by other ops than `Op::Linear`, and EXL3. The
   prefill chunk stays pinned, and the staging ring is reserved before the first
   drop.
6. **S4b, load it back,** from the host tier or the file, and replay returns.
7. **S5, the manager moves shares.** Needs the manager plan's M3 (a byte budget,
   sizing against the share, the measured charge) and M4, and
   [kv-disk-store](kv-disk-store.md)'s host ledger where several shrunk models
   need RAM. A draft model is charged with its target. A shrink does not change
   the disk store's identity key.
8. **S6, MoE expert pools** on the same table. The GPU picks the experts, so a
   paged MoE model still decodes without replay until all layers are resident.
9. **S7, streamed loading moves over.** A model too large for the card starts
   with missing layers; the dense pools, `DensePlan`, the placeholders and
   `StreamedSlots` go. The host tier, the staging ring and layer-major prefill
   stay. The reason is one path instead of two: replay for a model that evicts
   is worth about 0.45 ms a token, at most 2.6% on the recorded cases, and the
   bus sets the rest. Until then S2 to S4 must not block it: ops take a
   location, which is a buffer or an address.
10. **S8, Metal.** Its device is shared already and its memory is the system's.
    Weights by layer first, then a model larger than memory. It needs a Mac to
    measure on; until then Metal models are only parked.
11. **S9, one device for the models of a card,** only if S0 shows that a device
    of their own costs too much. Below.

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
  alone. A planted leak is seen first.
- **Memory:** the second model loads into the freed room, over many cycles of
  layers of different sizes; the driver's own figure falls by what was freed. On
  an integrated GPU the system's available memory is read instead, and under
  Windows the live budget after the wait, with another program holding memory.

## Decisions for the owner

1. One device per card: decided after S0 (recommended), or built anyway.
2. Reload by itself after a crash: when the driver reports the card as lost
   (recommended), or never.
3. A model with no declared limit may be shrunk unless it is pinned
   (recommended), or only when it is allowed.
4. Shrink only where a reload would take longer than the slower reply
   (recommended), always shrink, or always park.
5. S7: yes (recommended), or keep the separate path.

## Not in this plan

- Two models running on the card at the same moment: they still take turns.
- Sharing between processes and between cards; models split over several GPUs.
