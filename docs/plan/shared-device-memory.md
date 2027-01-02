# One driver connection and one weight memory for every model

**Status:** draft 2027-01-02, design approved by the owner the same day; the
slices are still to be checked against the code. No code yet. It is built on its
own branch and A/B tested there against `main`.

It replaces the demotion slices D1 to D4 of the
[model manager](serve-model-manager.md) and its decision 14: a model does not
have to be loaded streamed to shrink later. Every resident model can.

## Goal

- All models on a card share one `VkDevice`, its compiled pipelines and one pool
  of memory, so that room one model gives up goes to another without a round
  trip through the driver.
- Weights are stored layer by layer, so that any layer can be freed, moved or
  put back while the model stays loaded.
- A model that has all its layers on the card runs as fast as today. `min_vram`
  stays as the optional smallest share of a model.

## What stands in the way today

- **Each `VulkanBackend` makes its own device.** Only the instance is shared
  (`device_select::shared_vk`). `VulkanShared` mixes facts of the device
  (handles, queues, capabilities, pipelines, memory pool, staging ring) with one
  model's state (tuning, dispatch caps, counters, the precision log,
  `max_vram`).
- **Resident weights cannot be freed one by one.** `BdaWeightArena` packs
  tensors into blocks with a cursor that only moves forward, and a block lives
  as long as any tensor in it.
- **Resident and streamed are fixed at the cold init.** The pager has what is
  needed for moving weights (slots, `placement_epoch`, a recording that is made
  again when the epoch moves), but only a model loaded streamed uses it.

## Slices

Each is useful on its own, and the work can stop after any of them.

1. **V1: split `VulkanShared`** into what belongs to the device and what belongs
   to one model. A refactor: no change in behaviour, each step a move or a cut.
2. **V2: one device for every model on a card.** A process-wide device per
   physical device, with one memory pool, pipeline cache and staging ring. Queue
   submits and lost devices need an answer first (Risks).
3. **V3: weights by layer.** The arena groups tensors by layer and can free a
   layer and take it back. Nothing moves yet.
4. **V4: moving layers.** A layer of a resident model is dropped and refilled
   from the host tier or the file, and the epoch makes the recording again.
   While a layer is missing, the model runs as a streamed one does now.
5. **V5: the manager shrinks and grows shares** with V4, down to `min_vram`. It
   chooses between shrinking and parking from T0's reload times. MoE expert
   pools follow on the same mechanism.

## How it is tested

- **A/B against `main`, ABBA, after every slice** (the owner, 2027-01-02), on
  the same card in one quiet window: load time, pp512 and pp2048 at depth 0, 4k
  and 16k, tg128 at depth 0 and 16k, on a small, a large and a MoE model. A full
  model may not be slower, beyond the spread between two runs of the same
  binary. Each machine runs it on its own cards, and at least one integrated GPU
  is among them.
- **Same bits:** logits and KV of a full model equal `main`'s on the same card,
  and a model that was shrunk and grown again equals one that never was.
- **Two models:** loaded together, alternating requests give what each gives
  alone; one model's tuning never reaches the other.
- **Memory:** after a model is dropped or shrunk, the driver's own figure of
  used memory falls by what was given up, or the pool shows it free.

## Risks

- **A lost device takes every model on it along.** Today a hang is contained to
  the backend it happened in, as far as the driver allows. V2 has to rebuild the
  device and load the models again, and refuse requests meanwhile.
- **Settings that are fixed at device creation** (enabled features and
  extensions, the queue family) become common to all models. Any that a model's
  config can change today has to be found and decided.
- **The manager's ledger** reads each device's live budget; with one pool, free
  room inside the pool counts too.
- **Tests build many backends in one process** with different settings. They
  must be able to ask for a device of their own.

## Not in this plan

- Two models running on the card at the same moment: they still take turns.
- Sharing between processes, and between cards.
