# Paged MoE: copy and read only what is missing

**Status:** planned (2027-01-02).

**Goal:** for an MoE model larger than VRAM, a prefill chunk copies only the
experts that are not in VRAM yet, and experts missing from RAM are read from the
disk several at a time.

## What exists today

- **Whole layers in prefill.** When a chunk uses most of a layer's experts
  (`touch_all` in `stage_paged_experts`,
  `crates/infr-vulkan/src/adapter/paged_moe.rs`), `stage_whole_layer`
  (`crates/infr-vulkan/src/pager/moe/layer_stream.rs`) copies all of them into
  the staging ring. This is tested before the check whether they are all in VRAM
  already, so experts the card holds are copied too, in every chunk. The path
  also leaves nothing in VRAM, so prefill alone no longer fills the cache. It
  needs a staging ring in VRAM that the CPU can write, and a layer that fits
  half of the ring (an eighth of the budget, 256 MiB to 2 GiB). It came with
  `14ba1cd1c` (2026-12-25), for which no speed figure is recorded.
- **Disk reads one at a time.** `MoePagerSession::stage_role`
  (`pager/moe/staging.rs`) reads each missing expert on the forward's thread.
  The reader's fan-out (`plan_pieces` in `crates/infr-core/src/blockio.rs`) cuts
  only blocks above `MIN_CHUNK`, and a Qwen3-30B-A3B expert is about 0.9 MB, so
  each miss is a single read.
- [`tiered-paging-phase4-5`](../backlog/tiered-paging-phase4-5.md) finds that
  the fan-out already reaches the drive's limit. That was measured on large
  blocks, not on experts.

## What it can bring

- Qwen3-30B-A3B's experts are about 17.5 GB. At the 21 GB/s of staging in
  `docs/internals/disk-streaming.md`, copying all of them takes about 0.83 s per
  chunk, which caps prefill near 610 t/s for 512 rows wherever this path is
  taken. Before it, the same model reached 3,147 to 3,199 t/s on `pp512` at
  `paging.cache=20g` (same doc, "The paged MoE decode step"). If the path is
  taken there, it is a large loss.
- Reads: random 2.75 MB blocks went from 0.65 to 1.05 GB/s with four handles on
  Windows (same doc). For 0.9 MB on Linux it is unmeasured.

## Slices

`adapter/paged_moe.rs` is being split on another machine: start after that
lands.

1. **M0: measure.** `pp512` and `pp4096` of Qwen3-30B-A3B before and after
   `14ba1cd1c`, each from a cold cache and after a decode has filled it, with
   the pager's counters and the path each layer took. RX 7900 XTX at
   `paging.cache` 8g, 12g and 20g, RX 9060 XT at 8g and 12g; at 4g a layer does
   not fit half of the ring and nothing changed. Random reads of 1 MB at depth
   1, 4 and 16.
2. **M1: keep and use what fits** (RX 7900 XTX). Test `all_resident` before the
   whole-layer path. That alone helps only after a decode, so where the cache
   can hold every expert, prefill also goes back to the path that stores them.
3. **M2: a mixed layer** (RX 9060 XT). Resident experts from the arena and only
   the others through the ring, where M0 shows that a partly held layer is
   common. It needs an address per expert in the kernels.
4. **M3: reads in a batch** (RX 9060 XT, a model larger than its host's memory).
   Collect a layer's misses over its three roles, merge neighbours, and read
   them on several lanes. The background fills use the same reader: today one
   thread reads one expert at a time, and an expert that no token routed to
   comes off the drive cold (one 0.9 MB Qwen3 expert per 1.3 to 6.1 ms, with
   stalls of 48 to 200 ms, 2026-11-14). Why those reads slow a short decode is
   in [`moe-fill-left`](../backlog/moe-fill-left.md), first item; the same
   caveat applies to more reads in flight.
5. **M4: layer by layer for a long prompt** (RX 9060 XT), as dense streaming
   does, if M0 shows that chunks still repeat their reads. A paged MoE prefill
   has the same `ceil(P/ubatch)` structure and was never swept; whether the
   expert cache's locality makes it the same win is unknown. What limits the
   dense path is in
   [`paging-optimizations`](../backlog/paging-optimizations.md).

## Accuracy and other cards

Residency decides where bytes are read from, not what is computed: M1, M3 and M4
keep the output of the same kernel route, checked by the paged parity tests. M2
adds builds and leaves the existing SPIR-V as it is, shown by the shader
snapshots. M1 can change the kernel a layer takes, so it runs the tolerance case
for paged experts.

## Risks

- With little in VRAM, copying whole layers is probably right and stays.
- Where the file is in the page cache, M3 gains nothing. Spinning disks may
  lose, so the number of lanes is a setting.
