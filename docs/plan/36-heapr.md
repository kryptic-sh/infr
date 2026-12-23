# 36 — heapr, a GPU memory allocator crate

**Status:** Approved by the owner 2026-12-13, on condition that it was reviewed
first; reviewed. S1 done in kryptic-sh/heapr: heapr 0.2.2 and heapr-vulkan 0.2.0
are on crates.io (`heapr = "0.2"` and `heapr-vulkan = "0.2"` are workspace
dependencies). S2 (memory locations from heapr-vulkan, then pool placement), S3
(the device-memory count), S5 (explicit-type requests), S4a to S4c, and S4d Part
1 (`memory.act_pool_max_mib`) are on `main`, and `gpu-allocator` is completely
removed from workspace dependencies and dev-dependencies
(`pool/differential_tests.rs` retired; `pool/type_tests.rs` and `pool.rs`
unit/GPU tests own the placement and policy coverage). One check remains open:
S2's Raphael re-check under the AMD Windows driver
(`B-IGPU-STAGED-UPLOAD-CORRUPT` in `docs/backlog.md`).

Source: a read-only research report on `main`, code reads with no runs. Where
the report marks a claim as an inference, this plan says so. Nothing below was
measured for this plan, and every figure is quoted from the backlog entry that
owns it.

**Revised 2026-12-13** against 3054550f, 778ebeb1 and bc300e72 (infr's own
mirror of gpu-allocator's `CpuToGpu` behaviour in the staging sizing code) and
against an independent review of the plan. The checks below were read against
the resolved gpu-allocator 0.28.0 source.

## Why

**The decision (owner, 2026-12-08):** build a GPU memory allocator crate named
`heapr`. **Revised by the owner, 2026-12-13:** it is its own repository from the
start, kryptic-sh/heapr (public, MIT, the org's standard scaffolding), published
to crates.io. infr depends on the crates.io release, not on a workspace member.
Releases go through the org's shared actions in kryptic-sh/actions
(`crates-publish`, `github-release`). It serves infr first and crcbl (the
kryptic-sh GPU engine) later.

The owner has made the call to replace the allocator, which settles the question
`docs/backlog.md` B-POOL-GROWING-BLOCKS raised (own pooling of small buffers or
dedicated allocations in place of gpu-allocator's sub-allocation); the entry's
remaining items are listed under "pain points" below.

The pain points today, each in the backlog under the id given (the recycler's is
in S4d below):

- **B-POOL-GROWING-BLOCKS (2026-12-07).** gpu-allocator 0.28 grows its blocks,
  and a request larger than the current block gets its own `VkDeviceMemory`,
  which raises the allocation count (unmeasured on the XTX, Raphael and
  Windows). It frees an emptied block unless it is the last of its type, and has
  no trim or keep call, so a forward re-opens and destroys blocks every time:
  2-5% of prefill measured on the Xe1. That is why `recycle.rs` exists.
- **The recycler's churn on the MX550 (2026-12-08).** At the 64 MiB default the
  `Recycler` still churns: 19 opens over 11 forwards, activation peak 256.9 MiB.
  A larger cache costs memory (peak 1040.2 MiB against 976.2 MiB on main) on a 2
  GiB card.
- **B-GUARD-POOLED (2026-11-24).** The budget guard's ledger duplicates
  gpu-allocator internals: block sizes, type choice, free-list placement and the
  keep-last-block rule. `PoolLedger::lose` is sticky and charges whole blocks
  after any mismatch. On the RX 7900 XTX a 256 KiB pooled allocate-and-free
  cycle took 284-292 ns before the pooled-block charge (the tree before
  e63388a6) and 451-458 ns with it (the entry measured the same on the
  integrated GPU, 410-469 against 576-595). With no live budget the guard
  under-counts blocks. Pricing the reserve in whole blocks was declined, because
  it cost context.
- **B13 (2026-11-24), the `maxMemoryAllocationCount` item.** Each KV buffer
  counts as an allocation. DeepSeek V4-Flash has 272 allocations per slot; 15
  slots take 4080, which fits under the guaranteed 4096, so it is the 16th slot
  or the other allocations that cross it. The check is not atomic, and only KV
  allocations are admitted this way. B13 in `docs/backlog.md` records that RADV
  reports 4294967295 `maxMemoryAllocationCount` on both GPUs here (the RX 7900
  XTX and Raphael). On `office-infr` (2026-12-16), ANV
  (`Intel(R) Graphics (RPL-U)`, Mesa `26.3.1-arch1.3`) and NVIDIA
  (`GeForce MX550`, `620.85.02`) also report 4294967295; the RX 9060 XT and AMD
  Windows figures were not read, so the wall is real only where a driver reports
  little.
- **B-FIRST-BLOCK-COST (2026-11-30)** is not a pain point heapr fixes. The 64
  MiB `BDA_BLOCK_MIN` arena is infr's own bump allocator (`bda_weight_alloc`),
  which stays in infr; it is listed in the backlog for context only.
- **B-IGPU-STAGED-UPLOAD-CORRUPT (2026-12-01)** is a hazard the swap must not
  worsen, not a behaviour it preserves. On Raphael under the AMD Windows driver
  a 40 MiB upload comes back wrong, depending on which memory type gpu-allocator
  picks for `CpuToGpu` staging (the device-local host-visible type on a 256 MiB
  heap). An experiment that took the staging from host RAM (`GpuToCpu`) gave 0
  of 40 failures; it is not a chosen fix. The backlog entry has not chosen a
  fix. `docs/perf/vulkan-uma-memory.md`, "Raphael iGPU, AMD Windows driver",
  says some allocation and free orders pass 30 of 30 while the triggering
  sequence was never pinned down: the corruption depends on allocation and free
  order, which a swap changes. S2 has an explicit Raphael step for it.
- **B-ANV-UMA-BUDGET-GUARD (2026-11-27).** Under gpu-allocator 0.27 the first
  pooled activation opened a 256 MiB block that the room measurement missed.
  Since 0.28 the block is 4 MiB, but whether the failing test still sees the
  refusal is unmeasured.
- **B-GUARD-POOLED, the UMA spill item (2026-11-24).** The unified-memory spill
  still diverts a buffer that fits an open block: `make_buf_ex` spills any
  `GpuOnly` buffer once `device_local_room` is short of its size plus a margin,
  block room or not. The spill is decided before the guard, so it is a policy
  question for infr that heapr's `plan` would make answerable.

The streaming goal (disk to DRAM to VRAM, any model size on any hardware) needs
an allocator that can report reclaimable bytes, keep or release empty blocks on
request, and refuse by an exact allocation count. gpu-allocator has no such
hooks.

## What infr does today

Only `crates/infr-vulkan` depends on gpu-allocator (workspace pin `0.28`,
feature `vulkan`). `infr-metal` has no allocator: it calls
`newBufferWithLength:options:` directly. All Vulkan allocator traffic goes
through `pool::Pool`, which holds the allocator and a ledger behind one mutex,
and the only `allocate` call is in `make_buf_ex_once` in
`crates/infr-vulkan/src/lib.rs`. Verified by reading.

**The swap point.** `Allocator::new` is built with
`buffer_device_address: true`, so every `VkDeviceMemory` carries
`DEVICE_ADDRESS`, and with `pool::allocation_sizes()` (minimum block 4 MiB for
device and host, maximum 256 MiB for device and 64 MiB for host).
`make_buf_ex_once` creates the buffer at `fill_span(size)` (rounded up to 4
bytes) with `BUFFER_USAGE` (storage, transfer source and destination, indirect;
`device_address` adds `SHADER_DEVICE_ADDRESS`), exclusive sharing mode, and
requirements from plain `get_buffer_memory_requirements`. `linear: true` always,
so `bufferImageGranularity` never takes effect (infr has no images). The scheme
is `DedicatedBuffer` if `force_dedicated` or
`requirements.size >= DEDICATED_MIN` (32 MiB), else `GpuAllocatorManaged`. infr
does not query `VkMemoryDedicatedRequirements`. Location is `GpuOnly`,
`CpuToGpu` or `GpuToCpu`. Alignment comes only from `requirements.alignment`;
`bufferImageGranularity`, `minStorageBufferOffsetAlignment` and
`nonCoherentAtomSize` are never read.

**Allocation classes** (`make_alloc`):

| Class                                               | Location                | Size and lifetime                                                                                                                                                                                                                                                       | Dedicated                     | BDA buffer usage |
| --------------------------------------------------- | ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- | ---------------- |
| Weights                                             | `GpuOnly`               | Not per tensor through `pool`: `bda_weight_alloc` bump-allocates inside blocks of at least `BDA_BLOCK_MIN` (64 MiB), aligned to `BDA_WEIGHT_ALIGN` (256), first-fit over open blocks. Capped at `max_mem_alloc_size`, a tensor below 4 GiB. Lives as long as the model. | yes                           | yes              |
| KV cache                                            | `GpuOnly`               | Per layer and side, at slot init, fork and snapshot, never per token.                                                                                                                                                                                                   | yes (forced)                  | yes              |
| Paged-MoE or dense-stream arena (`alloc_arena_bda`) | `GpuOnly`               | One huge buffer holding the pager's slots. Slot eviction lives inside the buffer, not in the allocator.                                                                                                                                                                 | yes                           | yes              |
| Activations (transients)                            | `GpuOnly`               | Small to hundreds of MiB, one forward's lifetime. Sub-allocated below 32 MiB. Cached in `recycle.rs`.                                                                                                                                                                   | no, below 32 MiB              | no               |
| Staging ring                                        | `CpuToGpu`              | `RING_SLOTS` slots of `RING_SLOT_BYTES` (32 MiB each), created once per load by `make_staging_ring`.                                                                                                                                                                    | yes (reaches `DEDICATED_MIN`) | no               |
| Per-call upload and download staging                | `CpuToGpu` / `GpuToCpu` | Transient, sized to the data, freed on drop.                                                                                                                                                                                                                            | by size                       | no               |
| `Readback`, `Staging` and `HostWeights` buffers     | `GpuToCpu` / `CpuToGpu` | Persistently mapped. `HostWeights` is host RAM for streamed weights.                                                                                                                                                                                                    | by size                       | no               |
| Pager LUT and tape                                  | `CpuToGpu`              | `alloc_uninit(.., Staging)` in `pager.rs`.                                                                                                                                                                                                                              | no                            | no               |
| `llc/sweep.rs` sweep buffers                        | `GpuOnly`               | Probe code.                                                                                                                                                                                                                                                             | no                            | no               |

**What gpu-allocator 0.28.0 does that infr depends on** (read in
`src/vulkan/mod.rs`; S2 copies each exactly):

- **Block schedule.** `get_memblock_size` is `(min << open.min(7)).min(max)`,
  where `open` is the type's count of active general blocks and min and max are
  the host or device pair (4 and 256 MiB device, 4 and 64 MiB host as infr sets
  them). `is_host` means the type is host-visible. A request larger than that
  size (`requires_personal_block`) gets its own `VkDeviceMemory`. A pooled
  search walks the blocks newest first. An emptied block is destroyed unless it
  is the type's last general block (`free`).
- **Three outcomes, not two.** `DedicatedBuffer` always chains
  `VkMemoryDedicatedAllocateInfo{buffer}`. A pooled request larger than the next
  block gets a personal block with no dedicated info. Otherwise it is
  sub-allocated. infr's `MemKind::Own` counted the first two, as
  `memory_allocations_bound` did until S3; `probe_kv_alloc_cost` measures the KV
  price with the dedicated chain attached, and the context fit uses that price.
- **Mapping.** Every block of a host-visible type is mapped at creation
  (`mappable`), whatever the location, so `VkBuffer::mapped_ptr` is `Some` for
  any buffer in such a block, and `fill_buf`, `alloc_zeroed_batch` and the
  uploads take the host memset and memcpy path there (likely on the integrated
  GPUs; not measured).
- **`CpuToGpu` heap check and retry.** `allocate` refuses a request larger than
  its memory type's heap (`OutOfMemory`), and on any failure of a `CpuToGpu`
  request retries in the first host-visible, host-coherent type. The MX550's
  pager ring works only because of that fallback.
- **Free list.** The chunk free list is a `HashSet`, so today's placement is not
  deterministic either (see the B202 note below).
- **No size cap.** gpu-allocator never reads `maxMemoryAllocationSize`.

**A second mirror of gpu-allocator, in infr's staging sizing.** 3054550f,
778ebeb1 and bc300e72 copied the `CpuToGpu` behaviour above into
`crates/infr-vulkan/src/lib.rs`: `staging_vram_cap_from`,
`staging_ring_vram_bytes_from`, `staging_heap_budget_below_size_from`,
`staging_ring_charge_from`, and the pager-ring pricing `pager_ring_vram_over` in
`crates/infr-llama/src/seam.rs` that builds on them. These are mirrors of the
same kind as `PoolLedger`, and the swap has to replace or keep them in step; see
S2.

The BDA column means the buffer is created with `SHADER_DEVICE_ADDRESS`. Every
block gpu-allocator opens carries `DEVICE_ADDRESS` today
(`buffer_device_address: true`), whatever the buffers in it use.

**Allocations that bypass gpu-allocator**, which a swap covers or deliberately
leaves:

- **UMA spill, KV host overflow and the system-placed staging ring
  (`alloc_host_mapped`):** `alloc_vram_mapped` called raw `allocate_memory`,
  `map_memory` and `bind_buffer_memory` on a dedicated block of a chosen memory
  type, chaining the `DEVICE_ADDRESS` flag by hand, tracked through
  `pool.raw_allocated` and `raw_memory_allocations`. S5 moved it into heapr: a
  dedicated block of an explicit type (`Pool::allocate_in_type`).
- **P2P export and import** (`p2p.rs`): external-memory dedicated allocations.
  Left raw.
- **Probes:** the host-pointer import in `uma_probe/tests/import.rs`, the
  `kq_fma` `kv_alloc_cost` probe and the budget-ceiling probe. Raw allocate and
  free on purpose, because they measure what the driver commits. Left raw.
  (`uma_probe.rs`'s `mapped` helper calls `alloc_vram_mapped`, so S5 moved it.)

**Features built around the allocator**, and where each lands:

| Feature                                                                                                                                                       | What it needs from an allocator                                                         | Moves to heapr, or stays in infr                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                 |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| VRAM budget guard (`check_vram_commit`, `pool::admits` and `Commit`)                                                                                          | The commitment of a request before it is made: `Own(size)`, `InOpenBlock` or `NewBlock` | The `Commit` prediction moves, because heapr owns the blocks. The ledger mirror, `PoolLedger::lose` and the `MIRRORED_GPU_ALLOCATOR` version test disappear. heapr exposes `plan`, and `alloc` takes a per-call `admit` closure that runs under its lock. The numbers (used, budget, headroom, error text) stay in infr.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| Budget source (`VK_EXT_memory_budget`, `memory_reading`, `budget_snapshot`, `budget_ceiling`)                                                                 | Driver reading and per-heap ceilings                                                    | `BudgetSource` stays in infr until a second user exists; the ceilings reach heapr only through the caller's `admit` closure, not a trait of its own. The ANV budget-ceiling probe and the WDDM clamp stay in infr.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| WDDM cap `memory.wddm_budget_pct`                                                                                                                             | Per-heap ceilings                                                                       | A decorator over `BudgetSource`. The pct config stays in infr.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| calloc contract and poison (`alloc`, `alloc_uninit`, `fill_buf`, `alloc_zeroed_batch`)                                                                        | Nothing: the fill is on the `VkBuffer` after allocation                                 | Stays in infr. heapr never promises zeroed memory. A recycled buffer must still be filled like a new one (pinned by `a_recycled_buffer_is_filled_like_a_new_one`).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| KV overflow to host (`make_alloc`, `kv_stays_in_vram`, `alloc_kv_host`)                                                                                       | A VRAM-first decision from the budget, then a host-visible non-device-local type, BDA   | Policy stays in infr. heapr gained an explicit-type request (`MemoryTypeSel::Explicit`, S5), which `alloc_vram_mapped` makes dedicated, mapped and BDA.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |
| UMA handling (`uma_overflow_type`, `device_local_room`, `uma_probe.rs`)                                                                                       | An explicit memory-type override per request, and room per heap                         | Policy and probes stay in infr. heapr offers `MemoryTypeSel::{Location(loc), Explicit(ty)}`.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |
| Weight pager and eviction (`pager.rs`, `GpuPager`, `FillReader`)                                                                                              | One huge dedicated BDA buffer                                                           | Stays in infr. It is a slot free-list with LRU eviction inside one buffer, not an allocator eviction. Nothing evicts allocator memory today, and heapr has no eviction hook (see the design notes below).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        |
| Transient pool (`recycle.rs`, `Recycler<T>`)                                                                                                                  | Keep empty blocks, and an explicit trim                                                 | The strongest case for moving: block retention and `trim()` move into heapr (S4). The exact-size buffer cache above could shrink or go away after measurement. `VulkanShared::reclaimable` (the held activations plus, with a live budget, the pool's empty device-local blocks, `Heap::empty_bytes`) is what `vram` reports as `VramInfo::held`, which no plan may count as room (`VramInfo::alloc_room` leaves it out); the unified-memory spill and `kv_stays_in_vram` count it before they send a buffer off the device (S4b).                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| Staging ring (`make_staging_ring`, `upload_staged_ring`)                                                                                                      | Persistently mapped host-visible slots; fences are infr's                               | Stays in infr: the ring needs a fence per slot, and heapr builds no ring primitive. Its sizing and type choice (`staging_vram_cap_from`, `staging_ring_vram_bytes_from`, `staging_heap_budget_below_size_from`, `staging_ring_charge_from`, `pager_ring_vram_over`) are the second gpu-allocator mirror: S2 replaces them with heapr's own `CpuToGpu` rule or keeps them in step with it. `memory.staging_ring` has landed (7ec7fa86): `resolve_ring_placement` picks `RingPlacement::Bar` or `RingPlacement::System` once per device (`weight_ring_placement`), and `auto` takes system memory only where `staging_heap_lowers_budget_from` holds on the live reading, `staging_ring_doubled` is true and `system_ring_type` finds a type. `make_staging_ring` then allocates a `Bar` ring through `make_buf` at `CpuToGpu` (gpu-allocator's `CpuToGpu` rule today, heapr's after S2), and a `System` ring through `alloc_host_mapped`, which goes through `alloc_vram_mapped`: an explicit-type heapr request since S5. The guard prices the ring with `staging_ring_price_from` and `weight_ring_counted_bytes`, 0 for a `System` ring on a discrete device. `memory.weight_overhead_bp` (the fit's allowance over the weight floor) does not touch the ring. |
| Allocation count (`admit_memory_allocation`, `raw_memory_allocations`; `memory_allocations_bound`, `dedicated_allocations` and `pooled_allocations` are gone) | The exact count of live `VkDeviceMemory`                                                | Moved to heapr (S3, shipped). `Pool::blocks` (the adapter's live-block counters, equal to heapr's `stats().blocks`) is the exact count, and the two-tier bound-then-exact check and the fallback that walked gpu-allocator's report are gone. `raw_memory_allocations` stays for what the backend allocates outside the heap, which since S5 is only every `Backing::External`: a P2P export or import and `uma_probe/tests/import.rs`'s host-pointer import.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `device_used` tally                                                                                                                                           | Per-location committed bytes                                                            | Stays in infr: charged in `make_buf_ex` and credited in `free_pooled` (device-local only), as the guard's fallback tally, through S2 to S4. heapr's per-location stats are exposed beside it; the tally moves only in a later slice that shows the two equal.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |

**Perf-check caveat (inferred from B202).** Allocator state moves addresses and
alignment, and decode A/B shows a ±5% swing from those effects. A swap changes
addresses, so expect that noise in the S2 A/B. gpu-allocator's free list is a
`HashSet`, so today's placement is not deterministic from run to run either, and
a before-and-after difference in placement is not by itself evidence of a
change.

## What crcbl needs

crcbl has no sub-allocator today (all verified by reading):

- `crcbl-vk` does one `vkAllocateMemory` per resource, falls back from preferred
  to required memory types on allocation failure (not only on selection
  failure), maps host-visible memory persistently, and frees through
  `RetireQueue<T>` keyed on the timeline value.
- `crcbl-dx12` uses committed resources only, and says placed resources need a
  sub-allocator.
- `crcbl-mtl` calls `newBufferWithLength:options:` and
  `newTextureWithDescriptor:`, with no `MTLHeap`.
- Its backlog owes a Vulkan sub-allocator: many small uniforms each cost an
  allocation, large host-visible buffers fill the 256 MB BAR heap first, and the
  wall is `maxMemoryAllocationCount` (guaranteed 4096). It decided on 2026-08-30
  to take gpu-allocator when foundation (d) first holds more than one texture
  set.
- Its memory-type table (`MemoryRequest { required, preferred }` and
  `find_memory_type`) is the same idea as infr's `type_for(loc, bits)`; the rule
  sets differ in detail but are close enough for one table to serve both.

**Metal hazard-tracking caveat.** crcbl-mtl relies on there being no heap: its
source says sub-allocating from an `MTLHeap` makes resources untracked, so
`pipeline_barrier` would then need `MTLFence`. heapr's Metal adapter is
therefore not a drop-in for crcbl-mtl. It needs `hazardTrackingMode` handling
and fences, a separate design item for that later slice.

**crcbl's recorded decision.** crcbl's entry to adopt gpu-allocator is still
open: whether it closes now or once heapr 0.1.0 is published is part of
decision 4. The owner decided on 2026-12-13 that crcbl migrates after heapr is
done and infr is migrated to it.

Descriptor heaps (DX12) are a different problem (descriptor allocation) and out
of scope unless the owner says otherwise. The "page allocator" row (d) in
crcbl's backlog is a texture-layer layout table, not a memory allocator; it is
the trigger for adopting an allocator, not the API. Whether crcbl's render graph
aliases at the memory level was not read (inferred: today it reuses handles, so
memory-level aliasing would be new).

## Design

All of this is a proposal; only S1 has started, in kryptic-sh/heapr. S1 builds
only what a slice after it uses.

### Core

- **TLSF** (two-level segregated fit) as the general sub-allocator: O(1)
  allocate and free, good worst-case fragmentation, good for mixed sizes in one
  block. It serves infr's transient churn. Alignment uses over-reserve and
  split. gpu-allocator's own free list is a best-fit scan, O(free chunks) per
  call (verified by reading 0.28). That a TLSF core is faster is the report's
  inference and is not benchmarked.
- **Dedicated allocations** for large, long-lived buffers (weights, KV, the
  arena): the core does not pack them. infr already does this.
- **The core is linear-only.** infr passes `linear: true` always, so no
  granularity or class tag is built.
- **Future work, not built:** linear and ring pools, a `Class` and `Granularity`
  pair for images (crcbl), per-size slabs, an opaque memory class and
  backend-defined flags for the D3D12 and Metal adapters, and an eviction hook.
  Each waits for a second user, and is added then with its own tests.
- **Buddy** is not recommended: power-of-two rounding wastes up to about 50% on
  big tensors.

### Sketch

```rust
// heapr core, no ash: offset-range sub-allocator.
// Proposal. Core types: Region, TlsfRange, RangeStats, Heap, Request,
// Allocation, HeapErr, HeapBackend, Policy, Commit.
// A mock HeapBackend lives in the tests. The Vulkan adapter (heapr-vulkan)
// carries the Vulkan-specific request fields.
pub struct Region { pub offset: u64, pub size: u64 }
pub struct TlsfRange { /* free lists per size class */ }
impl TlsfRange {
    pub fn new(capacity: u64) -> Self;
    pub fn alloc(&mut self, size: u64, align: u64) -> Option<Region>;
    pub fn free(&mut self, r: Region);
    pub fn stats(&self) -> RangeStats;    // used, largest_free, free_ranges
}
pub struct Heap<A: HeapBackend, P: Policy> { /* blocks per memory type, policy */ }
pub struct Request<A: HeapBackend> {
    pub size: u64, pub align: u64, pub memory_type: u32,
    pub dedicated: Option<A::DedicatedTo>,   // Some(..) means a dedicated block
}
pub trait HeapBackend {               // the thin adapter
    type Block; type Err;
    type DedicatedTo;   // opaque to the core; Vulkan: the VkBuffer to chain
    fn create_block(&mut self, memory_type: u32, size: u64, kind: BlockKind<'_, Self::DedicatedTo>)
        -> Result<Self::Block, Self::Err>;     // BlockKind: Shared, Personal or Dedicated(&to)
    fn destroy_block(&mut self, b: Self::Block);
    fn mapped_ptr(&self, b: &Self::Block) -> Option<*mut u8>;
}
pub trait Policy {                    // the hooks
    fn block_size(&self, memory_type: u32, open_blocks: usize, request: u64) -> u64;
    // Keep or destroy a shared block that just emptied: its size, the type's open shared blocks
    // (this one included) and the bytes of the type's empty blocks (this one included).
    fn retain_empty(&self, memory_type: u32, block_size: u64, open_blocks: usize,
                    empty_bytes: u64) -> bool;
}
pub enum Commit { Own(u64), Personal(u64), InOpenBlock, NewBlock { block_size: u64, request: u64 } }
impl<A: HeapBackend, P: Policy> Heap<A, P> {
    pub fn plan(&self, req: &Request<A>) -> Result<Commit, BadRequest>; // dry run of alloc
    // Commits exactly plan(req). `admit` runs once, on that plan, before anything is
    // created; an Err from it is returned and nothing is made. heapr has no lock of its own
    // (`&mut self`): infr's pool lock is held around the call, so `admit` runs under it.
    pub fn alloc<E>(&mut self, req: &Request<A>, admit: impl FnOnce(&Commit) -> Result<(), E>)
        -> Result<Allocation, HeapErr<A::Err, E>>;
    pub fn trim(&mut self) -> u64;               // destroy emptied blocks; bytes freed
    pub fn empty_bytes(&self, memory_type: u32) -> u64; // what trim would free there (0.2.2)
}
```

`plan` must equal what the next `alloc` actually commits: that is what lets the
budget guard run before the allocation without a mirror.

**Admission is per call, not per heap.** Today `make_buf_ex_once` passes
`Pool::allocate` an admit closure,
`match location { GpuOnly => check_vram_commit(commit), _ => Ok(()) }`: only
`GpuOnly` is guarded. On unified memory `GpuOnly` and `CpuToGpu` can resolve to
the same memory type, so a hook on the heap, which sees a type and not the
caller's intent, cannot tell a guarded request from an exempt one. `alloc`
therefore takes the closure, as `Pool::allocate` does now. There is no
heap-level `admit` in `Policy`, which keeps only the block size and retention
hooks.

**`DedicatedTo` is the one pass-through value.** A dedicated Vulkan block must
chain `VkMemoryDedicatedAllocateInfo{buffer}`, which needs the `VkBuffer`, and
neither `create_block` nor `Request` could carry it. The core hands the value to
`create_block` untouched and never reads it. It is the minimum that expresses
the dedicated chain (the three outcomes in S2), not the generality the cut items
above wait for.

**The `CpuToGpu` retry lives in the Vulkan adapter, not the core.** When a
`CpuToGpu` request fails, the adapter calls `alloc` a second time with the
fallback type (the first host-visible, host-coherent one). Each call commits
exactly its own `plan`, so `plan` still equals the next `alloc`; `CpuToGpu`
requests are not guarded, so the guard never sees the first attempt's plan.

**No `Policy::on_pressure`.** An eviction hook would run under the heap lock,
and evicting frees back into the same heap, so as sketched it is unsound
(re-entry or deadlock). infr deliberately retries outside the lock:
`make_buf_ex` calls `release_recycled` after the lock is released and then
allocates again. heapr keeps that shape: a refusal returns to the caller, which
frees and retries.

**Free-while-in-use.** heapr reuses a freed range at once. A caller frees only
memory the GPU is done with; infr syncs before a drop and leaks when the backend
is poisoned.

**Teardown.** `VulkanShared::drop` deliberately leaks the pool when the device
is hung, because destroying memory in use is undefined behaviour. heapr has no
destroying `Drop` of its own on that path: it offers an explicit leak (no-Drop)
path that the adapter takes, and `destroy_block` runs only on the clean path.

### Vulkan adapter (`heapr-vulkan`)

- **Memory type selection:** a `Location` to flags table with required and
  preferred flags, in the style of crcbl's `MemoryRequest`. infr's table is
  first-type-preferred, then required, which is a copy of gpu-allocator's rule.
  The adapter keeps today's choices exactly for infr (see S2). S2 introduces a
  heapr-owned `Location` and infr uses it everywhere in place of
  `gpu_allocator::MemoryLocation` (see S2's scope).
- **`CpuToGpu` heap check and retry:** copied exactly from gpu-allocator (S2).
- **Block flags:** dedicated and `device_address`. P2P's external memory stays
  raw, so there is no external flag. `device_address` is on for every block by
  default, as infr does now.
- **Exact live-block count:** the adapter counts live `VkDeviceMemory`, so
  `maxMemoryAllocationCount` is enforced exactly. P2P and the host-pointer
  import in `uma_probe/tests/import.rs` are not in that count, so S3's total
  adds `raw_memory_allocations`, which counts them (and, until S5 moved them
  into heapr, the spill, the KV host overflow and the system-placed staging
  ring). The KV cost probe and `wddm_probe.rs` free what they allocate inside
  the probe and are in neither.
- **Explicit-type requests** (`MemoryTypeSel::Explicit`) for the UMA spill, the
  KV host overflow and the system-placed staging ring (S5).
- **Mapping:** a block is mapped exactly when its memory type is host-visible,
  whatever the location, as gpu-allocator does. `map_memory` is externally
  synchronized per memory object.
- **Request fields** (adapter side): `memory_type_bits`,
  `location | explicit_type`, `dedicated`, `device_address`, `name`.
- **Errors:** whether a heapr error distinguishes a refusal (policy or count)
  from out-of-memory is undecided; `make_buf_ex`'s retry needs it.

### Vulkan constraints the core respects

(Spec knowledge, not from the repository, except as noted.)

- `minStorageBufferOffsetAlignment`, `minUniformBufferOffsetAlignment` and
  `nonCoherentAtomSize`: infr reads none of them and uses
  `requirements.alignment`; keep that. Surface the atom size so the adapter can
  later offer a rounded flush range for non-coherent types. infr and crcbl both
  require host-coherent memory today (`check_host_mappable`).
- `maxMemoryAllocationCount`: counted exactly; crcbl's wall is 4096.
- `maxMemoryAllocationSize` (from `VkPhysicalDeviceMaintenance3Properties`,
  which infr reads as `max_mem_alloc_size`): **decision:** it caps the size of a
  shared block only. A dedicated request passes through uncapped, as it does
  today: `alloc_arena_bda`, the KV buffers and the pager's `HostWeights` slots
  never check it (only `bda_weight_alloc` caps, on infr's own bump blocks), and
  gpu-allocator has no cap. Refusing dedicated requests over the limit would
  refuse paged-MoE arenas over 4 GiB that load today. A shared block is sized by
  the block schedule and `min`ed with the cap.
- `VkMemoryDedicatedRequirements`: not queried by infr or gpu-allocator. The
  adapter takes a `dedicated` hint now; the query is deferred (decision 3).
- BDA: the block needs `VkMemoryAllocateFlagsInfo{DEVICE_ADDRESS}`.

### Alternative considered: VMA through `vk-mem`

Not taken. VMA is a C++ library built by a `build.rs`. `infr-vulkan` is in
AGENTS.md's cross-target clippy list, and building vk-mem's C++ for the Windows
and macOS targets from Linux would break that check. C and C++ dependencies are
accepted elsewhere (`ring`, `onig_sys`, which the native CI legs cover), so this
is a cost, not a ban. Not checked: vk-mem's `build.rs` was not read for this
plan (the crate is not in the local registry), so the build claim is unverified.
Check it before citing it as the reason.

## Slices

In build order. Every test below is **proposed, not written**.

- **S1: the core and its property tests, no GPU.** Built in the kryptic-sh/heapr
  repository, not in infr's workspace. Delivers the heapr crate with the TLSF
  range allocator, `Commit` and `plan`, the per-call `admit` closure of `alloc`
  (a refusal leaves no block made: tested on the mock), and `trim` over a mock
  backend. Tests: random alloc and free sequences against a model, with these
  properties: no two live regions overlap; every region lies inside its block
  and meets its alignment; freeing everything leaves one maximal free range;
  `stats` equals the sum of live regions; `plan` equals what the next `alloc`
  commits; allocation fails only when no free range of at least the
  class-rounded, alignment-padded size exists (O(1) TLSF rounds a request up to
  its size class, so it can fail while an exactly fitting range exists; whether
  to accept that or add a good-fit search is settled in S1, with the cost
  measured, and the property is restated to match). Each is shown to go red by
  breaking coalescing, the alignment split and `plan` in turn. The properties
  run on the hand-rolled seeded PRNG of `rngr` (decision 1).
- **S2: the Vulkan adapter, swapped in behind `pool::Pool`.** Starts after heapr
  0.1.0 is published: S2 adds heapr as a crates.io dependency of `infr-vulkan`.
  Only placement inside a block changes in S2; the block policy does not
  (block-policy changes wait for S4). S2 stays a faithful copy of
  gpu-allocator's policy; the near-budget requirement below lands in S4, not
  here. The deep-fill test
  `a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` (commit 111f53fc,
  `crates/infr-llama/src/seam/model/vram_fill_tests.rs`) is S2's acceptance
  check: it must pass unchanged on the MX550 (`Vulkan1`) at the default
  `memory.post_kv_reserve_mib` against the swapped allocator. It is
  `#[ignore]`d, needs the GPU, and skips on unified memory. It is S4's check too
  (below).

  _Copied exactly from gpu-allocator 0.28.0:_
  - the block schedule: `memblock_size` is `(min << open.min(7)).min(max)` with
    4 and 256 MiB for device types and 4 and 64 MiB for host-visible types;
  - the keep-last-emptied-block rule (an emptied block is destroyed unless it is
    the type's last general block);
  - the personal-block rule (a pooled request larger than the next block gets
    its own `VkDeviceMemory`, with no dedicated info chained);
  - the newest-block-first search;
  - the `CpuToGpu` heap-size check (a request larger than its type's heap is
    refused) and the retry in the first host-visible, host-coherent type on any
    failure of a `CpuToGpu` request. The same behaviour is mirrored in infr by
    `staging_vram_cap_from`, `staging_ring_vram_bytes_from`,
    `staging_heap_budget_below_size_from`, `staging_ring_charge_from` and
    `pager_ring_vram_over`: those are the second mirror, replaced with heapr's
    rule or kept in step with it, and a test that a ring larger than the BAR
    lands in host RAM (the MX550 case) covers it;
  - mapping: a block is mapped exactly when its memory type is host-visible,
    whatever the location, so `mapped_ptr` and the host fill and copy paths
    behave as today;
  - dedicated requests chain `VkMemoryDedicatedAllocateInfo{buffer}` and carry
    `DEVICE_ADDRESS`, so `probe_kv_alloc_cost`'s price and the context fit stay
    true. A personal block carries `DEVICE_ADDRESS` and no dedicated info.
    infr's rule for what is dedicated is unchanged (`DEDICATED_MIN`, forced KV
    and arena).

  _Admission:_ `Pool::allocate` passes `alloc` its existing admit closure
  unchanged, so only `GpuOnly` is guarded, as today.

  _Scope also includes:_ a heapr-owned `Location` (`GpuOnly`, `CpuToGpu`,
  `GpuToCpu`) replaces `gpu_allocator::MemoryLocation` everywhere in infr. A
  grep of `crates` finds it in six files, all in `crates/infr-vulkan/src`:
  `lib.rs` (including `VkBuffer.location`), `pool.rs`, `llc/sweep.rs`, `p2p.rs`,
  `recycle.rs` and `uma_probe.rs`; the grep is rerun when S2 starts.
  gpu-allocator stayed only as a dev-dependency of the differential test during
  S2 (since removed completely along with `pool/differential_tests.rs`);
  `Allocation` in `Backing::Pooled` and `HeldBuf` becomes heapr's;
  `Pool::breakdown` and `blocks`, and `device_memory_allocations`, are rebuilt
  on heapr's counts.

  _What is removed:_ `PoolLedger::lose`, `MIRRORED_GPU_ALLOCATOR` and the tests
  that compare the ledger with gpu-allocator's report
  (`ledger_matches_gpu_allocators_blocks`,
  `predicted_commits_are_what_gpu_allocator_opens`,
  `ledger_matches_gpu_allocator_after_reuse_eviction_and_release`,
  `the_mirror_is_of_the_resolved_gpu_allocator`). They were replaced by heapr's
  own consistency tests plus one differential test that ran the same random
  alloc and free script through heapr and gpu-allocator on a device and compared
  all three outcomes (sub-allocated, personal block, dedicated) and the memory
  type per request. It did not compare placement inside a block: TLSF and
  gpu-allocator's best-fit over a `HashSet` free list differ (gpu-allocator's
  placement is not deterministic either). Once S1–S5 and S4a–S4d Part 1 landed,
  that differential test was retired and gpu-allocator was removed completely
  from dev-dependencies (`pool/type_tests.rs` and `pool.rs` unit/GPU tests own
  the placement and policy coverage); see decision 2.

  _Pinned:_ a test pins the memory-type choice per location (`GpuOnly`,
  `CpuToGpu`, `GpuToCpu`), per `memory_type_bits` mask, and for each value of
  the `memory.staging_ring` parameter, against a table of today's choices on the
  same device. The expected types for the non-default `memory.staging_ring`
  values come from rules, not a table of today: `bar` is gpu-allocator's
  `CpuToGpu` choice, and `system` is the first host-visible, host-coherent,
  non-device-local type, as `system_ring_type` picks it; token identity would
  not catch a changed type. Also pinned: `DEVICE_ADDRESS` on every block; the
  shared-block cap at `maxMemoryAllocationSize` and no cap on dedicated
  requests; `memory_allocations_bound`, which added `memory_type_count` for the
  one emptied block per type that the retained last block makes possible. S3
  replaced the bound with heapr's exact count. Kept:
  `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`,
  `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` and
  `a_recycled_buffer_is_filled_like_a_new_one`.

  _Gates:_
  - bit identity: the `crates/infr-vulkan/tests/*` parity tests
    (`weight_addr_parity`, `kv_addr_parity`, `shared_decode_parity`,
    `pager_gemv_parity`, `moe_fill_parity`), and `infr run --temp 0 --seed N`
    token for token against the pre-swap binary on the same device;
  - the tolerance gate: the `gpu_seam_tolerance_*` tests from AGENTS.md,
    serially on one device, with the `INFR_TOL_REFCACHE` mode stated beside the
    result;
  - budget: `max_vram_tests` in
    `crates/infr-llama/src/seam/model/max_vram_tests.rs`, and equality of the
    context the fit chooses at several `INFR_MAX_VRAM` values (the fit was tuned
    against gpu-allocator's block sizes);
  - memory, an `INFR_PROF_VRAM=1` A/B on each device below: the per-forward live
    `VkDeviceMemory` count sequence (the `vram forward N` lines' BEFORE and
    AFTER, hence also the gaps between one forward's AFTER and the next one's
    BEFORE, where readback and other allocations outside the bracketed `execute`
    show), the `live memory objects` field of each checkpoint line, peak driver
    usage and `act_peak`, old build against new, on a single-sequence run. Opens
    are not counted directly: the pre-swap (gpu-allocator) build exposes no open
    counter and heapr 0.2.0 only counts live blocks, not blocks ever made, so a
    forward that opens and frees a block nets to 0 in the counts. Pass rule: the
    count sequences are equal between builds; peak driver usage and `act_peak`
    are within the run-to-run spread;
  - B-IGPU-STAGED-UPLOAD-CORRUPT, on Raphael under the AMD Windows driver, on
    both builds: the 40 MiB upload and download round trip, 40 iterations, every
    read checked. The corruption depends on allocation and free order, which the
    swap changes, so a clean pass is evidence and not proof. Run on 2026-12-22
    on infr-windows-9060xt and inconclusive: its Raphael has no separate 256 MiB
    heap, and the build before heapr is clean there too
    (`docs/perf/vulkan-uma-memory.md`, "Raphael iGPU, AMD Windows driver");
  - perf, per AGENTS.md "Performance claims": `gatr perf`, the two builds
    alternated, `-r 3` with the warm-up rep dropped (stated in the result), the
    1-minute load below 1 before starting, pp512, tg128, and prefill and decode
    at depth 16384 and 32768. Each arm's raw t/s is recorded beside the ratio.
    No loss means within the arms' run-to-run spread. The per-op alloc and free
    cost is recorded beside the B-GUARD-POOLED figures. Not run yet: low-compute
    mode is a constraint on when.

  _Devices, named:_ RX 7900 XTX and Raphael, each on RADV and on the AMD Windows
  driver; RX 9060 XT, on RADV and on the AMD Windows driver; Xe1 on ANV; MX550
  (NVIDIA). Metal is out of scope.

- **S3: the budget guard and allocation count into heapr hooks. Shipped.**
  Delivers the exact live-block count, with `check_vram_commit` and
  `admit_memory_allocation` reading heapr's state instead of the ledger. (The
  per-call `admit` closure is built in S1 and wired in S2.) The
  number-and-message half stays in infr. The count is exact for heapr's blocks
  only, so the total adds `raw_memory_allocations`: the memory the backend
  allocates itself, which is the UMA spill, the KV host overflow, every P2P
  export and import, and `uma_probe/tests/import.rs`'s host-pointer import. S5
  moved the spill, the overflow and the system-placed staging ring into heapr
  and changed the sum so they are not counted twice. The KV cost probe in
  `probes/kv_cost.rs` and `wddm_probe.rs` allocate and free inside the probe,
  and are in no count. Tests: the existing `Commit` tests ported; a test that
  the count equals the adapter's live `VkDeviceMemory` after a random script and
  fails if a free path forgets to decrement; a test that a refusal leaves no
  half-made block. Shipped rests on a run on Vulkan0 (RX 9060 XT, AMD Windows
  driver 26.11.2): "33 tests run: 33 passed", and each of the five deliberate
  breaks of the code under test went red.
- **S4: block retention and trim, replacing the `Recycler` churn.** The design
  was decided in a design pass on 2026-12-15 and accepted: S4 is four slices,
  S4a to S4d, each with its own check. heapr 0.2.2 adds the one call S4 needed
  from the core, `Heap::empty_bytes(memory_type)`: the bytes of the type's
  shared blocks with no live allocation, which is what `trim` would free there.
  The `empty_bytes` heapr passes to `Policy::retain_empty` counts the same
  blocks, the one that just emptied included.

  **The owner's requirement (2026-12-15).** S4's evidence includes the RX 7900
  XTX with streamed models, not only the MX550: Qwen3-30B-A3B `Q4_K_M` under a
  low `INFR_MAX_VRAM`, and a real model larger than the card's 24 GB, such as
  Qwen3-30B-A3B `Q8_0`. Each run measures the opens per forward (the S4a
  counter) and decode and prefill t/s at depth 0, 16k and 32k, with the pooling
  threshold kept and lowered. The motivation is DeepSeek V4 and the large models
  after it, once they run on Vulkan: they stream, and a streamed forward's
  allocation churn is where retention and the threshold matter most.

  - **S4a: the mechanism, with behaviour identical at the defaults.** On `main`
    (verified on mxaddict-pc under RADV). infr's own heapr policy,
    `pool::BlockPolicy`, wraps `heapr_vulkan::VkPolicy`: `block_size` delegates
    to it at the tuned sizes, and `retain_empty` is
    `open_blocks == 1 || (retaining && empty_bytes <= retain_bytes)`, where a
    retaining type is device-local and not host-visible (the types the tuned
    block sizes apply to, so a ReBAR window or a unified-memory host-visible
    type keeps only its last block); at a budget of 0 it is `VkPolicy`'s
    keep-the-last-block rule. Three `memory.*` tuning parameters:
    `memory.block_min_mib` and `memory.block_max_mib` (4 and 256 by default, the
    device pair of `pool::allocation_sizes`; host-visible types keep 4 to 64)
    and `memory.retain_mib` (0 by default), which is forced to 0 on a device
    without `VK_EXT_memory_budget` (`has_mem_budget`), where the guard charges
    allocations from `device_used` and would never see a kept block.
    `Pool::empty_bytes` (summed over the device-local types) exists; S4b gave it
    its decisions and added `Pool::trim`. The pool counts the blocks it opens
    (`Pool::opens`: shared, personal and dedicated, one per allocation that
    landed, so a `CpuToGpu` fallback counts once), and the per-forward line
    reads
    `vram forward N on <dev>: live memory objects BEFORE -> AFTER, opened K, empty kept X MiB`;
    the blocks a forward destroyed are K - (AFTER - BEFORE) when nothing outside
    the pool (P2P, UMA-probe imports) changed during it. Tests:
    `the_default_block_policy_answers_as_vkpolicy` (every fixture device's
    resolved defaults against `VkPolicy` over a grid of both hooks),
    `the_tuned_block_sizes_and_retention_reach_the_policy`,
    `a_retention_budget_keeps_emptied_blocks_and_trim_destroys_them`,
    `the_opens_count_takes_every_block_made_and_a_fallback_once` and, on a
    device, `the_pool_counts_the_blocks_it_opens`, each shown to fail with a
    planted defect. The S4a-counter opens on the MX550 (`Qwen3.5-0.8B:Q4_K_M`,
    `pp2048 -u 512 d0 -r 1`, 11 forwards) were measured on `main` (`5800d299`,
    post-S4d Part 1): `19` opens with the 64 MiB recycler on (`13` over forwards
    5–11) and `41` with `INFR_ACT_RECYCLE_MB=0` (`35` over forwards 5–11); see
    S4d below.
  - **S4b: reclaimable bytes counted as room.** On `main` (verified on
    mxaddict-pc under RADV: the RX 7900 XTX and Raphael). `Pool::trim` is
    heapr's `Heap::trim` under the pool's lock; a trimmed block holds no live
    allocation, so the `prof.vram` record and the opens count are untouched, and
    `Pool::blocks` follows the adapter's counters.
    `VulkanShared::release_recycled` drains the activation cache and then trims
    every empty shared block, each type's last one included, so S4b changes
    behaviour at the defaults too (a refusal now also frees that last block);
    the teardown drains without trimming (`drain_recycled`).
    `VulkanShared::reclaimable`, an estimate (neither bound: a trim can destroy
    a block that only held buffers kept, worth more than their bytes), is
    `act_held` plus, with a live budget, `Pool::empty_bytes` (without one the
    guard reads `device_used`, which an empty block is not in). It is
    `VramInfo::held`, the unified-memory spill's check, and
    `kv_stays_in_vram`'s: a KV buffer the first reading would send to system RAM
    is tested again with it counted as room, and when that fits, the release
    runs and the first reading is taken again. The KV allocation-count retry
    needs no figure: `release_recycled_unsettled` returns the held and trimmed
    bytes of every type, host types included, without the wait below, since a
    count reads no budget. `VramInfo::alloc_room` does not move: it adds `held`
    back and subtracts it, and on a device without a live budget `held` is the
    held activations as before. What a user sees move is `available`
    (`infr serve`'s `/status`, `infr tune show`): a fresh backend on the RX 7900
    XTX read 23806382080 bytes against 23802187776 at `a7eba6d7`, the 4 MiB last
    block it keeps. Found on the way: RADV on the RX 7900 XTX goes on counting a
    freed block the GPU has written against `heapBudget` for a few milliseconds
    after `vkFreeMemory`, though `heapUsage` drops at once, so a decision taken
    right after a release saw some of the freed bytes and not the rest (a 64 MiB
    trim showed 28 MiB). `release_recycled` therefore waits, at most
    `RELEASE_SETTLE` (250 ms), for the driver's `heapBudget - heapUsage`, signed
    and unclamped, summed over the heaps the allocation guard counts (every heap
    on unified memory, the device-local heaps on a discrete card; both through
    `heap_counted`), to rise by at least the bytes of the blocks, shared,
    personal and dedicated, the release destroyed in the memory types of those
    heaps (host types too on unified memory). It is unclamped because the
    guard's own free figure is clamped per heap and at `max_vram`, and on an
    oversubscribed heap would never show the release; it is over the guard's
    heap set because the retry is judged on that sum. A first version summed the
    device-local heaps alone. On the Raphael iGPU (RADV, unified memory,
    2026-12-16) the host heap's budget fell by 38801408 bytes at the moment the
    device-local heap's usage fell by the 34607104 bytes destroyed, so that
    reading rose at once while the guard's sum was unchanged; the sum had moved
    by the next reading, 500 ms after the release, so the lag was at most that,
    and the retry had been refused. A rise past the destroyed bytes ends the
    wait at once, since a driver can move several heaps for one block (freeing
    one 4 MiB block on the MX550 moved three). On the RX 7900 XTX the whole KV
    allocation that triggered a release, wait included, took 2.6 to 3.7 ms with
    the device-local reading; it is not remeasured with this one, and not
    measured on an APU. It does not wait without a live budget or under Mesa
    ANV's budget ceiling, where the driver's figure does not follow the
    process's own allocations. A spill decision at the device-local edge can pay
    it every forward (B-UMA-SPILL-RELEASE-WAIT). Tests:
    `a_guard_refusal_drains_the_cache_and_then_succeeds` (a second case, with
    kept blocks and no cache),
    `a_reading_of_room_adds_the_held_bytes_and_drains_nothing` (kept blocks
    counted in `held`, nothing trimmed by a reading),
    `a_kv_buffer_takes_vram_kept_by_empty_blocks` (skips on unified memory,
    where the placement is off),
    `a_uma_buffer_takes_device_local_room_kept_by_empty_blocks` (Raphael only)
    and `a_trim_frees_the_empty_blocks_and_keeps_the_pool_tally_exact`, each
    shown to fail with a planted defect; the settle's decision has CPU tests in
    `recycle.rs`: `a_settle_keeps_waiting_while_the_guards_sum_has_not_moved`,
    `a_discrete_card_waits_on_its_device_local_heaps_alone`,
    `an_oversubscribed_heap_still_shows_the_release`,
    `a_rise_past_the_destroyed_bytes_ends_the_settle_at_once`,
    `the_settle_ends_at_its_cap_whatever_the_figure_reads`,
    `a_target_that_includes_the_host_bytes_is_not_met_by_a_host_only_rise` and
    `a_memory_type_takes_its_heaps_counted_flag`, each shown to fail with a
    planted defect: `heap_counted` counting the device-local heaps alone turns
    `a_settle_keeps_waiting_while_the_guards_sum_has_not_moved` and the
    host-bytes test red; `guard_headroom` summing every heap turns
    `a_discrete_card_waits_on_its_device_local_heaps_alone` red; clamping each
    heap's headroom at 0 turns `an_oversubscribed_heap_still_shows_the_release`
    red; a target that adds a third of the destroyed bytes turns the host-bytes
    test red; a wait that runs to its cap turns
    `a_rise_past_the_destroyed_bytes_ends_the_settle_at_once` red; a cap
    comparison in `settled` multiplied by a thousand turns
    `the_settle_ends_at_its_cap_whatever_the_figure_reads` red; a type mask that
    looks up the wrong heap turns `a_memory_type_takes_its_heaps_counted_flag`
    red. No CPU test catches `release_recycled` bypassing `wait_for_rise`: the
    only check on that call site is
    `a_guard_refusal_drains_the_cache_and_then_succeeds`, which fails on the
    Raphael iGPU (RADV) without the fix and passed 7 of 7 there with the first
    version of the fix plus S4c (2026-12-16), inside `RELEASE_SETTLE`; the rerun
    on the final version is still owed. The glue that computes `gone` and the
    type mask in `release_recycled` is CPU-untested, and that GPU test covers it
    only partly: its cache may hold no buffer in a personal block;
    `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` now reads
    `Pool::opens` instead of the block count, which the refusal's trim lowers.
    The placement then keeps more of a spilled cache in device memory than a
    split priced from the guard's room alone (on the RX 7900 XTX two more 2 MiB
    KV buffers, from the 4 MiB empty block), so the seam prices the split from
    the same room: `DeviceMemory::reclaimable` is added to `alloc_room` where
    the room prices a split (the forks' host check, the re-clamp's spill split;
    `VramInfo::held` in the pre-load spill check and dense placement's resident
    spill rung) and where the cold init refuses a KV cache that cannot be
    allocated (`refuse_unallocatable_kv`, which returns before any split when
    the cache can spill, and counts it so it refuses nothing the guard's
    release-and-retry admits). Refusals before the load (that function's
    pre-load call, the streaming floor, `refuse_spill_short_of_room`) read the
    bare `alloc_room`: a fresh backend's held bytes are only a leftover block,
    and one room for every pre-load refusal keeps them from disagreeing at an
    edge (Raphael at 500 MiB of room put the guarded KV 2.7 MB past the bare
    room and inside it with the 4 MiB block counted, so a different check gave
    the refusal). `refuse_unallocatable_kv`'s doc states the rule. The served
    context does not take it, so the fit before the load and the re-clamp stay
    aligned. The differences of two room readings (`kv_committed`, the MoE
    promotion's room freed since the load, `max_vram_tests`'s `took` and `left`)
    take it on both readings (`seam::room_with_reclaimable`), so a release
    between them is not read as memory freed.
    `overflow_spills_the_minimum_when_nothing_fits` then priced and placed
    71303168 bytes alike on RADV. On the MX550 (2 GB, NVIDIA) it placed 77594624
    bytes against a price of 69206016: the release that the placement ran at its
    first refused buffer returned 12 MiB of `available` (the usage of both
    device-local heaps fell 4 MiB, and the 256 MiB heap's budget rose 4 MiB with
    it) where `reclaimable` said 4 MiB, so the price missed four 2 MiB buffers.
    The estimate is not a bound on what a release returns, and a driver can
    count a block in more than one heap. So the cold init, the re-clamp's spill
    rung and the forks' check now release first, when the cache can spill
    (`DeviceMemory::release_reclaimable`), and read the room after. The price
    and the placement then read one figure, and no release falls between the two
    readings `kv_committed` is taken over. Both then read 77594624. The release
    also runs when the cache is then served whole: it drops every empty pool
    block, the `memory.retain_mib` ones included, and may wait, at most
    `RELEASE_SETTLE`. It runs at each cold init and, in a server with more than
    one slot, at the forks' check after the warmup, where it also drops the
    warmup's recycled activations. On `main` (`5800d299`, 2026-12-16), all 28/28
    `max_vram_tests` + `vram_fill_tests` (including the spill and near-budget
    cases, plus the S4c `memory.post_kv_reserve_mib=128` deep fill) passed on
    the MX550 (see S4c and S5 below).
  - **S4c: near-budget block sizing, driven by a refusal.** On `main`. Both
    device tests below pass on the RX 9060 XT (one run) and on the Raphael iGPU
    (8 of 8 runs), with the S4b settle fix underneath, under RADV (Mesa 26.3.1),
    2026-12-16, and on `office-infr` (Intel Xe1 ANV and NVIDIA MX550, `main`
    `5800d299`, 2026-12-16); the RX 7900 XTX and AMD Windows are not run yet
    (the orchestrator and the windows-9060xt session check them). When the guard
    refuses a shared block that a request opens and that is bigger than the
    request, `Pool::allocate` plans the allocation again once, under the same
    lock, with `BlockPolicy`'s `fit_request` set: `block_size` then answers the
    request itself, which heapr opens as a shared block (a request not bigger
    than the answer is shared, not personal) holding exactly it, a fresh block
    starting at offset 0 so the alignment needs no room. `allocate_fitted` makes
    the decision from the refusal alone, reading no budget in `block_size`; the
    flag is an `Arc<AtomicBool>` cleared by a drop guard (`Fitting`) on every
    path, a panic included. A right-sized block counts in `open_blocks`, so it
    advances `VkPolicy`'s doubling schedule. A refusal the smaller block cannot
    cure (a block already the request's size, a personal or dedicated block, a
    device without a live budget, which charges every request its size) is not
    planned again. The order on a refusal is the right-sized plan first, then
    S4b's `try_after_release`, which lives outside `Pool::allocate` in
    `make_buf_ex`: a refusal the right-sized block cures never drains the cache.
    `Pool::allocate_in_type` is dedicated-only and asks the guard nothing, so it
    needs no change. Tests, each shown to fail with a planted defect (no
    re-plan, a second re-plan, the flag left set, a re-plan on a refusal that is
    not a block's, and a re-plan on a block already the request's size):
    `near_the_budget_a_block_is_sized_to_the_request`,
    `a_request_that_does_not_fit_is_replanned_exactly_once`,
    `a_refusal_a_smaller_block_cannot_cure_is_not_replanned`,
    `the_fit_flag_is_cleared_after_a_backend_error`,
    `the_fit_flag_is_cleared_when_the_replan_panics`,
    `a_right_sized_block_advances_the_schedule`; three existing tests that
    refuse every commitment now expect the second question
    (`a_request_that_opens_a_block_asks_the_guard_for_the_block`,
    `a_refused_request_leaves_the_heap_as_it_was`,
    `a_block_is_capped_at_its_heap`). The three device tests whose premise S4c
    reverses are rewritten on purpose:
    `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` now has room
    for the request and not for the schedule's block and expects a shared block
    of exactly the request, then room for less than the request and expects the
    refusal to name the request's own block; and
    `a_guard_refusal_drains_the_cache_and_then_succeeds` expects the cache and
    the kept blocks left alone while the request's own block fits, and drained
    or trimmed only when even that block is refused; and
    `a_refused_allocation_leaves_no_half_made_block` expects the guard asked
    twice for a refused block the request opens (the schedule's block, then a
    block the request's size), once for every other kind, and the fit flag clear
    after each, with the heap unchanged as before.

    The MX550 check ran on `office-infr` (`3caa274e` in `B-MX550-VRAM-RESERVES`,
    re-confirmed on `main` `5800d299`, 2026-12-16):
    `a_fitted_ctx_fills_to_its_length_without_a_guard_refusal` on `Vulkan1`
    passes at `memory.post_kv_reserve_mib=128` (`Qwen3-0.6B` served `17152`,
    `Ternary-Bonsai-1.7B` served `18944`) and fails at `124`
    (`Ternary-Bonsai-1.7B` refused at a `32.0 MiB` request), putting the
    smallest passing reserve in `(124, 128] MiB`. Plan 36 only lands a table row
    for the MX550 in 140 to 170 MiB (office-infr's report of 2026-12-13), so no
    row landed and the default stays 256. The near-budget opens and live-block
    count question on the MX550 (`Vulkan1`, NVIDIA `620.85.02`, `5800d299`,
    `INFR_PROF_VRAM=1`, `memory.post_kv_reserve_mib=128`, `kv.overflow=false`,
    `Q8_0/Q8_0` KV) is also settled: `Qwen3-0.6B` (`ctx 17152`, `infr run`,
    passed) ran 72 forwards with `16` total opens, max `3` opens in any forward,
    `64..69` live memory objects, and highest usage `1651.8 MiB`;
    `Ternary-Bonsai-1.7B` (`ctx 18944`, `infr run` and `infr bench` right into
    the S4c right-sized refusal wall at forward 54–56 on a `12.8–13.8 MiB` new
    shared block, confirming `128 MiB` sits right on the edge) ran 53–55
    forwards with `11–13` total opens, max `2` opens in any forward, `66..73`
    live memory objects, and highest usage `1671.0–1672.0 MiB`. Against MX550's
    `maxMemoryAllocationCount = 4294967295` (and Vulkan's guaranteed minimum
    `4096`), near-budget right-sizing causes no block-count explosion. Remaining
    machines for the S4c check: the RX 7900 XTX and AMD Windows.

  - **S4d: the large-activation and recycler decision.** Decided only on the
    measurements above: the XTX streamed-model runs and the MX550 baseline.
    Retention helps pooled activations only. An activation of `DEDICATED_MIN`
    (32 MiB) or more is dedicated and costs a `vkAllocateMemory` every forward
    whatever the retention rule, and the recycler's exact-size cache does not
    hold it either: `VkBuffer::drop` recycles only buffers that are not
    dedicated, so the cache keeps shared ranges and personal blocks below 32
    MiB. S4d either raises the size up to which activations are pooled when
    retention is on (fewer opens, more resident memory), or leaves the large
    activations dedicated and keeps the recycler for what it serves. Raising it
    needs three things: `block_size` at least the request (else the request is a
    personal block, which is destroyed on free like a dedicated one), a change
    to `charged()`, which charges any request of `DEDICATED_MIN` or more its own
    size, and the change limited to activations (KV, weights and the arenas stay
    dedicated). Keeping the pooled high-water costs the memory declined below on
    a 2 GiB card (peak 1040.2 MiB against 976.2 MiB), so S4d states the
    trade-off it chose. The `Recycler` shrinks or goes only on that evidence;
    removing `kernels.vulkan.act_recycle_mib` (`INFR_ACT_RECYCLE_MIB`) is then a
    Breaking entry in `CHANGELOG.md`. heapr itself reads no environment variable
    or config.

    At the default `kernels.vulkan.act_recycle_mib` of 64 MiB, Qwen3.5-0.8B
    Q4_K_M (qwen35) pp2048 at ubatch 512 on the MX550 still opens shared blocks
    every forward: 19 opens over 11 forwards, with an activation peak of 256.9
    MiB and 63 MiB held. The activation peak is well above the budget (it
    includes buffers the cache never holds, the dedicated ones), so the cache
    cannot keep the forward's pooled set whole and the forward goes back to
    gpu-allocator for the rest.

    Considered and declined:

    - A budget of 128 or 256 MiB. Both stop the churn, but this run's peak
      driver usage rises to 1040.2 MiB, above main's 976.2 MiB (0.28 without the
      cache: 787.8 MiB; the cache at 64 MiB: 787.8 MiB; at 128 and at 256:
      1040.2 MiB), so the cache would cost memory against main on a 2 GiB card.
    - An adaptive cap of `min(act_recycle_mib, pooled activation high-water)`.
      The high-water there is about 257 MiB, so against a 128 MiB ceiling (the
      alternative weighed) the cap would still hold 128 MiB and not lower the
      peak; against the shipped 64 MiB it is just 64 MiB. It only helps where a
      model's pooled set is below the ceiling.

    The figures are single runs read with `INFR_PROF_VRAM=1`, not repeated
    measurements. Timing, `gatr perf`, `-r 3`, arms alternated
    main/0.28/cache/cache/0.28/main (each figure the mean of two runs), qwen35
    pp2048 on the MX550: main 1531.8 t/s, 0.28 without the cache 1521.7 t/s,
    cache at 64 MiB 1551.2 t/s. Even churning, the cell is faster than both;
    what the churn costs against a churn-free budget was not measured within one
    run.

    **Part 1 (`memory.act_pool_max_mib`) shipped. The XTX, the Raphael iGPU,
    `office-infr` (MX550 and Xe1), `linux-9060xt-infr` and `windows-9060xt-infr`
    are measured, and the recycler stays on (Decision, below).** The
    `memory.act_pool_max_mib` tuning parameter (`INFR_TUNE`, default 32, so
    nothing changes by default) is the size from which an activation is
    dedicated; raised, the larger activations are pooled. It meets the three
    requirements: `BlockPolicy::block_size` answers at least the request for a
    shared request in `[DEDICATED_MIN, memory.act_pool_max_mib)` (at the default
    of 32 that range is empty and `BlockPolicy` matches `VkPolicy`); `charged()`
    follows the heap's plan whatever the request's size, so a pooled activation
    is charged the block it opens and a dedicated one its own size; and
    `pool::dedicates` limits the setting to activations (`make_alloc`'s
    `PoolUse::Activations`), while KV, weight and arena buffers stay dedicated
    at any size and every other buffer from `DEDICATED_MIN`. `VkBuffer::drop`
    holds every activation that is not dedicated, so the recycler holds the
    pooled ones too, within `kernels.vulkan.act_recycle_mib`: one bigger than
    that budget is not held but freed at once (`Recycler::put` hands it back),
    and held ones are evicted oldest first to make room. The S4a counter counts
    a dedicated block as an open, so the opens of the two arms compare.

    **Measurements (arms interleaved under `gatr perf`; S4d part 1 build on XTX
    and Raphael, `main` `5800d299` on `office-infr`, with the `gatr perf` lease
    lapsing during the 116-minute Xe1 `d32768` run):**
    - **Large-activation pooling on RX 7900 XTX (`Vulkan0`, RADV, Mesa 26.3.1,
      Qwen3-30B-A3B streamed: `Q4_K_M` with `INFR_VRAM_LIMIT=10g` and `Q8_0`
      30.3 GiB, `pp2048 -u 512` and `tg128` at `d0`/`16k`/`32k`, start load
      0.85):** `memory.act_pool_max_mib=512` cut prefill opens from 27 to 19 per
      11 forwards, and to 5 with `memory.retain_mib=512` at ~320 MiB more peak;
      every cell's speed was within ~1% of default, so the default stays 32.
    - **Recycler on (default 64 MiB) vs off (`INFR_ACT_RECYCLE_MB=0`), RX 7900
      XTX (`Vulkan0`, RADV, same 12 streamed cells, start load 0.94):** opens
      27→48, peak −180–220 MiB; every cell within ±1% except `Q8_0` decode up to
      +2% faster with the recycler off (`d0 tg128` 56.2/56.0 vs 58.2/56.1,
      `d16k tg128` 42.3/42.7 vs 43.5/43.2).
    - **Recycler on vs off, Raphael iGPU (`Vulkan1`, RADV, `Qwen3-0.6B:Q4_K_M`,
      `pp2048 -u 512` and `tg128`, interleaved `A D A D`):**
      - `d0` (start load 0.14): `pp2048` 366.02/365.69 vs 367.22/366.46
        (`1.003x`), `tg128` 68.42/68.46 vs 68.55/68.34 (`1.000x`).
      - `d4096` (start load 1.52 right after another job finished, end load
        0.16): `pp2048` 124.79/124.88 vs 124.63/124.83 (`0.999x`), `tg128`
        37.76/37.85 vs 37.74/37.74 (`0.998x`).
      - `d16384 pp2048` (1 pair, same run as `d0`): 41.21 vs 40.95 (`0.994x`);
        `d32768` not run on the 2-CU iGPU.
      - `INFR_PROF_VRAM=1` (`pp2048 d0`, 11 forwards): opens 4→32, peak
        669.8→606.0 MiB (−63.8 MiB).
    - **Recycler on vs off, NVIDIA GeForce MX550 (`Vulkan1`, discrete, 2.24 GiB
      device-local, NVIDIA `620.85.02`, `Qwen3.5-0.8B:Q4_K_M`, `main`
      `5800d299`, `pp2048 -u 512` and `tg128`, interleaved `A D A D`):**
      - `d0` (clean-load run, start load `0.11`, end `0.21`): `pp2048`
        `1525.51/1518.49` (mean `1522.00`) vs `1495.96/1486.72` (mean `1491.34`,
        `D/A = 0.980x`, `−2.0%`; earlier run right after build at start load
        `1.17`: `1577.74/1564.57` vs `1535.93/1528.15`, `0.975x`), `tg128`
        `113.49/112.84` (mean `113.16`) vs `112.77/113.03` (mean `112.90`,
        `0.998x`; earlier run at load `1.42`: `114.95/115.05` vs
        `114.35/114.71`, `0.996x`).
      - `d16384`: `pp2048` first run (start load `1.27`, end `1.24`)
        `662.52/653.23` (mean `657.88`) vs `650.96/648.75` (mean `649.86`,
        `0.988x`, `−1.2%`); clean-load repeat (start load `0.18`, end `1.16`)
        had one dip on `[2] D` (`655.54/649.62` vs `553.45/641.84`, `0.916x`;
        without the dip `641.84 / 652.58 = 0.984x`). `tg128` (start load `1.16`,
        end `0.69`) `69.46/69.91` (mean `69.69`) vs `69.29/69.40` (mean `69.34`,
        `0.995x`; first run at load `1.24 → 0.68`: `69.80/69.91` vs
        `69.59/69.84`, `0.998x`).
      - `d32768` (start load `0.68`, end `0.13`): `pp2048` does not fit
        (`Error: prompt 32769 + gen 0 exceeds the session KV capacity 25088`);
        `tg128` `58.92/58.58` (mean `58.75`) vs `58.41/58.61` (mean `58.51`,
        `0.996x`).
      - `INFR_PROF_VRAM=1` (`pp2048 -u 512 d0 -r 1`, 11 forwards): opens `19→41`
        (forwards 5–11: `13→35`), highest usage `772.5→612.5 MiB` (`−160.0 MiB`;
        `device_used` `627.4→566.8 MiB`, `act_peak` `256.9 MiB` both arms, held
        `63.0→0.0 MiB`).
    - **Recycler on vs off, Intel Xe1 (`Vulkan0`, `Intel(R) Graphics (RPL-U)`,
      integrated, unified memory, Mesa `26.3.1-arch1.3` ANV,
      `Qwen3-0.6B:Q4_K_M`, `main` `5800d299`, `pp2048 -u 512` and `tg128`,
      interleaved `A D A D`):**
      - `d0` (start load `0.53`, end `1.35`): `pp2048` `692.83/692.79` (mean
        `692.81`) vs `678.58/677.60` (mean `678.09`, `D/A = 0.979x`, `−2.1%`),
        `tg128` `37.47/37.64` (mean `37.56`) vs `37.10/37.62` (mean `37.36`,
        `0.995x`).
      - `d16384` (start load `1.35` on `pp2048` → `0.17` on `tg128`, end
        `0.15`): `pp2048` `79.07/79.11` (mean `79.09`) vs `79.02/78.98` (mean
        `79.00`, `0.999x`), `tg128` `9.24/9.19` (mean `9.22`) vs `9.24/9.22`
        (mean `9.23`, `1.002x`).
      - `d32768` (start load `0.11`, end `0.30`; `gatr perf` lease lapsed during
        the 116-minute run, though load stayed `0.06–0.30` and arm spread was
        `<= 0.01 t/s`): `pp2048` `37.24/37.25` (mean `37.25`) vs `37.20/37.20`
        (mean `37.20`, `0.999x`), `tg128` `5.06/5.07` (mean `5.06`) vs
        `5.06/5.06` (mean `5.06`, `0.999x`).
      - `INFR_PROF_VRAM=1` (`pp2048 -u 512 d0 -r 1`, 11 forwards): opens `4→32`
        (forwards 5–11: `0→28`), highest usage `761.7→641.7 MiB` (`−120.0 MiB`;
        `device_used` `695.6→631.7 MiB`, `act_peak` `72.3 MiB` both arms, held
        `63.5→0.0 MiB`).
    - **Untimed rerun, MX550 and Xe1 (`land/heapr-s4` `982e81fb`, 2026-12-19,
      same cells, one `INFR_PROF_VRAM=1` run per arm, no guard refusal in either
      arm):** opens per forward from forward 4 are `5,2,1,2,2,2,2,2` with the
      recycler and `5,5,5,5,5,5,5,5` without on the MX550, and `4,0,0,0,0,0,0,0`
      vs `4,4,4,4,4,4,4,4` on the Xe1. Totals match the `5800d299` run (`19→41`,
      `4→32`), as do the activation peaks (`256.9 MiB` MX550, `72.3 MiB` Xe1) in
      both arms. Highest usage fell less here: `672.2→612.2 MiB` on the MX550
      (`device_used` `581.9→566.8 MiB`), `641.7→641.7 MiB` on the Xe1, so the
      recycler's resident cost moves between runs.
    - **Recycler on vs off, RX 9060 XT and Raphael iGPU (`linux-9060xt-infr`,
      RADV, Mesa 26.3.1, `main` `3bdc1019`, release build, 2026-12-22,
      `--ctx 34816`, `pp2048 -u 512` and `tg128`, `A D A D` per cell under
      `gatr perf`; A = default, D = `INFR_ACT_RECYCLE_MB=0`; the script waited
      for a 1-minute load below 1 at its start only, start load 0.94, so the
      load column is what each cell's four runs started at):**

      RX 9060 XT (`Vulkan0`), `Qwen3-8B:Q4_K_M`, `-r 1`:

      | Cell              | A (t/s)           | D (t/s)           | D/A    | Load         |
      | ----------------- | ----------------- | ----------------- | ------ | ------------ |
      | `pp2048` `d0`     | 2003.09 / 2003.33 | 2003.97 / 2001.73 | 0.9998 | 0.87 to 0.95 |
      | `pp2048` `d16384` | 1319.00 / 1315.77 | 1316.69 / 1315.20 | 0.9989 | 0.87 to 1.63 |
      | `pp2048` `d32768` | 993.40 / 992.66   | 992.88 / 992.23   | 0.9995 | 0.44 to 1.01 |
      | `tg128` `d0`      | 61.10 / 61.52     | 61.31 / 61.79     | 1.0039 | 0.39 to 0.51 |
      | `tg128` `d16384`  | 39.24 / 39.62     | 39.33 / 39.34     | 0.9976 | 0.20 to 0.36 |
      | `tg128` `d32768`  | 27.31 / 27.31     | 27.30 / 27.32     | 1.0000 | 0.22 to 0.28 |

      Raphael iGPU of a Ryzen 5 7600 (`Vulkan1`), `Qwen3-0.6B:Q4_K_M`, `-r 3`
      (each figure the mean of the run's three reps):

      | Cell              | A (t/s)         | D (t/s)         | D/A   | Load         |
      | ----------------- | --------------- | --------------- | ----- | ------------ |
      | `pp2048` `d0`     | 390.60 / 383.19 | 388.05 / 379.87 | 0.992 | 0.14 to 0.38 |
      | `pp2048` `d16384` | 38.22 / 37.99   | 36.96 / 37.59   | 0.978 | 0.09 to 0.30 |
      | `tg128` `d0`      | 74.29 / 77.28   | 77.07 / 77.09   | 1.017 | 0.03 to 0.10 |
      | `tg128` `d16384`  | 15.61 / 15.61   | 15.61 / 15.62   | 1.000 | 0.00 to 0.28 |

      On the RX 9060 XT the recycler makes no difference: every cell is within
      0.4%. The Raphael cells support no conclusion below about 2%: two runs of
      one arm differ by up to 2.2% on prefill and by 4.0% on `tg128` `d0`, so
      the 2.2% loss at `pp2048` `d16384` is at the edge of what they can show.
      The Raphael `d32768` cells were not run: trimmed for time. The `tg128`
      cells there ran under a second lock, started at load 0.03.

      `INFR_PROF_VRAM=1` (`pp2048 -u 512 d0 -r 1`, 11 forwards, one run per
      arm): on the RX 9060 XT opens `28→48`, highest usage `5488.1→5288.2 MiB`
      (`−199.9 MiB`), activation peak `283.1 MiB` in both arms; on Raphael opens
      `4→32`, highest usage `736.4→616.4 MiB` (`−120.0 MiB`), activation peak
      `69.5 MiB` in both. From forward 5 on, Raphael opens nothing with the
      recycler and 4 blocks a forward without it, and the RX 9060 XT opens 3 to
      4 against 6.

    - **Recycler on vs off, RX 9060 XT and Raphael iGPU (`windows-9060xt-infr`,
      AMD Windows driver 26.11.2, release build of `main` `3bdc1019`,
      2026-12-22; `Vulkan0` is the RX 9060 XT with `Qwen3-8B:Q4_K_M`, `Vulkan1`
      the Ryzen 5 7600's Raphael iGPU with `Qwen3-0.6B:Q4_K_M`, both unsloth
      GGUFs; A = default (64 MiB), D = `INFR_ACT_RECYCLE_MB=0`, order `A D A D`
      per cell under `gatr perf`, `-r 1` per run):** the commands are
      `infr bench <model> -p 2048 -n 0 -u 512 -d <depth> -r 1 --ctx 34816 --json`
      (`pp2048`) and
      `infr bench <model> -p 0 -n 128 -d <depth> -r 1 --ctx 34816 --json`
      (`tg128`). `D/A` is the ratio of the arm means; a spread is (max − min) /
      mean of one arm's two runs. A1, D1, A2 and D2 are raw t/s in run order.

      | Device  | Model      | Cell              | A1      | D1      | A2      | D2      | D/A                       | Spread A | Spread D |
      | ------- | ---------- | ----------------- | ------- | ------- | ------- | ------- | ------------------------- | -------- | -------- |
      | Vulkan0 | Qwen3-8B   | `pp2048` `d0`     | 1903.02 | 1860.00 | 1905.01 | 1860.40 | 0.977                     | 0.10%    | 0.02%    |
      | Vulkan0 | Qwen3-8B   | `pp2048` `d16384` | 929.55  | 918.12  | 929.56  | 916.06  | 0.987                     | 0.00%    | 0.22%    |
      | Vulkan0 | Qwen3-8B   | `pp2048` `d32768` | 635.46  | 629.89  | 635.11  | 628.37  | 0.990                     | 0.06%    | 0.24%    |
      | Vulkan0 | Qwen3-8B   | `tg128` `d0`      | 61.59   | 61.71   | 61.51   | 61.70   | 1.003                     | 0.13%    | 0.02%    |
      | Vulkan0 | Qwen3-8B   | `tg128` `d16384`  | 39.70   | 39.76   | 39.73   | 39.82   | 1.002                     | 0.08%    | 0.15%    |
      | Vulkan0 | Qwen3-8B   | `tg128` `d32768`  | 26.47   | 26.52   | 26.57   | 26.59   | 1.001                     | 0.38%    | 0.26%    |
      | Vulkan1 | Qwen3-0.6B | `pp2048` `d0`     | 398.26  | 395.64  | 397.47  | 395.65  | 0.994                     | 0.20%    | 0.00%    |
      | Vulkan1 | Qwen3-0.6B | `tg128` `d0`      | 52.40   | 46.60   | 45.25   | 47.42   | 0.963                     | 14.64%   | 1.74%    |
      | Vulkan1 | Qwen3-0.6B | `pp2048` `d16384` | 44.95   | 47.62   | 47.24   | 47.38   | 1.030                     | 4.97%    | 0.51%    |
      | Vulkan1 | Qwen3-0.6B | `tg128` `d16384`  | 7.79    | 7.96    | 7.66    | 7.74    | 1.016                     | 1.68%    | 2.80%    |
      | Vulkan1 | Qwen3-0.6B | `pp2048` `d32768` |         |         |         |         | not run: trimmed for time |          |          |
      | Vulkan1 | Qwen3-0.6B | `tg128` `d32768`  |         |         |         |         | not run: trimmed for time |          |          |

      Superseded first readings of the two Raphael `pp2048` cells (A1/D1/A2/D2):
      `d0` 362.05/351.03/357.97/359.23, `d16384` 32.58/36.16/38.50/39.35.
      Sub-agents were working on the machine during part of that run and the
      iGPU shares system RAM; that is the likely cause of the `d16384` A runs
      differing this much, not a proven one. The load samples taken after those
      two cells (CPU 1.3% and 0.7%, queue 0.00) look idle, so they do not show
      the activity. The RX 9060 XT cells are from that first run and were not
      repeated. The repeated `pp2048` `d16384` cell still has a 4.97% spread in
      A.

      Load (Windows has no load average: total CPU and processor queue length, a
      1-minute mean at each start and one 5 s sample after each cell). RX 9060
      XT cells: start CPU 6.6%, queue 0.42; after-cell CPU 0.9 to 33.2% (33.2%
      after `pp2048` `d0` and 19.0% after `pp2048` `d16384`), queue 0.00.
      Raphael cells (a second run): start CPU 0.7%, queue 0.00; after-cell CPU
      0.9 to 1.5%, queue 0.00.

      Untimed `INFR_PROF_VRAM=1` (`pp2048 d0`, 11 forwards, one run per arm): on
      the RX 9060 XT opens `28→48` (+20), highest usage `5510.4→5310.4 MiB`
      (`−200.0 MiB`); on Raphael opens `4→32` (+28), highest usage
      `761.7→641.7 MiB` (`−120.0 MiB`).

      On the RX 9060 XT, prefill is slower with the recycler off at every depth
      (2.3%, 1.3% and 1.0% at `d0`, `d16384` and `d32768`), by more than the
      spreads. Decode is within 0.3%, slightly faster with the recycler off at
      every depth (+0.25%, +0.19% and +0.13% at `d0`, `d16384` and `d32768`);
      the first two exceed their spreads, the `d32768` one does not. On Raphael
      only `pp2048` `d0` has a spread small enough to read a sub-1% gap: it is
      0.6% slower with the recycler off (0.994), against spreads of 0.20% and
      0.00%. In the other three cells the gap is not larger than the spread, so
      they support no conclusion.

    - **Decision:** keep `memory.act_pool_max_mib` at default 32, and keep the
      recycler on at its 64 MiB default (`kernels.vulkan.act_recycle_mib`,
      `INFR_ACT_RECYCLE_MIB`), on every device with no tuning row (2026-12-22).
      With it off, `pp2048` `d0` prefill is about 2% slower on the RX 9060 XT
      under the AMD Windows driver, the Xe1 and the MX550, and no cell of the RX
      9060 XT under RADV moves by more than 0.4%. The clearest reading against
      it is the RX 7900 XTX's streamed `Q8_0` decode, up to 2% faster with it
      off. Its cost is memory: highest usage was 60 to 220 MiB lower with it
      off, except in one Xe1 rerun where it did not change. Plan 46
      (`46-activation-arena.md`) measures whether placing activations by
      lifetime would replace it.

  **Near the budget, a block is sized to the request (owner, 2026-12-13, from
  office-infr's measurements on the MX550, driver 620.85.02).** This is S4c's
  reason. `docs/kernel-tuning.md`, "The MX550's reserves, measured", records the
  failure: a deep prefill is refused when a 24.0 MiB or 26.5 MiB buffer opens a
  new 128 MiB shared block with the driver budget nearly used. office-infr's
  report (2026-12-13) adds that, near the budget, the biggest waste is a small
  buffer (20 to 29 MiB) opening such a block, and that the bisected smallest
  passing post-KV reserve on that card is in (214, 228] MiB; the default
  stays 256. Both are recorded in the same section.

- **S5: explicit-type requests for the UMA spill, the KV host overflow and the
  system-placed staging ring. Shipped.** Delivers `MemoryTypeSel::Explicit`, and
  moves `alloc_vram_mapped` onto it. The budget treatment is decided before the
  move, because today the KV host overflow is `budget_check=false` and the UMA
  spill is not charged to `device_used`: either those allocations are counted in
  heapr's block count only, with the budget behaviour unchanged and tested
  unchanged, or they are budgeted and the tests that pin today's behaviour are
  changed on purpose and say so. Decided: counted, not budgeted. The existing
  UMA spill check stays in infr (`make_buf_ex_once`'s `check_vram_commit` before
  `alloc_vram_mapped`), so the spill is still guarded. This changes S3's sum:
  once the spill, the KV host overflow and `uma_probe.rs`'s `mapped` helper
  (which calls `alloc_vram_mapped`) go through heapr, `raw_memory_allocations`
  no longer includes them, so they are not counted twice; only
  `uma_probe/tests/import.rs`'s host-pointer import stays raw.

  The system-placed ring (`make_staging_ring`'s `System` arm, through
  `alloc_host_mapped` and `alloc_vram_mapped`) has its own budget treatment,
  which S5 keeps as the code has it: on a discrete device it is an uncounted
  `MappedUse::HostStaging` mapping (no `device_used` charge, no guard check); on
  unified memory it is a counted `MappedUse::Device` one, charged to
  `device_used` and admitted by the guard (`budget_check` is the `counted`
  flag). So it is counted in heapr's block count in both cases, and the budget
  behaviour is tested unchanged. Other tests: a unit test that an explicit type
  is honoured even when a preferred type exists; the existing UMA and KV
  overflow tests unchanged under the first option.

  How it shipped: heapr-vulkan 0.2.0 carries `MemoryTypeSel::Explicit` and its
  unit tests (`an_explicit_type_is_honoured_even_when_a_preferred_type_exists`
  among them). In infr, `Pool::allocate_in_type` makes every `alloc_vram_mapped`
  allocation a dedicated block of exactly the type the backend chose, admitted
  unasked (the budget checks stay where they were, before the call), and
  `Backing::Vram` holds the heap's allocation and its mapping and frees it
  through the pool. Dedicated, not shared, for every size: each was a
  `VkDeviceMemory` of its own before, the spill's guard charge (`Commit::Own` of
  its size) assumes one, and a small spill sharing a block would change it; that
  waits for S4's block policy if it is wanted. Each block now chains
  `VkMemoryDedicatedAllocateInfo` and carries `DEVICE_ADDRESS`, as every block
  of the pool does. `raw_memory_allocations` no longer counts them, and the
  `prof.vram` breakdown counts them among the heap's own blocks, so its check
  against the heap still agrees. Tests:
  `a_mapped_placement_is_one_heap_block_until_it_drops` (each of the host KV
  buffer, the spill and a system ring slot is one heap block, counted once,
  freed through the heap; it went red with a `raw_memory_allocations` increment
  planted in `alloc_vram_mapped` and with the pool free skipped in the `Vram`
  drop), and S3's random-script count test, whose mapped buffers are now tallied
  as dedicated blocks. Shipped rests on runs on mxaddict-pc under RADV, on the
  RX 7900 XTX (`Vulkan0`) and the Raphael iGPU (`Vulkan1`), and on `office-infr`
  on `main` (`5800d299`, 2026-12-16) under Mesa `26.3.1-arch1.3` ANV (Intel Xe1
  `Vulkan0`) and NVIDIA `620.85.02` (MX550 `Vulkan1`), where all 22/22
  `infr-vulkan` lib GPU tests and 28/28 `infr-llama` `vram_limit_tests` +
  `vram_fill_tests` passed on both devices. Under AMD Windows 26.11.2, on
  infr-windows-9060xt (RX 9060 XT and Raphael, `3bdc1019`, 2026-12-22), the
  `infr-vulkan` tests `pool::gpu_tests`,
  `vram_breakdown_tally_follows_each_kind_of_allocation` and `uma_probe::tests`
  passed 22/22 on each device, and `vram_limit_tests` and `vram_fill_tests`
  passed 28/28 on each, printing 12 skip lines on the RX 9060 XT and 16 on
  Raphael. `make_buf_ex_once`'s UMA spill branch was taken 0 times on Raphael.
  What is left is in `docs/backlog.md`, B-HEAPR-S5-UNRUN.

- **Later, not scheduled:** crcbl adoption, after heapr is done and infr is
  migrated to it (decision 4); the D3D12 adapter (`ID3D12Heap`, placed
  resources); the Metal adapter (`MTLHeap`, with the hazard-tracking and fence
  design above); linear and ring pools, images with the class tag and
  granularity, per-size slabs; memory-level aliasing for crcbl's transient pool;
  a generic backend interface (opaque classes and flags) once a second backend
  is real; moving `BudgetSource` into heapr once a second user exists. WebGPU is
  out of scope, and a CPU backend is at most pinned host staging.

## Decisions for the owner

1. **proptest or a seeded PRNG (decided by the owner, 2026-12-13).** No
   proptest. Property tests use a hand-rolled seeded PRNG, which now lives in
   its own published crate, `rngr` (kryptic-sh/rngr, 0.1.0 on crates.io), with
   the seed printed on failure. The generators hand-copied in about 50 infr
   files move onto rngr later, in a separate migration (rngr's
   `docs/backlog.md`, "Moving infr onto rngr").
2. **gpu-allocator after S2 (decided by the orchestrator, 2026-12-13; retired
   2026-12-16).** S2 removes gpu-allocator from every infr crate's normal
   dependencies and replaces `gpu_allocator::MemoryLocation` with a heapr-owned
   `Location` everywhere. gpu-allocator initially stayed only as a
   dev-dependency of the differential test, for as long as that test was wanted.
   No switch: AGENTS.md says no backward-compatibility shims before 1.0, and a
   switch keeps the mirror and its version test alive. Once S1–S5 and S4a–S4d
   Part 1 landed on `main`, `pool/differential_tests.rs` was retired and
   gpu-allocator was removed completely from workspace dependencies and
   dev-dependencies; `pool/type_tests.rs` and `pool.rs` unit/GPU tests own the
   placement and policy coverage.
3. **`VkMemoryDedicatedRequirements`.** Deferred: querying it could change which
   allocations are dedicated, which would break the bit-identity and budget
   gates in S2. Decide whether to add it after S2 (crcbl needs it for images
   that require dedicated memory, which matters for decision 4).
4. **crcbl adoption timing (decided by the owner, 2026-12-13).** crcbl migrates
   to heapr after heapr is done and infr is migrated to it. crcbl may then need
   the features deferred above: `Class` and `Granularity` for images (see
   "Future work, not built" under Design) and `VkMemoryDedicatedRequirements`
   (decision 3); see also "What crcbl needs". Whether the entry recording the
   decision to take gpu-allocator is closed now or only once heapr 0.1.0 is
   published is still open.

5. **Open design points**, each to be settled before or in the slice that needs
   it: whether `heapr-vulkan` is its own crate (the extraction and publish
   questions are answered: heapr is its own repository on crates.io from the
   start); how the `ash` version is pinned (heapr's adapter against infr's); and
   whether a heapr error distinguishes a refusal from out-of-memory, which
   `make_buf_ex`'s retry needs.

## Not determined

- Any cost, block count or benchmark, and anything on Windows or Metal. Nothing
  was run.
- Whether crcbl's render graph aliases at the memory level (only the
  `transient.rs` header was read).
- The full list of tests that reach `pool`; the ones named above are those read,
  and more may exist under `crates/infr-llama/tests/`.
- Whether gpu-allocator's Metal and D3D12 backends are useful references (not
  read).
- Whether the owner has formally closed crcbl's "take gpu-allocator" entry.
- How infr's drivers answer `VkMemoryDedicatedRequirements`: nothing queries it.
- That TLSF beats the free-list scan in practice: an inference from the code,
  not a measurement.
