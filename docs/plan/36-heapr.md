# 36 — heapr, a GPU memory allocator crate

**Status:** Proposed 2026-12-08, awaiting the owner's approval of the design; no
code.

Source: a read-only research report on `main`, code reads with no runs. Where
the report marks a claim as an inference, this plan says so. Nothing below was
measured for this plan, and every figure is quoted from the backlog entry that
owns it.

## Why

**The decision (owner, 2026-12-08):** build a GPU memory allocator crate named
`heapr`. It starts as `crates/heapr` inside the infr workspace, for early
development. Once it is mature it moves to its own kryptic-sh repository under
the same name. It serves infr first and crcbl (the kryptic-sh GPU engine) later.

`docs/backlog.md` B-POOL-GROWING-BLOCKS records "replacing the allocator is the
owner's call" as considered and not taken. The owner has now made that call, so
the entry's open question is closed by this plan.

The pain points today, each in the backlog under the id given:

- **B-POOL-GROWING-BLOCKS (2026-12-07).** gpu-allocator 0.28 grows its blocks,
  and a request larger than the current block gets its own `VkDeviceMemory`,
  which raises the allocation count (unmeasured on the XTX, Raphael and
  Windows). It frees an emptied block unless it is the last of its type, and has
  no trim or keep call, so a forward re-opens and destroys blocks every time:
  2-5% of prefill measured on the Xe1. That is why `recycle.rs` exists.
- **B-ACT-RECYCLE-MX550-CHURN (2026-12-08).** At the 64 MiB default the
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
  counts as an allocation. DeepSeek V4-Flash has 272 allocations per slot, and
  15 slots would reach the guaranteed 4096. The check is not atomic, and only KV
  allocations are admitted this way.
- **B-FIRST-BLOCK-COST (2026-11-30).** The first weight opens a 64 MiB BDA block
  before a small model needs it. It matters on a 2 GiB card.
- **B-IGPU-STAGED-UPLOAD-CORRUPT (2026-12-01).** On Raphael under the AMD
  Windows driver a 40 MiB upload comes back wrong, depending on which memory
  type gpu-allocator picks for `CpuToGpu` staging (the device-local host-visible
  type on a 256 MiB heap). Taking the staging from host RAM fixed it. This is a
  memory-type selection policy issue; heapr's location-to-type table would own
  it, and the swap must preserve today's choices exactly.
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
| `llc.rs` sweep buffers                              | `GpuOnly`               | Probe code.                                                                                                                                                                                                                                                             | no                            | no               |

The BDA column means the buffer is created with `SHADER_DEVICE_ADDRESS`. Every
block gpu-allocator opens carries `DEVICE_ADDRESS` today
(`buffer_device_address: true`), whatever the buffers in it use.

**Allocations that bypass gpu-allocator**, which a swap covers or deliberately
leaves:

- **UMA spill and KV host overflow:** `alloc_vram_mapped` calls raw
  `allocate_memory`, `map_memory` and `bind_buffer_memory` on a dedicated block
  of a chosen memory type, chaining the `DEVICE_ADDRESS` flag by hand. It is
  tracked through `pool.raw_allocated` and `raw_memory_allocations`. S5 covers
  it.
- **P2P export and import** (`p2p.rs`): external-memory dedicated allocations.
  Left raw.
- **Probes:** `uma_probe.rs`, the `kq_fma` `kv_alloc_cost` probe and the
  budget-ceiling probe. Raw allocate and free on purpose, because they measure
  what the driver commits. Left raw.

**Features built around the allocator**, and where each lands:

| Feature                                                                                                                                           | What it needs from an allocator                                                         | Moves to heapr, or stays in infr                                                                                                                                                                                                                                                                                                               |
| ------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| VRAM budget guard (`check_vram_commit`, `pool::admits` and `Commit`)                                                                              | The commitment of a request before it is made: `Own(size)`, `InOpenBlock` or `NewBlock` | The `Commit` prediction moves, because heapr owns the blocks. The ledger mirror, `PoolLedger::lose` and the `MIRRORED_GPU_ALLOCATOR` version test disappear. heapr exposes `plan` and an `admit` hook under its lock. The numbers (used, budget, headroom, error text) stay in infr.                                                           |
| Budget source (`VK_EXT_memory_budget`, `memory_reading`, `budget_snapshot`, `budget_ceiling`)                                                     | Driver reading and per-heap ceilings                                                    | The `BudgetSource` trait moves, implemented by the Vulkan adapter. The ANV budget-ceiling probe and the WDDM clamp stay in infr, as a wrapper source.                                                                                                                                                                                          |
| WDDM cap `memory.wddm_budget_pct`                                                                                                                 | Per-heap ceilings                                                                       | A decorator over `BudgetSource`. The pct config stays in infr.                                                                                                                                                                                                                                                                                 |
| calloc contract and poison (`alloc`, `alloc_uninit`, `fill_buf`, `alloc_zeroed_batch`)                                                            | Nothing: the fill is on the `VkBuffer` after allocation                                 | Stays in infr. heapr never promises zeroed memory. A recycled buffer must still be filled like a new one (pinned by `a_recycled_buffer_is_filled_like_a_new_one`).                                                                                                                                                                             |
| KV overflow to host (`make_alloc`, `kv_stays_in_vram`, `alloc_kv_host`)                                                                           | A VRAM-first decision from the budget, then a host-visible non-device-local type, BDA   | Policy stays in infr. heapr gains an explicit-type, dedicated, mapped, BDA request (the same primitive as `alloc_vram_mapped`).                                                                                                                                                                                                                |
| UMA handling (`uma_overflow_type`, `device_local_room`, `uma_probe.rs`)                                                                           | An explicit memory-type override per request, and room per heap                         | Policy and probes stay in infr. heapr offers `MemoryTypeSel::{Location(loc), Explicit(ty)}`.                                                                                                                                                                                                                                                   |
| Weight pager and eviction (`pager.rs`, `GpuPager`, `FillReader`)                                                                                  | One huge dedicated BDA buffer                                                           | Stays in infr. It is a slot free-list with LRU eviction inside one buffer, not an allocator eviction. Nothing evicts allocator memory today; the `Policy::on_pressure` hook below would be new.                                                                                                                                                |
| Transient pool (`recycle.rs`, `Recycler<T>`)                                                                                                      | Keep empty blocks, and an explicit trim                                                 | The strongest case for moving: block retention and `trim()` move into heapr (S4). The exact-size buffer cache above could shrink or go away after measurement. `act_held`, `device_local_room` and `vram` report held bytes, which no plan may count as room (`VramInfo::alloc_room` leaves them out), so heapr must report reclaimable bytes. |
| Staging ring (`make_staging_ring`, `upload_staged_ring`)                                                                                          | Persistently mapped host-visible slots; fences are infr's                               | Stays in infr. heapr could offer a `LinearRing` primitive, but infr's ring needs a fence per slot, so it does not move in the first slices.                                                                                                                                                                                                    |
| Allocation count (`admit_memory_allocation`, `memory_allocations_bound`, `dedicated_allocations`, `pooled_allocations`, `raw_memory_allocations`) | The exact count of live `VkDeviceMemory`                                                | Moves to heapr (S3). It owns the blocks, so the count is exact, and the fallback that walks gpu-allocator's report goes away.                                                                                                                                                                                                                  |
| `device_used` tally                                                                                                                               | Per-location committed bytes                                                            | Stays in infr: charged in `make_buf_ex` and credited in `free_pooled` (device-local only), as the guard's fallback tally, through S2 to S4. heapr's per-location stats are exposed beside it; the tally moves only in a later slice that shows the two equal.                                                                                  |

**Perf-check caveat (inferred from B202).** Allocator state moves addresses and
alignment, and decode A/B shows a ±5% swing from those effects. A swap changes
addresses, so expect that noise in the S2 A/B.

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

**crcbl's recorded decision is reopened only at extraction.** crcbl's entry to
adopt gpu-allocator stands until heapr is extracted to its own repository. The
report found no record that the owner has closed it; that is one of the
decisions below.

Descriptor heaps (DX12) are a different problem (descriptor allocation) and out
of scope unless the owner says otherwise. The "page allocator" row (d) in
crcbl's backlog is a texture-layer layout table, not a memory allocator; it is
the trigger for adopting an allocator, not the API. Whether crcbl's render graph
aliases at the memory level was not read (inferred: today it reuses handles, so
memory-level aliasing would be new).

## Design

All of this is a proposal; nothing is built.

### Core

- **TLSF** (two-level segregated fit) as the general sub-allocator: O(1)
  allocate and free, good worst-case fragmentation, good for mixed sizes in one
  block. It serves infr's transient churn and crcbl's many small objects.
  Alignment uses over-reserve and split. gpu-allocator's own free list is a
  linear best-fit scan, O(free chunks) per call (verified by reading 0.28). That
  a TLSF core is faster is the report's inference and is not benchmarked.
- **Linear and ring pools** on top of the core, for frame pools and the
  reset-at-fence pattern.
- **Dedicated allocations** for large, long-lived buffers (weights, KV, the
  arena): the core does not pretend to pack them. infr already does this.
- **Slabs** per size class for crcbl's thousands of equal-size objects: later,
  not in the first slices.
- **Buddy** is not recommended: power-of-two rounding wastes up to about 50% on
  big tensors.
- **Class tag** (`Linear` or `NonLinear`) on every allocation, so the
  granularity conflict can be honoured when crcbl brings images. infr always
  passes linear, so the first slice treats everything as linear but keeps the
  field.

### Sketch

```rust
// heapr core, no ash: offset-range sub-allocator.
// Proposal. Core types: Region, Class, Granularity, TlsfRange, RangeAllocator,
// RangeStats, Heap, Request, Allocation, HeapErr, HeapBackend, Policy,
// PolicyErr, Commit, MemClass (an opaque class id the adapter
// maps to memory types). The core names no Vulkan type: what is backend-specific
// is an associated type of HeapBackend (Flags, Extra). Adapter types
// (heapr-vulkan): the Vulkan Flags and Extra (memory_type_bits, MemoryTypeSel,
// Location, dedicated, mapped, device_address, name).
pub struct Region { pub offset: u64, pub size: u64 }
// Core parameter: the page size at which Linear and NonLinear regions may not
// share a page (Vulkan's bufferImageGranularity; 1 when irrelevant, as in infr).
pub struct Granularity(pub u64);
pub struct TlsfRange { /* free lists per size class */ }
impl TlsfRange {
    pub fn new(capacity: u64, granularity: Granularity) -> Self;
}
pub trait RangeAllocator {            // TLSF impl; Linear/Ring impls
    fn alloc(&mut self, size: u64, align: u64, class: Class) -> Option<Region>;
    fn free(&mut self, r: Region);
    fn stats(&self) -> RangeStats;    // used, largest_free, free_ranges
}
pub struct Heap<A: HeapBackend> { /* blocks per memory class, policy */ }
// The one input to both plan and alloc.
pub struct Request<A: HeapBackend> {
    pub size: u64, pub align: u64, pub class: Class, pub extra: A::Extra,
}
pub trait HeapBackend {               // the thin adapter
    type Block; type Err;
    type Flags;     // dedicated, device_address, external, ... (adapter-defined)
    type Extra;     // what a caller asks for beyond size/align/class (adapter-defined)
    fn create_block(&mut self, class: MemClass, size: u64, flags: Self::Flags)
        -> Result<Self::Block, Self::Err>;
    fn destroy_block(&mut self, b: Self::Block);
    fn mapped_ptr(&self, b: &Self::Block) -> Option<*mut u8>;
}
pub trait Policy {                    // the hooks
    fn block_size(&self, class: MemClass, open_blocks: usize, request: u64) -> u64;
    fn admit(&self, plan: &Commit) -> Result<(), PolicyErr>;       // budget guard, under the heap lock
    fn retain_empty(&self, class: MemClass, empty_bytes: u64) -> bool; // keep or destroy an emptied block
    fn on_pressure(&self, need: u64) -> u64;   // evict tiers; returns bytes reclaimed
}
pub enum Commit { Own(u64), InOpenBlock, NewBlock { block: u64, request: u64 } }
impl<A: HeapBackend> Heap<A> {
    pub fn plan(&self, req: &Request<A>) -> Commit;  // dry-run of what alloc would commit
    pub fn alloc(&mut self, req: &Request<A>) -> Result<Allocation, HeapErr>; // commits exactly plan(req)
    pub fn trim(&mut self) -> u64;               // destroy emptied blocks; bytes freed
}
```

`plan` must equal what the next `alloc` actually commits: that is what lets the
budget guard run before the allocation without a mirror. The pinned-versus-
evictable distinction rides on the request (a pinned allocation is never offered
to `on_pressure`), and frame pools are the linear primitive above.

### Vulkan adapter (`heapr-vulkan`)

- **Memory type selection:** a `Location` to flags table with required and
  preferred flags, in the style of crcbl's `MemoryRequest`. infr's table is
  first-type-preferred, then required, which is a copy of gpu-allocator's rule.
  The adapter keeps today's choices exactly for infr (see S2).
- **Block flags:** dedicated, `device_address`, external. `device_address` is on
  for every block by default, as infr does now.
- **Exact live-block count:** the adapter counts live `VkDeviceMemory`, so
  `maxMemoryAllocationCount` is enforced exactly.
- **`BudgetSource`** with per-heap ceilings (the WDDM cap is a decorator).
- **Explicit-type requests** (`MemoryTypeSel::Explicit`) for the UMA spill and
  the KV host overflow.
- **Persistent mapping:** map a host-visible block once. `map_memory` is
  externally synchronized per memory object.
- **Request fields** (the adapter's `Extra`, carried in the core `Request`
  beside `size`, `align` and `class`; `name` is also adapter-side):
  `memory_type_bits`, `location | explicit_type`, `dedicated`, `mapped`,
  `device_address`. A backend-neutral core would carry only the core fields plus
  an opaque `MemClass`; whether `dedicated` and `mapped` are core or adapter
  fields is settled in S1.

### Vulkan constraints the core respects

(Spec knowledge, not from the repository, except as noted.)

- `bufferImageGranularity`: linear and non-linear resources on one granularity
  page conflict, hence the class tag.
- `minStorageBufferOffsetAlignment`, `minUniformBufferOffsetAlignment` and
  `nonCoherentAtomSize`: infr reads none of them and uses
  `requirements.alignment`; keep that. Surface the atom size so the adapter can
  later offer a rounded flush range for non-coherent types. infr and crcbl both
  require host-coherent memory today (`check_host_mappable`).
- `maxMemoryAllocationCount`: counted exactly; crcbl's wall is 4096.
- `maxMemoryAllocationSize` (from `VkPhysicalDeviceMaintenance3Properties`,
  which infr reads): caps the block size, and an oversize request is an error,
  not a split.
- `VkMemoryDedicatedRequirements`: not queried by infr or gpu-allocator. The
  adapter takes a `dedicated` hint now; the query is deferred (decision 3).
- BDA: the block needs `VkMemoryAllocateFlagsInfo{DEVICE_ADDRESS}`.

## Slices

In build order. Every test below is **proposed, not written**.

- **S1: the core and its property tests, no GPU.** Delivers `crates/heapr` with
  the TLSF range allocator, the linear and ring primitives, `Commit` and `plan`,
  and `trim` over a mock backend. Tests: random alloc and free sequences against
  a model, with these properties: no two live regions overlap; every region lies
  inside its block and meets its alignment; freeing everything leaves one
  maximal free range; `stats` equals the sum of live regions; `plan` equals what
  the next `alloc` commits; allocation fails only when no free range of at least
  the class-rounded, alignment-padded size exists (O(1) TLSF rounds a request up
  to its size class, so it can fail while an exactly fitting range exists;
  whether to accept that or add a good-fit search is settled in S1, with the
  cost measured, and the property is restated to match). Each is shown to go red
  by breaking coalescing, the alignment split and `plan` in turn. A
  linear-versus-non-linear granularity fuzz is included. Needs decision 1.
- **S2: the Vulkan adapter, swapped in behind `pool::Pool`.** Delivers the
  adapter, with infr's dedicated rule kept exactly (`DEDICATED_MIN`, forced KV
  and arena) and today's memory-type choices kept exactly:
  B-IGPU-STAGED-UPLOAD-CORRUPT depends on which type `CpuToGpu` staging gets.
  The gpu-allocator mirror goes: `PoolLedger::lose`, `MIRRORED_GPU_ALLOCATOR`
  and the tests that compare the ledger with gpu-allocator's report
  (`ledger_matches_gpu_allocators_blocks`,
  `predicted_commits_are_what_gpu_allocator_opens`,
  `ledger_matches_gpu_allocator_after_reuse_eviction_and_release`,
  `the_mirror_is_of_the_resolved_gpu_allocator`). They are replaced by heapr's
  own consistency tests plus one differential test that runs the same random
  alloc and free script through heapr and gpu-allocator on a device. It asserts
  the same memory type per request and the same dedicated-or-pooled decision. It
  does not compare `Commit` or placement: TLSF placement and block growth will
  differ from gpu-allocator's best-fit and doubling. It needs gpu-allocator as a
  dev-dependency while it exists, see decision 2. A second proposed test pins
  the memory-type choice per location (`GpuOnly`, `CpuToGpu`, `GpuToCpu`) and
  per `memory_type_bits` mask against a table of today's choices on the same
  device, since B-IGPU-STAGED-UPLOAD-CORRUPT depends on them and token identity
  would not catch a changed type. S2 also preserves, each named so a gate can
  check it: persistent mapping of host-visible memory (dedicated host-visible
  buffers included); `DEVICE_ADDRESS` on every block; the
  `maxMemoryAllocationSize` caps on block size; `free_pooled`'s
  dedicated-versus-pooled counter split; and the `memory_allocations_bound`
  property, which adds `memory_type_count` for the one emptied block per type
  gpu-allocator may keep. heapr's retention rule must keep at most one emptied
  block per type so that bound stays true; S4 changes retention and then changes
  the bound deliberately, to heapr's exact count, and says so. Kept:
  `a_pooled_buffer_in_an_open_block_is_admitted_below_its_size`,
  `a_pooled_buffer_that_opens_a_block_is_refused_by_the_guard` and
  `a_recycled_buffer_is_filled_like_a_new_one`. Gates:
  - bit identity: the `crates/infr-vulkan/tests/*` parity tests
    (`weight_addr_parity`, `kv_addr_parity`, `shared_decode_parity`,
    `pager_gemv_parity`, `moe_fill_parity`), the `gpu_seam_tolerance_*` gate
    from AGENTS.md, and `infr run --temp 0 --seed N` token for token against the
    pre-swap binary on the same device;
  - budget: `vram_limit_tests` in
    `crates/infr-llama/src/seam/model/vram_limit_tests.rs`, and equality of the
    context the fit chooses at several `INFR_VRAM_LIMIT` values (the fit was
    tuned against gpu-allocator's block sizes);
  - perf: a `gatr perf` A/B of `infr bench` pp512, tg128 and the deep cells,
    alternating builds, with the per-op alloc and free cost recorded beside the
    B-GUARD-POOLED figures. Not run yet: low-compute mode is a constraint on
    when.
- **S3: the budget guard and allocation count into heapr hooks.** Delivers
  `Policy::admit` called under the heap lock and the exact live-block count, so
  `check_vram_commit` and `admit_memory_allocation` call heapr instead of
  mirroring it. The number-and-message half stays in infr. Tests: the existing
  `Commit` tests ported; a test that the count equals the adapter's live
  `VkDeviceMemory` after a random script and fails if a free path forgets to
  decrement; a test that a refusal leaves no half-made block.
- **S4: block retention and trim, replacing the `Recycler` churn.** Delivers
  `retain_empty`, `trim()` and reclaimable-bytes reporting; `act_held`,
  `device_local_room` and `kv_stays_in_vram` read heapr's figure. Tests: a unit
  test that an emptied block is kept under `retain_empty` and destroyed by
  `trim` (it fails against free-on-empty); a GPU measurement against
  B-ACT-RECYCLE-MX550-CHURN (opens over the same 11 forwards, activation peak),
  to be taken on the MX550 under `gatr perf`. The `Recycler` shrinks or goes
  only on that evidence.
- **S5: explicit-type requests for the UMA spill and the KV host overflow.**
  Delivers `MemoryTypeSel::Explicit`, and moves `alloc_vram_mapped` onto it, so
  the raw allocations are counted and budgeted like the rest. Tests: a unit test
  that an explicit type is honoured even when a preferred type exists; the
  existing UMA and KV overflow tests unchanged.
- **Later, not scheduled:** crcbl adoption (decision 4); the D3D12 adapter
  (`ID3D12Heap`, placed resources); the Metal adapter (`MTLHeap`, with the
  hazard-tracking and fence design above); per-size slabs; memory-level aliasing
  for crcbl's transient pool; extraction to its own repository. WebGPU is out of
  scope, and a CPU backend is at most pinned host staging.

## Decisions for the owner

1. **proptest or a seeded PRNG.** proptest as a dev-dependency gives shrinking
   for S1's property tests, but a new dependency is the owner's call. The
   alternative is a small hand-rolled seeded PRNG loop with the seed printed on
   failure (the report did not check whether `infr_core` already has a suitable
   randomness helper).
2. **Remove gpu-allocator in S2, or keep it behind a switch for one release.**
   Recommendation: remove it outright. AGENTS.md says no backward-compatibility
   shims before 1.0, and a switch keeps the mirror and its version test alive.
   The differential test in S2 would then need gpu-allocator as a dev-dependency
   only for as long as the test is wanted.
3. **`VkMemoryDedicatedRequirements`.** Deferred: querying it could change which
   allocations are dedicated, which would break the bit-identity and budget
   gates in S2. Decide whether to add it after S2 (crcbl needs it for images
   that require dedicated memory).
4. **crcbl adoption timing.** When crcbl adopts heapr, and whether the entry
   recording the decision to take gpu-allocator is closed now or only at
   extraction.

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
