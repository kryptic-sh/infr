# Vulkan memory: who allocates, and what was decided

The allocator's types, schedule, retention, fit-to-request, settle wait and
reclaimable estimate are described in the module docs of
`crates/infr-vulkan/src/pool.rs`, `memory.rs` and `vram/reclaim.rs`.

## MemoryPlan

`MemoryPlan` (`crates/infr-vulkan/src/memory_plan.rs`) is resolved once when a
Vulkan device opens from `VkPhysicalDeviceMemoryProperties`, `unified_memory`,
storage `memoryTypeBits`, BDA `memoryTypeBits`, `memory.placement`
(`PlacementSetting`), and `memory.upload` (`UploadSetting`). Every Vulkan
allocation queries the plan for its `(primary_type, fallback_type)` via
`MemoryPlan::placement` or `MemoryPlan::resolve_for` and charges/releases live
bytes against the backing heap (`charge`, `release`, `heap_used`,
`device_local_used`, `counted_used`).

Heaps (`HeapInfo`) are classified once:

- `counted`: `unified_memory || device_local`.
- `is_small_bar_window`: `device_local`, backed by at least one non-AMD
  `DEVICE_LOCAL | HOST_VISIBLE` type, and smaller than the largest device-local
  heap. Staging budget checks (`crates/infr-vulkan/src/staging/pricing.rs`) read
  this directly from `MemoryPlan::heaps()`.
- `is_rebar_heap`: discrete (`!unified_memory`), `device_local`, backed by at
  least one non-AMD `DEVICE_LOCAL | HOST_VISIBLE` type, and at least as large as
  the largest device-local heap.

Per-class placements (`BufferClass`):

- `Weights`: Under `PlacementMode::System` (two-heap UMA with
  `system_staging_type`), uses system memory (`UploadMode::Direct`) with
  device-local fallback. Under `PlacementMode::DeviceLocal`,
  `UploadSetting::Auto` selects `UploadMode::Direct` on `is_rebar_heap`
  (`rebar_type`) with device-local fallback and `UploadMode::Staged` otherwise;
  `UploadSetting::Direct` uses `rebar_type` or any non-AMD
  `DEVICE_LOCAL | HOST_VISIBLE` type (`forced_direct_type`);
  `UploadSetting::Staged` keeps weights unmapped in device-local memory (with
  non-device-local `HOST_VISIBLE | HOST_COHERENT` fallback on UMA).
- `PagerArena`, `Activations`, `KvCache`: Target system memory with device-local
  fallback under `PlacementMode::System`, or device-local memory under
  `PlacementMode::DeviceLocal` (with non-device-local
  `HOST_VISIBLE | HOST_COHERENT` fallback on UMA, and `fallback_type = None` on
  discrete GPUs so `kv.overflow = 0` never silently spills).
- `KvCacheHost`: Resolves to the non-device-local `HOST_VISIBLE | HOST_COHERENT`
  BDA type on discrete GPUs (`None` on UMA). Selected via
  `MemoryPlan::kv_class(spill_to_host)` and resolved in `alloc_kv_host` via
  `resolve_for`, using `MappedUse::Spill` (`MemKind::MappedSpill`,
  `Backing::Vram { spilled: true, .. }`, uncharged to `device_used`).
- `UmaSpill`: Resolves to the non-device-local `HOST_VISIBLE | HOST_COHERENT`
  type on UMA (`None` on discrete GPUs), resolved in `uma_spill_target` via
  `resolve_for` and placed with `MappedUse::Spill`.
- `Staging`, `StagingRing`: Target `system_staging_type` when
  `PlacementMode::System`, when weights use `UploadMode::Staged`, or when
  `Location::CpuToGpu` would otherwise land in `is_small_bar_window`.
- `Readback`, `HostWeights`: Pin `Location::GpuToCpu`
  (`HOST_VISIBLE | HOST_CACHED` when available) in both `DeviceLocal` and
  `System` placement modes.

KV allocation-cost probing (`dedicated_commit` in
`crates/infr-vulkan/src/probes/kv_cost.rs`) also resolves its probe memory type
via `MemoryPlan::resolve_for(BufferClass::KvCache, req.memory_type_bits)`.

## Who allocates

infr's Vulkan memory comes from heapr (owner, 2026-12-08; own repository on
crates.io, owner, 2026-12-13), over one lock, except P2P and the UMA probe's
import.

## Decisions

A retry after a refusal runs outside the pool's lock: an eviction hook inside it
would free into the heap that is allocating. `maxMemoryAllocationSize` caps a
shared block only; a dedicated request over it is passed to the driver, since
paged MoE arenas over 4 GiB load today. The spill, the host KV and the system
ring are counted, not budgeted. `VkMemoryDedicatedRequirements` is not queried
(no hit in the tree). VMA was considered and not taken: its C++ build would
break the cross-target clippy; that build was not read, so the reason is
unverified. Property tests use rngr, not proptest (owner, 2026-12-13). Near the
budget a block is sized to the request (owner, 2026-12-13).
