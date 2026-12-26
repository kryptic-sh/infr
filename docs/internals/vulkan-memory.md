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

## The padded prefill destination

A tiled prefill GEMM writes whole 64-row tiles, so a destination that is not a
row-padded `Internal` (the `hidden` `Input` a fused residual writes, the lm_head
`logits` `Output`) is computed into a padded buffer and copied back
(`with_padded_dst`). That buffer is one per size for the whole forward
(`ScratchPool::take_padded`), and `dense_act_reserve_at` counts the fused
residuals' one.

It was once a fresh buffer per GEMM, all alive until the forward ended. After
the coopmat residual fusion (`1a62b739c`) that was two per layer, about 1.1 GiB
on Qwen3 8B at 1024 rows, missing from the activation reserve, and prefill was
slower under AMD's Windows driver.

Measured 2026-12-26 on the RX 9060 XT, Windows, driver 26.12.1, Qwen3 8B Q4_K_M,
`infr bench` under `gatr perf`, raw t/s. The arms are v0.10.0, `main` at
`25e1b4a2e`, and `25e1b4a2e` plus the shared buffer, the last also with
`memory.retain_mib=512`. Two runs per arm in A B B A order, one at d32768.
llama.cpp's t/s was not measured.

| Cell           | v0.10.0 | `25e1b4a2e` | Shared buffer | Shared, `retain_mib=512` |
| -------------- | ------- | ----------- | ------------- | ------------------------ |
| `pp512@d0`     | 1910.1  | 1823.8      | 1946.0        | 1949.2                   |
| `pp2048@d0`    | 1736.5  | 1721.3      | 1793.8        | 1792.7                   |
| `pp512@d16384` | 864.9   | 849.9       | 865.8         | 866.9                    |
| `pp512@d32768` | 586.1   | 578.0       | 585.3         | 585.9                    |

On the RX 7900 XTX (`Vulkan0`, RADV, Mesa 26.3.3, the same day) the gain is
memory, not speed. The arms are `3f6cf7207` without and with the shared buffer.
In `infr bench -p 2048 -n 0 -r 3` on the same model, `INFR_PROF_VRAM=1` showed
the activations' peak fall from 1322 to 186 MiB and the blocks opened per
forward from 73 to 2. Raw t/s, `infr bench <model> -p P -n 0 -d D --ctx 40960`
under `gatr perf`, two runs per arm in A B B A order (`-r 10` for `pp512@d0` and
the 0.8B, `-r 5` for `pp2048@d0`, `-r 3` at depth; 1-minute load 5.7 falling to
2.1). llama.cpp's t/s was not measured.

| Model, cell               | Without | Shared buffer |
| ------------------------- | ------- | ------------- |
| Qwen3 8B, `pp512@d0`      | 3967.2  | 3974.4        |
| Qwen3 8B, `pp2048@d0`     | 3800.1  | 3811.0        |
| Qwen3 8B, `pp512@d16384`  | 1986.4  | 2012.8        |
| Qwen3 8B, `pp512@d32768`  | 1291.2  | 1294.5        |
| Qwen3.5 0.8B, `pp2048@d0` | 30119.5 | 30150.4       |

Every logit of Qwen3 0.6B Q4_K_M over three prompts (12, 34 and 180 tokens) and
their forced decode is bit-identical between the two arms.

## Retention under RADV

On the RX 7900 XTX (`Vulkan0`, RADV, Mesa 26.3.1), Qwen3-30B-A3B streamed
(`Q4_K_M` under `INFR_VRAM_LIMIT=10g` and `Q8_0`, `pp2048 -u 512` and `tg128` at
`d0`, `16k` and `32k`), `memory.retain_mib=512` together with the since removed
`memory.act_pool_max_mib=512` cut block opens to 5 per 11 prefill forwards for
about 320 MiB more at peak, and every cell stayed within about 1% of the
default. `retain_mib` was not measured alone. Source: `docs/plan/36-heapr.md`,
S4d, at `ea89a7868`.

## Who allocates

infr's Vulkan memory comes from heapr (owner, 2026-12-08; own repository on
crates.io, owner, 2026-12-13), over one lock, except P2P and the UMA probe's
import.

## Shared blocks

The block schedule, the own-block rule and the refit after a refusal are in
[`../kernel-tuning.md`](../kernel-tuning.md), `memory.block_min_mib` /
`block_max_mib`. A pooled buffer that gets a block of its own for being larger
than the type's current block is charged by the guard as `Commit::Own` and freed
when it drops; this is intended, not a bug.

The growing blocks came with `aad0c0d6`. Measured 2026-12-07 for it, still on
gpu-allocator, with `INFR_PROF_VRAM=1 infr bench <gguf> --pg 4096,64 -r 1` on
Qwen3-0.6B and gemma-3-1b-it Q4_K_M: open pool blocks fell from 320 to 8 MiB on
the MX550 (NVIDIA 620.85.02) and from 384 to 12 MiB on the Xe1 (ANV), the
sub-allocated bytes unchanged. What a forward cost when it opened and destroyed
those small blocks each time is in `30acc1136`'s message.

## Releasing blocks under unified memory

`VulkanShared::release_reclaimable` waits for the driver's budget to show the
freed blocks only with a live budget and no `BudgetCeiling::AnvTracked` ceiling,
so an integrated GPU under Mesa ANV's ceiling never waits (its doc comment in
`crates/infr-vulkan/src/memory.rs`). The unified-memory spill
(`uma_spill_target`, not run under `memory.placement = system`) releases when a
buffer fits the device-local heap only with the empty pool blocks counted. On
Windows `thread::sleep` of `RELEASE_POLL` typically sleeps about 15 ms, the
timer's resolution (2026-12-16, on the Windows RX 9060 XT machine; command not
recorded), and no wait that looped was found on AMD Windows. The 2.6 to 3.7 ms
for a whole KV allocation, wait included, is from the RX 7900 XTX (`4b290dd5`;
command and driver not recorded), which never takes this spill path. The cost on
unified memory is open in
[`unified-spill-release-wait`](../backlog/unified-spill-release-wait.md).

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
