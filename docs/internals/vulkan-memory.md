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

### Ping-ponging `hidden` across fused residuals: declined

Alternating between two row-padded `hidden` buffers so each fused `Linear+Add`
residual could write directly without `with_padded_dst`'s `copy_buffer` back to
`hidden` was considered and declined (2026-12-30). Because
`ScratchPool::take_padded` already reuses one pooled padded buffer per size
across the forward, a second row-padded `hidden` buffer saves no memory (and
`lm_head` still uses `with_padded_dst` for `Output` logits), while the copies
themselves are negligible.

Measured 2026-12-30 on the RX 7900 XTX (`INFR_DEV=Vulkan0`, RADV, Mesa 26.3.3,
Linux 7.3.11-arch1-2, commit `599b19541`) with
`INFR_PROF_OPS=1 infr bench <model> -p P -n 0 [-u 1024] -r 3 --ctx C` under
`gatr perf` (totals across the 3 counted reps, warmup excluded):

| Model, quant               | Shape            | Copies | `copy_buffer` | Prefill GPU | Share |
| -------------------------- | ---------------- | -----: | ------------: | ----------: | ----: |
| Qwen3-8B Q4_K_M            | `pp512`          |    216 |      568.1 us |    368.9 ms | 0.15% |
| Qwen3-8B Q4_K_M            | `pp1024 -u 1024` |    216 |        1.6 ms |    751.2 ms | 0.21% |
| Qwen3-1.7B Q4_K_M          | `pp512`          |    168 |      449.5 us |     92.3 ms | 0.49% |
| Qwen3-1.7B Q4_K_M          | `pp1024 -u 1024` |    168 |      828.0 us |    168.8 ms | 0.49% |
| Llama-3.2-1B-Instruct Q8_0 | `pp512`          |     96 |      189.2 us |     62.6 ms | 0.30% |
| Llama-3.2-1B-Instruct Q8_0 | `pp1024 -u 1024` |     96 |      361.0 us |    113.0 ms | 0.32% |
| Qwen3-0.6B Q8_0            | `pp1024 -u 1024` |    168 |      273.1 us |     69.6 ms | 0.39% |
| Qwen3-0.6B Q4_K_M          | `pp512`          |      0 |          0 us |     41.3 ms | 0.00% |
| Qwen3-0.6B Q4_K_M          | `pp1024 -u 1024` |    168 |      419.3 us |     71.3 ms | 0.59% |
| Qwen3-0.6B Q4_K_M          | `pp2048 -u 1024` |    336 |      830.2 us |    156.7 ms | 0.53% |

On Qwen3-8B at 1,024 rows (72 copies of 16 MiB per forward, 7.4 us/copy), all 72
copies sum to 0.53 ms out of a 250.4 ms forward (0.21%). Even on the smallest
model (`Qwen3-0.6B Q4_K_M` at `pp1024`), they are 0.14 ms per forward (0.59%),
and at `pp512` split-K runs unfused (`0` copies).

## Retention under RADV

On the RX 7900 XTX (`Vulkan0`, RADV, Mesa 26.3.1), Qwen3-30B-A3B streamed
(`Q4_K_M` under `INFR_VRAM_LIMIT=10g` and `Q8_0`, `pp2048 -u 512` and `tg128` at
`d0`, `16k` and `32k`), `memory.retain_mib=512` together with the since removed
`memory.act_pool_max_mib=512` cut block opens to 5 per 11 prefill forwards for
about 320 MiB more at peak, and every cell stayed within about 1% of the
default. `retain_mib` was not measured alone. Source: the closed `heapr` plan,
S4d, at `ea89a7868`.

## Who allocates

infr's Vulkan memory comes from heapr (owner, 2026-12-08; own repository on
crates.io, owner, 2026-12-13), over one lock, except P2P and the UMA probe's
import.

## Shared blocks

The block schedule, the own-block rule and the refit after a refusal are in
[`../kernel-tuning/device-memory-submit.md`](../kernel-tuning/device-memory-submit.md),
`memory.block_min_mib` / `block_max_mib`. A pooled buffer that gets a block of
its own for being larger than the type's current block is charged by the guard
as `Commit::Own` and freed when it drops; this is intended, not a bug.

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

## The resident weight arena's price

Resident weights go up into blocks of `BDA_BLOCK_MIN` or the tensor's own size,
placed first-fit over every open block
(`crates/infr-vulkan/src/alloc/bda_arena.rs`). A block no later tensor fits in
keeps its tail, so what the arena commits depends on the sizes and their order,
not their sum. On a hybrid such as Qwen3.8-27B, whose recurrent layers each
upload tensors near half a block and more, the tails are a multiple of the
`memory.weight_overhead_bp` share.

A fit therefore prices a load at the larger of that share over the arena floor
and the placement rule replayed over the upload units in the load's order
(`weight_arena_price`, `WeightLoadCost::arena_bytes`; the allocation uses the
same rule). The order is `load_weights`' own, whatever order the file lists its
tensors in: the units are sorted by a key that mirrors the loader
(`seam/upload_order.rs`).

A debug build checks every `load_weights` against that key: each tensor it binds
has a place, and none comes before the one bound ahead of it. That covers the
architectures and the tensors that `infr-llama`'s synthetic models carry. It
does not cover the vectors the loader makes itself, which carry no name, among
them the native EXL3 rotation signs. A second test compares the sorted units
with the load's allocations, bytes and vectors included, for `llama`, `qwen3`
and its embedding model, `qwen35` (recurrent, hybrid, merged tensors and MoE),
`qwen3moe`, the `gemma4` dual-FFN MoE, `diffusion-gemma`, `deepseek2` lite and
`deepseek4`, all without EXL3. The price is never below the floor and its share,
whatever the order.

The price and the load differ in what they hold:

- priced and not allocated: the layers past the model's own (NextN blocks),
  which the main load never uploads and which are the largest of these, a scalar
  scale, the rope table, and the rows of a BERT token-type table past the one
  uploaded;
- allocated and not priced: the vectors the loader makes itself, such as the
  unit weights of weightless norms, and the placeholder a streamed group or a
  paged bank binds;
- priced smaller than allocated: a tensor widened to `f32` by its name (norms,
  biases, the depthwise `ssm_conv1d` and `shortconv.conv` kernels, the Engram
  tensors `engram_gate`, `engram_kv_b`, `engram_lookup_norm`, `engram_pre_gamma`
  and `engram_hc_scale`), a one-element expert scale broadcast to one per
  expert, separate gate and up scales folded into a down scale the file may
  lack, and the PLE conv kernel expanded to its dilated width;
- priced as one unit and uploaded as several: `qwen3next`'s `ssm_in` and
  `ssm_ba`, and a merged `attn_qkv.bias`. A split can move first-fit placement
  either way.

Measured 2026-12-28 on an RX 9060 XT (RADV), Qwen3.8-27B `Q4_K_M` streamed, with
`INFR_PROF_VRAM=1 infr run <model> --ctx N --max-new 1 --temp 0 "hi"` on
`402687803`: the resident blocks held 8114.3 MiB at every context, which the
replayed rule gives to the byte, against 7819.6 MiB for the floor and 2%. The
heap's usage by memory type matched the driver's within 0.6 MiB and no block was
held empty, so the difference was block tails.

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

## Reusing the fusion and arena plan: declined

Every static forward plans its fusions, op scratch and activation arena again,
and with `memory.act_arena` on that costs host time on a short prompt. Keeping a
plan between forwards was considered and declined (2026-12-28).

- A prefill graph bakes its KV length and position, so every turn of a real
  session is a new graph. A cache keyed on everything the plans read would not
  hit there, and a key that left something out would run a stale arena layout,
  which corrupts memory silently.
- A compiled graph does run again, as in a bench repeating a forward, and in
  DiffusionGemma, whose `DenoiseCache` runs one multi-row graph on every denoise
  step, planned again each time. A plan kept on `VkDecodePlan` would serve those
  without a key over the graph. For DiffusionGemma it is not worth it: planning
  is an **estimate** of under 1 ms a step (fusion planning, SSA split, scratch
  collection and arena placement of Qwen3-1.7B in the last table below add up to
  about 0.23 ms, and it has the smaller graph) against a canvas forward of about
  210 ms (256 rows at 1228 t/s, the last recorded `dg-step`; its source is in
  [`diffusion-gemma.md`](../models/diffusion-gemma.md)).

The planning was made cheaper instead:

- each fusion pass looks an op up in the skip set only if it is of the pass's
  own kind;
- compile refuses decode replay for a batched attention without planning;
- the arena's live lower bound is worked out only when asked for.

### What the changes saved

The cards are an RX 7900 XTX and the Raphael integrated GPU, both under RADV,
Mesa 26.3.3, Linux 7.3.10.

Host `kcycles` per forward of `infr bench <model> -p 4 -n 0 -r 300` on the
Raphael, from `perf record --call-graph fp` (release build with frame pointers),
on `2f95b4384` and with the three changes added in that order. It is the second
of two passes, at 1-minute load 4.7 to 11. The columns overlap: `planning` is
every sample under fusion planning, the SSA split, scratch collection and the
arena, so it holds the arena plan and every `plan_fusions` call, those that
compile makes among them.

| Qwen3-1.7B Q4_K_M | `plan_fusions` | compile | arena plan | planning |
| ----------------- | -------------: | ------: | ---------: | -------: |
| `2f95b4384`       |           1162 |     933 |        602 |     2518 |
| skip lookups      |            270 |     272 |        464 |     1243 |
| early refusal     |            203 |     188 |        489 |     1199 |
| lower bound       |            179 |     217 |        353 |     1026 |

| gemma-3-1b Q4_K_M | `plan_fusions` | compile | arena plan | planning |
| ----------------- | -------------: | ------: | ---------: | -------: |
| `2f95b4384`       |           1141 |     794 |        472 |     2170 |
| skip lookups      |            267 |     278 |        373 |     1113 |
| early refusal     |            194 |     218 |        413 |     1079 |
| lower bound       |            210 |     209 |        324 |     1034 |

The skip lookups do not touch the arena plan, yet its column moved by 23% and
21% with them, so a difference under about 30% is not resolved. That covers the
lower bound's own saving in the arena plan (28% and 22%): these figures do not
show it. The drop in `plan_fusions` and compile is far above it.

### Short forwards

Before the changes, short prompts on the RX 7900 XTX stayed behind v0.10.0 after
the byte-range barriers, the cached kernel admissions and the row limit of the
fused norm. `infr bench unsloth/<model>-GGUF:Q4_K_M -p 4 -n 0` under
`gatr perf`, t/s, the mean of a forward and a reversed pass, with the code of
those three before their last review fixes (1-minute load 0.8 to 5.6):

| Model      | v0.10.0 | with the three | of v0.10.0 |
| ---------- | ------- | -------------- | ---------- |
| Qwen3-1.7B | 1143.8  | 1067.4         | 0.933      |
| Qwen3-8B   | 484.7   | 458.6          | 0.946      |

For Qwen3-1.7B, `memory.act_arena=false` closed the gap on a scratch build with
the first two (1146.1 t/s against v0.10.0's 1150.8).

With the planning changes, against `2f95b4384` (`-p 4 -n 0 -r 300`, `gatr perf`,
A B B A, median of the second half of the reps, 2026-12-28):

| Model      | before (t/s) | after (t/s) | 1-minute load |
| ---------- | -----------: | ----------: | ------------- |
| gemma-3-1b |         1228 |        1504 | 0.1 to 0.96   |
| Qwen3-0.6B |         1380 |        1778 | 0.1 to 0.96   |
| Qwen3-1.7B |         1291 |        1312 | 0.8 to 0.94   |

llama.cpp `89a6a470` ran Qwen3-0.6B at 2599 t/s. Qwen3-1.7B's reps were still
getting faster at rep 300 and both builds ended at about 3.0 ms, so the planning
changes show no gain for it once the card is up to speed. Both builds still
recorded the whole forward before the GPU started; the early submit below does
raise its figure.

Host CPU time left per `pp4` forward with the changes, microseconds, from
`perf record -e task-clock --call-graph fp` on the same card (`-r 2000`; other
jobs were running and the load was not recorded, so read the shares; samples
whose stack was lost in the driver are not counted):

| Part                      | Qwen3-0.6B | Qwen3-1.7B | gemma-3-1b |
| ------------------------- | ---------: | ---------: | ---------: |
| recording the ops         |        423 |        334 |        268 |
| arena placement           |        119 |         88 |         53 |
| `execute_static`, other   |        112 |         85 |         52 |
| bench rep outside forward |        110 |         95 |         57 |
| scratch collection        |        100 |         70 |         47 |
| graph build               |         71 |         55 |         29 |
| submit and fence wait     |         69 |         50 |         15 |
| fusion planning           |         58 |         43 |         37 |
| uploads and allocations   |         44 |         32 |         12 |
| compile                   |         36 |         28 |         21 |
| SSA split                 |         35 |         27 |         18 |
| arena buffer and views    |         25 |         20 |         14 |
| rope position readback    |         11 |         10 |          9 |

These are host times. A forward left as one submit keeps the GPU waiting through
all of them up to the submit, so on a short prompt that wait is a cost of its
own beside the host time; the early submit below shortens it.

### The early submit of a resident forward

A resident forward submits its open segment once it holds
`submit.early_dispatches` dispatches ([`dispatch.md`](dispatch.md)). On the RX
7900 XTX under RADV (Mesa 26.3.3, Linux 7.3.10), the parameter at `0` against
its default of `64`, one binary, 2026-12-28:
`infr bench unsloth/<model>-GGUF:Q4_K_M --ctx 40960` under `gatr perf`, A B B A,
each figure the median of the second half of a run's reps and then the mean of
the two runs of an arm, t/s. A cell had 400 reps, `pp512@d0` 40, `pp512` at
depth 20 and `tg64` 10; the 1-minute load before each set's first cell was
below 1.

| Cell         | Qwen3-0.6B off | Qwen3-0.6B on | Qwen3-1.7B off | Qwen3-1.7B on |
| ------------ | -------------: | ------------: | -------------: | ------------: |
| `pp2@d0`     |          834.4 |        1401.2 |          737.4 |         867.8 |
| `pp4@d0`     |         1781.5 |        2670.9 |         1338.5 |        1469.0 |
| `pp8@d0`     |         3574.2 |        4623.1 |         2319.3 |        2527.2 |
| `pp512@d0`   |        39298.2 |       40551.5 |        16205.9 |       16352.5 |
| `tg64@d0`    |          811.9 |         808.9 |          465.0 |         464.7 |
| `pp4@d16k`   |          800.5 |         838.5 |          605.5 |         627.4 |
| `pp4@d32k`   |          520.0 |         534.4 |          450.9 |         460.3 |
| `pp512@d16k` |         8782.4 |        8727.8 |         6574.5 |        6654.6 |
| `pp512@d32k` |         4587.1 |        4601.3 |         3975.7 |        3980.2 |

`tg64` is a replayed decode, which takes no early submit. The two runs of an arm
agreed within 3% except `pp2@d0` with the parameter off (756 and 913 for
Qwen3-0.6B, 790 and 685 for Qwen3-1.7B). The table has three small losses:
`pp512@d16k` -0.6% and `tg64` -0.4% on Qwen3-0.6B, and `tg64` -0.1% on
Qwen3-1.7B.

The reps of that table run back to back. With 30 ms of idle before each
(`--rep-pause-ms 30`, 200 reps, load up to 1.36 during the set) the gain is 3 to
4% in every cell:

| Cell     | Qwen3-0.6B off | Qwen3-0.6B on | Qwen3-1.7B off | Qwen3-1.7B on |
| -------- | -------------: | ------------: | -------------: | ------------: |
| `pp2@d0` |          703.0 |         726.2 |          517.5 |         539.6 |
| `pp4@d0` |         1297.7 |        1340.5 |          931.6 |         968.5 |
| `pp8@d0` |         2208.6 |        2270.6 |         1485.6 |        1535.3 |

So most of the back-to-back gain is more than the overlap itself. The inference,
not measured here, is that the card clocks down while it waits between forwards,
and waits less with the early submit.

Against llama.cpp `89a6a470` (Release Vulkan build) on the same card at depth,
2026-12-28,
`llama-bench -m <file> -ngl 999 -dev Vulkan0 -fa auto -p 512 -n 0 -d 16384,32768 -r 5`
for both models under one `gatr perf`, t/s as the mean of the last four reps.
The 1-minute load was 11 to 17 during it, decaying from builds that had just
ended. The ratio is the parameter's default over llama.cpp:

| Cell         | Qwen3-0.6B llama.cpp | infr/llama | Qwen3-1.7B llama.cpp | infr/llama |
| ------------ | -------------------: | ---------: | -------------------: | ---------: |
| `pp512@d16k` |               4589.3 |       1.90 |               3814.1 |       1.74 |
| `pp512@d32k` |               2676.9 |       1.72 |               2375.0 |       1.68 |

infr ran without the pause at depth that `infr compare` gives, so these ratios
flatter infr.

A further set, `Q4_K_M` at depth 0, A B B A under `gatr perf`, t/s with the
parameter at `0` and at `64` (the 1-minute load was 1.4 to 4.1 for Qwen3-8B and
SmolLM3-3B):

| Card    | Model      | `pp4` off | `pp4` on | `tg64` off | `tg64` on |
| ------- | ---------- | --------: | -------: | ---------: | --------: |
| XTX     | gemma-3-1b |   1537.98 |  1697.76 |     460.44 |    460.93 |
| XTX     | Qwen3-8B   |    468.22 |   494.05 |     149.41 |    149.36 |
| XTX     | SmolLM3-3B |    879.06 |   991.66 |     209.36 |    233.24 |
| Raphael | Qwen3-0.6B |    261.15 |   261.18 |      79.11 |     79.16 |

SmolLM3's decode is not replayed, so it takes the early submit. On the Raphael
integrated GPU the parameter is neutral (`pp512` 640.90 off, 641.63 on).

On the RX 9060 XT under AMD's Windows driver 26.12.1, `544593e7f`, `Q4_K_M`,
2026-12-28: `infr bench <model> -p 4 -n 0` (`-p 0 -n 64`,
`-p 512 -n 0 -d 16384`) `--json` with `INFR_TUNE=submit.early_dispatches=0` or
`=64`, under `gatr perf`, one warm-up run left out, then A B B A twice. Each
figure is the mean of the second half of a run's reps (of all three at depth),
then of an arm's four runs, t/s:

| Cell         | Model      | Reps |     Off |      On | On/off |
| ------------ | ---------- | ---: | ------: | ------: | -----: |
| `pp4@d0`     | Qwen3-0.6B |  200 | 1122.11 | 1228.17 |  1.095 |
| `pp4@d0`     | Qwen3-8B   |  100 |  232.55 |  238.74 |  1.027 |
| `tg64@d0`    | Qwen3-0.6B |   20 |  450.30 |  452.40 |  1.005 |
| `tg64@d0`    | Qwen3-8B   |   10 |   62.06 |   62.08 |  1.000 |
| `pp512@d16k` | Qwen3-8B   |    3 |  867.06 |  867.03 |  1.000 |

At `pp4@d0` every run with it on was faster than every run with it off.

One cut is taken, not the paged forwards' doubling cadence: on a prototype (not
re-measured here) the cadence gave Qwen3-8B nothing, its third cut filling the
two-segment window and blocking the host.
