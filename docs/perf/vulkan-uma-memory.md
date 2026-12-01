# Vulkan memory placement and upload mode: what the GPU reads, and how fast

Plan 25 ([25-memory-paths.md](../plan/25-memory-paths.md)) makes where a buffer
lives (placement: `device_local` or `system`) and how its bytes get there
(upload mode: `direct` or `staged`) two tuning parameters, chosen per device and
driver from measurement. This page is that measurement (S0) for the AMD Windows
driver and RADV. The question it answers first: **on an integrated GPU, can
kernels read weights from system memory as fast as from today's device-local
buffers?**

**No, not under the AMD Windows driver on the Raphael iGPU.** The int8 decode
GEMV, which a model's decode takes there, is 2.0 to 3.4 times slower reading
host-visible system memory than device-local memory (600 µs against 195 µs on a
4096×4096 Q4_K weight), and 1.6 to 2.1 times slower reading an imported file
mapping. The plain read is 23 to 35 GB/s against 62.6 GB/s. `device_local` stays
the default there. Under RADV on the same iGPU model, system memory reads as
fast as device-local (54 GB/s, inside the 49 to 54 of the three device-local
arms) and every allocated-`system` GEMV is within about 1% ("Raphael iGPU, RADV"
below). There `system` loses nothing in speed. What it gains, and what limits
it, is in that section.

## The probe

`crates/infr-vulkan/src/uma_probe.rs`, an ignored in-crate test (it needs
private allocation paths and a test-only enable of
`VK_EXT_external_memory_host`; production builds do not enable it):

```
INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib uma_probe -- --ignored --nocapture
```

One set of bytes (random, with every Q4_K and Q6_K block's scales set so any
block-aligned slice is a valid weight of either format) is placed in every arm,
named `placement/upload`:

| Arm                         | Memory                                                                               | Filled by                                                                       |
| --------------------------- | ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------- |
| `device_local/staged_today` | a `Weights` buffer; the staging ring where gpu-allocator puts `CpuToGpu` (today)     | the load path: `upload_staged_ring`, block by block, drained at the scope's end |
| `device_local/staged`       | the same buffer kind; the ring's slots in system memory (host-visible, not DL)       | the same path, with the ring swapped                                            |
| `device_local/direct`       | the device-local host-visible type, mapped                                           | the CPU's `copy_to_mapped`, block by block                                      |
| `system/uncached`           | host-visible, not device-local, not `HOST_CACHED`                                    | `copy_to_mapped`                                                                |
| `system/cached`             | host-visible + `HOST_CACHED`, not device-local                                       | `copy_to_mapped`                                                                |
| `system/import_anon_t<N>`   | an aligned heap allocation imported (`HOST_ALLOCATION`) into type N, each importable | memcpy, then import                                                             |
| `system/import_file`        | a file mapping of the same bytes, imported                                           | nothing: map and import                                                         |

The blocks are one Qwen3-8B Q4_K_M layer's tensors in load order, repeated. Per
arm it reports the memory type, flags and heap; the fill time; the read
bandwidth of `bw_check.comp` (a linear read folded into a position-dependent
integer checksum per thread, checked against the host's on every run, so a block
read from the wrong offset fails); and the decode GEMV's time on 4096×4096 Q4_K,
the FFN up 4096→12288 Q4_K and the FFN down 12288→4096 Q6_K, both the f32
dequant GEMV (`linear_native_routed_at`) and, where the device has the int8 dot,
`quant_q8` + `linear_mmv_mrow_at`. Each GEMV submit rotates through every slice
of the arm (at least the arm's size per submit), so the weights come from
memory, not a cache. Each arm's GEMV output on its first and last slice is
compared bit for bit with the first arm's; the first arm is that reference, its
own reads checked by the checksum. Five timed rounds after a warm-up round
interleave the arms, starting one arm later each round. A read or GEMV figure
below is the median of the five rounds; a fill figure is the median of all six
fills of the arm (its creation and the five rounds' refills), and an import arm
is filled once. The spread is (max − min) / median over the same samples.

## Raphael iGPU, AMD Windows driver

Vulkan1, AMD Radeon(TM) Graphics (RDNA2, 2 CUs), driver 25.10.42, 512 MiB per
arm, under `agent-lock perf` (no other agent job ran; the CPU was about 4% busy
when read before the runs; the desktop is on the other GPU).

Memory (the probe's listing; types 4 to 7 carry the AMD-only device-coherent
bits and are never used, and types 8 to 15 repeat 0 to 7):

| Type | Flags                                           | Heap                         |
| ---- | ----------------------------------------------- | ---------------------------- |
| 0    | `DEVICE_LOCAL`                                  | 0: 31.56 GiB, `DEVICE_LOCAL` |
| 1    | `HOST_VISIBLE \| HOST_COHERENT`                 | 1: 15.78 GiB                 |
| 2    | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` | 2: 256 MiB, `DEVICE_LOCAL`   |
| 3    | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED`  | 1: 15.78 GiB                 |

gpu-allocator puts weights (`GpuOnly`) in type 0 and the staging ring
(`CpuToGpu`) in type 2, the 256 MiB heap.

| Arm                         | Type, heap  | Fill GB/s | Read GB/s (spread) | int8 GEMV µs: 4096², up, down | f32 GEMV µs: 4096², up, down | Integrity |
| --------------------------- | ----------- | --------: | -----------------: | ----------------------------- | ---------------------------- | --------- |
| `device_local/staged_today` | 0 (ring 2)  |     10.77 |          62.6 (0%) | 195.3, 575.5, 1430.9          | 1123.5, 3379.1, 3320.7       | ok        |
| `device_local/staged`       | 0 (ring 1)  |      9.52 |          62.6 (0%) | 197.6, 577.1, 1421.8          | 1124.1, 3377.6, 3349.6       | ok        |
| `device_local/direct`       | 2, heap 2   |     26.12 |         52.8 (15%) | 194.8, 569.5, 1419.9          | 1123.7, 3374.2, 3328.2       | ok        |
| `system/uncached`           | 1, heap 1   |     31.01 |          23.6 (6%) | 603.4, 1864.7, 2821.3         | 1668.8, 5058.6, 5809.4       | ok        |
| `system/cached`             | 3, heap 1   |     30.58 |          23.0 (5%) | 600.4, 1846.0, 2789.7         | 1475.1, 5053.0, 5787.2       | ok        |
| `system/import_anon_t1`     | 1, heap 1   |    8.16 ¹ |          27.0 (4%) | 643.7, 1962.6, 3283.5         | 1756.6, 5305.0, 6339.2       | ok        |
| `system/import_anon_t3`     | 3, heap 1   |    8.13 ¹ |          27.7 (7%) | 658.0, 1945.5, 3211.7         | 1758.6, 5271.3, 6437.8       | ok        |
| `system/import_file`        | 1, heap 1 ² |    1.93 ³ |          35.2 (3%) | 400.4, 1196.7, 2277.0         | 2441.5, 7406.7, 5554.7       | ok        |

¹ allocation and memcpy 49 ms, import 17 ms, for 512 MiB. ² a copy-on-write
mapping; a read-only one was refused (below). ³ map and import, 279 ms, no copy.

The GEMV spreads were at most 6% on the device-local arms and up to 16% on the
system arms. `device_local/direct` is capped at 64 MiB: three quarters of its
256 MiB heap less the staging ring the `staged_today` arm opens on the same
heap. Its GEMVs cycle through fewer slices (1 to 7) for that reason.

What this says for the iGPU under this driver:

- **Placement:** `device_local` wins every GEMV by 1.6 to 3.4 times on the int8
  path and 1.3 to 2.2 times on the f32 path. The int8 GEMV reads at 48 GB/s from
  device-local memory, close to the 62.6 GB/s read ceiling, so it is bound by
  memory, and system memory gives it 15 GB/s. Cached and uncached system memory
  read the same. The imported file mapping reads faster than allocated system
  memory (35 against 23 GB/s) but still at half the device-local int8 speed.
- **Today's UMA spill reads at the system rate.** `probe_uma_overflow_type`
  places a buffer that does not fit the device-local heap in the first
  host-visible coherent type off that heap: type 1 here, `system/uncached`. Its
  doc reasoned that the spill costs nothing on an APU from RADV's placement
  evidence (the device-local heap is itself GTT, by `mem_info_gtt_used`), not
  from a read-bandwidth measurement. Under RADV that holds (below), but under
  this driver a spilled weight decodes 2.0 to 3.2 times slower. On this box the
  device-local heap is 31.56 GiB, so only a very large model spills.
- **Upload mode:** `direct` into the 256 MiB window fills at 26 GB/s against
  10.8 (ring in the window) and 9.5 (ring in system memory), and reads the same
  afterwards, but the window is 256 MiB (a 243 MiB budget, as `vulkaninfo`
  reported it on the day of the runs), which today's staging ring and every
  `Staging` buffer share. Allocating past a heap's size is out of spec
  (VUID-vkAllocateMemory-pAllocateInfo-01713), so a production `direct` path
  checks the allocation against the heap's size and budget before allocating and
  takes `staged` when it does not fit; a refusal from the driver is not a signal
  to rely on.
- **Integrity:** every checksum (5 of 5 per arm) and every GEMV comparison
  matched, including the staging ring in type 2. The one-shot `Backend::upload`
  round trip of B-IGPU-STAGED-UPLOAD-CORRUPT (40 MiB, 20 times) came back right
  20 of 20 in this run, in line with that entry's note that some allocation
  orders pass; the probe did not reproduce it.

## RX 7900 XTX, AMD Windows driver

Vulkan0, driver 25.10.36, 1 GiB per arm, same conditions. This card drives the
desktop, which shows in the read spreads (up to 49%); the GEMV spreads stayed
within 8% except one f32 row (15%).

**Resizable BAR is on.** Type 2 (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT`)
sits on heap 1, the 23.98 GiB VRAM heap itself; there is no separate 256 MiB
heap. The rule the probe prints, and the one plan 25's `MemoryPlan` would read
when the device opens (from `vkGetPhysicalDeviceMemoryProperties`, as
`VulkanBackend::new_with` already reads it for `probe_uma_overflow_type`): a
device-local host-visible type whose heap is as large as the largest
device-local heap means the CPU can write all of VRAM. Because of it,
gpu-allocator's `CpuToGpu` already puts today's staging ring in VRAM, so today's
load is host → VRAM ring → VRAM arena. The no-Resizable-BAR path cannot be
measured here except as the forced `device_local/staged` arm (ring in system
memory); turning Resizable BAR off in the firmware is the owner's call.

| Arm                         | Type, heap | Fill GB/s | Read GB/s (spread) | int8 GEMV µs: 4096², up, down | f32 GEMV µs: 4096², up, down |
| --------------------------- | ---------- | --------: | -----------------: | ----------------------------- | ---------------------------- |
| `device_local/staged_today` | 0 (ring 2) |     16.97 |        529.5 (49%) | 17.8, 41.3, 59.5              | 47.0, 115.3, 118.3           |
| `device_local/staged`       | 0 (ring 1) |     17.72 |        757.1 (28%) | 16.5, 39.3, 56.3              | 22.1, 59.2, 86.2             |
| `device_local/direct`       | 2, heap 1  |     22.02 |         686.4 (3%) | 17.1, 40.5, 58.1              | 45.6, 102.4, 106.0           |
| `system/uncached`           | 1, heap 0  |     31.50 |          28.5 (0%) | 344.7, 1017.0, 1595.5         | 346.7, 1042.8, 1530.8        |
| `system/cached`             | 3, heap 0  |     30.25 |          28.5 (0%) | 341.6, 1016.4, 1575.8         | 348.6, 1039.1, 1523.6        |
| `system/import_anon_t1`     | 1, heap 0  |      8.44 |          28.5 (2%) | 343.6, 1028.2, 1580.7         | 348.7, 1047.0, 1520.2        |
| `system/import_anon_t3`     | 3, heap 0  |      8.17 |          28.6 (1%) | 345.7, 1021.3, 1576.8         | 347.9, 1048.9, 1535.6        |
| `system/import_file`        | 1, heap 0  |      2.03 |          28.4 (2%) | 345.5, 1022.6, 1588.0         | 347.7, 1040.8, 1524.2        |

Every arm's checksums (5 of 5) and GEMV comparisons matched; the one-shot round
trip came back right 20 of 20.

- **Upload mode:** `direct` (a CPU write through the BAR) fills at 22 GB/s
  against 17.0 to 17.7 for either staged ring, a 24% to 30% faster load, and the
  data then reads at device speed: the int8 GEMV, which decode takes on this
  card, is within 8% across the three device-local arms, inside its spread.
- **The f32 GEMV is 1.2 to 2.1 times as fast on the `device_local/staged` arm's
  buffer** as on the other two device-local arms, on the same kernel, with
  bit-identical output, in every round. Allocating an extra 1 GiB of weights
  first (to move which arena block each arm gets) changed nothing, so it is not
  allocation order. Not explained; it does not touch the int8 path decode takes
  here (B-UMA-PROBE-LEFT).
- **System memory over PCIe** reads at 28.5 GB/s, as expected for a discrete
  card; `system` is not a placement for a discrete GPU's weights (plan 25 keeps
  it to integrated GPUs; the KV overflow and host tier use it knowingly).

## Raphael iGPU, RADV

The Ryzen 5 7600's iGPU under RADV (Mesa 25.3.5, Arch Linux), as Vulkan1.
`INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib uma_probe -- --ignored --nocapture`
was run at `93f4ce23` on an idle card, 512 MiB per arm, and the figures are
medians over 5 timed rounds after one warm-up.

The memory types differ from the AMD Windows driver's in one way that matters.
The device-local host-visible type covers the whole 10.49 GiB device-local heap,
where the Windows driver has a 256 MiB window. gpu-allocator puts weights in
type 0 and the staging ring (`CpuToGpu`) in type 3.

| Type | Flags                                                          | Heap                         |
| ---- | -------------------------------------------------------------- | ---------------------------- |
| 0, 1 | `DEVICE_LOCAL`                                                 | 1: 10.49 GiB, `DEVICE_LOCAL` |
| 2    | `HOST_VISIBLE \| HOST_COHERENT`                                | 0: 5.24 GiB                  |
| 3, 4 | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`                | 1: 10.49 GiB, `DEVICE_LOCAL` |
| 5, 6 | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED`                 | 0: 5.24 GiB                  |
| 7–10 | the AMD device-coherent / uncached variants of the types above | as above                     |

The first arm's checksum read is 54 to 57 GB/s at 64 to 4096 workgroups.

| Arm                         | Type, heap | Fill GB/s | Read GB/s (spread) | int8 GEMV µs: 4096², up, down | f32 GEMV µs: 4096², up, down | Integrity |
| --------------------------- | ---------- | --------: | -----------------: | ----------------------------- | ---------------------------- | --------- |
| `device_local/staged_today` | 0 (ring 3) |     13.05 |          49.0 (4%) | 364.0, 968.1, 1622.7          | 1760.1, 5261.1, 5526.4       | ok        |
| `device_local/staged`       | 0 (ring 2) |     13.23 |          50.9 (4%) | 370.0, 970.9, 1609.4          | 1767.7, 5227.5, 5534.5       | ok        |
| `device_local/direct`       | 3, heap 1  |     19.65 |          53.7 (2%) | 368.9, 978.9, 1604.1          | 1774.5, 5237.9, 5522.1       | ok        |
| `system/uncached`           | 2, heap 0  |     28.24 |          54.3 (3%) | 363.1, 962.0, 1603.3          | 1755.3, 5239.6, 5518.9       | ok        |
| `system/cached`             | 5, heap 0  |     19.67 |          54.0 (3%) | 366.8, 968.4, 1614.1          | 1768.4, 5243.5, 5526.8       | ok        |
| `system/import_anon_t5`     | 5, heap 0  |   11.20 ¹ |          50.8 (4%) | 399.1, 1101.3, 1734.2         | 1825.6, 5403.0, 5746.8       | ok        |

¹ One fill: allocation and memcpy took 45 ms, the import 3.3 ms.

Integrity:

- Every arm's checksum read matched, 5 of 5.
- Every GEMV was bit-identical to `device_local/staged_today`.
- The one-shot 40 MiB upload round trip came back right 20 of 20
  (B-IGPU-STAGED-UPLOAD-CORRUPT).

`system/import_file` was skipped. Importing the read-only file map and the
copy-on-write map failed with "allocate_memory(import, type 5): An unknown error
has occurred", and the foreign-pointer import failed with
`ERROR_INVALID_EXTERNAL_HANDLE`.

**Under RADV, placing weights in system memory costs the iGPU nothing.**
`system/uncached` and `system/cached` read at 54 GB/s, within the spread of the
device-local arms (49 to 54). Every GEMV is within about 1% of the device-local
reference. The imported allocation is the exception: it is 3 to 4% slower on the
f32 GEMVs and 7 to 14% slower on the int8 ones.

That is unlike the AMD Windows driver on the same iGPU model, a separate
machine. There, system memory read at 23 to 35 GB/s against 62.6 device-local,
and the int8 GEMVs were 1.6 to 3.4 times slower. RADV's device-local reads (49
to 54 GB/s) are themselves below the Windows driver's 62.6.

So under RADV plan 25 S4's `system` placement costs no speed, and it fills
faster (28.2 GB/s against 13.1 through today's ring). It has two limits on this
box:

- **Size.** The system heap is heap 0, 5.24 GiB, half the device-local heap, so
  a `system` default caps the weights it can hold. The heap sizes follow the RAM
  and the carveout; `docs/igpu.md`'s table came from another configuration.
- **No zero copy.** Importing a file mapping, which plan 25 S5's zero-copy load
  needs, is refused under RADV, both read-only and copy-on-write. Only an
  anonymous allocation imports, and that is 3 to 14% slower.

So `system` could be RADV's default for weights that fit heap 0, with
`device_local` past it. Under the AMD Windows driver it stays off. Only this one
RADV iGPU was measured.

## RX 9060 XT, RADV

The RX 9060 XT (RDNA4, 16 GB) under RADV (Mesa 25.3.5), as Vulkan0. It ran the
same command with `INFR_DEV=Vulkan0`, at 1024 MiB per arm. **Resizable BAR is
on.** The device-local host-visible type covers the whole 15.92 GiB heap, as the
probe reports. Types are laid out as on the Raphael above, with heap 1 at 15.92
GiB `DEVICE_LOCAL` and heap 0 at 15.23 GiB. The first arm's checksum read is 271
to 280 GB/s.

| Arm                         | Type, heap | Fill GB/s | Read GB/s (spread) | int8 GEMV µs: 4096², up, down | f32 GEMV µs: 4096², up, down | Integrity |
| --------------------------- | ---------- | --------: | -----------------: | ----------------------------- | ---------------------------- | --------- |
| `device_local/staged_today` | 0 (ring 3) |   13.46 ² |         249.7 (5%) | 40.9, 112.8, 163.9            | 42.6, 115.1, 270.0           | ok        |
| `device_local/staged`       | 0 (ring 2) |      3.59 |        186.5 (29%) | 40.5, 111.1, 162.1            | 41.5, 113.8, 248.3           | ok        |
| `device_local/direct`       | 3, heap 1  |     30.40 |        263.6 (10%) | 39.6, 110.7, 163.2            | 43.3, 117.3, 264.4           | ok        |
| `system/uncached`           | 2, heap 0  |     27.56 |          51.9 (0%) | 189.0, 542.2, 801.3           | 189.3, 541.6, 811.3          | ok        |
| `system/cached`             | 5, heap 0  |     19.52 |          51.5 (1%) | 187.6, 540.8, 804.2           | 189.3, 541.0, 802.0          | ok        |
| `system/import_anon_t5`     | 5, heap 0  |   11.30 ³ |          51.0 (3%) | 183.2, 538.7, 803.0           | 190.4, 539.4, 809.4          | ok        |

² The six fills spread 88%; the other fill spreads here are 23 to 56%, and on
the Raphael 11 to 38%, so the fill rates rank the arms only roughly. ³ One fill:
allocation and memcpy took 88 ms, the import 6.7 ms.

Integrity is as on the Raphael: every checksum matched, every GEMV was
bit-identical, and the 40 MiB round trip came back right 20 of 20.
`system/import_file` was skipped for the same reasons.

**On a discrete card, system memory is read over PCIe.** It reads at about 52
GB/s against about 250 GB/s device-local, so the GEMVs are 3.0 to 4.9 times
slower (3.0 on the f32 down projection, 4.4 to 4.9 elsewhere). That matches the
RX 7900 XTX above (28.5 against 530 to 760 GB/s) and is not a placement to
choose for weights. Two notes for the upload path:

- Filling the device-local host-visible type directly through the Resizable BAR
  window (`device_local/direct`, 30.4 GB/s) is the fastest fill measured, level
  with `system/uncached` (27.6) within the spread. Today's staging ring manages
  13.5 GB/s.
- A ring moved to system memory (`device_local/staged`) drops to 3.6 GB/s.

## What each arm needs to be a selectable path

| Value                | Allocation                                                                                                                                                                                                  | Limits and refusals measured                                                                                                                                                                                                                                                                                                                            | Fallback                                                      |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `staged`             | the device-local buffer as today; the ring's slots pinned to a system-memory type                                                                                                                           | none here; the ring's slot size is `RING_SLOT_BYTES`                                                                                                                                                                                                                                                                                                    | none needed                                                   |
| `direct`             | a device-local host-visible type, mapped; the CPU writes it                                                                                                                                                 | Resizable BAR: all of VRAM. Without it, and on the Raphael iGPU under the AMD Windows driver: a 256 MiB heap (under RADV the whole device-local heap), shared today with the staging ring and every `Staging` buffer. Never allocated past the heap's size (out of spec); checked against the heap's size and budget first                              | `staged`, per allocation, when the check says it does not fit |
| `system` (allocated) | a host-visible type off the device-local heap, mapped                                                                                                                                                       | AMD Windows driver: heap 1, 15.78 GiB on this iGPU, half the device-local heap. RADV: heap 0, 5.24 GiB, half its 10.49 GiB device-local heap                                                                                                                                                                                                            | `device_local`                                                |
| `system` (import)    | `VK_EXT_external_memory_host`; pointer and size aligned to `minImportedHostPointerAlignment` (4096 on every device measured); importable types 1 and 3 under the AMD Windows driver, type 5 only under RADV | a read-only file mapping (`Mmap::map`, what `infr-gguf` uses) is refused with `ERROR_INVALID_EXTERNAL_HANDLE` for both `HOST_ALLOCATION` and `HOST_MAPPED_FOREIGN_MEMORY`; a copy-on-write mapping (`map_copy`) imports under the AMD Windows driver, at 0.5 s per GiB; under RADV it is refused too (`allocate_memory(import, type 5)`: unknown error) | allocated `system` plus a memcpy                              |

## Paging and budgets, per arm

Plan 25 requires every mode to keep the MoE pager, dense streaming, layer-major
prefill, the host tier and the KV overflow working, and charged to the heap the
budgets read.

- `device_local/staged_today` and `staged`: a ring slot is reused only after its
  own fence (`upload_staged_ring` waits on it), whichever memory the slot is in.
  The pager's streaming rings are `BufferUsage::Staging` buffers, so today they
  land where `CpuToGpu` resolves too: the 256 MiB window on this iGPU under the
  AMD Windows driver (the whole device-local heap under RADV), VRAM on the XTX.
  The rings are host-visible staging and are not charged by the budget guard;
  the weights are charged to `device_used` (the device-local heap).
- `device_local/direct`: a `direct` slot is still a slot the GPU may be reading,
  so the pager's rule (a ring half is reused after the earlier segment's fence)
  is unchanged. The probe allocates it through `alloc_vram_mapped` without a
  charge (as a spill); a production `direct` allocation must be charged to the
  device-local heap it lands in, which on a card without Resizable BAR is the
  small window, not VRAM.
- `system/*`: on an integrated GPU the budget (`vram_info`) already counts every
  heap, so the fit sees the system heap (heap 1 under the AMD Windows driver,
  heap 0 under RADV); the pager and dense streaming have nothing to move and
  should turn themselves off, as plan 25 says. The imported arms are charged to
  nothing today (`Backing::External` is outside the accounting); an import
  placement has to charge the heap of its memory type, or none, by a rule S2
  decides.

## Owed

- **Other RADV integrated GPUs.** RADV on the Raphael was measured (above):
  there `system` ties device-local. That is one iGPU, so a RADV row for plan 25
  S4 rests on it alone.
- Intel and NVIDIA integrated GPUs; a discrete card without Resizable BAR.
- Whether importing a copy-on-write mapping pins private copies of its pages
  (doubling the model's memory) was not measured.
