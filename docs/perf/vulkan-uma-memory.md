# Vulkan memory placement and upload mode: what the GPU reads, and how fast

Plan 25 ([vulkan-memory.md](../internals/vulkan-memory.md)) makes where a buffer
lives (placement: `device_local` or `system`) and how its bytes get there
(upload mode: `direct` or `staged`) two tuning parameters, chosen per device and
driver from measurement. This page is that measurement (S0) for the AMD Windows
driver, RADV, Mesa ANV (Intel) and the NVIDIA proprietary driver. The question
it answers first: **on an integrated GPU, can kernels read weights from system
memory as fast as from today's device-local buffers?**

**No, not under the AMD Windows driver on the Raphael iGPU.** The int8 decode
GEMV, which a model's decode takes there, is 2.0 to 3.4 times slower reading
host-visible system memory than device-local memory (600 µs against 195 µs on a
4096×4096 Q4_K weight), and 1.6 to 2.1 times slower reading an imported file
mapping. The plain read is 23 to 35 GB/s against 62.6 GB/s. `device_local` stays
the default there. Under RADV on the same iGPU model, system memory reads as
fast as device-local (54 GB/s, inside the 49 to 54 of the three device-local
arms) and every allocated-`system` GEMV is within about 1% ("Raphael iGPU, RADV"
below). There `system` loses nothing in speed. What it gains, and what limits
it, is in that section. On the Intel Xe1 under ANV every memory type is on one
device-local heap, so there is no placement to choose, and a read-only file
mapping must never be imported there (the device is lost); on the MX550 system
memory is read over PCIe at 6.1 GB/s and the int8 GEMVs are 15 to 17 times
slower ("Intel Xe1 iGPU, Mesa ANV" and "NVIDIA MX550, proprietary driver"
below).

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
| `device_local/staged_today` | a `Weights` buffer; the staging ring where the pool puts `CpuToGpu` (today)          | the load path: `upload_staged_ring`, block by block, drained at the scope's end |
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

Known issue:
[Staged uploads land wrong under AMD Windows on one Raphael iGPU](../known-issues.md#staged-uploads-land-wrong-under-amd-windows-on-one-raphael-igpu).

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

When probed, gpu-allocator put weights (`GpuOnly`) in type 0 and the staging
ring (`CpuToGpu`) in type 2, the 256 MiB heap; heapr, which has placed the pool
since heapr took over, keeps that choice.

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
  round trip of
  [`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md) (40
  MiB, 20 times) came back right 20 of 20 in this run, in line with that entry's
  note that some allocation orders pass; the probe did not reproduce it.

**Recorded 2026-12-01 (`ea994aad`; the plan 25 S1 clause 2026-12-02,
`138ae757`), under gpu-allocator, before the heapr pool, for
[`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md):** the
causes ruled out for the wrong 40 MiB `Backend::upload` round trips on this
iGPU.

- **Ruled out:** non-coherent memory (every host-visible type here is coherent),
  a missing host barrier (adding one at the end of `one_shot` changed nothing;
  plan 25 S1 now ends every waited command buffer with one, which does not touch
  the upload side this corrupts), timing between allocation and upload, the
  pipeline cache, and any kernel. Some allocation and free orders pass 30 of 30;
  the sequence that triggers it was not pinned down.

**Recorded 2026-12-22 on infr-windows-9060xt** (Ryzen 5 7600 Raphael, a 512 MiB
carve-out, and the RX 9060 XT; AMD Windows driver 26.11.2), for the move to
heapr re-check of
[`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md): a 40
MiB `Backend::upload` then download, every byte compared, one backend, no
compute, the destination allocated once and per iteration, 40 iterations each, 2
runs.

| Build                     | Raphael bad | RX 9060 XT bad |
| ------------------------- | ----------: | -------------: |
| `dfcfbf9d` (before heapr) |    0 of 160 |       0 of 160 |
| `3bdc1019`                |    0 of 160 |       0 of 160 |

It does not clear the bug. This Raphael has no separate 256 MiB heap: a
`CpuToGpu` buffer of that size lands in type 2 on the 11,315,445,760-byte
device-local heap, while the corruption was recorded with type 2 on a separate
256 MiB heap. The build before heapr is clean here too, so the result says
nothing about heapr.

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
device-local heap means the CPU can write all of VRAM. Because of it, the pool's
`CpuToGpu` choice (gpu-allocator's when this was probed, heapr's since then,
which keeps it) already puts today's staging ring in VRAM, so today's load is
host → VRAM ring → VRAM arena. The no-Resizable-BAR path cannot be measured here
except as the forced `device_local/staged` arm (ring in system memory); turning
Resizable BAR off in the firmware is the owner's call.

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
  here ([`uma-probe-left`](../backlog/uma-probe-left.md)).
- **System memory over PCIe** reads at 28.5 GB/s, as expected for a discrete
  card; `system` is not a placement for a discrete GPU's weights (plan 25 keeps
  it to integrated GPUs; the KV overflow and host tier use it knowingly).

## Raphael iGPU, RADV

### Memory placement and upload mode (2026-12-02)

Moved back here on 2026-12-15 from
`perf/devices/raphael-radv-ddr5-5600-32gb.md`; "The probe" above says what each
arm does.

The Ryzen 5 7600's iGPU under RADV (Mesa 25.3.5, Arch Linux), as Vulkan1.
`INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib uma_probe -- --ignored --nocapture`
was run at `93f4ce23` on an idle card, 512 MiB per arm, and the figures are
medians over 5 timed rounds after one warm-up.

The memory types differ from the AMD Windows driver's in one way that matters.
The device-local host-visible type covers the whole 10.49 GiB device-local heap,
where the Windows driver has a 256 MiB window. When probed, gpu-allocator put
weights in type 0 and the staging ring (`CpuToGpu`) in type 3; heapr, which has
placed the pool since heapr took over, keeps that choice.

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
  ([`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md)).

`system/import_file` was skipped. Importing the read-only file map and the
copy-on-write map failed with "allocate_memory(import, type 5): An unknown error
has occurred", and the foreign-pointer import failed with
`ERROR_INVALID_EXTERNAL_HANDLE`.

**Under RADV, placing weights in system memory costs the iGPU nothing.**
`system/uncached` and `system/cached` read at 54 GB/s, within the spread of the
device-local arms (49 to 54). Every GEMV is within about 1% of the device-local
reference. The imported allocation is the exception: it is 3 to 4% slower on the
f32 GEMVs and 7 to 14% slower on the int8 ones.

That is unlike the AMD Windows driver on the same iGPU model, a separate machine
("Raphael iGPU, AMD Windows driver" above). There, system memory read at 23 to
35 GB/s against 62.6 device-local, and the int8 GEMVs were 1.6 to 3.4 times
slower. RADV's device-local reads (49 to 54 GB/s) are themselves below the
Windows driver's 62.6.

In the microbenchmark probe under RADV, `system` placement matched device-local
read speed and filled faster (28.2 GB/s against 13.1 through today's ring).
However, an end-to-end ABBA run on the Ryzen 9 9950X3D iGPU (Mesa RADV 26.3.3,
kernel `7.3.10-arch1-1`, release `25f3a9b5b`, `-r 3`, `ubatch=128`, `kv=f16`,
under `gatr perf`) found `device_local` 30.2%–30.6% faster on decode:
`Qwen3-0.6B` `tg128@d0` 78.39 vs 60.19 t/s and `pp512@d0` 638.73 vs 621.99 t/s;
`Qwen3-1.7B` `tg128@d0` 30.40 vs 23.28 t/s and `pp512@d0` 247.45 vs 239.89 t/s.
So `system` placement stays opt-in rather than default
([`kernel-tuning/device-memory-submit.md`](../kernel-tuning/device-memory-submit.md)).
It has two limits on this box:

- **Size.** The system heap is heap 0, 5.24 GiB, half the device-local heap, so
  a `system` default caps the weights it can hold. The heap sizes follow the RAM
  and the carveout; [`docs/backends/igpu.md`](../backends/igpu.md)'s table came
  from another configuration.
- **No zero copy.** Importing a file mapping, which plan 25 S5's zero-copy load
  needs, is refused under RADV, both read-only and copy-on-write. Only an
  anonymous allocation imports, and that is 3 to 14% slower.

Under the AMD Windows driver it stays off. Only this one RADV iGPU was measured.

## RX 9060 XT, RADV

The RX 9060 XT (RDNA4, 16 GB) under RADV (Mesa 25.3.5), as Vulkan0. It ran the
same command with `INFR_DEV=Vulkan0`, at 1024 MiB per arm. **Resizable BAR is
on.** The device-local host-visible type covers the whole 15.92 GiB heap, as the
probe reports. Types are laid out as on the Raphael iGPU under RADV ("Raphael
iGPU, RADV", "Memory placement and upload mode", above), with heap 1 at 15.92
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
the Raphael iGPU's 11 to 38%, so the fill rates rank the arms only roughly. ³
One fill: allocation and memcpy took 88 ms, the import 6.7 ms.

Integrity is as on the Raphael iGPU under RADV: every checksum matched, every
GEMV was bit-identical, and the 40 MiB round trip came back right 20 of 20.
`system/import_file` was skipped for the same reasons: importing the file maps
failed with "allocate_memory(import, type 5): An unknown error has occurred",
and the foreign-pointer import with `ERROR_INVALID_EXTERNAL_HANDLE`.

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

## Intel Xe1 iGPU, Mesa ANV

Known issue:
[ANV loses the device after importing a read-only file mapping](../known-issues.md#anv-loses-the-device-after-importing-a-read-only-file-mapping).

The laptop's Intel iGPU, which the driver names `Intel(R) Graphics (RPL-U)`
(Xe-LP), under Mesa 26.3.1 ANV (i915 kernel driver, Arch Linux), as Vulkan0.
`INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --lib uma_probe -- --ignored --nocapture`
was run on 2026-12-07 under `agent-lock perf` (1-minute load 4.0 at the start,
falling from a build; 15 GiB RAM, 13 GiB free), 512 MiB per arm, medians over 5
timed rounds after one warm-up.

**There is one heap, and every memory type is on it.** Heap 0 is 11.48 GiB
`DEVICE_LOCAL`: it is system RAM, which ANV reports as device-local. So the
placement question does not arise here. `device_local/staged`, `system/uncached`
and `system/cached` were skipped: there is no host-visible type off the
device-local heap. The probe reports the device-local host-visible type as
covering the whole heap, the way it reports Resizable BAR. When probed,
gpu-allocator put weights in type 0 and the staging ring in type 1; heapr, which
has placed the pool since heapr took over, keeps that choice.

| Type | Flags                                                          | Heap                         |
| ---- | -------------------------------------------------------------- | ---------------------------- |
| 0, 4 | `DEVICE_LOCAL`                                                 | 0: 11.48 GiB, `DEVICE_LOCAL` |
| 1, 5 | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT`                | 0                            |
| 2, 6 | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED` | 0                            |
| 3    | `DEVICE_LOCAL \| PROTECTED`                                    | 0                            |

The first arm's checksum read is 17.1 to 22.0 GB/s at 64 to 4096 workgroups.

| Arm                         | Type       | Fill GB/s | Read GB/s (spread) | int8 GEMV µs: 4096², up, down | f32 GEMV µs: 4096², up, down | Integrity |
| --------------------------- | ---------- | --------: | -----------------: | ----------------------------- | ---------------------------- | --------- |
| `device_local/staged_today` | 0 (ring 1) |    3.34 ¹ |          21.1 (2%) | 457.6, 1327.9, 2130.9         | 726.8, 2133.4, 3634.2        | ok        |
| `device_local/direct`       | 1          |      6.77 |          21.6 (3%) | 463.2, 1336.7, 2132.0         | 728.0, 2132.3, 3650.9        | ok        |
| `system/import_anon_t0`     | 0          |    4.89 ² |          22.1 (1%) | 458.0, 1347.0, 2108.1         | 727.3, 2126.8, 3630.5        | ok        |
| `system/import_anon_t1`     | 1          |    4.97 ² |          22.0 (2%) | 461.0, 1345.5, 2122.1         | 726.0, 2123.2, 3614.4        | ok        |
| `system/import_anon_t2`     | 2          |    4.99 ² |          22.2 (3%) | 458.5, 1338.0, 2076.0         | 728.6, 2129.5, 3636.6        | ok        |
| `system/import_file`        | 0          |       — ³ |          21.8 (2%) | 474.6, 1378.7, 2265.7         | 727.1, 2125.0, 3616.6        | ok        |

¹ The six fills spread 50%. ² One fill: allocation and memcpy took 108 to 110
ms, the import 0.0 to 0.1 ms. ³ A copy-on-write mapping of the file, imported in
0.0 ms with no copy. Where the cost of pinning its pages goes instead (the first
submit, or nowhere) was not measured.

Integrity: every checksum read matched, 5 of 5; every GEMV was bit-identical to
`device_local/staged_today`; the one-shot 40 MiB upload round trip came back
right 20 of 20
([`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md) does
not reproduce here).

**A read-only file mapping kills the device.** ANV accepts the import of a
read-only mapping (`Mmap::map`, what `infr-gguf` uses) with `HOST_ALLOCATION`,
and then the device is lost at the next submit, even one whose command buffer
does not reference the import (here the zero-fill of a new buffer). The probe
now runs that import on a throwaway backend first (`read_only_import_reads`) and
records the loss; `HOST_MAPPED_FOREIGN_MEMORY` is refused with
`ERROR_INVALID_EXTERNAL_HANDLE`. The copy-on-write mapping imports and reads
correctly.

What it means for plan 25 here:

- **Placement:** nothing to choose. Every arm, imported memory included, reads
  at 21 to 22 GB/s, and every f32 GEMV is within 1% of the reference.
- **Upload:** `direct` fills twice as fast as today's ring (6.77 against 3.34
  GB/s, whose fills spread 50%) and reads the same.
- **Zero copy:** the copy-on-write file import works and costs no load time. Its
  int8 GEMVs are 3.7%, 3.8% and 6.3% slower than the reference; its f32 ones
  match. The anonymous imports match within the spread. A production import must
  use a copy-on-write (or writable) mapping on ANV, never the read-only one, and
  whether that pins private copies of the pages is still not measured.

## NVIDIA MX550, proprietary driver

The laptop's NVIDIA GeForce MX550 (TU117, 2 GiB) under the proprietary driver
620.85.02, as Vulkan1. Same command with `INFR_DEV=Vulkan1`, run right after the
Xe1 under the same conditions (1-minute load 4.4 at the start). The probe's
default of 1024 MiB per arm was refused by the allocation guard on this card,
because two device-local arms do not fit 2 GiB. The probe now caps a discrete
card's default at a quarter of the free device-local memory: 434 MiB here.

**No Resizable BAR.** The device-local host-visible type is a 0.24 GiB window
(heap 2) beside the 2.00 GiB device-local heap, and the staging ring
(`CpuToGpu`) lands in it. The ring is 128 MiB (`RING_SLOTS` ×
`RING_SLOT_BYTES`).

| Type | Flags                                           | Heap                        |
| ---- | ----------------------------------------------- | --------------------------- |
| 0    | none                                            | 1: 11.48 GiB, system        |
| 1, 2 | `DEVICE_LOCAL`                                  | 0: 2.00 GiB, `DEVICE_LOCAL` |
| 3    | `HOST_VISIBLE \| HOST_COHERENT`                 | 1                           |
| 4    | `HOST_VISIBLE \| HOST_COHERENT \| HOST_CACHED`  | 1                           |
| 5    | `DEVICE_LOCAL \| HOST_VISIBLE \| HOST_COHERENT` | 2: 0.24 GiB, `DEVICE_LOCAL` |

The first arm's checksum read is 86.6 to 91.5 GB/s.

| Arm                         | Type, heap         | Fill GB/s | Read GB/s (spread) | int8 GEMV µs: 4096², up, down | f32 GEMV µs: 4096², up, down | Integrity |
| --------------------------- | ------------------ | --------: | -----------------: | ----------------------------- | ---------------------------- | --------- |
| `device_local/staged_today` | 1 (ring 5, heap 2) |      5.03 |        68.3 (2%) ⁴ | 121.8, 340.5, 500.2           | 1214.1, 3623.1, 3694.6       | ok        |
| `device_local/staged`       | 1 (ring 3, heap 1) |      3.94 |          88.5 (4%) | 119.9, 336.8, 486.5           | 1216.5, 3623.8, 3686.2       | ok        |
| `system/uncached`           | 3, heap 1          |      9.16 |           6.1 (1%) | 1925.3, 5768.6, 7296.2        | 1600.0, 4768.5, 7179.1       | ok        |
| `system/cached`             | 4, heap 1          |      6.78 |           6.1 (0%) | 1926.8, 5771.2, 7303.8        | 1663.9, 4769.4, 7177.9       | ok        |
| `system/import_anon_t3`     | 3, heap 1          |    4.44 ⁵ |           6.1 (0%) | 1932.5, 5767.6, 7290.8        | 1665.3, 4984.6, 7180.9       | ok        |
| `system/import_anon_t4`     | 4, heap 1          |    4.55 ⁵ |           6.1 (1%) | 1925.4, 5778.1, 7285.6        | 1666.2, 4977.5, 7196.5       | ok        |

⁴ The same arm's checksum read was 86.6 to 91.5 GB/s in the workgroup sweep
before the rounds; why it reads 68.3 inside them, against 88.5 for the same
buffer kind in `device_local/staged`, is not explained. Its GEMVs match. ⁵ One
fill: allocation and memcpy took 92 to 94 ms, the import 8.1 to 8.3 ms.

Integrity: every checksum matched, every GEMV was bit-identical, and the 40 MiB
round trip came back right 20 of 20.

Two arms were skipped:

- `device_local/direct`: the probe sizes it at three quarters of the window less
  the 128 MiB ring, as on the Raphael iGPU under the AMD Windows driver, which
  leaves 56 MiB, under the 64 MiB an arm needs. About 118 MiB of the window is
  still free beside the ring; the arm was not measured.
- `system/import_file`: both the read-only and the copy-on-write mapping failed
  in `allocate_memory(import, type 3)` ("a device memory allocation has
  failed"), and the foreign-pointer import failed in
  `vkGetMemoryHostPointerPropertiesEXT`. Anonymous memory imports into types 3
  and 4.

What it means for plan 25 here:

- **Placement:** system memory is read over PCIe at 6.1 GB/s against 68 to 89
  GB/s from VRAM. The int8 GEMVs are 14.6 to 17.0 times slower and the f32 ones
  1.3 to 1.9 times (the f32 GEMV reads only 7.8 to 11.2 GB/s even from VRAM, so
  the bus costs it less). Not a placement for weights.
- **Upload:** `direct` was not measured. The window is 0.24 GiB and today's
  staging ring takes 128 MiB of it, so a `direct` buffer gets the rest at most,
  about 118 MiB, less any `Staging` buffers. Today's ring fills at 5.03 GB/s;
  moved to system memory (`device_local/staged`), 3.94. A production `direct` on
  a card like this must check the window's room, as plan 25 says, and fall back
  to `staged`.
- **Zero copy:** no file mapping imports under this driver.

## What each arm needs to be a selectable path

| Value                | Allocation                                                                                                                                                                                                                                          | Limits and refusals measured                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Fallback                                                      |
| -------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------- |
| `staged`             | the device-local buffer as today; the ring's slots pinned to a system-memory type                                                                                                                                                                   | none here; the ring's slot size is `RING_SLOT_BYTES`                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | none needed                                                   |
| `direct`             | a device-local host-visible type, mapped; the CPU writes it                                                                                                                                                                                         | Resizable BAR: all of VRAM. Without it, and on the Raphael iGPU under the AMD Windows driver: a 256 MiB heap (under RADV and ANV the whole device-local heap), shared today with the staging ring and every `Staging` buffer; on the MX550 (no Resizable BAR) a 0.24 GiB window, 128 MiB of it taken by the staging ring. Never allocated past the heap's size (out of spec); checked against the heap's size and budget first                                                                                                                                                                                         | `staged`, per allocation, when the check says it does not fit |
| `system` (allocated) | a host-visible type off the device-local heap, mapped                                                                                                                                                                                               | AMD Windows driver: heap 1, 15.78 GiB on this iGPU, half the device-local heap. RADV: heap 0, 5.24 GiB, half its 10.49 GiB device-local heap. ANV (Intel Xe1): none, every type is on the one device-local heap. NVIDIA MX550: heap 1, 11.48 GiB, read over PCIe                                                                                                                                                                                                                                                                                                                                                       | `device_local`                                                |
| `system` (import)    | `VK_EXT_external_memory_host`; pointer and size aligned to `minImportedHostPointerAlignment` (4096 on every device measured); importable types 1 and 3 under the AMD Windows driver, type 5 only under RADV, 0 to 2 under ANV, 3 and 4 under NVIDIA | under the AMD Windows driver and RADV a read-only file mapping (`Mmap::map`, what `infr-gguf` uses) is refused with `ERROR_INVALID_EXTERNAL_HANDLE` for both `HOST_ALLOCATION` and `HOST_MAPPED_FOREIGN_MEMORY`; a copy-on-write mapping (`map_copy`) imports under the AMD Windows driver, at 0.5 s per GiB; under RADV it is refused too (`allocate_memory(import, type 5)`: unknown error). ANV accepts the read-only mapping and then loses the device at the next submit, so it must never be offered there; the copy-on-write mapping imports in 0.0 ms. NVIDIA refuses both (`allocate_memory(import, type 3)`) | allocated `system` plus a memcpy                              |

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

Decided 2026-12-01, when plan 25 S1 moved the host-read buffers to `Readback`:

**Kept `Staging` on purpose:** the paged MoE router ids (`moe_paged_ids` in
`execute_paged_moe`: the layer's bucket and expert-GEMV kernels read them on the
GPU, the host only on the small-m split path); Vulkan's diffusion `sc_ping` pair
(the next step's kernels read it, the host only on the fallback); and every
buffer the host writes for the GPU (decode feeds, ids, positions, the replay
`params`, the expert pager's ring, tape and LUT, the forced routes). They stay
in the small device-local host-visible heap on the Raphael iGPU until S2 budgets
it.

## The budget guard's pooled-block charge

Recorded 2026-11-24, when `VulkanBackend::check_vram_commit` began charging a
pooled buffer the block it opens:

**Considered and declined: pricing the reserve in whole blocks.** Built and
measured 2026-11-24 (`Backend::activation_block`, the reserve rounded up to
whole gpu-allocator blocks plus one) and taken out: no run with the reserve in
bytes failed under the new guard, and the block pricing cost context that
worked. RX 7900 XTX, auto context, the reserve in bytes against blocks:
Qwen3-0.6B with 1150 to 1536 MiB of room 1 637 to 4 400 tokens against refused,
2600 MiB 14 090 against 9 746; Qwen3.5-0.8B 1280 to 1700 MiB 1 280 to 29 696
against refused, 3200 MiB 132 096 against 104 980; gemma-4-12b under
`INFR_VRAM_LIMIT` 10 500 MiB 32 000 against 14 080. **What would reopen it:** a
guard refusal during prefill or decode on a context the fit admitted.

**Cost, measured with the ledger that the move to heapr removed (its perf gate
measures the heap).** Each pooled allocation and free updated the ledger under
the pool's lock. Release build, in-process, 2000 allocate-and-free cycles with
300 pooled buffers live, medians of 7 rounds over 3 alternated runs, load
average 4.05 (from the builds just before; the CPU was otherwise idle): a 256
KiB buffer 284 to 292 ns before the charge and 451 to 458 ns with it on the RX
7900 XTX, 410 to 469 against 576 to 595 on the integrated GPU; a 2 MiB buffer
(one the guard checks), which no longer queries the driver's budget when it
lands in an open block, 535 to 559 against 444 to 450, and 574 to 595 against
576 to 580. Decode and prefill do not move: `infr bench` on Qwen3.5-0.8B Q4_K_M,
RX 7900 XTX, 6 rounds alternating which build ran first, load average 1.92 to
2.17: decode (`-p 0 -n 128`) median 452.26 tok/s before the charge (450.78 to
453.33) and 452.52 with it (451.44 to 452.95); prefill (`-p 512 -n 0`) 23 449
(22 642 to 24 134) and 24 048 (22 365 to 24 702). Measured with the block
pricing still in the fit, which no allocation path read.

Recorded 2026-12-14: with the count read from heapr's blocks, the cycle was
re-measured with the ignored test
`pool::gpu_tests::pooled_allocate_and_free_cycle_time` (a `make_alloc` and drop
of 256 KiB with 300 buffers held, median of 7 rounds), on the RX 9060 XT
(Vulkan0, AMD Windows driver 26.11.2), under `gatr perf`, ABBA twice, release
builds. The shas below name the builds measured, not live commits: c7fe601c is
S2's pool placement and 4827f9c1 is S3, both before rebasing. Before (c7fe601c
plus the harness): 271.8, 274.9, 267.3 and 284.4 ns per cycle. After (4827f9c1):
293.6, 306.4, 295.5 and 294.4 ns. The median of the four medians is 273.35 ns
before and 294.95 ns after, 21.6 ns (7.9%) more, outside both arms' spread. No
operation was added to the path: `make_buf_ex` and `free_pooled` lost an atomic
each, and `Pool::allocate` and `Pool::free` did not change. Variants built from
exports and timed, not under `gatr perf`, were slower too when they only removed
work: c7fe601c without the two atomics about 283 ns against about 275, and
4827f9c1 without the new External-arm decrement about 326 against about 302. The
change is therefore attributed to code layout; that is an inference from those
variants, the binaries were not disassembled. End to end it does not show:
`infr bench -r 3` on the same device, `gatr perf`, ABBA, S2's pool placement
c7fe601c then S3 4827f9c1, in t/s. Qwen3-0.6B Q4_K_M pp512: 22893.8 and 22657.3,
then 22791.9 and 22634.2; tg128: 425.9 and 426.0, then 424.9 and 428.3. Qwen3-8B
Q4_K_M pp512: 2015.6 and 2011.1, then 2012.9 and 2011.6; tg128: 61.8 on all four
runs.

## The KV allocation-cost probe

**Recorded 2026-11-24 (`bea1cf0c`), on the Raphael iGPU (RADV,
RAPHAEL_MENDOCINO): what `probe_kv_alloc_cost` measured there (the test is
`kv_buffers_commit_no_more_than_their_price`), what it costs, and why it runs at
construction.** 4096 in both classes, no overhead; every dedicated allocation
from 4 bytes to 100 MiB + 4 committed its size rounded up to 4096 (a throwaway
measurement, four allocations per size, and the test above at eight per size).
Its cost: about 0.1 ms in-process on the integrated GPU (a throwaway timing of
an earlier, larger probe set, ten runs, median 115 us), and backend open
(`infr tune show`, ten runs alternated with the build before the probe,
`b74b7f18`) 24.7 ms median against 23.8, inside a 20 to 26 ms spread, load
average 1.2. Run at construction rather than on first use: run lazily, between
two budget reads of one sizing decision, its freed pages moved Qwen3-0.6B at
`INFR_VRAM_LIMIT=2640m` from an f16 cache of 13 060 tokens to a q8_0 cache of
16 510.

Recorded 2026-11-30, when the probe fix (`57665731`, `01061f9a`, `1483347a`)
landed, on the RX 7900 XTX, the Intel Xe and the MX550 (`23ede5f8` and
`9f7e52c4` below are the pre-merge branch commits of `01061f9a` and `1483347a`):

On the RX 7900 XTX (AMD Windows driver) `probe_kv_alloc_cost` previously
measured
`KvAllocCost { small_step: 4, large_step: 65536, large_from: 2097152, overhead: 19136512 }`,
the same in three runs, while `kv_buffers_commit_no_more_than_their_price`
showed eight live KV buffers committing 0 to 256 KiB each past their size (the
orchestrator's runs, 2026-11-30): the 18.25 MiB is, on that evidence, memory the
driver sets up for a heap's first allocation, which each probe round paid
because it freed its allocation before the next. `dedicated_commit` now holds a
warm-up allocation for the whole measurement, counts an attempt only when its
rounds agree within `KV_COST_PROBE_SPREAD`, and takes the largest; the test now
also fails a price more than a slack past the commitment (planted: an 18 MiB
overhead added to the probe failed it on the MX550). On the Intel Xe and the
MX550 the fixed probe prices every tested size exactly.

**On the XTX at `23ede5f8`:** `gpu_seam_lfm3_session_extends_past_the_window`
and every `vram_limit` test passed (17 of 17, against 7 failing before the probe
fix landed), every backend priced by
`KvAllocCost { small_step: 4, large_step: 65536, large_from: 2097152, overhead: 196608 }`;
`kv_buffers_commit_no_more_than_their_price` failed its upper bound, eight
16-byte buffers committing 32 KiB and priced 1572992 B. The 192 KiB was that
driver rounding the 64 KiB probe up to a 256 KiB page, read as a cost per
allocation; `kv_alloc_cost_from` now takes the overhead as the least any probe
committed past its size, and can split the classes just past a new probe a word
past 32 KiB (`KV_PROBE_MID`), where it was measured and committed less than 64
KiB and that split prices the probes lower than the one at 2 MiB. At `9f7e52c4`
on the XTX (2026-11-30) all three checks passed, with
`KvAllocCost { small_step: 4, large_step: 262144, large_from: 32773, overhead: 4092 }`.
A known small over-price there: the 4092-byte overhead is the 4-byte probe's
rounding, so a buffer that commits exactly its size is priced that much past it
(eight 4096-byte buffers at 65504 B against 32768 committed); it errs high and
stays inside the test's slack.

## The WDDM video-memory budget probe (2026-12-13)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` and
`perf/devices/raphael-amdwin-ddr5-5600-32gb.md` ("2026-12-13 — WDDM video-memory
budget probe"), where each recorded the run on its own device.

### RX 9060 XT, AMD Windows driver

`wddm_budget_probe` (`crates/infr-vulkan/src/wddm_probe.rs`, this probe's
commit; tree: `main` at `2d822e6b` plus the probe) reads DXGI's
`QueryVideoMemoryInfo` beside `VK_EXT_memory_budget` on the Vulkan device, runs
an idle, a stepped load, reservations, a notification window and an over-budget
step, and changes no runtime behaviour. It measures; nothing in `infr` reads it.

- Command (under `gatr job`):
  `INFR_MEASURE=1 INFR_DEV=Vulkan0 cargo test -p infr-vulkan --release --lib wddm_probe -- --ignored --nocapture`.
  Defaults: 60 s steady interval and notification window, a 5120 MiB load in 512
  MiB steps. One run, no repetition.
- Device: Vulkan0, AMD Radeon RX 9060 XT, driver id `AMD_PROPRIETARY`, AMD
  Software 26.11.2. Windows' driver version 32.0.32029.2010 was read on
  2026-12-13 with `Win32_VideoController`; the Vulkan driverVersion 2.0.416 is
  the figure of the device page's Driver row (read 2026-12-07), not re-read
  today. Heap 1 is the device-local heap, 16304 MiB; heap 0 is the host heap,
  15930 MiB. Every filler went into memory type 0 of heap 1.
- Runs: the defaults run, then a second-process pair: probe A
  (`INFR_WDDM_PROBE_HOLD_S=10`, `INFR_WDDM_PROBE_WAIT_S=120`) and probe B
  (`INFR_WDDM_PROBE_HOLD_S=0`, `INFR_WDDM_PROBE_WAIT_S=0`, started when A logged
  "window: waiting", so B's load and over-budget allocation took VRAM during A's
  window).

Figures are MiB.

| Reading, defaults run                     | DXGI LOCAL / heap 1 | DXGI NON_LOCAL / heap 0 |
| ----------------------------------------- | ------------------- | ----------------------- |
| Budget at idle (= `heapBudget`)           | 15419 (94.6%)       | 15162 (95.2%)           |
| `CurrentUsage` at idle (= `heapUsage`)    | 271                 | 4                       |
| `AvailableForReservation` at idle         | 7837                | 7709                    |
| Budget at the end of the 5120 MiB load    | 15419               | 15162                   |
| Budget over the 60 s hold                 | 15419               | 15162                   |
| Budget, smallest, in the over-budget fill | 15103               | 15162                   |
| Budget after everything is freed          | 15419               | 15162                   |

- **Mapping.** DXGI LOCAL Budget equals the device-local heap's `heapBudget`,
  and `CurrentUsage` equals its `heapUsage`, on all 105 snapshots of the
  defaults run; the host heap equals NON_LOCAL the same way (105 of 105). The
  two second-process runs match on every snapshot as well (76 of 76 in A, 36 of
  36 in B). So on this discrete card the flag mapping (device-local heap to
  LOCAL, host heap to NON_LOCAL) is what the numbers show.
- **Idle.** Nothing moved over the 60 s idle: LOCAL Budget 15419, usage 271,
  every snapshot.
- **Load and hold.** Budget stayed 15419 through all ten 512 MiB steps (usage
  271 to 5391) and through the 60 s hold, so it did not contract with our usage
  or with time there. The budget-change notification fired once in the whole
  run, on the first load step (load 1, hold 0, reserve 0, window 0).
- **Where Budget did move.** Only in the over-budget fill, which runs with the
  notification unregistered: LOCAL Budget went 15419 to 15103 between the
  snapshots at usage 11279 and 11535 (about 301.0 s), to 15106 at usage 14351,
  and was 15419 again at the final snapshot, after the free (usage 15). 15103
  MiB is 92.6% of the 16304 MiB heap, close to the 15071.9 MiB (about 92.5%)
  that the 12-08 entry below measured after a weight load. Probe A's over-budget
  fill moved the same way (15419 to 15101 between usage 11279 and 11535, 15106
  from 14351). NON_LOCAL did not move at all.
- **Reservations.** `SetVideoMemoryReservation(LOCAL, 5380 MiB)` (our working
  set) and `(LOCAL, 7837 MiB)` (`AvailableForReservation`) both succeeded.
  `CurrentReservation` showed the reserved size, and LOCAL Budget, `heapBudget`
  and `AvailableForReservation` stayed 15419, 15419 and 7837 under both, for the
  60 s each was held. Budget did not contract during those holds either, so the
  run cannot say whether a reservation stops the contraction: the contraction
  came later, in the over-budget fill, with the reservation already back at 0.
- **Over-budget.** Exit: a refused allocation (`allocate_memory`, 268435456
  bytes, type 0), not the heap guard and not DXGI usage past Budget. We held
  14852 MiB (`heapUsage` 14863 of the 16304 MiB heap) against LOCAL Budget
  15106, usage 14863: the 256 MiB allocation was refused with 243 MiB left below
  Budget, which is consistent with the driver refusing an allocation that would
  pass Budget (that mechanism is an interpretation; what the run shows is the
  refusal and the numbers). NON_LOCAL `CurrentUsage` delta 0 MiB (LOCAL +9472).
  Fill and read times here and below are each a median of 3 rounds. Fill of the
  load's 5120 MiB: 18.5 ms before, 18.3 ms after (ratio 0.99, 288.5 to 294.5
  GB/s); checksum read 28.7 ms before, 28.8 ms after (ratio 1.00); every
  checksum ok. No demotion to system memory showed here, and the Budget was
  never passed, so this does not show what happens past it.

Second process (A and B above, same card, same driver):

| Probe A, LOCAL Budget (MiB) | at (ms in A)  | A's usage |
| --------------------------- | ------------- | --------- |
| 15419 (window opens)        | 40389         | 5391      |
| 9710                        | 41939         | 5391      |
| 9715 / 9714                 | 42004 / 42211 | 5391      |
| 15419                       | 42217         | 5391      |

- A's Budget fell from 15419 to 9710 (5709 MiB lower) 1.55 s into its 120 s
  window while B ran, held 9710 to 9715 for about 0.28 s, and was back at 15419
  at 42217 ms. A's own usage stayed 5391 throughout. The notification fired 10
  times in the window (41939 to 42217 ms); A's totals were load 1, hold 0,
  reserve 0, window 10 (11), and B's were load 1 (1).
- B, which held 5391 MiB too, saw Budget 15419 through its load and both
  reservations (its `CurrentReservation` 5380, then 7837). It fell to 9710 in
  B's over-budget fill at B's usage 6159, then read 9715 from usage 8719 until
  B's 256 MiB allocation was refused at usage 9487 with 228 MiB left below
  Budget (the same refusal pattern as the defaults run); B's final snapshot
  read 15419. B's drop came when A's 5391 plus B's 6159 made 11550 MiB in use,
  the same band where the solo run contracted (between usage 11279 and 11535),
  while B's load alone (5391 + 5391 = 10782) moved nothing; that is an
  observation, not a rule. 9715 plus A's 5391 is 15106, the same value the
  contracted Budget reached alone, so what the process may use looks like that
  figure minus the other process's usage; the runs do not show it directly.
- A's over-budget step ended as in the defaults run (refused at heapUsage 14863,
  Budget 15106), with ratios 1.00 and 1.00 (fill 18.2 to 18.3 ms, read 28.7 to
  28.6 ms). B's: fill 18.2 to 18.2 ms, read 28.6 to 28.6 ms.

Not tested: whether a reservation is released at process exit (the probe resets
it to 0 itself, at the end and on a panic); whether a reservation held during
the over-budget fill stops the contraction; and what the card does past the
Budget, since an allocation was refused first in every run.

### Ryzen 5 7600 iGPU, AMD Windows driver

`wddm_budget_probe` (`crates/infr-vulkan/src/wddm_probe.rs`, this probe's
commit; tree: `main` at `2d822e6b` plus the probe) reads DXGI's
`QueryVideoMemoryInfo` beside `VK_EXT_memory_budget` on the Vulkan device, runs
an idle, a stepped load, reservations, a notification window and an over-budget
step, and changes no runtime behaviour. It measures; nothing in `infr` reads it.

- Command (under `gatr job`):
  `INFR_MEASURE=1 INFR_DEV=Vulkan1 cargo test -p infr-vulkan --release --lib wddm_probe -- --ignored --nocapture`.
  Defaults: 60 s steady interval and notification window; the load is 1024 MiB
  in 512 MiB steps (the integrated default). One run, no repetition.
- Device: Vulkan1, AMD Radeon(TM) Graphics (integrated), driver id
  `AMD_PROPRIETARY`, AMD Software 26.11.2. Windows' driver version
  32.0.21045.29003 was read on 2026-12-13 with `Win32_VideoController`; the
  Vulkan driverVersion 2.0.353 is the figure of the device page's Driver row
  (read 2026-12-07), not re-read today. Heap 0 is the host heap, 5395 MiB; heap
  1 is the device-local heap, 10791 MiB. Every filler went into memory type 0 of
  heap 1.

Figures are MiB.

| Reading                           | DXGI LOCAL | DXGI NON_LOCAL | Vulkan heap 0 (host) | Vulkan heap 1 (device-local) |
| --------------------------------- | ---------- | -------------- | -------------------- | ---------------------------- |
| Budget (`heapBudget`) at idle     | 15648      | 0              | 5125                 | 10251 (95.0%)                |
| Usage (`heapUsage`) at idle       | 272        | 0              | 4                    | 264                          |
| `AvailableForReservation` at idle | 7952       | 0              | n/a (DXGI only)      | n/a (DXGI only)              |
| Budget after the 1024 MiB load    | 15648      | 0              | 5125                 | 10251                        |
| Usage after the 1024 MiB load     | 1296       | 0              | 4                    | 1288                         |
| Budget after everything is freed  | 15648      | 0              | 5125                 | 10251                        |
| Usage after everything is freed   | 16         | 0              | 4                    | 8                            |

- **Mapping.** DXGI NON_LOCAL is 0 (Budget, usage, `AvailableForReservation` and
  reservation) on all 96 snapshots, so it is not where either Vulkan heap lives.
  DXGI LOCAL Budget is 15648, which is neither heap's size (5395, 10791) nor
  either `heapBudget` (5125, 10251): the probe's "budget matches" test reports
  "neither" on every snapshot, for both heaps. Usage is what ties them: heap 1's
  `heapUsage` tracks LOCAL `CurrentUsage` at a constant 8 MiB below it (264
  against 272 at idle, 776 against 784 and 1288 against 1296 in the load, 10504
  against 10512 at the end of the over-budget fill), and heap 0's `heapUsage`
  stayed 4 against NON_LOCAL 0. So the device-local heap maps to the LOCAL group
  by usage; the host heap matches neither group, and DXGI shows no NON_LOCAL
  traffic at all. LOCAL Budget is not the Vulkan `heapBudget` of either heap:
  heap 1's is the smaller figure, 10251 against 15648, 5397 less.
- **No contraction.** LOCAL Budget stayed 15648 and both `heapBudget` figures
  (5125, 10251) stayed put on every snapshot of the run: idle, load, hold,
  reservations, window, over-budget fill and the final one. The notification
  fired once, on the first load step (load 1, hold 0, reserve 0, window 0). No
  second process ran, so the window only shows a quiet machine.
- **Reservations.** `SetVideoMemoryReservation(LOCAL, 1284 MiB)` (our working
  set) and `(LOCAL, 7952 MiB)` (`AvailableForReservation`) both succeeded;
  `CurrentReservation` showed the reserved size, and Budget and
  `AvailableForReservation` did not move (15648 and 7952) while each was held
  for 60 s.
- **Over-budget.** Exit: the heap guard (the Vulkan heap's size), not DXGI. We
  held 10500 MiB (`heapUsage` 10504 of the 10791 MiB heap) against DXGI LOCAL
  Budget 15648 and `CurrentUsage` 10512, so DXGI's Budget was never passed. The
  driver let `heapUsage` run 253 MiB past Vulkan's own `heapBudget` (10251)
  without refusing. NON_LOCAL `CurrentUsage` delta 0 MiB (LOCAL +9216). Fill and
  read times are each a median of 3 rounds. Fill of the load's 1024 MiB: 32.6 ms
  before, 32.4 ms after (ratio 0.99; 32.9 to 33.9 GB/s before, 32.5 to 34.1
  after); checksum read 172.1 ms before, 172.9 ms after (ratio 1.00); every
  checksum ok. No demotion showed, and DXGI's Budget was not reached, so this
  does not show what happens past it.

Not tested: whether a reservation is released at process exit (the probe resets
it to 0 itself); whether a second process changes the budget here (none ran on
this device); and what the iGPU does past DXGI's Budget, which a 10791 MiB
device-local heap cannot reach.

### The budget cap at 90% on the RX 9060 XT (2026-12-08)

Moved here on 2026-12-15 from `perf/devices/rx9060xt-amdwin.md` ("2026-12-08 —
`memory.wddm_budget_pct` at the RDNA4 row's 90%"), which keeps that A/B's setup,
context-fit table and sustained-decode table: the row
`amd-proprietary-rdna4-wddm-budget-90` sets the cap to 90 on RDNA4 under the AMD
Windows driver.

One further untimed run of the same bench with `INFR_PROF_VRAM=1` logged usage
against the driver budget, which read 15071.9 MiB at every checkpoint from the
weight load on (15419.5 MiB idle at backend open): 12286.6 MiB after the weight
load and context fit, before the KV cache; 13762.6 MiB after the session init;
13770.9 MiB after the first forward, the peak; 12282.9 MiB at the end of the
run. Usage stayed below the budget at every checkpoint (backend open, after the
weight load, after the session init, after the first forward, end of run). None
was sampled mid-decode, and the budget read the same 15071.9 MiB at the end of
the run as after the weight load.

What it shows:

- At 90% the fitted context doubles against 85%: 10752 against 5376 tokens.
- Peak usage at the checkpoints stays 1301.0 MiB below the driver's budget, and
  the budget at the end of the run matched the one after the weight load, after
  decode at a depth that fills that context.
- The 100% probe fits more (13056) but runs closer to the budget. That is why
  the row stops at 90, under the about 92.5% of the heap the driver keeps
  granting once weights are loaded.
- For context only, at a different depth and context so not comparable: the
  2026-12-07 probe at 100% ran `tg128` at d12288 with ctx 13056 at 21.42–21.44
  t/s and peaked at 14434.9 MiB against a 15082.8 MiB budget. That evidence is
  what the row's `[row.source]` cites.

## Owed

- **Other RADV integrated GPUs.** RADV on the Ryzen 5 7600's Raphael iGPU was
  measured ("Raphael iGPU, RADV", "Memory placement and upload mode", above):
  there `system` ties device-local. That is one iGPU, so a RADV row for plan 25
  S4 rests on it alone.
- An NVIDIA integrated GPU, and Intel under the Windows driver or the `xe`
  kernel driver. The Intel Xe1 under ANV (i915) and a discrete NVIDIA card
  without Resizable BAR (the MX550) were measured above.
- Whether importing a copy-on-write mapping pins private copies of its pages
  (doubling the model's memory) was not measured.

## Weights that do not fit memory — the mmap/page-cache baseline

The phase-0 measurement for the tiered weight pager
(`docs/internals/disk-streaming.md`): what the GGUF mmap plus the OS page cache
deliver today when the weights do not fit the memory the process may use. It is
the bar that design has to beat, and every later phase re-runs this harness.

`scripts/paging-baseline.py`, CPU backend, Llama-3.2-1B-Instruct **F16 (2.48
GB)**, r=2, each run started cold (`posix_fadvise(DONTNEED)` on the model). The
squeeze is a cgroup-v2 `MemoryMax` rather than a bigger model — page cache
charged to the cgroup is reclaimed under the limit, so the access pattern is the
one a 60 GB model shows on a 48 GB host while the sweep still runs in minutes.
`majflt` is major faults (`ru_majflt`), `read` is what the process pulled off
the device (`ru_inblock`).

| MemoryMax | pp512 t/s | pp majflt | pp read | tg32 t/s | tg majflt | tg read |
| --------- | --------: | --------: | ------: | -------: | --------: | ------: |
| unlimited |      48.0 |     2 407 | 1.87 GB |    21.72 |     5 584 | 2.37 GB |
| 3 GB      |      46.9 |     2 406 | 1.87 GB |    22.48 |     5 870 | 2.37 GB |
| 2 GB      |      45.9 |     4 649 | 3.62 GB | **0.96** |   460 780 |  100 GB |
| 1.5 GB    |      46.6 |     5 061 | 3.73 GB | **0.67** |   419 517 |  153 GB |
| 1.2 GB    |      47.5 |     5 046 | 3.73 GB | **0.66** |   426 478 |  154 GB |

**Decode falls 23–33×** the moment the limit bites (22.5 → 0.96 → 0.67 t/s)
while **prefill is flat** (46.9 → 46.6, −0.6%). That split is the whole physics
of streaming weights: prefill amortizes one weight sweep over 512 tokens and
read only 3.7 GB for the entire run, decode pays a sweep per token.

**The page cache is doing worse than no cache at all.** At 1.5 GB it moved 153
GB for 32 tokens — 4.8 GB per token against a 2.48 GB model, i.e. **1.9× the
whole model per token**, where never caching anything would have read 1.0×. The
extra comes from evicting by recency against a cyclic sweep (every page dropped
just before its next use) plus 4 KiB fault granularity and readahead pulling in
neighbours that are evicted before they are read. It is not a small constant to
shave: it is the policy being wrong for the access pattern, which is the case
`Pager::schedule` already handles for VRAM.

**Not measured here:** the Metal path, and any model whose blob genuinely
exceeds host RAM — the largest local blob is Llama-4-Scout Q2_K at 36.8 GiB
against 60 GB of RAM, so the cgroup squeeze is what stands in for that case.
Both are gaps in the baseline, not results. The Vulkan path is measured below,
with a forced VRAM budget standing in for a card the model overflows.

### The host tier against that baseline (CPU backend)

Same harness, same model, `--dram 1g` adding a second arm that runs with
`paging.dram=1g` — a 0.81 GB arena of 1 MiB+ weight blocks read from the file by
`pread`, evicted by the cyclic-sweep policy instead of by recency:

| MemoryMax | mode | pp512 t/s | tg32 t/s | tg majflt | tg read |
| --------- | ---- | --------: | -------: | --------: | ------: |
| 2 GB      | mmap |      45.2 |     1.01 |   489 002 |   94 GB |
| 2 GB      | dram |      43.8 | **1.29** | **1 459** |   75 GB |
| 1.5 GB    | mmap |      47.8 |     0.63 |   448 882 |  153 GB |
| 1.5 GB    | dram |      44.2 | **1.30** | **2 136** |   75 GB |

**Decode is 1.28× faster at a 2 GB cap and 2.06× at 1.5 GB**, with **210–335×
fewer major faults** — the stalls moved from 4 KiB page faults inside kernel
loops to whole-block reads at the op boundary.

**The tier's read volume does not move with the cap** (75 GB at both, against
mmap's 94 → 153 GB as the cap tightens). That is the design claim, measured:
per-pass traffic is `model − resident`, and `resident` is what the budget says,
not what the kernel decided to keep. mmap gets _worse_ as memory gets tighter
because recency eviction against a cyclic sweep re-reads what it just dropped.

**Prefill costs 3–7.5%** (45.2 → 43.8, 47.8 → 44.2). Prefill was never the
problem — it amortizes one weight sweep over 512 tokens — so this is the tier's
extra copy showing up where there was nothing to fix. Nothing here is free; this
is what it costs.

Reproduce: `scripts/paging-baseline.py MODEL --limits 2G,1.5G --dram 1g`.

### The same tier under Vulkan dense streaming — now ahead of mmap

Same harness with `--dev Vulkan0 --cache 2g` (a forced 2 GB VRAM paging budget,
identical in both arms, which is what puts the run on the dense streaming path
at all). Qwen3-14B **Q8_0 (15.70 GB)**, `--prompt 64 --gen 8 --reps 1`. Every
row below is from the SAME binary; each `dram` row is paired with the `mmap` arm
of its own run, because the two alternate within one invocation:

| MemoryMax | mode      | pp64 t/s |  tg8 t/s | tg majflt | tg read |
| --------- | --------- | -------: | -------: | --------: | ------: |
| unlimited | mmap      |    110.7 |     1.74 |     6 091 |   15 GB |
| unlimited | dram `3g` |    110.7 |     1.75 |     1 568 |   15 GB |
| 8 GB      | mmap      |     11.3 |     0.18 |    66 108 |  232 GB |
| 8 GB      | dram `3g` |     15.6 |     0.24 |     1 653 |  174 GB |
| 8 GB      | dram `7g` |     25.0 |     0.39 |     1 728 |  110 GB |
| 8 GB      | dram auto | **24.3** | **0.38** |     1 913 |  110 GB |

The `mmap` arms pass `paging.dram=0` explicitly. That matters now that an unset
budget means "size it yourself": omitting the flag would quietly make the
baseline a second paged run and report a ratio near 1.0 for a tier doing plenty.

**The tier beats the mmap it replaces by 2.11x on decode** and 2.17x on prefill
with the budget it picks ITSELF — no flags — and is at parity when memory is
plentiful (1.75 vs 1.74; it does not regress the case it is not for). Major
faults are 35x lower under the cap and read volume falls 232 → 110 GB.

**The automatic budget is worth as much as the hand-tuned one.** `auto` measured
0.38/24.3 against the best budget found by sweeping, `7g`, at 0.39/25.0 — inside
the run-to-run spread. It gets there by asking the host what it can spare
(`MemAvailable`, floored by the tightest cgroup limit — see the plan's §4.1),
leaving an eighth in reserve, and never budgeting past the pageable bytes. Under
this 8 GB cap that lands on 7.44 GB, which is why it matches the swept answer.

**The budget was the biggest lever in the whole feature, which is why it is no
longer a question the user is asked.** `3g` against `7g` is worth **1.6x on its
own** (0.24 → 0.39), because a bigger arena means fewer bytes read per pass and
this regime is bound by nothing else. That used to be a number the user had to
guess, with an unset budget disabling the tier outright on exactly the runs that
needed it. Note the arena must stay ANONYMOUS memory for a large budget to be
safe: the kernel then reclaims page cache in its favour, which is why a 7 GB
arena under an 8 GB cap does not thrash (major faults flat at ~1 700). The
"double-caching halves the budget" claim this document and the plan both used to
carry was **wrong**, and a `mincore` probe is what settled it.

**Three fixes got the tier from 0.79x to here, and measurement found all
three.**

_The reader, worth 1.29x/0.79x._ The tier sat at 0.79x of mmap on decode until
`FileBlockIo::read_block` stopped being a single `pread`. A drive delivers its
bandwidth on queue depth: measured on this NVMe over 16-128 MB blocks, one
positioned read sustains 1.2-1.5 GB/s while the device does 2.2 GB/s at depth
2-4 (8 and 16 buy nothing). A serial reader was therefore losing to the mapping
for a structural reason — the kernel issues readahead faults in parallel for
free. One block is now split across `IO_FANOUT` concurrent positioned reads.
**Read volume, fault counts and residency policy were all unchanged** across
that fix; only bandwidth moved, which is the signature a reader-only change
should leave and the reason to believe the gain is the one claimed.

_The admission doorkeeper, worth a further 10% of bytes read._ The arena sits
under a tier that only calls down on ITS misses, and on the first pass nothing
is resident above — so admitting on the FIRST miss filled the arena with exactly
the prefix the VRAM pager then keeps resident forever, blocks that never call
down again. `INFR_PAGER_STATS` showed it plainly:
`host0: hits=50 misses=9 slots=9`, 9 slots holding 9 blocks of which only 5
could ever be hit. Admission now needs a SECOND miss, which no block the tier
above keeps ever reaches. Useful hits per pass went 5 → 9, bytes read −10.5%,
decode 0.22 → 0.24 and prefill 13.2 → 15.6.

_Auto-sizing, worth 1.6x — and the one nobody could have got by reading code._
Every figure above was taken with a budget picked by sweeping, which no user
would do. The tier now measures what the host can spare and sizes itself,
landing on 7.44 GB under this cap and within run-to-run noise of the swept
answer. Two things had to be true for that to be safe: the budget is capped at
the pageable bytes (past that it buys nothing), and the probe honours **cgroup
limits** — `/proc/meminfo` reported 54.6 GB inside an 8 GiB scope, and sizing an
anonymous arena from that figure is an OOM kill in any container.

**Before that came a fix worth 1.6x, which the first measurement is what
found.** The tier originally pinned each block in its arena and memcpy'd it to
the pinned ring, and measured 0.83 t/s decode / 54.7 t/s prefill unlimited —
0.48x and 0.50x of mmap. The cost was structural: on CPU the arena _replaces_
the mapping (the kernels read the slot directly, no copy added), but on Vulkan
the bytes must reach the ring either way, so `disk → arena → ring` is one copy
more than `page-cache → ring`. `HostPager::fill` now admits a block only while a
slot is free and, once the arena is full, reads it **straight into the ring** —
which is also the right residency call, because under a cyclic sweep the block
that just missed is the one whose next use is furthest away. Decode went 0.83 →
1.36 and prefill 54.7 → 85.8; the concurrent reader and the doorkeeper took it
from there.

**What is left is reading fewer bytes, not overlapping the reads.** This regime
is I/O-bound by orders of magnitude — roughly 12 GB read per token against tens
of milliseconds of GPU compute — so prefetch, which hides a read behind compute,
has almost nothing to hide it behind. That is why the two fixes that worked were
a faster reader and a smarter admission rule, and why the remaining items are
about volume: auto-sizing the budget (above), and a chunked prefill that
re-reads the whole model once per chunk — `ceil(prompt / ubatch)` full sweeps,
which at the 1024-row default makes a 32k prompt 32 of them. Layer-major prefill
would read it once. What is left of both is in backlog
**[`paging-optimizations`](../backlog/paging-optimizations.md)**.

_Corrected, because this document asserted otherwise._ The tier was said to be
held back by double-caching — a buffered `pread` leaving a page-cache copy of
what the arena already holds — with `posix_fadvise(DONTNEED)` ruled out because
`Gguf::open` maps the whole file. A `mincore` probe says both halves were wrong.
`DONTNEED` **does** reclaim mapped-but-untouched pages (65 536 → 0 in the
probe); only pages actually faulted THROUGH the mapping are pinned, and the tier
never touches paged ranges that way. And the fix is not needed anyway: an
anonymous arena already wins page-cache reclaim under a cap, which is what the 7
GB row above demonstrates.

**`paging.dram` is still off by default on the Vulkan path**, but the reason has
changed: the performance case is now made, and what is missing is coverage
(measured on one GPU, one drive, Linux only — the concurrent reader's speedup is
explicitly unverified on Windows, where a non-overlapped handle serializes
concurrent reads).

> Numbers are a snapshot and move with each perf slice; regenerate on your own
> hardware with `infr compare --sweep <model...>`. Results on other GPUs
> (NVIDIA, Intel Arc) and Apple Metal are wanted — please open an issue with
> your `infr bench` / `infr compare` output. Intel Arc testers: include one run
> with `INFR_DEBUG_COOPMAT=1` (the enumerated/chosen coopmat shapes), then A/B
> `INFR_TUNE=gemm.cm8=true` (opt-in 8x8x16 XMX prefill GEMM) against the
> default.

## Host reads and the staging ring: the correctness fixes (2026-12-01)

- **Host reads.** Every command buffer whose writes the host reads ends through
  `end_for_host` (`staging.rs`): one `COMPUTE_SHADER | TRANSFER` to `HOST`
  barrier (`HOST_READ`) at the end of each `one_shot` and recorder segment
  (`finish`, `finish_nowait`, `end_segment`, the work-cut rollover). One barrier
  per command buffer, none per dispatch. Raw `end_command_buffer` is left only
  in the functions where the host reads nothing back (`upload_staged_ring`,
  `tp_record_copies`), which a unit test holds in the source, site by site.
- **Staging ring.** Each ring copy ends with a `TRANSFER` to
  `COMPUTE_SHADER | TRANSFER` barrier, and opening a recorder waits for the
  ring's copies still in flight (`VulkanShared::settle_staging_ring`), so a
  recording inside a weight-load scope cannot run before a copy it may read. The
  ring is still freed when the scope ends.
- **Mapped memory.** `host_mappable` (host-visible and host-coherent) is the one
  rule: a host-accessed pooled allocation or an `alloc_vram_mapped` type that
  fails it is refused with its flags named; a device-local pooled buffer whose
  block gpu-allocator mapped on such a type is not handed out as mapped, so it
  takes the staging path. Every host-visible type on the devices measured is
  coherent, so nothing here changes on them.
- **Placement moved on purpose**, `Staging` to `Readback`: the verify logits and
  hidden state, the decode hidden-state tap and the batched prefill's logits
  (`runner/verify.rs`, `runner/prefill.rs`, `runner/decode/step.rs`), the
  denoise logits on the CPU and Metal (Vulkan's `sc_ping` pair stays `Staging`:
  the next step's kernels read it). Buffers the GPU also reads stay `Staging`:
  the paged MoE router ids (`moe_paged_ids`, read by the layer's bucket and
  expert-GEMV kernels and by the host only on the small-m split path), the
  decode feeds and ids (`dec_ids_buf`, `pos_buf`, `u_buf`, the replay `params`),
  the expert pager's ring, tape and LUT, the forced routes. Every other buffer's
  placement is unchanged.
- **Runs, per device** (AMD Windows driver; Vulkan0 = RX 7900 XTX, Vulkan1 =
  Raphael iGPU). The paging gate's seven tests and the ring-settle GPU test
  passed 8 of 8 on each device, no self-skip; after the router ids went back to
  `Staging`, `gpu_seam_tolerance_paged_experts_are_the_resident_bits` was rerun
  on both. The tolerance gate (`INFR_TOL_REFCACHE=on`) ran on Vulkan0 only: 18
  of 19, the failure pre-existing (ERNIE-21B's shipped decode differing from its
  forced-float run). Greedy output of Qwen3-1.7B over 96 tokens was
  byte-identical to `main`'s on both devices.
- **Real paged runs**, `main` (`96e01131`) and S1 each run once with the same
  command, greedy
  (`infr run --temp 0 --max-new 48 --ctx 4096 --no-think --dev <dev> <model> 'Explain how a hash map handles collisions.'`),
  the paging forced by `INFR_VRAM_LIMIT` and `INFR_CACHE`. Each log shows the
  pager or the streamer active, each answer is coherent, and S1's output is
  byte-identical to `main`'s in all four:

  | Device      | Model                           | Environment                         | Log                                           |
  | ----------- | ------------------------------- | ----------------------------------- | --------------------------------------------- |
  | RX 7900 XTX | Qwen3-30B-A3B Q4_K_M (17.3 GiB) | `INFR_VRAM_LIMIT=10g INFR_CACHE=4g` | MoE pager: 48/48 expert layers paged, 3.76 GB |
  | RX 7900 XTX | Qwen3-8B Q6_K (6.3 GiB)         | `INFR_VRAM_LIMIT=4g INFR_CACHE=1g`  | dense streaming: 144 blocks, 20 slots cached  |
  | Raphael     | Qwen3-30B-A3B Q4_K_M            | `INFR_VRAM_LIMIT=10g INFR_CACHE=4g` | MoE pager: 48/48 expert layers paged, 3.76 GB |
  | Raphael     | Qwen3-8B Q6_K                   | `INFR_VRAM_LIMIT=6g INFR_CACHE=1g`  | dense streaming: 144 blocks, 20 slots cached  |

  Refused at load by the context fit or the allocation guard, on both builds
  alike: every run with the limit and no `INFR_CACHE`, the XTX dense at 3g, and
  the Raphael MoE at 8g and dense at 3g and 4g. That refusal is fixed for
  streaming at the default context (`docs/config.md`,
  `kernels.vulkan.max_vram`); what is left is in
  [`vram-limit-stream-followups`](../backlog/vram-limit-stream-followups.md).

- **Decode cost** of the `HOST` barrier and the ring settle: tg64 at d0
  (`infr bench -p 0 -n 64 -r 3`, the default llama-bench workload), `main` and
  S1 alternated over 3 rounds under `agent-lock perf`: the mean of the rounds in
  tok/s, and the lowest and highest round (each round the average of 3 reps).
  The router ids were `Readback` in this build; they are not on the decode path
  of these dense models.

  | Device      | Model             | `main` mean (min–max)  | S1 mean (min–max)      |
  | ----------- | ----------------- | ---------------------- | ---------------------- |
  | RX 7900 XTX | Qwen3-1.7B Q4_K_M | 449.36 (447.88–452.02) | 447.99 (447.32–449.21) |
  | RX 7900 XTX | Qwen3-8B Q6_K     | 114.94 (114.30–116.11) | 115.38 (115.18–115.57) |
  | Raphael     | Qwen3-1.7B Q4_K_M | 32.48 (32.44–32.51)    | 32.44 (32.36–32.57)    |
  | Raphael     | Qwen3-8B Q6_K     | 2.50 (2.46–2.55)       | 2.51 (2.47–2.54)       |

  Every difference is under 1%, and the two arms' ranges overlap in every row.
