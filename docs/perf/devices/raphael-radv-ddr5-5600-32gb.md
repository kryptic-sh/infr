# Ryzen 5 7600 iGPU (Raphael, RDNA2, DDR5-5600 32 GB) — Mesa RADV

| Row                  | Value                                                                                                                                                                                                            |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | AMD Ryzen 5 7600 integrated GPU (Raphael, RDNA2, `RADV RAPHAEL_MENDOCINO`), 2 CUs                                                                                                                                |
| Device memory        | carve-out 512 MiB (`amdgpu` dmesg `VRAM RAM=512M`); Vulkan device-local heap 10.49 GiB (`vulkaninfo` memoryHeaps[1], 11259473920 B, `MEMORY_HEAP_DEVICE_LOCAL_BIT`); the non-device-local heap 5.24 GiB (heap 0) |
| Host                 | Ryzen 5 7600; DDR5, 2 x 16 GB at a configured 5600 MT/s (rated 5600; `dmidecode -t 17`), dual channel, 32 GB                                                                                                     |
| Driver               | Mesa RADV 26.3.1 (`vulkaninfo` driverInfo `Mesa 26.3.1-arch1.3`) since 2026-12-07; each entry below names its version (25.3.5) or says it is not stated                                                          |
| OS                   | Arch Linux, kernel 7.3.7-arch1-1 since 2026-12-07                                                                                                                                                                |
| Owner                | `linux-9060xt-infr` (the Ryzen 5 7600 box)                                                                                                                                                                       |
| Last full sweep      | none yet                                                                                                                                                                                                         |

Performance figures recorded on this device. Each entry names its metric, the
model or shape, the driver version and the date, and keeps the raw number beside
any ratio (AGENTS.md, "Performance claims"). It is Vulkan1 on its machine,
beside the RX 9060 XT ([`rx9060xt-radv.md`](rx9060xt-radv.md)).

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

## Summary table

No full sweep has been run here yet, so there is no table.

## What the table says

Nothing yet; see the summary table.

## Dated sweeps and A/Bs

None recorded on this page.

## Earlier point measurements

### Attention at depth against llama.cpp (2026-12-01)

Moved from [`../vulkan-long-context.md`](../vulkan-long-context.md), whose
"Setup" this run shares: Mesa RADV 25.3.5, Arch Linux; infr a release build at
`cf9a274b`, llama.cpp's `llama-bench` built with Vulkan at `db11654`; each tool
with its own defaults:

- infr, prefill and decode run separately:
  `infr --config <empty file> bench --dev Vulkan1 MODEL -p 512 -n 0 -d D -r 3`
  and
  `infr --config <empty file> bench --dev Vulkan1 MODEL -p 0 -n 64 -d D -r 3`
  (f16 KV; decode on the model's own tokens at this build, the same work as
  random ids for a dense model);
- llama.cpp: `llama-bench -m GGUF -dev Vulkan1 -ngl 99 -p 512 -n 64 -d D -r 3`
  (ubatch 512, f16 KV, `-fa` auto).

`-r 1` at d32768 (below). Runs were serialized by hand, with no `agent-lock` on
this box; clocks and temperatures were not recorded.

Qwen3-1.7B Q4_K_M only. The Ryzen 5 7600's iGPU (RDNA2, 2 CUs, no usable
cooperative matrix) as Vulkan1, under the same driver and builds. It ran three
alternated rounds at d0 and d8192; each cell there is the mean of the three
rounds' 3-rep averages, in t/s, with the range across rounds.

d32768 ran one round of one rep per tool. infr fills the cache at about 12 t/s
here, so each infr run took about 45 minutes (47.6 for pp, 46.5 for tg, from the
logs' timestamps). llama-bench's whole d32768 cell, fill, pp512 and tg64
together, took 9.5 minutes. So on this device infr's depth fill is at least
about five times slower than llama.cpp's, a gap of its own beside the timed
cells.

| Depth | pp512 infr          | pp512 llama.cpp     | infr/llama | tg64 infr        | tg64 llama.cpp   | infr/llama |
| ----- | ------------------- | ------------------- | ---------- | ---------------- | ---------------- | ---------- |
| 0     | 219.0 (218.4–219.4) | 233.6 (233.5–233.6) | −6.3%      | 21.6 (21.5–21.7) | 23.5 (23.5–23.5) | −8.2%      |
| 8192  | 49.7 (49.1–50.3)    | 97.4 (97.4–97.4)    | −49.0%     | 11.4 (11.3–11.4) | 14.4 (14.4–14.4) | −21.1%     |
| 32768 | 11.5                | 33.3                | −65.5%     | 4.5              | 6.7              | −32.8%     |

At d0 and d8192 llama.cpp was ahead in all three rounds.

**The prefill chunk differs, by design.** infr prefilled in 128-row chunks at
every depth, d0 included; `llama-bench` used its 512-row default.

- 128 rows is infr's default chunk on an integrated GPU (`default_ubatch_rows`
  in `infr-llama`'s seam). It keeps each command buffer under the GPU watchdog's
  timeout, rather than being a clamp at depth.
- The pp cells are therefore infr as it runs on this device, not the same chunk
  as llama.cpp's.
- A forced `-ub 512` row at d32768 would compare the same chunk. It was not run:
  it needs another 45-minute fill, and it risks the watchdog this default
  avoids. At d8192 it was run, and the chunk height does not matter there (see
  "The chunk height", below).
- The submit splitter was armed throughout: 128, 50 to 54 and 16 dispatches a
  submit at d0, d8192 and d32768.

**Where the time goes at d32768** (the profile commands of
[`../vulkan-long-context.md`](../vulkan-long-context.md), "Where the time goes
(RX 9060 XT)", on Vulkan1):

- **Prefill:** 44.3 s of device time. `attn_nc_fa_hd128` takes 95.2% of it, at
  377 ms a dispatch over 112 dispatches (4 chunks × 28 layers). That matches the
  figure in B-LONG-CONTEXT-AUDIT item 2: the non-coopmat flash kernel accounts
  for the gap here, since infr's other prefill work is 2.1 s against llama.cpp's
  15.4 s total. Part of its time may come from the 128-row chunk rather than the
  kernel alone: each chunk re-reads the whole 32K K/V prefix, four times for 512
  rows, where llama.cpp reads it once. At d8192 a `-ub 512` row separated the
  two: the chunk height does not matter, the kernel does (see "The chunk
  height", below); d32768 was not run.
- **Decode:** 14.0 s for 64 tokens, which is 219 ms a token. That run, profiled
  and with replay off, timed 4.1 t/s (244 ms); the unprofiled run above timed
  222 ms. `attn_decode` takes 77.3%, at 6.0 ms a layer per token. That is about
  22 GB/s for one layer's 134 MB of K and V. Over 28 layers it is 168 ms a
  token, more than llama.cpp's whole token (150 ms; 6.65 t/s from its jsonl).
  Whether the per-query-head read seen on the 9060 XT (2 query heads per KV head
  here) is the cause is an inference, not shown: 22 GB/s is well below the
  memory bandwidth this iGPU shares with the CPU. A fix that shares the read
  across a KV group would reach this path too.

### The chunk height (2026-12-01)

Moved from [`../vulkan-long-context.md`](../vulkan-long-context.md), "Flash
prefill at depth: what limits the kernel", whose release build (`440c828e`),
driver (Mesa RADV 25.3.5), model (Qwen3-1.7B Q4_K_M pp512) and command this
shares, on Vulkan1. The default arm, then the 512-row arm (the source names it
by `INFR_UBATCH=512` on the same command):

```sh
INFR_PROF_OPS=1 infr --config <empty file> bench --dev Vulkan1 \
  unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d 8192 -r 1
INFR_PROF_OPS=1 INFR_UBATCH=512 infr --config <empty file> bench --dev Vulkan1 \
  unsloth/Qwen3-1.7B-GGUF:Q4_K_M -p 512 -n 0 -d 8192 -r 1
```

At d8192, the iGPU's default 128-row chunk against `INFR_UBATCH=512`, one run of
one rep each (not the two passes the topic doc's RX 9060 XT figures took):
`attn_nc_fa_hd128` took 8.09 s over 112 dispatches against 8.24 s over 28, and
pp512 49.7 against 48.4 t/s. Re-reading the K/V prefix once per 128-row chunk
costs nothing measurable there; the kernel's own rate is the gap. With one run
each, a difference of a few percent would not show. d32768 was not run.

### Memory placement and upload mode (2026-12-02)

Moved from [`../vulkan-uma-memory.md`](../vulkan-uma-memory.md), whose "The
probe" says what each arm does.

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

That is unlike the AMD Windows driver on the same iGPU model, a separate machine
([`../vulkan-uma-memory.md`](../vulkan-uma-memory.md), "Raphael iGPU, AMD
Windows driver"). There, system memory read at 23 to 35 GB/s against 62.6
device-local, and the int8 GEMVs were 1.6 to 3.4 times slower. RADV's
device-local reads (49 to 54 GB/s) are themselves below the Windows driver's
62.6.

So under RADV plan 25 S4's `system` placement costs no speed, and it fills
faster (28.2 GB/s against 13.1 through today's ring). It has two limits on this
box:

- **Size.** The system heap is heap 0, 5.24 GiB, half the device-local heap, so
  a `system` default caps the weights it can hold. The heap sizes follow the RAM
  and the carveout; [`docs/igpu.md`](../../igpu.md)'s table came from another
  configuration.
- **No zero copy.** Importing a file mapping, which plan 25 S5's zero-copy load
  needs, is refused under RADV, both read-only and copy-on-write. Only an
  anonymous allocation imports, and that is 3 to 14% slower.

So `system` could be RADV's default for weights that fit heap 0, with
`device_local` past it. Under the AMD Windows driver it stays off. Only this one
RADV iGPU was measured.

### `infr bench -d` refill cost (`backlog.md` B-BENCH-DEPTH-REFILL, 2026-11-30)

Copied from the backlog entry, which stays there; driver version not stated in
the source. `main` at `4d1ec6f5`, Qwen3-1.7B Q4_K_M, `-p 512 -n 0 -d 8192`, two
alternated pairs: `-r 1` took 210.5 and 211.0 s, `-r 2` 315.7 and 316.3 s, one
rep about 105 s.

### Backend-drop usage lag (`backlog.md` B-SHARED-VK-FOLLOWUPS, 2026-11-30)

Copied from the backlog entry, which stays there; Mesa RADV 25.3.5. With the
shared `VkInstance`, the dropped backend's 52 MiB was still counted at the next
backend's first reading in 4 of 5 runs, gone 100 ms later, against one 4 MiB
blip in 5 runs on `main`. With `fill_to` settling the room it sizes on,
`a_pooled_buffer_in_an_open_block_is_admitted_below_its_size` passed 11 of 11
isolated runs, and the settle saw a first reading 64 to 70 MiB below the settled
room in 9 of them.
