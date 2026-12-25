# 25 — Memory paths: placement and upload mode, chosen per device

**Status:** planned 2026-12-01 (owner, 2026-12-01). S0 (the placement and upload
probe) is measured under the AMD Windows driver on the Raphael iGPU and the RX
7900 XTX, and under RADV on a Raphael iGPU and the RX 9060 XT and, on
2026-12-07, under Mesa ANV on an Intel Xe1 iGPU and the NVIDIA proprietary
driver on an MX550 without Resizable BAR
([vulkan-uma-memory.md](../perf/vulkan-uma-memory.md)); what it leaves is
[`uma-probe-left`](../backlog/uma-probe-left.md). S1 (correctness, no placement
change but the `Readback` moves) is done ("S1, as built" below); what it leaves
is [`memory-path-s1-left`](../backlog/memory-path-s1-left.md) in the backlog. S2
(`MemoryPlan`), S3 (`memory.upload` = `auto`/`direct`/`staged`, ReBAR direct
weight upload, per-allocation fallback, and system-RAM-only staging), and S4
(`memory.placement` = `auto`/`device_local`/`system` on integrated GPUs, RADV
RDNA2 `system` row, UMA spill folded into `MemoryPlan`, and
paging/streaming/host tier disabled under `system`), S5
(`VK_EXT_external_memory_host` file-mapping import under
`memory.placement=system` with per-allocation fallback), and S6 (remaining KV
overflow, UMA spill, and probe memory-type lookups folded into `MemoryPlan`) are
implemented.

## Why

Where a buffer lives and how its bytes get there are not decided anywhere in
infr today. They fall out of gpu-allocator's memory-type search order plus a few
unified-memory special cases, so the same code does different things on a
discrete card with Resizable BAR, one without it, and an integrated GPU, and
says so nowhere. A read-only review of every host-device path (2026-12-01, at
`ea994aad`) found:

- The ~256 MiB device-local host-visible heap (the BAR window on a card without
  Resizable BAR, memory type 2 on the Raphael iGPU) is shared, without a budget,
  by the staging ring, temporary upload staging and every `Staging` buffer. On
  the Raphael iGPU, staging placed there corrupts large uploads
  ([`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md)).
- GPU-written outputs the host reads are allocated as `Staging` (uncached,
  possibly across PCIe) instead of `Readback`.
- With Resizable BAR, a weight load copies host → VRAM ring → VRAM arena: two
  copies where one write would do. There is no Resizable BAR path at all.
- On an integrated GPU, buffers already spill into a mapped system-memory type
  once the device-local heaps fill, so a zero-copy placement half exists, keyed
  on heap fullness rather than a policy; the dGPU KV overflow is a second
  mechanism for the same thing.
- The AMD Windows driver lists the Raphael iGPU's 256 MiB window as a third,
  device-local heap beside a 31.56 GiB device-local one (S0); with Resizable BAR
  the RX 7900 XTX has no separate one. On an integrated GPU `vram_info` counts
  every heap, the window included; whether that overstates what weights can use
  is S2's check.

The owner's direction: two independent settings, each detected and each
forceable through a tuning parameter, with every path kept, so devices and
drivers where one path loses can take the other.

## Design

**Axis A, placement (integrated GPUs only).**

| Value          | Weights, KV and arenas live in                                                |
| -------------- | ----------------------------------------------------------------------------- |
| `device_local` | the device-local heap; bytes are copied in (today)                            |
| `system`       | host-visible system memory the kernels read directly (allocated, or imported) |

`system` may import a file mapping (`VK_EXT_external_memory_host`) for true zero
copy, falling back per allocation to allocated system memory plus a memcpy when
the extension, the handle type, the alignment
(`minImportedHostPointerAlignment`) or the size limit does not allow it. Under
`system` the pager, dense streaming and the host tier have nothing to move. The
default comes from a tuning-table row per device and driver.

**Axis B, upload mode (any device-local placement: every discrete card, and an
integrated GPU under `device_local`).**

| Value    | How bytes reach a device-local buffer                                                |
| -------- | ------------------------------------------------------------------------------------ |
| `direct` | the CPU writes through a mapping of a device-local host-visible type (Resizable BAR) |
| `staged` | the CPU writes system-RAM staging, the GPU copies it (no Resizable BAR, or forced)   |

`auto` picks `direct` where a device-local host-visible heap can hold the
allocation within its budget (Resizable BAR: that heap is about the size of
VRAM), and `staged` otherwise, per allocation. `staged` never puts its staging
in the small device-local host-visible heap. No row enables `direct` on an
integrated GPU whose such heap is small until
[`igpu-staged-upload-corrupt`](../backlog/igpu-staged-upload-corrupt.md) is
understood.

**One decision point.** A `MemoryPlan`, resolved once when the device opens,
answers every allocation: memory type, whether it is mapped, and its upload
mode. It pins memory types itself instead of relying on gpu-allocator's search
order, charges each allocation to the heap it actually lands in, and replaces
`uma_overflow_type`, `host_overflow_type` and the scattered `Location` choices.

**Per device (owner, 2026-12-02).** The `MemoryPlan` is resolved per device:
several models sharing one card (`infr multi`, plan 18's manager) share that
card's plan, and models spread over several GPUs (tensor or expert parallel,
layers split across devices) take each device's own. Multi-GPU and shared-card
gates are deferred until the single-GPU work is closed:
[`multi-gpu-modes-missing`](../backlog/multi-gpu-modes-missing.md) in the
backlog.

## Slices, in order

| #   | Slice                                                                                                                                                                                                                                            | Note                                                           |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| S0  | Probe: GPU read bandwidth and GEMV time per placement on the Raphael iGPU, upload throughput `direct` against `staged` on the RX 7900 XTX and the Raphael, data integrity in every arm, Resizable BAR detection                                  | AMD Windows, RADV, ANV (Intel Xe1) and NVIDIA (MX550) measured |
| S1  | Correctness with no change of placement: host barriers before every host read, a barrier and drain rule for the staging ring, `Staging` outputs the host reads move to `Readback`, mapped non-coherent memory refused or flushed and invalidated | first, whatever S0 finds                                       |
| S2  | `MemoryPlan`: one decision point, pinned memory types, heap accounting per heap (the double-count check on the AMD Windows driver), placements unchanged                                                                                         | done                                                           |
| S3  | Axis B: `upload` = `auto`/`direct`/`staged`, detection, per-allocation fallback, staging in system RAM only; the 40 MiB round trip as a test, red today on the Raphael                                                                           | done (fixes the iGPU upload corruption's trigger)              |
| S4  | Axis A: `placement` = `device_local`/`system` on integrated GPUs, rows from S0, the spill folded in                                                                                                                                              | done                                                           |
| S5  | Import a file mapping under `system` (zero copy from the GGUF), with its fallbacks                                                                                                                                                               | done                                                           |
| S6  | The pager, dense streaming and the KV overflow through the plan: what each mode covers or skips; the dGPU KV overflow as `place(KvCache)` in system memory                                                                                       | done                                                           |

Each slice states, per device it ran on, which placement and upload mode every
buffer class took, and keeps output bit-identical: these slices move bytes, not
arithmetic.

**Paging must not break (owner, 2026-12-01).** Streaming any model on any
hardware is a standing goal, and these paths sit under it. Every slice keeps the
MoE expert pager, dense layer streaming, layer-major prefill, the host tier and
the KV overflow working in every combination of placement and upload mode it
adds:

- The pager's ring halves are reused only after the earlier segment's fence,
  whatever mode wrote them; a `direct` slot is still a slot the GPU may be
  reading.
- Paged output stays bit-identical to resident, and the streamed paths to
  resident and CPU. The gate for each slice runs, under each mode it adds,
  forced where the device's default is another:
  `gpu_seam_tolerance_paged_experts_are_the_resident_bits`,
  `gpu_seam_dense_stream_matches_resident_and_cpu`,
  `gpu_seam_dense_stream_prefill_matches_resident`,
  `gpu_seam_dense_stream_host_tier_matches_resident`,
  `streamed_float_decode_matches_resident`,
  `streamed_float_prefill_matches_resident`,
  `streamed_float_prefill_matches_resident_with_float_coopmat`,
  `streamed_float_prefill_matches_resident_with_coopmat_fresh_acc` and
  `streamed_quant_takes_the_resident_kernels`, plus one real paged run (an MoE
  model larger than the card, and a dense model streamed by `INFR_MAX_VRAM`) on
  each device it ran on.
- The budgets the pager and the context fit read (`alloc_room`, the expert
  budget, the streaming ring size) must charge each mode's allocations to the
  heap they land in, so a mode change never makes a model page that stayed
  resident, or refuse one that fit.
- Under `system` placement on an integrated GPU, where paging has nothing to
  move, the paths turn themselves off explicitly and say so in the log, rather
  than running against memory that is already where the GPU reads it.

## Not in this plan

- Choosing which weights stay resident: the closed plans 05, 06 and 08.
- Multi-GPU peer memory.
