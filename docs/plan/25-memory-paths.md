# 25 — Memory paths: placement and upload mode, chosen per device

**Status:** planned 2026-12-01 (owner, 2026-12-01). S0 (the placement and upload
probe) is measured under the AMD Windows driver on the Raphael iGPU and the RX
7900 XTX, and under RADV on a Raphael iGPU and the RX 9060 XT and, on
2026-12-07, under Mesa ANV on an Intel Xe1 iGPU and the NVIDIA proprietary
driver on an MX550 without Resizable BAR
([vulkan-uma-memory.md](../perf/vulkan-uma-memory.md)); what it leaves is
B-UMA-PROBE-LEFT. S1 (correctness, no placement change but the `Readback` moves)
is done ("S1, as built" below); what it leaves is B-MEMPATH-S1-LEFT in the
backlog.

## Why

Where a buffer lives and how its bytes get there are not decided anywhere in
infr today. They fall out of gpu-allocator's memory-type search order plus a few
unified-memory special cases, so the same code does different things on a
discrete card with Resizable BAR, one without it, and an integrated GPU, and
says so nowhere. A read-only review of every host-device path (2026-12-01, at
`ea994aad`) found:

- No path takes a host-domain barrier before the host reads GPU-written memory
  (`download`, the `Staging` buffers the host reads, `read_pos0`). The Vulkan
  specification requires one; AMD and NVIDIA work without it.
- The staging ring's copies carry no barrier and are drained only when the
  weight-load scope ends; nothing stops a recorder in that scope from reading a
  buffer still being copied.
- Mapped memory is assumed coherent everywhere; there is no flush or invalidate.
- The ~256 MiB device-local host-visible heap (the BAR window on a card without
  Resizable BAR, memory type 2 on the Raphael iGPU) is shared, without a budget,
  by the staging ring, temporary upload staging and every `Staging` buffer. On
  the Raphael iGPU, staging placed there corrupts large uploads
  (B-IGPU-STAGED-UPLOAD-CORRUPT).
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
integrated GPU whose such heap is small until B-IGPU-STAGED-UPLOAD-CORRUPT is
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
gates are deferred until the single-GPU work is closed: B-MULTI-GPU-GAPS in the
backlog.

## Slices, in order

| #   | Slice                                                                                                                                                                                                                                            | Note                                                           |
| --- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------- |
| S0  | Probe: GPU read bandwidth and GEMV time per placement on the Raphael iGPU, upload throughput `direct` against `staged` on the RX 7900 XTX and the Raphael, data integrity in every arm, Resizable BAR detection                                  | AMD Windows, RADV, ANV (Intel Xe1) and NVIDIA (MX550) measured |
| S1  | Correctness with no change of placement: host barriers before every host read, a barrier and drain rule for the staging ring, `Staging` outputs the host reads move to `Readback`, mapped non-coherent memory refused or flushed and invalidated | first, whatever S0 finds                                       |
| S2  | `MemoryPlan`: one decision point, pinned memory types, heap accounting per heap (the double-count check on the AMD Windows driver), placements unchanged                                                                                         | shown unchanged by a placement dump on each device             |
| S3  | Axis B: `upload` = `auto`/`direct`/`staged`, detection, per-allocation fallback, staging in system RAM only; the 40 MiB round trip as a test, red today on the Raphael                                                                           | fixes the iGPU upload corruption's trigger                     |
| S4  | Axis A: `placement` = `device_local`/`system` on integrated GPUs, rows from S0, the spill folded in                                                                                                                                              |                                                                |
| S5  | Import a file mapping under `system` (zero copy from the GGUF), with its fallbacks                                                                                                                                                               | after S4 measures the allocated `system` path                  |
| S6  | The pager, dense streaming and the KV overflow through the plan: what each mode covers or skips; the dGPU KV overflow as `place(KvCache)` in system memory                                                                                       |                                                                |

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
  model larger than the card, and a dense model streamed by `INFR_VRAM_LIMIT`)
  on each device it ran on.
- The budgets the pager and the context fit read (`alloc_room`, the expert
  budget, the streaming ring size) must charge each mode's allocations to the
  heap they land in, so a mode change never makes a model page that stayed
  resident, or refuse one that fit.
- Under `system` placement on an integrated GPU, where paging has nothing to
  move, the paths turn themselves off explicitly and say so in the log, rather
  than running against memory that is already where the GPU reads it.

## S1, as built

- **Host reads.** Every command buffer whose writes the host reads ends through
  `end_for_host` (`staging.rs`): one `COMPUTE_SHADER | TRANSFER` to `HOST`
  barrier (`HOST_READ`) at the end of each `one_shot` and recorder segment
  (`finish`, `finish_nowait`, `end_segment`, the work-cut rollover). One barrier
  per command buffer, none per dispatch. Raw `end_command_buffer` is left only
  in the functions where the host reads nothing back (`upload_staged_ring`,
  `Recorder::discard`, `tp_record_copies`), which a unit test holds in the
  source, site by site.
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
  of 19, the failure pre-existing (B-ERNIE-MOE-FLOAT-BITS). Greedy output of
  Qwen3-1.7B over 96 tokens was byte-identical to `main`'s on both devices.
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
  `kernels.vulkan.vram_limit`); what is left is in B-VRAM-LIMIT-REFUSES-STREAM.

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

## Not in this plan

- Choosing which weights stay resident: plans 05, 06 and 08.
- Multi-GPU peer memory.
