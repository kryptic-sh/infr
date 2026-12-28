# PRs 105 to 107 as tuning parameters: what is still open

2026-11-22.

**Tag:** vulkan · tuning · attention · gemv · submit · **Kind:** decision,
coverage gaps

The three PRs are the tuning parameters `gemv.kq_fma`
(`docs/kernel-tuning/gemv.md`), `attn_split.decode_min_chunk`
(`docs/kernel-tuning/attention.md`), and `queue.family`
(`docs/kernel-tuning/device-memory-submit.md`). The compute-only queue as the
default is the owner's decision; its cost on the RX 7900 XTX and what to measure
are [`compute-queue-on-linux`](compute-queue-on-linux.md).

**Not measured:** how long a submit may run on the compute-only family before
Windows resets the device (the `Vulkan1` figures of `internals/dispatch.md`
section 0d are from the universal family). The dispatch-budget probe
(`tests/dispatch_budget_probe.rs`) with `INFR_TUNE=queue.family=compute` would
measure the compute ring; on Linux it needs the RX 580.

**Decision that needs a call: the decode floor on the RX 7900 XTX.** 16 measured
faster there at depths 16, 64 and 256 and the same at 1024 and 4096 (table in
`perf/devices/rx7900xtx-amdwin.md`), so by speed alone it should be 16. It stays
64 because 16 changes decode's attention sums for every context under 2048 keys.
The RADV `infr tune check` with the floor at 16 passed
(`docs/kernel-tuning/gemv.md`, `gemv.kq_fma`). Still to do before the default
changes: the whole GPU gate with the floor at 16 alone, on the Windows driver
the speed was measured on; it was not run. To try it:
`INFR_TUNE=attn_split.decode_min_chunk=16`, which reaches the tests too, and
`infr tune check <model>` under it for one model at a time. If it is taken, a
class row in `table.toml` for
`vendor = "amd", driver = "AMD_PROPRIETARY", integrated = false` is the place,
with the table in `perf/devices/rx7900xtx-amdwin.md` as its source.

**Open on the code:** `Recorder::linear_native_routed_at`'s bf16 arm still
requires `out_f <= MAX_GROUP_COUNT_X`, which `linear_bf16_at` no longer needs
(it splits its grid); a wider one-row bf16 weight takes the generic GEMV.

**Changed on top of the PRs without the RX 580 to check them:**

- **`precise` in `native_gemv_kq_fma.comp` and its `_mrow` twin.** It was needed
  for the verify twin to be bit-identical to the decode kernel on the RX 7900
  XTX. It can only cost speed where the compiler was contracting multiply-adds.
  `kq_fma_gemv_bw` on the RX 7900 XTX: one run before and three after, single
  shapes between 15% lower and 36% higher, which is that bench's own spread from
  run to run, so no cost was established and none excluded. Not measured on GCN,
  the class the kernels are on for.
- **Decode takes the fp32 K-quant kernel ahead of the int8 GEMV at the plain
  (non-fused) `Linear` site.** As merged, `mmv_mw_choice` ran first there, so on
  a device with an int8 dot a plain decode `Linear` of 2M elements or more kept
  the int8 kernel (the fused-residual site already had the fp32 one first). PR
  107's commit message describes the order now in the tree, and its figures were
  taken in the fork; whether the merged order was ever what ran on the RX 580 is
  not known here.
- **A device that reports no facts** (the `unknown` fixture: no matrix units, no
  accelerated dot, not integrated) gets all three contributed defaults:
  `gemv.kq_fma` on, floor 16, compute-only queue. That follows the class rule;
  nothing was run on such a device.

**Not verified:**

- **The compute-only family on other drivers.** NVIDIA, Intel, and RDNA under
  RADV were not run. `VulkanBackend::pick_queue_family` refuses a family with no
  valid timestamp bits; `Vulkan0` (RX 7900 XTX) and `Vulkan1` (Raphael iGPU)
  under the AMD Windows driver report 64 for theirs, so the refusal is covered
  by its unit test only.
- **A verify batch and decode agree bit for bit only where the chunk is the
  floor.** Past 32 times the floor the chunk is `span / 32`, and a batch's rows
  share the batch's span while each decode step has its own, so the two cut
  differently. That was so before the PRs (from 2048 keys); at floor 16 it
  starts at 512 keys.
- **Static and replay decode cut differently past `floor * 1024` rows of cache
  capacity.** The replay path bakes a floor that rises with the capacity
  (`attn_chunk::baked_min_chunk`), the static path (`INFR_SEAM_REPLAY=0`, and
  every verify batch) does not. Before the PRs that began at 65537 rows; at
  floor 16 it begins at 16385, so a slow-class device with a context past 16384
  is in it. `replay_cuts_a_span_like_the_static_path` pins where the two agree.
- **`linear_f32_mo_covers_a_vocabulary_wide_output` does not fail without the
  grid split on the RX 7900 XTX**: with the kernel put back on a one-dimensional
  dispatch the driver ran 65536 workgroups anyway. The split is held by
  `elementwise_ops_split_wide_grids`, which lowers the split point; the
  vocabulary test fails when the kernel's flat-index recovery is removed.
