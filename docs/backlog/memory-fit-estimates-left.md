# What is still ESTIMATED after the measured-fit slice

2026-08-02.

**Tag:** re-measured 2026-08-04 · **Blocked on:** nothing; each item below is a
bounded piece of work, and none of them is currently causing a failure

The measured fit (`docs/internals/disk-streaming.md` §3.8, the 2026-08-04
record) stopped estimating the things the device can be ASKED about:
`reclamp_ctx_to_live_room` re-decides the window between the weight upload and
the KV allocation, against `DeviceMemory::alloc_room`. What is still predicted
at that point:

- **The activation reserve**, now re-fit to measured peaks with named MoE and
  DeltaNet terms and a 1.5x pad (`ACT_RESERVE_PAD`, sized by the worst arch
  measured — Qwen3.5-4B-MTP at 1.42x).
- **`memory.post_kv_reserve_mib`** (`docs/kernel-tuning.md`; the generic default
  is `POST_KV_DEVICE_RESERVE`) — the pipelines/descriptors the driver builds
  while recording the first forwards.

**What is left, in the order it matters.**

1. **The per-arch activation algebra is whack-a-mole, and the structural fix is
   known.** Every term in `dense_act_reserve_at` re-derives, in the seam, what
   `build_graph` (`runner/build.rs`, `runner/scratch.rs`) already declares
   exactly (`g.internal(...)`, each `batch * <width>`), plus what the Vulkan
   adapter's `pooled(...)` sites allocate. Fitting it per arch found three
   misses in one afternoon (MoE expert scratch, qwen35's DeltaNet mixer,
   qwen35's double-width `qg`) — each caught by the new warning, none by a test.
   The fix is to SUM the graph's `Internal` tensors instead of modelling them,
   which needs the graph buildable for a shape before the KV cache exists; today
   `BuildCx` is filled after the cold init, from the KV formats and window it
   settled. The pooled attention/MoE terms would still need the adapter's tier
   predicate (the old option 1).
   - **A miss by five times, 2027-01-02,** from the reporter of #248:
     Qwen3.5-0.8B Q4_K_M in `infr tune check` on a Vega 7 (RADV, Mesa 26.2.4,
     `main` `1d02bff`): 195 MiB live against a 35 MiB reserve, at
     `prefill_chunk` 512 and `ctx` 214. The short context may be what the
     estimate gets wrong; not looked into.
   - **Another miss, 2026-12-08:** Qwen3.5-0.8B Q4_K_M on the RX 9060 XT (RADV,
     Mesa 26.3.1), main `40a9d669`, `infr bench -p 2048 -n 0` (ctx 2064,
     prefill_chunk 1024) warned `activation reserve too low`: `activation_peak`
     652871808 against `reserved` 551692288 (623 against 526 MiB, 18% short
     despite `ACT_RESERVE_PAD`). A gpu-allocator 0.28 branch with the activation
     recycler (`152d34ba`, on no branch now) showed the same peak and reserve,
     weak evidence that the allocator is not the cause. As with the earlier
     misses, the warning was the only thing that caught it. It holds under heapr
     (`heapr_vulkan`, the pool now): the same command on 2026-12-23 on the same
     card under Windows (driver 26.12.1), without the unread `gate_a` tensor,
     peaked at 647 MiB against 568 MiB reserved, 14% short. This pair of figures
     cannot be compared with the 2026-12-08 one: the score tile has been priced
     at 4 bytes a score since `bf49abc7` (2 before). Dropping `gate_a` took 8
     MiB off the peak and 12 off the reserve, because the pad applies to the
     term. The measured table on `ACT_RESERVE_PAD` predates the 4-byte scores,
     so re-measure it when the reserve is next fitted. The integrated Raphael,
     at prefill_chunk 128, stayed inside it (64 of 72 MiB).
   - On a device without the 16x16x16 f16 coopmat tile the reserve drops the
     score tile but still charges the `nonfa_pv` partials such a device never
     allocates. Dropping them needs the split-K partials of short turns priced
     on their own first, which today share that room.
   - **The padded copy of a `logits` output of several rows is not priced**
     (2026-12-26, read from the code, not measured): a tiled GEMM writes it
     through `with_padded_dst`, into a padded buffer of vocabulary x rows
     (rounded up to 64) x 4 bytes beside the output itself. With 262,144 entries
     and 256 rows that is 268 MB. It concerns DiffusionGemma's canvas,
     speculative verification and prefills with several head rows.
   - CPU and Metal keep the score-tile price (`Backend::attn_score_tile`
     defaults to true) though neither allocates the tile (CPU: one score vector
     per row and head; Metal: threadgroup memory). Metal does allocate
     `rows * kv_len` for the lightning indexer, and an f16 scratch that grows
     with depth for KV types it cannot read natively, so dropping the price
     needs the KV-type condition Vulkan's override uses (2026-12-26).
2. **The resident-vs-stream decision (and streamed/MoE chunk pins) are still
   chosen pre-load, against the light weight estimate.** For dense models whose
   weights stay resident on a driver with a live memory budget, pre-load
   placement no longer pins the prefill chunk — `reclamp_ctx_to_live_room`
   chooses the chunk height (and whether KV spills) against measured free room
   once the weights are uploaded (without a live budget, placement keeps the
   pre-load pin). Placement's resident-vs-stream decision itself is still ~2%
   optimistic on weights (it self-corrects into a smaller window rather than a
   failure, so this is a context cost, not a correctness one). Whenever the
   reserve moves, re-check the rung a model settles on: gemma-3-12b went 256 →
   1024 rows at ctx 131072 in this slice (780 t/s, was 760), while gemma-4-31B's
   256 rows at d4096 and 1024 at `pp512` were re-measured in that slice and
   held.
3. **The context is ~1.5k tokens more conservative than the device strictly
   requires.** gemma-4-31B advertises 14 592 (the interim-margin build said 15
   872, and 19 021 was measured to miss by 2 MiB). The gap is
   `memory.post_kv_reserve_mib` + the allocator's own
   `memory.guard_headroom_mib` (both default 256 MiB, `docs/kernel-tuning.md`) +
   the reserve's pad. Reclaiming it means measuring the driver-side growth on
   more than one GPU first — 181 MiB is one sample, on one RADV version. The 14
   592 was measured while every estimate still added 64 rows per layer; those
   rows are gone ([`kv-estimate-left`](kv-estimate-left.md)), so the figure is a
   little higher now and was not re-measured.
4. **Every measurement here is from one 7900 XTX on RADV.** The arena-tail
   percentage, the driver-side growth and the activation peaks are all
   Mesa/RADV/discrete numbers. An Intel or NVIDIA driver could report its budget
   with different granularity, and an iGPU shares the heap with the host.
