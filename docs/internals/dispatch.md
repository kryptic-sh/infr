# How the Vulkan backend splits work into submits

A GPU that a driver's watchdog resets after a couple of seconds (about 2 s on
RADV, a Windows TDR) must never be handed one submit that runs that long. The
Vulkan backend therefore cuts a forward into segments and submits them one after
another. This page is the reference for how it does that.

**Provenance.** Everything here was read from the code at `cbc06bf3` (a static
reading by two reviews; nothing below was measured unless it says so), so a
later change to the code may have moved it. Re-read the named symbols before
relying on a detail. The GPU benches' own runner, which borrows the cut
decision, is in [`../perf/benchmarking.md`](../perf/benchmarking.md).

## How a cut works

`adapter::execute_static` cuts between ops through the pure
`crate::segment_cut(dispatches, cap, work_ns, budget, early)`, with precedence
Watchdog, then Work, then Early. It submits with `submit_nowait`, keeps at most
`MAX_INFLIGHT` (2) unwaited segments, and calls `seed_barrier` on the new
recorder (per-recorder hazard tracking is why that is mandatory).

## The work model

`WorkModel` (`work.rs`): the estimate is flops times a rate. The rate comes from
the `submit.prior_gflops` prior (8 per CU, family speedups) or from learned
samples: `record` times a dispatch whose estimate is at least budget/32, takes
the slowest of the last `TIMED_WINDOW` (4), and clamps; `calibrate` spreads a
segment's GPU time over untimed kernels. `record_dispatch` range-cuts one
over-budget tagged dispatch through its `DISPATCH_BASE` twin (`rollover`).
Segment GPU time is measured (`account_segment` returns `gpu_ns`);
`ForwardClock` is `pub(crate)`.

The estimate covers only multi-row GEMM and GEMV and `attention_prefill_nc_fa`
(`tag_gemm*` for m>1, `work_next`); `work.rs` says a decode step is never split,
timed or cut by it.

## The dispatch cap

`infr_core::initial_submit_dispatch_cap` (`backend.rs`) gives 128 on integrated
GPUs, 64 on slow discrete GPUs and 0 (unlimited) otherwise; it is ratcheted by
`observe_forward` and `next_submit_cap`. `submit_cap_from_measurement` clamps to
at least `MIN_CAP` (16).

## Budgets

The `submit.budget_ms` tuning parameter (250 ms on reset-prone devices, 500 ms
otherwise, `work::default_budget_ms`); `SUBMIT_BUDGET_NS` (250 ms) and
`SUBMIT_DANGER_NS` (1 s) are `infr-core` constants; `WATCHDOG_NS` is a
hard-coded 2 s, measured only on RADV (2.06 s) and AMD Windows TDR.

## Coverage per path

- **Prefill:** all three bounds.
- **Decode:**
  - Static walk: the dispatch cap only; rows=1 is never tagged.
  - Replay (`record_decode_replay`): cap frozen at record time, no work bound,
    no timestamps, no ratchet feedback.
  - Chained (`execute_chain`): `max_chain` reads the live cap.
- **MTP verify:** tagged.
- **Multi-GPU:** each rank's own splitter.
- **TP copies, uploads, fills, KV copies:** no bound, judged low risk.
- **Paged streaming:** cuts are counted.
- **Metal:** no splitter.

A raw `Recorder` range-cuts one heavy tagged dispatch (`record_dispatch` in
`recorder/work_cut.rs`, when not persistent and splitting is enabled) but never
closes a submit between ops. `segment_cut` is called from
`adapter::execute_static` and from the GPU bench runner
(`infr_vulkan::bench::run`).

The known gaps in this coverage are in `docs/backlog.md`:
`B-DECODE-REPLAY-FROZEN-CAP`, `B-CHAINED-DECODE-UNBOUNDED`,
`B-UNTAGGED-DISPATCH-UNBOUNDED` (on B226), `B-WORKMODEL-PRIOR-NEVER-RAISES`,
`B-SUBMIT-CAP-RATCHET-ONE-WAY`, `B-WATCHDOG-CEILING-NO-MARGIN`,
`B-DISPATCH-BASE-TWIN-PANIC`, `B-INDIRECT-STALE-WORK-TAG` and B222.
