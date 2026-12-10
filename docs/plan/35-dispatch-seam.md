# 35 — One dispatch seam for GPU benchmarks and production

**Status:** Decided 2026-12-09: option (d) on top of (a), on one shared
`Segmenter` core (see "The decision"). S1 landed as `c89654ad`; S2
(`infr_testkit::bench`) and S3 (`Recorder::finish_timed`,
`PendingSegment::wait_timed`) have landed, S4 (`infr_vulkan::bench`), S5 (every
pattern-A bench migrated) and S6 (the `bench_seam` guard), and S8
(`docs/perf/benchmarking.md`); S7 (the Metal driver) is next, waiting on a
session with a Mac.

Source: two read-only reviews on `main` at `cbc06bf3`, a survey of every GPU
benchmark and a review of production dispatch handling. Both were code reads
with no runs, except where a figure below is marked measured. The main session
spot-checked three claims against the tree: `WorkModel::calibrate` returns early
when measured is at least estimated, `health_handler` returns OK
unconditionally, and `max_decode_chain` returns `usize::MAX` at a dispatch cap
of 0.

## Why

`kq_fma_mrow_bw` reset the Raphael integrated GPU (RADV, a hang watchdog of
about 2 s). It recorded 32 dispatches of `native_mrow_q4k` on the 2560x262144
`lm_head` shape at m=2 into one raw-recorder submit. Measured on Vulkan1
(9950X3D Raphael, Mesa 26.3.1): 1, 2, 4 and 8 dispatches took 90.0, 174.1, 347.3
and 693.6 ms, so time is linear in dispatches and nothing hangs at those counts;
32 take about 2.77 s. `kq_fma` mrow costs 35.5 ms per dispatch at m=2 and 136.7
ms at m=8.

Production is not exposed: `gemv.kq_fma` defaults to `!dot_accelerated`, which
is off on this device. The interim fix (`reps_for` and `time_gbps` in
`crates/infr-vulkan/tests/kq_fma_gemv.rs`) sizes the reps from one timed
dispatch against `infr_core::SUBMIT_BUDGET_NS`.

The trigger is one bench; the cause is that each GPU benchmark decides for
itself how much work goes into one submit, and nothing checks it. Production
solved the same problem in `adapter::execute_static`, and the two never share
code.

## What exists today

### Benchmarks, by pattern

- **A: a raw `Recorder`, N dispatches in one submit, host `Instant`, best
  of 3.** It cannot cut a segment. Members: `kq_fma_gemv.rs` (`kq_fma_gemv_bw`,
  `kq_fma_mrow_bw`; interim fix), `float_gemv_bw.rs::bench` (REPS 64, probably
  safe today), `float_gemv_bw.rs::bf16_gemv_qwen3_bw` (8 reps above 128 MB, else
  64), `decode_gemv_bw.rs::decode_gemv_bw` (skips integrated GPUs outright to
  avoid this same problem), `logits_tail.rs::logits_tail_time` (REPS 64, tiny
  kernels), `bw_scan.rs::bw_scan` (one dispatch per submit).
  `examples/coopmat2_test.rs` is raw ash with per-dispatch timestamps, the only
  per-dispatch GPU timing in the tree, and has no budget.
- **B: `crates/infr-vulkan/tests/bench_support/mod.rs`**, an existing bounded
  harness (`time`, `submit`, `measure`, `batch_operations`, `Timing`,
  `Outcome`). It uses the host clock, `BATCH_BUDGET` 50 ms, `MAX_DISPATCHES` 16,
  `MAX_OPERATIONS` 16, and one op per batch on integrated GPUs. Used only by
  `small_m_bench`, `gemm_bench` and `moe_id_gemv_real_dims`. Its cold first op
  is unguarded, its window includes CPU recording, and it is per-binary
  (`mod bench_support;`).
- **C: through the production seam**: `dispatch_budget_probe.rs`,
  `work_split_parity.rs`, and `infr bench` (`seam/model.rs::bench_vulkan`,
  `bench_metal`). Safe via `execute_static`. `infr compare` shells out to
  llama-bench.
- **D: transfer and system probes** (`bandwidth_probe`, `interconnect_probe`,
  `many_backends`, `uma_probe`, `llc`): no bulk compute, not a watchdog concern.
- **E: Metal** (`gemv_bw`, `moe_bw`, `deltanet_bw`, `dispatch_overhead`): one
  graph execute per rep, host clock, no splitter, no observed hang.

Duplication: the loop "untimed run, then 3x `Instant`, then max GB/s" is in
`kq_fma_gemv.rs::time_gbps`, `float_gemv_bw.rs::bench`, `bf16_gemv_qwen3_bw`'s
`bench_n`, `decode_gemv_bw.rs::bench` and `logits_tail.rs::time`. The GB/s
arithmetic repeats in `bandwidth_probe::gbs`, `interconnect_probe::gbs`,
`bw_scan` and the Metal benches. `infr-testkit` has no timing helper.

Facts that shape a seam:

- The work estimate covers only multi-row GEMM and GEMV and
  `attention_prefill_nc_fa` (`tag_gemm*` for m>1, `work_next`); `work.rs` says a
  decode step is never split, timed or cut by it. The work budget therefore
  cannot protect m=1 GEMV benches, `quant_q8` or any untagged kernel.
- A raw `Recorder` range-cuts one heavy tagged dispatch (`record_dispatch` in
  `recorder/work_cut.rs`, when not persistent and splitting is enabled) but
  never closes a submit between ops. `segment_cut` is called only from
  `adapter::execute_static`.
- Segment GPU time is already measured (`account_segment` returns `gpu_ns`), but
  `Recorder::finish() -> Result<()>` discards it, and `ForwardClock` is
  `pub(crate)`.
- `submit_cap_from_measurement` clamps to at least `MIN_CAP` (16), which is
  wrong for a bench whose dispatches take 60 ms or more.
- A `testkit -> infr-vulkan` edge would be a dev-dependency cycle, so a
  Vulkan-specific runner has to live in `infr-vulkan`.

### Production's splitter

- **Structure of a cut.** `adapter::execute_static` cuts between ops through the
  pure `crate::segment_cut(dispatches, cap, work_ns, budget, early)`, with
  precedence Watchdog, then Work, then Early. It submits with `submit_nowait`,
  keeps at most `MAX_INFLIGHT` (2) unwaited segments, and calls `seed_barrier`
  on the new recorder.
- **Work model.** `WorkModel` (`work.rs`): estimate is flops times rate. The
  rate comes from the `submit.prior_gflops` prior (8 per CU, family speedups) or
  from learned samples: `record` times a dispatch whose estimate is at least
  budget/32, takes the slowest of the last `TIMED_WINDOW` (4), and clamps;
  `calibrate` spreads a segment's GPU time over untimed kernels.
  `record_dispatch` range-cuts one over-budget tagged dispatch through its
  `DISPATCH_BASE` twin (`rollover`).
- **Dispatch cap.** 128 on integrated (`initial_submit_dispatch_cap`), 0 on
  discrete, ratcheted by `observe_forward` and `next_submit_cap`.
- **Budgets.** The `submit.budget_ms` tuning parameter (250 ms on reset-prone
  devices, 500 ms otherwise, `work::default_budget_ms`); `SUBMIT_BUDGET_NS` (250
  ms) and `SUBMIT_DANGER_NS` (1 s) are `infr-core` constants; `WATCHDOG_NS` is a
  hard-coded 2 s, measured only on RADV (2.06 s) and AMD Windows TDR.
- **Coverage per path.**
  - Prefill: all three bounds.
  - Decode static walk: the dispatch cap only; rows=1 is never tagged.
  - Decode replay (`record_decode_replay`): cap frozen at record time, no work
    bound, no timestamps, no ratchet feedback.
  - Chained decode (`execute_chain`): `max_chain` reads the live cap.
  - MTP verify: tagged.
  - Multi-GPU: each rank's own splitter.
  - TP copies, uploads, fills, KV copies: no bound, judged low risk.
  - Paged streaming: cuts are counted.
  - Metal: no splitter.
- **Shape of the code.** `execute_static` is about 385 lines inside an
  `adapter.rs` of about 18k lines: one loop mixing the shutdown poll, the cut
  decision, submit-and-continue, `lower_e2b_gate`, paged streaming and abort.
  The cut logic exists in four places: `execute_static`, `Recorder::rollover`,
  `rotate_stream` and `record_decode_replay`. `segment_cut` is already a pure
  seam, and a `Segmenter` (budgets plus a "close and continue" helper) is
  cleanly extractable. Hard parts: per-recorder hazard tracking (why
  `seed_barrier` is mandatory), pager state keyed by recorder serial, transient
  buffers outliving pending segments, `ForwardClock` diffing backend-wide
  atomics (contamination by parallel forwards is inferred, unconfirmed), and
  decode replay using a different mechanism.

## The decision

**Decided 2026-12-09 by the owner: (d) on top of (a), on one shared core.** The
question was whether benchmarks and production share one segmenting core or stay
separate; the options considered were:

- **(a) A shared test-side harness in `infr-testkit`** (policy, stats, GB/s,
  best-of-N, `reps_for`). Guarantees: one copy of the duplicated loops, one
  place to fix them. Does not guarantee a bench stays under the watchdog: it is
  a convention. Cost: cheap. Metal: fits as is, since the harness does not touch
  a backend.
- **(b) The raw `Recorder` guards itself.** Guarantees structurally that a
  recorder submit stays bounded, but only for tagged dispatches. Cost: changes
  semantics for every raw-recorder user (parity tests, `rec.dispatches()`
  accounting) and injects barriers into timed windows; high risk for a test
  problem. Metal: no recorder there, so nothing carries over.
- **(c) A bench API on the `Backend` trait.** Guarantees the same bound on every
  backend through one entry. Cost: a pre-1.0 breaking change to the trait, and
  it either loses direct control over the kernel variant or is Vulkan-only.
  Metal: fits naturally.
- **(d) A segmented bench runner owned by the backend crate,
  `infr_vulkan::bench`.** A closure over `&Recorder`; it probes one op, segments
  by measured GPU time against `SUBMIT_BUDGET_NS` and `submit.budget_ms`,
  pipelines through `finish_nowait` and `PendingSegment::wait`, and reports
  per-segment GPU ns, dispatches, segments and `max_segment_ns`. It needs a
  small `Recorder::finish_timed() -> Result<Option<u64>>`, plus a source-scan
  guard test with an allow-list of deliberate probes, so a raw-recorder bench
  fails a test. Both timing windows are offered and labelled; the host window
  stays the default so device-page history holds. Guarantees: a bench through
  the runner cannot put more than the budget into one submit, and a raw-recorder
  bench is a test failure. Cost: a new module and a migration of every pattern A
  bench. Metal: a sibling driver over the shared policy; it needs a Mac.

**The choice.** Option (d) on top of (a), built on one shared `Segmenter` core:
the budget, the cut decision (`segment_cut`, `submit_cap_from_measurement`,
`SUBMIT_BUDGET_NS`, the `WorkModel` math), per-segment GPU time, and a "close
and continue" step in the style of `Recorder::rollover`. Production keeps its
estimate, calibrate and ratchet front-end; benchmarks get a thin measured-time
front-end. Both reviews reached this independently: the survey recommends (d) on
(a), and the production review recommends sharing the pure decision core and
does not recommend making `execute_static` itself reusable.

## Slices

The survey's order. Each slice lists what it delivers and a test that can fail
without it.

- **S1: the interim `kq_fma` fix.** Delivers `reps_for` and `time_gbps` in
  `kq_fma_gemv.rs`, sizing reps by one timed dispatch against
  `SUBMIT_BUDGET_NS`. **Landed as `c89654ad`**; the interim helpers are deleted
  in S5. Checked on the Raphael iGPU (Vulkan1, RADV): `kq_fma_mrow_bw` passes
  with no GPU reset.
- **S2: policy and stats in `infr-testkit`; `bench_support` switched to it.**
  Delivers one best-of-N, GB/s and `reps_for` implementation. Test: a unit test
  that `reps_for` returns fewer reps for a slower probe and never zero; it fails
  against a constant-reps stub.
- **S3: `Recorder::finish_timed`.** Delivers the closing segment's GPU time to
  the caller instead of discarding it. Test: a recorded segment on a queue with
  timestamps returns `Some` time, and a queue without timestamps returns `None`.
  Against the current `finish`, which returns `()`, it fails to compile.
- **S4: the `infr_vulkan::bench` runner.** Delivers probe, segment and pipeline
  with per-segment reporting. Tests: a fake-submitter unit test asserting no
  segment's time exceeds the budget (it fails without the cutting), and an
  ignored GPU test with a tiny `submit.budget_ms` asserting more than one
  segment.
- **S5: migrate the pattern A benches, one file per commit.** Drops
  `decode_gemv_bw`'s integrated skip and deletes the interim helpers. Test: the
  S6 guard, which S5's check depends on: S5's per-file check is that guard run
  with the migrated file removed from its allow-list, so it can only run once S6
  has landed (S5 and S6 land together, guard first).
- **S6: the source-scan guard test.** Delivers a test that fails when a bench
  file builds a raw `Recorder` and submits it outside the runner, with the
  deliberate probes allow-listed. Test: add a raw-recorder bench to a scratch
  file and see the guard fail; the allow-list must also be shown non-empty, so a
  pattern matching nothing cannot pass.
- **S7: the Metal driver.** Delivers the Metal sibling over the shared policy.
  Needs a Mac. Test: a Metal bench reports per-segment time through it; owed on
  that hardware.
- **S8: docs.** Updates `docs/perf/benchmarking.md` and the micro-probes list in
  `docs/perf/playbook.md`. Test: grep the docs for the helper names this plan
  removes.

## What production defects this plan touches vs leaves

The production review found twelve defects and risks. **This plan changes none
of them**; they are recorded in the backlog, each with a proposed test (none
written or run). They matter to this plan because a shared `Segmenter` core
would carry their behaviour into benchmarks: if the core is extracted, the
decisions D3 and D9 (keep or change the lower-only `calibrate`, keep or change
the one-way ratchet) should be settled first or alongside.

- D1 `B-DECODE-REPLAY-FROZEN-CAP`; D2 `B-CHAINED-DECODE-UNBOUNDED`; D3
  `B-WORKMODEL-PRIOR-NEVER-RAISES`; D4 `B-UNTAGGED-DISPATCH-UNBOUNDED`; D5 fixed
  by `3ed48167` (`/health` answers 503 once a hosted backend is poisoned); D7
  `B-DISPATCH-BASE-TWIN-PANIC`; D8 `B-WATCHDOG-CEILING-NO-MARGIN`; D9
  `B-SUBMIT-CAP-RATCHET-ONE-WAY`; D10 `B-INDIRECT-STALE-WORK-TAG`; D11
  `B-METAL-CMDBUF-ERROR-UNCHECKED`; D12 closed as a false alarm (the `sample`
  column, 4th field after `=>`, in `manifest.rs` is `KnobKey::sample` for
  env-parser tests, not a default value).
- D3 and D4 build on B226, which already records the untagged kernels and the
  lower-only design; their entries add only the cap-0 consequence and a proposed
  test. D6 is already B222 (`what the bounded GPU waits did not verify`); its
  entry already lists the paths without a dropped-work check, so it is not
  duplicated.

## Not determined

- Whether parallel forwards on one backend corrupt `ForwardClock`.
- The real hang limits on ANV and on other discrete GPUs.
- macOS compute timeouts.
- Decode replay with KV overflow to host on a discrete GPU.
- Whether a 70B decode on an integrated GPU stays under 2 s.
