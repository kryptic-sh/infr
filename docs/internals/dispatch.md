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

The adapter's `execute_static` cuts between ops through `SegmentLimits::cut`
(`segmenter.rs`, over the pure `segment_cut`), with precedence Watchdog, then
Work, then Early (the early submit: a paged forward's cadence from
`paging.early_submit_dispatches`, which doubles at every cut, or a resident
forward's one cut at `submit.early_dispatches`; `EarlySubmit`). Through
`close_and_continue` it submits with `submit_nowait`, holds at most
`MAX_INFLIGHT` unwaited segments (`InFlight`), and calls `seed_barrier` on the
new recorder (per-recorder hazard tracking is why that is mandatory).
`segmenter.rs`'s module doc says what the other cutting paths share of this and
where they differ.

## The work model

`WorkModel` (`work.rs`): the estimate is flops times a rate. The rate comes from
the `submit.prior_gflops` prior (8 per CU, family speedups) or from learned
samples: `record` times a dispatch whose estimate is at least budget/32, takes
the slowest of the last `TIMED_WINDOW` (4), and clamps; `calibrate` spreads a
segment's GPU time over untimed kernels. `record_dispatch` range-cuts one
over-budget tagged dispatch through its `DISPATCH_BASE` twin (`rollover`).
Segment GPU time is measured (`account_segment` returns `gpu_ns`);
`ForwardClock` is `pub(crate)`.

The estimate covers multi-row GEMM and GEMV, `attention_prefill_nc_fa`
(`tag_gemm*` for m>1, `work_next`) and latent attention (`Recorder::mla`, every
`mla.comp` build, at any row count). Of a decode step only latent attention is
estimated, so only it is split, timed or cut by the bound.

Latent attention's FLOPs are weighted (`work::MlaWork`). Per (row, head) the
kernel reads that head's whole `wk_b` and `wv_b`, which runs many times slower
per FLOP than the part that grows with the keys, so the first counts
`MLA_MATRIX_WEIGHT` times. A dispatch of few workgroups, a decode step's one
row, is charged as `MLA_FILL_GROUPS` of them. The keys are the mean over the
rows of what the mask lets each attend, and the family's speed-up
(`LATENT_SPEEDUP`) is under 1: the whole kernel is priced slower than the
slowest GEMV.

`Recorder::mla` lays the dispatch out as a head per `x` and a row per `y`, so a
cut falls between rows, or between heads for one row, however many (row, head)
workgroups there are; only a side past the guaranteed group count takes
`dispatch_wide`'s layout. Each range is charged an equal share of the estimate,
though in a causal prefill from position 0 the later rows attend more keys, so
its last range runs up to about twice its charge.

One dispatch, measured (2026-12-27, RADV) at 20 heads, `kv_lora_rank` 512,
`qk_nope` 192, `qk_rope` 64 and `v_head` 256, in ms, with the prior's estimate
when every row attends all the keys:

| Device     | Rows |  Keys | `mla_sg` | `mla` | Prior |
| ---------- | ---: | ----: | -------: | ----: | ----: |
| RX 9060 XT |   32 |   512 |     17.4 |  10.6 |    66 |
| RX 9060 XT |  512 |   512 |      164 |   227 |  1059 |
| RX 9060 XT |   32 |  4096 |     17.6 |  24.4 |   144 |
| RX 9060 XT |  128 |  4096 |     62.6 |  89.8 |   577 |
| RX 9060 XT |   32 | 32768 |      139 |   191 |   768 |
| RX 9060 XT |    1 |   512 |      0.9 |  0.95 |    13 |
| RX 9060 XT |    1 |  4096 |      3.3 |   7.1 |    29 |
| RX 9060 XT |    1 | 32768 |       36 |    79 |   154 |
| 2-CU iGPU  |   16 |   512 |      130 |   261 |   530 |
| 2-CU iGPU  |    4 |   512 |     37.5 |  73.4 |   212 |
| 2-CU iGPU  |    4 |  4096 |     51.4 |   121 |   461 |
| 2-CU iGPU  |    1 |   512 |     12.1 |  20.4 |   212 |
| 2-CU iGPU  |    1 | 16384 |     39.6 |  67.9 |  1317 |

**What the margin under the limit rests on.** The prior is
`submit.prior_gflops`, 8 GFLOP/s per compute unit, 2 units assumed where the
driver reports none (an Intel device `caps` has no table entry for), and the
budget is `submit.budget_ms`. A submit holds up to two budgets, so with a prior
that is right or slow it takes at most 1 s (500 ms on a reset-prone device) of
the 2 s. A prior too fast by a factor _f_ makes that _f_ times as long: from 2
(4 on a reset-prone device) a first submit, before any dispatch has been timed,
can reach the limit. In the table the prior is slow by 1.9 to 33 times, so a
device would have to run this kernel that much slower per compute unit, times 2
or 4, than the one measured. The likeliest one is an NVIDIA part counted by its
SMs, such as the MX550: its 16 SMs get half the prior of the 32-CU RX 9060 XT,
with the same budget, on a far slower chip.

At the default settings `gpu_seam_work_split_mla_default_settings` sent about
3.9 s of prefill layers without a reset on an MX550 (32 layers of 85 rows, 10
submits opened by the bound; NVIDIA 620.85.02), an Intel Xe1 (40 of 92 rows,
159; Mesa 26.3.1) and a 2-CU integrated GPU (37 of 13 rows, 18; RADV of Mesa
26.3.3). Against each layer timed alone the prior was slow by 2.7 times on the
MX550, 30 on the Xe1 and 3.9 on the integrated GPU. One row over a deep cache
was not timed on the first two. An RX 7900 XTX (RADV of Mesa 26.3.3) sent 66
layers of 512 rows, 3.2 s of them, in 17 submits.

Once something has been timed, the margin is smaller. The rate is learned per
kernel name, so a prefill that runs much faster than the prior pulls it down to
the gain floor (`max_prior_gain`: half the prior under a 500 ms budget, a third
under 250 ms), and a one-row dispatch of the same kernel is then estimated at
that rate. For a shape whose prior is exactly right, two budgets of such
estimates are 2 s of work, 1.5 s on a reset-prone device. For the one-row shapes
of the table they come to at most about 1 s on the RX 9060 XT (`mla` at 32,768
keys; about 0.5 s with `mla_sg`) and 0.15 s on the integrated GPU.

That thin margin does not last: a one-row dispatch estimated at the budget over
`WATCH_FRACTION` or more is itself timed, and the rate is the slowest of the
last `TIMED_WINDOW` samples, so one slow row raises it at once and only the
submits recorded before that sample is read back use the prefill's rate: about
`MAX_INFLIGHT` waiting ones and the one being recorded. A smaller dispatch is
never timed, but a submit of such dispatches closes less than one of them past
the budget, about half of the two budgets above.

**What the bound costs.** GLM-4.7-Flash `Q2_K` on the RX 9060 XT (2026-12-27,
`infr bench`, under `gatr perf`, 1-minute load 0.04 to 1.44, the fix against the
commit before it, runs alternated), in t/s, two runs an arm:

| Cell                              | `INFR_SUBMIT_DISPATCHES` | Without the bound | With it      |
| --------------------------------- | ------------------------ | ----------------- | ------------ |
| `-p 0 -n 64 -d 0`, last of 6 reps | 64                       | 59.42, 59.33      | 59.38, 59.30 |
| the same                          | unset                    | 57.00, 55.07      | 54.81, 54.56 |
| `-p 0 -n 32 -d 4096`, mean of 2   | 64                       | 5.04, 5.04        | 5.03, 5.03   |

With the same starting cap the decode costs nothing at depth 0 and about 0.2% at
4096 keys, where the cap had come down to 26 without the bound and 22 with it.
With the cap unset it was 2.4% lower at depth 0, inside the 3.5% between two
runs of the same build. A prefill of 512 tokens at the defaults, which reset the
card before, ran at 66.12 and 65.54 t/s (means of 3), against 65.66 and 65.10
for the commit before it at a cap of 64. Deeper decode and the integrated GPU
were not measured. For one row at 16,384 keys the prior is 33 times slow on the
integrated GPU, so by the estimate each layer is still cut in two there once a
rate is learned.

## The dispatch cap

`infr_core::initial_submit_dispatch_cap` (`backend/submit.rs`) gives 128 on
integrated GPUs, 64 on slow discrete GPUs and 0 (unlimited) otherwise; it is
ratcheted by `observe_forward` and `next_submit_cap`.
`submit_cap_from_measurement` clamps to at least `MIN_SPLIT_DISPATCHES` (16).

## Budgets

The `submit.budget_ms` tuning parameter (250 ms on reset-prone devices, 500 ms
otherwise, `work::default_budget_ms`); `SUBMIT_BUDGET_NS` (250 ms) and
`SUBMIT_DANGER_NS` (1 s) are `infr-core` constants; `WATCHDOG_NS` is a
hard-coded 2 s, measured only on RADV (2.06 s) and AMD Windows TDR.

## Coverage per path

- **Prefill:** all three bounds, and the early submit.
- **Decode:**
  - Static walk: the dispatch cap, the work bound for latent attention, the only
    op tagged at rows=1, and the early submit. A model with it always decodes by
    this walk: the replay refuses `Op::Mla` (`DecodeRefusal::NoDynKernel`), so
    it is not chained either.
  - Replay (`record_decode_replay`): tracks the decode cap it was recorded under
    and re-records when `observe_forward` ratchets it tighter; no work bound, no
    timestamps, no ratchet feedback.
  - Chained (`execute_chain`): `max_chain` reads the live cap.
- **MTP verify:** tagged.
- **Multi-GPU:** each rank's own splitter.
- **TP copies, uploads, fills, KV copies:** no bound, judged low risk.
- **Paged streaming:** cuts are counted.
- **Metal:** no splitter.

A raw `Recorder` range-cuts one heavy tagged dispatch (`record_dispatch` in
`recorder/work_cut.rs`, when not persistent and splitting is enabled) but never
closes a submit between ops. `SegmentLimits::cut` is called from the adapter's
`execute_static` and `record_decode_replay`, and from the GPU bench runner
(`infr_vulkan::bench::run`).

`Recorder::dispatch_indirect` refuses and clears any stale `work_next` tag in
release builds rather than dropping it silently.

The known gaps in this coverage are in the backlog:
[`chained-decode-unbounded`](../backlog/chained-decode-unbounded.md),
[`work-bound-gaps`](../backlog/work-bound-gaps.md) (untagged dispatches and the
never-raised prior on a cap-0 device),
[`submit-cap-ratchet`](../backlog/submit-cap-ratchet.md),
[`watchdog-ceiling-no-margin`](../backlog/watchdog-ceiling-no-margin.md),
[`dispatch-base-twin-test`](../backlog/dispatch-base-twin-test.md) and
[`bounded-gpu-waits-unverified`](../backlog/bounded-gpu-waits-unverified.md).

## The watchdog and the work bound, measured (2026-11-18 to 2026-11-22)

Recorded when the low-capability Vulkan plan (last present at `90540239`) was
closed. It brought the GCN-class fixes of issue 94 over from the KessokuNet/infr
fork, and on the way measured what a driver's watchdog resets and built the work
bound this page describes. Its diagnoses (sections 0b to 0e) and the as-built
record of S1 (the first-forward dispatch cap) and S2 (the work bound), with
their fix rounds and A/B tables, follow as the plan wrote them; "section 0x" and
"S1" to "S7" name that plan's sections and slices. The tuning parameters its
other slices became are in `docs/kernel-tuning.md`; what the work bound leaves
out is [`work-bound-gaps`](../backlog/work-bound-gaps.md).

### 0b. Reproduced locally (2026-11-18)

A first forward that stalls or loses the device reproduces on this box's
integrated GPU (`Vulkan1`, RDNA2, 2 CUs, AMD proprietary driver, initial cap
128), not through GCN's emulated dot but through a submit containing the GPU
tolerance harness's prefill head (a vocabulary-wide float GEMM over every
prefill-chunk row) with every int8 kernel off **[ran]**. Qwen3.5-0.8B Q4_K_M,
its 180-token prompt (`infr_llama::tolerance::gate::PROMPTS[2]`), configuration
`gpu-float`:

| Variant (one change each)             | Result (runs)                                                 |
| ------------------------------------- | ------------------------------------------------------------- |
| as is (cap 128)                       | stalled, one CPU core busy, killed (3/3)                      |
| `device.submit_dispatches` 16         | stalled, killed (1/1)                                         |
| `device.submit_dispatches` 8          | device lost (1/1)                                             |
| `device.submit_dispatches` 4          | completed, 16 s (4/7); stalled (3/7, the last three in a row) |
| prefill head on each chunk's last row | completed, 9 s (1/1)                                          |
| no prefill head (production graph)    | completed, 9 s (1/1)                                          |
| chunk height 32 or 64 rows            | completed, 16-17 s (2/2, 1/1)                                 |

Qwen3-0.6B completed in every variant this time, though one earlier gate run
lost the device on the same kind of run. To reproduce:

```text
INFR_DEV=Vulkan1 INFR_TOL_MODELS=qwen35-0.8b INFR_TOL_ONLY=gpu-float INFR_TOL_PROMPTS=2 \
  cargo test -p infr-llama --release --test gpu_tolerance measure_gpu_tolerance \
  -- --ignored --nocapture
```

(`INFR_TOL_SUBMIT`, `INFR_TOL_HEAD` and `INFR_TOL_UBATCH` are the knobs above.)
In the full matrix at cap 4, gemma-3-1b (and Qwen3.5 on another prompt) still
stalled; gemma completed with the head on each chunk's last row.

What is observed, and no more: on the integrated GPU a submit containing the
vocabulary-wide head stalled or lost the device at the default cap; reducing
dispatches per submit to 4 (four runs of seven), or dropping the head, made
Qwen3.5 complete; gemma still stalled at cap 4. Neither the limit nor the
mechanism is established. Qwen3.5 completing at cap 4 WITH the full head says
its head dispatch alone outlasts nothing, which fits a limit on a submit's total
work; gemma stalling at cap 4 fits a single dispatch, which neither a smaller
count nor a work budget per submit (S2) can split. A stall of minutes with one
CPU core busy is not what a driver watchdog reset looks like (that is a lost
device), and cap 8 losing the device while 16 and 128 stalled is not monotone,
so a host-side wait is not ruled out.

A second look, sampling the process's GPU-engine utilisation (`typeperf`, one
sample a second) and its CPU time **[ran]**, with the measure binary of the runs
above:

| Run (prompt 2, `gpu-float`)                    | Result                                                                                                                                            |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Qwen3.5, full head, cap 4 (3 runs)             | stalled every time: the 3D engine busy at 97-99% for 3-4 s, then idle (one blip) for the rest; CPU time +17 s in 20 s (one core spinning)         |
| Qwen3.5, full head, cap 128 (2 runs)           | the 3D engine busy for 3-4 s, then idle; once stalled to the 240 s kill, once the next `queue_submit` reported a lost device 55 s after the start |
| gemma-3-1b, full head, cap 4                   | stalled (killed at 240 s)                                                                                                                         |
| gemma-3-1b, head on last row, cap 128 (2 runs) | completed, GPU part 15.7 and 14.8 s; the 3D engine busy throughout, 12 s without a gap                                                            |
| gemma-3-1b, head on last row, cap 4            | completed, GPU part 70.6 s                                                                                                                        |

So the stall is not the host waiting correctly on a long-running dispatch: the
GPU stops working after 3-4 s, and the host then waits on a fence nothing
signals (`PendingSegment::drain` waits with no timeout), spinning a core, or
meets the lost device at its next submit. The stall and the lost device look
like two outcomes of one event, the GPU's work being cut off. A watchdog reset
would do that, but it is not confirmed **[I]**: the System event log shows no
display-driver recovery event (ID 4101) in its recent history, and a completing
run kept the engine busy for 12 s without a gap, so it is not simply the engine
being busy too long; a fault in the head's own dispatch (its output is
vocabulary times chunk rows) fits as well. Two of the cap-4 Qwen3.5 runs, one
cap-128 Qwen3.5 run and one gemma head-last run were in a quiet window; the
others overlapped another session's GPU tests, which may have run on this GPU
too. Both the stall and the loss track the full head: gemma's head on each
chunk's last row completed at the default cap, and cap 4 with the full head
stalled Qwen3.5 once in five runs. What is established: a submit containing the
full head can stop the integrated GPU after a few seconds; the head on each
chunk's last row has not done so in any run. Not established: whether one
dispatch or a submit's total is what crosses the limit. And whatever the limit,
a host wait without a timeout turns the loss into a hang that only a watchdog
outside the process ends; a bounded fence wait reporting a lost device would be
a fix of its own. _(Superseded by section 0c: the "no 4101 event" reading looked
in the wrong log, an engine reset (0x141) is recorded for these runs, and the
spinning core was a timestamp read after the reset had signalled the fence.)_

For this phase: S1's initial cap alone would not have prevented this case, which
already had one, and whether S2 would is open until the limit is known. The
tolerance tests work around it on an integrated GPU, for configurations with
every int8 knob off, with both the head on each chunk's last row and a cap of 4
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)); with
that the whole `gpu_seam_tolerance_*` set passed on `Vulkan1` in 637 s.
Production never runs that head. _(Superseded by section 0c: the reset and the
hang are now explained, and a production path without the harness hits the same
reset with a large `-u`.)_

### 0c. What cuts the work off on the integrated GPU (2026-11-18, later)

Known issue:
[A watchdog reset signals the fence and drops the work](../known-issues.md#a-watchdog-reset-signals-the-fence-and-drops-the-work).

With bounded waits in place (`device.gpu_wait_timeout_ms`, see `gpu_wait.rs`)
the reproduction of section 0b ends in an error instead of a hang, which made
more of it measurable. All runs on `Vulkan1`; the harness runs are Qwen3.5-0.8B,
prompt 2, `gpu-float`; each is listed with its run count.

**Established [ran]:**

- **An engine reset happens.** The Application log has `LiveKernelEvent` Windows
  Error Reporting entries within seconds of each failing run whose time was
  compared (the first, at 21:42, and every one from 21:53 to 22:22 local time)
  and none near the five that completed; the seven of those 21:53-22:22 entries
  that carry a bucket so far are all `LKD_0x141_Tdr:6_IMAGE_amdkmdag.sys`
  (0x141: a GPU engine timed out and was reset; the rest had not been bucketed
  when read). The same entries run through the afternoon of section 0b's
  experiments: 0b looked for event 4101 in the System log, which an engine reset
  does not write. No `TdrDelay`, `TdrDdiDelay` or `TdrLevel` is set under
  `HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` (read only), so
  Windows' defaults apply: a 2 s `TdrDelay`.
- **After the reset the fence reports signalled and the work is dropped.** With
  a trace of every wait (2 runs at the default cap): the wait on the forward
  holding the head returned success after 6.2 and 5.8 s, and the read of that
  segment's timestamps with `WAIT` then never returned: that read is the core
  spinning forever. A third traced run completed. With the timestamps read
  without waiting, every harness run that met the reset since (3 of 3 at the
  default cap, 2 of 2 at one dispatch per submit) ended in under 30 s with
  `the GPU device was lost: submitting a one-shot command buffer failed; VK_EXT_device_fault: "No fault detected"`,
  the process exited, and `infr devices` listed both GPUs afterwards.
- **It happens only with a long dispatch in flight.** The harness head is one
  `native_q6k` dispatch (a scalar-dequant float GEMM, vocabulary-wide) of about
  25 ms per chunk row. One dispatch per submit (`INFR_TOL_SUBMIT=1`), each
  dispatch timed by its own segment timestamps:

  | Chunk rows (`INFR_TOL_UBATCH`) | Runs | Head dispatch | Result                         |
  | ------------------------------ | ---- | ------------- | ------------------------------ |
  | 32                             | 1    | 0.82-0.83 s   | completed                      |
  | 64                             | 1    | 1.63 s        | completed                      |
  | 96                             | 1    | 2.44 s        | device lost at the next submit |
  | 128 (default)                  | 1    | 3.26 s        | device lost at the next submit |
  | 128, head on the last row      | 1    | under 0.064 s | completed                      |

  The head on each chunk's last row has never been reset in any run (sections 0b
  and 0c together).

- **A production path without the harness hits it.** `infr bench` of SmolLM3-3B
  Q4_K_M on `Vulkan1`, one run each: `-u 512` with the default int8 kernels
  completed (99.1 t/s, segments of about 0.97 s); `-u 512` with
  `INFR_NO_I8DOT=1`, and `-u 2048` with and without it, met the reset (each with
  `LiveKernelEvent` entries at its time). The `-u 2048` int8 run had submitted
  128-dispatch segments that ran 4.9 and 5.2 s. All three now end with the
  missing-timestamp error, for example
  `the GPU signalled a forward segment of 129 dispatches (first rope_f16_bda, last native_gemm_dp4a_q4k) complete but never wrote its closing timestamp`:
  the check fired on real hardware there, three times. In the harness runs it
  never did; there the next submit reported the lost device first. The default
  integrated chunk (`integrated_ubatch_rows`, 128 rows) with the int8 kernels on
  has not met it. Re-run on 2026-11-19 with the branch build and no other
  session on the machine, three runs each: `-u 512` with `INFR_NO_I8DOT=1` met
  the reset every time and ended in 10 to 15 s with the same error (segments of
  107 and 108 dispatches, first `embed_gather_q6k`), the process exiting and
  `infr devices` listing both GPUs after each; `-u 2048 -p 2048` with the
  default kernels COMPLETED all three times (71.8, 75.3 and 73.3 t/s), where it
  had been reset on 2026-11-18 while another session was using the machine.

**Not established [I]: the rule.** Two models fit parts of the data:

- **A fixed limit on how long one dispatch may run (about 2 s).** Explains the
  sweep above (completed at 1.63 s, reset at 2.44 and 3.26 s) and the production
  runs. Does not explain the completions: in section 0b the same 3.26 s head
  completed at cap 4 in four runs of seven, a third traced run here completed
  with it at the default cap, a gemma-3 run kept the engine busy 12 s without a
  gap, and cap 8 lost the device while caps 16 and 128 stalled.
- **A preemption timeout.** Windows asks the engine to preempt when another
  context needs it (on this box the desktop shares the integrated GPU), and
  resets it when the running work does not yield within `TdrDelay`; if this
  engine preempts only between dispatches, a long dispatch is reset only when a
  preemption request lands during it. Explains the nondeterminism and the
  completions, and fits the `-u 2048` runs completing on a quiet machine and
  being reset on a busy one (one busy run, three quiet). Not tested: nothing
  here controlled or observed the preemption requests, and the
  dispatch-versus-command-buffer granularity is not known
  (`infr_core::SUBMIT_BUDGET_NS`'s comment records a 2-CU submit reset at 2.06
  s; in the GPU gate a single 126-dispatch LFM3 forward waited 2.75 s and
  completed).

Either way, keeping every dispatch well under 2 s on this GPU avoids it, and no
submit boundary shortens a dispatch. The RX 580's limit under Linux is amdgpu's
per-job `lockup_timeout`, a different watchdog: what it counts is the reporter's
to measure (S0). _(Both measured since: sections 0d and 0e. It is a submit that
is counted, at about 2 s, on both.)_

### 0d. Which work is reset: a submit, at about 2 s (2026-11-19 and 2026-11-22)

Section 0c's open question, one dispatch or one submit, measured on `Vulkan1`.
The probe is `crates/infr-vulkan/tests/dispatch_budget_probe.rs`, which runs
only under `INFR_MEASURE=1`: one Q4_K `Op::Linear` over SmolLM3-3B's fused
gate/up shape (2048 x 22016) with the int8 kernels off, which lowers to the
per-row GEMV (`native_q4k`), about 3.0 ms per row, so the row count sets the
duration; each iteration is one execute, ten per point unless a failure ends it
(the backend is then poisoned). The registry still sets no `TdrDelay`,
`TdrDdiDelay` or `TdrLevel` under
`HKLM\SYSTEM\CurrentControlSet\Control\GraphicsDrivers` (read 2026-11-19), so
Windows' defaults apply (`TdrDelay` 2 s).

**Established [ran]:**

| One submit holding                        | Quiet machine                                                                      | Second GPU client (a Qwen3-0.6B decode bench on `Vulkan1`) |
| ----------------------------------------- | ---------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| 1 dispatch, 256 rows (0.79 s)             | not run                                                                            | 10 of 10                                                   |
| 1 dispatch, 512 rows (1.55 s)             | 10 of 10                                                                           | 10 of 10 (2.57 s wall)                                     |
| 1 dispatch, 640 rows (1.93 s)             | 10 of 10                                                                           | not run                                                    |
| 1 dispatch, 768 rows (2.3 to 2.4 s)       | lost the device after its 1st iteration, and after the 4th in a repeat (see below) | 10 of 10 (3.33 s wall)                                     |
| 1 dispatch, 896 rows (2.7 s)              | reset in its 3rd iteration                                                         | not run                                                    |
| 1 dispatch, 1024 rows (3.1 s)             | reset in its 1st iteration                                                         | not run                                                    |
| 8 independent dispatches of 128 rows      | reset in its 1st iteration                                                         | reset in its 2nd iteration                                 |
| 8 dispatches of 128 rows, barrier between | 6 completed, reset in its 7th iteration                                            | not run                                                    |
| 16 dispatches of 64 rows, barrier between | 10 of 10 (4.1 s wall)                                                              | not run                                                    |
| the same 8 x 128 rows, one submit EACH    | 10 of 10 (3.1 s)                                                                   | not run                                                    |

The quiet 512, 640 and 768 points are from 2026-11-22 (the first sweep's log of
them was not kept, and its note for 768 rows, ten of ten, did not repeat); the
rest are from 2026-11-19.

- **The watchdog counts a submit, not a dispatch.** Eight dispatches of 0.39 s
  in one submit were reset like one 3.1 s dispatch; the same eight in eight
  submits completed every time. Cutting a heavy dispatch into ranges therefore
  only helps when each range gets its own submit.
- **The limit for one submit here lies between 1.93 s (ten of ten) and 2.3 s
  (lost).** That is the default `TdrDelay` of 2 s plus whatever the driver takes
  to act on it.
- **A submit just past the limit can complete and still lose the device.** At
  768 rows the iteration that crossed the limit returned normally, with its
  closing timestamp written, after 2.3 to 2.4 s; the NEXT submit failed with a
  lost device (`LiveKernelEvent` 0x141 entries followed). So the error names the
  submit after the guilty one, which is the shape issue 94's reporter saw on the
  RX 580 (section 0e); a failure now also lists the forward segments submitted
  last with their GPU times (`gpu_wait::RecentSegment`), and here it read
  `1 dispatch (native_q4k) submitted 2.4 s earlier, ran 2.3 s on the GPU`.
- **A second GPU client did not make resets easier.** At 512 and 768 rows the
  probe completed ten times of ten with a decode bench running on the same GPU;
  the client took its share (wall time up by about a second) and the long
  dispatch was not reset, 768 rows included, which lost the device on a quiet
  machine. The preemption model of section 0c predicted the opposite.

**Not established [I]:** why barriers between dispatches inside one submit
helped (16 chained ranges completed ten times, 8 chained ones were reset once in
seven), which fits a driver that can preempt at a barrier and not inside a
dispatch, but nothing here observed preemption itself; why the second client's
presence let a 2.3 s submit through; what the 0xA1000001 entries (live dumps by
AMD's `amdfendr`, logged in runs that completed) are; and two 0x141 entries
logged during runs all of whose segments wrote their closing timestamps (the
eight-submit run, and a ten-of-ten run of 1024 rows as ranges in one submit), so
a 0x141 entry alone does not mean work was dropped.

**Heaviest dispatches by configuration** (`INFR_PROF_OPS=1` with
`INFR_PROF_OP_SHAPES=1`, one profiled forward, `infr bench -p N -u N -r 1`;
per-dispatch figures only from runs with `INFR_FULLBARRIER=1`, since without
barriers a dispatch's time lands on the next label):

| Device, model, `-u`, int8       | Heaviest single dispatches                                                                     | Largest submits        |
| ------------------------------- | ---------------------------------------------------------------------------------------------- | ---------------------- |
| `Vulkan1`, SmolLM3-3B, 128, off | per-row GEMV gate/up 2048x22016 391 ms, down 11008x2048 223 ms, 2048x2048 36 ms                | 880 ms (16 dispatches) |
| `Vulkan1`, SmolLM3-3B, 512, on  | `native_gemm_dp4a_q4k` gate/up 65 ms, down (q4_k / q6_k) 30 / 29 ms, `attn_nc_fa_hd128` 9.3 ms | 264 ms (38 dispatches) |
| `Vulkan1`, Qwen3-1.7B, 512, on  | `native_gemm_dp4a_q4k` gate/up 35 ms, down 19 / 17 ms, `attn_nc_fa_hd128` 9.2 ms (no barrier)  | 257 ms (55 dispatches) |

The per-row GEMV is the family behind the production reproduction: about 3.0 ms
per row for the SmolLM3 gate/up weight, so 1.55 s at `-u 512` and about 6.2 s at
`-u 2048` [I: linear in the rows, as the probe's points are]. In GFLOP/s, as the
work bound measures them on this GPU: the per-row GEMV 19 to 30 depending on the
weight's shape, the dp4a GEMMs about 670 to 780, the flash prefill attention
about 170. The heaviest dispatch outside the GEMMs, GEMV and attention above in
these profiles is `rope_f16`, under 4 ms.

### 0e. The RX 580 on `main`, reported (2026-11-19)

From the issue reporter's comment on issue 94 (korewaChino, RX 580, RADV on
Linux, `main` at `9151fbd2`, empty config, Qwen3-1.7B Q4_K_M). Their numbers,
not run here:

- `submit.initial_dispatches` reads 64, `matrix_units` and `dot_accelerated`
  both false. pp512 COMPLETES with the split: 238.8 t/s (`submit split/62`);
  tg128 113.2 t/s, unchanged from 112.7 on `bc9077b7`; pp2048 with `-u 2048`
  213.7 t/s (`submit split/16`).
- With `INFR_SUBMIT_DISPATCHES=0` pp512 dies every time after about 2.4 s:
  `radv/amdgpu: The CS has been cancelled because the context is lost. This context is guilty of a soft recovery`,
  and `dmesg` shows `ring gfx timeout, but soft recovered`. `modinfo -p amdgpu`
  gives `lockup_timeout` a default of 2000 ms. So on Linux the limit is amdgpu's
  job timeout, about 2 s per submit: a time limit, like the one measured in
  section 0d.
- `INFR_SUBMIT_DISPATCHES=128` and `=256` still end on `submit split/62` with
  the same throughput: the measured loop chooses the cap, and the setting only
  moves where it starts. The docs said "cap"; they now say what it does.
- The lost device surfaced on a one-shot copy after the forward and did not name
  the forward. Fixed here: see section 0d's third point.
- Their fork's prefill is 1136.1 t/s against 238.8 on the same card, from its
  `kq_fma` prefill GEMM, now on `main` from PR 112 as `gemm.kq_fma`, off by
  default (S4).

Since then `main` took the fork's compute-ring change (PR 106), now the tuning
parameter `queue.family`: `auto`, which takes a compute-only family, on every
discrete device by default, this card included, and on an integrated GPU under
the AMD Windows driver (`INFR_TUNE=queue.family=graphics` turns it off). amdgpu
documents a longer job timeout for compute rings than for the graphics ring [R:
the kernel's `lockup_timeout` parameter], so the 2 s above may no longer be the
limit that applies to that card by default. **The work bound's 2 s assumption is
unverified on the compute ring**: no reset was ever provoked there, on any
driver. The bound keeps assuming 2 s, the tighter figure, which also covers the
universal family and Windows
([`rx580-pr-parameters-open`](../backlog/rx580-pr-parameters-open.md), and
`docs/kernel-tuning/device-memory-submit.md`, `queue.family`, for what to
measure on Linux).

### S1 and S2, as built and measured (2026-11-19 to 2026-11-22)

**Status (branch `fix/vulkan-submit-bounds`, 2026-11-19).** Done beside the
slices: every host wait is bounded and a failure poisons the backend with an
error naming the submit (`device.gpu_wait_timeout_ms`). A fence signalled for
dropped work is caught ONLY on a forward segment from a non-persistent recorder
on a queue that writes timestamps, by its missing closing timestamp (section
0c); decode replays, chained decode, one-shot copies, staging copies and any
queue without timestamps are not checked, so a reset during a decode replay can
still hand back wrong logits until the next submit reports the lost device
([`bounded-gpu-waits-unverified`](../backlog/bounded-gpu-waits-unverified.md)).
**S1 done:** the fork's `a35dac2f` is cherry-picked with its message as written;
on top of it the tuning `DeviceFacts` carry `matrix_units` and
`dot_accelerated`, `DeviceFacts::slow_class` is the fork's rule, and the initial
cap is the tuning parameter `submit.initial_dispatches` (`infr tune show`: 64 on
the `rx580-gcn-radv` and `unknown` fixtures, 128 integrated, 0 elsewhere). The
brief expected only the GCN snapshot to change; adding a parameter changes all
seven (each gains that one line and a new hash, so the banner hash changes on
every device), and no other value moves in any of them; `infr tune show` on both
real GPUs against a `main` build differs only by that line (0 on the RX 7900
XTX, 128 on the integrated GPU) and the hash. Verified:
`initial_submit_cap_follows_the_device_facts` failed with the slow class removed
from the default (`left: 0, right: 64` for the GCN fixture, 2026-11-18) and
passes with it; `first_forward_split` (re-run 2026-11-19 on the final branch) on
the RX 7900 XTX cut the first prefill forward twice with `INFR_FORCE_WAVE64`
(cap 64), bit-identical to the unsplit forced run, left a single-token forward
whole, and cut nothing natively; on the integrated GPU, whose own cap of 128
applies either way, it cut once forced and once native. The GPU gate on the
branch (2026-11-19, the filter of `docs/testing/gpu-tolerance.md` plus
`mtp_head_cpu_vulkan_parity`): 652 passed on the RX 7900 XTX and 591 on the
integrated GPU (`main` at `086ebff0`: 643 and 582); with `INFR_FORCE_WAVE64=1`
on the XTX 590 passed and 1 failed, the native-device half of
`first_forward_split`, which forcing makes slow-class and which now skips under
it (re-run: both pass). The RX 580's reporter has since confirmed S1 on the card
(section 0e).

**S2 done (branch `fix/vulkan-work-budget`, 2026-11-22).** `crate::work`: the
tagged prefill GEMMs and multi-row GEMVs
([`work-bound-gaps`](../backlog/work-bound-gaps.md) names the GEMMs that are not
tagged), and the non-coopmat flash prefill attention, estimate their GPU time
before they are recorded (FLOPs over the throughput measured for that kernel in
the process, else the prior `submit.prior_gflops`, 8 GFLOP/s per compute unit,
times 8 for an accelerated int8 dot and 16 for matrix units); a dispatch
estimated past `submit.budget_ms` is cut into ranges of its workgroup grid
through a `DISPATCH_BASE` twin of its pipeline, each range in a submit of its
own; and `segment_cut` closes a submit at the next op boundary once its
estimated work reaches the budget, after the dispatch cap and before the paged
cadence. The budget is a time because the limit is (sections 0d and 0e): 250 ms,
an eighth of the 2 s, on an integrated or slow-class device, and 1000 ms (500
since the second fix round) elsewhere. Decisions are made when a forward is
recorded; a decode replay tape and a single-row forward are never cut or timed.

What ran, all on 2026-11-22 with the final binary unless said:

- **The production reproduction completes** on `Vulkan1` at default settings,
  `infr bench` SmolLM3-3B Q4_K_M, one run per process: `-u 512` with
  `INFR_NO_I8DOT=1` five of five (5.1 t/s each; 144 dispatches cut into ranges
  and 869 to 1041 work cuts in a run), `-u 2048 -p 2048` five of five (91.3 to
  91.9 t/s; 143 dispatches cut, 364 or 365 work cuts), and `-u 2048` with
  `INFR_NO_I8DOT=1`, whose gate/up GEMV is about 6 s whole, once (5.1 t/s, 811
  s; 361 dispatches cut, 3675 work cuts). No `LiveKernelEvent` entry of any code
  was logged during the three batches, and `infr devices` listed both GPUs after
  every run. An earlier build of the branch, before the last changes, had done
  the first two batches five of five as well. On `main` the first was reset in
  every run (section 0c).
- **Bit-identity under a forced budget of 1 ms** (`tests/work_split_parity.rs`
  and `attention_prefill_nc_fa_cut_is_bit_identical`), each case against the
  same graph with the bound off, on both GPUs, natively and with
  `INFR_FORCE_WAVE64=1`: the per-row GEMV on a two-dimensional and on a one-row
  grid, the dp4a K-quant and the mmq int8 GEMMs, each device's default tier
  (`native_gemm_i8cm_q4k_m`, `native_gemm_warp_q8_0_sk_ag` and
  `native_gemm_warp_f16_sk` on the RX 7900 XTX; `native_gemm_dp4a_q4k`,
  `native_gemm_mmq_q8_0` and `native_gemm_fma_f16` on the integrated GPU and
  under forced wave64) and the flash prefill attention. Running the second range
  over the first one's workgroups failed five of the six parity tests on the RX
  7900 XTX, and shortening the first range failed four.
- **Issue 94's class, simulated**
  (`..._slow_class_forward_under_the_default_budget`: wave64, no matrix kernels,
  no int8 dot, the RX 580's own prior of 288 GFLOP/s, the default budget): a
  1024-row forward over SmolLM3's feed-forward shapes on the RX 7900 XTX had two
  dispatches cut into ranges and three submits opened by the work bound in its
  first forward, bit-identical to the same forward in one submit. The GEMV there
  measured about 410 GFLOP/s, so that prior is pessimistic for the XTX; what it
  is on GCN is the reporter's to measure.
- **The prior's margin is thin for one shape.** `submit.prior_gflops` is 16 on
  the 2-CU integrated GPU; its per-row GEMV measured 29.9 GFLOP/s on a 2048 x
  22016 weight and 18.8 on 22016 x 2048 (the slow-class test's shapes). The
  budget's eighth of 2 s is what absorbs a prior that is wrong.
- **Overlapping dispatches, probed on the integrated GPU.** A timed dispatch is
  bracketed by two timestamps with no barrier before the first, so one that
  started while earlier work was still running can read short; eight independent
  GEMV dispatches in one submit read the same throughput as one alone (29.2 to
  29.9 GFLOP/s over the four probe points). A barrier before the opening stamp
  would make the reading exact at the cost of serialising those dispatches; not
  done, since it would change what a slow device runs.
- **Defaults on the fast path.** `infr tune show` against `main` differs on both
  GPUs only by the two new lines and the hash (`submit.budget_ms` 1000 and
  `submit.prior_gflops` 768 on the RX 7900 XTX, 250 and 16 on the integrated
  GPU). Qwen3-1.7B Q4_K_M at default settings on the RX 7900 XTX: no cut and no
  timed dispatch in any forward. On the integrated GPU: the dispatch cap's cuts
  as before, plus three work cuts in the first prefill forward and none after.
- **No measurable change at default settings.** `infr bench` Qwen3-1.7B Q4_K_M
  against `main` (`86f90c95`), interleaved, two file copies of each binary, the
  first copy rotating each round, nothing else running. RX 7900 XTX, twelve
  rounds: pp512 11538.68 against 11542.07 t/s (-0.03%; the two copies of one
  binary differ by 0.12% and 0.19%), tg128 469.18 against 469.28 (-0.02%; copies
  0.01% and 0.00%). A first set of six rounds read -0.21% and -0.06% with copies
  up to 0.27% and 0.10% apart. Integrated GPU, six rounds: pp512 231.03 against
  231.06 (-0.01%; copies 0.02% and 0.04%), tg128 27.02 against 27.02 (copies
  0.06% and 0.19%).
- **The unit tests fail on the old rule**: with the work arm removed from
  `segment_cut`, `the_work_cut_closes_a_heavy_segment_of_few_dispatches` fails;
  with a dispatch never cut, three of `work::tests` fail; with a prior ten times
  faster, three; with a measurement allowed to lower an estimate twice, one.
- **Gates.** The GPU gate (its filter is now written out in
  `docs/testing/gpu-tolerance.md`): 616 passed on the integrated GPU, the
  tolerance tests among them with the harness workaround removed and no table
  row changed; on the RX 7900 XTX 676 passed and 1 failed,
  `gpu_seam_golden_qwen3`. It fails with the same hash on `main` at `86f90c95`
  (the three fork PRs merged), which the gate of 2026-11-19, before them, did
  not report, so one of those PRs moved that golden on native lanes (the
  decode-attention change is the likely one [I]), not this slice; left for the
  slice that reviews those PRs. With `INFR_FORCE_WAVE64=1` on the RX 7900 XTX
  616 passed.

**S2 fix round (2026-11-22, after review).** Six findings, all on the branch:

- **A fast card kept paying for its prior.** No 14B-class dense model is in the
  cache (Qwen3-14B is not, and is past the download allowance), so SmolLM3-3B at
  `-u 4096 -p 4096` stood in on the RX 7900 XTX: about the FLOPs a forward of a
  14B model at 1024 rows has, 1875 ms of estimated work by the prior against 845
  to 877 ms of GPU time, every GEMM under the timing threshold. Before the fix
  it took one work cut in EVERY forward and learned nothing (`measured []`). Now
  a completed segment's GPU time is set against its estimate
  (`WorkModel::calibrate`): the first forward takes the one cut, its kernels
  come out at about 27100 GFLOP/s (prior 12288), and every later forward is
  estimated at about 850 ms and takes none. The correction only lowers, only
  kernels without a timed dispatch, never past `MAX_PRIOR_GAIN` from the prior,
  and never takes a segment's estimate under what it measured; a slow device's
  first forward still runs on the prior. A later, faster segment lowers again,
  because a short first forward reads close to the prior (a 64-row forward on
  the XTX: 12798 GFLOP/s) and would otherwise have fixed the estimate.
- **A bad sample latched.** A timed dispatch that read zero or short set the
  kernel's estimate to nothing for the process. Zero-time readings are dropped
  and every reading is bounded by `MAX_PRIOR_GAIN` (8: the watchdog's limit over
  the reset-prone budget).
- **The wording overpromised**: the budget is where cutting starts. A submit is
  closed at the next op boundary, so it can hold about twice the budget, and a
  dispatch has at most one range per workgroup along the cut dimension. The
  tuning parameter's description, the changelog and
  `docs/kernel-tuning/device-memory-submit.md` say so. Not every prefill GEMM is
  tagged either ([`work-bound-gaps`](../backlog/work-bound-gaps.md) names the
  ones that are not), and a batched MoE layer is one op whose expert GEMMs carry
  no estimate: Qwen3-30B-A3B at `-u 1024` on the XTX is estimated at 151 ms a
  forward and runs 270 to 288 ms. No op records several tagged dispatches
  (`quant_linear`, `float_linear` and `nc_prefill_gemm` each record one GEMM per
  `Op::Linear`, read 2026-11-22), so no op can push a submit far past the budget
  by estimate.
- **Tests outside the gate, and a silent skip.** The gate's filter was not
  written down anywhere; it is in `docs/testing/gpu-tolerance.md` now and
  selects the two ignored lib tests and `work_split_parity` (682 tests listed on
  2026-11-22). `work_split_parity` skipped, and passed, whenever a backend did
  not open, a rejected tuning key included; it now skips only with no Vulkan
  device and no `INFR_DEV`.
- **The refusal path could not be reached** and is gone, with `Split::No`. A
  kernel that cannot be cut the way its tag says (a `Flat` tag on a shader that
  reads `gl_NumWorkGroups`, a `WideGrid` kernel on a three-dimensional grid) is
  recorded whole.
- **Recorder**: a cut recorder waits for its submitted buffers before freeing
  the profiling pool they write to, and reports all of its dispatches (766 a
  forward where it said 397, SmolLM3-3B `-u 2048` on the integrated GPU); the
  cut machinery moved to `recorder/work_cut.rs` (a move, visibility aside).

What ran with the final binary, 2026-11-22. Throughput is `infr bench` against
local `main` (`7488e8fc`), interleaved, two file copies of each binary, the
first copy rotating every round, `-r 3`; "copies" is how far apart the two
copies of one binary read, `main` then branch; "load" is the busy cores of 32
sampled before each round, lowest and highest:

| Device, model, bench                      | Rounds | `main` t/s | Branch t/s | Difference | Copies       | Load         |
| ----------------------------------------- | ------ | ---------- | ---------- | ---------- | ------------ | ------------ |
| RX 7900 XTX, Qwen3-1.7B, pp512            | 12     | 11706.98   | 11701.77   | -0.04%     | 0.15%, 0.05% | 0.09 to 0.79 |
| RX 7900 XTX, Qwen3-1.7B, tg128            | 12     | 469.24     | 469.33     | +0.02%     | 0.01%, 0.02% | 0.13 to 0.50 |
| RX 7900 XTX, Qwen3-30B-A3B, pp1024        | 6      | 3563.74    | 3565.74    | +0.06%     | 0.02%, 0.31% | 0.17 to 0.50 |
| RX 7900 XTX, SmolLM3-3B, pp4096 `-u 4096` | 6      | 4562.16    | 4562.15    | -0.00%     | 0.10%, 0.19% | 0.15 to 0.38 |
| Integrated, Qwen3-1.7B, pp512             | 6      | 231.07     | 231.03     | -0.02%     | 0.01%, 0.04% | 0.22 to 0.94 |
| Integrated, Qwen3-1.7B, tg128             | 6      | 27.06      | 27.04      | -0.06%     | 0.18%, 0.31% | 0.10 to 0.51 |

- No difference in the table is larger than the spread between two copies of one
  binary. The SmolLM3 row had a third arm, the branch before this round (one
  work cut in every forward): 4566.56 t/s, +0.10% against `main`, its copies
  0.20% apart. So the cut the fix removes was not costing a measurable amount
  there; what the fix buys is that the cut count no longer depends on a prior
  nothing corrects. The integrated tg128 figures are printed to one decimal by
  the bench.
- **Cuts per forward** (`RUST_LOG=infr_vulkan=debug`): RX 7900 XTX, Qwen3-1.7B
  pp512 none (estimated 117 ms in the first prefill forward, 41 ms after,
  against 41 to 43 ms of GPU time) and Qwen3-30B-A3B none; SmolLM3-3B `-u 4096`
  one in the first forward and none after, where the branch before took one in
  each. Integrated GPU, Qwen3-1.7B pp512: three work cuts in the first prefill
  forward and none after, before and after the round.
- **The integrated GPU's reproduction** completes: SmolLM3-3B `-u 2048 -p 2048`
  three of three (72.3, 72.5 and 71.7 t/s; 72 dispatches cut and 180 work cuts a
  forward; both GPUs listed after each run), and `-u 512` with `INFR_NO_I8DOT=1`
  once (5.1 t/s; 72 dispatches cut and 432 or 434 work cuts a forward). The
  `-u 2048` throughput is not the 91 t/s recorded above: the same day it read
  between 72 and 90 with either binary (the next bullet).
- **The `-u 2048 -p 2048` run reads in two states, about 76 and about 89 t/s.**
  The first S2 run recorded 91.3 to 91.9 t/s; on 2026-11-22, later, the final
  binary read the low state (the three runs above) and so did the binary from
  before the fix round (73.6 t/s), with the same cuts per forward as the first
  run (72 dispatches cut, 180 work cuts), so the same work took longer on the
  GPU (about 28 s a forward). An interleaved A/B of the two binaries then (six
  rounds, one run each of two copies per round, `-r 1`) read 72.6 to 81.0 t/s in
  its first three rounds and mostly 87.0 to 90.3 from the fourth on, with single
  runs of either binary in the other state among them (one binary 76.7 then the
  other 87.0 in consecutive runs; three runs at 89 to 90 then one at 76.5).
  Means: 81.22 t/s after the fix round against 82.06 before, with the two copies
  of one binary 3.3% and 1.4% apart, so that set does not compare the binaries.
  Under one busy core of 32 throughout but for one round at 1.07 (Windows'
  `CompatTelRunner`). The second fix round's three runs read 73.8, 73.8 and 79.2
  t/s (its reproductions bullet below), the third with forwards of 23.2 to 26.9
  s where the other two took 27.4 to 28.4. Qwen3-1.7B `pp512` on the same GPU is
  steady (231.03 against 231.07 t/s over six rounds).
- **The GPU tests of this round** (`binary(work_split_parity)`, the two ignored
  lib tests, `test(gpu_seam_tolerance)`, `binary(first_forward_split)`): 20 of
  20 on the RX 7900 XTX (354 s) and 20 of 20 on the integrated GPU (671 s),
  native lanes; with `INFR_FORCE_WAVE64=1` the ten of them outside the tolerance
  tests passed on both. The full gate was not run in this round.
- **The unit tests fail without what they guard** (`work::tests`, each change
  made and undone): with `calibrate` doing nothing, five fail; keeping a
  zero-time sample, one; without the gain bound on a timed sample, one, and on a
  segment, one; a segment allowed to raise an estimate, one; a segment
  correcting a kernel that has a timed dispatch, two; a segment correcting a
  kernel only once, two; a timed dispatch not replacing what segments learned,
  one; a zero-time segment kept, one; the bound doubled, two.
  `work_split_parity` with a misspelt tuning key fails on the RX 7900 XTX where
  the old file passed, and fails without a device when `INFR_DEV` is set.

**S2 second fix round (2026-11-22, after a second review).** It supersedes parts
of the block above: the default budget off reset-prone devices is 500 ms, not
1000; the gain bound is derived from the budget, not a constant 8; and the
figures of the first round's table for the SmolLM3 row and the two `pp512` rows
are replaced below (its `tg128` and MoE rows were not re-run: decode is never
cut, and the MoE forward is estimated at 151 ms under either budget).

- **The last recorder of a forward was still counted short.** The first round
  fixed `PendingSegment::dispatches`; the recorder a forward ends with is
  finished by a blocking `Recorder::finish`, and `execute_static` took its open
  buffer's count. `Recorder::total_dispatches` is the whole count, and
  `work_split_parity` asserts what a forward reports: with the old line four of
  its six tests fail on the RX 7900 XTX (99 dispatches reported for 5 uncut and
  2 cut into 101 ranges, which is 104).
- **A segment's time could push an untimed kernel to the floor with no
  evidence.** `calibrate` set the measured time against the whole estimate, so a
  timed kernel latched on one slow sample made every later segment read fast and
  the correction landed on the untimed kernels. They are now corrected as if
  they had taken the whole segment, which can only err slow. Subtracting the
  timed kernels' estimate from the measured time, as review suggested, was not
  done: their rate is the slowest of a few samples, so it overstates them, and
  the overstatement would be handed to the untimed kernels as speed (a timed
  kernel estimated at 100 ms that really took 50, beside an untimed one whose
  200 ms prior is exact: measured 250 less 100 leaves 150, and the untimed
  kernel would be scaled to three quarters of its true time). Two costs. Within
  the group one factor is shared, so a kernel much slower against its prior than
  its neighbours still comes out too fast, by at most the gain bound, and only a
  timed dispatch raises it; nothing was built to provoke that on a GPU. And
  where a timed kernel carries most of a segment, the untimed ones stay on their
  priors (the SmolLM3-3B `-u 4096` forward below is estimated at 1098 ms against
  about 850 ms of GPU time).
- **The gain bound did not hold what its comment claimed.** A submit holds about
  two budgets, so a constant 8 let a full submit at the floor run 4 s on a
  reset-prone device, and it ignored the budget in use. It is now what keeps two
  budgets of floor-estimated work within the 2 s limit if the prior was exact,
  1.5 s on a reset-prone device: 3 at 250 ms, 2 at 500 ms, none above 750 or
  1000 ms. The test that re-derived the constant is replaced by one that builds
  such a submit and checks its real time, for the defaults and for budgets a
  user sets.
- **The gain bound's effect on the estimates.** On the integrated GPU the int8
  GEMMs were timed at 502 to 770 GFLOP/s before the bound and the flash prefill
  attention at 170, and the estimates now read about twice the GPU time:
  Qwen3-1.7B `pp512` 1018 to 1253 ms a forward against 510 to 594, SmolLM3-3B
  `-u 2048` 55.8 s against 27.4 to 27.6. More cuts by work, no failure and no
  throughput seen lost: SmolLM3 takes 216 work cuts a forward where it took 180,
  and Qwen3-1.7B pp512 still runs at 231.0 t/s. On the RX 7900 XTX the timed
  matrix GEMM is held at 24576 GFLOP/s (27100 to 34952 measured before the
  bound). Raising the int8 and attention priors toward what was measured would
  remove the clamp on the integrated GPU, at the price of a less pessimistic
  first forward on devices nobody measured; not done.
- **A sample was bounded on the fast side only.** An interval is now taken under
  the queue's `timestampValidBits` (across a wrap of a narrower counter it read
  as nearly 2^64 ticks), a sample is held within 64 times its prior on the slow
  side, and a timed rate is the slowest of the kernel's last four samples
  instead of the slowest ever, so one outlier is forgotten.
- **The 1000 ms budget relied on pessimism the calibration removes.** With
  estimates at real time, twice the budget was 2 s of real work. No reset of the
  RX 7900 XTX at 2 s was measured, but Windows' `TdrDelay` is not per adapter
  and the dispatch-count splitter already calls a 1 s forward dangerous on any
  device, so the default is 500 ms: a full submit of true estimates is 1 s. The
  four fixture snapshots of devices outside the reset-prone class change by that
  line and the hash (the RX 7900 XTX's two, the Arc A770's and the RTX 2080
  Ti's).
- **The dispatch-cap entry of
  [`work-bound-gaps`](../backlog/work-bound-gaps.md)** is rewritten against the
  corrected counts.

What ran with the final binary of this round, 2026-11-22. Same protocol as the
table above (`main` at `7488e8fc`, two copies of each binary, `-r 3`):

| Device, model, bench                      | Rounds | `main` t/s | Branch t/s | Difference | Copies       | Load         |
| ----------------------------------------- | ------ | ---------- | ---------- | ---------- | ------------ | ------------ |
| RX 7900 XTX, SmolLM3-3B, pp4096 `-u 4096` | 6      | 4556.24    | 4557.78    | +0.03%     | 0.03%, 0.15% | 0.21 to 0.77 |
| RX 7900 XTX, Qwen3-1.7B, pp512            | 8      | 11662.84   | 11669.40   | +0.06%     | 0.28%, 0.32% | 0.17 to 0.65 |
| Integrated, Qwen3-1.7B, pp512             | 6      | 231.09     | 230.98     | -0.05%     | 0.01%, 0.01% | 0.17 to 2.07 |

- The integrated row's difference is larger than its copies' spread, and is one
  step of what the bench prints (a tenth of a t/s); its first round was sampled
  with a browser process at 1.7 cores. Taken as it reads, the branch is 0.05%
  slower there.
- **Cuts per forward on the RX 7900 XTX** (`RUST_LOG=infr_vulkan=debug`).
  SmolLM3-3B `-u 4096`: three work cuts in the first prefill forward (estimated
  1760 ms), two in every later one (estimated 1098 ms against 846 to 849 ms of
  GPU time). The 1760 ms is the same forward as the 1875 ms "by the prior" of
  the first round: 1875 is every dispatch at its prior, and here the forward's
  later submits were recorded after its first had completed and taught the model
  its heaviest kernel, so part of it was already estimated lower [I: from the
  order of events, not traced]. The forward really runs longer than the budget,
  so one cut is owed; the second comes from the estimate standing above the real
  time: only the heaviest kernel is timed, at the bound (24576 GFLOP/s), and the
  others stay on the prior because a segment mostly made of timed work corrects
  nothing. It costs nothing measurable (the first row). Qwen3-1.7B `pp512`: none
  (estimated 117 ms, then 59 ms against 41 to 43). Qwen3-30B-A3B `-u 1024`:
  none.
- **Cuts per forward on the integrated GPU.** Qwen3-1.7B `pp512`: three by work
  in the first prefill forward, then four a forward by work or by the dispatch
  cap, where the cap alone made four before; estimates read about twice the GPU
  time (the bound of 3 holds the int8 GEMMs at 384 GFLOP/s and the attention at
  48). SmolLM3-3B `-u 2048`: 72 dispatches cut and 216 work cuts a forward, 802
  dispatches reported.
- **The integrated GPU's reproductions** complete: SmolLM3-3B `-u 2048 -p 2048`
  three of three (73.8, 73.8 and 79.2 t/s), `-u 512` with `INFR_NO_I8DOT=1` one
  of one (5.1 t/s; 72 dispatches cut and 432 or 434 work cuts a forward), both
  GPUs listed after each.
- **`INFR_PROF_OPS` across cut dispatches**, checked by one profiled run of the
  `-u 2048` reproduction: the per-op tables of the measured forward sum to
  27311.6 ms against 27266.0 ms of GPU time, with no stamp dropped. A cut
  dispatch is counted once, with all its ranges under its one label (the tables
  count 694 dispatches where the forward reports 802; the difference fits the
  extra ranges, which were not counted separately). The warm-up forwards are not
  profiled.
- **The targeted GPU tests**: 20 of 20 on the RX 7900 XTX (369 s) and on the
  integrated GPU (652 s), native lanes; the ten outside the tolerance tests also
  with `INFR_FORCE_WAVE64=1`, on both. The full gate was not run by this round.
- **The unit tests fail without what they guard** (`work::tests`, 20 tests, each
  change made and undone): `calibrate` doing nothing, six fail; the measured
  time set against timed kernels' estimates too, two; a timed kernel corrected
  by a segment, one; no gain bound on a segment, two, or on a timed sample, two;
  a segment allowed to raise, three; a zero-time segment or sample kept, one
  each; the gain fixed at 8, one; the bound sized for one budget, one; no margin
  on a reset-prone device, one; no slow-side bound, one; the slowest sample
  ever, one; the latest sample only, two; an unmasked interval, one; the default
  budget back at 1000 ms, five.

**After the third review (2026-11-22), one change of behaviour, not run on a
GPU.** The comments said that lowering a timed rate takes a window of fast
readings in a row; it took one, for a kernel's first sample. The prior now
stands in for the samples a kernel does not have yet (`WorkModel::record`), so
the claim holds from the first sample, and a first reading can no longer drop an
estimate under the timing threshold for good. A kernel's first timed sample also
puts it back at its prior until the window is full, whatever segments had made
of it. The figures above are from the binary before this: the cut counts of a
first forward may differ by the few dispatches it takes to fill a window. Host
tests only (`a_first_fast_sample_does_not_lower_an_estimate_on_its_own` fails
without it); the GPU tests and the A/B were not repeated.

What it leaves out is in the backlog
([`work-bound-gaps`](../backlog/work-bound-gaps.md)), among them: the kernels
without an estimate (some prefill GEMMs and the batched MoE expert GEMM),
recordings that cannot open submits, the overlap of timed dispatches, the
dispatch-cap loop judging a forward the work bound already cut, the two states
of the integrated GPU's SmolLM3 run, the RX 580's limit on the compute ring, and
the checks that have no test.

### What the bounded waits cost decode (2026-11-19)

Recorded 2026-11-19, when the bounded waits were measured against `main`:

**The bounded wait costs decode about 0.4%; accepted for now (2026-11-19).** A
returned error is a better failure than a hang or a killed process. Interleaved
A/B against `main` (`086ebff0`), Qwen3-1.7B Q4_K_M, six rounds each, no other
session on the machine: tg128 476.87 against 478.59 t/s on the RX 7900 XTX
(branch lower in all six rounds) and 27.20 against 27.31 on the integrated GPU
(lower in five of six); pp512 11910 against 11970 and 231.38 against 231.66
(lower in four and six of six). **The cause is the fence wait itself on AMD's
Windows driver, on both GPUs:** with the fence still on the work's own submit
but waited by `vkQueueWaitIdle` instead, decode matched `main` (XTX 478.52
against 478.28, five rounds; integrated GPU 27.31 against 27.30 with the branch
at 27.24, six rounds). On the XTX, waiting on the fence with no timeout
(475.64), spinning on `vkGetFenceStatus` for up to 5 ms first (476.45) and
waiting on a timeline semaphore (`vkWaitSemaphores`, no fence reset; 475.90) all
cost the same as the bounded wait, so it is how late the driver reports a fence
or semaphore signalled, not the timeout, the reset or a wake-up; the
device-fault extension made no difference (475.76 without it). Those four
variants ran on the XTX only.

The experiment code is not in the tree.

### The MX550's slow mode under sustained prefill (2026-12-01 to 2026-12-28)

Known issue:
[The NVIDIA MX550 drops into a slow mode under sustained prefill](../known-issues.md#the-nvidia-mx550-drops-into-a-slow-mode-under-sustained-prefill).

Device or driver behaviour, cause outside infr not pinned down; worked around by
the submit splitter, which bounds it. On the NVIDIA MX550 (TU117, proprietary
driver 620.73.04 with its GSP firmware on, 30 W power limit, runtime D3 off,
kernel 7.3.6), Qwen3-0.6B Q4_K_M, `INFR_DEV=Vulkan1`, `infr bench -p 2048 -n 0`
with
`--set kernels.vulkan.tune.gemm.kq_fma=true --set kernels.vulkan.tune.gemv.kq_fma=true`,
one forward of a process can run for 17.2 to 24.0 s of GPU busy time against 0.4
to 0.8 s, and the splitter arms. All runs were alternated under
`agent-lock perf`, on a release build of `f67c4ced` and a probe build of it:

- **Split-K, as on `main`, `-r 3`:** 10 of 15 processes.
- **The same with the partials buffer kept alive for the whole process**
  (probe): 3 of 3. So the per-forward `kq_splitk_part` allocation is not the
  trigger.
- **The same with `INFR_SUBMIT_DISPATCHES=16` from the start:** a slow rep in 3
  of 3 (the t/s are in `docs/perf/devices/mx550.md`). So a long submit is not
  the trigger either.
- **One k slice** (`gemm.kq_fma_split_k = false`): 0 of 4 at `-r 3` but 3 of 3
  at `-r 6`. Split-K brings it on sooner; it does not cause it.
- **The default int8 path, pp2048:** 0 of 3 at `-r 3` and 0 of 3 at `-r 6`. One
  `-r 6` run stalled for 6.1 s; two short processes had opened the device during
  it, and the stall started about 5 s after the second exited.
- **The default int8 path, a deep fill:** it stalled in 7 of 7 processes:
  - The command: `infr bench -p 0 -n 512 -d 4096 -r 3` (and once `-n 16 -r 1`),
    whose fill runs in 128-row chunks.
  - Settings: the default config, or the same with `gemv.kq_fma` off as well.
    That leaves nothing fp32 in the run.
  - One chunk's forward was far slower than its neighbours (the figures are in
    `docs/perf/devices/mx550.md`).
  - In the logged run the chunks after it took 1107, 491 and 326 ms before
    returning to normal.

  So the default config meets it on any long prompt; only the splitter keeps
  that bounded.

- **Decode at depth:** `-n 512 -d 4096 -r 3`, three processes each way, the row
  `nvidia-mx550-gemv-kq-fma` against `gemv.kq_fma` off. No slow rep, every
  spread 0.1 to 0.2%; the tg512 figures are in `docs/perf/devices/mx550.md`, so
  the decode row is not what brings it on.

What the slow mode looks like:

- **Per dispatch** (a probe printing each dispatch's timestamps): a heavy
  dispatch takes a whole number of quanta. The attention figures are in
  `docs/perf/devices/mx550.md`. kq_fma slices took 68.0, 135.5, 202.6 and 405.0
  ms. On the int8 path the GEMMs took 16.4, 32.9, 49.7 and 100.5 ms, steps of
  about 16.6 ms.
- **Light kernels keep their speed:** `splitk_reduce_kahan` (since removed in
  [tolerance-by-data-type](../plan/tolerance-by-data-type.md) S10) at about 120
  µs, `add`, `rmsnorm` and `silu_mul_fused`.
- **Timing:** in the one traced stall it started abruptly in the middle of a
  forward, held for about 6.5 s, then tailed off over a second or so.
- **`nvidia-smi` through it:**
  - The SM clock sits at 1785 to 1815 MHz with only the `reliability` clock
    event reason set (bit 0x400). Outside it, the clock is 1395 to 1500 MHz with
    `sw_power_cap`.
  - Power is about 29.5 W in both states. `hw_slowdown`, `hw_power_brake` and
    both thermal reasons stay off.
  - `dmon` memory utilisation is 72 to 73% against 26 to 27%, with SM at 100%.
  - `pmon` shows infr as the only process.
  - One stall happened at 68 to 71 °C, so it is not thermal.
  - The kernel log has no Xid or NVRM line in those windows.

So the GPU sits at its top clock with no throttle reason while heavy kernels
advance in fixed quanta and memory traffic triples. That looks like the device
time-slicing or stalling under its own power or firmware control, not like
anything infr records. infr opens one queue on one device, and no other thread
submits work to it when the model is resident.

- **infr walks into it at 128-row chunks (2026-12-07, driver 620.85.02):**
  Qwen3-0.6B `-p 4096 -n 0` at the 128-row chunk the post-load re-clamp picks
  was slow in 14 of 16 processes, and from about 3,300 to 3,600 prompt tokens on
  at a pinned 128 rows; at 512 rows it never was. `llama-bench` at `-ub 128` hit
  it in 1 of 3. So it is the card or driver, and the re-clamp lowering the chunk
  is what reaches it (`docs/perf/devices/mx550.md` at `357517f72`, `load@4k`).
- **Not a VRAM overcommit (2026-12-07):** peak `nvidia-smi` `memory.used` was
  1,298 MiB for infr and 1,142 MiB for `llama-bench`, of 2,048.
- **At the default chunk, one rep in three still meets it (2026-12-12, driver
  620.85.02, release `dc7c1144`):**
  `infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev Vulkan1 -p 4096 -n 0 -r 3` at
  the `ubatch 1024` the default config now picks gave 1,263.36 / 1,259.63 /
  388.78 t/s; the third is the slow mode, and the submit splitter armed in that
  process (533 dispatches, 1186 ms). Not seen again in the 2026-12-13
  re-measure: 8 of 8 default-chunk runs stayed out of it (`load@4k` is 1,237 vs
  `llama.cpp`'s 1,479 t/s, -16%, `docs/perf/devices/mx550.md` at `357517f72`).
- **The collapse again at the default chunk (2026-12-14, driver 620.85.02, run
  B):**
  `infr bench unsloth/Qwen3-0.6B-GGUF:Q4_K_M --dev Vulkan1 -p 4096 -n 0 -r 3`
  (`ubatch 1024`) lost its third timed rep in 3 of 4 runs, on both builds of the
  f16 K/V staging A/B (base `17dd0ca0`, new `a2615032`, landed on `main` as
  `e3157fa9`). Reps in t/s:

  | Build | Round 1                  | Round 2                   |
  | ----- | ------------------------ | ------------------------- |
  | base  | 1269.43, 1260.20, 385.23 | 1225.98, 1223.52, 1221.56 |
  | new   | 1428.33, 1421.44, 391.33 | 1409.24, 1405.57, 362.82  |

  `pp512` and the `gemma-3-1b-it` deep cells in the same run had no slow rep.
  The JSON's `submit_cap` tracks it: 17 (base round 1), 16 (new round 1) and 16
  (new round 2) in the three collapsed runs, 108 in the clean base round 2. 108
  is the splitter's normal re-arm from the length of a 1024-row forward
  (2026-12-13: "split every 108 to 112 dispatches"), so 16 and 17 are consistent
  with the splitter having armed on a slow forward (the stderr that would show
  the splitter arming was not kept). One run on one machine, and a correlation,
  not a cause.

- **In some cells it repeats (2026-12-28, driver 620.85.02,
  `infr compare --standard` at `1a45735d4`, llama.cpp `89a6a470`):** there it
  returned at the same rep and nearly the same speed in both rounds of a cell.
  Counted reps in t/s, round 1 and round 2: Qwen3-0.6B `pp4k@d0`, infr 1375 /
  360 / 676 and 1368 / 363 / 675; ERNIE-4.5-0.3B-PT F16 `pp4k@d0`, infr 1610 /
  209 / 623 and 1605 / 209 / 623, llama.cpp 2047 / 100 / 338 and 2038 / 100
  / 338. Not every time: llama.cpp's Qwen3-0.6B cell read 1406 / 1406 / 1402 and
  then 1408 / 1405 / 85; infr's `gemma-3-1b-it` `pp8k@d0` read 482 / 1844 / 1159
  and then 388 / 1816 / 1816, and its `pp512@d16k` had no slow rep in round 1
  and one at 155 in round 2.

- **Some 16k cells have slow reps in infr only (2026-12-28, driver 620.85.02):**
  in the sweep at `1a45735d4`, `pp512@d16384` of ERNIE F16 and of
  Ternary-Bonsai-2-2B `PTQ1_0` had slow reps in infr and none in llama.cpp
  (`PQ2_0`'s had slow first reps, which the figure leaves out). Each cell then
  had eight runs of 8 reps under `gatr perf`, infr's and llama.cpp's
  (`89a6a470`, the fork `ba8becb` for Bonsai-2), with `nvidia-smi` sampled every
  250 ms:
  `infr bench <gguf> --dev Vulkan1 -p 512 -n 0 -d 16384 -r 8 --rep-pause-ms <82.0 ERNIE, 64.9 Bonsai-2>`.
  Each cell's order was: infr plain, infr with `INFR_PROF_VRAM=1`, infr with
  `--ubatch 512`, llama.cpp twice, then infr's three the other way round.
  - ERNIE: 9 of infr's 48 reps ran under half of its fastest (115 to 129 t/s
    against 417 to 428), two more at 347 and 349; none of llama.cpp's 16 was
    slow (434 to 436).
  - Bonsai-2: at the default chunk 3 of 32 reps ran at 155 to 170 t/s and 3 more
    at 349 to 353, against up to 613; none of llama.cpp's 16 was slow (261 to
    265).
  - **Not VRAM pressure:** of the card's 1,696 MiB free, infr had at most 1,180
    MiB in use on ERNIE and 790 on Bonsai-2, llama.cpp 1,383 and 1,235.
  - **Not opening memory blocks:** at `5aa099387`, a default ERNIE forward
    opened one block (25 of 28 logged forwards; inferred to be the activation
    arena, which at 32 MiB or more is dedicated and never retained). With
    `memory.act_arena=false`, `memory.block_min_mib=256` and
    `memory.retain_mib=512` none of 28 opened one, and 8 of 32 reps still ran
    under half, against 2 of 32 (plus 4 at 338 to 353 t/s) at the default. An
    earlier set at the default, same binary and cell, had 8 of 32 under half
    (121 to 128): the share varies that much between sets.
  - **Not a clock drop:** the SM clock rises in the slow phases, from about
    1,300 MHz to about 1,750, and memory utilisation from about 11% to 70% on
    ERNIE and from about 30% to 90% on Bonsai-2. The clock event reason is
    almost always `sw_power_cap` in both phases, not `reliability` alone as in
    the traces above.
  - **The chunk does not decide it for ERNIE:** 6 of 32 reps under half at 1024
    rows, 3 of 16 at 512. Bonsai-2 had no slow rep in 16 at 512, but both those
    runs had the long high-memory phase during the depth fill (about 12 s, from
    18 to 19 s in), so this does not show that the chunk avoids it.
  - **Rhythm:** ERNIE's high-memory phases (memory utilisation 45% or more; 60%
    for Bonsai-2) last 1 to 8 s and begin 7 to 12 s apart (one gap of 4 s), the
    first 10 to 12 s after the start; Bonsai-2's first begins 17 to 20 s in and
    lasts 12 to 18 s. The slow reps fall in these phases by time. In the
    `INFR_PROF_VRAM=1` runs the per-forward timestamps also put the slow
    forwards inside them: Bonsai-2's first phase is one fill forward of about
    17.9 s, and ERNIE has fill forwards of up to 7.5 s.

  Whether this is the mode above is open. The same forward takes several times
  as long, but the clock and memory use do not mark it (llama.cpp holds about
  1,770 MHz and 74% on ERNIE with no slow rep), and the throttle reason differs.
  Not tried: submits cut differently
  ([ERNIE item](../backlog/ernie-f16-mx550-prefill.md)).

- **`gemm.kq_fma_split_k`** was first written to avoid this. One slice stalls
  too, so it does not fix the slow mode. It landed anyway, default on
  everywhere, as the one-slice variant behind its parameter for hardware where
  one slice wins (the owner's decision, 2026-12-01).
