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

**Decode's own cap.** Where that start is the derived 0 (`separate_decode_cap`:
a discrete device outside the slow class, nothing configured or tuned), decode
has a second cap, also 0 at first. A forward tunes the cap of its own phase
only, and decode is a graph whose every `Linear` takes one row, so a slow
prefill leaves decode whole. An MTP verify batch, or any other forward of two
rows or more, uses prefill's. Every other device has one cap for both, or the
slow-class seed's exemption.

Nearly all decode is replayed, and a recording holds no timestamps, so a replay
is timed on the host, from its submit (the queue's lock taken) to the end of its
wait (`observe_replay`), and judged per step. Another process on the card can
lengthen that, and the cap never recovers, so once armed only a step that is
itself past `SUBMIT_DANGER_NS` lowers it. When the cap falls, the recording is
made again under it (`submit_cap_current`).

**The chain's time bound.** A chain is one submit of several steps, so on a
device with decode's own cap it holds as many as fit in half of
`SUBMIT_DANGER_NS` at the pace of the last replay (`chain_steps`): the whole
shipped chain of 8 up to 62 ms a step, 3 at 130 ms, none at 300 ms. The pace is
no ratchet: one slow step shortens the next chain only. It is kept with the KV
cache's buffer object (`VkBuffer::pace`), since slots that share a backend
differ in depth and in where their caches lie, and it is trusted up to twice the
depth it was measured at, a depth under 1,024 counting as 1,024. Where no pace
speaks for the depth the chain is declined and one step runs alone, which is the
new pace: once for a new cache, and again after such a jump. A step has a fixed
part and one that grows with the depth, so at twice the depth it takes at most
twice as long, and the longest planned chain about 1 s, half of the watchdog's
time. A device with one cap for both has no such bound: its chains end when the
cap arms, and a slow-class card, whose seed spares decode, chains without a
bound until then.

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
    and re-records when that cap falls; no work bound and no timestamps. Only a
    cap of decode's own is fed by replays, timed on the host.
  - Chained (`execute_chain`): one step once decode's cap has armed; with a cap
    of decode's own, otherwise cut to the pace of the KV cache (above).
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
[`watchdog-ceiling-no-margin`](../backlog/watchdog-ceiling-no-margin.md),
[`dispatch-base-twin-test`](../backlog/dispatch-base-twin-test.md) and
[`bounded-gpu-waits-unverified`](../backlog/bounded-gpu-waits-unverified.md).

## The watchdog and the work bound, measured (2026-11-18 to 2026-11-22)

Recorded when the low-capability Vulkan plan (last present at `90540239`) was
closed. It brought the GCN-class fixes of issue 94 over from the KessokuNet/infr
fork, and on the way measured what a driver's watchdog resets and built the work
bound this page describes. Its diagnoses (sections 0b to 0e) and a summary of
the as-built invariants and measurements for S1 (the first-forward dispatch cap)
and S2 (the work bound) follow; "section 0x" and "S1" to "S7" name that plan's
sections and slices. The tuning parameters its other slices became are in
`docs/kernel-tuning.md`; what the work bound leaves out is
[`work-bound-gaps`](../backlog/work-bound-gaps.md).

### 0b. Reproduced locally (2026-11-18)

A first forward that stalls or loses the device reproduced on `Vulkan1` (RDNA2,
2 CUs, AMD proprietary driver, initial cap 128) through a submit containing the
GPU tolerance harness's vocabulary-wide float prefill head on Qwen3.5-0.8B
`Q4_K_M` (`gpu-float`). The GPU stopped working after 3–4 s; an unbounded
`PendingSegment::drain` wait then spun on a closing timestamp read with `WAIT`
after the reset had already signalled the fence (superseded and diagnosed in
section 0c). On the integrated GPU, tolerance runs with every int8 knob off
still keep the head on each chunk's last row at cap 4
([`tolerance-gate-blind-spots`](../backlog/tolerance-gate-blind-spots.md)).

### 0c. What cuts the work off on the integrated GPU (2026-11-18, later)

Known issue:
[A watchdog reset signals the fence and drops the work](../known-issues.md#a-watchdog-reset-signals-the-fence-and-drops-the-work).

With bounded waits in place (`device.gpu_wait_timeout_ms`, see `gpu_wait.rs`),
the reproduction on `Vulkan1` ends in an error instead of a hang:

- **An engine reset happens.** The Windows Application log records
  `LiveKernelEvent` entries (`LKD_0x141_Tdr:6_IMAGE_amdkmdag.sys`, Windows
  default 2 s `TdrDelay`) on failing runs.
- **After the reset the fence reports signalled and the work is dropped.** The
  segment timestamps are read without waiting (`WAIT` spun forever); a reset
  then ends with `VK_ERROR_DEVICE_LOST` at the next submit or with the
  missing-closing-timestamp error
  (`the GPU signalled a forward segment ... complete but never wrote its closing timestamp`).
- **Harness sweep** (`INFR_TOL_SUBMIT=1`, Qwen3.5-0.8B prompt 2 `gpu-float`, one
  dispatch per submit): chunk rows 32 (0.82–0.83 s) and 64 (1.63 s) completed;
  96 (2.44 s) and 128 (3.26 s) lost the device at the next submit; 128 with the
  head on the last row (<0.064 s) completed.
- **Production path without the harness:** `infr bench` SmolLM3-3B `Q4_K_M` on
  `Vulkan1` with `INFR_NO_I8DOT=1` at `-u 512` met the reset 3/3 times (10–15 s,
  missing-timestamp error on 107–108 dispatch segments); `-u 2048` with default
  int8 kernels completed 3/3 on a quiet machine (71.8–75.3 t/s) and reset on a
  busy one.

Sections 0d and 0e establish that both Windows TDR and Linux `amdgpu` count a
**submit** at about 2 s.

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

**Bounded waits (`device.gpu_wait_timeout_ms`, `gpu_wait.rs`):** every host wait
is bounded, and a failure poisons the backend with an error naming the submit. A
fence signalled for dropped work is caught only on a forward segment from a
non-persistent recorder on a queue that writes timestamps, via its missing
closing timestamp (section 0c); decode replays, chained decode, one-shot copies,
staging copies and queues without timestamps are not checked
([`bounded-gpu-waits-unverified`](../backlog/bounded-gpu-waits-unverified.md)).

**Initial dispatch cap (S1):** `DeviceFacts` carries `matrix_units` and
`dot_accelerated`; `DeviceFacts::slow_class` sets `submit.initial_dispatches`
(64 on slow-class discrete GPUs, 128 integrated, 0 elsewhere). Verified by
`initial_submit_cap_follows_the_device_facts`, `first_forward_split`, and the RX
580 reporter's confirmation (section 0e).

**Work bound (S2, `crate::work`):**

- **Estimation and cutting:** tagged prefill GEMMs/multi-row GEMVs and
  non-coopmat flash prefill attention estimate GPU time from FLOPs over the
  process-measured rate (else `submit.prior_gflops`: 8 GFLOP/s per CU, × 8 for
  `dot_accelerated`, × 16 for `matrix_units`). A dispatch estimated past
  `submit.budget_ms` (250 ms on integrated/slow-class devices, 500 ms elsewhere)
  is range-cut via its `DISPATCH_BASE` twin (`rollover`); `segment_cut` closes
  at the next op boundary once estimated work reaches the budget (so a submit
  holds up to ~2× budget, at most 1 s or 500 ms on reset-prone devices). Kernels
  that cannot range-cut are recorded whole (`Split::No` was removed). Decode
  replays and single-row non-MLA forwards are never cut or timed.
- **Calibration and sampling invariants:** `WorkModel::calibrate` lowers only
  untimed kernels within `MAX_PRIOR_GAIN` (sized so two budgets at the floor
  stay under 2 s, 1.5 s on reset-prone devices: 3 at 250 ms, 2 at 500 ms) and
  never below measured segment GPU time. Zero-time readings are dropped,
  intervals are masked by `timestampValidBits`, samples are clamped on the slow
  side (64× prior), and `WorkModel::record` uses the slowest of the last
  `TIMED_WINDOW` (4) samples, filling missing slots with the prior so a single
  fast first sample cannot drop an estimate below the timing threshold. Timed
  dispatches have no barrier before their opening timestamp (overlapped
  dispatches in the iGPU probe still read 29.2–29.9 GFLOP/s; left without a
  barrier to avoid serializing slow devices). Cut recorders wait for submitted
  buffers before freeing the profiling pool and report all dispatches
  (`Recorder::total_dispatches`), with `INFR_PROF_OPS` counting a cut dispatch
  once across its ranges.
- **Measured verification (2026-11-22):**
  - Production reproduction on `Vulkan1`: SmolLM3-3B `Q4_K_M` `-u 512` with
    `INFR_NO_I8DOT=1` completed (5.1 t/s; 72 dispatches cut, 432–434 work cuts),
    `-u 2048` with `INFR_NO_I8DOT=1` completed (5.1 t/s, 811 s; 361 dispatches
    cut, 3675 work cuts), and `-u 2048 -p 2048` completed in two observed states
    (~72–79 and ~87–92 t/s; 72 dispatches cut, 216 work cuts, 802 dispatches
    reported; cause of the two states open in
    [`work-bound-gaps`](../backlog/work-bound-gaps.md)).
  - Bit-identity at forced 1 ms budget (`tests/work_split_parity.rs` and
    `attention_prefill_nc_fa_cut_is_bit_identical`) passed natively and under
    `INFR_FORCE_WAVE64=1` on both GPUs.
  - Default-path overhead vs `main` (`7488e8fc`, two copies per binary, `-r 3`,
    6–8 rounds): RX 7900 XTX SmolLM3-3B `pp4096 -u 4096` 4556.24 → 4557.78 t/s
    (+0.03%) and Qwen3-1.7B `pp512` 11662.84 → 11669.40 (+0.06%); Integrated
    Qwen3-1.7B `pp512` 231.09 → 230.98 (−0.05%).
  - Untagged MoE bound example: Qwen3-30B-A3B `-u 1024` on the XTX estimates 151
    ms against 270–288 ms GPU time.

What it leaves out is in [`work-bound-gaps`](../backlog/work-bound-gaps.md).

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
