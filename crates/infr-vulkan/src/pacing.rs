//! How much work goes into one submission.

use super::*;
use infr_core::graph::{Graph, Op};

/// Whether `submit.initial_dispatches` acts as the kill switch: an explicit `0` (not the
/// discrete non-slow-class derived default of `0`), which keeps measurement from arming the
/// splitter and disables the work bound for the life of the backend. Pure, so the rule is testable
/// without a GPU.
pub fn submit_split_kill_switch(initial_cap_is_derived: bool, cap: usize) -> bool {
    !initial_cap_is_derived && cap == 0
}

/// Whether the initial submit cap protects prefill only (`VulkanShared::split_prefill_only`): only
/// when it is the slow-class seed — the derived default of `submit.initial_dispatches` on a
/// discrete slow-class device — and splits at all. Any cap a person or a tuning row chose applies
/// to every forward. Pure, so the rule is testable without a GPU.
pub fn prefill_only_seed(
    initial_cap_is_derived: bool,
    integrated: bool,
    slow_class: bool,
    cap: usize,
) -> bool {
    initial_cap_is_derived && !integrated && slow_class && cap > 0
}

/// Whether decode gets a cap of its own (`VulkanShared::separate_decode_cap`): only where the cap
/// starts at the derived default of never splitting, which `infr_core::initial_submit_dispatch_cap`
/// gives a discrete device outside the slow class. An explicit 0 is the kill switch
/// ([`submit_split_kill_switch`]). Every other device keeps one cap for every forward, or the
/// slow-class seed's exemption ([`prefill_only_seed`]). Pure, so the rule is testable without a
/// GPU.
pub fn separate_decode_cap(initial_cap_is_derived: bool, cap: usize) -> bool {
    initial_cap_is_derived && cap == 0
}

/// What a forward was, for the splitter: decode is a graph whose every `Linear` takes one row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Prefill,
    Decode,
}

impl Phase {
    /// The phase of a forward of `graph`.
    pub(crate) fn of(graph: &Graph) -> Self {
        let batched = |op: &Op| matches!(op, Op::Linear { m, .. } if *m > 1);
        if graph.ops.iter().any(batched) {
            Self::Prefill
        } else {
            Self::Decode
        }
    }
}

/// Decode's cap after a replay whose steps took `step_ns` each, `dispatches` in one step:
/// [`next_submit_cap`], but an armed cap (`cur`) is lowered only by a step that is itself past
/// `infr_core::SUBMIT_DANGER_NS`. A replay is judged by host time, which another process on the
/// card can lengthen, and the cap never recovers.
pub fn next_replay_cap(cur: usize, step_ns: u64, dispatches: usize, disabled: bool) -> usize {
    if step_ns < infr_core::SUBMIT_DANGER_NS {
        return if disabled { 0 } else { cur };
    }
    next_submit_cap(cur, step_ns, dispatches, disabled)
}

/// How long one replayed decode step took, and the rows its cache held when it ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pace {
    pub step_ns: u64,
    pub depth: usize,
}

/// A KV cache's latest [`Pace`], none before its first replay. Per cache, since several share one
/// backend: one can lie in system memory, or be far deeper than another.
#[derive(Default)]
pub struct PaceCell(std::sync::Mutex<Option<Pace>>);

impl PaceCell {
    pub(crate) fn get(&self) -> Option<Pace> {
        *self.0.lock().expect("pace poisoned")
    }

    pub(crate) fn set(&self, pace: Pace) {
        *self.0.lock().expect("pace poisoned") = Some(pace);
    }
}

/// The most time a chain is planned to take: half of `infr_core::SUBMIT_DANGER_NS`. A trusted pace
/// can be wrong by [`PACE_REACH`], which leaves the longest planned chain at the danger threshold,
/// half of the watchdog's time.
const CHAIN_BUDGET_NS: u64 = infr_core::SUBMIT_DANGER_NS / 2;

/// How many times the depth it was measured at a pace is trusted to. A step takes a fixed time and
/// a part that grows with the depth, so at this many times the depth it takes at most as many
/// times as long.
const PACE_REACH: usize = 2;

/// The least depth a pace counts as measured at: under it the fixed part of a step rules.
const PACE_MIN_DEPTH: usize = 1024;

/// How many decode steps may go into one submit, from a cache holding `depth` rows whose latest
/// pace is `pace`: as many as fit in [`CHAIN_BUDGET_NS`], and none where no pace speaks for this
/// depth. Under two, the caller runs one step alone, which is the next pace. Pure, so the rule is
/// testable without a GPU.
pub fn chain_steps(pace: Option<Pace>, depth: usize) -> usize {
    let Some(pace) = pace else {
        return 0;
    };
    if depth > pace.depth.max(PACE_MIN_DEPTH).saturating_mul(PACE_REACH) {
        return 0;
    }
    usize::try_from(CHAIN_BUDGET_NS / pace.step_ns.max(1)).unwrap_or(usize::MAX)
}

/// The submit splitter's cap after one forward: `cur` is the cap now, `busy_ns` the forward's
/// GPU-busy time across `dispatches` dispatches, `disabled` the configured kill switch
/// (`INFR_TUNE=submit.initial_dispatches=0`). Pure, so the arming rule is testable without a GPU.
///
/// A never-split device (`cur == 0`) arms only on a forward that kept the GPU busy past
/// `infr_core::SUBMIT_DANGER_NS`; a splitting device only ever tightens. By default a discrete
/// GPU outside the slow class starts never-split, and integrated and slow-class devices start with
/// the cap `infr_core::initial_submit_dispatch_cap` gives them.
pub fn next_submit_cap(cur: usize, busy_ns: u64, dispatches: usize, disabled: bool) -> usize {
    if disabled {
        return 0;
    }
    // A device that has never split only starts splitting if a forward actually lands in
    // watchdog territory — see `infr_core::SUBMIT_DANGER_NS`. Without this, the measured cap
    // (finite, just very large) would eventually split a big enough graph on a perfectly healthy
    // dGPU, which is a tuned path this has no business touching.
    if cur == 0 && busy_ns < infr_core::SUBMIT_DANGER_NS {
        return 0;
    }
    let want = infr_core::submit_cap_from_measurement(busy_ns, dispatches);
    if want == 0 {
        return cur; // measurement says "no split needed"; never loosen an existing cap on it
    }
    if cur == 0 { want } else { cur.min(want) }
}

/// One backend's counts of the segments its forwards closed and submitted before their recording
/// ended, by cause, from [`VulkanBackend::segment_cuts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentCuts {
    /// Cuts made by the submit splitter (the GPU hang watchdog bound).
    pub watchdog: u64,
    /// Early submits: a paged forward's cadence or a resident forward's single cut.
    pub early: u64,
    /// Staging-ring rotations of a paged forward: the ring half being filled could not hold the
    /// next miss, so the open segment was submitted and staging moved to the other half.
    pub rotation: u64,
    /// Router-id readbacks of paged MoE layers: a decode layer whose experts were not all resident
    /// submitted the open segment and waited for the queue to drain before it could stage its
    /// routed experts.
    pub drain: u64,
    /// Cuts made by the work bound: the estimated GPU time recorded into the segment reached
    /// `submit.budget_ms`.
    pub work: u64,
}

/// One forward's timing for the submit splitter, started by [`VulkanBackend::forward_clock`] and
/// fed back by [`Self::observe`].
///
/// WHAT IT JUDGES: GPU time, not wall time. The splitter exists to keep each SUBMIT under the
/// driver's / OS's GPU hang timeout, which counts the time a command buffer runs on the GPU. A
/// forward's wall time also holds host work the GPU never sees — on a paged model's cold first
/// forward that is seconds of weight page-in (ERNIE-4.5-21B-A3B with `paging.cache=4g`: 8 s of
/// wall over 75 dispatches on an RX 7900 XTX), which used to arm the splitter on a discrete GPU
/// for the rest of the process and cut every later forward into 16-dispatch submits. Every
/// non-persistent [`Recorder`] stamps its command buffer's start and end, the completed segments'
/// intervals are summed on the backend, and this diffs that sum around the forward.
///
/// A segment without timestamps (a queue family that writes none) makes the whole forward fall
/// back to its wall time: over-counting can only split more, which is the safe direction.
pub struct ForwardClock {
    wall: std::time::Instant,
    pub(crate) gpu_ns: u64,
    untimed: u64,
    /// `VulkanShared::work_estimated_ns` when the forward started.
    estimated_ns: u64,
}

impl ForwardClock {
    /// The time this forward is judged by: its summed GPU segment time, or its wall time when any
    /// of its segments went untimed.
    pub(crate) fn busy_ns(&self, be_: &VulkanBackend) -> u64 {
        let untimed = be_.shared.untimed_segments.load(Ordering::Relaxed) - self.untimed;
        if untimed > 0 {
            self.wall.elapsed().as_nanos() as u64
        } else {
            be_.shared.segment_gpu_ns.load(Ordering::Relaxed) - self.gpu_ns
        }
    }

    /// Feed this forward (`dispatches` across all its segments, every one of them completed) to
    /// [`VulkanBackend::observe_forward`].
    pub(crate) fn observe(self, be_: &VulkanBackend, dispatches: usize, phase: Phase) {
        let busy_ns = self.busy_ns(be_);
        // What the splitter did, for a report (`RUST_LOG=infr_vulkan=debug`): the forward's own
        // dispatches, GPU time and the work bound's estimate of it, then the backend's totals so
        // far.
        tracing::debug!(
            "[infr] forward: {dispatches} dispatches, GPU busy {:.1} ms, estimated work {:.1} \
             ms; so far {:?}, {} dispatch(es) cut into ranges, learned GFLOP/s {:?}",
            busy_ns as f64 / 1e6,
            (be_.shared.work_estimated_ns.load(Ordering::Relaxed) - self.estimated_ns) as f64 / 1e6,
            be_.segment_cuts(),
            be_.work_splits(),
            be_.work_measured_gflops(),
        );
        be_.observe_forward(busy_ns, dispatches, phase);
        if be_.cfg.prof.vram
            && !be_
                .shared
                .vram_checkpoints
                .forward
                .swap(true, Ordering::Relaxed)
        {
            vram_checkpoint(&be_.shared, "after the first forward", false);
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanShared {
    /// The cap for decode recordings: decode's own where it has one, unlimited while the cap is
    /// only a slow-device seed, and the one cap of every forward otherwise.
    pub(crate) fn decode_submit_cap(&self) -> usize {
        if self.separate_decode_cap {
            self.decode_dispatch_cap.load(Ordering::Relaxed)
        } else if self.split_prefill_only.load(Ordering::Relaxed) {
            0
        } else {
            self.submit_dispatch_cap.load(Ordering::Relaxed)
        }
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl VulkanBackend {
    /// The submit splitter's current cap — see `VulkanShared::submit_dispatch_cap`. `0` =
    /// unlimited: the splitter cuts nothing (the discrete default), though a forward can still
    /// be submitted early (`submit.early_dispatches`, `paging.early_submit_dispatches`).
    pub(crate) fn submit_dispatch_cap(&self) -> usize {
        self.shared.submit_dispatch_cap.load(Ordering::Relaxed)
    }

    /// [`VulkanShared::decode_submit_cap`].
    pub(crate) fn decode_submit_cap(&self) -> usize {
        self.shared.decode_submit_cap()
    }

    /// Start timing one forward for the submit splitter — see [`ForwardClock`].
    pub(crate) fn forward_clock(&self) -> ForwardClock {
        ForwardClock {
            wall: std::time::Instant::now(),
            gpu_ns: self.shared.segment_gpu_ns.load(Ordering::Relaxed),
            untimed: self.shared.untimed_segments.load(Ordering::Relaxed),
            estimated_ns: self.shared.work_estimated_ns.load(Ordering::Relaxed),
        }
    }

    /// Feed a completed forward's measurement back into the submit splitter: `busy_ns` of GPU
    /// time across `dispatches` dispatches (see [`ForwardClock::observe`] for where that number
    /// comes from). Re-tunes the cap so the NEXT forward's segments land inside
    /// `infr_core::SUBMIT_BUDGET_NS` on whatever device this actually is — the loop that makes the
    /// splitter hardware-agnostic instead of a table of per-GPU constants.
    ///
    /// The cap only ever RATCHETS DOWN within a process. A forward's time is a noisy sample (a
    /// cold pipeline compile, a busy host, a first-touch page fault all inflate it), and the
    /// asymmetry of the two mistakes is total: too small a cap costs a few extra submits, too
    /// large a cap costs a device-lost. So a slow sample tightens the bound and a fast one is
    /// simply ignored.
    ///
    /// Where decode has a cap of its own, `phase` says which of the two the forward tunes.
    pub(crate) fn observe_forward(&self, busy_ns: u64, dispatches: usize, phase: Phase) {
        self.shared
            .last_forward_dispatches
            .store(dispatches as u64, Ordering::Relaxed);
        let disabled = self.shared.submit_split_disabled;
        if self.shared.separate_decode_cap && phase == Phase::Decode {
            let cur = self.decode_submit_cap();
            let next = next_submit_cap(cur, busy_ns, dispatches, disabled);
            self.set_decode_cap(cur, next, busy_ns, dispatches);
            return;
        }
        let cur = self.submit_dispatch_cap();
        let next = next_submit_cap(cur, busy_ns, dispatches, disabled);
        if next != cur {
            self.shared
                .submit_dispatch_cap
                .store(next, Ordering::Relaxed);
            self.shared
                .split_prefill_only
                .store(false, Ordering::Relaxed);
            // SAY IT OUT LOUD when a never-split device starts splitting. This transition is
            // latched (the cap only ratchets down) and it is decided by ONE sample, so a slow
            // forward permanently changes the submit structure of every later forward in the
            // process. Two runs of the same command can therefore differ in submit count while
            // dispatching byte-identical kernels, which is invisible in `INFR_PROF_OPS` and looks
            // exactly like unexplained benchmark variance. `infr bench` reports the final cap for
            // the same reason.
            if cur == 0 {
                let split = if self.shared.separate_decode_cap {
                    "prefill forwards now split"
                } else {
                    "decode steps are no longer chained and forwards now split"
                };
                tracing::warn!(
                    "[infr] submit splitter ARMED: a forward kept the GPU busy {:.0} ms over \
                     {dispatches} dispatches (past the {} ms danger threshold), so {split} \
                     every {next} dispatches, for the rest of this process. Set \
                     INFR_TUNE=submit.initial_dispatches=0 to disable.",
                    busy_ns as f64 / 1e6,
                    infr_core::SUBMIT_DANGER_NS / 1_000_000,
                );
            }
        }
    }

    /// Feed a replay of `steps` decode steps of `dispatches` each, `took` from its submit to the
    /// end of its wait, to decode's own cap. A device with one cap for every forward ignores it.
    pub(crate) fn observe_replay(
        &self,
        took: std::time::Duration,
        steps: usize,
        dispatches: usize,
    ) {
        if !self.shared.separate_decode_cap {
            return;
        }
        let step_ns = u64::try_from(took.as_nanos()).unwrap_or(u64::MAX) / steps.max(1) as u64;
        let cur = self.decode_submit_cap();
        let next = next_replay_cap(cur, step_ns, dispatches, self.shared.submit_split_disabled);
        self.set_decode_cap(cur, next, step_ns, dispatches);
    }

    /// Move decode's own cap from `cur` to `next`, out loud when it arms.
    fn set_decode_cap(&self, cur: usize, next: usize, step_ns: u64, dispatches: usize) {
        if next == cur {
            return;
        }
        self.shared
            .decode_dispatch_cap
            .store(next, Ordering::Relaxed);
        if cur == 0 {
            tracing::warn!(
                "[infr] submit splitter ARMED for decode: a step took {:.0} ms over {dispatches} \
                 dispatches (past the {} ms danger threshold), so decode steps now split every \
                 {next} dispatches and are no longer chained, for the rest of this process. Set \
                 INFR_TUNE=submit.initial_dispatches=0 to disable.",
                step_ns as f64 / 1e6,
                infr_core::SUBMIT_DANGER_NS / 1_000_000,
            );
        }
    }

    /// The estimated work, in ns, at which a forward closes its open segment: `submit.budget_ms`,
    /// or `0` (never) when it is 0 or the explicit `submit.initial_dispatches = 0` kill switch is
    /// set.
    pub(crate) fn work_cut_budget_ns(&self) -> u64 {
        if self.shared.submit_split_disabled {
            0
        } else {
            self.shared.work.budget_ns()
        }
    }

    /// Count one segment a forward closed and submitted before its recording ended.
    pub(crate) fn note_segment_cut(&self, cut: SegmentCut) {
        self.shared.segment_cuts[cut as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// Segments this backend's forwards have closed and submitted before their recording ended,
    /// by cause, since the backend was created. The counters live on this backend's device state,
    /// so two backends in one process count separately.
    pub fn segment_cuts(&self) -> SegmentCuts {
        let n = |c: SegmentCut| self.shared.segment_cuts[c as usize].load(Ordering::Relaxed);
        SegmentCuts {
            watchdog: n(SegmentCut::Watchdog),
            early: n(SegmentCut::Early),
            rotation: n(SegmentCut::Rotation),
            drain: n(SegmentCut::Drain),
            work: n(SegmentCut::Work),
        }
    }

    /// The cap decode is recorded at as it stands NOW, for reporting: [`Self::submit_cap_now`] for
    /// a decode-only measurement.
    pub fn decode_submit_cap_now(&self) -> usize {
        self.decode_submit_cap()
    }

    /// The submit splitter's cap as it stands NOW, for reporting (`infr bench`'s result line):
    /// prefill's, where decode has one of its own.
    /// `0` = unlimited, i.e. the splitter cuts no forward — see `Self::observe_forward` for
    /// why this is worth printing next to a throughput number.
    pub fn submit_cap_now(&self) -> usize {
        self.submit_dispatch_cap()
    }
}
