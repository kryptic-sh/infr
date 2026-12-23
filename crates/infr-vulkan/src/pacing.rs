//! How much work goes into one submission.

use super::*;

/// Whether the initial submit cap protects prefill only (`VulkanShared::split_prefill_only`): only
/// when it is the slow-class seed — the derived default of `submit.initial_dispatches` on a
/// discrete slow-class device, with `device.submit_dispatches` unset — and splits at all. Any cap
/// a person or a tuning row chose applies to every forward. Pure, so the rule is testable without
/// a GPU.
pub(crate) fn prefill_only_seed(
    submit_dispatches: Option<usize>,
    initial_cap_is_derived: bool,
    integrated: bool,
    slow_class: bool,
    cap: usize,
) -> bool {
    submit_dispatches.is_none() && initial_cap_is_derived && !integrated && slow_class && cap > 0
}

/// The submit splitter's cap after one forward: `cur` is the cap now, `busy_ns` the forward's
/// GPU-busy time across `dispatches` dispatches, `disabled` the configured kill switch
/// (`INFR_SUBMIT_DISPATCHES=0`). Pure, so the arming rule is testable without a GPU.
///
/// A never-split device (`cur == 0`, every discrete GPU) arms only on a forward that kept the GPU
/// busy past `infr_core::SUBMIT_DANGER_NS`; a splitting device only ever tightens.
pub(crate) fn next_submit_cap(
    cur: usize,
    busy_ns: u64,
    dispatches: usize,
    disabled: bool,
) -> usize {
    if disabled {
        return 0;
    }
    // A device that has never split (every discrete GPU) only starts splitting if a forward
    // actually lands in watchdog territory — see `infr_core::SUBMIT_DANGER_NS`. Without this,
    // the measured cap (finite, just very large) would eventually split a big enough graph on
    // a perfectly healthy dGPU, which is a tuned path this has no business touching.
    if cur == 0 && busy_ns < infr_core::SUBMIT_DANGER_NS {
        return 0;
    }
    let want = infr_core::submit_cap_from_measurement(busy_ns, dispatches);
    if want == 0 {
        return cur; // measurement says "no split needed"; never loosen an existing cap on it
    }
    if cur == 0 {
        want
    } else {
        cur.min(want)
    }
}

/// Why a forward closed the open segment and submitted it before its recording ended — without
/// waiting, except for [`SegmentCut::Drain`], which waits for the queue. `Watchdog`, `Work` and
/// `Early` are the cuts of the adapter's `execute_static` at an op boundary, checked in that order
/// by [`segment_cut`]: the splitter's two bounds first, so the early cadence can only ever add cuts
/// to the ones the splitter makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SegmentCut {
    /// The submit splitter's dispatch cap (`VulkanShared::submit_dispatch_cap`) was reached.
    Watchdog = 0,
    /// The paged forwards' early-submit cadence (`paging.early_submit`) was reached.
    Early = 1,
    /// A paged forward's staging ring half was full (the adapter's `rotate_stream`), mid-op.
    Rotation = 2,
    /// A paged MoE layer that was not wholly resident read its router ids back
    /// (the adapter's `sync_stream`), submitting the open segment and draining the queue.
    Drain = 3,
    /// The work recorded into the segment reached the work bound (`submit.budget_ms`, see
    /// `crate::work`).
    Work = 4,
}

impl SegmentCut {
    /// How many causes there are: the size of `VulkanShared::segment_cuts`.
    pub(crate) const COUNT: usize = SegmentCut::Work as usize + 1;
}

/// Which cut, if any, a segment holding `dispatches` dispatches and `work_ns` of estimated work
/// takes under the splitter's `watchdog_cap`, its `work_budget_ns` and the paged `early` cadence
/// (each `0` = off). Pure, so the precedence is testable without a GPU.
pub(crate) fn segment_cut(
    dispatches: usize,
    watchdog_cap: usize,
    work_ns: u64,
    work_budget_ns: u64,
    early: usize,
) -> Option<SegmentCut> {
    if watchdog_cap > 0 && dispatches >= watchdog_cap {
        Some(SegmentCut::Watchdog)
    } else if work_budget_ns > 0 && work_ns >= work_budget_ns {
        Some(SegmentCut::Work)
    } else if early > 0 && dispatches >= early {
        Some(SegmentCut::Early)
    } else {
        None
    }
}

/// One backend's counts of the segments its forwards closed and submitted before their recording
/// ended, by cause, from [`VulkanBackend::segment_cuts`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegmentCuts {
    /// Cuts made by the submit splitter (the GPU hang watchdog bound).
    pub watchdog: u64,
    /// Cuts made by the paged forwards' early-submit cadence.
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
pub(crate) struct ForwardClock {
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
    pub(crate) fn observe(self, be_: &VulkanBackend, dispatches: usize) {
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
        be_.observe_forward(busy_ns, dispatches);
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
impl VulkanBackend {
    /// The submit splitter's current cap — see `VulkanShared::submit_dispatch_cap`. `0` =
    /// unlimited (record the whole forward into one command buffer, the discrete default).
    pub(crate) fn submit_dispatch_cap(&self) -> usize {
        self.shared.submit_dispatch_cap.load(Ordering::Relaxed)
    }

    /// The cap for decode recordings and chains: unlimited while the cap is only a slow-device seed.
    pub(crate) fn decode_submit_cap(&self) -> usize {
        if self.shared.split_prefill_only.load(Ordering::Relaxed) {
            0
        } else {
            self.submit_dispatch_cap()
        }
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
    pub(crate) fn observe_forward(&self, busy_ns: u64, dispatches: usize) {
        self.shared
            .last_forward_dispatches
            .store(dispatches as u64, Ordering::Relaxed);
        let cur = self.submit_dispatch_cap();
        let next = next_submit_cap(cur, busy_ns, dispatches, self.shared.submit_split_disabled);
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
                tracing::warn!(
                    "[infr] submit splitter ARMED: a forward kept the GPU busy {:.0} ms over \
                     {dispatches} dispatches (past the {} ms danger threshold), so forwards now \
                     split every {next} dispatches for the rest of this process. Set \
                     INFR_SUBMIT_DISPATCHES=0 to disable.",
                    busy_ns as f64 / 1e6,
                    infr_core::SUBMIT_DANGER_NS / 1_000_000,
                );
            }
        }
    }

    /// The estimated work, in ns, at which a forward closes its open segment: `submit.budget_ms`,
    /// or `0` (never) when it is 0 or the kill switch `device.submit_dispatches = 0` is set.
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

    /// The submit splitter's cap as it stands NOW, for reporting (`infr bench`'s result line).
    /// `0` = unlimited, i.e. one command buffer per forward — see `Self::observe_forward` for
    /// why this is worth printing next to a throughput number.
    pub fn submit_cap_now(&self) -> usize {
        self.submit_dispatch_cap()
    }
}
