//! A segmented runner for GPU benchmarks: it keeps every submit a bench makes under the same
//! time budget the engine's own forwards run under.
//!
//! A bench that records thousands of ops into one [`Recorder`] and submits it once puts all of
//! them in a single submit. On a device whose watchdog resets after about two seconds (the Raphael
//! iGPU, a Windows TDR) a slow kernel at a large rep count trips it. [`run`] instead probes a few
//! ops to learn their GPU time per op, packs as many ops into a segment as fit the budget, closes
//! and continues the way a forward does (`Recorder::finish_nowait`, at most `MAX_INFLIGHT`
//! segments unwaited while recording), and reports each segment's GPU time so a bench can see that
//! it stayed inside.
//!
//! THE GUARANTEE. A segment is cut by the largest per-op segment average measured so far: the
//! probe's, then each completed segment's time over its op count, never lowered within a run. An
//! op that costs more than that estimate is not seen until its segment completes, so the segments
//! submitted or open by then overrun the budget, and the ones cut by a half-raised estimate (the
//! average of a segment that straddled the rise) can overrun again. Overruns continue for a few
//! segments, with no fixed count, until a segment made wholly of the new cost has been measured;
//! after that every segment stays under the budget. [`BenchReport::over_budget`] reports an
//! overrun that happened.
//!
//! So ops must cost the same, or step rarely: a sweep over depth or size runs one [`run`] per
//! point. A cost that rises continuously overruns by an unbounded multiple, because the estimate
//! only ever trails it. The probe also assumes steady clocks, so a caller warms up first: a probe
//! taken on a GPU still ramping reads ops as slower or faster than the segments that follow.
//!
//! What it shares with production: the cut decision (`crate::segment_cut`), the in-flight window
//! (`MAX_INFLIGHT`), and the budget lookup (`submit.budget_ms` through
//! `VulkanBackend::work_cut_budget_ns`, capped by [`infr_core::SUBMIT_BUDGET_NS`]). What it does
//! not share is the front-end: a forward estimates a segment's work before it is timed and
//! calibrates the estimate afterwards; a bench knows its op, so it measures one and cuts by that.
//!
//! Two timing windows are reported and labelled: [`BenchReport::gpu_ns`], the sum of the
//! segments' GPU time, and [`BenchReport::host_ns`], the wall time around the whole run, recording
//! and submission included. The host window is what device-page history was recorded with.
//!
//! The reps count comes from the caller (`infr_testkit::bench::reps_for` sizes it in tests; this
//! crate cannot depend on the testkit).

use std::collections::VecDeque;
use std::time::Instant;

use infr_core::error::Result;

use crate::adapter::MAX_INFLIGHT;
use crate::recorder::Recorder;
use crate::{be, segment_cut, VulkanBackend};

/// The most ops the probe times together.
const PROBE_OPS: usize = 8;

/// What one [`run`] measured.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BenchReport {
    /// Ops recorded, as asked for (the probe is not counted).
    pub ops: usize,
    /// Dispatches those ops recorded, in all segments.
    pub dispatches: usize,
    /// The GPU time one segment may hold, in ns: `submit.budget_ms`, at most
    /// [`infr_core::SUBMIT_BUDGET_NS`].
    pub budget_ns: u64,
    /// The probe's GPU time per op, in ns: what the cut decision first assumed every op costs.
    pub probe_ns: u64,
    /// The largest per-op segment average measured by the end of the run, in ns (at least
    /// `probe_ns`): what the last cuts assumed.
    pub op_ns: u64,
    /// Each segment's GPU time in ns, in submission order. A segment holds only the GPU time of
    /// its recorder's last command buffer: if one op's dispatch was range-split by `rollover`, the
    /// earlier ranges are not timed and this undercounts.
    pub segment_ns: Vec<u64>,
    /// The segments' GPU time summed, in ns: the GPU window.
    pub gpu_ns: u64,
    /// Wall time from the first op recorded to the last segment complete, in ns: the host window.
    pub host_ns: u64,
}

impl BenchReport {
    /// How many segments the ops were split into.
    pub fn segments(&self) -> usize {
        self.segment_ns.len()
    }

    /// The longest segment's GPU time, in ns.
    pub fn max_segment_ns(&self) -> u64 {
        self.segment_ns.iter().copied().max().unwrap_or(0)
    }

    /// The host window per op, as a [`std::time::Duration`]: `host_ns` over `ops`, which is what a
    /// bench's GB/s is computed from (`infr_testkit::bench::gbps`).
    pub fn host_per_op(&self) -> std::time::Duration {
        std::time::Duration::from_nanos(self.host_ns / self.ops.max(1) as u64)
    }

    /// Whether a segment ran past the budget: its ops cost more than the estimate that cut it
    /// (see the module's guarantee), or one op alone is over budget (it then runs one per
    /// segment, the least that can be done).
    pub fn over_budget(&self) -> bool {
        self.max_segment_ns() > self.budget_ns
    }
}

/// The GPU time a bench segment may hold on `be`, in ns: its `submit.budget_ms` (the forwards'
/// lookup, which a disabled splitter turns into 0), and never more than
/// [`infr_core::SUBMIT_BUDGET_NS`]; a bench has no estimate to be trusted with the larger budget a
/// fast device gets, and it is never unbounded.
fn budget_ns(be: &VulkanBackend) -> u64 {
    match be.work_cut_budget_ns() {
        0 => infr_core::SUBMIT_BUDGET_NS,
        ns => ns.min(infr_core::SUBMIT_BUDGET_NS),
    }
}

/// Records `ops` ops, op `k` through `record(&recorder, k)`, in segments cut by the largest per-op
/// segment average measured so far (first a probe: `record` called for op 0, then for a few more,
/// each probe on a recorder of its own and outside the report, so `record` may be called for a `k`
/// up to the probe's size even when `ops` is smaller; then each completed segment), and returns
/// what was measured. Every op is one call; a segment is closed between calls, never inside one,
/// and each new segment opens with `Recorder::seed_barrier`, so op `k` may read what op `k - 1`
/// wrote.
///
/// The budget bound is the module's guarantee: an op that costs more than the estimate overruns
/// the segments cut before it was measured, for a few segments with no fixed count, until a segment
/// made wholly of the new cost has been measured; [`BenchReport::over_budget`] says whether one
/// did. Ops must cost the same or step rarely (a sweep over depth or size runs one `run` per
/// point); a cost that rises continuously overruns by an unbounded multiple. A probe taken on a
/// GPU whose clocks are still ramping misjudges the first segments, so warm up before calling.
///
/// A queue that writes no timestamps cannot be segmented by time and is an error. An op over
/// budget by itself goes one per segment and is flagged by [`BenchReport::over_budget`].
pub fn run(
    be: &VulkanBackend,
    ops: usize,
    record: impl FnMut(&Recorder<'_>, usize) -> Result<()>,
) -> Result<BenchReport> {
    run_with(
        &mut VulkanSegments {
            be,
            record,
            open: None,
        },
        ops,
        budget_ns(be),
    )
}

/// The recorder-side steps [`run_with`] drives, so its cutting is testable without a GPU.
trait Segments {
    /// A closed segment, submitted and not yet waited.
    type Pending;
    /// Records ops `0..n` into a segment of their own, waits for it and returns its GPU time
    /// (`None`: untimed).
    fn probe(&mut self, n: usize) -> Result<Option<u64>>;
    /// Records op `k` into the open segment, opening one if there is none.
    fn record(&mut self, k: usize) -> Result<()>;
    /// Submits the open segment; returns it and the dispatches it holds.
    fn close(&mut self) -> Result<(Self::Pending, usize)>;
    /// Waits for a closed segment; returns its GPU time (`None`: untimed).
    fn wait(&mut self, pending: Self::Pending) -> Result<Option<u64>>;
}

fn run_with<S: Segments>(s: &mut S, ops: usize, budget_ns: u64) -> Result<BenchReport> {
    let mut report = BenchReport {
        ops,
        dispatches: 0,
        budget_ns,
        probe_ns: 0,
        op_ns: 0,
        segment_ns: Vec::new(),
        gpu_ns: 0,
        host_ns: 0,
    };
    if ops == 0 {
        return Ok(report);
    }
    let untimed = || be("the queue writes no timestamps, so a bench cannot be cut by GPU time");
    // One op alone, then (when it is cheap enough to) a few together: ops in a segment are
    // ordered by barriers a lone op does not pay for, and on a fast GPU that is several times its
    // time. A probe that reads 0 would let every op into one segment.
    let one = s.probe(1)?.ok_or_else(untimed)?.max(1);
    let n = ((budget_ns / 2 / one) as usize).clamp(1, PROBE_OPS);
    report.probe_ns = if n > 1 {
        let many = s.probe(n)?.ok_or_else(untimed)?;
        one.max(many / n as u64)
    } else {
        one
    };
    report.op_ns = report.probe_ns;

    let start = Instant::now();
    // Each closed segment with the ops it holds, which its measured time is divided by.
    let mut inflight: VecDeque<(S::Pending, u64)> = VecDeque::new();
    let mut in_segment = 0u64;
    for k in 0..ops {
        // Cut before the op that would take the segment to the budget; a segment's first op
        // always goes in, so an op over budget by itself still makes progress.
        let next_ns = (in_segment + 1) * report.op_ns;
        if in_segment > 0 && segment_cut(0, 0, next_ns, budget_ns, 0).is_some() {
            close(s, &mut inflight, in_segment, &mut report)?;
            in_segment = 0;
        }
        s.record(k)?;
        in_segment += 1;
    }
    close(s, &mut inflight, in_segment, &mut report)?;
    while let Some((old, ops)) = inflight.pop_front() {
        retire(s, old, ops, &mut report)?;
    }
    report.host_ns = start.elapsed().as_nanos() as u64;
    Ok(report)
}

/// Submits the open segment, which holds `ops` ops, and retires the oldest in flight past
/// `MAX_INFLIGHT`.
fn close<S: Segments>(
    s: &mut S,
    inflight: &mut VecDeque<(S::Pending, u64)>,
    ops: u64,
    report: &mut BenchReport,
) -> Result<()> {
    let (pending, dispatches) = s.close()?;
    report.dispatches += dispatches;
    inflight.push_back((pending, ops));
    while inflight.len() > MAX_INFLIGHT {
        let (old, old_ops) = inflight.pop_front().expect("len > MAX_INFLIGHT");
        retire(s, old, old_ops, report)?;
    }
    Ok(())
}

/// Waits for a segment of `ops` ops and records its time, raising the per-op estimate to what it
/// measured if that is more (rounded up, so the estimate is never short of the measurement).
fn retire<S: Segments>(
    s: &mut S,
    old: S::Pending,
    ops: u64,
    report: &mut BenchReport,
) -> Result<()> {
    let ns = s
        .wait(old)?
        .ok_or_else(|| be("a bench segment came back untimed"))?;
    report.segment_ns.push(ns);
    report.gpu_ns += ns;
    report.op_ns = report.op_ns.max(ns.div_ceil(ops));
    Ok(())
}

/// [`Segments`] over a backend's recorders.
struct VulkanSegments<'a, F> {
    be: &'a VulkanBackend,
    record: F,
    open: Option<Recorder<'a>>,
}

impl<F: FnMut(&Recorder<'_>, usize) -> Result<()>> Segments for VulkanSegments<'_, F> {
    type Pending = crate::recorder::PendingSegment;

    fn probe(&mut self, n: usize) -> Result<Option<u64>> {
        let rec = self.be.recorder()?;
        for k in 0..n {
            if let Err(e) = (self.record)(&rec, k) {
                let _ = rec.discard(); // the recording error is the one to report
                return Err(e);
            }
        }
        rec.finish_timed()
    }

    fn record(&mut self, k: usize) -> Result<()> {
        let rec = match self.open.take() {
            Some(rec) => rec,
            None => {
                let rec = self.be.recorder()?;
                // Hazard tracking is per-recorder: this orders the segment after the ones
                // already submitted.
                rec.seed_barrier();
                rec
            }
        };
        if let Err(e) = (self.record)(&rec, k) {
            let _ = rec.discard(); // the recording error is the one to report
            return Err(e);
        }
        self.open = Some(rec);
        Ok(())
    }

    fn close(&mut self) -> Result<(Self::Pending, usize)> {
        let rec = self.open.take().expect("close follows a record");
        let dispatches = rec.dispatches();
        Ok((rec.finish_nowait()?, dispatches))
    }

    fn wait(&mut self, pending: Self::Pending) -> Result<Option<u64>> {
        pending.wait_timed()
    }
}

impl<F> Drop for VulkanSegments<'_, F> {
    /// A run that failed with a segment open frees it: a recorder has no `Drop` of its own.
    fn drop(&mut self) {
        if let Some(rec) = self.open.take() {
            let _ = rec.discard(); // already unwinding from the error that matters
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Segments with a scripted cost per op, in place of a GPU.
    struct Fake {
        cost: Box<dyn Fn(usize) -> u64>,
        timed: bool,
        open: Vec<usize>,
        outstanding: usize,
        max_outstanding_at_record: usize,
    }

    impl Fake {
        fn new(cost: impl Fn(usize) -> u64 + 'static) -> Self {
            Fake {
                cost: Box::new(cost),
                timed: true,
                open: Vec::new(),
                outstanding: 0,
                max_outstanding_at_record: 0,
            }
        }
    }

    impl Segments for Fake {
        type Pending = (u64, usize);
        fn probe(&mut self, n: usize) -> Result<Option<u64>> {
            Ok(self.timed.then(|| (0..n).map(|k| (self.cost)(k)).sum()))
        }
        fn record(&mut self, k: usize) -> Result<()> {
            self.max_outstanding_at_record = self.max_outstanding_at_record.max(self.outstanding);
            self.open.push(k);
            Ok(())
        }
        fn close(&mut self) -> Result<(Self::Pending, usize)> {
            let ops = std::mem::take(&mut self.open);
            self.outstanding += 1;
            Ok((
                (ops.iter().map(|&k| (self.cost)(k)).sum(), ops.len()),
                ops.len(),
            ))
        }
        fn wait(&mut self, pending: Self::Pending) -> Result<Option<u64>> {
            self.outstanding -= 1;
            Ok(Some(pending.0))
        }
    }

    #[test]
    fn no_segment_exceeds_the_budget_and_no_op_is_lost() {
        for (budget, ops) in [(100, 1000), (105, 1000), (100, 7), (10, 5)] {
            let mut fake = Fake::new(|_| 10);
            let r = run_with(&mut fake, ops, budget).unwrap();
            assert!(
                r.segment_ns.iter().all(|&ns| ns <= budget),
                "budget {budget}: {:?}",
                r.segment_ns
            );
            assert_eq!(r.dispatches, ops);
            assert_eq!(r.gpu_ns, 10 * ops as u64);
            assert!(!r.over_budget());
            // A segment is closed before its time would reach the budget (`segment_cut`).
            let per_segment = (((budget - 1) / 10) as usize).max(1);
            assert_eq!(r.segments(), ops.div_ceil(per_segment));
            assert!(r.segments() > 1 || ops <= per_segment);
        }
    }

    /// An op that gets costlier after the probe overruns the segments cut before the rise is
    /// measured, and those cut by a half-raised estimate when the rise lands mid-segment (steps 50
    /// and 150; 100 is segment-aligned), but not forever: the overruns stop once a segment of the
    /// new cost has been measured. The count of overruns is not asserted, as it has no fixed bound.
    #[test]
    fn overruns_after_a_step_in_cost_stop_once_the_new_cost_is_measured() {
        let budget = 1000;
        for step in [50usize, 100, 150] {
            let mut fake = Fake::new(move |k| if k < step { 10 } else { 40 });
            let r = run_with(&mut fake, 2000, budget).unwrap();
            let overruns = r.segment_ns.iter().filter(|&&ns| ns > budget).count();
            assert!(overruns > 0, "step {step}: {:?}", r.segment_ns);
            let tail = &r.segment_ns[r.segments() - 10..];
            assert!(tail.iter().all(|&ns| ns <= budget), "step {step}: {tail:?}");
            assert_eq!(r.op_ns, 40, "step {step}");
            assert_eq!(r.probe_ns, 10);
            assert_eq!(r.dispatches, 2000);
        }
    }

    #[test]
    fn at_most_the_inflight_window_is_pending_while_recording() {
        let mut fake = Fake::new(|_| 10);
        let r = run_with(&mut fake, 1000, 100).unwrap();
        assert!(r.segments() > MAX_INFLIGHT, "the window was never filled");
        assert_eq!(fake.max_outstanding_at_record, MAX_INFLIGHT);
        assert_eq!(fake.outstanding, 0, "every segment was waited");
    }

    #[test]
    fn an_op_over_budget_by_itself_runs_one_per_segment_and_is_flagged() {
        let mut fake = Fake::new(|_| 500);
        let r = run_with(&mut fake, 5, 100).unwrap();
        assert_eq!(r.segments(), 5);
        assert_eq!(r.dispatches, 5);
        assert_eq!(r.max_segment_ns(), 500);
        assert!(r.over_budget());
    }

    #[test]
    fn a_queue_without_timestamps_is_an_error() {
        let mut fake = Fake::new(|_| 10);
        fake.timed = false;
        assert!(run_with(&mut fake, 10, 100).is_err());
    }

    #[test]
    fn no_ops_make_an_empty_report() {
        let mut fake = Fake::new(|_| 10);
        let r = run_with(&mut fake, 0, 100).unwrap();
        assert_eq!((r.segments(), r.dispatches, r.gpu_ns), (0, 0, 0));
    }

    /// A tiny `submit.budget_ms` splits a real run into several segments, each inside the budget
    /// plus one op. Device: whichever `INFR_DEV` picks.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_tiny_budget_splits_a_run_into_segments_inside_it() {
        use infr_core::backend::BufferUsage;
        use infr_core::Backend;
        use std::sync::Arc;

        let mut cfg = crate::test_config();
        cfg.kernels.vulkan.tune.pin("submit.budget_ms", "1");
        let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with");
        let buf = be.alloc(8 << 20, BufferUsage::Activations).unwrap();
        let ops = 1000;
        let mut op = |rec: &Recorder<'_>, _: usize| {
            rec.zero(buf.as_ref(), 1 << 20); // elements: 4 MiB of the buffer
            Ok(())
        };
        // Warm-up, as a bench does: the probe assumes steady clocks, and one taken while they ramp
        // misjudges the first segments.
        run(&be, ops, &mut op).unwrap();
        let r = run(&be, ops, &mut op).unwrap();
        eprintln!("{r:?}");
        assert_eq!(r.budget_ns, 1_000_000, "submit.budget_ms = 1 was not read");
        assert!(r.segments() > 1, "one segment: {r:?}");
        // The slack is one op: a segment is closed before the op that would reach the budget by
        // the estimate, so it can hold the budget less that estimate's error on its last op.
        assert!(
            r.max_segment_ns() <= r.budget_ns + r.probe_ns,
            "a segment ran past the budget plus one op: {r:?}"
        );
        assert!(r.dispatches >= ops, "{r:?}");
        assert!(r.gpu_ns > 0 && r.host_ns > 0);
    }
}
