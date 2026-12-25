//! A segmented runner for GPU benchmarks: it keeps every submit a bench makes under the same
//! time budget the engine's own forwards run under.
//!
//! A bench that records thousands of ops into one [`Recorder`] and submits it once puts all of
//! them in a single submit. On a device whose watchdog resets after about two seconds (the Raphael
//! iGPU, a Windows TDR) a slow kernel at a large rep count trips it. [`run`] instead delegates to
//! [`infr_core::run_segmented`], which probes a few ops to learn their GPU time per op, packs as
//! many ops into a segment as fit the budget, closes and continues the way a forward does
//! (`Recorder::finish_nowait`, at most `MAX_INFLIGHT` segments unwaited while recording), and
//! reports each segment's GPU time so a bench can see that it stayed inside.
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
//! What it shares with production: the segmenter's cut decision (`SegmentLimits::cut`) and
//! in-flight window (`InFlight`), and the budget lookup (`submit.budget_ms` through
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

pub use infr_core::BenchReport;

use infr_core::error::Result;
use infr_core::{BenchSegments, run_segmented};

use crate::VulkanBackend;
use crate::recorder::Recorder;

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
///
/// # Errors
///
/// Returns an error if the queue writes no timestamps, if `record` or Vulkan command submission /
/// wait fails, or if a submitted segment comes back untimed.
pub fn run(
    be: &VulkanBackend,
    ops: usize,
    record: impl FnMut(&Recorder<'_>, usize) -> Result<()>,
) -> Result<BenchReport> {
    run_segmented(
        &mut VulkanSegments {
            be,
            record,
            open: None,
        },
        ops,
        be.work_cut_budget_ns(),
    )
}

/// [`BenchSegments`] over a backend's recorders.
struct VulkanSegments<'a, F> {
    be: &'a VulkanBackend,
    record: F,
    open: Option<Recorder<'a>>,
}

impl<F: FnMut(&Recorder<'_>, usize) -> Result<()>> BenchSegments for VulkanSegments<'_, F> {
    type Pending = crate::recorder::PendingSegment;

    fn probe(&mut self, n: usize) -> Result<Option<u64>> {
        let rec = self.be.recorder()?;
        for k in 0..n {
            if let Err(e) = (self.record)(&rec, k).and_then(|()| rec.take_failure()) {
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
        if let Err(e) = (self.record)(&rec, k).and_then(|()| rec.take_failure()) {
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

    /// A tiny `submit.budget_ms` splits a real run into several segments, each inside the budget
    /// plus one op. Device: whichever `INFR_DEV` picks.
    #[test]
    #[ignore = "requires a Vulkan-capable GPU"]
    fn a_tiny_budget_splits_a_run_into_segments_inside_it() {
        use infr_core::Backend;
        use infr_core::backend::BufferUsage;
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
