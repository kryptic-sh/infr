//! Where a recording is cut into segments, and the window of the segments submitted and not yet
//! waited. In production the dispatch cap, its ratchet and a forward's timing are in `pacing.rs`;
//! the work budget is `submit.budget_ms`, through `WorkModel` in `work.rs`, and `pacing.rs` applies
//! the kill switch to it.
//!
//! The paths that cut share what fits them, and differ here:
//! - a cut dispatch (`Recorder::rollover`) opens its fresh command buffer BEFORE it submits the old
//!   one, so the recorder holds a recording buffer on every error exit, and it works in the middle
//!   of an op, inside the `Recorder`: it shares the window only;
//! - a staging-ring rotation (`rotate_stream`) cuts when a ring half fills, which for a paged MoE
//!   layer can be in the middle of an op, and shares `close_and_continue` only, not the limits or
//!   the window: it keeps one unwaited segment per ring half in `PagedStream::pending`, and waits
//!   for the one in the half it is about to reuse;
//! - a decode recording (`record_decode_replay`) opens its next persistent recorder before it
//!   closes the old one, and submits nothing: it shares the limits only;
//! - a router readback (`sync_stream`) waits for the queue to drain, so the recorder it opens needs
//!   no seed barrier;
//! - the bench runner (`crate::bench`) opens a segment at the first op recorded into it and seeds
//!   the first one too: it shares the limits and the window.

use std::collections::VecDeque;

use crate::VulkanBackend;

/// Why a forward closed the open segment and submitted it before its recording ended — without
/// waiting, except for [`SegmentCut::Drain`], which waits for the queue. `Watchdog`, `Work` and
/// `Early` are the cuts of the adapter's `execute_static` at an op boundary, checked in that order
/// by [`segment_cut`]: the splitter's two bounds first, so the early cadence can only ever add cuts
/// to the ones the splitter makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SegmentCut {
    /// The submit splitter's dispatch cap (`VulkanShared::submit_dispatch_cap`) was reached.
    Watchdog = 0,
    /// The paged forwards' early-submit cadence (`paging.early_submit_dispatches`) was reached.
    Early = 1,
    /// A paged forward's staging ring half was full (the adapter's `rotate_stream`); for a paged
    /// MoE layer this can be in the middle of an op.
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

/// The bounds one recording closes its segments at (each `0` = off), read once when it starts.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SegmentLimits {
    dispatch_cap: usize,
    /// The estimated work, in ns, one segment may hold.
    pub(crate) work_budget_ns: u64,
}

impl SegmentLimits {
    /// A forward's: the splitter's cap, the decode one for a single-token graph, and the work
    /// bound.
    pub(crate) fn forward(be_: &VulkanBackend, single_token: bool) -> Self {
        Self {
            dispatch_cap: if single_token {
                be_.decode_submit_cap()
            } else {
                be_.submit_dispatch_cap()
            },
            work_budget_ns: be_.work_cut_budget_ns(),
        }
    }

    /// A decode recording's: the decode cap alone. A recording has no work-bound cut
    /// (`docs/internals/dispatch.md`, "Coverage per path"; `docs/backlog.md`, B226).
    pub(crate) fn decode_recording(be_: &VulkanBackend) -> Self {
        Self {
            dispatch_cap: be_.decode_submit_cap(),
            work_budget_ns: 0,
        }
    }

    /// A bench's, from the forwards' work bound (`VulkanBackend::work_cut_budget_ns`): no dispatch
    /// cap, and never more than [`infr_core::SUBMIT_BUDGET_NS`], which is also what a disabled
    /// splitter's `0` becomes. A bench has no estimate to be trusted with the larger budget a fast
    /// device gets, and it is never unbounded.
    pub(crate) fn bench(work_cut_budget_ns: u64) -> Self {
        Self {
            dispatch_cap: 0,
            work_budget_ns: match work_cut_budget_ns {
                0 => infr_core::SUBMIT_BUDGET_NS,
                ns => ns.min(infr_core::SUBMIT_BUDGET_NS),
            },
        }
    }

    /// Which cut, if any, a segment holding `dispatches` dispatches and `work_ns` of work takes
    /// under these bounds and the paged `early` cadence (`0` = off). See [`segment_cut`].
    pub(crate) fn cut(&self, dispatches: usize, work_ns: u64, early: usize) -> Option<SegmentCut> {
        segment_cut(
            dispatches,
            self.dispatch_cap,
            work_ns,
            self.work_budget_ns,
            early,
        )
    }
}

/// In-flight segments allowed at once. Each one pins a command buffer plus its descriptor
/// pools until the GPU is done reading them, and the devices that split are exactly the
/// memory-tight ones — letting every segment of a forward pile up (6+ on a Qwen3-8B prefill
/// chunk) is what made RADV report `Not enough memory for command submission` on the 2-CU
/// iGPU under the validation layer. Two keeps the pipeline full — the CPU records segment
/// N+1 while the GPU chews N — at a bounded, constant cost.
pub(crate) const MAX_INFLIGHT: usize = 2;

/// The window of segments submitted and not yet waited, oldest first, held to [`MAX_INFLIGHT`].
/// Iterating it, or dropping it, goes oldest first.
pub(crate) struct InFlight<P> {
    segments: VecDeque<P>,
}

impl<P> Default for InFlight<P> {
    fn default() -> Self {
        Self {
            segments: VecDeque::new(),
        }
    }
}

impl<P> InFlight<P> {
    /// Adds the newest segment and hands back the oldest once the window is past its bound, for
    /// the caller to wait for. Queue execution is FIFO, so by the time segment N+2 is recorded the
    /// GPU has almost always finished N, and that wait is free.
    #[must_use]
    pub(crate) fn push(&mut self, segment: P) -> Option<P> {
        self.segments.push_back(segment);
        if self.segments.len() > MAX_INFLIGHT {
            self.segments.pop_front()
        } else {
            None
        }
    }
}

impl<P> IntoIterator for InFlight<P> {
    type Item = P;
    type IntoIter = std::collections::vec_deque::IntoIter<P>;

    fn into_iter(self) -> Self::IntoIter {
        self.segments.into_iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_holds_the_dispatches_and_the_work_each_to_its_own_limit() {
        let limits = SegmentLimits {
            dispatch_cap: 64,
            work_budget_ns: 1000,
        };
        assert_eq!(limits.cut(64, 0, 0), Some(SegmentCut::Watchdog));
        assert_eq!(limits.cut(1, 1000, 0), Some(SegmentCut::Work));
        assert_eq!(limits.cut(16, 0, 16), Some(SegmentCut::Early));
        assert_eq!(limits.cut(63, 999, 0), None);
    }

    #[test]
    fn a_bench_is_cut_by_work_alone_and_never_left_unbounded() {
        let most = infr_core::SUBMIT_BUDGET_NS;
        assert_eq!(SegmentLimits::bench(0).work_budget_ns, most);
        assert_eq!(SegmentLimits::bench(most * 2).work_budget_ns, most);
        assert_eq!(SegmentLimits::bench(most / 2).work_budget_ns, most / 2);
        assert_eq!(SegmentLimits::bench(0).cut(usize::MAX, 0, 0), None);
    }

    #[test]
    fn the_window_hands_back_the_oldest_segment_once_past_its_bound() {
        let mut window = InFlight::default();
        for k in 0..MAX_INFLIGHT {
            assert_eq!(window.push(k), None);
        }
        for k in MAX_INFLIGHT..3 * MAX_INFLIGHT {
            assert_eq!(window.push(k), Some(k - MAX_INFLIGHT));
        }
    }

    #[test]
    fn a_drained_window_yields_what_it_still_holds_oldest_first() {
        let mut window = InFlight::default();
        for k in 0..=MAX_INFLIGHT {
            let _ = window.push(k);
        }
        assert!(window.into_iter().eq(1..=MAX_INFLIGHT));
    }
}
