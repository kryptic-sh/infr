//! Where a recording is cut into segments, and the window of segments submitted and not yet
//! waited.
//!
//! Backends that split long recordings into multiple command-buffer submissions (to stay under a
//! GPU hang watchdog or to pipeline staging work) share the cut decision ([`segment_cut`] /
//! [`SegmentLimits`]) and the bounded in-flight window ([`InFlight`] / [`MAX_INFLIGHT`]) here.

use std::collections::VecDeque;

use super::SUBMIT_BUDGET_NS;

/// Why a forward closed the open segment and submitted it before its recording ended — without
/// waiting, except for [`SegmentCut::Drain`], which waits for the queue. `Watchdog`, `Work` and
/// `Early` are the cuts of a forward executor at an op boundary, checked in that order by
/// [`segment_cut`]: the splitter's two bounds first, so the early submit can only ever add cuts
/// to the ones the splitter makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SegmentCut {
    /// The submit splitter's dispatch cap was reached.
    Watchdog = 0,
    /// The early-submit count was reached: a paged forward's cadence
    /// (`paging.early_submit_dispatches`) or a resident forward's single cut
    /// (`submit.early_dispatches`).
    Early = 1,
    /// A paged forward's staging ring half was full; for a paged MoE layer this can be in the
    /// middle of an op.
    Rotation = 2,
    /// A paged MoE layer that was not wholly resident read its router ids back, submitting the
    /// open segment and draining the queue.
    Drain = 3,
    /// The work recorded into the segment reached the work bound (`submit.budget_ms`).
    Work = 4,
}

impl SegmentCut {
    /// How many causes there are: the size of a per-cause segment-cut counter array.
    pub const COUNT: usize = Self::Work as usize + 1;
}

/// Which cut, if any, a segment holding `dispatches` dispatches and `work_ns` of estimated work
/// takes under the splitter's `watchdog_cap`, its `work_budget_ns` and the `early` submit count
/// (each `0` = off). Pure, so the precedence is testable without a GPU.
pub fn segment_cut(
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentLimits {
    /// Maximum dispatches per segment (`0` = off).
    pub dispatch_cap: usize,
    /// The estimated work, in ns, one segment may hold (`0` = off).
    pub work_budget_ns: u64,
}

impl SegmentLimits {
    /// Constructs segment bounds from a dispatch cap and a work budget in nanoseconds (`0` = off).
    pub const fn new(dispatch_cap: usize, work_budget_ns: u64) -> Self {
        Self {
            dispatch_cap,
            work_budget_ns,
        }
    }

    /// A bench's, from the forwards' work bound: no dispatch cap, and never more than
    /// [`SUBMIT_BUDGET_NS`], which is also what a disabled splitter's `0` becomes. A bench has no
    /// estimate to be trusted with the larger budget a fast device gets, and it is never
    /// unbounded.
    pub fn bench(work_cut_budget_ns: u64) -> Self {
        Self {
            dispatch_cap: 0,
            work_budget_ns: match work_cut_budget_ns {
                0 => SUBMIT_BUDGET_NS,
                ns => ns.min(SUBMIT_BUDGET_NS),
            },
        }
    }

    /// Which cut, if any, a segment holding `dispatches` dispatches and `work_ns` of work takes
    /// under these bounds and the `early` submit count (`0` = off). See [`segment_cut`].
    pub fn cut(&self, dispatches: usize, work_ns: u64, early: usize) -> Option<SegmentCut> {
        segment_cut(
            dispatches,
            self.dispatch_cap,
            work_ns,
            self.work_budget_ns,
            early,
        )
    }
}

/// In-flight segments allowed at once. Each one pins a command buffer plus its transient resources
/// until the GPU is done reading them, and the devices that split are exactly the memory-tight
/// ones — letting every segment of a forward pile up (6+ on a Qwen3-8B prefill chunk) is what
/// made RADV report `Not enough memory for command submission` on the 2-CU iGPU under the
/// validation layer. Two keeps the pipeline full — the CPU records segment N+1 while the GPU
/// chews N — at a bounded, constant cost.
pub const MAX_INFLIGHT: usize = 2;

/// The window of segments submitted and not yet waited, oldest first, held to [`MAX_INFLIGHT`].
/// Iterating it, or dropping it, goes oldest first.
pub struct InFlight<P> {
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
    pub fn push(&mut self, segment: P) -> Option<P> {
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

    /// A segment is cut by the splitter whenever its cap is reached, whatever the early submit
    /// count says; that count only cuts below the cap, and either count at `0` is off.
    #[test]
    fn the_watchdog_cut_takes_precedence_over_early_submit() {
        assert_eq!(segment_cut(64, 64, 0, 0, 16), Some(SegmentCut::Watchdog));
        assert_eq!(segment_cut(64, 64, 0, 0, 64), Some(SegmentCut::Watchdog));
        assert_eq!(segment_cut(20, 64, 0, 0, 16), Some(SegmentCut::Early));
        assert_eq!(segment_cut(15, 64, 0, 0, 16), None);
        assert_eq!(segment_cut(20, 0, 0, 0, 16), Some(SegmentCut::Early));
        assert_eq!(segment_cut(20, 16, 0, 0, 0), Some(SegmentCut::Watchdog));
        assert_eq!(segment_cut(1_000_000, 0, 0, 0, 0), None);
    }

    /// The work cut: a segment of FEW dispatches whose estimated work reaches the budget is cut,
    /// which the dispatch count alone (the rule before it) never did; the count cap still comes
    /// first, the early submit after, and a budget of `0` is off.
    #[test]
    fn the_work_cut_closes_a_heavy_segment_of_few_dispatches() {
        const MS: u64 = 1_000_000;
        assert_eq!(
            segment_cut(3, 128, 250 * MS, 250 * MS, 0),
            Some(SegmentCut::Work)
        );
        assert_eq!(segment_cut(3, 128, 249 * MS, 250 * MS, 0), None);
        assert_eq!(
            segment_cut(128, 128, 900 * MS, 250 * MS, 0),
            Some(SegmentCut::Watchdog)
        );
        assert_eq!(
            segment_cut(20, 0, 300 * MS, 250 * MS, 16),
            Some(SegmentCut::Work)
        );
        assert_eq!(segment_cut(20, 0, 300 * MS, 0, 16), Some(SegmentCut::Early));
        assert_eq!(segment_cut(3, 0, u64::MAX, 0, 0), None);
    }

    #[test]
    fn a_cut_holds_the_dispatches_and_the_work_each_to_its_own_limit() {
        let limits = SegmentLimits::new(64, 1000);
        assert_eq!(limits.cut(64, 0, 0), Some(SegmentCut::Watchdog));
        assert_eq!(limits.cut(1, 1000, 0), Some(SegmentCut::Work));
        assert_eq!(limits.cut(16, 0, 16), Some(SegmentCut::Early));
        assert_eq!(limits.cut(63, 999, 0), None);
    }

    #[test]
    fn a_bench_is_cut_by_work_alone_and_never_left_unbounded() {
        let most = SUBMIT_BUDGET_NS;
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
