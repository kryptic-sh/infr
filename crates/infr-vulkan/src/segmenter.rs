//! Where a recording is cut into segments, and the window of the segments submitted and not yet
//! waited. The backend-neutral cut decision and window live in [`infr_core`]; here we re-export
//! them and construct [`SegmentLimits`] from [`VulkanBackend`]. In production the dispatch cap,
//! its ratchet and a forward's timing are in `pacing.rs`; the work budget is `submit.budget_ms`,
//! through `WorkModel` in `work.rs`, and `pacing.rs` applies the kill switch to it.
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

#[cfg(test)]
pub use infr_core::segment_cut;
pub use infr_core::{InFlight, SegmentCut, SegmentLimits};

use crate::VulkanBackend;

/// A forward's segment bounds: the splitter's cap, the decode one for a single-token graph, and
/// the work bound.
pub fn forward_limits(be_: &VulkanBackend, single_token: bool) -> SegmentLimits {
    SegmentLimits::new(
        if single_token {
            be_.decode_submit_cap()
        } else {
            be_.submit_dispatch_cap()
        },
        be_.work_cut_budget_ns(),
    )
}

/// A decode recording's segment bounds: the decode cap alone. A recording has no work-bound cut
/// (`docs/internals/dispatch.md`, "Coverage per path"; docs/backlog/work-bound-gaps.md).
pub fn decode_recording_limits(be_: &VulkanBackend) -> SegmentLimits {
    SegmentLimits::new(be_.decode_submit_cap(), 0)
}
