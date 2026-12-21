use super::explicit_ctx_rung;
use crate::seam::CtxRung::{Serve, Spill};

/// With the spill off, a window the session's formats cannot hold is served as asked, in those
/// formats, where the allocation guard meets it: the rung neither cuts it nor lowers the
/// precision.
#[test]
fn an_unspilled_explicit_window_is_served_as_asked() {
    assert_eq!(explicit_ctx_rung(8000, 1, false, 5000), Serve(8000));
    assert_eq!(explicit_ctx_rung(8000, 1, false, 0), Serve(8000));
}

/// Never spill what already fits.
#[test]
fn a_fitting_window_is_served_whole() {
    assert_eq!(explicit_ctx_rung(5000, 1, false, 5000), Serve(5000));
    assert_eq!(explicit_ctx_rung(5000, 1, true, 5000), Serve(5000));
}

/// Each `--parallel` slot owns a full cache, so the demand is the window times the slots.
#[test]
fn every_slot_owns_a_cache() {
    assert_eq!(explicit_ctx_rung(4000, 2, true, 6000), Spill(4000));
    assert_eq!(explicit_ctx_rung(4000, 3, true, 6000), Spill(4000));
    assert_eq!(
        explicit_ctx_rung(4000, 1, true, 6000),
        Serve(4000),
        "one cache fits"
    );
}

/// Under `kv.overflow` a window the session's formats cannot hold is kept, spilled, never cut.
#[test]
fn overflow_spills_what_the_formats_cannot_hold() {
    assert_eq!(explicit_ctx_rung(8000, 1, true, 5000), Spill(8000));
    assert_eq!(explicit_ctx_rung(4000, 2, true, 6000), Spill(4000));
}
