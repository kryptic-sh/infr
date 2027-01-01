//! Runtime for the `profile` feature's build-time instrumentation (see `infr-prof` and
//! docs/perf/playbook.md § "Build-time auto-instrumentation").
//!
//! `#[infr_prof::instrument]` rewrites every `fn` it covers to open a [`Site`]-keyed span at
//! entry via [`enter`]; the returned RAII [`Guard`] closes the span on any exit path (`?`,
//! `return`, panic unwind). Accounting is strictly thread-local on the hot path — a
//! `thread_local!` span stack plus a per-thread fixed-size accumulator table — so there is no
//! shared-state contention. Accumulator slots are `AtomicU64`s written with plain
//! load-then-store `Relaxed` ops (single writer: the owning thread); the atomics exist only so
//! the exit-time reporter may read tables of threads that are still alive (rayon workers never
//! unwind their TLS). The merged report prints to stderr at process exit (`atexit`), sorted by
//! self time, and is also written as JSON to `$INFR_PROF_OUT` if set.
//!
//! Metrics per site: call count, inclusive total (recursion-aware: only the outermost frame of
//! a site on a given thread adds to total), self time (inclusive minus instrumented children),
//! and average self per call. `self%` is self time over the process's wall time, so with several
//! threads running instrumented code the column can add up to more than 100%.
//!
//! This crate compiles to dead code in default builds — nothing calls it unless a crate was
//! built with the `profile` cargo feature.
//!
//! It ALSO hosts the process-wide **per-op device aggregate** ([`gpu_add`] / [`gpu_reset`]): every
//! backend's per-op profiler folds its per-forward/per-submit rows in here through the shared
//! reporter (`infr_core::prof::OpProf`), and the exit report prints them as a separate device
//! section (and a `"gpu"` array in the `INFR_PROF_OUT` JSON). A dependent crate's extra report
//! section (the per-backend `[prof:<backend>]` op tables) prints from the same exit report through
//! [`set_report_section`]. This path is runtime-gated
//! (`INFR_PROF_OPS`, via `prof.per_op()`), not build-gated — in a default build
//! with the knob set, the exit report contains only the device section; in a
//! `--features profile` build it merges with the host function table in one report.

mod device;
mod report;
mod span;

pub use device::{
    UntimedReplayKind, arm_device_report, device_report_armed, gpu_add, gpu_reset, gpu_rows,
    note_metal_untimed_replay, note_untimed_replay, note_untimed_replay_for, profiling_suppressed,
    set_profiling_suppressed, untimed_replays_for,
};
pub use report::{report, set_profile_out, set_report_section};
pub use span::{Guard, Site, enter};

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
