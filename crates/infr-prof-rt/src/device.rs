//! The process-wide device aggregate, its replay counters and the suppression switch.

#[cfg(doc)]
use crate::report::{report, set_profile_out};
use crate::span::global;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};

/// Process-wide per-op device aggregate: label → (total µs, dispatch count). Fed by every
/// backend's profiler through the shared reporter; printed as the device section of [`report`].
/// A Mutex is fine — this is touched once per submit/forward (not per dispatch), profiling only.
pub static GPU: Mutex<Vec<(String, f64, u64)>> = Mutex::new(Vec::new());

/// Samples [`gpu_add`] refused because their time was not finite, since the last [`gpu_reset`].
pub static GPU_NONFINITE: AtomicU64 = AtomicU64::new(0);

/// Accumulate `us` device-microseconds / `count` dispatches under `label`. Registers the exit
/// report (idempotent) so a default build with only the runtime knob set still prints the
/// aggregate.
///
/// Call this through `infr_core::prof::OpProf::flush`, not directly — that is what keeps every
/// backend's label grammar, sort order and units consistent.
///
/// A non-finite `us` (a bad timestamp delta) is dropped, with its `count`, and tallied instead:
/// one NaN in the total would turn every row's `gpu%` into nonsense and put a bare `NaN` in the
/// JSON. The report says how many samples were dropped.
pub fn gpu_add(label: &str, us: f64, count: u64) {
    let _ = global(); // ensure the atexit report hook exists
    if !us.is_finite() {
        GPU_NONFINITE.fetch_add(1, Relaxed);
        return;
    }
    let mut g = GPU.lock().unwrap_or_else(|e| e.into_inner());
    match g.iter_mut().find(|(l, _, _)| l == label) {
        Some(row) => {
            row.1 += us;
            row.2 += count;
        }
        None => g.push((label.to_string(), us, count)),
    }
}

/// Clear the GPU aggregate. Benches call this after their untimed warmup so warmup dispatches
/// (pipeline compiles' first submits, cache-warming turns) don't pollute the exit report. The
/// untimed-replay and dropped-sample counts go with it, so the report's note covers the same
/// window as its rows.
pub fn gpu_reset() {
    GPU.lock().unwrap_or_else(|e| e.into_inner()).clear();
    GPU_NONFINITE.store(0, Relaxed);
    UNTIMED_REPLAYS.store(0, Relaxed);
}

/// Set once per-op profiling has been asked for (see [`arm_device_report`]), so an exit report
/// with no device rows can say why instead of printing nothing.
pub static DEVICE_REPORT_ARMED: AtomicBool = AtomicBool::new(false);

/// Forwards replayed from a recorded decode tape while profiling was on, since the last
/// [`gpu_reset`]: decode steps (a chain of `n` counts `n`) and MTP draft-head forwards. A replay
/// carries no timestamps, so its dispatches are missing from the aggregate. A decode split across
/// devices adds nothing: `infr-vulkan`'s multi-device wrappers run every segment on the static
/// path, which is timed.
pub static UNTIMED_REPLAYS: AtomicU64 = AtomicU64::new(0);

/// Whether [`note_untimed_replay`] has already told its caller to log the notice.
static UNTIMED_REPLAY_NOTICED: AtomicBool = AtomicBool::new(false);

/// Record that per-op profiling was asked for: registers the exit report, which then prints a
/// device section even when no backend timed a dispatch. `infr-cli`'s `main` calls this once from
/// the resolved `prof.ops`, beside [`set_profile_out`]; [`note_untimed_replay`] calls it too, so a
/// library caller that replays is covered without the CLI. Cheap after the first call (one load).
pub fn arm_device_report() {
    if !DEVICE_REPORT_ARMED.load(Relaxed) {
        let _ = global(); // ensure the atexit report hook exists
        DEVICE_REPORT_ARMED.store(true, Relaxed);
    }
}

/// Count `replays` forwards replayed from a recorded decode tape, which the per-op profile cannot
/// time. Returns true on the first call in the process, so the caller logs its notice exactly
/// once.
///
/// Call this through `infr_core::prof::note_untimed_replay`, not directly — that is what applies
/// the knob and the warmup suppression, and what logs the notice.
pub fn note_untimed_replay(replays: u64) -> bool {
    arm_device_report();
    UNTIMED_REPLAYS.fetch_add(replays, Relaxed);
    // A load first: this runs every decode step, and after the first one the flag is set.
    !UNTIMED_REPLAY_NOTICED.load(Relaxed) && !UNTIMED_REPLAY_NOTICED.swap(true, Relaxed)
}

/// Untimed replayed forwards counted since the last [`gpu_reset`].
pub fn untimed_replays() -> u64 {
    UNTIMED_REPLAYS.load(Relaxed)
}

/// Runtime "suppress per-op GPU profiling" flag — the non-env replacement for the old
/// `INFR_PROF_OPS` env unset/restore dance (which mutated a process-global table around a
/// rayon-parallel forward: a data race, and `set_var` is `unsafe` under edition 2024). Set true
/// around untimed warmup / cache-warming work whose dispatches must not pollute the profile; the
/// Vulkan recorder ANDs [`profiling_suppressed`] into its `INFR_PROF_OPS` construction check, so those
/// submits record no timestamps. A plain `AtomicBool`: set/cleared on the thread that spawns and
/// joins the parallel region, so its writes happen-before the workers' reads.
static PROFILING_SUPPRESSED: AtomicBool = AtomicBool::new(false);

/// Set the `PROFILING_SUPPRESSED` flag, returning the PRIOR value so the caller can restore it
/// (supports nesting). See [`profiling_suppressed`].
pub fn set_profiling_suppressed(v: bool) -> bool {
    PROFILING_SUPPRESSED.swap(v, Relaxed)
}

/// Whether per-op GPU profiling is currently suppressed (see [`set_profiling_suppressed`]). The Vulkan
/// recorder reads this at construction alongside `INFR_PROF_OPS`.
pub fn profiling_suppressed() -> bool {
    PROFILING_SUPPRESSED.load(Relaxed)
}
