//! The exit report: the two tables and the note as text, and the JSON.

use crate::device::{
    GPU_NONFINITE, UntimedReplayKind, device_report_armed, gpu_rows, untimed_replays,
    untimed_replays_for,
};
#[cfg(doc)]
use crate::device::{arm_device_report, gpu_add, note_metal_untimed_replay, note_untimed_replay};
use crate::span::{GLOBAL, Row, collect};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

/// The exit report's one line about what its device section is missing, or `None` when it
/// misses nothing worth saying. `has_rows` is whether the device section has any rows.
pub fn device_report_note(
    armed: bool,
    has_rows: bool,
    vulkan_untimed: u64,
    metal_untimed: u64,
) -> Option<String> {
    if !armed {
        return None;
    }
    match (has_rows, vulkan_untimed, metal_untimed) {
        (true, 0, 0) => None,
        (true, n, 0) => Some(format!(
            "  ({n} replayed forwards are not in this table: the replay tape carries no \
             timestamps. INFR_SEAM_REPLAY=0 times them.)"
        )),
        (true, 0, n) => Some(format!(
            "  ({n} replayed forwards are not in this table: on Metal the recorded token is \
             attributed and replayed ones are not. INFR_SEAM_REPLAY=0 times them.)"
        )),
        (true, v, m) => Some(format!(
            "  ({} replayed forwards are not in this table ({v} Vulkan without timestamps, {m} \
             Metal unwalked replays). INFR_SEAM_REPLAY=0 times them.)",
            v + m
        )),
        (false, 0, 0) => Some(
            "== per-op device report: empty. No dispatch was device-timed (on Metal, device \
             time needs prof.metal_device_time) =="
                .to_string(),
        ),
        (false, n, 0) => Some(format!(
            "== per-op device report: empty. {n} replayed forwards ran from the replay tape, \
             which carries no timestamps. INFR_SEAM_REPLAY=0 times them =="
        )),
        (false, 0, n) => Some(format!(
            "== per-op device report: empty. {n} replayed forwards ran on Metal without walking \
             ops (only the recorded token is attributed). INFR_SEAM_REPLAY=0 times them =="
        )),
        (false, v, m) => Some(format!(
            "== per-op device report: empty. {} replayed forwards were not timed ({v} Vulkan \
             without timestamps, {m} Metal unwalked replays). INFR_SEAM_REPLAY=0 times them ==",
            v + m
        )),
    }
}

/// A [report section](set_report_section) contributed by a dependent crate, written to the exit
/// report's own stderr writer; returns whether it wrote anything.
type ReportSection = fn(&mut dyn std::io::Write) -> bool;

/// The extra report section a dependent crate contributes, printed from [`report`] after its own
/// two sections. `infr_core::prof` registers the per-backend `[prof:<backend>]` op tables here:
/// their rows and format live there, and this crate cannot reach into it (the dependency runs the
/// other way). The printer returns whether it wrote anything.
static REPORT_SECTION: Mutex<Option<ReportSection>> = Mutex::new(None);

/// Install `f` as [`report`]'s extra section, printed once at process exit with the report's own
/// writer. Installs the exit report's `atexit` hook too, so a section is printed even in a run
/// that never touched the device aggregate. A second call replaces the first, so re-registering can
/// never double-print a section.
///
/// `infr_core::prof` is the one caller: it folds every backend's per-op rows into one table per
/// backend across the whole run and prints that table here rather than once per submit.
pub fn set_report_section(f: ReportSection) {
    let _ = crate::span::global(); // the atexit hook that prints the section
    *REPORT_SECTION.lock().unwrap_or_else(|e| e.into_inner()) = Some(f);
}

/// Write the registered extra report section to `out`, if there is one. Returns whether it wrote
/// anything — a section with no rows says so, and then [`report`] prints nothing on its behalf.
pub fn write_report_section(out: &mut dyn std::io::Write) -> bool {
    let section = *REPORT_SECTION.lock().unwrap_or_else(|e| e.into_inner());
    section.is_some_and(|f| f(out))
}

/// Where [`report`] writes its JSON report — the resolved `prof.out` (`INFR_PROF_OUT`),
/// PUSHED here at startup by whoever owns the `Config` (`infr-cli`'s `main`, beside
/// `publish_thread_count`). `None`/empty = no JSON, stderr report only.
///
/// It is report state on this crate's existing process-global reporter, not a `Config` bridge: the
/// report runs from a C `atexit` hook — `extern "C" fn report_at_exit()` — which has no receiver,
/// no arguments and no config to borrow, and `infr-prof-rt` cannot depend on `infr-core` to fetch
/// one (the dependency runs the other way). `PROFILING_SUPPRESSED` in the `device` module exists
/// for the same reason.
pub static PROFILE_OUT: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Install the resolved `prof.out`. Call once at startup, before the process can exit.
/// An empty path is stored as-is and treated as "no JSON" by [`report`], matching the old
/// `INFR_PROF_OUT=` grammar exactly.
pub fn set_profile_out(path: Option<&Path>) {
    *PROFILE_OUT.lock().unwrap_or_else(|e| e.into_inner()) = path.map(Path::to_path_buf);
}

/// The installed [`PROFILE_OUT`], cloned out from under the lock (the reporter must not hold it
/// while it writes a file).
pub fn profile_out() -> Option<PathBuf> {
    PROFILE_OUT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

fn fmt_ns(ns: u64) -> String {
    if ns >= 10_000_000_000 {
        format!("{:.1}s", ns as f64 / 1e9)
    } else if ns >= 1_000_000_000 {
        format!("{:.2}s", ns as f64 / 1e9)
    } else if ns >= 1_000_000 {
        format!("{:.1}ms", ns as f64 / 1e6)
    } else if ns >= 1_000 {
        format!("{:.1}us", ns as f64 / 1e3)
    } else {
        format!("{ns}ns")
    }
}

/// Print the merged profile to stderr and, if `INFR_PROF_OUT` is set, write the full table
/// as JSON to that path. Two sections, each printed only when it has data: the host function
/// table (build-time instrumentation, `--features profile` builds) and the GPU op aggregate
/// (runtime `INFR_PROF_OPS` timestamps fed via [`gpu_add`]). Once profiling was asked for
/// ([`arm_device_report`]), one more line says why the device section is empty, or how many
/// replayed forwards it is missing; the JSON carries that count as `untimed_replays`. After both
/// comes the extra section a dependent crate registered with [`set_report_section`] — the
/// per-backend `[prof:<backend>]` op tables, folded over the whole run. Runs automatically at
/// process exit. It reports once per process: calling it ends the profile, and the exit-time report
/// (or a second call) then prints nothing.
pub fn report() {
    // atexit may fire in odd states; never run twice.
    static DONE: AtomicBool = AtomicBool::new(false);
    if DONE.swap(true, Relaxed) {
        return;
    }
    if GLOBAL.get().is_none() {
        return;
    }
    let (rows, n_threads, wall_ns) = collect();
    let mut gpu: Vec<(String, f64, u64)> = gpu_rows();
    // total_cmp, not partial_cmp().unwrap(): a bad timestamp delta can yield a NaN `us`, and
    // panicking here would abort the whole process from inside the atexit reporter. total_cmp
    // is a total order (NaN sorts deterministically) so the report always prints.
    gpu.sort_by(|a, b| b.1.total_cmp(&a.1));
    let vulkan_untimed = untimed_replays_for(UntimedReplayKind::Vulkan);
    let metal_untimed = untimed_replays_for(UntimedReplayKind::Metal);
    let untimed = untimed_replays();
    let nonfinite = GPU_NONFINITE.load(Relaxed);
    let armed = device_report_armed();
    // This is the REPORT the user asked for by building with the `profile` feature or setting
    // `INFR_PROF_OPS`, and it runs from a C `atexit` hook (see `report_at_exit`). Two reasons it
    // must not go through `tracing`: a per-line level/target prefix would destroy the column
    // alignment the table IS, and at `atexit` the CLI's subscriber guard may already be gone. A
    // failed write to stderr has nowhere to be reported, so the JSON below is still written.
    let mut out = std::io::stderr().lock();
    let printed = write_report(
        &mut out,
        &rows,
        &gpu,
        DeviceNotes {
            armed,
            untimed: vulkan_untimed,
            metal_untimed,
            nonfinite,
        },
        n_threads,
        wall_ns,
    )
    .unwrap_or(true);
    // A dependent crate's section (the per-backend `[prof:<backend>]` op tables, see
    // `set_report_section`) prints after these two: one table per backend, folded over the whole
    // run, never once per submit.
    let section = write_report_section(&mut out);
    drop(out);
    if !printed && !section {
        return;
    }
    if let Some(path) = profile_out()
        && !path.as_os_str().is_empty()
    {
        use std::io::Write;
        let mut stderr = std::io::stderr();
        match write_json(&path, &rows, &gpu, untimed, nonfinite, n_threads, wall_ns) {
            Ok(()) => {
                let _ = writeln!(stderr, "profile JSON written to {}", path.display());
            }
            Err(e) => {
                let _ = writeln!(
                    stderr,
                    "failed to write INFR_PROF_OUT={}: {e}",
                    path.display()
                );
            }
        }
    }
}

/// What the device section of a report says about itself beyond its rows.
#[derive(Clone, Copy)]
pub struct DeviceNotes {
    /// Per-op profiling was asked for ([`arm_device_report`]).
    pub armed: bool,
    /// Vulkan forwards replayed untimed ([`note_untimed_replay`]).
    pub untimed: u64,
    /// Metal forwards replayed untimed ([`note_metal_untimed_replay`]).
    pub metal_untimed: u64,
    /// Samples [`gpu_add`] dropped for a non-finite time.
    pub nonfinite: u64,
}

/// [`report`]'s text, written to `out`: the host function table, the device table and the note
/// on what the device table is missing, each only when it has something to say. Returns whether
/// it wrote anything, which is also whether [`report`] goes on to write its JSON.
pub fn write_report(
    out: &mut impl std::io::Write,
    rows: &[Row],
    gpu: &[(String, f64, u64)],
    notes: DeviceNotes,
    n_threads: usize,
    wall_ns: u64,
) -> std::io::Result<bool> {
    let DeviceNotes {
        armed,
        untimed,
        metal_untimed,
        nonfinite,
    } = notes;
    let note = device_report_note(armed, !gpu.is_empty(), untimed, metal_untimed);
    if rows.is_empty() && gpu.is_empty() && note.is_none() && nonfinite == 0 {
        return Ok(false);
    }
    if !rows.is_empty() {
        let accounted: u64 = rows.iter().map(|r| r.self_ns).sum();
        writeln!(out)?;
        writeln!(
            out,
            "== profile report: {} sites, {} threads, wall {} (since profiler init), accounted self {} ==",
            rows.len(),
            n_threads,
            fmt_ns(wall_ns),
            fmt_ns(accounted),
        )?;
        writeln!(
            out,
            "{:>12} {:>7} {:>12} {:>12} {:>10}  function",
            "self", "self%", "total", "calls", "avg(self)"
        )?;
        // `self%` is a share of wall time, so rows from several threads can sum past 100%.
        const TOP: usize = 50;
        for r in rows.iter().take(TOP) {
            writeln!(
                out,
                "{:>12} {:>6.2}% {:>12} {:>12} {:>10}  {}",
                fmt_ns(r.self_ns),
                100.0 * r.self_ns as f64 / wall_ns.max(1) as f64,
                fmt_ns(r.total_ns),
                r.count,
                fmt_ns(r.self_ns / r.count.max(1)),
                r.name
            )?;
        }
        if rows.len() > TOP {
            writeln!(
                out,
                "  ... {} more sites (set INFR_PROF_OUT=path for the full table as JSON)",
                rows.len() - TOP
            )?;
        }
    }
    if !gpu.is_empty() {
        let total_us: f64 = gpu.iter().map(|(_, us, _)| us).sum();
        let total_n: u64 = gpu.iter().map(|(_, _, n)| n).sum();
        writeln!(out)?;
        writeln!(
            out,
            "== per-op device report: {} ops, {total_n} dispatches, device total {} (every backend, all submits; warmup excluded where the bench resets) ==",
            gpu.len(),
            fmt_ns((total_us * 1e3) as u64),
        )?;
        writeln!(
            out,
            "{:>12} {:>7} {:>12} {:>10}  gpu op",
            "total", "gpu%", "dispatches", "avg"
        )?;
        for (label, us, count) in gpu {
            writeln!(
                out,
                "{:>12} {:>6.2}% {:>12} {:>10}  {label}",
                fmt_ns((us * 1e3) as u64),
                100.0 * us / total_us.max(f64::MIN_POSITIVE),
                count,
                fmt_ns((us * 1e3) as u64 / count.max(&1)),
            )?;
        }
    }
    if nonfinite > 0 {
        if gpu.is_empty() {
            writeln!(out)?;
        }
        writeln!(
            out,
            "(dropped {nonfinite} device samples whose time was not finite: not in this table)"
        )?;
    }
    if let Some(note) = note {
        if gpu.is_empty() && nonfinite == 0 {
            writeln!(out)?;
        }
        writeln!(out, "{note}")?;
    }
    Ok(true)
}

/// `s` as the inside of a JSON string: `\`, `"` and every control character escaped.
pub fn json_escape(s: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => write!(out, "\\u{:04x}", c as u32).expect("write to a String"),
            c => out.push(c),
        }
    }
    out
}

pub fn write_json(
    path: &Path,
    rows: &[Row],
    gpu: &[(String, f64, u64)],
    untimed_replays: u64,
    nonfinite: u64,
    n_threads: usize,
    wall_ns: u64,
) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write_json_to(
        &mut f,
        rows,
        gpu,
        untimed_replays,
        nonfinite,
        n_threads,
        wall_ns,
    )
}

pub fn write_json_to<W: std::io::Write>(
    f: &mut W,
    rows: &[Row],
    gpu: &[(String, f64, u64)],
    untimed_replays: u64,
    nonfinite: u64,
    n_threads: usize,
    wall_ns: u64,
) -> std::io::Result<()> {
    writeln!(f, "{{")?;
    writeln!(f, "  \"wall_ns\": {wall_ns},")?;
    writeln!(f, "  \"threads\": {n_threads},")?;
    writeln!(f, "  \"untimed_replays\": {untimed_replays},")?;
    writeln!(f, "  \"nonfinite_gpu_samples\": {nonfinite},")?;
    writeln!(f, "  \"sites\": [")?;
    for (i, r) in rows.iter().enumerate() {
        let name = json_escape(&r.name);
        let comma = if i + 1 < rows.len() { "," } else { "" };
        writeln!(
            f,
            "    {{\"name\": \"{name}\", \"calls\": {}, \"total_ns\": {}, \"self_ns\": {}}}{comma}",
            r.count, r.total_ns, r.self_ns
        )?;
    }
    writeln!(f, "  ],")?;
    writeln!(f, "  \"gpu\": [")?;
    for (i, (label, us, count)) in gpu.iter().enumerate() {
        let label = json_escape(label);
        let comma = if i + 1 < gpu.len() { "," } else { "" };
        writeln!(
            f,
            "    {{\"label\": \"{label}\", \"dispatches\": {count}, \"total_us\": {us:.1}}}{comma}",
        )?;
    }
    writeln!(f, "  ]")?;
    writeln!(f, "}}")?;
    f.flush()?;
    Ok(())
}
