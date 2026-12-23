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
//! section (and a `"gpu"` array in the `INFR_PROF_OUT` JSON). This path is runtime-gated
//! (`INFR_PROF_OPS`, via `prof.per_op()`), not build-gated — in a default build
//! with the knob set, the exit report contains only the device section; in a
//! `--features profile` build it merges with the host function table in one report.
//!
//! Vulkan fed this alone until U3. metal and the cpu backend each accumulated and printed
//! their own totals and appeared nowhere in the exit report or the JSON — so "correlate the host
//! function table against device op time" was accidentally a vulkan-only capability.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Hard cap on distinct instrumented call sites. Sites past the cap are counted but not timed
/// (reported as `[dropped]`). 8192 * 24 B = 192 KiB per thread — cheap for a profiling build.
const MAX_SITES: usize = 8192;

/// Enter count for span sites whose id landed at or past [`MAX_SITES`] (never timed, no
/// per-thread slot). Surfaced by [`collect`] as one count-only `[dropped]` aggregate row so
/// over-cap activity is visible instead of vanishing silently. A real `fetch_add` (not the
/// single-writer store used for slots) since any thread may hit it — but it is the cold path
/// (only reached once a build has >8192 distinct instrumented sites), so the cost is irrelevant.
static DROPPED: AtomicU64 = AtomicU64::new(0);

/// One static per instrumented `fn`, created by the `#[infr_prof::instrument]` expansion.
/// The id is assigned lazily on first call (relaxed fast path, mutex slow path).
pub struct Site {
    module: &'static str,
    name: &'static str,
    /// 0 = unassigned; otherwise site index + 1.
    id: AtomicU32,
}

impl Site {
    pub const fn new(module: &'static str, name: &'static str) -> Self {
        Self {
            module,
            name,
            id: AtomicU32::new(0),
        }
    }

    #[inline]
    fn id(&'static self) -> u32 {
        let id = self.id.load(Relaxed);
        if id != 0 {
            return id - 1;
        }
        self.register()
    }

    #[cold]
    fn register(&'static self) -> u32 {
        let g = global();
        let mut names = g.names.lock().unwrap_or_else(|e| e.into_inner());
        // Double-check under the lock (another thread may have registered this site).
        let id = self.id.load(Relaxed);
        if id != 0 {
            return id - 1;
        }
        let idx = names.len() as u32;
        names.push((self.module, self.name));
        self.id.store(idx + 1, Relaxed);
        idx
    }
}

struct Slot {
    count: AtomicU64,
    total_ns: AtomicU64,
    self_ns: AtomicU64,
}

/// Per-thread accumulator table, shared with the global registry so the exit reporter can read
/// it while worker threads (rayon pools, spin pools) are still parked.
struct AccumTable {
    slots: Box<[Slot]>,
}

impl AccumTable {
    fn new() -> Self {
        let mut v = Vec::with_capacity(MAX_SITES);
        for _ in 0..MAX_SITES {
            v.push(Slot {
                count: AtomicU64::new(0),
                total_ns: AtomicU64::new(0),
                self_ns: AtomicU64::new(0),
            });
        }
        Self {
            slots: v.into_boxed_slice(),
        }
    }
}

/// Single-writer add: plain load+store (a `mov`, not `lock xadd`) — the owning thread is the
/// only writer; the reporter only reads.
#[inline]
fn add(a: &AtomicU64, v: u64) {
    a.store(a.load(Relaxed).wrapping_add(v), Relaxed);
}

struct Frame {
    id: u32,
    start: Instant,
    /// Nanoseconds spent in instrumented callees of this frame (for self-time).
    child_ns: u64,
}

struct ThreadProf {
    table: Arc<AccumTable>,
    stack: Vec<Frame>,
    /// Per-site recursion depth on this thread (inclusive total only counts the outermost).
    depth: Vec<u32>,
}

impl ThreadProf {
    fn new() -> Self {
        // Register this thread's 192 KiB table in the global vec and NEVER deregister it. This
        // is intentional: rayon/spin workers park (they never unwind their TLS), so the exit
        // reporter must still be able to read a parked worker's table — a `Weak` that dropped
        // when the thread parked would lose that data. The `tables` vec therefore grows by one
        // Arc per thread that ever runs instrumented code and is retained for the process
        // lifetime. That is bounded here: this engine uses fixed-size rayon pools plus the main
        // thread, so the count is small and constant. CAVEAT: a workload that spawns unbounded
        // *transient* threads would grow this vec without bound (and lengthen the reporter's
        // per-thread scan). If that ever becomes a real pattern, switch `tables` to hold
        // `Weak<AccumTable>` and prune upgrades that fail in `collect` — accepting that a
        // transient thread's data is lost once it fully exits.
        let table = Arc::new(AccumTable::new());
        global()
            .tables
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(table.clone());
        Self {
            table,
            stack: Vec::with_capacity(64),
            depth: Vec::new(),
        }
    }
}

thread_local! {
    static TP: RefCell<ThreadProf> = RefCell::new(ThreadProf::new());
}

struct Global {
    names: Mutex<Vec<(&'static str, &'static str)>>,
    tables: Mutex<Vec<Arc<AccumTable>>>,
    start: Instant,
}

static GLOBAL: OnceLock<Global> = OnceLock::new();

fn run_at_exit_guarded(f: impl FnOnce() + std::panic::UnwindSafe) {
    let _ = std::panic::catch_unwind(f);
}

fn global() -> &'static Global {
    GLOBAL.get_or_init(|| {
        // SAFETY: the declaration is C's `int atexit(void (*)(void))`.
        extern "C" {
            fn atexit(cb: extern "C" fn()) -> i32;
        }
        extern "C" fn report_at_exit() {
            run_at_exit_guarded(report);
        }
        // SAFETY: `report_at_exit` is a function of this program with the signature `atexit`
        // takes, and no panic unwinds out of it (`run_at_exit_guarded` catches it). A non-zero
        // result only means there will be no exit report, which nothing here can act on.
        unsafe {
            atexit(report_at_exit);
        }
        Global {
            names: Mutex::new(Vec::new()),
            tables: Mutex::new(Vec::new()),
            start: Instant::now(),
        }
    })
}

/// Process-wide per-op device aggregate: label → (total µs, dispatch count). Fed by every
/// backend's profiler through the shared reporter; printed as the device section of [`report`].
/// A Mutex is fine — this is touched once per submit/forward (not per dispatch), profiling only.
static GPU: Mutex<Vec<(String, f64, u64)>> = Mutex::new(Vec::new());

/// Samples [`gpu_add`] refused because their time was not finite, since the last [`gpu_reset`].
static GPU_NONFINITE: AtomicU64 = AtomicU64::new(0);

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
static DEVICE_REPORT_ARMED: AtomicBool = AtomicBool::new(false);

/// Forwards replayed from a recorded decode tape while profiling was on, since the last
/// [`gpu_reset`]: decode steps (a chain of `n` counts `n`) and MTP draft-head forwards. A replay
/// carries no timestamps, so its dispatches are missing from the aggregate. A decode split across
/// devices adds nothing: `infr-vulkan`'s multi-device wrappers run every segment on the static
/// path, which is timed.
static UNTIMED_REPLAYS: AtomicU64 = AtomicU64::new(0);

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
fn untimed_replays() -> u64 {
    UNTIMED_REPLAYS.load(Relaxed)
}

/// The exit report's one line about what its device section is missing, or `None` when it
/// misses nothing worth saying. `has_rows` is whether the device section has any rows.
fn device_report_note(armed: bool, has_rows: bool, untimed: u64) -> Option<String> {
    if !armed {
        return None;
    }
    match (has_rows, untimed) {
        (true, 0) => None,
        (true, n) => Some(format!(
            "  ({n} replayed forwards are not in this table: the replay tape carries no \
             timestamps. INFR_SEAM_REPLAY=0 times them.)"
        )),
        (false, 0) => Some(
            "== per-op device report: empty. No dispatch was device-timed (on Metal, device \
             time needs prof.metal_device_time) =="
                .to_string(),
        ),
        (false, n) => Some(format!(
            "== per-op device report: empty. {n} replayed forwards ran from the replay tape, \
             which carries no timestamps. INFR_SEAM_REPLAY=0 times them =="
        )),
    }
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

/// Where [`report`] writes its JSON report — the resolved `prof.out` (`INFR_PROF_OUT`),
/// PUSHED here at startup by whoever owns the `Config` (`infr-cli`'s `main`, beside
/// `publish_thread_count`). `None`/empty = no JSON, stderr report only.
///
/// It is report state on this crate's existing process-global reporter, not a `Config` bridge
/// (R4): the report runs from a C `atexit` hook — `extern "C" fn report_at_exit()` — which has no
/// receiver, no arguments and no config to borrow, and `infr-prof-rt` cannot depend on `infr-core`
/// to fetch one (the dependency runs the other way). It sits next to [`PROFILING_SUPPRESSED`], which
/// exists for the same reason.
static PROFILE_OUT: Mutex<Option<String>> = Mutex::new(None);

/// Install the resolved `prof.out`. Call once at startup, before the process can exit.
/// An empty path is stored as-is and treated as "no JSON" by [`report`], matching the old
/// `INFR_PROF_OUT=` grammar exactly.
pub fn set_profile_out(path: Option<&str>) {
    *PROFILE_OUT.lock().unwrap_or_else(|e| e.into_inner()) = path.map(str::to_owned);
}

/// The installed [`PROFILE_OUT`], cloned out from under the lock (the reporter must not hold it
/// while it writes a file).
fn profile_out() -> Option<String> {
    PROFILE_OUT
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Open a span for `site` on the current thread. Returns an RAII guard; span closes when the
/// guard drops (any exit path). Must be strictly LIFO per thread — guaranteed because the guard
/// is a local of the instrumented fn.
#[inline]
pub fn enter(site: &'static Site) -> Guard {
    let id = site.id();
    // try_with: during thread teardown the TLS is gone — record nothing rather than panic.
    let active = TP
        .try_with(|tp| {
            let mut tp = tp.borrow_mut();
            let idx = id as usize;
            if tp.depth.len() <= idx {
                tp.depth.resize(idx + 1, 0);
            }
            tp.depth[idx] += 1;
            tp.stack.push(Frame {
                id,
                start: Instant::now(),
                child_ns: 0,
            });
        })
        .is_ok();
    Guard {
        active,
        _not_send: std::marker::PhantomData,
    }
}

/// RAII span guard returned by [`enter`].
///
/// Dropping a guard pops from the calling thread's thread-local span stack, so `Guard` is
/// `!Send + !Sync` to prevent moving or sharing it across threads.
///
/// ```compile_fail
/// fn assert_send<T: Send>() {}
/// assert_send::<infr_prof_rt::Guard>();
/// ```
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<infr_prof_rt::Guard>();
/// ```
pub struct Guard {
    active: bool,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Drop for Guard {
    #[inline]
    fn drop(&mut self) {
        if !self.active {
            return;
        }
        let end = Instant::now();
        let _ = TP.try_with(|tp| {
            let mut tp = tp.borrow_mut();
            let Some(frame) = tp.stack.pop() else { return };
            let elapsed = end.duration_since(frame.start).as_nanos() as u64;
            let self_ns = elapsed.saturating_sub(frame.child_ns);
            let idx = frame.id as usize;
            tp.depth[idx] -= 1;
            let outermost = tp.depth[idx] == 0;
            if let Some(parent) = tp.stack.last_mut() {
                parent.child_ns += elapsed;
            }
            if idx < MAX_SITES {
                let slot = &tp.table.slots[idx];
                add(&slot.count, 1);
                add(&slot.self_ns, self_ns);
                if outermost {
                    add(&slot.total_ns, elapsed);
                }
            } else {
                // Over the site cap: no slot exists to time this into. Count it so the exit
                // report can surface a single `[dropped]` aggregate instead of losing it.
                DROPPED.fetch_add(1, Relaxed);
            }
        });
    }
}

struct Row {
    name: String,
    count: u64,
    total_ns: u64,
    self_ns: u64,
}

fn collect() -> (Vec<Row>, usize, u64) {
    let g = global();
    let names = g.names.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let tables = g.tables.lock().unwrap_or_else(|e| e.into_inner());
    let n_threads = tables.len();
    let wall_ns = g.start.elapsed().as_nanos() as u64;
    let mut rows: Vec<Row> = names
        .iter()
        .map(|(m, n)| Row {
            name: format!("{m}::{n}"),
            count: 0,
            total_ns: 0,
            self_ns: 0,
        })
        .collect();
    for t in tables.iter() {
        for (i, row) in rows.iter_mut().enumerate() {
            if i >= MAX_SITES {
                break;
            }
            let s = &t.slots[i];
            row.count += s.count.load(Relaxed);
            row.total_ns += s.total_ns.load(Relaxed);
            row.self_ns += s.self_ns.load(Relaxed);
        }
    }
    rows.retain(|r| r.count > 0);
    rows.sort_by_key(|r| std::cmp::Reverse(r.self_ns));
    // Surface over-cap sites (idx >= MAX_SITES) as one count-only aggregate. self_ns == 0 keeps
    // it last in the self-time ordering; it is always present in the JSON.
    let dropped = DROPPED.load(Relaxed);
    if dropped > 0 {
        rows.push(Row {
            name: "[dropped]".to_string(),
            count: dropped,
            total_ns: 0,
            self_ns: 0,
        });
    }
    (rows, n_threads, wall_ns)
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
/// replayed forwards it is missing; the JSON carries that count as `untimed_replays`. Runs
/// automatically at process exit. It reports once per process: calling it ends the profile, and
/// the exit-time report (or a second call) then prints nothing.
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
    let mut gpu: Vec<(String, f64, u64)> = GPU.lock().unwrap_or_else(|e| e.into_inner()).clone();
    // total_cmp, not partial_cmp().unwrap(): a bad timestamp delta can yield a NaN `us`, and
    // panicking here would abort the whole process from inside the atexit reporter. total_cmp
    // is a total order (NaN sorts deterministically) so the report always prints.
    gpu.sort_by(|a, b| b.1.total_cmp(&a.1));
    let untimed = untimed_replays();
    let nonfinite = GPU_NONFINITE.load(Relaxed);
    let armed = DEVICE_REPORT_ARMED.load(Relaxed);
    // This is the REPORT the user asked for by building with the `profile` feature or setting
    // `INFR_PROF_OPS`, and it runs from a C `atexit` hook (see `report_at_exit`). Two reasons it
    // must not go through `tracing`: a per-line level/target prefix would destroy the column
    // alignment the table IS, and at `atexit` the CLI's subscriber guard may already be gone. A
    // failed write to stderr has nowhere to be reported, so the JSON below is still written.
    let printed = write_report(
        &mut std::io::stderr().lock(),
        &rows,
        &gpu,
        DeviceNotes {
            armed,
            untimed,
            nonfinite,
        },
        n_threads,
        wall_ns,
    )
    .unwrap_or(true);
    if !printed {
        return;
    }
    if let Some(path) = profile_out() {
        if !path.is_empty() {
            use std::io::Write;
            let mut stderr = std::io::stderr();
            match write_json(&path, &rows, &gpu, untimed, nonfinite, n_threads, wall_ns) {
                Ok(()) => {
                    let _ = writeln!(stderr, "profile JSON written to {path}");
                }
                Err(e) => {
                    let _ = writeln!(stderr, "failed to write INFR_PROF_OUT={path}: {e}");
                }
            }
        }
    }
}

/// What the device section of a report says about itself beyond its rows.
#[derive(Clone, Copy)]
struct DeviceNotes {
    /// Per-op profiling was asked for ([`arm_device_report`]).
    armed: bool,
    /// Forwards replayed untimed ([`note_untimed_replay`]).
    untimed: u64,
    /// Samples [`gpu_add`] dropped for a non-finite time.
    nonfinite: u64,
}

/// [`report`]'s text, written to `out`: the host function table, the device table and the note
/// on what the device table is missing, each only when it has something to say. Returns whether
/// it wrote anything, which is also whether [`report`] goes on to write its JSON.
fn write_report(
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
        nonfinite,
    } = notes;
    let note = device_report_note(armed, !gpu.is_empty(), untimed);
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
fn json_escape(s: &str) -> String {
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

fn write_json(
    path: &str,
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

fn write_json_to<W: std::io::Write>(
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

#[cfg(test)]
#[path = "lib_tests.rs"]
mod tests;
