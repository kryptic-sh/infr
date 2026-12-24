//! Host span accounting: call sites, the per-thread tables and the span guard.

use crate::report::report;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// Hard cap on distinct instrumented call sites. Sites past the cap are counted but not timed
/// (reported as `[dropped]`). Every thread holds a [`Slot`] for each, so this also sets the size of
/// a thread's table.
pub const MAX_SITES: usize = 8192;

/// Enter count for span sites whose id landed at or past [`MAX_SITES`] (never timed, no per-thread
/// slot). Surfaced by [`collect`] as one count-only `[dropped]` aggregate row so over-cap activity
/// is visible instead of vanishing silently. A real `fetch_add` (not the single-writer store used
/// for slots) since any thread may hit it — but it is the cold path (only reached once a build has
/// more than [`MAX_SITES`] distinct instrumented sites), so the cost is irrelevant.
pub static DROPPED: AtomicU64 = AtomicU64::new(0);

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
pub struct AccumTable {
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
        // Register this thread's table ([`MAX_SITES`] [`Slot`]s) in the global vec and NEVER
        // deregister it. This is intentional: rayon/spin workers park (they never unwind their
        // TLS), so the exit reporter must still be able to read a parked worker's table — a `Weak`
        // that dropped when the thread parked would lose that data. The `tables` vec therefore
        // grows by one Arc per thread that ever runs instrumented code and is retained for the
        // process lifetime. That is bounded here: this engine uses fixed-size rayon pools plus the
        // main thread, so the count is small and constant. CAVEAT: a workload that spawns unbounded
        // *transient* threads would grow this vec without bound (and lengthen the reporter's
        // per-thread scan). If that ever becomes a real pattern, switch `tables` to hold
        // `Weak<AccumTable>` and prune upgrades that fail in `collect` — accepting that a transient
        // thread's data is lost once it fully exits.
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

pub struct Global {
    pub names: Mutex<Vec<(&'static str, &'static str)>>,
    pub tables: Mutex<Vec<Arc<AccumTable>>>,
    pub start: Instant,
}

pub static GLOBAL: OnceLock<Global> = OnceLock::new();

pub fn run_at_exit_guarded(f: impl FnOnce() + std::panic::UnwindSafe) {
    let _ = std::panic::catch_unwind(f);
}

pub fn global() -> &'static Global {
    GLOBAL.get_or_init(|| {
        // SAFETY: the declaration is C's `int atexit(void (*)(void))`.
        unsafe extern "C" {
            fn atexit(cb: extern "C" fn()) -> i32;
        }
        extern "C" fn report_at_exit() {
            run_at_exit_guarded(report);
        }
        // SAFETY: `report_at_exit` is a function of this program with the signature `atexit` takes,
        // and no panic unwinds out of it (`run_at_exit_guarded` catches it). A non-zero result only
        // means there will be no exit report, which nothing here can act on.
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

pub struct Row {
    pub name: String,
    pub count: u64,
    pub total_ns: u64,
    pub self_ns: u64,
}

pub fn collect() -> (Vec<Row>, usize, u64) {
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
