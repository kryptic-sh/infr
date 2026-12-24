//! What refusing a safetensors header holds in all: it is checked as it is read, so a header of
//! many bad entries is refused at the first, holding nothing for the others, and the
//! `__metadata__` strings are not held at all. Of the tensors before a bad entry, only what they
//! are is held.
//!
//! In a test binary of its own, with one test: the counting `#[global_allocator]` counts every
//! thread of the process.

mod support;

use infr_gguf::Gguf;
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use support::model_dir;

struct LiveAlloc;

/// Bytes allocated and not freed, and the most of them since [`peak_above_start`] last reset it.
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn add(size: usize) {
    let live = LIVE.fetch_add(size, Ordering::SeqCst) + size;
    PEAK.fetch_max(live, Ordering::SeqCst);
}

fn remove(size: usize) {
    LIVE.fetch_sub(size, Ordering::SeqCst);
}

// SAFETY: every method forwards its arguments unchanged to `System`, so `System`'s own
// implementation keeps the `GlobalAlloc` contract. The additions only touch atomics: they neither
// allocate nor unwind.
unsafe impl GlobalAlloc for LiveAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        add(layout.size());
        // SAFETY: the caller's guarantees for this call are the ones `System.alloc` asks for.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        remove(layout.size());
        // SAFETY: every block this allocator hands out is `System`'s, so the caller's `ptr` and
        // `layout` are a live `System` block and the layout it was made with.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        add(new_size);
        // SAFETY: `ptr` is a live `System` block of `layout`, as for `dealloc`, and the caller
        // guarantees `new_size` as `System.realloc` asks.
        let new = unsafe { System.realloc(ptr, layout, new_size) };
        remove(layout.size());
        new
    }
}

#[global_allocator]
static ALLOC: LiveAlloc = LiveAlloc;

/// The most `f` held at once beyond what was held before it.
fn peak_above_start<R>(f: impl FnOnce() -> R) -> (R, usize) {
    let start = LIVE.load(Ordering::SeqCst);
    PEAK.store(start, Ordering::SeqCst);
    let res = f();
    (res, PEAK.load(Ordering::SeqCst) - start)
}

const ENTRIES: usize = 100_000;
/// The limit where no tensor is kept: far above what opening the model then holds, and well under
/// a tenth of any of these headers.
const MAX_HELD: usize = 64 << 10;
/// The limit for each tensor of a header that keeps them: room for the tensor, its name, shape and
/// name hash, and for the list while it grows, not for anything else kept per entry.
const MAX_HELD_PER_TENSOR: usize = 200;

#[test]
fn a_refused_header_of_many_members_holds_nothing_but_its_tensors() {
    let many = |entry: fn(usize) -> String| (0..ENTRIES).map(entry).collect::<Vec<_>>().join(",");
    for (label, header, refusal, limit) in [
        (
            "good tensors",
            format!(
                r#"{{{},"bad":0}}"#,
                many(|i| format!(r#""t{i}":{{"dtype":"F32","shape":[0],"data_offsets":[0,0]}}"#))
            ),
            "'bad': entry is not an object",
            ENTRIES * MAX_HELD_PER_TENSOR,
        ),
        (
            "empty entries",
            format!("{{{}}}", many(|i| format!(r#""t{i}":{{}}"#))),
            "'t0': missing or non-string dtype",
            MAX_HELD,
        ),
        (
            "entries that are not objects",
            format!("{{{}}}", many(|i| format!(r#""t{i}":0"#))),
            "'t0': entry is not an object",
            MAX_HELD,
        ),
        (
            "unknown fields",
            format!("{{{}}}", many(|i| format!(r#""t{i}":{{"other":0}}"#))),
            "'t0': unknown field \"other\"",
            MAX_HELD,
        ),
        (
            "metadata values that are not strings",
            format!(
                r#"{{"__metadata__":{{{}}}}}"#,
                many(|i| format!(r#""k{i}":0"#))
            ),
            "__metadata__.k0 is not a string",
            MAX_HELD,
        ),
        (
            "metadata strings, all good",
            format!(
                r#"{{"__metadata__":{{{}}},"t":0}}"#,
                many(|i| format!(r#""k{i}":"v""#))
            ),
            "'t': entry is not an object",
            MAX_HELD,
        ),
    ] {
        let dir = model_dir(&header);
        let (res, held) = peak_above_start(|| Gguf::open(dir.path()).map(|_| ()));
        let msg = res.expect_err(label).to_string();
        assert!(msg.contains(refusal), "{label}: {msg}");
        assert!(
            held < limit,
            "{label}: {held} bytes held at once (limit {limit}) for a {}-byte header",
            header.len()
        );
    }
}
