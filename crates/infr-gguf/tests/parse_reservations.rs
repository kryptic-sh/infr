//! Integration tests pinning what a model file's header can make the loader allocate at once: GGUF
//! header counts, and the parts of a safetensors header the loader does not use.
//!
//! Uses a counting `#[global_allocator]` in its own test binary (the tests take [`SERIAL`], since a
//! binary's tests share one process). The allocator always forwards to [`std::alloc::System`] and
//! never refuses requests (returning null would abort instead of failing an assertion); while
//! armed it records the largest single allocation request.

mod support;

use infr_gguf::{Error, Gguf};
use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use support::model_dir;

/// Held for the whole of each test, so one's allocations are never counted in another's.
static SERIAL: Mutex<()> = Mutex::new(());

struct PeakAlloc;

static ARMED: AtomicBool = AtomicBool::new(false);
static PEAK_SINGLE: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn record(size: usize) {
    if ARMED.load(Ordering::Relaxed) {
        PEAK_SINGLE.fetch_max(size, Ordering::Relaxed);
    }
}

// SAFETY: every method forwards its arguments unchanged to `System`, so `System`'s own
// implementation keeps the `GlobalAlloc` contract. The one addition, `record`, only touches
// atomics: it neither allocates nor unwinds.
unsafe impl GlobalAlloc for PeakAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller's guarantees for this call are the ones `System.alloc` asks for.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: every block this allocator hands out is `System`'s, so the caller's `ptr` and
        // `layout` are a live `System` block and the layout it was made with.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        // SAFETY: the caller's guarantees for this call are the ones `System.alloc_zeroed` asks
        // for.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record(new_size);
        // SAFETY: `ptr` is a live `System` block of `layout`, as for `dealloc`, and the caller
        // guarantees `new_size` as `System.realloc` asks.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOC: PeakAlloc = PeakAlloc;

struct ArmGuard;

impl Drop for ArmGuard {
    fn drop(&mut self) {
        ARMED.store(false, Ordering::SeqCst);
    }
}

fn measure_peak<R>(f: impl FnOnce() -> R) -> (R, usize) {
    PEAK_SINGLE.store(0, Ordering::SeqCst);
    ARMED.store(true, Ordering::SeqCst);
    let _guard = ArmGuard;
    let res = f();
    drop(_guard);
    let peak = PEAK_SINGLE.load(Ordering::SeqCst);
    (res, peak)
}

const GGUF_MAGIC: u32 = 0x46554747;
const FILE_LEN: u64 = 4 << 20;
const MAX_SINGLE_ALLOC: usize = 1 << 20;

fn push_u32(buf: &mut Vec<u8>, v: u32) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_u64(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
    push_u64(buf, s.len() as u64);
    buf.extend_from_slice(s.as_bytes());
}

/// The fixture with no handle left open on it: Windows refuses to open a model that somebody
/// still holds open for writing.
fn write_padded_temp(header: &[u8]) -> tempfile::TempPath {
    let mut f =
        infr_plat::test_support::retry_denied(tempfile::NamedTempFile::new).expect("tempfile");
    f.write_all(header).expect("write header");
    f.flush().expect("flush");
    f.as_file().set_len(FILE_LEN).expect("set_len");
    f.into_temp_path()
}

/// Every up-front `with_capacity` driven by a GGUF header count (`tensor_count`, `kv_count`, or
/// a metadata array length) must stay bounded well under 1 MiB even on a 4 MiB file whose header
/// passes the signed-count and minimum-byte checks.
#[test]
fn header_counts_do_not_amplify_reservations() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    // Self-check the counting allocator: a 2 MiB allocation while armed must register.
    let probe_bytes = 2 << 20;
    let (_, probe_peak) = measure_peak(|| {
        let v: Vec<u8> = Vec::with_capacity(probe_bytes);
        black_box(&v);
    });
    assert!(
        probe_peak >= probe_bytes,
        "allocator probe should register >= {probe_bytes} bytes, got {probe_peak}"
    );

    // Build all three 4 MiB fixtures before arming. Each places a bogus `u64::MAX` string length
    // on its first element so the parse fails on page 1 instead of reading zero-filled entries.

    // 1. Huge tensor_count (<= i64::MAX so it reaches the tensor-list reservation).
    let mut tensor_hdr = Vec::new();
    push_u32(&mut tensor_hdr, GGUF_MAGIC);
    push_u32(&mut tensor_hdr, 3);
    push_u64(&mut tensor_hdr, i64::MAX as u64); // tensor_count
    push_u64(&mut tensor_hdr, 0); // kv_count
    push_u64(&mut tensor_hdr, u64::MAX); // first tensor name length -> fail on page 1
    let tensor_file = write_padded_temp(&tensor_hdr);

    // 2. Huge kv_count (<= i64::MAX so it reaches the KV-map reservation).
    let mut kv_hdr = Vec::new();
    push_u32(&mut kv_hdr, GGUF_MAGIC);
    push_u32(&mut kv_hdr, 3);
    push_u64(&mut kv_hdr, 0); // tensor_count
    push_u64(&mut kv_hdr, i64::MAX as u64); // kv_count
    push_u64(&mut kv_hdr, u64::MAX); // first KV key length -> fail on page 1
    let kv_file = write_padded_temp(&kv_hdr);

    // 3. Large STRING array sized to pass `count * 8 <= remaining` on a 4 MiB file
    //    (500_000 * 8 = 4_000_000 < 4 MiB - header), failing on its first string length.
    let mut arr_hdr = Vec::new();
    push_u32(&mut arr_hdr, GGUF_MAGIC);
    push_u32(&mut arr_hdr, 3);
    push_u64(&mut arr_hdr, 0); // tensor_count
    push_u64(&mut arr_hdr, 1); // kv_count
    push_gguf_str(&mut arr_hdr, "a");
    push_u32(&mut arr_hdr, 9); // GGUF_TYPE_ARRAY
    push_u32(&mut arr_hdr, 8); // elem_type = GGUF_TYPE_STRING (min 8 bytes each)
    push_u64(&mut arr_hdr, 500_000); // passes element budget and remaining-bytes check
    push_u64(&mut arr_hdr, u64::MAX); // first string length -> fail on page 1
    let arr_file = write_padded_temp(&arr_hdr);

    for (label, path, elem0_offset) in [
        ("huge tensor_count", &*tensor_file, tensor_hdr.len()),
        ("huge kv_count", &*kv_file, kv_hdr.len()),
        ("large string array", &*arr_file, arr_hdr.len()),
    ] {
        let (res, peak) = measure_peak(|| Gguf::open(path).map(|_| ()));
        let Err(Error::Malformed { what: msg, .. }) = res else {
            panic!("{label}: expected Error::Malformed, got {res:?}");
        };
        // Pin that the parse actually reached element 0 (past header checks and `with_capacity`),
        // failing inside `Reader::ensure` on the `u64::MAX` string length rather than short-
        // circuiting earlier and making the peak-allocation assertion vacuous.
        let expected = format!(
            "length {} at offset {elem0_offset} overflows usize",
            usize::MAX
        );
        assert!(
            msg.contains(&expected),
            "{label}: expected element-0 overflow error ({expected}), got: {msg}"
        );
        assert!(
            peak < MAX_SINGLE_ALLOC,
            "{label}: peak single allocation was {peak} bytes (limit {MAX_SINGLE_ALLOC})"
        );
    }
}

/// A safetensors header is read as a stream: a shape past the dimension limit, a field the format
/// does not have and the `__metadata__` strings are not collected, so no single allocation grows
/// with them.
#[test]
fn safetensors_headers_are_not_collected_before_they_are_checked() {
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let ones = vec!["1"; 1 << 19].join(",");
    let long = "v".repeat(2 << 20);
    let strings: Vec<String> = (0..1 << 16).map(|i| format!(r#""k{i}":"v""#)).collect();
    let entry = r#""dtype":"F32","data_offsets":[0,0]"#;
    for (label, header, refusal) in [
        (
            "long shape",
            format!(r#"{{"t":{{{entry},"shape":[{ones}]}}}}"#),
            "dimensions (max ",
        ),
        (
            "unknown field",
            format!(r#"{{"t":{{{entry},"shape":[0],"other":[{ones}]}}}}"#),
            "unknown field \"other\"",
        ),
        (
            "nested shape entry",
            format!(r#"{{"t":{{{entry},"shape":[[{ones}]]}}}}"#),
            "is not a dimension",
        ),
        (
            "metadata strings",
            format!(
                r#"{{"__metadata__":{{{}}},"t":{{{entry},"shape":[1]}}}}"#,
                strings.join(",")
            ),
            "needs 4",
        ),
        (
            "a long metadata string",
            format!(r#"{{"__metadata__":{{"k":"{long}"}},"t":{{{entry},"shape":[1]}}}}"#),
            "needs 4",
        ),
    ] {
        let dir = model_dir(&header);
        let (res, peak) = measure_peak(|| Gguf::open(dir.path()).map(|_| ()));
        let msg = res.expect_err(label).to_string();
        assert!(msg.contains(refusal), "{label}: {msg}");
        assert!(msg.contains("'t'"), "{label}: {msg}");
        assert!(
            peak < MAX_SINGLE_ALLOC,
            "{label}: peak single allocation was {peak} bytes (limit {MAX_SINGLE_ALLOC})"
        );
    }
}
