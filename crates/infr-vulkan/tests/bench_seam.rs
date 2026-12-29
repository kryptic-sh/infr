#![cfg(not(target_os = "macos"))]
//! **No GPU bench submits a raw recorder in a timed loop.** A [`Recorder`] never closes a submit
//! between ops, so a bench that records N dispatches into one and times the submit puts all of
//! them in one submit: past about two seconds the Raphael iGPU's watchdog resets the device
//! (`kq_fma_mrow_bw` did). `infr_vulkan::bench::run` cuts the ops into segments by measured GPU
//! time, the way a forward is cut; a bench goes through it (`docs/perf/benchmarking.md`).
//!
//! **What it matches.** Every `.rs` file under this crate's `tests/` and `examples/`, split into
//! top-level items (a column-0 `}` or a column-0 line ending in `;` ends one). An item is a raw
//! timed submit when it contains all of: a `.recorder()` or `.recorder_persistent()` call, a
//! clock (`Instant::now` or `.elapsed()`), and a submit (`.finish()`, `.finish_timed()` or
//! `.finish_nowait()`). A parity test records and submits a raw recorder too, but does not time
//! it, so it does not match; a bench through `bench::run` records inside the runner's closure and
//! takes its times from the report, so it neither builds a recorder nor reads a clock itself.
//!
//! **Known gaps** (a text scan, not an analysis; nothing in the tree has either shape today):
//! - The three signs must sit in one item. A clock read in a separate helper from the one that
//!   builds and submits the recorder (the old interim `time_gbps` had that split) is missed.
//! - An item nested in a `mod` block is not split out: the whole block is one item, named after
//!   its first `fn`, so a match inside `mod tests { .. }` is reported under that name and its
//!   allow-list entry must use it. A raw bench in a helper module is still found.
//!
//! **The allow-list** names the deliberate raw submits, each with its reason. The test fails on a
//! match that is not listed, and on a listed entry that no longer exists or no longer matches (a
//! stale entry would hide a later regression behind its name), and it asserts that it scanned
//! files and that the detector still recognises a raw timed submit, so a pattern that matches
//! nothing cannot pass.
//!
//! A new bench that is deliberately raw adds an entry here with its reason; one that is not goes
//! through the runner.

use std::path::{Path, PathBuf};

/// A deliberate raw timed submit: the file (relative to this crate), the item's function name, and
/// why it is not a runner bench.
struct Allowed {
    file: &'static str,
    item: &'static str,
    reason: &'static str,
}

const ALLOWED: &[Allowed] = &[
    Allowed {
        file: "tests/bw_scan.rs",
        item: "bw_scan",
        reason: "one dispatch per submit, each timed alone: the submit is as short as the kernel, \
                 so there is nothing to cut",
    },
    Allowed {
        file: "tests/bench_support/mod.rs",
        item: "submit",
        reason: "the bounded harness of small_m_bench, gemm_bench and moe_id_gemv_real_dims: it \
                 refuses a batch over MAX_DISPATCHES, sizes batches by BATCH_BUDGET and runs one \
                 op per batch on an integrated GPU",
    },
];

/// This file: its detector test holds a raw timed submit as sample text.
const SELF: &str = "tests/bench_seam.rs";

/// A top-level item of a source file.
#[derive(Debug, PartialEq, Eq)]
struct Item<'a> {
    /// The name after the item's first `fn`, or `"?"` for an item with none.
    name: &'a str,
    text: &'a str,
}

/// Splits `src` into top-level items. An item ends at a line that is exactly `}` or that starts at
/// column 0 and ends in `;`; attributes and doc comments before the next item belong to it.
fn items(src: &str) -> Vec<Item<'_>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut pos = 0;
    for line in src.split_inclusive('\n') {
        pos += line.len();
        let trimmed = line.trim_end();
        let column0 = !line.starts_with([' ', '\t']);
        if trimmed == "}" || (column0 && trimmed.ends_with(';')) {
            out.push(item(&src[start..pos]));
            start = pos;
        }
    }
    if !src[start..].trim().is_empty() {
        out.push(item(&src[start..]));
    }
    out
}

fn item(text: &str) -> Item<'_> {
    let name = text
        .split_once("fn ")
        .map(|(_, rest)| rest)
        .and_then(|rest| rest.split(['(', '<']).next())
        .map_or("?", str::trim);
    Item { name, text }
}

/// Whether the item records into a raw recorder, reads a clock and submits it.
fn is_raw_timed_submit(text: &str) -> bool {
    let code = |line: &&str| !line.trim_start().starts_with("//");
    let code: String = text.lines().filter(code).collect::<Vec<_>>().join("\n");
    (code.contains(".recorder()") || code.contains(".recorder_persistent()"))
        && (code.contains("Instant::now") || code.contains(".elapsed()"))
        && [".finish()", ".finish_timed()", ".finish_nowait()"]
            .iter()
            .any(|submit| code.contains(submit))
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let entries = std::fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    for entry in entries {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(path);
        }
    }
}

/// The raw timed submits under `root`'s `tests/` and `examples/`, as `(file, item)`, and how many
/// files were scanned.
fn scan(root: &Path) -> (Vec<(String, String)>, usize) {
    let mut files = Vec::new();
    for dir in ["tests", "examples"] {
        rust_files(&root.join(dir), &mut files);
    }
    files.sort();
    let mut found = Vec::new();
    for path in &files {
        let src = std::fs::read_to_string(path).expect("read a source file");
        let rel = path
            .strip_prefix(root)
            .expect("a file under the crate")
            .to_string_lossy()
            .replace('\\', "/");
        if rel == SELF {
            continue;
        }
        for it in items(&src).iter().filter(|it| is_raw_timed_submit(it.text)) {
            found.push((rel.clone(), it.name.to_string()));
        }
    }
    (found, files.len())
}

#[test]
#[should_panic(expected = "no-such-directory")]
fn a_directory_that_cannot_be_read_is_not_skipped() {
    rust_files(Path::new("no-such-directory"), &mut Vec::new());
}

#[test]
fn no_bench_submits_a_raw_recorder_outside_the_runner() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (found, scanned) = scan(root);
    assert!(scanned > 0, "no files scanned under {}", root.display());
    assert!(!ALLOWED.is_empty(), "the allow-list is empty");

    let listed = |file: &str, item: &str| ALLOWED.iter().any(|a| a.file == file && a.item == item);
    let unlisted: Vec<_> = found
        .iter()
        .filter(|(file, item)| !listed(file, item))
        .map(|(file, item)| format!("{file}: {item}"))
        .collect();
    assert!(
        unlisted.is_empty(),
        "these items record into a raw Recorder and time the submit; a raw recorder never cuts a \
         submit, so a slow kernel at a high rep count resets an integrated GPU. Run them through \
         infr_vulkan::bench::run, or add a reasoned entry to ALLOWED:\n  {}",
        unlisted.join("\n  ")
    );

    let stale: Vec<_> = ALLOWED
        .iter()
        .filter(|a| {
            !found
                .iter()
                .any(|(file, item)| a.file == file && a.item == item)
        })
        .map(|a| format!("{}: {} ({})", a.file, a.item, a.reason))
        .collect();
    assert!(
        stale.is_empty(),
        "ALLOWED entries that no longer match a raw timed submit; delete them:\n  {}",
        stale.join("\n  ")
    );
}

#[test]
fn the_detector_tells_a_raw_timed_submit_from_a_parity_test_and_a_runner_bench() {
    let src = r#"
use infr_vulkan::VulkanBackend;

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn raw_bench() {
    let rec = be.recorder().unwrap();
    for _ in 0..64 {
        rec.linear_f32(w, x, y, 1, in_f, out_f);
    }
    let t = std::time::Instant::now();
    rec.finish().unwrap();
    println!("{:?}", t.elapsed());
}

#[test]
#[ignore = "requires a Vulkan GPU (perf micro-bench)"]
fn persistent_raw_bench() {
    let rec = be.recorder_persistent().unwrap();
    let t = Instant::now();
    rec.finish().unwrap();
    println!("{:?}", t.elapsed());
}

#[test]
fn parity() {
    let rec = be.recorder().unwrap();
    rec.argmax(x, part, out, n, 1);
    rec.finish().unwrap();
}

#[test]
fn runner_bench() {
    let report = infr_vulkan::bench::run(&be, 64, |rec, _| Ok(rec.softcap(x, y, 30.0, n))).unwrap();
    println!("{}", report.host_ns);
}

const REPS: usize = 64;

fn commented() {
    // let rec = be.recorder().unwrap(); Instant::now(); rec.finish();
}
"#;
    let flagged: Vec<_> = items(src)
        .into_iter()
        .filter(|it| is_raw_timed_submit(it.text))
        .map(|it| it.name)
        .collect();
    assert_eq!(flagged, ["raw_bench", "persistent_raw_bench"]);
    let names: Vec<_> = items(src).into_iter().map(|it| it.name).collect();
    assert_eq!(
        names,
        [
            "?",
            "raw_bench",
            "persistent_raw_bench",
            "parity",
            "runner_bench",
            "?",
            "commented"
        ]
    );
}
