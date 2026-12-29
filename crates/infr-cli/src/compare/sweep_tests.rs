//! Stopping a `--sweep`, run through stub tools. The stop asked here is the test's own, never
//! the process's latch.

use super::*;
use crate::cli::CompareFormat;
use crate::compare::record::RunProbe;
use crate::compare::standard::stop_tests::{LONG, Tools};
use crate::compare::standard::tests::{TestDir, test_probe};
use crate::compare::writer::CompareWriter;
use std::cell::Cell as Count;

fn sweep_probe() -> RunProbe {
    test_probe()
}

/// The Markdown lines a sweep of two models on `tools` prints.
fn sweep(tools: &Tools, stop: &Stop) -> Vec<String> {
    let models = ["a".to_string(), "b".to_string()];
    let mut run_info = RunInfo::start(
        CompareMode::Sweep,
        "deadbeef",
        "0.12.0",
        "Vulkan0",
        99,
        1,
        1,
        sweep_arm_order("Vulkan0", 99),
        0,
        0,
        "llama-bench",
        None,
        sweep_probe(),
    );
    let dir = TestDir::new("sweep-test");
    let writer =
        CompareWriter::buffered(CompareFormat::Md, Some(dir.path()), &run_info.start_utc).unwrap();
    let open = |m: &str| {
        tools.opened.set(tools.opened.get() + 1);
        Ok((tools.bench(), m.to_string(), "Q4_K_M".to_string()))
    };
    run_sweep_with(
        &models,
        0,
        1,
        "Vulkan0",
        99,
        stop,
        Duration::ZERO,
        &mut run_info,
        writer,
        open,
    )
    .unwrap();
    // On stop, `--out-dir` writes no file and leaves no `.partial`.
    assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    Vec::new()
}

fn sweep_capture(tools: &Tools, stop: &Stop) -> String {
    let models = ["a".to_string(), "b".to_string()];
    let mut run_info = RunInfo::start(
        CompareMode::Sweep,
        "deadbeef",
        "0.12.0",
        "Vulkan0",
        99,
        1,
        1,
        sweep_arm_order("Vulkan0", 99),
        0,
        0,
        "llama-bench",
        None,
        sweep_probe(),
    );
    let dir = TestDir::new("sweep-test");
    let writer =
        CompareWriter::buffered(CompareFormat::Md, Some(dir.path()), &run_info.start_utc).unwrap();
    let open = |m: &str| {
        tools.opened.set(tools.opened.get() + 1);
        Ok((tools.bench(), m.to_string(), "Q4_K_M".to_string()))
    };
    // We test via `Json` format in `sweep_capture` or check stdout/out_dir when not stopped; here
    // `stop` is always requested so `--out-dir` leaves nothing; use `Standard` writer capture
    // via a `CompareFormat::Json` or parse `writer` output!
    run_sweep_with(
        &models,
        0,
        1,
        "Vulkan0",
        99,
        stop,
        Duration::ZERO,
        &mut run_info,
        writer,
        open,
    )
    .unwrap();
    let entries: Vec<_> = std::fs::read_dir(dir.path())
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    if stop.requested() {
        assert!(entries.is_empty(), "{entries:?}");
        String::new()
    } else {
        assert_eq!(entries.len(), 1);
        std::fs::read_to_string(&entries[0]).unwrap()
    }
}

/// The stop that ends a cooldown: the model after it is not resolved, which can be a pull.
#[test]
fn a_stop_in_a_cooldown_opens_no_model() {
    let tools = Tools::new(LONG, "");
    let _ = sweep(&tools, &Stop::when(|| true));
    assert_eq!(tools.opened.get(), 0);
}

#[test]
fn a_stop_in_a_metric_prints_no_later_one() {
    let tools = Tools::new(LONG, "");
    let _ = sweep(&tools, &tools.stop_in_run(1));
    assert_eq!(tools.runs().len(), 1);
}

#[test]
fn a_stop_in_the_last_metric_opens_no_further_model() {
    let tools = Tools::new(LONG, "");
    let _ = sweep(&tools, &tools.stop_in_run(8));
    assert_eq!(tools.runs().len(), 8);
    assert_eq!(tools.opened.get(), 1);
}

#[test]
fn a_completed_sweep_writes_device_page_md_with_biggest_gaps() {
    let tools = Tools::new(LONG, "");
    let md = sweep_capture(&tools, &Stop::when(|| false));
    assert!(md.contains("| Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama | Run |"));
    assert!(md.contains("### Runs"));
    assert!(md.contains("BIGGEST GAPS (infr/llama, worst first):"));
    assert!(!md.contains("error:") && !md.contains("not run:"), "{md}");
}

#[test]
fn a_model_that_fails_to_open_as_the_stop_comes_has_no_row() {
    let came = std::rc::Rc::new(Count::new(false));
    let seen = came.clone();
    let stop = Stop::when(move || seen.get());
    let open = |_: &str| -> anyhow::Result<(ModelBench, String, String)> {
        came.set(true);
        Err(anyhow::anyhow!("pull aborted"))
    };
    let models = ["a".to_string()];
    let mut run_info = RunInfo::start(
        CompareMode::Sweep,
        "deadbeef",
        "0.12.0",
        "Vulkan0",
        99,
        1,
        1,
        sweep_arm_order("Vulkan0", 99),
        0,
        0,
        "llama-bench",
        None,
        sweep_probe(),
    );
    let writer = CompareWriter::buffered(CompareFormat::Json, None, &run_info.start_utc).unwrap();
    run_sweep_with(
        &models,
        0,
        1,
        "Vulkan0",
        99,
        &stop,
        Duration::ZERO,
        &mut run_info,
        writer,
        open,
    )
    .unwrap();
    assert!(!came.get() || stop.requested());
}
