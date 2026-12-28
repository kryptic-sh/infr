//! Stopping a `--sweep`, run through stub tools. The stop asked here is the test's own, never
//! the process's latch.

use super::*;
use crate::compare::standard::stop_tests::{LONG, Tools};
use std::cell::Cell as Count;

/// The lines a sweep of two models on `tools` prints.
fn sweep(tools: &Tools, stop: &Stop) -> Vec<String> {
    let models = ["a".to_string(), "b".to_string()];
    let mut lines = Vec::new();
    let open = |_: &str| {
        tools.opened.set(tools.opened.get() + 1);
        Ok(tools.bench())
    };
    sweep_models(&models, 0, stop, Duration::ZERO, open, &mut |line| {
        lines.push(line)
    });
    lines
}

/// The stop that ends a cooldown: the model after it is not resolved, which can be a pull.
#[test]
fn a_stop_in_a_cooldown_opens_no_model() {
    let tools = Tools::new(LONG, "");
    let lines = sweep(&tools, &Stop::when(|| true));
    assert_eq!(tools.opened.get(), 0);
    assert_eq!(lines, Vec::<String>::new());
}

#[test]
fn a_stop_in_a_metric_prints_no_later_one() {
    let tools = Tools::new(LONG, "");
    let lines = sweep(&tools, &tools.stop_in_run(1));
    assert_eq!(tools.runs().len(), 1);
    assert_eq!(lines.len(), 1, "{lines:#?}");
}

#[test]
fn a_stop_in_the_last_metric_opens_no_further_model() {
    let tools = Tools::new(LONG, "");
    let lines = sweep(&tools, &tools.stop_in_run(8));
    assert_eq!(tools.runs().len(), 8);
    assert_eq!(tools.opened.get(), 1);
    assert_eq!(lines.len(), 4, "no mtp row either: {lines:#?}");
    let figures = |l: &String| !l.contains("ERR") && !l.contains("NA");
    assert!(lines.iter().all(figures), "{lines:#?}");
}

#[test]
fn a_model_that_fails_to_open_as_the_stop_comes_has_no_row() {
    let came = std::rc::Rc::new(Count::new(false));
    let seen = came.clone();
    let stop = Stop::when(move || seen.get());
    let mut lines = Vec::new();
    let open = |_: &str| {
        came.set(true);
        Err(anyhow::anyhow!("pull aborted"))
    };
    let models = ["a".to_string()];
    sweep_models(&models, 0, &stop, Duration::ZERO, open, &mut |line| {
        lines.push(line)
    });
    assert_eq!(lines, Vec::<String>::new());
}
