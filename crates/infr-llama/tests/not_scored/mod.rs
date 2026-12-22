//! A case the gate skips is named on a `NOT SCORED: ` line at its test's end
//! (`support/not_scored.rs`), shown on the gate's own skip path with a room verdict that fails.

use super::child::test_child;
use super::forced::{self, hostroom, NotScored};
use infr_core::config::{RopeCfg, RopeScaling};
use infr_llama::tolerance::gate;
use std::cell::RefCell;
use std::rc::Rc;

/// The device the planted placements name.
const DEVICE: &str = "Vulkan0 (planted)";

/// A [`NotScored`] that collects its lines, and the lines.
fn collecting() -> (NotScored, Rc<RefCell<Vec<String>>>) {
    let lines = Rc::new(RefCell::new(Vec::new()));
    let sink = Rc::clone(&lines);
    let unscored = NotScored::to(move |line| sink.borrow_mut().push(line.to_string()));
    (unscored, lines)
}

/// The gate's placement of `case` on a unified-memory device with no host memory free.
fn no_room(case: &forced::Case) -> Result<String, forced::Skip> {
    let verdict = hostroom::resident_verdict(true, Some(0), None, case.bytes);
    forced::placed_on(DEVICE.into(), verdict)
}

/// The gate's placement of a case the device has room for.
fn room(_: &forced::Case) -> Result<String, forced::Skip> {
    forced::placed_on(DEVICE.into(), Ok(()))
}

fn assert_one_no_room_line(lines: &[String]) {
    assert_eq!(lines.len(), 1, "{lines:?}");
    let head = format!("NOT SCORED: synthetic-f32 on {DEVICE}: ");
    assert!(
        lines[0].starts_with(&head)
            && lines[0].contains("needs")
            && lines[0].ends_with("GB available"),
        "{lines:?}"
    );
}

#[test]
fn a_case_with_no_room_is_named_at_the_end_of_its_test() {
    let (mut unscored, lines) = collecting();
    forced::gate_with("synthetic-f32", &mut unscored, no_room, |_, _, _| {
        panic!("a case with no room was scored")
    });
    assert!(lines.borrow().is_empty(), "printed before the test's end");
    drop(unscored);
    assert_one_no_room_line(&lines.borrow());
}

#[test]
fn a_scored_case_gets_no_not_scored_line() {
    let (mut unscored, lines) = collecting();
    let mut scored = false;
    forced::gate_with("synthetic-f32", &mut unscored, room, |_, _, _| {
        scored = true
    });
    assert!(scored, "the case with room was not scored");
    drop(unscored);
    assert!(lines.borrow().is_empty(), "{:?}", lines.borrow());
}

#[test]
fn a_check_that_needs_every_case_names_each_one_it_leaves() {
    let (mut unscored, lines) = collecting();
    let keys = ["synthetic-f32", "synthetic-f16"];
    let loaded = unscored.all_cases(&keys, |unscored, key| {
        let case = unscored.open(key)?;
        let place = if key == keys[0] { no_room } else { room };
        unscored.placed(key, place(&case))?;
        Some(())
    });
    assert!(loaded.is_none(), "a check with a case missing ran");
    drop(unscored);
    let lines = lines.borrow();
    assert_eq!(lines.len(), 2, "{lines:?}");
    assert_one_no_room_line(&lines[..1]);
    assert_eq!(
        lines[1],
        "NOT SCORED: synthetic-f16: the check also needs synthetic-f32"
    );
}

#[test]
fn each_run_dropped_under_yarn_is_named() {
    let runs = gate::runs_for("Qwen3-0.6B-Q4_K_M.gguf").expect("its rows");
    let rope = RopeCfg {
        scaling: RopeScaling::Yarn,
        ..RopeCfg::default()
    };
    let plan = gate::runs_under_rope(&runs, &rope);
    assert!(!plan.skipped.is_empty(), "YaRN dropped no run");
    let (mut unscored, lines) = collecting();
    unscored.dropped_runs("qwen3-0.6b", &plan);
    drop(unscored);
    let lines = lines.borrow();
    assert_eq!(lines.len(), plan.skipped.len(), "{lines:?}");
    for (line, run) in lines.iter().zip(&plan.skipped) {
        let head = format!("NOT SCORED: qwen3-0.6b run {run}: under YaRN: ");
        assert!(line.starts_with(&head), "{line}");
    }
}

#[test]
fn a_deep_case_with_no_room_is_named_with_its_depth() {
    let (mut unscored, lines) = collecting();
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    forced::gate_deep_case(
        "synthetic-f32",
        7,
        &mut unscored,
        &case,
        no_room,
        |_| -> Result<(), String> { panic!("a case with no room sized a session") },
        |_, _, _, _, ()| panic!("a case with no room was scored"),
    );
    drop(unscored);
    let lines = lines.borrow();
    assert_eq!(lines.len(), 1, "{lines:?}");
    let head = format!("NOT SCORED: synthetic-f32 at depth 7 on {DEVICE}: ");
    assert!(lines[0].starts_with(&head), "{lines:?}");
}

#[test]
fn a_deep_case_short_of_context_is_named_with_the_refusal() {
    let (mut unscored, lines) = collecting();
    let case = forced::open_case("synthetic-f32").expect("synthetic model");
    forced::gate_deep_case(
        "synthetic-f32",
        7,
        &mut unscored,
        &case,
        room,
        |_| gate::capacity_verdict("gpu", 1, 2),
        |_, _, _, _, ()| panic!("a case short of context was scored"),
    );
    drop(unscored);
    let why = gate::capacity_verdict("gpu", 1, 2).expect_err("short");
    assert_eq!(
        *lines.borrow(),
        [format!(
            "NOT SCORED: synthetic-f32 at depth 7 on {DEVICE}: {why}"
        )]
    );
}

/// The default sink writes past libtest's capture: this test runs itself in a child with capture
/// on, where the line must still reach stderr and an `eprintln!` beside it must not.
#[test]
fn the_default_sink_reaches_stderr_past_the_test_capture() {
    const SELF: &str = "not_scored::the_default_sink_reaches_stderr_past_the_test_capture";
    const SENTINEL: &str = "1";
    const CAPTURED: &str = "captured beside the line";
    if std::env::var("INFR_TEST_NOT_SCORED_CHILD").as_deref() == Ok(SENTINEL) {
        eprintln!("{CAPTURED}");
        NotScored::default().record("probe", None, "why");
        return;
    }
    let mut cmd = test_child(&[SELF, "--exact"]);
    cmd.env("INFR_TEST_NOT_SCORED_CHILD", SENTINEL)
        .env_remove("RUST_TEST_NOCAPTURE");
    let out = cmd.output().expect("spawn child test");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success() && stdout.contains("1 passed"),
        "stdout:\n{stdout}\nstderr:\n{stderr}"
    );
    assert!(
        stderr.lines().any(|l| l == "NOT SCORED: probe: why"),
        "stderr:\n{stderr}"
    );
    assert!(
        !stdout.contains(CAPTURED) && !stderr.contains(CAPTURED),
        "the child ran without capture, so this shows nothing:\n{stdout}\n{stderr}"
    );
}

#[test]
fn a_not_scored_line_survives_a_later_cases_panic() {
    let (mut unscored, lines) = collecting();
    let test = std::panic::AssertUnwindSafe(move || {
        forced::gate_with("synthetic-f32", &mut unscored, no_room, |_, _, _| {
            panic!("a case with no room was scored")
        });
        forced::gate_with("synthetic-f16", &mut unscored, room, |_, _, _| {
            panic!("the later case fails")
        });
    });
    let failure = std::panic::catch_unwind(test).expect_err("the later case panics");
    assert_eq!(
        failure.downcast_ref::<&str>(),
        Some(&"the later case fails")
    );
    assert_one_no_room_line(&lines.borrow());
}
