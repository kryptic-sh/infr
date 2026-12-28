//! Which step of a split gate this process is (`INFR_TOL_STEP`, `INFR_TOL_RUN`), and what that
//! lets it do (`docs/testing/gpu-tolerance.md`, "In three steps").

use anyhow::{Result, ensure};
use std::ffi::OsString;

pub const NAME_MAX_BYTES: usize = 64;

/// A run's or a case's name is a directory's, so it is held to what cannot name another, on any
/// system.
pub fn check_name(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty() && name.len() <= NAME_MAX_BYTES,
        "a saved run's name holds 1 to {NAME_MAX_BYTES} bytes, not {}",
        name.len()
    );
    ensure!(
        !name.starts_with('.')
            && !name.ends_with('.')
            && name
                .bytes()
                .all(|b| matches!(b, b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-')),
        "a saved run's name is made of a-z, 0-9, `.`, `_` and `-`, and neither starts nor ends \
         with `.`: {name:?}"
    );
    // Windows reads these as devices, whatever follows a `.`.
    let stem = name.split('.').next().unwrap_or(name);
    let port = |prefix: &str| {
        stem.strip_prefix(prefix)
            .is_some_and(|n: &str| n.len() == 1 && n.bytes().all(|b| b.is_ascii_digit()))
    };
    ensure!(
        !matches!(stem, "con" | "prn" | "aux" | "nul") && !port("com") && !port("lpt"),
        "a saved run's name is not a device's: {name:?}"
    );
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Prepare,
    Run,
    Score,
}

/// One step of a named run.
#[derive(Debug, PartialEq, Eq)]
pub struct Split {
    pub step: Step,
    pub run: String,
}

/// The step `INFR_TOL_STEP` (`step`) and `INFR_TOL_RUN` (`run`) ask for: `None`, the whole gate
/// in one step, when both are unset.
pub fn parse_split(step: Option<&str>, run: Option<&str>) -> Result<Option<Split>, String> {
    let step = match step {
        // A step left out by mistake would run the whole gate from a job that holds no card.
        None if run.is_some() => {
            return Err("INFR_TOL_RUN is set and INFR_TOL_STEP is not: name the step".into());
        }
        None => return Ok(None),
        Some("prepare") => Step::Prepare,
        Some("run") => Step::Run,
        Some("score") => Step::Score,
        Some(other) => {
            return Err(format!(
                "INFR_TOL_STEP={other:?}: expected prepare, run or score"
            ));
        }
    };
    let Some(run) = run else {
        return Err("INFR_TOL_STEP needs INFR_TOL_RUN, the name of the saved run".into());
    };
    check_name(run).map_err(|e| format!("INFR_TOL_RUN: {e:#}"))?;
    Ok(Some(Split {
        step,
        run: run.to_string(),
    }))
}

/// [`parse_split`] of the environment, a malformed one a panic.
pub fn split() -> Option<Split> {
    let text = |name: &str, value: Option<OsString>| {
        value.map(|v| {
            v.into_string()
                .unwrap_or_else(|v| panic!("{name}={v:?}: not valid UTF-8"))
        })
    };
    let step = text("INFR_TOL_STEP", std::env::var_os("INFR_TOL_STEP"));
    let run = text("INFR_TOL_RUN", std::env::var_os("INFR_TOL_RUN"));
    parse_split(step.as_deref(), run.as_deref()).unwrap_or_else(|e| panic!("{e}"))
}

/// Whether `step` is one that opens no device.
fn opens_no_device(step: Option<Step>) -> bool {
    matches!(step, Some(Step::Prepare | Step::Score))
}

/// Panic in a step that opens no device: what [`super::open_backend`] asks, so that a test
/// without its own guard fails there rather than running on a card nothing holds for it.
pub fn refuse_a_device(step: Option<Step>) {
    assert!(
        !opens_no_device(step),
        "the {step:?} step opens no device: a test that drives one starts with \
         `left_to_the_run_step`"
    );
}

/// For a check that drives the device and judges as it goes: `true`, with a `skip:` line, in the
/// `prepare` and `score` steps.
pub fn left_to_the_run_step() -> bool {
    left_in(split().map(|s| s.step))
}

/// [`left_to_the_run_step`] in `step`.
pub fn left_in(step: Option<Step>) -> bool {
    let left = opens_no_device(step);
    if left {
        infr_testkit::note_skip(
            &"this check judges as it drives the device, so it is made in one step or in \
             the `run` step, whose own result decides it",
        );
    }
    left
}
