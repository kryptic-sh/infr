//! Whether a run asked for measurements. A test that only times and reports costs a GPU run
//! minutes and judges nothing, so it runs only under `INFR_MEASURE=1`. A test that does both
//! keeps its checks in every run and takes its timings only under it.
//!
//! The line a test writes when it was not asked to measure starts `not measured:`. It is not a
//! `skip:` line: no check was lost. `infr-core`'s `measurements_on_request` test lists every
//! caller of [`measure_requested`] and [`measurement_only`].
//!
//! A measurement of the models a variable names is asked for by setting that variable instead
//! ([`named_for_measurement`]).

use std::ffi::{OsStr, OsString};
use std::io::Write as _;

use crate::require_models::test_name;

/// Whether `value`, the value of `INFR_MEASURE`, asks for measurements. Unset does not.
///
/// # Panics
///
/// On a value [`crate::switch`] refuses.
fn requested(value: Option<&OsStr>) -> bool {
    crate::switch("INFR_MEASURE", value.map(OsStr::to_os_string)) == Some(true)
}

fn not_measured(test: &str) -> String {
    format!("not measured: {test} (set INFR_MEASURE=1)")
}

/// For a test that checks and measures: whether to take its timings too. Without `INFR_MEASURE=1`
/// it writes the `not measured:` line naming the test. Every check of the test comes before
/// anything this gates. Call it on the test's own thread ([`test_name`]).
///
/// # Panics
///
/// On a value of `INFR_MEASURE` that is no switch word.
pub fn measure_requested() -> bool {
    let requested = requested(std::env::var_os("INFR_MEASURE").as_deref());
    if !requested {
        writeln!(std::io::stderr(), "{}", not_measured(&test_name())).expect("stderr");
    }
    requested
}

/// For a test that is a measurement as a whole: true when it was not asked for, and the test
/// returns at once. The `not measured:` line is written as by [`measure_requested`].
///
/// # Panics
///
/// As [`measure_requested`].
pub fn measurement_only() -> bool {
    !measure_requested()
}

/// The value of `variable`, or the `not measured:` line of `test` when it is unset.
fn named(test: &str, variable: &str, value: Option<OsString>) -> Result<String, String> {
    let Some(value) = value else {
        return Err(format!("not measured: {test} (set {variable})"));
    };
    Ok(value
        .into_string()
        .unwrap_or_else(|v| panic!("{variable}: not Unicode: {v:?}")))
}

/// For a test that only measures what `variable` names: `value`, the variable's, or `None` with
/// the `not measured:` line written. The caller reads the variable with its name spelled out, so
/// the config layer's env-read guard sees it. Call it on the test's own thread ([`test_name`]).
///
/// # Panics
///
/// On a value that is not Unicode.
pub fn named_for_measurement(variable: &str, value: Option<OsString>) -> Option<String> {
    named(&test_name(), variable, value)
        .map_err(|line| writeln!(std::io::stderr(), "{line}").expect("stderr"))
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_true_switch_word_asks_for_measurements() {
        assert!(!requested(None));
        assert!(!requested(Some(OsStr::new("0"))));
        assert!(requested(Some(OsStr::new("1"))));
    }

    #[test]
    #[should_panic(expected = "INFR_MEASURE")]
    fn a_value_that_is_no_switch_word_is_refused() {
        requested(Some(OsStr::new("yes please")));
    }

    #[test]
    fn the_line_names_the_test_and_is_not_a_skip_line() {
        let line = not_measured("a::b");
        assert_eq!(line, "not measured: a::b (set INFR_MEASURE=1)");
        assert!(!line.to_lowercase().contains("skip"));
    }

    #[test]
    fn a_measurement_of_no_named_model_says_which_variable_names_them() {
        assert_eq!(
            named("a::b", "INFR_TOL_MODELS", None),
            Err("not measured: a::b (set INFR_TOL_MODELS)".to_string())
        );
        assert_eq!(
            named("a::b", "INFR_TOL_MODELS", Some("m,n".into())),
            Ok("m,n".to_string())
        );
    }
}
