//! Whether a run asked for measurements. A test that only times and reports costs a GPU run
//! minutes and judges nothing, so it runs only under `INFR_MEASURE=1`. A test that does both
//! keeps its checks in every run and takes its timings only under it.
//!
//! The line a test writes when it was not asked to measure starts `not measured:`. It is not a
//! `skip:` line: no check was lost. `infr-core`'s `measurements_on_request` test lists every
//! caller of the two functions here.

use std::ffi::OsStr;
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
}
