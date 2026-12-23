//! What a model-backed test does when its model is not on this machine, as
//! `INFR_TEST_REQUIRE_MODELS` says. A skipped test passes, so a run that expects the models asks
//! for the missing ones to fail instead.
//!
//! Which kind a model is depends on the test that reads it, so one model can be optional in one
//! test and required in another. It is *optional* where the test looks it up through
//! `test_hub_gguf_optional` (`infr-llama`), or in a per-quant CPU golden row not marked required;
//! [`optional_model`] serves both. It is *required* in every other test that reads the variable,
//! usually through [`required_model`]. CI passes under `1` because it runs only tests whose
//! required models it downloads.

use std::ffi::OsStr;

use crate::gpu_env::note_skip;

/// The value of `INFR_TEST_REQUIRE_MODELS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequireModels {
    /// Unset: a test whose model is missing skips.
    Unset,
    /// `1`: a missing required model fails its test; a missing optional one still skips.
    Required,
    /// `all`: a missing model of either kind fails its test.
    All,
}

impl RequireModels {
    /// The variable's value, `None` when it is unset. Anything but `1` and `all` is refused with a
    /// message naming the variable, the value and what is accepted, so that a `0` or a typo cannot
    /// pass for a choice.
    pub fn parse(value: Option<&OsStr>) -> Result<Self, String> {
        match value.map(|v| (v, v.to_str())) {
            None => Ok(Self::Unset),
            Some((_, Some("1"))) => Ok(Self::Required),
            Some((_, Some("all"))) => Ok(Self::All),
            Some((v, _)) => Err(format!(
                "INFR_TEST_REQUIRE_MODELS={v:?} is not accepted: leave it unset to skip a test \
                 whose model is missing, or set it to `1` (a missing required model fails) or \
                 `all` (a missing optional model fails too)"
            )),
        }
    }

    /// [`Self::parse`] of the process environment.
    ///
    /// # Panics
    /// On a value [`Self::parse`] refuses.
    pub fn from_env() -> Self {
        Self::parse(std::env::var_os("INFR_TEST_REQUIRE_MODELS").as_deref())
            .unwrap_or_else(|why| panic!("{why}"))
    }

    /// Whether a missing required model fails its test.
    pub fn fails_missing_required(self) -> bool {
        self != Self::Unset
    }

    /// Whether a missing optional model fails its test.
    pub fn fails_missing_optional(self) -> bool {
        self == Self::All
    }

    /// What a test does without a required model, `what` naming it: `Ok` is the line it skips
    /// with, `Err` the message it fails with.
    pub fn without_required(self, what: &str) -> Result<String, String> {
        absent(what, self.fails_missing_required())
    }

    /// [`Self::without_required`] for an optional model, the `file` of `repo` as the test `test`
    /// reads it.
    pub fn without_optional(self, test: &str, repo: &str, file: &str) -> Result<String, String> {
        absent(
            &format!("{test}: optional model {repo}/{file}"),
            self.fails_missing_optional(),
        )
    }
}

fn absent(what: &str, fails: bool) -> Result<String, String> {
    let line = format!("{what} is not cached");
    if fails {
        Err(format!("{line}, and INFR_TEST_REQUIRE_MODELS requires it"))
    } else {
        Ok(line)
    }
}

fn act(missing: Result<String, String>) {
    match missing {
        Ok(line) => note_skip(&line),
        Err(why) => panic!("{why}"),
    }
}

/// `found`, the lookup of a required model that `what` names. With none it writes the `skip:` line,
/// or panics where `INFR_TEST_REQUIRE_MODELS` requires the model. The variable is read either way,
/// so a value it refuses cannot pass on a machine that has every model.
pub fn required_model<T>(found: Option<T>, what: &str) -> Option<T> {
    let policy = RequireModels::from_env();
    if found.is_none() {
        act(policy.without_required(what));
    }
    found
}

/// [`required_model`] for an optional model, the `file` of `repo`. The line names the test from
/// the calling thread ([`test_name`]), so this must be called on the test's own thread.
pub fn optional_model<T>(found: Option<T>, repo: &str, file: &str) -> Option<T> {
    let policy = RequireModels::from_env();
    if found.is_none() {
        act(policy.without_optional(&test_name(), repo, file));
    }
    found
}

/// The running test's name, which libtest gives the thread it runs the test on. A thread the test
/// spawned does not carry it.
pub fn test_name() -> String {
    std::thread::current()
        .name()
        .unwrap_or("(unnamed test)")
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn parse(value: &str) -> Result<RequireModels, String> {
        RequireModels::parse(Some(OsStr::new(value)))
    }

    #[test]
    fn each_accepted_value_says_which_missing_models_fail() {
        for (got, want, required, optional) in [
            (
                RequireModels::parse(None),
                RequireModels::Unset,
                false,
                false,
            ),
            (parse("1"), RequireModels::Required, true, false),
            (parse("all"), RequireModels::All, true, true),
        ] {
            assert_eq!(got, Ok(want));
            assert_eq!(want.fails_missing_required(), required, "{want:?}");
            assert_eq!(want.fails_missing_optional(), optional, "{want:?}");
        }
    }

    #[test]
    fn any_other_value_is_refused_by_name() {
        for value in ["0", "", "true", "ALL", "1 ", "2"] {
            let why = parse(value).expect_err(value);
            for part in [
                "INFR_TEST_REQUIRE_MODELS",
                &format!("{value:?}"),
                "`1`",
                "`all`",
                "unset",
            ] {
                assert!(why.contains(part), "{value:?}: no {part} in: {why}");
            }
        }
    }

    #[test]
    fn a_missing_optional_model_skips_by_name_unless_all_asks_for_it() {
        let without =
            |policy: RequireModels| policy.without_optional("a::test", "org/repo", "m.gguf");
        let line = "a::test: optional model org/repo/m.gguf is not cached";
        assert_eq!(without(RequireModels::Unset), Ok(line.to_string()));
        assert_eq!(without(RequireModels::Required), Ok(line.to_string()));
        assert_eq!(
            without(RequireModels::All),
            Err(format!("{line}, and INFR_TEST_REQUIRE_MODELS requires it"))
        );
    }

    #[test]
    fn a_missing_required_model_skips_only_with_the_variable_unset() {
        let line = "a model is not cached";
        let without = |policy: RequireModels| policy.without_required("a model");
        let fails = Err(format!("{line}, and INFR_TEST_REQUIRE_MODELS requires it"));
        assert_eq!(without(RequireModels::Unset), Ok(line.to_string()));
        assert_eq!(without(RequireModels::Required), fails);
        assert_eq!(without(RequireModels::All), fails);
    }

    #[test]
    fn a_value_that_is_not_unicode_is_refused() {
        #[cfg(unix)]
        let value: OsString = std::os::unix::ffi::OsStringExt::from_vec(vec![b'1', 0xff]);
        #[cfg(windows)]
        let value: OsString = std::os::windows::ffi::OsStringExt::from_wide(&[0x31, 0xd800]);
        let why = RequireModels::parse(Some(&value)).expect_err("not unicode");
        assert!(why.contains("INFR_TEST_REQUIRE_MODELS"), "{why}");
        assert!(why.contains(&format!("{value:?}")), "{why}");
    }
}
