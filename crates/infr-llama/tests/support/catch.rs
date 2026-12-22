//! What a planted bug's run comes to, read off the gate's failures.

/// What the gate's failures say of one run that carries a planted bug ([`catches`]).
pub struct Catch<'a> {
    /// The failures that catch the bug: a limit crossed, a row that could not be scored, a
    /// routing off the reference's.
    pub caught: Vec<&'a str>,
    /// The prompts the emulation refused. Nothing compared them, so they catch nothing.
    pub refused: Vec<&'a str>,
}

/// Of the gate's `failures`, those naming a prompt of the run `run`, split into what catches a
/// bug and what the emulated gate refused. A vacuity count names no prompt, and a phase mixing
/// Linear data types compared nothing with a bound, so neither is either.
pub fn catches<'a>(failures: &'a [String], run: &str) -> Catch<'a> {
    let prefix = format!("{run} prompt ");
    let (refused, caught): (Vec<&str>, Vec<&str>) = failures
        .iter()
        .map(String::as_str)
        .filter(|f| f.starts_with(&prefix) && !f.contains("mixed Linear data types"))
        .partition(|f| f.contains(" shadow: not emulated ("));
    Catch { caught, refused }
}

/// What a planted bug's run comes to ([`Catch::judge`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Judged {
    /// A comparison failed the run.
    Caught,
    /// The emulation refused a bug that changes the graph, on a switched card, where that
    /// refusal fails the gate.
    ExpectedRefusal,
    /// Nothing failed the run, and the bug is one the gate may miss.
    AllowedMiss,
    /// The emulation refused the run and was not expected to, so nothing compared it.
    Refused,
    /// Nothing failed the run.
    Missed,
}

impl Judged {
    /// Whether the demonstration holds.
    pub fn passes(self) -> bool {
        matches!(
            self,
            Judged::Caught | Judged::ExpectedRefusal | Judged::AllowedMiss
        )
    }

    /// The word the `PLANTED` line prints.
    pub fn verdict(self) -> &'static str {
        match self {
            Judged::Caught => "caught",
            Judged::ExpectedRefusal | Judged::Refused => "refused",
            Judged::AllowedMiss | Judged::Missed => "missed",
        }
    }
}

impl Catch<'_> {
    /// Judge a planted bug's run. `changes_graph`: the bug changes the graph's identity, which
    /// the clean model's emulated run cannot build. `row_binds`: the run's own
    /// [`RunOutcome::row_binds`](infr_llama::tolerance::gate::RunOutcome::row_binds) from a
    /// [`GateMode::TableWithShadow`](infr_llama::tolerance::gate::GateMode) evaluation, where it
    /// is `false` exactly on a switched card. `may_miss`: the gate is allowed to pass the bug
    /// here.
    pub fn judge(&self, changes_graph: bool, row_binds: bool, may_miss: bool) -> Judged {
        if !self.refused.is_empty() {
            if changes_graph && !row_binds {
                Judged::ExpectedRefusal
            } else {
                Judged::Refused
            }
        } else if !self.caught.is_empty() {
            Judged::Caught
        } else if may_miss {
            Judged::AllowedMiss
        } else {
            Judged::Missed
        }
    }
}
