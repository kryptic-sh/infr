//! Which reps of a `llama-bench` or `infr bench` run count, how many a run does, and whether a
//! cell's two figures may be divided: one rule for both tools and every mode, from the cell and
//! the reps' times alone.

use super::cells::{Cell, fmt_ratio, fmt_ts};
use super::stop::{Stop, Stopped};
use serde_json::Value;

/// The timed work a run does before its reps count. A tool starts slow after a pause (a card
/// raising its clocks), and how many reps that takes depends on how long one is
/// (`docs/perf/benchmarking.md`, "The warm-up before a figure").
pub const WARMUP_WORK_SECS: f64 = 1.0;
/// A rep shorter than this is short: a handful of them says little.
pub const SHORT_REP_SECS: f64 = 0.05;
/// The counted reps a run of short reps has at least, whatever `-r` asks for.
pub const SHORT_MIN_COUNTED: usize = 20;
/// The most reps one run does.
pub const MAX_RUN_REPS: usize = 5000;
/// The most runs a tool gets for one figure.
pub const MAX_MEASURE_RUNS: usize = 4;
/// How far the means of a run's two halves may be apart before the run is marked.
pub const DRIFT_MAX: f64 = 0.02;
/// The fewest counted reps whose halves are compared.
pub const DRIFT_MIN_REPS: usize = 6;
/// A counted rep under this share of its tool's fastest rep of the cell is a slow one, and one
/// is enough, however many are counted: the cell then gives no ratio. The fastest is taken over
/// every rep of every run, left out or replaced too, since the counted ones can all be slow
/// beside a rep that was not.
pub const SLOW_REP_SHARE: f64 = 0.5;
/// The reps planned for the warm-up, over what the latest run's fastest rep says: that rep may
/// have been taken while the tool was still speeding up, so a warm one is shorter.
const WARMUP_PLAN_MARGIN: f64 = 2.0;
/// That margin for the last of the [`MAX_MEASURE_RUNS`], after which nothing mends a short run.
const LAST_PLAN_MARGIN: f64 = 10.0;

/// The mark beside a figure where a run's halves differ ([`Run::drifts`]).
pub const DRIFT_MARK: char = '\u{2020}';
/// The mark beside a figure where a run counts fewer reps than it had to ([`Run::short`]).
pub const SHORT_MARK: char = '\u{2021}';
/// The mark beside a figure with a slow rep ([`SLOW_REP_SHARE`]).
pub const SLOW_MARK: char = '\u{a7}';

/// The line under a table that holds a cell at depth, where the restore is read and matched.
pub const DEPTH_NOTE: &str = "Cells at depth are measured from an idle card for both tools: \
    llama-bench restores its saved state before each rep with no shader work, and infr's reps \
    pause as long (the rep pause). Where that time was not read, infr's reps did not pause and a \
    ratio may flatter infr.";

/// That line where the restore is not read (no Vulkan device).
pub const DEPTH_NOTE_UNMATCHED: &str = "Cells at depth: llama-bench restores its saved state \
    before each rep with no shader work, and infr's reps did not pause (the restore is read on \
    Vulkan only), so on a card that clocks down a ratio may flatter infr.";

/// The line for cells at depth, `read` where llama-bench's restore is read and matched.
pub fn depth_note(read: bool) -> &'static str {
    if read {
        DEPTH_NOTE
    } else {
        DEPTH_NOTE_UNMATCHED
    }
}

/// The line that explains how the figures are taken and what the marks say.
pub fn rule_note() -> String {
    format!(
        "A figure is the mean of the reps after a run's warm-up: its leading reps up to \
         {WARMUP_WORK_SECS} s of timed work, at depth its first rep. The first rep and the \
         figure answer different questions (the first request after a pause, and a later one). \
         {DRIFT_MARK}: the halves of a run's counted reps differ by more than {}%; no mark can also \
         mean not checked (fewer than {DRIFT_MIN_REPS} counted). {SHORT_MARK}: a run still counted \
         too few reps after its reruns (at most {MAX_MEASURE_RUNS} runs of up to {MAX_RUN_REPS} \
         reps). {SLOW_MARK}: slow reps, a counted rep under {}% of the tool's fastest rep of the \
         cell, which may be one left out or from a replaced run; one is enough, and the cell is \
         then not comparable and has no ratio.",
        DRIFT_MAX * 100.0,
        SLOW_REP_SHARE * 100.0
    )
}

/// The mean of `reps`, `None` of none.
pub fn mean(reps: impl Iterator<Item = f64>) -> Option<f64> {
    let (sum, n) = reps.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    (n > 0).then_some(sum / n as f64)
}

/// The numbers of `row[field]`, which must be exactly `want` of them, each above zero.
fn numbers(row: &Value, field: &str, want: usize) -> Result<Vec<f64>, String> {
    let all: Vec<f64> = row[field]
        .as_array()
        .ok_or_else(|| format!("missing {field}"))?
        .iter()
        .filter_map(Value::as_f64)
        .filter(|&v| v > 0.0)
        .collect();
    if all.len() == want {
        Ok(all)
    } else {
        Err(format!("{} reps in {field}, expected {want}", all.len()))
    }
}

/// The reps of an `infr bench --json` row of `cell`, run with `-r want`. It gives each rep's
/// rate alone, so its time is the cell's timed tokens over that.
pub fn infr_reps(cell: &Cell, row: &Value, want: usize) -> Result<Vec<Rep>, String> {
    let (p, g) = cell.prompt_gen();
    let tokens = p.saturating_add(g) as f64;
    Ok(numbers(row, "reps_ts", want)?
        .into_iter()
        .map(|ts| Rep {
            ts,
            secs: tokens / ts,
        })
        .collect())
}

/// The reps of a `llama-bench -o json` row, run with `-r want`.
pub fn llama_reps(row: &Value, want: usize) -> Result<Vec<Rep>, String> {
    let ts = numbers(row, "samples_ts", want)?;
    let ns = numbers(row, "samples_ns", want)?;
    Ok(ts
        .into_iter()
        .zip(ns)
        .map(|(ts, ns)| Rep { ts, secs: ns / 1e9 })
        .collect())
}

/// The timed seconds of `reps`, in order.
pub fn rep_secs(reps: &[Rep]) -> Vec<f64> {
    reps.iter().map(|r| r.secs).collect()
}

/// One timed rep.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rep {
    pub ts: f64,
    pub secs: f64,
}

/// One run of one tool: every rep, and which of them count.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    reps: Vec<Rep>,
    /// The leading reps left out.
    warmup: usize,
    /// The counted reps the run had to have.
    wanted: usize,
    /// At depth, the time with no work before each rep: llama-bench's restore as read off its
    /// run, or the pause infr's was given.
    pause_ms: Option<f64>,
    /// The fastest rate of any rep measured for this run, those of the runs it replaced too.
    fastest_ts: f64,
}

/// The highest rate of `reps`, zero of none.
fn fastest_ts(reps: &[Rep]) -> f64 {
    reps.iter().map(|r| r.ts).fold(0.0, f64::max)
}

impl Run {
    /// `reps` of `cell`, measured where `-r` asked for `requested` counted reps.
    pub fn new(cell: &Cell, reps: Vec<Rep>, requested: usize) -> Self {
        let warmup = warmup_len(cell, &reps);
        let wanted = min_counted(cell, &reps, requested);
        let fastest_ts = fastest_ts(&reps);
        Self {
            reps,
            warmup,
            wanted,
            pause_ms: None,
            fastest_ts,
        }
    }

    /// The rate the slow-rep rule compares this run's counted reps with, at least.
    pub fn fastest_ts(&self) -> f64 {
        self.fastest_ts
    }

    pub fn with_pause(mut self, pause_ms: Option<f64>) -> Self {
        self.pause_ms = pause_ms;
        self
    }

    pub fn pause_ms(&self) -> Option<f64> {
        self.pause_ms
    }

    /// Every rep, each with whether it counts.
    pub fn reps(&self) -> impl Iterator<Item = (Rep, bool)> + '_ {
        self.reps
            .iter()
            .enumerate()
            .map(|(i, &r)| (r, i >= self.warmup))
    }

    /// The first rep the tool measured.
    pub fn first(&self) -> Option<Rep> {
        self.reps.first().copied()
    }

    /// The reps that count.
    pub fn counted(&self) -> &[Rep] {
        self.reps.get(self.warmup..).unwrap_or_default()
    }

    /// Whether the run counts fewer reps than it had to.
    pub fn short(&self) -> bool {
        self.counted().len() < self.wanted
    }

    /// The mean rate of the counted reps.
    #[cfg(test)]
    pub fn figure(&self) -> Option<f64> {
        mean(self.counted().iter().map(|r| r.ts))
    }

    /// Whether the means of the two halves of the counted reps are more than [`DRIFT_MAX`]
    /// apart, `None` of fewer than [`DRIFT_MIN_REPS`]. An odd run's middle rep is in neither.
    pub fn drifts(&self) -> Option<bool> {
        let counted = self.counted();
        if counted.len() < DRIFT_MIN_REPS {
            return None;
        }
        let half = counted.len() / 2;
        let first = mean(counted[..half].iter().map(|r| r.ts))?;
        let second = mean(counted[counted.len() - half..].iter().map(|r| r.ts))?;
        Some((first - second).abs() > DRIFT_MAX * second)
    }
}

/// The leading reps of a run to leave out: up to the one that brings the timed work to
/// [`WARMUP_WORK_SECS`], so always at least one.
///
/// At depth, the first rep alone: llama-bench restores its saved cache before every rep, and the
/// card clocks down meanwhile, which no number of reps mends.
pub fn warmup_len(cell: &Cell, reps: &[Rep]) -> usize {
    if cell.depth > 0 {
        return reps.len().min(1);
    }
    let mut work = 0.0;
    for (i, rep) in reps.iter().enumerate() {
        work += rep.secs;
        if work >= WARMUP_WORK_SECS {
            return i + 1;
        }
    }
    reps.len()
}

/// The time of the fastest rep, infinite of none.
fn fastest_secs(reps: &[Rep]) -> f64 {
    reps.iter().map(|r| r.secs).fold(f64::INFINITY, f64::min)
}

/// The counted reps a run must have: `requested` (`-r`), and at depth 0 at least
/// [`SHORT_MIN_COUNTED`] of short ones. At depth a rep costs a cache restore or refill besides
/// its own time, so the count stays `requested`.
pub fn min_counted(cell: &Cell, reps: &[Rep], requested: usize) -> usize {
    if cell.depth == 0 && fastest_secs(reps) < SHORT_REP_SECS {
        requested.max(SHORT_MIN_COUNTED)
    } else {
        requested
    }
}

/// The reps of a cell's first run: the `requested` ones and one to leave out, which is all a run
/// of long reps needs.
pub fn first_run_reps(requested: usize) -> usize {
    requested.saturating_add(1).min(MAX_RUN_REPS)
}

/// The reps to run again with, where the latest run `last` left too few to count, planning
/// `margin` warm-ups at its fastest rep's time.
fn rerun_reps(cell: &Cell, last: &[Rep], requested: usize, margin: f64) -> Option<usize> {
    let run = Run::new(cell, last.to_vec(), requested);
    if !run.short() {
        return None;
    }
    // A float cast saturates: no rep, or a rep of no time, plans the cap.
    let warmup = (WARMUP_WORK_SECS * margin / fastest_secs(last)).ceil() as usize;
    let reps = warmup.saturating_add(run.wanted).min(MAX_RUN_REPS);
    (reps > last.len()).then_some(reps)
}

/// Measure `tool` on `cell`: run it with [`first_run_reps`], and again with [`rerun_reps`]
/// while that leaves too few, up to [`MAX_MEASURE_RUNS`] runs, keeping only the latest, with
/// the fastest rate of all of them. `run` does a run of the given reps. A `stop` starts no
/// further run, and the runs taken so far are then no figure ([`Stop::run`]).
pub fn measure<E: From<Stopped> + std::fmt::Debug>(
    tool: &str,
    cell: &Cell,
    requested: usize,
    stop: &Stop,
    mut run: impl FnMut(usize) -> Result<Vec<Rep>, E>,
) -> Result<Run, E> {
    let mut reps = stop.run(|| run(first_run_reps(requested)))?;
    let mut fastest = fastest_ts(&reps);
    for i in 1..MAX_MEASURE_RUNS {
        let margin = if i + 1 == MAX_MEASURE_RUNS {
            LAST_PLAN_MARGIN
        } else {
            WARMUP_PLAN_MARGIN
        };
        let Some(again) = rerun_reps(cell, &reps, requested, margin) else {
            break;
        };
        reps = stop.run(|| {
            tracing::info!(
                "{tool} {}: too few reps counted, running again with {again}",
                cell.label()
            );
            run(again)
        })?;
        fastest = fastest.max(fastest_ts(&reps));
    }
    let mut run = Run::new(cell, reps, requested);
    run.fastest_ts = fastest;
    Ok(run)
}

/// The fastest rate of `runs`, one tool's runs of a cell, those they replaced too.
pub fn fastest_rate(runs: &[Run]) -> f64 {
    runs.iter().map(Run::fastest_ts).fold(0.0, f64::max)
}

/// Whether a counted rep of `runs`, one tool's runs of a cell, is slow ([`SLOW_REP_SHARE`]).
fn has_slow_reps(runs: &[Run]) -> bool {
    let fastest = fastest_rate(runs);
    runs.iter()
        .flat_map(Run::counted)
        .any(|r| r.ts < SLOW_REP_SHARE * fastest)
}

/// Why a cell of these two figures is not comparable, naming each tool with slow reps.
pub fn slow_note(infr: Option<&Figure>, llama: Option<&Figure>) -> Option<String> {
    let tools: Vec<&str> = [("infr", infr), ("llama.cpp", llama)]
        .into_iter()
        .filter(|(_, f)| f.is_some_and(Figure::slow_reps))
        .map(|(tool, _)| tool)
        .collect();
    (!tools.is_empty()).then(|| format!("not comparable: slow reps ({})", tools.join(", ")))
}

/// infr over llama.cpp, `None` where either figure is missing or has slow reps, or llama.cpp's
/// is not positive.
pub fn ratio(infr: Option<&Figure>, llama: Option<&Figure>) -> Option<f64> {
    if slow_note(infr, llama).is_some() {
        return None;
    }
    match (infr?.ts, llama?.ts) {
        (Some(i), Some(l)) if l > 0.0 => Some(i / l),
        _ => None,
    }
}

/// The ratio column of a table.
pub fn ratio_text(ratio: Option<f64>) -> String {
    ratio.map_or_else(|| "-".to_string(), fmt_ratio)
}

/// A figure as a table shows it: the rate, and the marks of the runs behind it.
#[derive(Debug, Clone, PartialEq)]
pub struct Figure {
    pub ts: Option<f64>,
    /// The first rep of the first run.
    first: Option<f64>,
    marks: String,
    slow: bool,
}

impl Figure {
    /// The figure of `runs`: the mean of each run's mean, so that a run of many reps weighs no
    /// more than one of few, as the order of the runs is balanced between the tools.
    pub fn of(runs: &[Run]) -> Self {
        let means = runs
            .iter()
            .filter_map(|r| mean(r.counted().iter().map(|r| r.ts)));
        let ts = mean(means);
        let mut marks = String::new();
        if runs.iter().any(|r| r.drifts() == Some(true)) {
            marks.push(DRIFT_MARK);
        }
        if runs.iter().any(Run::short) {
            marks.push(SHORT_MARK);
        }
        let slow = has_slow_reps(runs);
        if slow {
            marks.push(SLOW_MARK);
        }
        let first = runs.first().and_then(Run::first).map(|r| r.ts);
        Self {
            ts,
            first,
            marks,
            slow,
        }
    }

    /// The rate alone, for a figure no run of reps is behind.
    pub fn plain(ts: f64) -> Self {
        Self {
            ts: Some(ts),
            first: None,
            marks: String::new(),
            slow: false,
        }
    }

    /// Whether a counted rep behind the figure is slow ([`SLOW_REP_SHARE`]).
    pub fn slow_reps(&self) -> bool {
        self.slow
    }

    /// The first rep as a table shows it.
    pub fn first_text(&self) -> String {
        self.first.map_or_else(|| "-".to_string(), fmt_ts)
    }

    pub fn text(&self) -> String {
        let ts = self.ts.map_or_else(|| "-".to_string(), fmt_ts);
        format!("{ts}{}", self.marks)
    }
}

#[cfg(test)]
#[path = "reps_tests.rs"]
mod tests;
