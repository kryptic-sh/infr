//! Shared tool-execution abstraction (`BenchRunner`), failure classification, `Side` results,
//! and single-round / ABBA cell runners shared across `--standard`, `--sweep`, and single-model
//! `infr compare`.

use super::cells::{Cell, Tool, fmt_ts};
use super::record::{ModelSummary, RunInfo};
use super::reps::{Figure, Rep, Run, fastest_rate, measure, ratio, ratio_text, slow_note};
use super::stop::{Stop, Stopped};
use super::writer::format_device_row;
use crate::cmd::bench::DgBenchResult;
use crate::compare::diffusion::DgLlamaResult;
use serde_json::{Value, json};
use std::time::Duration;

/// `text` fit for one Markdown table cell: no `|`, no line break.
pub fn sanitize(text: &str) -> String {
    text.replace(['|', '\n'], "/")
}

/// Why one tool produced no figure for a cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The KV or the weights did not fit the device.
    Memory,
    /// The tool failed another way; the last line it said.
    Error(String),
    /// A stop was requested before the run, or ended it.
    Stopped,
}

impl From<Stopped> for Failure {
    fn from(_: Stopped) -> Self {
        Self::Stopped
    }
}

pub const STOPPED_CAUSE: &str = "stopped";
pub const STOPPED: &str = "not run: stopped";

impl Failure {
    /// What went wrong, as a phrase: `memory`, or `error: <last line>`.
    pub fn cause(&self) -> String {
        match self {
            Self::Memory => "memory".to_string(),
            Self::Error(e) => format!("error: {}", sanitize(e)),
            Self::Stopped => STOPPED_CAUSE.to_string(),
        }
    }

    /// The text the table shows in place of a figure.
    pub fn reason(&self) -> String {
        match self {
            Self::Memory => "not run: memory".to_string(),
            Self::Error(_) => self.cause(),
            Self::Stopped => STOPPED.to_string(),
        }
    }
}

/// `infr bench` refuses a cell whose KV does not fit once the context is clamped (`prompt 16385
/// + gen 0 exceeds the session KV capacity 8192`), or one with no usable KV at all (a message of
/// several lines, the phrase on the first). `stderr` is the child's whole standard error.
pub fn classify_infr(stderr: &str) -> Failure {
    if stderr.contains("exceeds the session KV capacity")
        || stderr.contains("no usable KV cache fits")
    {
        Failure::Memory
    } else {
        Failure::Error(last_line(stderr))
    }
}

/// `llama-bench` out of memory: the Vulkan allocation fails, then the context cannot be made.
pub fn classify_llama(stderr: &str) -> Failure {
    if stderr.contains("ErrorOutOfDeviceMemory") || stderr.contains("failed to create context") {
        Failure::Memory
    } else {
        Failure::Error(last_line(stderr))
    }
}

pub(super) fn last_line(text: &str) -> String {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("no output")
        .to_string()
}

/// `true` where a run's halves differ, `false` where every compared one agrees, `None` where no
/// run had the reps to compare.
fn drifts(runs: &[Run]) -> Option<bool> {
    runs.iter().filter_map(Run::drifts).reduce(|a, b| a || b)
}

fn run_json(run: &Run) -> Value {
    let reps: Vec<Value> = run
        .reps()
        .map(|(r, counted)| json!({ "t_s": r.ts, "secs": r.secs, "counted": counted }))
        .collect();
    json!({
        "reps": reps,
        "drift": run.drifts(),
        "short": run.short(),
        "rep_pause_ms": run.pause_ms(),
        "fastest_t_s": run.fastest_ts(),
    })
}

/// One tool's result for one cell.
#[derive(Debug, Clone, PartialEq)]
pub enum Side {
    /// The run of each round, in the order the rounds ran.
    Ran(Vec<Run>),
    /// A round ran, then the tool failed on a later one: the runs that were taken, and the
    /// [`Failure::cause`] of the rest.
    Partial(Vec<Run>, String),
    /// A scalar rate from an arm without per-rep `Run` objects (MTP or DiffusionGemma).
    Scalar(f64),
    NotRun(String),
}

impl Side {
    pub fn rounds(&self) -> &[Run] {
        match self {
            Self::Ran(r) | Self::Partial(r, _) => r,
            Self::Scalar(_) | Self::NotRun(_) => &[],
        }
    }

    /// The figure of the rounds that ran ([`Figure::of`], or [`Figure::plain`] for scalar).
    pub fn figure(&self) -> Figure {
        match self {
            Self::Scalar(ts) => Figure::plain(*ts),
            _ => Figure::of(self.rounds()),
        }
    }

    /// The mean of the rounds' means (or the scalar rate).
    pub fn avg(&self) -> Option<f64> {
        self.figure().ts
    }

    /// What the t/s column shows.
    pub fn text(&self) -> String {
        match self {
            Self::NotRun(why) => why.clone(),
            Self::Scalar(ts) => Figure::plain(*ts).text(),
            Self::Partial(runs, why) => {
                format!("{} (partial: {why})", Figure::of(runs).text())
            }
            Self::Ran(runs) => Figure::of(runs).text(),
        }
    }

    /// `min-max` over every counted rep, the half of a result an average deletes. A side with
    /// slow reps also gives the rate they were judged by, which may be none of those.
    pub fn spread(&self) -> String {
        let reps = || self.rounds().iter().flat_map(|r| r.counted()).map(|r| r.ts);
        let lo = reps().fold(f64::INFINITY, f64::min);
        let hi = reps().fold(f64::NEG_INFINITY, f64::max);
        if !(lo.is_finite() && hi.is_finite()) {
            return "-".to_string();
        }
        let range = format!("{}-{}", fmt_ts(lo), fmt_ts(hi));
        if !self.figure().slow_reps() {
            return range;
        }
        format!("{range} (fastest {})", fmt_ts(fastest_rate(self.rounds())))
    }

    /// The first rep of each round, `-` where the tool did not run.
    pub fn first_reps(&self) -> String {
        let all: Vec<String> = self
            .rounds()
            .iter()
            .filter_map(Run::first)
            .map(|r| fmt_ts(r.ts))
            .collect();
        if all.is_empty() {
            "-".to_string()
        } else {
            all.join(", ")
        }
    }

    /// The rep pause of each round: `-` where the tool did not run or the restore is not
    /// `matched`, "not read" where it should have been.
    pub fn pauses(&self, matched: bool) -> String {
        let all: Vec<String> = self
            .rounds()
            .iter()
            .filter(|_| matched)
            .map(|r| {
                r.pause_ms()
                    .map_or_else(|| "not read".to_string(), |ms| format!("{ms:.1}"))
            })
            .collect();
        if all.is_empty() {
            "-".to_string()
        } else {
            all.join(", ")
        }
    }

    pub fn to_json(&self) -> Value {
        match self {
            Self::NotRun(why) => json!({ "status": why }),
            Self::Scalar(ts) => json!({
                "status": "ok",
                "avg": ts,
                "t_s": ts,
            }),
            Self::Ran(_) | Self::Partial(_, _) => {
                let (status, failure) = match self {
                    Self::Ran(_) => ("ok", None),
                    Self::Partial(_, why) => ("partial", Some(why)),
                    _ => unreachable!(),
                };
                let runs = self.rounds();
                let mut v = json!({
                    "status": status,
                    "avg": self.avg(),
                    "drift": drifts(runs),
                    "short": runs.iter().any(Run::short),
                    "slow_reps": self.figure().slow_reps(),
                    "rounds": runs.iter().map(run_json).collect::<Vec<_>>(),
                });
                if let Some(why) = failure {
                    v["failure"] = json!(why);
                }
                v
            }
        }
    }
}

/// What `infr bench` and `llama-bench` each said about the build and placement they ran.
#[derive(Default, Clone, Debug)]
pub struct Provenance {
    pub infr: Option<Value>,
    pub llama: Option<Value>,
}

/// The fields of `row` named by `keys`, null where absent.
pub(super) fn pick(row: &Value, keys: &[(&str, &str)]) -> Value {
    Value::Object(
        keys.iter()
            .map(|&(out, key)| {
                (
                    out.to_string(),
                    row.get(key).cloned().unwrap_or(Value::Null),
                )
            })
            .collect(),
    )
}

pub(super) fn infr_placement(row: &Value) -> Value {
    pick(
        row,
        &[
            ("ubatch", "ubatch"),
            ("ubatch_pinned", "ubatch_pinned"),
            ("kv_k", "kv_k"),
            ("kv_v", "kv_v"),
        ],
    )
}

pub(super) fn llama_placement(row: &Value) -> Value {
    pick(
        row,
        &[
            ("build_commit", "build_commit"),
            ("build_number", "build_number"),
            ("ubatch", "n_ubatch"),
            ("type_k", "type_k"),
            ("type_v", "type_v"),
        ],
    )
}

/// One row of a comparison table (shared across `--standard`, `--sweep`, and single-model).
#[derive(Debug, Clone)]
pub struct CellRow {
    pub model: String,
    pub quant: String,
    pub shape: String,
    pub at_depth: bool,
    /// Whether llama-bench's restore was to be read and matched.
    pub matched: bool,
    pub load: Option<f64>,
    pub infr: Side,
    pub llama: Side,
}

impl CellRow {
    pub fn new(
        model: &str,
        quant: &str,
        cell: &Cell,
        matched: bool,
        load: Option<f64>,
        infr: Side,
        llama: Side,
    ) -> Self {
        Self {
            model: model.to_string(),
            quant: quant.to_string(),
            shape: cell.label(),
            at_depth: cell.depth > 0,
            matched,
            load,
            infr,
            llama,
        }
    }

    pub fn scalar(
        model: &str,
        quant: &str,
        shape: &str,
        load: Option<f64>,
        infr: Side,
        llama: Side,
    ) -> Self {
        Self {
            model: model.to_string(),
            quant: quant.to_string(),
            shape: shape.to_string(),
            at_depth: false,
            matched: false,
            load,
            infr,
            llama,
        }
    }

    /// [`ratio`] of the two sides, when both tools ran every round (or produced scalar rates).
    pub fn ratio(&self) -> Option<f64> {
        match (&self.infr, &self.llama) {
            (Side::Ran(_) | Side::Scalar(_), Side::Ran(_) | Side::Scalar(_)) => {
                ratio(Some(&self.infr.figure()), Some(&self.llama.figure()))
            }
            _ => None,
        }
    }

    pub fn table_row(&self) -> String {
        let ratio_col = slow_note(Some(&self.infr.figure()), Some(&self.llama.figure()))
            .unwrap_or_else(|| ratio_text(self.ratio()));
        format_device_row(
            &self.model,
            &self.quant,
            &self.shape,
            &self.infr.text(),
            &self.llama.text(),
            &ratio_col,
        )
    }

    pub fn detail_row(&self) -> String {
        format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} |",
            self.model,
            self.shape,
            self.infr.spread(),
            self.llama.spread(),
            self.infr.first_reps(),
            self.llama.first_reps(),
            self.infr.pauses(self.matched),
            self.llama.pauses(self.matched),
            self.load
                .map_or_else(|| "n/a".to_string(), |l| format!("{l:.2}"))
        )
    }

    pub fn to_json(&self) -> Value {
        let slow: Vec<&str> = [("infr", &self.infr), ("llama_cpp", &self.llama)]
            .into_iter()
            .filter(|(_, side)| side.figure().slow_reps())
            .map(|(key, _)| key)
            .collect();
        json!({
            "shape": self.shape,
            "load_1min": self.load,
            "infr": self.infr.to_json(),
            "llama_cpp": self.llama.to_json(),
            "ratio": self.ratio(),
            "not_comparable": slow,
        })
    }
}

/// Summary of one in-process DiffusionGemma benchmark measurement for the compare seam.
pub struct DgInfrMeasure {
    pub gen_ts: f64,
    pub parallel_ts: f64,
    pub steps: f64,
    /// One-time per-session setup, excluded from the throughput figures (see `DgBenchResult`).
    pub setup_secs: f64,
    pub device: Option<infr_llama::BenchDevice>,
}

impl From<DgBenchResult> for DgInfrMeasure {
    fn from(r: DgBenchResult) -> Self {
        Self {
            gen_ts: r.gen_ts,
            parallel_ts: r.parallel_ts,
            steps: r.steps,
            setup_secs: r.setup_secs,
            device: Some(r.device),
        }
    }
}

/// Abstract benchmark execution seam so production runs shell out through [`super::ModelBench`]
/// while tests drive full runs without spawning child processes.
pub trait BenchRunner {
    fn is_dg(&self) -> bool;
    fn has_mtp_head(&self) -> bool;
    fn matches_restore(&self, cell: &Cell) -> bool;
    fn round_order(&self, cell: &Cell) -> [Tool; 4];
    fn stop(&self) -> &Stop;
    fn set_stop(&mut self, stop: Stop);
    fn run_infr(
        &self,
        cell: &Cell,
        reps: usize,
        pause_ms: Option<f64>,
    ) -> Result<(Vec<Rep>, Value), Failure>;
    fn run_llama(
        &self,
        cell: &Cell,
        reps: usize,
    ) -> Result<(Vec<Rep>, Value, Option<f64>), Failure>;
    fn run_infr_mtp(&self, n_gen: usize) -> anyhow::Result<f64>;
    fn run_llama_mtp(&self, n_gen: usize) -> Option<f64>;
    fn run_dg_infr(&self, n_gen: usize) -> anyhow::Result<DgInfrMeasure>;
    fn run_dg_llama(&self, n_gen: usize) -> Option<DgLlamaResult>;
}

fn measure_llama_single(
    runner: &dyn BenchRunner,
    cell: &Cell,
    reps: usize,
    retry: Option<&str>,
    prov: &mut Provenance,
    run_info: &mut RunInfo,
) -> (Side, Option<f64>) {
    const RETRY_DELAY: Duration = Duration::from_secs(3);

    let mut attempt = || {
        let mut restored = None;
        let res = measure("llama-bench", cell, reps, runner.stop(), |n| {
            let (r, row, ms) = runner.run_llama(cell, n)?;
            run_info.observe_llama_row(&row);
            prov.llama.get_or_insert_with(|| llama_placement(&row));
            restored = ms;
            Ok::<_, Failure>(r)
        });
        (res, restored)
    };
    let (mut res, mut restored) = attempt();
    if let Err(e) = &res
        && let Some(name) = retry
        && !runner.stop().requested()
    {
        tracing::warn!("llama-bench failed ({name}), retrying once: {}", e.reason());
        runner.stop().sleep(RETRY_DELAY);
        (res, restored) = attempt();
    }
    match res {
        Ok(run) => (Side::Ran(vec![run.with_pause(restored)]), restored),
        Err(f) => {
            if f != Failure::Stopped {
                tracing::warn!("llama-bench ({}): {}", cell.label(), f.reason());
            }
            (Side::NotRun(f.reason()), None)
        }
    }
}

fn measure_infr_single(
    runner: &dyn BenchRunner,
    cell: &Cell,
    reps: usize,
    pause_ms: Option<f64>,
    retry: Option<&str>,
    prov: &mut Provenance,
    run_info: &mut RunInfo,
) -> Side {
    const RETRY_DELAY: Duration = Duration::from_secs(3);

    let mut attempt = || {
        measure("infr", cell, reps, runner.stop(), |n| {
            let (r, row) = runner.run_infr(cell, n, pause_ms)?;
            run_info.observe_infr_row(&row);
            prov.infr.get_or_insert_with(|| infr_placement(&row));
            Ok::<_, Failure>(r)
        })
    };
    let mut res = attempt();
    if let Err(e) = &res
        && let Some(name) = retry
        && !runner.stop().requested()
    {
        tracing::warn!("infr bench failed ({name}), retrying once: {}", e.reason());
        runner.stop().sleep(RETRY_DELAY);
        res = attempt();
    }
    match res {
        Ok(run) => Side::Ran(vec![run.with_pause(pause_ms)]),
        Err(f) => {
            if f != Failure::Stopped {
                tracing::warn!("infr bench ({}): {}", cell.label(), f.reason());
            }
            Side::NotRun(f.reason())
        }
    }
}

/// Measure one single-round cell on both tools (llama.cpp first at depth where its restore is
/// matched, else infr first), optionally retrying once per tool on failure.
pub fn measure_single_cell(
    runner: &dyn BenchRunner,
    cell: &Cell,
    reps: usize,
    retry: Option<&str>,
    prov: &mut Provenance,
    run_info: &mut RunInfo,
    summary: &mut ModelSummary,
) -> (Side, Side, Option<f64>) {
    let matched = runner.matches_restore(cell);
    let (infr, llama, pause_ms) = if matched {
        let (llama, pause) = measure_llama_single(runner, cell, reps, retry, prov, run_info);
        let infr = measure_infr_single(runner, cell, reps, pause, retry, prov, run_info);
        (infr, llama, pause)
    } else {
        let infr = measure_infr_single(runner, cell, reps, None, retry, prov, run_info);
        let (llama, pause) = measure_llama_single(runner, cell, reps, retry, prov, run_info);
        (infr, llama, pause)
    };
    if matched {
        summary.rep_pauses_ms.push((cell.label(), pause_ms));
    }
    summary.infr.clone_from(&prov.infr);
    summary.llama_cpp.clone_from(&prov.llama);
    (infr, llama, pause_ms)
}
