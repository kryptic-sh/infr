//! `infr compare --standard`: the standard benchmark set, run on both tools in ABBA order, printed
//! as a `Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama` table and, with `--json`,
//! as one JSON object. A device page's table adds a final `Run` column keyed to its `Runs` list
//! (`docs/perf/README.md`), which is filled in when the output is pasted.

use super::cells::{
    ABBA, Cell, Tool, fmt_ts, load_1min, model_dir_name, parse_turn, refusal, split_model_name,
    standard_cells,
};
use super::reps::{
    DRIFT_MAX, Figure, MAX_RUN_REPS, Rep, Run, SLOW_REP_SHARE, WARMUP_WORK_SECS, depth_note,
    fastest_rate, infr_reps, llama_reps, measure, ratio, ratio_text, rep_secs, rule_note,
    slow_note,
};
use super::restore::restore_ms;
use super::{ModelBench, llama_kv_flags, reads_restore};
use infr_core::config::Config;
use serde_json::{Value, json};
use std::sync::Arc;

/// The build `infr` was made from, set by `infr-cli/build.rs`.
const BUILD_SHA: &str = env!("INFR_BUILD_SHA");

/// How many times each tool runs a cell, in [`ABBA`] order.
const ROUNDS: usize = 2;

/// `text` fit for one table cell: no `|`, no line break.
fn sanitize(text: &str) -> String {
    text.replace(['|', '\n'], "/")
}

/// Why one tool produced no figure for a cell.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Failure {
    /// The KV or the weights did not fit the device.
    Memory,
    /// The tool failed another way; the last line it said.
    Error(String),
}

impl Failure {
    /// What went wrong, as a phrase: `memory`, or `error: <last line>`.
    fn cause(&self) -> String {
        match self {
            Self::Memory => "memory".to_string(),
            Self::Error(e) => format!("error: {}", sanitize(e)),
        }
    }

    /// The text the table shows in place of a figure.
    fn reason(&self) -> String {
        match self {
            Self::Memory => "not run: memory".to_string(),
            Self::Error(_) => self.cause(),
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

fn last_line(text: &str) -> String {
    text.lines()
        .rev()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("no output")
        .to_string()
}

/// One tool's result for one cell.
#[derive(Debug, Clone, PartialEq)]
pub enum Side {
    /// The run of each round, in the order the rounds ran.
    Ran(Vec<Run>),
    /// A round ran, then the tool failed on a later one: the runs that were taken, and the
    /// [`Failure::cause`] of the rest.
    Partial(Vec<Run>, String),
    NotRun(String),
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

impl Side {
    fn rounds(&self) -> &[Run] {
        match self {
            Self::Ran(r) | Self::Partial(r, _) => r,
            Self::NotRun(_) => &[],
        }
    }

    /// The figure of the rounds that ran ([`Figure::of`]).
    fn figure(&self) -> Figure {
        Figure::of(self.rounds())
    }

    /// The mean of the rounds' means.
    fn avg(&self) -> Option<f64> {
        self.figure().ts
    }

    /// What the t/s column shows.
    fn text(&self) -> String {
        match self {
            Self::NotRun(why) => why.clone(),
            Self::Partial(runs, why) => {
                format!("{} (partial: {why})", Figure::of(runs).text())
            }
            Self::Ran(runs) => Figure::of(runs).text(),
        }
    }

    /// `min-max` over every counted rep, the half of a result an average deletes. A side with
    /// slow reps also gives the rate they were judged by, which may be none of those.
    fn spread(&self) -> String {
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
    fn first_reps(&self) -> String {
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
    fn pauses(&self, matched: bool) -> String {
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

    fn to_json(&self) -> Value {
        let (status, failure) = match self {
            Self::Ran(_) => ("ok", None),
            Self::Partial(_, why) => ("partial", Some(why)),
            Self::NotRun(why) => return json!({ "status": why }),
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

/// What one tool has done so far in one cell.
#[derive(Default)]
struct Progress {
    rounds: Vec<Run>,
    failed: Option<Failure>,
}

impl Progress {
    fn into_side(self) -> Side {
        match (self.rounds.is_empty(), self.failed) {
            (_, None) => Side::Ran(self.rounds),
            (true, Some(f)) => Side::NotRun(f.reason()),
            (false, Some(f)) => Side::Partial(self.rounds, f.cause()),
        }
    }
}

/// [`ABBA`] with llama.cpp first: at depth infr's reps pause as long as llama-bench's restore
/// took, which its run shows.
const BAAB: [Tool; 4] = [Tool::Llama, Tool::Infr, Tool::Infr, Tool::Llama];

impl ModelBench {
    /// The order of `cell`'s rounds: llama.cpp first where its restore is matched.
    fn round_order(&self, cell: &Cell) -> [Tool; 4] {
        if self.matches_restore(cell) {
            BAAB
        } else {
            ABBA
        }
    }
}

/// Run one cell on both tools in the order `order`. `run` measures one tool once and returns that
/// run. A tool that fails is not run again for this cell, and keeps the rounds it took;
/// the other tool still runs.
pub fn run_cell(
    order: [Tool; 4],
    mut run: impl FnMut(Tool) -> Result<Run, Failure>,
) -> (Side, Side) {
    let (mut infr, mut llama) = (Progress::default(), Progress::default());
    for tool in order {
        let progress = match tool {
            Tool::Infr => &mut infr,
            Tool::Llama => &mut llama,
        };
        if progress.failed.is_none() {
            match run(tool) {
                Ok(r) => progress.rounds.push(r),
                Err(f) => progress.failed = Some(f),
            }
        }
    }
    (infr.into_side(), llama.into_side())
}

/// One row of the result table.
pub struct CellRow {
    model: String,
    quant: String,
    shape: String,
    at_depth: bool,
    /// Whether llama-bench's restore was to be read and matched.
    matched: bool,
    load: Option<f64>,
    infr: Side,
    llama: Side,
}

impl CellRow {
    fn new(
        run: &ModelRun,
        cell: &Cell,
        matched: bool,
        load: Option<f64>,
        infr: Side,
        llama: Side,
    ) -> Self {
        Self {
            model: run.name.clone(),
            quant: run.quant.clone(),
            shape: cell.label(),
            at_depth: cell.depth > 0,
            matched,
            load,
            infr,
            llama,
        }
    }

    /// [`ratio`] of the two sides, when both tools ran every round.
    fn ratio(&self) -> Option<f64> {
        match (&self.infr, &self.llama) {
            (Side::Ran(_), Side::Ran(_)) => {
                ratio(Some(&self.infr.figure()), Some(&self.llama.figure()))
            }
            _ => None,
        }
    }

    fn table_row(&self) -> String {
        format!(
            "| {} | {} | {} | {} | {} | {} |",
            self.model,
            self.quant,
            self.shape,
            self.infr.text(),
            self.llama.text(),
            slow_note(Some(&self.infr.figure()), Some(&self.llama.figure()))
                .unwrap_or_else(|| ratio_text(self.ratio()))
        )
    }

    fn detail_row(&self) -> String {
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

    fn to_json(&self) -> Value {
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

const TABLE_HEADER: &str = "| Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama |\n\
                            | --- | --- | --- | ---: | ---: | ---: |";
const DETAIL_HEADER: &str = "| Model | Shape | infr reps (min-max) | llama.cpp reps (min-max) | \
                             infr first rep | llama.cpp first rep | infr rep pause ms | \
                             llama.cpp restore ms | 1-min load |\n\
                             | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |";

/// What `infr bench` and `llama-bench` each said about the build and placement they ran.
#[derive(Default)]
struct Provenance {
    infr: Option<Value>,
    llama: Option<Value>,
}

/// The fields of `row` named by `keys`, null where absent.
fn pick(row: &Value, keys: &[(&str, &str)]) -> Value {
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

/// A finished `infr bench --json` child of `cell` run with `-r n`: its reps and its row, or why
/// there is no figure.
/// `stderr` is the whole of it, not a tail: the phrase that says the KV did not fit can sit lines
/// above the end.
fn parse_infr_output(
    cell: &Cell,
    n: usize,
    success: bool,
    stdout: &[u8],
    stderr: &str,
) -> Result<(Vec<Rep>, Value), Failure> {
    if !success {
        return Err(classify_infr(stderr));
    }
    let v: Value = serde_json::from_slice(stdout)
        .map_err(|e| Failure::Error(format!("parsing infr bench output: {e}")))?;
    let row = v.get(0).cloned().unwrap_or(Value::Null);
    let reps = infr_reps(cell, &row, n).map_err(|e| Failure::Error(format!("infr bench: {e}")))?;
    Ok((reps, row))
}

/// A finished `llama-bench -o json` child run with `-r n`: the samples and the row of `cell`, or
/// why there is no figure. `-pg` adds rows, so the row is picked by its `(n_prompt, n_gen)`.
fn parse_llama_output(
    cell: &Cell,
    n: usize,
    stdout: &[u8],
    stderr: &str,
) -> Result<(Vec<Rep>, Value), Failure> {
    let rows: Value = serde_json::from_slice(stdout).map_err(|_| classify_llama(stderr))?;
    let (np, ng) = cell.prompt_gen();
    let row = rows
        .as_array()
        .and_then(|rows| {
            rows.iter().find(|r| {
                r["n_prompt"].as_u64() == Some(np as u64) && r["n_gen"].as_u64() == Some(ng as u64)
            })
        })
        .ok_or_else(|| Failure::Error("llama-bench printed no row for the shape".to_string()))?;
    let reps = llama_reps(row, n).map_err(|e| Failure::Error(format!("llama-bench: {e}")))?;
    Ok((reps, row.clone()))
}

impl ModelBench {
    /// One `infr bench` run of `cell` with `-r n`: its reps, and the placement it reports the
    /// first time.
    fn standard_infr(
        &self,
        cell: &Cell,
        n: usize,
        pause_ms: Option<f64>,
        prov: &mut Provenance,
    ) -> Result<Vec<Rep>, Failure> {
        let args = self.infr_cell_args(cell, pause_ms);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = self
            .bench_command(n, &args)
            .output()
            .map_err(|e| Failure::Error(format!("running infr bench: {e}")))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let (reps, row) = parse_infr_output(cell, n, out.status.success(), &out.stdout, &stderr)?;
        prov.infr.get_or_insert_with(|| {
            pick(
                &row,
                &[
                    ("ubatch", "ubatch"),
                    ("ubatch_pinned", "ubatch_pinned"),
                    ("kv_k", "kv_k"),
                    ("kv_v", "kv_v"),
                ],
            )
        });
        Ok(reps)
    }

    /// One `llama-bench` run of `cell` with `-r n`: the samples of the matching row, and the
    /// build and placement it reports the first time.
    fn standard_llama(
        &self,
        cell: &Cell,
        n: usize,
        prov: &mut Provenance,
    ) -> Result<(Vec<Rep>, Option<f64>), Failure> {
        let args = cell.llama_args();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let cmd = self
            .llama_command(n, &args)
            .map_err(|e| Failure::Error(format!("{e:#}")))?;
        let (out, lines) = self
            .llama_output(cell, cmd)
            .map_err(|e| Failure::Error(format!("running llama-bench: {e}")))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let (reps, row) = parse_llama_output(cell, n, &out.stdout, &stderr)?;
        prov.llama.get_or_insert_with(|| {
            pick(
                &row,
                &[
                    ("build_commit", "build_commit"),
                    ("build_number", "build_number"),
                    ("ubatch", "n_ubatch"),
                    ("type_k", "type_k"),
                    ("type_v", "type_v"),
                ],
            )
        });
        let pause_ms = restore_ms(&lines, &rep_secs(&reps));
        Ok((reps, pause_ms))
    }
}

/// One tool's run of `cell` for [`run_cell`], `pause_ms` holding llama-bench's restore as its
/// last run showed it.
fn standard_run(
    mb: &ModelBench,
    cell: &Cell,
    reps: usize,
    tool: Tool,
    pause_ms: &mut Option<f64>,
    prov: &mut Provenance,
) -> Result<Run, Failure> {
    match tool {
        Tool::Infr => {
            let pause = *pause_ms;
            measure("infr", cell, reps, |n| {
                mb.standard_infr(cell, n, pause, prov)
            })
            .map(|run| run.with_pause(pause))
        }
        Tool::Llama => {
            let mut restored = None;
            let run = measure("llama-bench", cell, reps, |n| {
                let (reps, ms) = mb.standard_llama(cell, n, prov)?;
                restored = ms;
                Ok(reps)
            })?;
            *pause_ms = restored;
            Ok(run.with_pause(restored))
        }
    }
}

/// The flags `--standard` takes beyond a model list.
pub struct StandardOpts<'a> {
    pub depths: &'a [usize],
    pub gen_tokens: usize,
    pub turns: &'a [String],
    pub dev: &'a str,
    pub ngl: usize,
    pub threads: usize,
    pub reps: usize,
    pub ubatch: usize,
    pub llama_bench: &'a str,
    pub json: bool,
}

/// One result line: on stdout, or on the log when `--json` keeps stdout for the object.
fn emit(json: bool, line: &str) {
    if json {
        tracing::info!("{line}");
    } else {
        // print-ok: program OUTPUT — an `infr compare --standard` table row; users pipe and diff it.
        println!("{line}");
    }
}

/// Everything one model's run leaves for the footer and the JSON object.
struct ModelRun {
    name: String,
    quant: String,
    n_ctx_train: Option<usize>,
    prov: Provenance,
    rows: Vec<CellRow>,
    /// Why no cell of this model ran, when none did: the model did not resolve, is not
    /// supported, or its trained context could not be read. Already fit for a table cell.
    status: Option<String>,
}

impl ModelRun {
    /// A model none of whose cells ran, for the reason `status` says.
    fn failed(name: String, quant: String, n_ctx_train: Option<usize>, status: String) -> Self {
        Self {
            name,
            quant,
            n_ctx_train,
            prov: Provenance::default(),
            rows: Vec::new(),
            status: Some(status),
        }
    }

    /// A model that did not resolve (a pull failed, say), named as the user gave it.
    fn unresolved(model: &str, error: &anyhow::Error) -> Self {
        let why = Failure::Error(format!("{error:#}")).reason();
        Self::failed(sanitize(model), "-".to_string(), None, why)
    }

    /// The table row of a model that did not run, in the place of its cells.
    fn status_row(&self) -> Option<String> {
        let why = self.status.as_ref()?;
        Some(format!(
            "| {} | {} | - | {why} | {why} | - |",
            self.name, self.quant
        ))
    }

    fn to_json(&self) -> Value {
        json!({
            "model": self.name,
            "quant": self.quant,
            "status": self.status.as_deref().unwrap_or("ok"),
            "n_ctx_train": self.n_ctx_train,
            "infr": self.prov.infr,
            "llama_cpp": self.prov.llama,
            "cells": self.rows.iter().map(CellRow::to_json).collect::<Vec<_>>(),
        })
    }

    fn footer(&self) -> String {
        if let Some(why) = &self.status {
            return format!("- {} {}: {why}", self.name, self.quant);
        }
        let get = |v: &Option<Value>, k: &str| {
            v.as_ref()
                .and_then(|v| v.get(k))
                .filter(|v| !v.is_null())
                .map_or_else(
                    || "n/a".to_string(),
                    |v| v.to_string().trim_matches('"').to_string(),
                )
        };
        let loads: Vec<f64> = self.rows.iter().filter_map(|r| r.load).collect();
        let load = if loads.is_empty() {
            "n/a".to_string()
        } else {
            let lo = loads.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = loads.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            format!("{lo:.2}-{hi:.2}")
        };
        format!(
            "- {} {} (trained context {}): infr ubatch {}, KV k {} v {}; llama.cpp build {} \
             (number {}), ubatch {}, KV k {} v {}; 1-minute load at cell start {load}",
            self.name,
            self.quant,
            self.n_ctx_train
                .map_or_else(|| "n/a".to_string(), |n| n.to_string()),
            get(&self.prov.infr, "ubatch"),
            get(&self.prov.infr, "kv_k"),
            get(&self.prov.infr, "kv_v"),
            get(&self.prov.llama, "build_commit"),
            get(&self.prov.llama, "build_number"),
            get(&self.prov.llama, "ubatch"),
            get(&self.prov.llama, "type_k"),
            get(&self.prov.llama, "type_v"),
        )
    }
}

/// The line for cells at depth where `runs` hold a row at depth.
fn note_at_depth(runs: &[ModelRun], opts: &StandardOpts) -> Option<&'static str> {
    runs.iter()
        .flat_map(|r| &r.rows)
        .any(|r| r.at_depth)
        .then(|| depth_note(reads_restore(opts.dev, opts.ngl)))
}

/// The whole run as one JSON object: every model, including those that did not run.
fn standard_json(opts: &StandardOpts, runs: &[ModelRun]) -> Value {
    json!({
        "infr_sha": BUILD_SHA,
        "device": opts.dev,
        "reps": opts.reps,
        "warmup_work_secs": WARMUP_WORK_SECS,
        "max_run_reps": MAX_RUN_REPS,
        "drift_max": DRIFT_MAX,
        "slow_rep_share": SLOW_REP_SHARE,
        "rounds": ROUNDS,
        "depth_note": note_at_depth(runs, opts),
        "llama_bench": opts.llama_bench,
        "models": runs.iter().map(ModelRun::to_json).collect::<Vec<_>>(),
    })
}

/// Every cell of `cells` on one model. A failure of the model itself (it does not resolve, it is
/// not supported, its context cannot be read) is returned as a [`ModelRun`] with a status, never
/// as an error: the models before and after it still report.
fn run_model(
    model: &str,
    opts: &StandardOpts,
    cells: &[Cell],
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> ModelRun {
    let mb = match ModelBench::new(
        model,
        opts.dev,
        opts.ngl,
        opts.threads,
        opts.reps,
        opts.ubatch,
        opts.llama_bench,
        cfg.clone(),
        globals,
    ) {
        Ok(mb) => mb,
        Err(e) => return ModelRun::unresolved(model, &e),
    };
    let file = model_dir_name(&mb.gguf_path)
        .filter(|_| mb.gguf_path.is_dir())
        .or_else(|| mb.gguf_path.file_name()?.to_str().map(str::to_string))
        .unwrap_or_else(|| model.to_string());
    let (name, quant) = split_model_name(&file);
    if mb.is_dg {
        return ModelRun::failed(name, quant, None, "not run: unsupported".to_string());
    }
    let n_ctx_train = match infr_llama::trained_context(&mb.gguf_path) {
        Ok(n) => n,
        Err(e) => {
            let why = format!("not run: context unknown ({})", sanitize(&format!("{e:#}")));
            return ModelRun::failed(name, quant, None, why);
        }
    };
    let mut run = ModelRun {
        name,
        quant,
        n_ctx_train: Some(n_ctx_train),
        prov: Provenance::default(),
        rows: Vec::new(),
        status: None,
    };
    for cell in cells {
        let load = load_1min();
        let (infr, llama) = match refusal(cell, n_ctx_train) {
            Some(why) => (Side::NotRun(why.into()), Side::NotRun(why.into())),
            None => {
                let order = mb.round_order(cell);
                let mut pause_ms = None;
                run_cell(order, |tool| {
                    standard_run(&mb, cell, opts.reps, tool, &mut pause_ms, &mut run.prov)
                })
            }
        };
        let row = CellRow::new(&run, cell, mb.matches_restore(cell), load, infr, llama);
        emit(opts.json, &row.table_row());
        run.rows.push(row);
    }
    run
}

/// The lines above the table: what ran, in which order, and how the figures are taken.
fn header(opts: &StandardOpts) -> String {
    let at_depth = if reads_restore(opts.dev, opts.ngl) {
        " (llama.cpp first at depth)"
    } else {
        ""
    };
    format!(
        "infr {BUILD_SHA}, device {}, -r {} (counted reps at least), {ROUNDS} rounds per cell in \
         ABBA order{at_depth}, llama-bench {}. llama-bench does not report its build type.\n{}\n",
        opts.dev,
        opts.reps,
        opts.llama_bench,
        rule_note()
    )
}

/// `infr compare --standard <models...>`: the standard set on every model, both tools alternating
/// in ABBA order, one markdown row per cell as it finishes (or one JSON object at the end).
pub fn cmd_compare_standard(
    models: &[String],
    opts: &StandardOpts,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> anyhow::Result<()> {
    let turns = opts
        .turns
        .iter()
        .map(|t| parse_turn(t))
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!opts.depths.is_empty(), "--ctx needs at least one depth");
    anyhow::ensure!(opts.reps > 0, "-r needs at least one repetition");
    llama_kv_flags(cfg)?;
    let cells = standard_cells(opts.depths, opts.gen_tokens, &turns);

    emit(opts.json, &header(opts));
    emit(opts.json, TABLE_HEADER);

    let mut runs: Vec<ModelRun> = Vec::new();
    for model in models {
        let run = run_model(model, opts, &cells, cfg, globals);
        if let Some(row) = run.status_row() {
            emit(opts.json, &row);
        }
        runs.push(run);
    }

    if opts.json {
        // print-ok: program OUTPUT — `infr compare --standard --json`; users pipe it.
        println!("{}", standard_json(opts, &runs));
    } else {
        if let Some(note) = note_at_depth(&runs, opts) {
            emit(false, &format!("\n{note}"));
        }
        emit(
            false,
            "\nPer-rep spread, each run's first rep and the load at each cell's start:\n",
        );
        emit(false, DETAIL_HEADER);
        for row in runs.iter().flat_map(|r| &r.rows) {
            emit(false, &row.detail_row());
        }
        emit(false, "\nBuild and placement:\n");
        for line in runs.iter().map(ModelRun::footer) {
            emit(false, &line);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "standard_tests.rs"]
mod tests;
