//! `infr compare --standard`: plan 40's benchmark set, run on both tools in ABBA order, printed
//! as a `Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama` table and, with `--json`,
//! as one JSON object. A device page's table adds a final `Run` column keyed to its `Runs` list
//! (`docs/perf/README.md`), which is filled in when the output is pasted.

use super::cells::{
    fmt_ratio, fmt_ts, load_1min, model_dir_name, parse_turn, refusal, split_model_name,
    standard_cells, Cell, Tool, ABBA,
};
use super::ModelBench;
use infr_core::config::Config;
use serde_json::{json, Value};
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
    /// The reps of each round, in the order the rounds ran.
    Ran(Vec<Vec<f64>>),
    /// A round ran, then the tool failed on a later one: the reps that were taken, and the
    /// [`Failure::cause`] of the rest.
    Partial(Vec<Vec<f64>>, String),
    NotRun(String),
}

impl Side {
    fn rounds(&self) -> &[Vec<f64>] {
        match self {
            Self::Ran(r) | Self::Partial(r, _) => r,
            Self::NotRun(_) => &[],
        }
    }

    fn reps(&self) -> impl Iterator<Item = f64> + '_ {
        self.rounds().iter().flatten().copied()
    }

    /// The mean of every rep of every round that ran.
    fn avg(&self) -> Option<f64> {
        let (sum, n) = self.reps().fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
        (n > 0).then(|| sum / n as f64)
    }

    /// What the t/s column shows.
    fn text(&self) -> String {
        match (self, self.avg()) {
            (Self::NotRun(why), _) => why.clone(),
            (Self::Partial(_, why), Some(avg)) => format!("{} (partial: {why})", fmt_ts(avg)),
            (_, Some(avg)) => fmt_ts(avg),
            (_, None) => "-".to_string(),
        }
    }

    /// `min-max` over every rep, the half of a result an average deletes.
    fn spread(&self) -> String {
        let lo = self.reps().fold(f64::INFINITY, f64::min);
        let hi = self.reps().fold(f64::NEG_INFINITY, f64::max);
        if lo.is_finite() && hi.is_finite() {
            format!("{}-{}", fmt_ts(lo), fmt_ts(hi))
        } else {
            "-".to_string()
        }
    }

    fn to_json(&self) -> Value {
        match self {
            Self::Ran(rounds) => json!({ "status": "ok", "avg": self.avg(), "rounds": rounds }),
            Self::Partial(rounds, why) => {
                json!({ "status": "partial", "failure": why, "avg": self.avg(), "rounds": rounds })
            }
            Self::NotRun(why) => json!({ "status": why }),
        }
    }
}

/// What one tool has done so far in one cell.
#[derive(Default)]
struct Progress {
    rounds: Vec<Vec<f64>>,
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

/// Run one cell on both tools in [`ABBA`] order. `run` measures one tool once and returns that
/// run's reps. A tool that fails is not run again for this cell, and keeps the rounds it took;
/// the other tool still runs.
pub fn run_cell(mut run: impl FnMut(Tool) -> Result<Vec<f64>, Failure>) -> (Side, Side) {
    let (mut infr, mut llama) = (Progress::default(), Progress::default());
    for tool in ABBA {
        let progress = match tool {
            Tool::Infr => &mut infr,
            Tool::Llama => &mut llama,
        };
        if progress.failed.is_none() {
            match run(tool) {
                Ok(reps) => progress.rounds.push(reps),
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
    load: Option<f64>,
    infr: Side,
    llama: Side,
}

impl CellRow {
    /// infr over llama.cpp, when both tools ran every round and llama.cpp's figure is positive.
    fn ratio(&self) -> Option<f64> {
        match (&self.infr, &self.llama) {
            (Side::Ran(_), Side::Ran(_)) => match (self.infr.avg(), self.llama.avg()) {
                (Some(i), Some(l)) if l > 0.0 => Some(i / l),
                _ => None,
            },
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
            self.ratio().map_or_else(|| "-".to_string(), fmt_ratio)
        )
    }

    fn detail_row(&self) -> String {
        format!(
            "| {} | {} | {} | {} | {} |",
            self.model,
            self.shape,
            self.infr.spread(),
            self.llama.spread(),
            self.load
                .map_or_else(|| "n/a".to_string(), |l| format!("{l:.2}"))
        )
    }

    fn to_json(&self) -> Value {
        json!({
            "shape": self.shape,
            "load_1min": self.load,
            "infr": self.infr.to_json(),
            "llama_cpp": self.llama.to_json(),
            "ratio": self.ratio(),
        })
    }
}

const TABLE_HEADER: &str = "| Model | Quant | Shape | infr t/s | llama.cpp t/s | infr/llama |\n\
                            | --- | --- | --- | ---: | ---: | ---: |";
const DETAIL_HEADER: &str = "| Model | Shape | infr reps (min-max) | llama.cpp reps (min-max) | \
                             1-min load |\n| --- | --- | ---: | ---: | ---: |";

/// What `infr bench` and `llama-bench` each said about the build and placement they ran.
#[derive(Default)]
struct Provenance {
    infr: Option<Value>,
    llama: Option<Value>,
}

/// A JSON array of numbers, if it is a non-empty one.
fn reps_of(v: &Value) -> Option<Vec<f64>> {
    let reps: Vec<f64> = v.as_array()?.iter().filter_map(Value::as_f64).collect();
    (!reps.is_empty()).then_some(reps)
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

/// A finished `infr bench --json` child: its reps and its row, or why there is no figure.
/// `stderr` is the whole of it, not a tail: the phrase that says the KV did not fit can sit lines
/// above the end.
fn parse_infr_output(
    success: bool,
    stdout: &[u8],
    stderr: &str,
) -> Result<(Vec<f64>, Value), Failure> {
    if !success {
        return Err(classify_infr(stderr));
    }
    let v: Value = serde_json::from_slice(stdout)
        .map_err(|e| Failure::Error(format!("parsing infr bench output: {e}")))?;
    let row = v.get(0).cloned().unwrap_or(Value::Null);
    let reps = reps_of(&row["reps_ts"])
        .ok_or_else(|| Failure::Error("infr bench: missing reps_ts".to_string()))?;
    Ok((reps, row))
}

/// A finished `llama-bench -o json` child: the samples and the row of `cell`, or why there is no
/// figure. `-pg` adds rows, so the row is picked by its `(n_prompt, n_gen)`.
fn parse_llama_output(
    cell: &Cell,
    stdout: &[u8],
    stderr: &str,
) -> Result<(Vec<f64>, Value), Failure> {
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
    let reps = reps_of(&row["samples_ts"])
        .ok_or_else(|| Failure::Error("llama-bench: missing samples_ts".to_string()))?;
    Ok((reps, row.clone()))
}

impl ModelBench {
    /// One `infr bench` run of `cell`: its reps, and the placement it reports the first time.
    fn standard_infr(&self, cell: &Cell, prov: &mut Provenance) -> Result<Vec<f64>, Failure> {
        let args = cell.infr_args();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = self
            .bench_command(&args)
            .output()
            .map_err(|e| Failure::Error(format!("running infr bench: {e}")))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let (reps, row) = parse_infr_output(out.status.success(), &out.stdout, &stderr)?;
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

    /// One `llama-bench` run of `cell`: the samples of the matching row, and the build and
    /// placement it reports the first time.
    fn standard_llama(&self, cell: &Cell, prov: &mut Provenance) -> Result<Vec<f64>, Failure> {
        let args = cell.llama_args();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = self
            .llama_command(&args)
            .output()
            .map_err(|e| Failure::Error(format!("running llama-bench: {e}")))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        let (reps, row) = parse_llama_output(cell, &out.stdout, &stderr)?;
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
        Ok(reps)
    }
}

/// The flags `--standard` takes beyond a model list.
pub struct StandardOpts<'a> {
    pub depths: &'a [usize],
    pub gen: usize,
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

/// The whole run as one JSON object: every model, including those that did not run.
fn standard_json(opts: &StandardOpts, runs: &[ModelRun]) -> Value {
    json!({
        "infr_sha": BUILD_SHA,
        "device": opts.dev,
        "reps": opts.reps,
        "rounds": ROUNDS,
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
            None => run_cell(|tool| match tool {
                Tool::Infr => mb.standard_infr(cell, &mut run.prov),
                Tool::Llama => mb.standard_llama(cell, &mut run.prov),
            }),
        };
        let row = CellRow {
            model: run.name.clone(),
            quant: run.quant.clone(),
            shape: cell.label(),
            load,
            infr,
            llama,
        };
        emit(opts.json, &row.table_row());
        run.rows.push(row);
    }
    run
}

/// `infr compare --standard <models...>`: plan 40's set on every model, both tools alternating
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
    let cells = standard_cells(opts.depths, opts.gen, &turns);

    emit(
        opts.json,
        &format!(
            "infr {BUILD_SHA}, device {}, -r {} after each tool's warm-up, {ROUNDS} rounds per \
             cell in ABBA order, llama-bench {}. llama-bench does not report its build type.\n",
            opts.dev, opts.reps, opts.llama_bench
        ),
    );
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
        emit(
            false,
            "\nPer-rep spread and the load at each cell's start:\n",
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
mod tests {
    use super::*;

    fn ran(rounds: &[&[f64]]) -> Side {
        Side::Ran(rounds.iter().map(|r| r.to_vec()).collect())
    }

    #[test]
    fn a_cell_runs_infr_llama_llama_infr() {
        let mut order = Vec::new();
        let (infr, llama) = run_cell(|tool| {
            order.push(tool);
            Ok(vec![order.len() as f64])
        });
        assert_eq!(order, [Tool::Infr, Tool::Llama, Tool::Llama, Tool::Infr]);
        // infr ran 1st and 4th, llama.cpp 2nd and 3rd.
        assert_eq!(infr, ran(&[&[1.0], &[4.0]]));
        assert_eq!(llama, ran(&[&[2.0], &[3.0]]));
    }

    #[test]
    fn a_failing_tool_is_recorded_and_the_other_still_runs() {
        let mut calls = Vec::new();
        let (infr, llama) = run_cell(|tool| {
            calls.push(tool);
            match tool {
                Tool::Infr => Err(Failure::Memory),
                Tool::Llama => Ok(vec![10.0, 20.0]),
            }
        });
        assert_eq!(infr, Side::NotRun("not run: memory".into()));
        assert_eq!(llama, ran(&[&[10.0, 20.0], &[10.0, 20.0]]));
        // infr is not retried after its first failure.
        assert_eq!(calls, [Tool::Infr, Tool::Llama, Tool::Llama]);
    }

    #[test]
    fn a_failure_in_the_second_round_keeps_the_first_and_says_so() {
        let mut infr_runs = 0;
        let (infr, llama) = run_cell(|tool| match tool {
            Tool::Llama => Ok(vec![50.0]),
            Tool::Infr => {
                infr_runs += 1;
                if infr_runs == 1 {
                    Ok(vec![100.0, 102.0])
                } else {
                    Err(Failure::Memory)
                }
            }
        });
        assert_eq!(
            infr,
            Side::Partial(vec![vec![100.0, 102.0]], "memory".into())
        );
        assert_eq!(llama, ran(&[&[50.0], &[50.0]]));
        let row = CellRow {
            model: "m".into(),
            quant: "q".into(),
            shape: "pp512@d0".into(),
            load: None,
            infr,
            llama,
        };
        // The figure from the round that ran is shown, labelled, and no ratio is drawn from half
        // the rounds.
        assert_eq!(
            row.table_row(),
            "| m | q | pp512@d0 | 101 (partial: memory) | 50.0 | - |"
        );
        assert_eq!(row.to_json()["infr"]["status"], "partial");
        assert_eq!(row.to_json()["infr"]["failure"], "memory");
        assert_eq!(row.to_json()["ratio"], Value::Null);
    }

    #[test]
    fn a_partial_figure_names_its_cause_without_repeating_not_run() {
        let rounds = vec![vec![100.0, 102.0]];
        assert_eq!(
            Side::Partial(rounds.clone(), Failure::Memory.cause()).text(),
            "101 (partial: memory)"
        );
        assert_eq!(
            Side::Partial(rounds, Failure::Error("boom | bang".into()).cause()).text(),
            "101 (partial: error: boom / bang)"
        );
    }

    #[test]
    fn the_figure_is_the_mean_of_every_rep_and_keeps_full_precision() {
        let side = ran(&[&[100.0, 101.0, 102.0], &[103.0, 104.0, 105.5]]);
        assert_eq!(side.avg(), Some(615.5 / 6.0));
        assert_eq!(side.text(), "103");
        assert_eq!(side.spread(), "100-106");
        assert_eq!(side.to_json()["avg"], json!(615.5 / 6.0));
        assert_eq!(ran(&[&[12.34]]).text(), "12.3");
    }

    /// The error `infr bench` exits with when no KV cache fits, in the format of
    /// `crates/infr-llama/src/seam/model/ctx_fit.rs` ("this model cannot be served on this
    /// device"): the phrase is on the first line of a message that runs on for lines.
    fn no_kv_fits_stderr() -> String {
        let lines = [
            "\u{1b}[2m2026-12-14T07:41:51Z\u{1b}[0m \u{1b}[33m WARN\u{1b}[0m ctx clamp (measured): 16912 -> 2048 tokens",
            "Error: this model cannot be served on this device: no usable KV cache fits.",
            "  requested context   : 16912 tokens",
            "  fits at F16/F16 KV : 0 tokens",
            "  KV cache needed     : 1.88 GiB at 16912 tokens in F16/F16 KV",
            "  free after weights  : 0.57 GiB (1.50 GiB allocatable, heap - 0.00 GiB resident weights - 0.60 GiB upload staging beyond the reserve - 0.25 GiB held for the driver's own later allocations)",
            "Try a smaller window (--ctx N / INFR_CTX=N), an explicit q8_0 cache (INFR_KV_TYPE_K=q8_0 INFR_KV_TYPE_V=q8_0), the CPU backend (INFR_DEV=cpu), or a smaller quant of the model. The cache could not be spilled to system RAM here: kv.overflow (INFR_KV_OVERFLOW) is on by default, so it was turned off, or this device cannot spill (unified memory, or no VK_EXT_memory_budget).",
        ];
        lines.join("\n")
    }

    #[test]
    fn failures_are_classified_from_the_whole_of_what_the_tools_say() {
        let stderr = no_kv_fits_stderr();
        assert_eq!(classify_infr(&stderr), Failure::Memory);
        // `ModelBench::infr_json` keeps the last `BENCH_STDERR_LINES` lines, which no longer hold
        // the phrase: classifying that tail is what reported this as an error.
        let tail: Vec<&str> = stderr
            .lines()
            .rev()
            .take(crate::compare::BENCH_STDERR_LINES)
            .collect();
        assert!(
            !tail.join("\n").contains("no usable KV cache fits"),
            "the fixture must be longer than the tail the other path keeps"
        );
        // The clamp refusal, as `deep-err-infr-*` captured it.
        assert_eq!(
            classify_infr("WARN ctx clamp (measured): 16912 -> 2048 tokens\nError: prompt 16385 + gen 0 exceeds the session KV capacity 2048\n"),
            Failure::Memory
        );
        assert_eq!(
            classify_infr("WARN x\nError: unknown arch\n"),
            Failure::Error("Error: unknown arch".into())
        );
        let llama = "ggml_vulkan: Device memory allocation of size 1072693248 failed.\n\
                     ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n\
                     llama_init_from_model: failed to initialize the context: failed to allocate buffer for kv cache\n\
                     llama_bench: error: failed to create context with model 'x.gguf'\n";
        assert_eq!(classify_llama(llama), Failure::Memory);
        assert_eq!(
            classify_llama("llama_bench: error: invalid parameter\n"),
            Failure::Error("llama_bench: error: invalid parameter".into())
        );
        assert_eq!(classify_llama(""), Failure::Error("no output".into()));
        assert_eq!(
            Failure::Error("a | b".into()).reason(),
            "error: a / b",
            "a table cell holds no pipe"
        );
    }

    const INFR_JSON: &str = r#"[{"avg_ts": 1356.56, "reps_ts": [1353.29, 1356.00, 1360.38], "workload": "llama-bench", "ubatch": 512, "ubatch_pinned": false, "kv_k": "f16", "kv_v": "f16", "submit_cap": 21}]"#;

    /// `llama-bench -o json` rows: the field names its `json_printer` writes, with a distractor
    /// row beside the one asked for.
    const LLAMA_JSON: &str = r#"[
{"build_commit": "d8c5a344f", "build_number": 7500, "cpu_info": "cpu", "gpu_info": "NVIDIA GeForce MX550", "backends": "Vulkan", "model_filename": "m.gguf", "model_type": "qwen3 0.6B Q4_K - Medium", "model_size": 396705792, "model_n_params": 596049920, "n_batch": 2048, "n_ubatch": 512, "n_threads": 8, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 999, "flash_attn": -1, "n_prompt": 512, "n_gen": 0, "n_depth": 0, "test_time": "2026-12-15T00:00:00Z", "avg_ns": 1, "stddev_ns": 1, "avg_ts": 9999.0, "stddev_ts": 1.0, "samples_ts": [9999.0, 9999.0, 9999.0]},
{"build_commit": "d8c5a344f", "build_number": 7500, "cpu_info": "cpu", "gpu_info": "NVIDIA GeForce MX550", "backends": "Vulkan", "model_filename": "m.gguf", "model_type": "qwen3 0.6B Q4_K - Medium", "model_size": 396705792, "model_n_params": 596049920, "n_batch": 2048, "n_ubatch": 512, "n_threads": 8, "type_k": "f16", "type_v": "f16", "n_gpu_layers": 999, "flash_attn": -1, "n_prompt": 2048, "n_gen": 256, "n_depth": 16384, "test_time": "2026-12-15T00:00:00Z", "avg_ns": 1, "stddev_ns": 1, "avg_ts": 1229.374319, "stddev_ts": 15.2, "samples_ts": [1251.58, 1220.87, 1215.68]}
]"#;

    #[test]
    fn an_infr_bench_row_gives_its_reps_and_placement() {
        let (reps, row) = parse_infr_output(true, INFR_JSON.as_bytes(), "").unwrap();
        assert_eq!(reps, [1353.29, 1356.00, 1360.38]);
        assert_eq!(row["ubatch"], 512);
        assert_eq!(row["kv_k"], "f16");
        assert_eq!(
            parse_infr_output(false, b"", &no_kv_fits_stderr()).unwrap_err(),
            Failure::Memory,
            "a failed child is classified from its whole stderr"
        );
        assert!(matches!(
            parse_infr_output(true, b"not json", ""),
            Err(Failure::Error(_))
        ));
        assert!(matches!(
            parse_infr_output(true, br#"[{"avg_ts": 1.0}]"#, ""),
            Err(Failure::Error(_))
        ));
    }

    #[test]
    fn a_llama_bench_row_is_picked_by_its_shape_and_gives_its_samples() {
        let cell = Cell::pg(2048, 256, 16384);
        let (reps, row) = parse_llama_output(&cell, LLAMA_JSON.as_bytes(), "").unwrap();
        assert_eq!(reps, [1251.58, 1220.87, 1215.68]);
        assert_eq!(row["build_commit"], "d8c5a344f");
        assert_eq!(row["n_ubatch"], 512);
        // A shape the run printed no row for.
        assert!(matches!(
            parse_llama_output(&Cell::tg(128, 0), LLAMA_JSON.as_bytes(), ""),
            Err(Failure::Error(_))
        ));
        // No JSON at all: the cause is on stderr.
        assert_eq!(
            parse_llama_output(
                &cell,
                b"",
                "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n"
            )
            .unwrap_err(),
            Failure::Memory
        );
    }

    fn row(infr: Side, llama: Side) -> CellRow {
        CellRow {
            model: "Qwen3-0.6B".into(),
            quant: "Q4_K_M".into(),
            shape: "pp512@d0".into(),
            load: Some(0.5),
            infr,
            llama,
        }
    }

    #[test]
    fn a_table_row_has_the_plan_s_six_columns() {
        let r = row(ran(&[&[2764.0]]), ran(&[&[2649.0]]));
        assert_eq!(
            r.table_row(),
            "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 2764 | 2649 | 1.043 |"
        );
        assert_eq!(
            TABLE_HEADER.lines().next().unwrap().matches('|').count(),
            7,
            "six columns"
        );
        assert_eq!(
            r.detail_row(),
            "| Qwen3-0.6B | pp512@d0 | 2764-2764 | 2649-2649 | 0.50 |"
        );
    }

    #[test]
    fn a_cell_that_did_not_run_stays_in_the_table() {
        let none = || Side::NotRun("not run: context".into());
        assert_eq!(
            row(none(), none()).table_row(),
            "| Qwen3-0.6B | Q4_K_M | pp512@d0 | not run: context | not run: context | - |"
        );
        // One tool's figure is kept, the ratio is not invented.
        let r = row(ran(&[&[50.0]]), Side::NotRun("not run: memory".into()));
        assert_eq!(
            r.table_row(),
            "| Qwen3-0.6B | Q4_K_M | pp512@d0 | 50.0 | not run: memory | - |"
        );
        assert_eq!(r.to_json()["ratio"], Value::Null);
        assert_eq!(r.to_json()["llama_cpp"]["status"], "not run: memory");
    }

    fn opts<'a>(turns: &'a [String], depths: &'a [usize]) -> StandardOpts<'a> {
        StandardOpts {
            depths,
            gen: 256,
            turns,
            dev: "Vulkan0",
            ngl: 99,
            threads: 0,
            reps: 1,
            ubatch: 0,
            llama_bench: "llama-bench",
            json: true,
        }
    }

    /// A model that does not resolve, one whose file is missing and one that is no GGUF each
    /// stay in the result as an entry with a status, in the table and in the JSON, never as an
    /// error that ends the run.
    #[test]
    fn a_model_that_cannot_run_is_an_entry_not_a_missing_one() {
        let dir = std::env::temp_dir().join(format!("infr-compare-models-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let junk = dir.join("junk-Q4_K_M.gguf");
        std::fs::write(&junk, b"not a gguf").unwrap();
        let missing = dir.join("missing-Q4_K_M.gguf");
        let (turns, depths) = (vec!["2048,256".to_string()], vec![16384usize]);
        let o = opts(&turns, &depths);
        let cfg = Arc::new(Config::default());
        let cells = standard_cells(&depths, 256, &[(2048, 256)]);

        // `ModelBench::new` fails only when a pull does; the status it makes is what is tested.
        let bad = ModelRun::unresolved(
            "org/rep|o:Q4",
            &anyhow::anyhow!("pull failed\nHTTP 404 | not found"),
        );
        let unreadable = run_model(junk.to_str().unwrap(), &o, &cells, &cfg, &[]);
        let gone = run_model(missing.to_str().unwrap(), &o, &cells, &cfg, &[]);
        std::fs::remove_dir_all(&dir).ok();

        let bad_status = bad
            .status
            .clone()
            .expect("a model that does not resolve has a status");
        assert_eq!(bad_status, "error: pull failed/HTTP 404 / not found");
        assert_eq!(bad.name, "org/rep/o:Q4");
        let row = bad.status_row().unwrap();
        assert_eq!(
            row.matches('|').count(),
            7,
            "six cells, whatever the error says: {row}"
        );
        assert!(
            row.contains(&format!("| {bad_status} | {bad_status} |")),
            "{row}"
        );

        for run in [&unreadable, &gone] {
            let status = run
                .status
                .as_deref()
                .expect("a model with no readable GGUF has a status");
            assert!(status.starts_with("not run: context unknown ("), "{status}");
            assert!(!status.contains('\n') && !status.contains('|'), "{status}");
            assert_eq!(run.quant, "Q4_K_M");
            assert!(run.rows.is_empty());
        }
        assert_eq!(unreadable.name, "junk");

        let json = standard_json(&o, &[bad, unreadable, gone]);
        let models = json["models"].as_array().unwrap();
        assert_eq!(models.len(), 3, "every model is in the object");
        assert_eq!(models[0]["status"], bad_status.as_str());
        assert!(models[1]["status"]
            .as_str()
            .unwrap()
            .starts_with("not run: context unknown"));
        assert_eq!(models[1]["cells"], json!([]));
        assert!(models[1]["n_ctx_train"].is_null());
    }

    #[test]
    fn a_model_that_did_run_has_status_ok_and_a_footer() {
        let run = ModelRun {
            name: "Qwen3-0.6B".into(),
            quant: "Q4_K_M".into(),
            n_ctx_train: Some(40960),
            prov: Provenance::default(),
            rows: vec![row(ran(&[&[1.0]]), ran(&[&[1.0]]))],
            status: None,
        };
        assert_eq!(run.to_json()["status"], "ok");
        assert_eq!(run.to_json()["cells"].as_array().unwrap().len(), 1);
        assert!(run.status_row().is_none());
        assert!(
            run.footer().contains("trained context 40960"),
            "{}",
            run.footer()
        );
    }

    /// Scripts standing in for the two tools, so the spawn, the parse and the row match run end to
    /// end. Unix only: a script is how a stub prints exact bytes without another binary, and the
    /// parsing they reach is covered on every platform by the tests above.
    #[cfg(unix)]
    mod stubs {
        use super::super::super::tests::bench_harness;
        use super::*;
        use std::os::unix::fs::PermissionsExt;
        use std::path::PathBuf;

        /// A directory with one executable `name` that runs `body` under `sh`.
        struct Stub {
            dir: PathBuf,
            exe: PathBuf,
        }

        impl Stub {
            fn new(body: &str) -> Self {
                static NEXT: std::sync::atomic::AtomicUsize =
                    std::sync::atomic::AtomicUsize::new(0);
                let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let dir = std::env::temp_dir()
                    .join(format!("infr-compare-stub-{}-{seq}", std::process::id()));
                std::fs::create_dir_all(&dir).unwrap();
                let exe = dir.join("stub");
                std::fs::write(&exe, format!("#!/bin/sh\n{body}\n")).unwrap();
                std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).unwrap();
                // Another test's `fork` can hold this file open for writing for a moment, which
                // makes its first `exec` fail with ETXTBSY: spend that here.
                for _ in 0..100 {
                    match std::process::Command::new(&exe).output() {
                        Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy => {
                            std::thread::sleep(std::time::Duration::from_millis(20))
                        }
                        _ => break,
                    }
                }
                Self { dir, exe }
            }

            /// A stub that prints `stdout` and exits 0.
            fn printing(stdout: &str) -> Self {
                Self::new(&format!("cat <<'EOF'\n{stdout}\nEOF"))
            }

            /// A stub that prints `stderr` and exits 1.
            fn failing(stderr: &str) -> Self {
                Self::new(&format!("cat >&2 <<'EOF'\n{stderr}\nEOF\nexit 1"))
            }
        }

        impl Drop for Stub {
            fn drop(&mut self) {
                std::fs::remove_dir_all(&self.dir).ok();
            }
        }

        #[test]
        fn a_stub_infr_gives_reps_and_placement() {
            let stub = Stub::printing(INFR_JSON);
            let mb = bench_harness(stub.exe.clone(), Vec::new());
            let mut prov = Provenance::default();
            let reps = mb.standard_infr(&Cell::pp(512, 0), &mut prov).unwrap();
            assert_eq!(reps, [1353.29, 1356.00, 1360.38]);
            let infr = prov.infr.unwrap();
            assert_eq!(infr["ubatch"], 512);
            assert_eq!(infr["kv_v"], "f16");
        }

        /// The real out-of-memory text, many lines with the phrase on the first, through the
        /// child's whole stderr: the path `infr_json` cut to its tail.
        #[test]
        fn a_stub_infr_that_cannot_fit_the_kv_is_memory() {
            let stub = Stub::failing(&no_kv_fits_stderr());
            let mb = bench_harness(stub.exe.clone(), Vec::new());
            let err = mb
                .standard_infr(&Cell::pp(4096, 16384), &mut Provenance::default())
                .unwrap_err();
            assert_eq!(err, Failure::Memory);
        }

        #[test]
        fn a_stub_llama_bench_gives_the_matching_row_and_its_build() {
            let stub = Stub::printing(LLAMA_JSON);
            let mut mb = bench_harness("infr".into(), Vec::new());
            mb.llama_bench = stub.exe.to_string_lossy().into_owned();
            let mut prov = Provenance::default();
            let reps = mb
                .standard_llama(&Cell::pg(2048, 256, 16384), &mut prov)
                .unwrap();
            assert_eq!(reps, [1251.58, 1220.87, 1215.68]);
            let llama = prov.llama.unwrap();
            assert_eq!(llama["build_commit"], "d8c5a344f");
            assert_eq!(llama["build_number"], 7500);
            assert_eq!(llama["ubatch"], 512);
            assert_eq!(llama["type_k"], "f16");
        }

        #[test]
        fn a_stub_llama_bench_that_runs_out_of_memory_is_memory() {
            let stub = Stub::failing(
                "ggml_vulkan: vk::Device::allocateMemory: ErrorOutOfDeviceMemory\n\
                 llama_bench: error: failed to create context with model 'x.gguf'",
            );
            let mut mb = bench_harness("infr".into(), Vec::new());
            mb.llama_bench = stub.exe.to_string_lossy().into_owned();
            let err = mb
                .standard_llama(&Cell::pp(512, 0), &mut Provenance::default())
                .unwrap_err();
            assert_eq!(err, Failure::Memory);
        }
    }
}
