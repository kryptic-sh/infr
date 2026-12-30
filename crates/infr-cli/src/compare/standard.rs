//! `infr compare --standard`: the standard benchmark set, run on both tools in ABBA order,
//! formatted as the device-page Markdown table + `### Runs` provenance + per-cell detail table,
//! or with `--format json` as one JSON object under `run`.

use super::cells::{ABBA, Cell, Tool, parse_turn, standard_cells};
use super::record::{CompareMode, ModelSummary, RunInfo, RunProbe};
use super::reps::{Rep, Run, depth_note, measure, rule_note};
use super::restore::restore_ms;
use super::runner::{
    BenchRunner, CellRow, Failure, Provenance, Side, classify_infr, classify_llama, infr_placement,
    llama_placement, sanitize,
};
use super::stop::Stop;
use super::writer::{CompareWriter, format_device_row};
use super::{
    BUILD_SHA, CRATE_VERSION, CompareOpts, ModelBench, global_flag_args, llama_kv_flags,
    reads_restore,
};
use crate::cli::CompareFormat;
use infr_core::config::{Config, ConfigOverrides};
pub(in crate::compare) use models::{open_model, run_models};
use serde_json::{Value, json};
use std::path::Path;
use std::sync::Arc;

mod models;
mod progress;

/// How many times each tool runs a cell, in [`ABBA`] order.
pub(super) const ROUNDS: usize = 2;

const DETAIL_HEADER: &str = "| Model | Shape | infr reps (min-max) | llama.cpp reps (min-max) | \
                             infr first rep | llama.cpp first rep | infr rep pause ms | \
                             llama.cpp restore ms | 1-min load |\n\
                             | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |";

/// A finished `infr bench --json` child of `cell` run with `-r n`: its reps and its row, or why
/// there is no figure.
/// `stderr` is the whole of it, not a tail: the phrase that says the KV did not fit can sit lines
/// above the end.
pub fn parse_infr_output(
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
    let reps = super::reps::infr_reps(cell, &row, n)
        .map_err(|e| Failure::Error(format!("infr bench: {e}")))?;
    Ok((reps, row))
}

/// A finished `llama-bench -o json` child run with `-r n`: the samples and the row of `cell`, or
/// why there is no figure. `-pg` adds rows, so the row is picked by its `(n_prompt, n_gen)`.
pub fn parse_llama_output(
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
    let reps =
        super::reps::llama_reps(row, n).map_err(|e| Failure::Error(format!("llama-bench: {e}")))?;
    Ok((reps, row.clone()))
}

/// [`ABBA`] with llama.cpp first: at depth infr's reps pause as long as llama-bench's restore
/// took, which its run shows.
pub(super) const BAAB: [Tool; 4] = [Tool::Llama, Tool::Infr, Tool::Infr, Tool::Llama];

impl ModelBench {
    /// The order of `cell`'s rounds: llama.cpp first where its restore is matched.
    pub(crate) fn round_order(&self, cell: &Cell) -> [Tool; 4] {
        if self.matches_restore(cell) {
            BAAB
        } else {
            ABBA
        }
    }

    /// One `infr bench` run of `cell` with `-r n`: its reps and parsed row.
    pub(crate) fn standard_infr_row(
        &self,
        cell: &Cell,
        n: usize,
        pause_ms: Option<f64>,
    ) -> Result<(Vec<Rep>, Value), Failure> {
        let args = self.infr_cell_args(cell, pause_ms);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let out = self
            .bench_command(n, &args)
            .output()
            .map_err(|e| Failure::Error(format!("running infr bench: {e}")))?;
        let stderr = String::from_utf8_lossy(&out.stderr);
        parse_infr_output(cell, n, out.status.success(), &out.stdout, &stderr)
    }

    /// One `llama-bench` run of `cell` with `-r n`: samples, parsed row, and restore duration.
    pub(crate) fn standard_llama_row(
        &self,
        cell: &Cell,
        n: usize,
    ) -> Result<(Vec<Rep>, Value, Option<f64>), Failure> {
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
        let pause_ms = restore_ms(&lines, &super::reps::rep_secs(&reps));
        Ok((reps, row, pause_ms))
    }

    /// Wrapper used by existing unit tests: runs `standard_infr_row` and records provenance.
    #[cfg(all(test, unix))]
    pub(super) fn standard_infr(
        &self,
        cell: &Cell,
        n: usize,
        pause_ms: Option<f64>,
        prov: &mut Provenance,
    ) -> Result<Vec<Rep>, Failure> {
        let (reps, row) = self.standard_infr_row(cell, n, pause_ms)?;
        prov.infr.get_or_insert_with(|| infr_placement(&row));
        Ok(reps)
    }

    /// Wrapper used by existing unit tests: runs `standard_llama_row` and records provenance.
    #[cfg(all(test, unix))]
    pub(super) fn standard_llama(
        &self,
        cell: &Cell,
        n: usize,
        prov: &mut Provenance,
    ) -> Result<(Vec<Rep>, Option<f64>), Failure> {
        let (reps, row, pause_ms) = self.standard_llama_row(cell, n)?;
        prov.llama.get_or_insert_with(|| llama_placement(&row));
        Ok((reps, pause_ms))
    }
}

/// Run one cell on both tools in the order `order`. `run` measures one tool once and returns that
/// run. A tool that fails is not run again for this cell, and keeps the rounds it took;
/// the other tool still runs.
pub fn run_cell(
    order: [Tool; 4],
    mut run: impl FnMut(Tool) -> Result<Run, Failure>,
) -> (Side, Side) {
    let mut infr_rounds = Vec::new();
    let mut infr_failed: Option<Failure> = None;
    let mut llama_rounds = Vec::new();
    let mut llama_failed: Option<Failure> = None;
    for tool in order {
        let (rounds, failed) = match tool {
            Tool::Infr => (&mut infr_rounds, &mut infr_failed),
            Tool::Llama => (&mut llama_rounds, &mut llama_failed),
        };
        if failed.is_none() {
            match run(tool) {
                Ok(r) => rounds.push(r),
                Err(f) => *failed = Some(f),
            }
        }
    }
    let finish = |rounds: Vec<Run>, failed: Option<Failure>| match (rounds.is_empty(), failed) {
        (_, None) => Side::Ran(rounds),
        (true, Some(f)) => Side::NotRun(f.reason()),
        (false, Some(f)) => Side::Partial(rounds, f.cause()),
    };
    (
        finish(infr_rounds, infr_failed),
        finish(llama_rounds, llama_failed),
    )
}

/// One tool's run of `cell` for [`run_cell`], `pause_ms` holding llama-bench's restore as its
/// last run showed it.
pub(super) fn standard_run(
    runner: &dyn BenchRunner,
    cell: &Cell,
    reps: usize,
    tool: Tool,
    pause_ms: &mut Option<f64>,
    prov: &mut Provenance,
    run_info: &mut RunInfo,
) -> Result<Run, Failure> {
    match tool {
        Tool::Infr => {
            let pause = *pause_ms;
            measure("infr", cell, reps, runner.stop(), |n| {
                let (reps, row) = runner.run_infr(cell, n, pause)?;
                run_info.observe_infr_row(&row);
                prov.infr.get_or_insert_with(|| infr_placement(&row));
                Ok::<_, Failure>(reps)
            })
            .map(|run| run.with_pause(pause))
        }
        Tool::Llama => {
            let mut restored = None;
            let run = measure("llama-bench", cell, reps, runner.stop(), |n| {
                let (reps, row, ms) = runner.run_llama(cell, n)?;
                run_info.observe_llama_row(&row);
                prov.llama.get_or_insert_with(|| llama_placement(&row));
                restored = ms;
                Ok::<_, Failure>(reps)
            })?;
            *pause_ms = restored;
            Ok(run.with_pause(restored))
        }
    }
}

/// The flags `--standard` takes beyond a model list.
pub struct StandardOpts<'a> {
    pub common: CompareOpts<'a>,
    pub depths: &'a [usize],
    pub gen_tokens: usize,
    pub turns: &'a [String],
    /// Where `--json-out` keeps the JSON object while the run goes on.
    pub json_out: Option<&'a Path>,
}

/// Everything one model's run leaves for `### Runs`, the detail table, and JSON.
pub(super) struct ModelRun {
    pub(super) name: String,
    pub(super) quant: String,
    pub(super) n_ctx_train: Option<usize>,
    pub(super) prov: Provenance,
    pub(super) rows: Vec<CellRow>,
    /// Why no cell of this model ran, when none did: the model did not resolve, is not
    /// supported, or its trained context could not be read. Already fit for a table cell.
    pub(super) status: Option<String>,
}

impl ModelRun {
    /// A model none of whose cells ran, for the reason `status` says.
    pub(super) fn failed(
        name: String,
        quant: String,
        n_ctx_train: Option<usize>,
        status: String,
    ) -> Self {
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
    pub(super) fn unresolved(model: &str, error: &anyhow::Error) -> Self {
        let why = Failure::Error(format!("{error:#}")).reason();
        Self::failed(sanitize(model), "-".to_string(), None, why)
    }

    /// The table row of a model that did not run, in the place of its cells.
    pub(super) fn status_row(&self) -> Option<String> {
        let why = self.status.as_ref()?;
        Some(format_device_row(
            &self.name,
            &self.quant,
            "-",
            why,
            why,
            "-",
        ))
    }

    pub(super) fn to_json(&self) -> Value {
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

    fn summary(&self) -> ModelSummary {
        let rep_pauses_ms = self
            .rows
            .iter()
            .filter(|r| r.matched)
            .map(|r| {
                let pause = r
                    .llama
                    .rounds()
                    .first()
                    .and_then(Run::pause_ms)
                    .or_else(|| r.infr.rounds().first().and_then(Run::pause_ms));
                (r.shape.clone(), pause)
            })
            .collect();
        let cell_loads = self.rows.iter().filter_map(|r| r.load).collect();
        ModelSummary {
            model: self.name.clone(),
            quant: self.quant.clone(),
            n_ctx_train: self.n_ctx_train,
            infr: self.prov.infr.clone(),
            llama_cpp: self.prov.llama.clone(),
            rep_pauses_ms,
            cell_loads,
        }
    }
}

/// The line for cells at depth where `runs` hold a row at depth.
pub(super) fn note_at_depth(runs: &[ModelRun], opts: &CompareOpts) -> Option<&'static str> {
    runs.iter()
        .flat_map(|r| &r.rows)
        .any(|r| r.at_depth)
        .then(|| depth_note(reads_restore(opts.dev, opts.ngl)))
}

/// The whole run as one JSON object: `run` provenance plus every model, including those that did
/// not run.
pub(super) fn standard_json(run_info: &RunInfo, runs: &[ModelRun]) -> Value {
    json!({
        "run": run_info.to_json(),
        "models": runs.iter().map(ModelRun::to_json).collect::<Vec<_>>(),
    })
}

/// Emit the `### Runs` provenance list, notes, detail table, and any failed-model status lines
/// after the summary table rows in Markdown format.
pub(super) fn report_md(
    writer: &mut CompareWriter,
    run_info: &RunInfo,
    runs: &[ModelRun],
    depth_note: Option<&'static str>,
) {
    if writer.format() != CompareFormat::Md {
        return;
    }
    let summaries: Vec<ModelSummary> = runs.iter().map(ModelRun::summary).collect();
    writer.md_lines(&run_info.render_md_runs(&summaries));
    if let Some(note) = depth_note {
        writer.md_line(&format!("\n{note}"));
    }
    writer.md_line(&format!("\n{}", rule_note()));
    writer.md_line("\nPer-rep spread, each run's first rep and the load at each cell's start:\n");
    writer.md_line(DETAIL_HEADER);
    for row in runs.iter().flat_map(|r| &r.rows) {
        writer.md_line(&row.detail_row());
    }
    let failed: Vec<String> = runs
        .iter()
        .filter_map(|r| {
            r.status
                .as_ref()
                .map(|why| format!("- {} {}: {why}", r.name, r.quant))
        })
        .collect();
    if !failed.is_empty() {
        writer.md_line("\nModel statuses:\n");
        writer.md_lines(&failed);
    }
}

/// Arm-order description for `--standard`'s `RunInfo`.
pub(super) fn standard_arm_order(dev: &str, ngl: usize) -> String {
    if reads_restore(dev, ngl) {
        "ABBA (llama.cpp first at depth)".to_string()
    } else {
        "ABBA".to_string()
    }
}

/// Build the initial [`RunInfo`] for `--standard`.
pub(super) fn start_standard_run_info(opts: &CompareOpts, probe: RunProbe) -> RunInfo {
    RunInfo::start(
        CompareMode::Standard,
        BUILD_SHA,
        CRATE_VERSION,
        opts.dev,
        opts.ngl,
        opts.reps,
        ROUNDS,
        standard_arm_order(opts.dev, opts.ngl),
        opts.ubatch,
        opts.threads,
        opts.llama_bench,
        opts.llama_build_type,
        probe,
    )
}

/// `infr compare --standard <models...>`: the standard set on every model, both tools alternating
/// in ABBA order, streamed in the device-page Markdown layout (or emitted as JSON with `--format
/// json`), and optionally written to `--out-dir`. A signal ends it early ([`super::stop`]).
pub fn cmd_compare_standard(
    models: &[String],
    opts: &StandardOpts,
    cfg: &Arc<Config>,
    overrides: &ConfigOverrides,
) -> anyhow::Result<()> {
    let turns = opts
        .turns
        .iter()
        .map(|t| parse_turn(t))
        .collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!opts.depths.is_empty(), "--ctx needs at least one depth");
    anyhow::ensure!(opts.common.reps > 0, "-r needs at least one repetition");
    llama_kv_flags(cfg)?;

    let globals = global_flag_args(overrides);
    let probe = RunProbe::collect(
        opts.common.dev,
        opts.common.ngl,
        opts.common.llama_bench,
        opts.common.host_label,
        cfg,
        overrides,
        &globals,
    );
    let mut run_info = start_standard_run_info(&opts.common, probe);
    let writer = CompareWriter::new(opts.common.format, opts.common.out_dir, &run_info.start_utc)?;

    let cells = standard_cells(opts.depths, opts.gen_tokens, &turns);
    run_models(
        models,
        opts,
        &cells,
        &Stop::latch(),
        &mut run_info,
        writer,
        |model| open_model(model, opts, cfg, &globals),
    )
}

#[cfg(test)]
#[path = "standard_tests.rs"]
pub(super) mod tests;

#[cfg(all(test, unix))]
#[path = "standard_stop_tests.rs"]
pub(super) mod stop_tests;
