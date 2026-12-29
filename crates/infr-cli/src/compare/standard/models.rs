//! The run of `--standard` over its models: each opened as the run comes to it and its cells
//! filled in, one by one.

use super::progress::JsonOut;
use super::{
    CellRow, ModelRun, Provenance, StandardOpts, note_at_depth, report_md, run_cell, sanitize,
    standard_json, standard_run,
};
use crate::compare::cells::{Cell, refusal};
use crate::compare::record::RunInfo;
use crate::compare::runner::{BenchRunner, STOPPED};
use crate::compare::stop::Stop;
use crate::compare::writer::{CompareWriter, DEVICE_TABLE_HEADER};
use crate::compare::{ModelBench, model_name_quant};
use infr_core::config::Config;
use std::sync::Arc;

/// Resolve `model` and read its trained context. A failure of the model itself (it does not
/// resolve, it is not supported, its context cannot be read) is returned as a [`ModelRun`] with
/// a status, never as an error: the models before and after it still report.
pub(in crate::compare) fn open_model(
    model: &str,
    opts: &StandardOpts,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> Result<(ModelBench, ModelRun), Box<ModelRun>> {
    let mb = match ModelBench::new(
        model,
        opts.common.dev,
        opts.common.ngl,
        opts.common.threads,
        opts.common.reps,
        opts.common.ubatch,
        opts.common.llama_bench,
        cfg.clone(),
        globals,
    ) {
        Ok(mb) => mb,
        Err(e) => return Err(Box::new(ModelRun::unresolved(model, &e))),
    };
    let (name, quant) = model_name_quant(model, &mb.gguf_path);
    if mb.is_dg {
        let why = "not run: unsupported".to_string();
        return Err(Box::new(ModelRun::failed(name, quant, None, why)));
    }
    let n_ctx_train = match infr_llama::trained_context(&mb.gguf_path) {
        Ok(n) => n,
        Err(e) => {
            let why = format!("not run: context unknown ({})", sanitize(&format!("{e:#}")));
            return Err(Box::new(ModelRun::failed(name, quant, None, why)));
        }
    };
    let run = ModelRun {
        name,
        quant,
        n_ctx_train: Some(n_ctx_train),
        prov: Provenance::default(),
        rows: Vec::new(),
        status: None,
    };
    Ok((mb, run))
}

/// The row of `cell` of an opened model: refused, left out by a stop, or measured.
fn run_row(
    runner: &dyn BenchRunner,
    run: &mut ModelRun,
    cell: &Cell,
    reps: usize,
    run_info: &mut RunInfo,
) -> CellRow {
    // `open_model` gives every model it opens its trained context.
    if let Some(why) = run.n_ctx_train.and_then(|n| refusal(cell, n)) {
        return CellRow::without_figures(run, cell, run_info.read_load(), why);
    }
    if runner.stop().requested() {
        return CellRow::without_figures(run, cell, None, STOPPED);
    }
    let load = run_info.read_load();
    let order = runner.round_order(cell);
    let mut pause_ms = None;
    let (infr, llama) = run_cell(order, |tool| {
        standard_run(
            runner,
            cell,
            reps,
            tool,
            &mut pause_ms,
            &mut run.prov,
            run_info,
        )
    });
    CellRow::new(
        &run.name,
        &run.quant,
        cell,
        runner.matches_restore(cell),
        load,
        infr,
        llama,
    )
}

/// Every cell of `cells` on every model, `open` resolving each as the run comes to it. The file
/// of `--json-out` is written before the first and after every cell. A `stop` leaves the rest
/// unmeasured, and every entry of the plan is still reported.
pub(in crate::compare) fn run_models<R: BenchRunner>(
    models: &[String],
    opts: &StandardOpts,
    cells: &[Cell],
    stop: &Stop,
    run_info: &mut RunInfo,
    mut writer: CompareWriter,
    mut open: impl FnMut(&str) -> Result<(R, ModelRun), Box<ModelRun>>,
) -> anyhow::Result<()> {
    let mut runs: Vec<ModelRun> = models.iter().map(|m| ModelRun::planned(m, cells)).collect();
    let mut file = opts
        .json_out
        .map(|path| JsonOut::create(path, &standard_json(run_info, &runs)))
        .transpose()?;
    let mut save = |run_info: &RunInfo, runs: &[ModelRun]| {
        if let Some(file) = &mut file {
            file.write(&standard_json(run_info, runs));
        }
    };

    writer.md_line(DEVICE_TABLE_HEADER);

    for (i, model) in models.iter().enumerate() {
        let opened = (!stop.requested()).then(|| open(model));
        match opened {
            Some(Ok((mut runner, run))) => {
                runner.set_stop(stop.clone());
                runs[i] = run;
                runs[i].plan(cells);
                for (j, cell) in cells.iter().enumerate() {
                    let row = run_row(&runner, &mut runs[i], cell, opts.common.reps, run_info);
                    writer.md_line(&row.table_row());
                    runs[i].rows[j] = row;
                    save(run_info, &runs);
                }
            }
            // A model that failed to open once a stop was requested may have failed by it.
            Some(Err(run)) if !stop.requested() => {
                if let Some(row) = run.status_row() {
                    writer.md_line(&row);
                }
                runs[i] = *run;
                save(run_info, &runs);
            }
            _ => {
                runs[i].stop(cells);
                for row in &runs[i].rows {
                    writer.md_line(&row.table_row());
                }
                save(run_info, &runs);
            }
        }
    }

    let complete = !stop.requested() && runs.iter().all(ModelRun::finished);
    let depth_note = note_at_depth(&runs, &opts.common);
    run_info.close(complete, depth_note);
    save(run_info, &runs);

    report_md(&mut writer, run_info, &runs, depth_note);
    let doc = standard_json(run_info, &runs);

    let json_out_res = file.map_or(Ok(()), JsonOut::finish);
    let abort_out_dir = stop.requested() || json_out_res.is_err();
    writer.finish(run_info, Some(&doc), abort_out_dir)?;
    json_out_res
}
