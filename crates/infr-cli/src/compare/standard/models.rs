//! The run of `--standard` over its models: each opened as the run comes to it and its cells
//! filled in, one by one.

use super::progress::{JsonOut, STOPPED};
use super::{
    CellRow, ModelRun, Provenance, StandardOpts, TABLE_HEADER, emit, header, report, run_cell,
    sanitize, standard_json, standard_run,
};
use crate::compare::ModelBench;
use crate::compare::cells::{Cell, model_dir_name, refusal, split_model_name};
use crate::compare::stop::Stop;
use infr_core::config::Config;
use infr_plat::load::load_1min;
use std::sync::Arc;

/// Resolve `model` and read its trained context. A failure of the model itself (it does not
/// resolve, it is not supported, its context cannot be read) is returned as a [`ModelRun`] with
/// a status, never as an error: the models before and after it still report.
pub(super) fn open_model(
    model: &str,
    opts: &StandardOpts,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> Result<(ModelBench, ModelRun), Box<ModelRun>> {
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
        Err(e) => return Err(Box::new(ModelRun::unresolved(model, &e))),
    };
    let file = model_dir_name(&mb.gguf_path)
        .filter(|_| mb.gguf_path.is_dir())
        .or_else(|| mb.gguf_path.file_name()?.to_str().map(str::to_string))
        .unwrap_or_else(|| model.to_string());
    let (name, quant) = split_model_name(&file);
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
fn run_row(mb: &ModelBench, run: &mut ModelRun, cell: &Cell, reps: usize) -> CellRow {
    // `open_model` gives every model it opens its trained context.
    if let Some(why) = run.n_ctx_train.and_then(|n| refusal(cell, n)) {
        return CellRow::without_figures(run, cell, load_1min(), why);
    }
    if mb.stop.requested() {
        return CellRow::without_figures(run, cell, None, STOPPED);
    }
    let load = load_1min();
    let order = mb.round_order(cell);
    let mut pause_ms = None;
    let (infr, llama) = run_cell(order, |tool| {
        standard_run(mb, cell, reps, tool, &mut pause_ms, &mut run.prov)
    });
    CellRow::new(run, cell, mb.matches_restore(cell), load, infr, llama)
}

/// Every cell of `cells` on every model, `open` resolving each as the run comes to it. The file
/// of `--json-out` is written before the first and after every cell. A `stop` leaves the rest
/// unmeasured, and every entry of the plan is still reported.
pub(super) fn run_models(
    models: &[String],
    opts: &StandardOpts,
    cells: &[Cell],
    stop: &Stop,
    mut open: impl FnMut(&str) -> Result<(ModelBench, ModelRun), Box<ModelRun>>,
) -> anyhow::Result<()> {
    let mut runs: Vec<ModelRun> = models.iter().map(|m| ModelRun::planned(m, cells)).collect();
    let mut file = opts
        .json_out
        .map(|path| JsonOut::create(path, &standard_json(opts, &runs)))
        .transpose()?;
    let mut save = |runs: &[ModelRun]| {
        if let Some(file) = &mut file {
            file.write(&standard_json(opts, runs));
        }
    };

    emit(opts.json, &header(opts));
    emit(opts.json, TABLE_HEADER);

    for (i, model) in models.iter().enumerate() {
        let opened = (!stop.requested()).then(|| open(model));
        match opened {
            Some(Ok((mut mb, run))) => {
                mb.stop = stop.clone();
                runs[i] = run;
                runs[i].plan(cells);
                for (j, cell) in cells.iter().enumerate() {
                    let row = run_row(&mb, &mut runs[i], cell, opts.reps);
                    emit(opts.json, &row.table_row());
                    runs[i].rows[j] = row;
                    save(&runs);
                }
            }
            // A model that failed to open once a stop was requested may have failed by it.
            Some(Err(run)) if !stop.requested() => {
                if let Some(row) = run.status_row() {
                    emit(opts.json, &row);
                }
                runs[i] = *run;
                save(&runs);
            }
            _ => {
                runs[i].stop(cells);
                for row in &runs[i].rows {
                    emit(opts.json, &row.table_row());
                }
                save(&runs);
            }
        }
    }

    report(opts, &runs);
    file.map_or(Ok(()), JsonOut::finish)
}
