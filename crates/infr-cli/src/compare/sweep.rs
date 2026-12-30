//! `infr compare --sweep`: the survey over many models, formatted as the device-page Markdown
//! table + `### Runs` provenance + worst-first gap ranking (or JSON with `--format json`).

use super::cells::{Cell, fmt_k, fmt_ratio, fmt_ts};
use super::diffusion::DG_N_GEN;
use super::record::{CompareMode, ModelSummary, RunInfo, RunProbe};
use super::reps::{depth_note, rule_note};
use super::runner::{
    BenchRunner, CellRow, Failure, Provenance, Side, measure_single_cell, sanitize,
};
use super::stop::Stop;
use super::writer::{CompareWriter, DEVICE_TABLE_HEADER, format_device_row};
use super::{
    BUILD_SHA, CRATE_VERSION, CompareOpts, ModelBench, global_flag_args, llama_kv_flags,
    model_name_quant, reads_restore, warn_stopped,
};
use crate::cli::CompareFormat;
use infr_core::config::{Config, ConfigOverrides};
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;

/// Total-order comparison of two f64 ratios for the sweep's worst-first ranking. `total_cmp` never
/// panics (unlike `partial_cmp().unwrap()`) and puts any NaN at the `Greater` end, so a malformed
/// subprocess-JSON value can't abort the whole sweep summary. Ascending order = worst ratio first.
pub(super) fn nan_safe_ratio_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.total_cmp(&b)
}

/// One ranked entry in the sweep's biggest-gaps list.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct RankedGap {
    pub model: String,
    pub quant: String,
    pub metric: String,
    pub infr_ts: f64,
    pub llama_ts: f64,
    pub ratio: f64,
}

impl RankedGap {
    fn to_json(&self) -> Value {
        json!({
            "model": self.model,
            "quant": self.quant,
            "metric": self.metric,
            "infr_t_s": self.infr_ts,
            "llama_cpp_t_s": self.llama_ts,
            "ratio": self.ratio,
        })
    }
}

/// Informational `dg-e2e` measurement (step counts differ between tools, so not in the summary
/// table or ranking). Each `infr` entry is `(end-to-end t/s, steps, setup_secs)`; llama.cpp has no
/// separate setup figure to report.
#[derive(Debug, Clone)]
pub(super) struct DgE2eInfo {
    pub model: String,
    pub quant: String,
    pub infr: Option<(f64, f64, f64)>,
    pub llama: Option<(f64, f64)>,
}

impl DgE2eInfo {
    pub(super) fn to_json(&self) -> Value {
        let infr = match self.infr {
            Some((ts, steps, setup)) => json!({
                "status": "ok",
                "t_s": ts,
                "steps": steps,
                "setup_secs": setup,
            }),
            None => json!({ "status": "not run" }),
        };
        let llama = match self.llama {
            Some((ts, steps)) => json!({ "status": "ok", "t_s": ts, "steps": steps }),
            None => json!({ "status": "not run" }),
        };
        json!({
            "shape": "dg-e2e",
            "informational": true,
            "infr": infr,
            "llama_cpp": llama,
            "ratio": Value::Null,
        })
    }

    pub(super) fn md_line(&self) -> String {
        let infr = match self.infr {
            Some((ts, st, setup)) => format!("{ts:.1} t/s @ {st:.0} steps (setup {setup:.2}s)"),
            None => "-".into(),
        };
        let llama = match self.llama {
            Some((ts, st)) => format!("{ts:.1} t/s @ {st:.0} steps"),
            None => "-".into(),
        };
        format!(
            "  dg-e2e (informational — step counts differ, not apples-to-apples): {} {}: infr {infr}   llama {llama}",
            self.model, self.quant,
        )
    }
}

/// One model's collected sweep results.
pub(super) struct SweepModelRun {
    pub model: String,
    pub quant: String,
    pub status: Option<String>,
    pub prov: Provenance,
    pub metrics: Vec<CellRow>,
    pub dg_e2e: Option<DgE2eInfo>,
    pub rep_pauses_ms: Vec<(String, Option<f64>)>,
}

impl SweepModelRun {
    fn to_json(&self) -> Value {
        let mut metrics: Vec<Value> = self.metrics.iter().map(CellRow::to_json).collect();
        if let Some(e2e) = &self.dg_e2e {
            metrics.push(e2e.to_json());
        }
        json!({
            "model": self.model,
            "quant": self.quant,
            "status": self.status.as_deref().unwrap_or("ok"),
            "infr": self.prov.infr,
            "llama_cpp": self.prov.llama,
            "metrics": metrics,
        })
    }

    fn summary(&self) -> ModelSummary {
        ModelSummary {
            model: self.model.clone(),
            quant: self.quant.clone(),
            n_ctx_train: None,
            infr: self.prov.infr.clone(),
            llama_cpp: self.prov.llama.clone(),
            rep_pauses_ms: self.rep_pauses_ms.clone(),
            cell_loads: self.metrics.iter().filter_map(|m| m.load).collect(),
        }
    }
}

/// The pause before each model and each metric, to reduce thermal skew and coupling.
const COOLDOWN: Duration = Duration::from_secs(10);

pub(super) fn sweep_arm_order(dev: &str, ngl: usize) -> String {
    if reads_restore(dev, ngl) {
        "single round per tool (not ABBA; llama.cpp first at depth)".to_string()
    } else {
        "single round per tool (not ABBA; infr first)".to_string()
    }
}

/// Run `--sweep` across `models` using the provided `open` factory, `stop` signal, `run_info`,
/// and `writer`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared test/production sweep entry point"
)]
pub(super) fn run_sweep_with<R: BenchRunner>(
    models: &[String],
    depth: usize,
    reps: usize,
    dev: &str,
    ngl: usize,
    stop: &Stop,
    cooldown: Duration,
    run_info: &mut RunInfo,
    mut writer: CompareWriter,
    mut open: impl FnMut(&str) -> anyhow::Result<(R, String, String)>,
) -> anyhow::Result<()> {
    writer.md_line(DEVICE_TABLE_HEADER);

    let mut model_runs = Vec::with_capacity(models.len());
    let mut ranked = Vec::new();
    let mut dg_e2e_lines = Vec::new();

    for model in models {
        stop.sleep(cooldown);
        if stop.requested() {
            break;
        }
        let (mut runner, name, quant) = match open(model) {
            Ok(opened) => opened,
            Err(_) if stop.requested() => break,
            Err(e) => {
                let why = Failure::Error(format!("{e:#}")).reason();
                let name = sanitize(super::record::file_name_any(model));
                writer.md_line(&format_device_row(&name, "-", "-", &why, &why, "-"));
                model_runs.push(SweepModelRun {
                    model: name,
                    quant: "-".to_string(),
                    status: Some(why),
                    prov: Provenance::default(),
                    metrics: Vec::new(),
                    dg_e2e: None,
                    rep_pauses_ms: Vec::new(),
                });
                continue;
            }
        };
        runner.set_stop(stop.clone());

        let mut prov = Provenance::default();
        let mut metrics = Vec::new();
        let mut summary = ModelSummary {
            model: name.clone(),
            quant: quant.clone(),
            n_ctx_train: None,
            infr: None,
            llama_cpp: None,
            rep_pauses_ms: Vec::new(),
            cell_loads: Vec::new(),
        };

        if runner.is_dg() {
            let load = run_info.read_load();
            let infr = runner.run_dg_infr(DG_N_GEN);
            if let Ok(r) = &infr
                && let Some(dev) = &r.device
            {
                run_info.observe_infr_device(dev);
            }
            let llama = runner.run_dg_llama(DG_N_GEN);
            let infr_side = match &infr {
                Ok(r) => Side::Scalar(r.parallel_ts),
                Err(e) => {
                    if !stop.requested() {
                        tracing::warn!("infr DG bench failed ({name}): {e:#}");
                    }
                    Side::NotRun(Failure::Error(format!("{e:#}")).reason())
                }
            };
            let llama_side = match &llama {
                Some(r) => Side::Scalar(r.step_ts),
                None => Side::NotRun("not run: unavailable".to_string()),
            };
            let row = CellRow::scalar(&name, &quant, "dg-step", load, infr_side, llama_side);
            push_ranked(&row, &mut ranked);
            writer.md_line(&row.table_row());
            metrics.push(row);

            let e2e = DgE2eInfo {
                model: name.clone(),
                quant: quant.clone(),
                infr: infr.ok().map(|r| (r.gen_ts, r.steps, r.setup_secs)),
                llama: llama.map(|r| (r.e2e_ts, r.steps)),
            };
            dg_e2e_lines.push(e2e.md_line());
            model_runs.push(SweepModelRun {
                model: name,
                quant,
                status: None,
                prov,
                metrics,
                dg_e2e: Some(e2e),
                rep_pauses_ms: summary.rep_pauses_ms,
            });
            continue;
        }

        let cells = [
            Cell::pp(512, 0),
            Cell::tg(128, 0),
            Cell::tg(64, depth),
            Cell::pp(4, depth),
        ];
        for cell in cells {
            stop.sleep(cooldown);
            if stop.requested() {
                break;
            }
            let load = run_info.read_load();
            let metric_label = cell.label();
            let tag = format!("{name} {metric_label}");
            let (infr_side, llama_side, _) = measure_single_cell(
                &runner,
                &cell,
                reps,
                Some(&tag),
                &mut prov,
                run_info,
                &mut summary,
            );
            let row = CellRow::new(
                &name,
                &quant,
                &cell,
                runner.matches_restore(&cell),
                load,
                infr_side,
                llama_side,
            );
            push_ranked(&row, &mut ranked);
            writer.md_line(&row.table_row());
            metrics.push(row);
        }

        if !stop.requested() && super::mtp::should_compare_mtp(runner.has_mtp_head()) {
            let load = run_info.read_load();
            let iv = runner.run_infr_mtp(128);
            let lv = runner.run_llama_mtp(128);
            let infr_side = match iv {
                Ok(ts) => Side::Scalar(ts),
                Err(e) => {
                    if !stop.requested() {
                        tracing::warn!("infr mtp bench failed ({name}): {e:#}");
                    }
                    Side::NotRun(Failure::Error(format!("{e:#}")).reason())
                }
            };
            let llama_side = match lv {
                Some(ts) => Side::Scalar(ts),
                None => Side::NotRun("not run: unavailable".to_string()),
            };
            let row = CellRow::scalar(&name, &quant, "mtp128", load, infr_side, llama_side);
            push_ranked(&row, &mut ranked);
            writer.md_line(&row.table_row());
            metrics.push(row);
        }

        model_runs.push(SweepModelRun {
            model: name,
            quant,
            status: None,
            prov,
            metrics,
            dg_e2e: None,
            rep_pauses_ms: summary.rep_pauses_ms,
        });
    }

    ranked.sort_by(|a, b| nan_safe_ratio_cmp(a.ratio, b.ratio));

    let has_depth = depth > 0
        && model_runs
            .iter()
            .flat_map(|m| &m.metrics)
            .any(|c| c.at_depth);
    let d_note = has_depth.then(|| depth_note(reads_restore(dev, ngl)));
    run_info.close(!stop.requested(), d_note);

    if writer.format() == CompareFormat::Md {
        let summaries: Vec<ModelSummary> = model_runs.iter().map(SweepModelRun::summary).collect();
        writer.md_lines(&run_info.render_md_runs(&summaries));
        if let Some(note) = d_note {
            writer.md_line(&format!("\n{note}"));
        }
        writer.md_line(&format!("\n{}", rule_note()));
        for line in &dg_e2e_lines {
            writer.md_line(line);
        }
        writer.md_line("\nBIGGEST GAPS (infr/llama, worst first):");
        for g in ranked.iter().take(10) {
            writer.md_line(&format!(
                "  {:>6}  {:<22} {:<10} {:<12} ({} vs {})",
                fmt_ratio(g.ratio),
                g.model,
                g.quant,
                g.metric,
                fmt_ts(g.infr_ts),
                fmt_ts(g.llama_ts),
            ));
        }
    }

    let doc = json!({
        "run": run_info.to_json(),
        "sweep_depth": depth,
        "sweep_depth_label": format!("d{}", fmt_k(depth)),
        "models": model_runs.iter().map(SweepModelRun::to_json).collect::<Vec<_>>(),
        "biggest_gaps": ranked.iter().map(RankedGap::to_json).collect::<Vec<_>>(),
    });
    writer.finish(run_info, Some(&doc), stop.requested())?;
    if stop.requested() {
        warn_stopped();
    }
    Ok(())
}

pub(super) fn push_ranked(row: &CellRow, ranked: &mut Vec<RankedGap>) {
    if let Some(r) = row.ratio()
        && let (Some(i), Some(l)) = (row.infr.avg(), row.llama.avg())
    {
        ranked.push(RankedGap {
            model: row.model.clone(),
            quant: row.quant.clone(),
            metric: row.shape.clone(),
            infr_ts: i,
            llama_ts: l,
            ratio: r,
        });
    }
}

/// The recurring "where are we behind llama.cpp" survey: for EVERY model given, measure
/// `pp512@d0`, `tg128@d0`, `tg64@d<--sweep-depth>`, and `pp4@d<--sweep-depth>` on both tools,
/// stream the device-page Markdown table + `### Runs` + worst-first gap ranking (or JSON with
/// `--format json`), and optionally save to `--out-dir`.
pub fn cmd_compare_sweep(
    models: &[String],
    depth: usize,
    opts: &CompareOpts,
    cfg: &Arc<Config>,
    overrides: &ConfigOverrides,
) -> anyhow::Result<()> {
    anyhow::ensure!(opts.reps > 0, "-r needs at least one repetition");
    llama_kv_flags(cfg)?;

    let globals = global_flag_args(overrides);
    let probe = RunProbe::collect(
        opts.dev,
        opts.ngl,
        opts.llama_bench,
        opts.host_label,
        cfg,
        overrides,
        &globals,
    );
    let mut run_info = RunInfo::start(
        CompareMode::Sweep,
        BUILD_SHA,
        CRATE_VERSION,
        opts.dev,
        opts.ngl,
        opts.reps,
        1,
        sweep_arm_order(opts.dev, opts.ngl),
        opts.ubatch,
        opts.threads,
        opts.llama_bench,
        opts.llama_build_type,
        probe,
    );
    let writer = CompareWriter::new(opts.format, opts.out_dir, &run_info.start_utc)?;
    let stop = Stop::latch();
    let open = |model: &str| {
        let mb = ModelBench::new(
            model,
            opts.dev,
            opts.ngl,
            opts.threads,
            opts.reps,
            opts.ubatch,
            opts.llama_bench,
            cfg.clone(),
            &globals,
        )?;
        let (name, quant) = model_name_quant(model, &mb.gguf_path);
        Ok((mb, name, quant))
    };
    run_sweep_with(
        models,
        depth,
        opts.reps,
        opts.dev,
        opts.ngl,
        &stop,
        COOLDOWN,
        &mut run_info,
        writer,
        open,
    )
}

#[cfg(all(test, unix))]
#[path = "sweep_tests.rs"]
mod tests;
