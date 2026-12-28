//! `infr compare --sweep`: the survey over many models, ranked by the gap to llama.cpp.

use super::*;
use cells::fmt_k;
use std::time::Duration;

/// Total-order comparison of two f64 ratios for the sweep's worst-first ranking. `total_cmp` never
/// panics (unlike `partial_cmp().unwrap()`) and puts any NaN at the `Greater` end, so a malformed
/// subprocess-JSON value can't abort the whole sweep summary. Ascending order = worst ratio first.
pub(super) fn nan_safe_ratio_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.total_cmp(&b)
}

/// The sweep's row for a model that did not resolve, with the whole chain of causes.
pub(super) fn resolve_failed_row(short: &str, e: &anyhow::Error) -> String {
    format!("{short:<22} {:<10} | resolve failed: {e:#}", "-")
}

/// The pause before each model and each metric, to reduce thermal skew and coupling.
const COOLDOWN: Duration = Duration::from_secs(10);

/// The sweep's rows of every model, each to `out` as it is measured and `open` resolving each as
/// the sweep comes to it, with `cooldown` between them. Returns (model, metric, infr,
/// llama.cpp) of the cells that have a ratio. A `stop` ends it at the cell it came in.
fn sweep_models(
    models: &[String],
    depth: usize,
    stop: &Stop,
    cooldown: Duration,
    mut open: impl FnMut(&str) -> anyhow::Result<ModelBench>,
    out: &mut dyn FnMut(String),
) -> Vec<(String, String, f64, f64)> {
    const METRICS: [&str; 4] = ["pp512@d0", "tg128@d0", "tg64@d", "pp4@d"];
    let mut rows = Vec::new();
    for model in models {
        // `Path`, not a split on `/`: a Windows `.gguf` path separates with `\`.
        let short = std::path::Path::new(model)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(model);
        // Cooldown between models to reduce thermal skew across the sweep.
        stop.sleep(cooldown);
        if stop.requested() {
            break;
        }
        let mut mb = match open(model) {
            Ok(mb) => mb,
            // A pull that the stop aborted is no failure of the model.
            Err(_) if stop.requested() => break,
            Err(e) => {
                out(resolve_failed_row(short, &e));
                continue;
            }
        };
        mb.stop = stop.clone();
        // diffusion-gemma: entirely different measurement shape (no upstream
        // llama-bench support — see `ModelBench::is_dg`'s doc comment), so it prints its own two
        // rows and skips the standard pp/tg/mtp metrics below entirely.
        if mb.is_dg {
            print_dg_sweep_rows(&mb, short, &mut rows, out);
            continue;
        }
        // pp4@d: the tiny-suffix-turn shape (m=2..8 Linears at session depth) — the multi-row
        // GEMV / spec-verify path; invisible in pp512/tg but it IS multi-turn serve TTFT.
        let runs: [(&str, Cell); 4] = [
            (METRICS[0], Cell::pp(512, 0)),
            (METRICS[1], Cell::tg(128, 0)),
            (METRICS[2], Cell::tg(64, depth)),
            (METRICS[3], Cell::pp(4, depth)),
        ];
        for (metric, cell) in runs {
            let metric_label = if metric.ends_with("@d") {
                format!("{metric}{}", fmt_k(depth)) // "tg64@d" -> "tg64@d4k"
            } else {
                metric.to_string()
            };
            // Cooldown between metric pairs (infr + llama.cpp) to reduce thermal coupling.
            stop.sleep(cooldown);
            if stop.requested() {
                break;
            }
            let name = format!("{short} {metric_label}");
            let (iv, lv) = mb.measure_both(&cell, Some(&name));
            let note = pause_note(
                mb.matches_restore(&cell),
                lv.as_ref().and_then(Run::pause_ms),
            );
            print_sweep_cell(
                short,
                &metric_label,
                iv.map(|r| Figure::of(&[r])),
                lv.map(|r| Figure::of(&[r])),
                &format!("infr bench failed ({name})"),
                &note,
                &mut rows,
                out,
            );
        }
        // mtp column: infr-vs-llama at the SAME tg128 shape above, but with
        // both tools' MTP spec decode on — MTP-capable models only (the cell costs one llama-cli
        // run + one infr mtp run; every other model prints a blank row instantly, keeping the
        // sweep's runtime dominated by the metrics above, not this column).
        if stop.requested() {
            break;
        }
        let metric_label = "mtp128".to_string();
        // MTP is PARKED (`infr_llama::mtp::mtp_enabled`'s doc) — the column stays in the table
        // shape (a blank row, same as any model without a head) so the sweep archive's columns keep
        // lining up with older archives, but neither engine is measured.
        if should_compare_mtp(mb.has_mtp_head()) {
            let iv = mb.infr_mtp(&["-p", "0", "-n", "128"]);
            let lv = mb.llama_cli_mtp(128);
            print_sweep_cell(
                short,
                &metric_label,
                iv.map(Figure::plain),
                lv.map(Figure::plain),
                &format!("infr mtp bench failed ({short})"),
                "",
                &mut rows,
                out,
            );
        } else {
            out(sweep_row(short, &metric_label, ["-"; 5]));
        }
    }
    rows
}

/// The recurring "where are we behind llama.cpp" survey: for EVERY model given, measure
/// pp512 (prefill), tg128 (decode) and tg64 at `--sweep-depth` on both tools, print the matrix
/// as it fills (a sweep is long — partial results beat silence), and finish with the ratios
/// ranked worst-first so the next perf target is the top of the list.
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per `infr compare` setting"
)]
pub fn cmd_compare_sweep(
    models: &[String],
    depth: usize,
    dev: &str,
    ngl: usize,
    threads: usize,
    reps: usize,
    ubatch: usize,
    llama_bench: &str,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> anyhow::Result<()> {
    anyhow::ensure!(reps > 0, "-r needs at least one repetition");
    llama_kv_flags(cfg)?;
    // print-ok: program OUTPUT — the line that explains the table's figures.
    println!("\n{}", rule_note());
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!(
        "\n{:<22} {:<10} | {:>9} | {:>9} | {:>10} | {:>9} | {:>9}",
        "model", "metric", "infr", "llama.cpp", "infr/llama", "infr 1st", "llama 1st"
    );
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!(
        "{:-<23}{:-<11}+{:-<11}+{:-<11}+{:-<12}+{:-<11}+{:-<10}",
        "", "", "", "", "", "", ""
    );
    let stop = Stop::latch();
    let open = |model: &str| {
        ModelBench::new(
            model,
            dev,
            ngl,
            threads,
            reps,
            ubatch,
            llama_bench,
            cfg.clone(),
            globals,
        )
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    let mut out = |line: String| println!("{line}");
    let mut rows = sweep_models(models, depth, &stop, COOLDOWN, open, &mut out);
    if depth > 0 {
        // print-ok: program OUTPUT — the line under the table about its cells at depth.
        println!("\n{}", depth_note(reads_restore(dev, ngl)));
    }
    // Worst-first: the top of this list is the next perf target. NaN-safe (`total_cmp`) so a single
    // malformed subprocess-JSON value (→ a NaN ratio) sorts to the end instead of panicking the
    // `partial_cmp().unwrap()` and discarding the whole sweep's results.
    rows.sort_by(|a, b| nan_safe_ratio_cmp(a.2 / a.3, b.2 / b.3));
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("\nBIGGEST GAPS (infr/llama, worst first):");
    for (m, metric, i, l) in rows.iter().take(10) {
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "  {:>6}  {m:<22} {metric:<10} ({} vs {})",
            fmt_ratio(i / l),
            fmt_ts(*i),
            fmt_ts(*l)
        );
    }
    if stop.requested() {
        warn_stopped();
    }
    Ok(())
}

/// One `infr vs llama` cell of the comparison sweep: format both sides, print the table row, and
/// feed the ranked summary.
///
/// The row's LAYOUT is the point of this helper. The sweep's output is diffed against archived runs
/// (`docs/`-committed sweep tables), so the column widths and the fallbacks — `ERR` when
/// infr's run failed, `NA` when llama-bench produced nothing, `-` for a ratio that has no two
/// finite numbers to divide — are a stable format, not a cosmetic choice (the digits follow
/// [`fmt_ts`] and [`fmt_ratio`]). `cmd_compare_sweep` wrote this block out twice (once for the
/// standard metrics, once for the `mtp128` column) and the two copies could drift a space
/// apart without any test noticing; they are one copy now.
///
/// Only cells with a [`ratio`] are pushed to `rows`: the summary ranks by `infr/llama`, so a
/// missing side or slow reps keep a cell out of it. `err_ctx` is the caller's stderr prefix
/// for a failed infr run (the standard cells name the metric, the MTP cell does not) — it is
/// diagnostic text on stderr, deliberately NOT part of the archived table on stdout.
#[expect(
    clippy::too_many_arguments,
    reason = "the cell's two figures, what names them, and the two places the result goes"
)]
pub(super) fn print_sweep_cell(
    short: &str,
    metric_label: &str,
    iv: anyhow::Result<Figure>,
    lv: Option<Figure>,
    err_ctx: &str,
    note: &str,
    rows: &mut Vec<(String, String, f64, f64)>,
    out: &mut dyn FnMut(String),
) {
    if let Err(e) = &iv {
        tracing::warn!("{err_ctx}: {e:#}");
    }
    if ratio(iv.as_ref().ok(), lv.as_ref()).is_some()
        && let (Ok(i), Some(l)) = (&iv, &lv)
        && let (Some(i), Some(l)) = (i.ts, l.ts)
    {
        rows.push((short.to_string(), metric_label.to_string(), i, l));
    }
    let why = slow_suffix(&iv, lv.as_ref());
    let cells = figure_cells(&iv, lv.as_ref());
    let row = sweep_row(short, metric_label, cells.each_ref().map(String::as_str));
    out(format!("{row}{why}{note}"));
}

/// The sweep table's row of `cells`: infr, llama.cpp, their ratio and each tool's first rep.
pub(super) fn sweep_row(short: &str, metric: &str, cells: [&str; 5]) -> String {
    let [is, ls, ratio, ifirst, lfirst] = cells;
    format!(
        "{short:<22} {metric:<10} | {is:>9} | {ls:>9} | {ratio:>10} | {ifirst:>9} | {lfirst:>9}"
    )
}

/// `cmd_compare_sweep`'s DG rows: `dg-step` (in-step-parallel ratio — the real gap metric, feeds
/// `rows`/the ranked summary) and `dg-e2e` (informational, own-step-count e2e, NOT fed into
/// `rows`). See [`dg_compare_measure`]'s doc comment for why the split.
fn print_dg_sweep_rows(
    mb: &ModelBench,
    short: &str,
    rows: &mut Vec<(String, String, f64, f64)>,
    out: &mut dyn FnMut(String),
) {
    let (infr, llama) = dg_compare_measure(mb);
    let step_label = "dg-step".to_string();
    let is = infr.as_ref().map_or_else(
        |e| {
            tracing::warn!("infr DG bench failed ({short}): {e:#}");
            "ERR".into()
        },
        |r| fmt_ts(r.parallel_ts),
    );
    let ls = llama
        .as_ref()
        .map_or_else(|| "NA".into(), |r| fmt_ts(r.step_ts));
    let ratio = match (infr.as_ref().ok(), llama.as_ref()) {
        (Some(i), Some(l)) if l.step_ts > 0.0 => {
            rows.push((
                short.to_string(),
                step_label.clone(),
                i.parallel_ts,
                l.step_ts,
            ));
            fmt_ratio(i.parallel_ts / l.step_ts)
        }
        _ => "-".into(),
    };
    out(sweep_row(short, &step_label, [&is, &ls, &ratio, "-", "-"]));

    let e2e_label = "dg-e2e".to_string();
    match (&infr, &llama) {
        (Ok(i), Some(l)) => out(format!(
            "{short:<22} {e2e_label:<10} | {:>6.1}t/s@{:.0}st | {:>6.1}t/s@{:.0}st | informational (steps differ)",
            i.gen_ts, i.steps, l.e2e_ts, l.steps
        )),
        _ => out(sweep_row(short, &e2e_label, ["-"; 5])),
    }
}

#[cfg(all(test, unix))]
#[path = "sweep_tests.rs"]
mod tests;
