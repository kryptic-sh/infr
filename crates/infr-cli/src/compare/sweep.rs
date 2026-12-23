//! `infr compare --sweep`: the survey over many models, ranked by the gap to llama.cpp.

use super::*;
use cells::fmt_k;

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
    const METRICS: [&str; 4] = ["pp512@d0", "tg128@d0", "tg64@d", "pp4@d"];
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!(
        "\n{:<22} {:<10} | {:>9} | {:>9} | {:>10}",
        "model", "metric", "infr", "llama.cpp", "infr/llama"
    );
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{:-<23}{:-<11}+{:-<11}+{:-<11}+{:-<12}", "", "", "", "", "");
    // (model, metric, infr, llama, ratio) for the ranked summary.
    let mut rows: Vec<(String, String, f64, f64)> = Vec::new();
    for model in models {
        // `Path`, not a split on `/`: a Windows `.gguf` path separates with `\`.
        let short = std::path::Path::new(model)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(model);
        // Cooldown between models to reduce thermal skew across the sweep.
        std::thread::sleep(std::time::Duration::from_secs(10));
        let mb = match ModelBench::new(
            model,
            dev,
            ngl,
            threads,
            reps,
            ubatch,
            llama_bench,
            cfg.clone(),
            globals,
        ) {
            Ok(mb) => mb,
            Err(e) => {
                // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
                println!("{}", resolve_failed_row(short, &e));
                continue;
            }
        };
        // diffusion-gemma (Phase 4/E): entirely different measurement shape (no upstream
        // llama-bench support — see `ModelBench::is_dg`'s doc comment), so it prints its own two
        // rows and skips the standard pp/tg/mtp metrics below entirely.
        if mb.is_dg {
            print_dg_sweep_rows(&mb, short, &mut rows);
            continue;
        }
        let ds = depth.to_string();
        // pp4@d: the tiny-suffix-turn shape (m=2..8 Linears at session depth) — the multi-row
        // GEMV / spec-verify path; invisible in pp512/tg but it IS multi-turn serve TTFT.
        let runs: [(&str, Vec<&str>, (usize, usize)); 4] = [
            (METRICS[0], vec!["-p", "512", "-n", "0"], (512, 0)),
            (METRICS[1], vec!["-p", "0", "-n", "128"], (0, 128)),
            (METRICS[2], vec!["-p", "0", "-n", "64", "-d", &ds], (0, 64)),
            (METRICS[3], vec!["-p", "4", "-n", "0", "-d", &ds], (4, 0)),
        ];
        for (metric, args, (np, ng)) in runs {
            let metric_label = if metric.ends_with("@d") {
                format!("{metric}{}", fmt_k(depth)) // "tg64@d" -> "tg64@d4k"
            } else {
                metric.to_string()
            };
            // Cooldown between metric pairs (infr + llama.cpp) to reduce thermal coupling.
            std::thread::sleep(std::time::Duration::from_secs(10));
            // A cold/low-power GPU can flub Vulkan device init on the first subprocess launch
            // after a while-idle; one retry absorbs that without forcing a manual re-run of the
            // whole sweep for one bad cell.
            let mut iv = mb.infr(&args);
            if let Err(e) = &iv {
                tracing::warn!("infr bench failed ({short} {metric_label}), retrying once: {e:#}");
                std::thread::sleep(std::time::Duration::from_secs(3));
                iv = mb.infr(&args);
            }
            let mut lv = mb.llama(np, ng, &args);
            if lv.is_none() {
                tracing::warn!("llama-bench failed ({short} {metric_label}), retrying once");
                std::thread::sleep(std::time::Duration::from_secs(3));
                lv = mb.llama(np, ng, &args);
            }
            print_sweep_cell(
                short,
                &metric_label,
                iv,
                lv,
                &format!("infr bench failed ({short} {metric_label})"),
                &mut rows,
            );
        }
        // mtp column (issue #33, phase 4): infr-vs-llama at the SAME tg128 shape above, but with
        // both tools' MTP spec decode on — MTP-capable models only (the cell costs one llama-cli
        // run + one infr mtp run; every other model prints a blank row instantly, keeping the
        // sweep's runtime dominated by the 4 metrics above, not this column).
        let metric_label = "mtp128".to_string();
        // MTP is PARKED (`infr_llama::mtp::mtp_enabled`'s doc) — the column stays in the table shape
        // (a blank row, same as any model without a head) so the sweep archive's columns keep lining
        // up with older archives, but neither engine is measured.
        if should_compare_mtp(mb.has_mtp_head()) {
            let iv = mb.infr_mtp(&["-p", "0", "-n", "128"]);
            let lv = mb.llama_cli_mtp(128);
            print_sweep_cell(
                short,
                &metric_label,
                iv,
                lv,
                &format!("infr mtp bench failed ({short})"),
                &mut rows,
            );
        } else {
            // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
            println!(
                "{short:<22} {metric_label:<10} | {:>9} | {:>9} | {:>10}",
                "-", "-", "-"
            );
        }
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
    Ok(())
}

/// One `infr vs llama` cell of the comparison sweep: format both sides, print the table row, and
/// feed the ranked summary.
///
/// The row's LAYOUT is the point of this helper. The sweep's output is diffed against archived runs
/// (`docs/`-committed sweep tables), so the column widths and the three fallbacks — `ERR` when
/// infr's run failed, `NA` when llama-bench produced nothing, `-` for a ratio that has no two
/// finite numbers to divide — are a stable format, not a cosmetic choice (the digits follow
/// [`fmt_ts`] and [`fmt_ratio`]). `cmd_compare_sweep` wrote this block out twice (once for the
/// four standard metrics, once for the `mtp128` column) and the two copies could drift a space
/// apart without any test noticing; they are one copy now.
///
/// Only rows where BOTH sides produced a positive number are pushed to `rows`: the summary ranks by
/// `infr/llama`, and a missing side has no ratio to rank. `err_ctx` is the caller's stderr prefix
/// for a failed infr run (the standard cells name the metric, the MTP cell does not) — it is
/// diagnostic text on stderr, deliberately NOT part of the archived table on stdout.
fn print_sweep_cell(
    short: &str,
    metric_label: &str,
    iv: anyhow::Result<f64>,
    lv: Option<f64>,
    err_ctx: &str,
    rows: &mut Vec<(String, String, f64, f64)>,
) {
    let is = iv.as_ref().map_or_else(
        |e| {
            tracing::warn!("{err_ctx}: {e:#}");
            "ERR".into()
        },
        |&v| fmt_ts(v),
    );
    let ls = lv.map_or_else(|| "NA".into(), fmt_ts);
    let ratio = match (iv.as_ref().ok(), lv) {
        (Some(&i), Some(l)) if l > 0.0 => {
            rows.push((short.to_string(), metric_label.to_string(), i, l));
            fmt_ratio(i / l)
        }
        _ => "-".into(),
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{short:<22} {metric_label:<10} | {is:>9} | {ls:>9} | {ratio:>10}");
}

/// `cmd_compare_sweep`'s DG rows: `dg-step` (in-step-parallel ratio — the real gap metric, feeds
/// `rows`/the ranked summary) and `dg-e2e` (informational, own-step-count e2e, NOT fed into
/// `rows`). See [`dg_compare_measure`]'s doc comment for why the split.
fn print_dg_sweep_rows(mb: &ModelBench, short: &str, rows: &mut Vec<(String, String, f64, f64)>) {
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
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{short:<22} {step_label:<10} | {is:>9} | {ls:>9} | {ratio:>10}");

    let e2e_label = "dg-e2e".to_string();
    match (&infr, &llama) {
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        (Ok(i), Some(l)) => println!(
            "{short:<22} {e2e_label:<10} | {:>6.1}t/s@{:.0}st | {:>6.1}t/s@{:.0}st | informational (steps differ)",
            i.gen_ts, i.steps, l.e2e_ts, l.steps
        ),
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        _ => println!(
            "{short:<22} {e2e_label:<10} | {:>9} | {:>9} | {:>10}",
            "-", "-", "-"
        ),
    }
}
