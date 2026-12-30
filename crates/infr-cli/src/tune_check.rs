//! `infr tune check`: the GPU tolerance gate's evaluation on one model and the selected Vulkan
//! device, from the shipped binary (`docs/testing/gpu-tolerance.md`, "The command").

#[cfg(not(target_os = "macos"))]
use super::{ensure_vulkan_backend, resolve, tune_backend};
#[cfg(any(test, not(target_os = "macos")))]
use anyhow::{Context, anyhow};
#[cfg(not(target_os = "macos"))]
use infr_core::config::Config;
#[cfg(any(test, not(target_os = "macos")))]
use infr_core::precision::{Phase, PhaseMath, PrecisionReport};
#[cfg(not(target_os = "macos"))]
use infr_llama::tolerance::gate::Event;
#[cfg(any(test, not(target_os = "macos")))]
use infr_llama::tolerance::gate::{self, FileIdentity, Overridden};
#[cfg(any(test, not(target_os = "macos")))]
use infr_llama::tolerance::{Check, Limit, PathClass};
#[cfg(any(test, not(target_os = "macos")))]
use std::path::{Path, PathBuf};
#[cfg(not(target_os = "macos"))]
use std::sync::Arc;

/// `infr tune check`'s exit status when the device is outside the model's tolerance rows. A
/// usage error has clap's status and any other failure (no row for the model, no device, a
/// failed load) the general one (`exit_status` in `main.rs`), so a script can tell "ran and is
/// out of tolerance" from "did not run".
pub const EXIT_OUT_OF_TOLERANCE: u8 = 3;

/// The error [`run`] returns for a check that ran and found the device outside the model's
/// rows: `main` turns it into [`EXIT_OUT_OF_TOLERANCE`] once everything the command owned is
/// dropped. The report is already printed.
#[derive(Debug)]
pub struct OutOfTolerance;

impl std::fmt::Display for OutOfTolerance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("outside the GPU tolerance of the CPU reference")
    }
}

impl std::error::Error for OutOfTolerance {}

/// One configuration's part of the report: the limits it was held to, each with what was
/// measured, and what it ran without.
#[cfg(any(test, not(target_os = "macos")))]
struct CheckSection {
    config: String,
    class: String,
    /// The settings of this invocation that the configuration's own edit wrote over.
    overridden: Vec<Overridden>,
    /// `(phase, check)`. The phase is where the rows came from (`first`, `prefill`, `decode`),
    /// or what else was compared (`routing`, `tokens`).
    checks: Vec<(String, Check)>,
    /// What the configuration's dispatches computed in, per phase (the precision report).
    precision: Option<PrecisionReport>,
}

/// What `infr tune check` reports: the same content for the text table and the JSON document.
#[cfg(any(test, not(target_os = "macos")))]
struct CheckReport {
    /// The name the rows were found by: the file's name.
    row: String,
    /// The file that was scored, and what it says of itself.
    file: PathBuf,
    identity: FileIdentity,
    device: String,
    tune_hash: String,
    runs: Vec<CheckSection>,
    greedy: Vec<CheckSection>,
    failures: Vec<String>,
    /// What a pass does not cover on this device and model.
    not_exercised: Vec<String>,
}

/// What the report says, wherever it shows the row, of how the row was found.
#[cfg(any(test, not(target_os = "macos")))]
const ROW_MATCH: &str = "file name";

#[cfg(any(test, not(target_os = "macos")))]
impl CheckReport {
    /// Within tolerance: the evaluation crossed no limit. `failures` is the evaluation's own
    /// list, the one the `gpu_seam_tolerance_*` tests assert empty; the per-check verdicts are
    /// the same comparisons shown one by one.
    fn pass(&self) -> bool {
        self.failures.is_empty()
    }

    /// The file's own account of itself, in words.
    fn identity_text(&self) -> String {
        let id = &self.identity;
        format!(
            "architecture {}, general.name {}, {} weights, {} tensors, {} bytes of them",
            id.architecture.as_deref().unwrap_or("(none)"),
            id.name
                .as_deref()
                .map_or_else(|| "(none)".to_string(), |n| format!("{n:?}")),
            if id.quantized { "quantized" } else { "float" },
            id.tensors,
            id.tensor_bytes
        )
    }

    /// `infr tune check`'s text.
    fn text(&self) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        // Writing to a String cannot fail.
        let mut line = |l: std::fmt::Arguments| writeln!(out, "{l}").expect("write to a String");
        line(format_args!(
            "row:      {} (matched by {ROW_MATCH} only)",
            self.row
        ));
        line(format_args!("file:     {}", self.file.display()));
        line(format_args!("          {}", self.identity_text()));
        line(format_args!(
            "device:   {} (tune:{})",
            self.device, self.tune_hash
        ));
        line(format_args!("against:  cpu-reference"));
        let mut section = |title: &str, sections: &[CheckSection]| {
            for s in sections {
                line(format_args!(""));
                line(format_args!("{title}{} ({})", s.config, s.class));
                for o in &s.overridden {
                    line(format_args!(
                        "  ran with {} = {}, not the {} that was set: this configuration sets it",
                        o.path, o.ran, o.set
                    ));
                }
                line(format_args!(
                    "  {:<8} {:<14} {:>12}  {:<15} verdict",
                    "phase", "metric", "measured", "bound"
                ));
                for (phase, c) in &s.checks {
                    let (op, bound) = match c.limit {
                        Limit::AtMost(b) => ("<=", b),
                        Limit::AtLeast(b) => (">=", b),
                    };
                    line(format_args!(
                        "  {:<8} {:<14} {:>12}  {op} {:<12} {}",
                        phase,
                        c.metric,
                        check_number(c.measured),
                        check_number(bound),
                        if c.pass { "ok" } else { "FAIL" }
                    ));
                }
                if let Some(om) = &s.precision {
                    for l in om.to_string().lines() {
                        line(format_args!("  precision  {l}"));
                    }
                }
            }
        };
        section("", &self.runs);
        section("greedy decode, ", &self.greedy);
        if !self.failures.is_empty() {
            line(format_args!(""));
            line(format_args!("outside tolerance:"));
            for f in &self.failures {
                line(format_args!("  {f}"));
            }
        }
        line(format_args!(""));
        if !self.not_exercised.is_empty() {
            line(format_args!(
                "not exercised (the verdict says nothing of these):"
            ));
            for n in &self.not_exercised {
                line(format_args!("  {n}"));
            }
        }
        line(format_args!(
            "verdict:  {}",
            if self.pass() { "PASS" } else { "FAIL" }
        ));
        out
    }

    /// `infr tune check --json`'s document.
    fn json(&self) -> serde_json::Value {
        let sections = |sections: &[CheckSection]| {
            sections
                .iter()
                .map(|s| {
                    serde_json::json!({
                        "config": s.config,
                        "class": s.class,
                        "overridden": s.overridden.iter().map(|o| serde_json::json!({
                            "path": o.path,
                            "set": o.set,
                            "ran": o.ran,
                        })).collect::<Vec<_>>(),
                        "precision": s.precision.as_ref().map(|om| {
                            Phase::ALL
                                .into_iter()
                                .map(|p| (p.name().to_owned(), phase_json(om.phase(p))))
                                .collect::<serde_json::Map<_, _>>()
                        }),
                        "checks": s.checks.iter().map(|(phase, c)| {
                            let (limit, bound) = match c.limit {
                                Limit::AtMost(b) => ("at_most", b),
                                Limit::AtLeast(b) => ("at_least", b),
                            };
                            serde_json::json!({
                                "phase": phase,
                                "metric": c.metric,
                                "measured": c.measured,
                                "limit": limit,
                                "bound": bound,
                                "pass": c.pass,
                            })
                        }).collect::<Vec<_>>(),
                    })
                })
                .collect::<Vec<_>>()
        };
        let id = &self.identity;
        serde_json::json!({
            "against": "cpu-reference",
            "model": self.row,
            "row": { "model": self.row, "matched_by": ROW_MATCH },
            "file": {
                "path": self.file,
                "architecture": id.architecture,
                "name": id.name,
                "quantized": id.quantized,
                "tensors": id.tensors,
                "tensor_bytes": id.tensor_bytes,
            },
            "device": self.device,
            "tune_hash": self.tune_hash,
            "pass": self.pass(),
            "runs": sections(&self.runs),
            "greedy": sections(&self.greedy),
            "failures": self.failures,
            "not_exercised": self.not_exercised,
        })
    }
}

/// One phase of a precision report in `infr tune check --json`: the effective class, whether its
/// Linears mixed classes, the data types and KV formats, the kernels over F32-stored weights, any
/// op that went untagged, the ops whose kernels declared conflicting precisions and the
/// dispatches inconsistent with their inputs.
#[cfg(any(test, not(target_os = "macos")))]
fn phase_json(p: &PhaseMath) -> serde_json::Value {
    let names =
        |v: &[infr_core::precision::Math]| v.iter().map(|m| m.to_string()).collect::<Vec<_>>();
    serde_json::json!({
        "effective": p.effective().map(|c| c.to_string()),
        "mixed": p.mixed(),
        "linear": names(&p.linear),
        "f32_weight": p.f32_weight,
        "router": names(&p.router),
        "attention": names(&p.attention),
        "kv": p.kv.iter().map(|d| format!("{d:?}")).collect::<Vec<_>>(),
        "linear_kernels": p.linear_kernels().iter().map(|(m, k)| serde_json::json!({
            "kernel": k,
            "math": m.to_string(),
        })).collect::<Vec<_>>(),
        "untagged": p.untagged.iter().map(|(_, op, kernel)| serde_json::json!({
            "op": op,
            "kernel": kernel,
        })).collect::<Vec<_>>(),
        "conflicts": p.conflicts.iter().map(|(graph, index, part)| serde_json::json!({
            "graph": format!("{graph:016x}"),
            "index": index,
            "part": format!("{part:?}"),
        })).collect::<Vec<_>>(),
        "inconsistent": p.inconsistent.iter().map(|i| serde_json::json!({
            "op": i.op,
            "graph": format!("{:016x}", i.graph),
            "index": i.index,
            "kernel": i.kernel,
            "declared": format!("{:?}", i.declared),
            "read": i.read.map(|r| format!("{r:?}")),
            "weight": i.weight.map(|w| format!("{w:?}")),
        })).collect::<Vec<_>>(),
    })
}

/// A measured value or a bound as the check table prints it: a whole number as one, a value of
/// ordinary size in fixed notation, a very small or very large one in scientific notation (the
/// branches below hold the cut-offs and the digits).
#[cfg(any(test, not(target_os = "macos")))]
fn check_number(v: f64) -> String {
    if v.fract() == 0.0 && v.abs() < 1e9 {
        format!("{v:.0}")
    } else if (1e-3..1e3).contains(&v.abs()) {
        format!("{v:.6}")
    } else {
        format!("{v:.3e}")
    }
}

/// The table's name for a model file: its file name, which is what the tolerance rows are keyed
/// by.
#[cfg(any(test, not(target_os = "macos")))]
fn table_name(gguf: &Path) -> anyhow::Result<&str> {
    gguf.file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| anyhow!("`{}` has no file name", gguf.display()))
}

/// What `infr tune check` says of a model with no row: which name was looked up, that nothing
/// was scored, the models that do have rows, and how a row is made.
#[cfg(any(test, not(target_os = "macos")))]
fn no_row_error(table: &str) -> anyhow::Error {
    let mut models: Vec<&str> = infr_llama::tolerance::TABLE
        .iter()
        .map(|e| e.model)
        .filter(|m| m.ends_with(".gguf"))
        .collect();
    models.dedup();
    anyhow!(
        "the GPU tolerance table has no row for `{table}` (rows are keyed by the GGUF file \
         name), so nothing was scored and this is not a pass. Models with rows: {}. A row is \
         measured, not guessed: docs/testing/gpu-tolerance.md (\"The table\", \"Running it\") has the \
         procedure (`measure_gpu_tolerance` on each device, then a row and its planted-bug runs).",
        models.join(", ")
    )
}

/// The GGUF file name a model argument resolves to, without downloading any blobs: a path's own,
/// a cached model's (the hub store's own lookup, the one `infr_hub::ensure` tries before it
/// pulls), an explicit `.gguf` selector's, or — for an uncached `org/repo[:QUANT]` ref — the
/// file `lookup` picks from the hub's repo listing.
#[cfg(any(test, not(target_os = "macos")))]
fn name_without_fetching(
    model: &str,
    lookup: impl FnOnce(&infr_hub::ModelRef) -> infr_core::error::Result<String>,
) -> anyhow::Result<Option<String>> {
    let file_name = |p: &Path| Some(p.file_name()?.to_str()?.to_string());
    let Ok(r) = infr_hub::ModelRef::parse(model) else {
        return Ok(None);
    };
    if let infr_hub::ModelRef::Path(p) = &r {
        return Ok(file_name(p));
    }
    let cached = infr_hub::Store::discover()
        .ok()
        .and_then(|store| store.resolve(&r).ok().flatten());
    if let Some(p) = cached {
        return Ok(file_name(&p));
    }
    if let infr_hub::ModelRef::Repo { sel: Some(sel), .. } = &r
        && sel.to_ascii_lowercase().ends_with(".gguf")
    {
        return Ok(file_name(Path::new(sel)));
    }
    lookup(&r)
        .map(Some)
        .with_context(|| format!("resolving `{model}`"))
}

/// The model file to score and its gate runs. A model with no row is refused before `fetch`
/// (which may download it) by resolving its GGUF file name without downloading any blobs
/// ([`name_without_fetching`]), and checked again on the resolved file afterwards.
#[cfg(any(test, not(target_os = "macos")))]
fn target(
    model: &str,
    lookup: impl FnOnce(&infr_hub::ModelRef) -> infr_core::error::Result<String>,
    fetch: impl FnOnce(&str) -> anyhow::Result<PathBuf>,
) -> anyhow::Result<(PathBuf, Vec<(&'static str, PathClass)>)> {
    if let Some(name) = name_without_fetching(model, lookup)?
        && gate::runs_for(&name).is_none()
    {
        return Err(no_row_error(&name));
    }
    let gguf = fetch(model)?;
    let table = table_name(&gguf)?;
    let runs = gate::runs_for(table).ok_or_else(|| no_row_error(table))?;
    Ok((gguf, runs))
}

/// `infr tune check --against cpu-reference`: the tolerance gate's evaluation
/// (`infr_llama::tolerance::gate::check`, the function the `gpu_seam_tolerance_*` tests call) on
/// one model and the selected Vulkan device, under the configuration this invocation resolved,
/// so a tuning override given by `--set`, `INFR_TUNE` or a tuning file is in effect in every run.
#[cfg(not(target_os = "macos"))]
pub fn run(model: &str, json: bool, cfg: &Arc<Config>) -> anyhow::Result<()> {
    ensure_vulkan_backend(cfg)?;
    let (gguf, runs) = target(model, infr_hub::resolve_file_name, |m| {
        Ok(resolve(m, cfg)?.0)
    })?;
    let table = table_name(&gguf)?;
    let (device, tune_hash) = {
        let be = tune_backend(cfg)?;
        let report = be.tuning_report();
        let index = infr_vulkan::VulkanBackend::enumerate_devices(cfg)
            .context("listing the Vulkan devices")?
            .into_iter()
            .find(|d| d.is_default_pick)
            .map_or_default(|d| format!("Vulkan{} ", d.index));
        (format!("{index}{}", report.device.name), report.hash())
    };
    // The GGUF's own vocabulary, never a `tokenizer.json` beside it: the rows were measured on
    // the prompts as the embedded tokenizer splits them. The reference is loaded under the
    // shipped defaults, so nothing this invocation sets (a KV format, say) moves it; the device
    // runs under everything it sets.
    let load = |ecfg: Arc<Config>| -> anyhow::Result<gate::Case> {
        gate::Case::of_model(infr_llama::SeamModel::load_with(&gguf, None, ecfg)?)
    };
    let reference = load(Arc::new(Config::default()))?;
    // Stamped from the loaded model's own descriptors and checked before the verdict is
    // reported: a file that changes in between would be scored as a device out of tolerance, or
    // as one within it.
    let watch = reference.model.weight_watch()?;
    let case = load(Arc::clone(cfg))?;
    let case_watch = case.model.weight_watch()?;
    let identity = FileIdentity::of(&case.model);
    gate::check_file(table, &identity).map_err(|e| {
        anyhow!("{e}. Rows are found by file name only; nothing was scored and this is not a pass")
    })?;
    let mut report = CheckReport {
        row: table.to_string(),
        file: gguf.clone(),
        identity,
        device,
        tune_hash,
        runs: Vec::new(),
        greedy: Vec::new(),
        failures: Vec::new(),
        not_exercised: Vec::new(),
    };
    tracing::info!(
        "checking {} on {} (tune:{}) against the CPU reference: {} configurations on {} \
         prompts, then the greedy check",
        gguf.display(),
        report.device,
        report.tune_hash,
        runs.len(),
        case.prompts.len()
    );
    tracing::info!(
        "the rows of `{table}` were found by {ROW_MATCH} only, and no check ties them to this \
         file's contents beyond its kind of weights; the file says: {}",
        report.identity_text()
    );
    let verdict = gate::check(table, table, &reference, &case, &runs, &mut |e| match e {
        Event::Time { .. } => tracing::info!("{e}"),
        // Every prompt's values: diagnostics, off by default.
        Event::Values(_) => tracing::debug!("{e}"),
    })?;
    watch.check()?;
    case_watch.check()?;
    let class = |c: PathClass| format!("{c:?}");
    report.runs = verdict
        .forced
        .runs
        .iter()
        .map(|r| CheckSection {
            config: r.name.clone(),
            class: class(r.class),
            overridden: r.overridden.clone(),
            checks: r
                .checks()
                .into_iter()
                .map(|(phase, c)| (phase.to_string(), c))
                .collect(),
            precision: r.precision.clone(),
        })
        .collect();
    report.greedy = verdict
        .greedy
        .runs
        .iter()
        .map(|r| CheckSection {
            config: r.name.clone(),
            class: class(r.class),
            // The greedy check runs a configuration the forced runs ran too.
            overridden: verdict
                .forced
                .runs
                .iter()
                .find(|f| f.name == r.name)
                .map_or_default(|f| f.overridden.clone()),
            checks: r
                .checks()
                .into_iter()
                .map(|c| ("tokens".to_string(), c))
                .collect(),
            precision: Some(r.precision.clone()),
        })
        .collect();
    report.failures = verdict.failures();
    report.not_exercised = verdict.not_exercised();
    if json {
        // print-ok: program OUTPUT — the `infr tune check --json` document.
        println!("{}", serde_json::to_string_pretty(&report.json())?);
    } else {
        // print-ok: program OUTPUT — the `infr tune check` table.
        print!("{}", report.text());
    }
    if report.pass() {
        Ok(())
    } else {
        Err(OutOfTolerance.into())
    }
}

#[cfg(test)]
#[path = "tune_check/tune_check_tests.rs"]
mod tests;
