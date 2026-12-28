//! `infr compare`: the infr-vs-llama.cpp comparison harness. This module owns the coding-agent
//! scenarios and the `ModelBench` harness that runs `infr bench` and `llama-bench` with matched
//! flags; its modules own the `--sweep` survey, the standard set and the MTP and diffusion-gemma
//! arms.

use super::*;

mod cells;
mod diffusion;
mod mtp;
mod reps;
mod restore;
mod standard;
mod stop;
mod sweep;

use cells::{Cell, fmt_ratio, fmt_ts, parse_turn};
use diffusion::dg_compare_measure;
use mtp::{mtp_speedup, should_compare_mtp};
use reps::{
    Figure, Rep, Run, depth_note, infr_reps, llama_reps, measure, ratio, ratio_text, rep_secs,
    rule_note, slow_note,
};
use restore::{restore_ms, run_timing_stderr};
pub use standard::{StandardOpts, cmd_compare_standard};
use stop::Stop;
pub use sweep::cmd_compare_sweep;

/// The global `--config` / `--set` flags this invocation was given, spelled for a child `infr`.
///
/// `infr compare` measures infr by running `infr bench` as a child process, which resolves its own
/// configuration: without these it would be measured under defaults while the diffusion arm, run
/// in-process, used the full configuration — rows of one comparison under different settings. The
/// environment (`INFR_*`) and the discovered config file are inherited already; only the flags are
/// not.
pub fn global_flag_args(overrides: &ConfigOverrides) -> Vec<std::ffi::OsString> {
    let mut args = Vec::new();
    if let Some(path) = &overrides.config_path {
        args.push("--config".into());
        args.push(path.clone().into_os_string());
    }
    for set in &overrides.sets {
        args.push("--set".into());
        args.push(set.into());
    }
    args
}

fn compare_infr_dev(dev: &str) -> &str {
    if dev.eq_ignore_ascii_case("MTL0") {
        "metal"
    } else {
        dev
    }
}

/// Turn a model spec (such as `org/repo:Q4_K_M` or a local path) into a filename-safe tag on
/// Linux, macOS and Windows.
fn sanitize_model_name(model: &str) -> String {
    let s: String = model
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') {
                c
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = s.trim_matches(['-', '.']);
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Derive a per-model `prof.out` path from the configured `base`: `<stem>-<sanitized>.<ext>`,
/// preserving the parent directory and any extension.
fn child_prof_out(base: &Path, model: &str) -> PathBuf {
    let Some(stem) = base.file_stem() else {
        return base.to_path_buf();
    };
    let mut name = stem.to_os_string();
    name.push("-");
    name.push(sanitize_model_name(model));
    if let Some(ext) = base.extension() {
        name.push(".");
        name.push(ext);
    }
    base.with_file_name(name)
}

/// How much of a failed `infr bench` child's stderr its compare cell reports: the end, where the
/// error is, rather than every log line before it.
const BENCH_STDERR_LINES: usize = 5;

/// The llama.cpp KV cache flags `-ctk` / `-ctv` for `cfg`'s configured KV formats, forwarded to
/// `llama-bench` and the `llama-cli` / `llama-diffusion-cli` arms.
///
/// Unset and `f16` add nothing: f16 is llama.cpp's own default. A format llama.cpp's KV cache
/// cannot hold (the infr-only TurboQuant types) is refused by name instead of passed as an invalid
/// `-ctk`/`-ctv` value. Forwarding the configured format does not guarantee both tools run the
/// same cache: `infr` can still fall back to `f16` where a model or backend gates a mixed or
/// non-f16 cache (Metal mixed `q8_0`/`f16`, MLA), and the `--standard` provenance records each
/// tool's actual KV formats (`kv_k`/`kv_v` for `infr`, `type_k`/`type_v` for llama.cpp).
fn llama_kv_flags(cfg: &Config) -> anyhow::Result<Vec<&'static str>> {
    use infr_core::DType;
    let mut flags = Vec::new();
    for (key, flag, dt) in [
        ("kv.type_k", "-ctk", cfg.kv.type_k),
        ("kv.type_v", "-ctv", cfg.kv.type_v),
    ] {
        let Some(dt) = dt else { continue };
        let spelling = match dt {
            DType::F16 => continue,
            DType::F32 => "f32",
            DType::Bf16 => "bf16",
            DType::Q8_0 => "q8_0",
            DType::Q4_0 => "q4_0",
            DType::Q4_1 => "q4_1",
            DType::Q5_0 => "q5_0",
            DType::Q5_1 => "q5_1",
            DType::Iq4Nl => "iq4_nl",
            other => anyhow::bail!(
                "{key}: llama-bench has no KV cache format for `{}`",
                infr_core::decode_spec::block_spec(other).name
            ),
        };
        flags.push(flag);
        flags.push(spelling);
    }
    Ok(flags)
}

/// One model's infr-vs-llama.cpp bench harness: resolves the shared model ref once and shells
/// out to `infr bench --json` / `llama-bench -o json` with MATCHED flags. Both the deep
/// coding-agent scenarios (`cmd_compare`) and the multi-model survey (`cmd_compare_sweep`) run
/// through this, so both tools share one harness and the requested flags.
struct ModelBench {
    exe: PathBuf,
    model: String,
    /// The resolved local GGUF path — `llama-cli`'s MTP arm shells the binary directly (no
    /// `llama-bench` JSON plumbing for spec decode: `llama-bench` doesn't run spec at all), so it
    /// needs a real `-m <path>` regardless of whether `model` was an `-hf` ref.
    gguf_path: PathBuf,
    /// Sidecar tokenizer.json beside the GGUF, if any — DG's compare arm (`dg_infr`) loads the
    /// model in-process (`dg_bench_run`) rather than shelling out, so it needs this the same way
    /// `cmd_bench`/`cmd_run` do (see `resolve`'s doc comment).
    tok_path: Option<PathBuf>,
    /// arch=diffusion-gemma (`docs/models/diffusion-gemma.md`): gates the DG rows in
    /// `cmd_compare`/`cmd_compare_sweep` — no upstream-merged `llama-bench` support exists for
    /// this arch, so it takes a completely different pair of measurement paths (`dg_infr` +
    /// `llama_diffusion`) instead of the standard `infr`/`llama` pp/tg arms.
    is_dg: bool,
    llama_model_args: Vec<std::ffi::OsString>,
    llama_bench: String,
    dev: String,
    ngl: usize,
    threads: usize,
    /// `-r`: the counted reps a run has at least ([`reps`]).
    reps: usize,
    ubatch: usize,
    /// The resolved process configuration: [`dg_infr`](Self::dg_infr) runs `dg_bench_run`
    /// in-process using it, and [`bench_command`](Self::bench_command) reads `prof.out` from it to
    /// give each child `infr bench` its own per-model profile path.
    cfg: Arc<Config>,
    /// This invocation's `--config` / `--set` flags ([`global_flag_args`]), handed to every
    /// `infr bench` child so it measures under the same configuration as the in-process arm.
    globals: Vec<std::ffi::OsString>,
    /// Asked before every run this harness starts ([`stop`]).
    stop: Stop,
}

impl ModelBench {
    #[expect(
        clippy::too_many_arguments,
        reason = "one parameter per `infr compare` setting"
    )]
    fn new(
        model: &str,
        dev: &str,
        ngl: usize,
        threads: usize,
        reps: usize,
        ubatch: usize,
        llama_bench: &str,
        cfg: Arc<Config>,
        globals: &[std::ffi::OsString],
    ) -> anyhow::Result<Self> {
        let exe = std::env::current_exe().context("locating the infr binary")?;
        // infr and llama.cpp share the HF Hub cache and the same `org/repo:quant` ref grammar, so
        // hand BOTH tools the same reference: `infr bench` takes `model` verbatim, and llama-bench
        // gets the matching `-hf`/`--hf-file` (or `-m` for a local path). Pull once up front so
        // `--offline` holds.
        let (resolved, tok_path) = resolve(model, &cfg)?;
        // diffusion-gemma (docs/models/diffusion-gemma.md): the arch's PR isn't merged into
        // mainline llama.cpp, so `llama-bench` can't run it — but the reference fork at
        // `~/Projects/mxaddict/llama.cpp-dg` builds `llama-diffusion-cli`, which IS a usable
        // oracle (see `ModelBench::llama_diffusion`/`llama_diffusion_cli_path`). `is_dg` routes
        // `cmd_compare`/`cmd_compare_sweep` to the DG-shaped measurement pair instead of bailing.
        // Not an error here: the model stays an entry of the result.
        let is_dg = infr_llama::diffusion::is_diffusion_gemma(&resolved).unwrap_or_else(|e| {
            tracing::warn!(
                "no diffusion-gemma measurement: {:#}",
                anyhow::Error::from(e)
            );
            false
        });
        let llama_model_args: Vec<std::ffi::OsString> = match infr_hub::ModelRef::parse(model)? {
            infr_hub::ModelRef::Repo { repo, sel } => {
                let mut a: Vec<std::ffi::OsString> = vec!["--offline".into()];
                match sel {
                    None => a.extend(["-hf".into(), repo.into()]),
                    Some(s) if s.to_lowercase().ends_with(".gguf") => a.extend([
                        "--hf-repo".into(),
                        repo.into(),
                        "--hf-file".into(),
                        s.into(),
                    ]),
                    Some(s) => a.extend(["-hf".into(), format!("{repo}:{s}").into()]),
                }
                a
            }
            infr_hub::ModelRef::Path(_) => {
                vec!["-m".into(), resolved.clone().into()]
            }
        };
        Ok(Self {
            exe,
            model: model.to_string(),
            gguf_path: resolved,
            tok_path,
            is_dg,
            llama_model_args,
            llama_bench: llama_bench.to_string(),
            dev: dev.to_string(),
            ngl,
            threads,
            reps,
            ubatch,
            cfg,
            globals: globals.to_vec(),
            stop: Stop::latch(),
        })
    }

    /// Run `infr bench --json` and return the parsed row object (`[{"avg_ts": .., ..}]`'s first
    /// element) — shared by [`infr`](Self::infr) (`reps_ts`) and [`infr_mtp`](Self::infr_mtp)
    /// (`mtp_ts`), so both read one shelled-out call's worth of plumbing. `reps` is the child's
    /// `-r`.
    fn infr_json(&self, reps: usize, args: &[&str]) -> anyhow::Result<serde_json::Value> {
        let out = self
            .bench_command(reps, args)
            .output()
            .context("running `infr bench`")?;
        // A failed child is that cell's error, with what it said: reading its (empty) stdout as
        // JSON instead reported only "parsing infr bench output" and threw the cause away.
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            let tail: Vec<&str> = stderr
                .trim_end()
                .lines()
                .rev()
                .take(BENCH_STDERR_LINES)
                .collect();
            anyhow::bail!(
                "`infr bench` failed ({}): {}",
                out.status,
                tail.into_iter().rev().collect::<Vec<_>>().join("\n")
            );
        }
        serde_json::from_slice(&out.stdout).with_context(|| {
            format!(
                "parsing infr bench output: {}",
                String::from_utf8_lossy(&out.stdout)
            )
        })
    }

    /// The `infr bench --json` child [`infr_json`](Self::infr_json) runs: this invocation's global
    /// flags, then the bench arguments matched to the llama.cpp arm.
    ///
    /// When `prof.out` is configured, each child gets a per-model path via `--set prof.out=...`
    /// (replacing any inherited `--set prof.out=...` so the child does not reject a duplicate
    /// `--set` key). That keeps a multi-model `--sweep` — including one with an in-process
    /// diffusion-gemma parent — from overwriting earlier models' profiles.
    fn bench_command(&self, reps: usize, args: &[&str]) -> std::process::Command {
        let mut c = std::process::Command::new(&self.exe);
        if let Some(base) = &self.cfg.prof.out {
            let mut i = 0;
            while i < self.globals.len() {
                if self.globals[i] == "--config" {
                    c.arg(&self.globals[i]);
                    if let Some(val) = self.globals.get(i + 1) {
                        c.arg(val);
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if self.globals[i] == "--set"
                    && let Some(val) = self.globals.get(i + 1)
                    && val
                        .to_str()
                        .and_then(|s| s.split_once('='))
                        .is_some_and(|(k, _)| k.trim() == "prof.out")
                {
                    i += 2;
                    continue;
                }
                if self.globals[i]
                    .to_str()
                    .and_then(|s| s.strip_prefix("--set="))
                    .and_then(|s| s.split_once('='))
                    .is_some_and(|(k, _)| k.trim() == "prof.out")
                {
                    i += 1;
                    continue;
                }
                c.arg(&self.globals[i]);
                i += 1;
            }
            let mut set_arg = std::ffi::OsString::from("prof.out=");
            set_arg.push(child_prof_out(base, &self.model));
            c.arg("--set").arg(set_arg);
        } else {
            c.args(&self.globals);
        }
        c.arg("bench")
            .arg(&self.model)
            .args(["-r", &reps.to_string()]);
        c.args([
            "--ngl",
            &self.ngl.to_string(),
            "--dev",
            compare_infr_dev(&self.dev),
        ]);
        if self.threads > 0 {
            c.args(["-t", &self.threads.to_string()]);
        }
        if self.ubatch > 0 {
            c.args(["-u", &self.ubatch.to_string()]);
        }
        c.args(args).arg("--json");
        c
    }

    /// Whether llama-bench's restore before each rep of `cell` is read and matched: a cell at
    /// depth on a Vulkan device.
    fn matches_restore(&self, cell: &Cell) -> bool {
        cell.depth > 0 && reads_restore(&self.dev, self.ngl)
    }

    /// Both tools on `cell`, each once: llama.cpp first where its restore is matched, so that
    /// infr's reps can pause as long, else infr first. With `retry`, a tool that fails is run
    /// once more, the warning naming the cell by it.
    fn measure_both(&self, cell: &Cell, retry: Option<&str>) -> (anyhow::Result<Run>, Option<Run>) {
        // A cold card can flub the device start of the first process after an idle while.
        const RETRY_DELAY: std::time::Duration = std::time::Duration::from_secs(3);
        let llama = || {
            let mut run = self.llama(cell);
            if run.is_none()
                && let Some(name) = retry
                && !self.stop.requested()
            {
                tracing::warn!("llama-bench failed ({name}), retrying once");
                self.stop.sleep(RETRY_DELAY);
                run = self.llama(cell);
            }
            run
        };
        let infr = |pause_ms| {
            let mut run = self.infr(cell, pause_ms);
            if let Err(e) = &run
                && let Some(name) = retry
                && !self.stop.requested()
            {
                tracing::warn!("infr bench failed ({name}), retrying once: {e:#}");
                self.stop.sleep(RETRY_DELAY);
                run = self.infr(cell, pause_ms);
            }
            run
        };
        if self.matches_restore(cell) {
            let llama = llama();
            let infr = infr(llama.as_ref().and_then(Run::pause_ms));
            (infr, llama)
        } else {
            let infr = infr(None);
            (infr, llama())
        }
    }

    /// The `infr bench` arguments of `cell`, its reps pausing `pause_ms` each.
    fn infr_cell_args(&self, cell: &Cell, pause_ms: Option<f64>) -> Vec<String> {
        let mut args = cell.infr_args();
        if let Some(ms) = pause_ms {
            args.extend(["--rep-pause-ms".to_string(), format!("{ms:.1}")]);
        }
        args
    }

    /// Measure `cell` with `infr bench` (this binary): the counted reps of its row. Its own
    /// `avg_ts` counts every rep, so it is not read.
    fn infr(&self, cell: &Cell, pause_ms: Option<f64>) -> anyhow::Result<Run> {
        let args = self.infr_cell_args(cell, pause_ms);
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        measure("infr", cell, self.reps, &self.stop, |n| {
            let v = self.infr_json(n, &args)?;
            infr_reps(cell, &v[0], n).map_err(|e| anyhow::anyhow!("infr bench: {e}"))
        })
        .map(|run| run.with_pause(pause_ms))
    }

    /// Measure `cell` with `llama-bench`, `None` (and why, in the log) where there is no figure.
    fn llama(&self, cell: &Cell) -> Option<Run> {
        let mut pause_ms = None;
        measure("llama-bench", cell, self.reps, &self.stop, |n| {
            let (reps, restored) = self.llama_once(cell, n)?;
            pause_ms = restored;
            anyhow::Ok(reps)
        })
        .map(|run| run.with_pause(pause_ms))
        .map_err(|e| tracing::warn!("{e:#}"))
        .ok()
    }

    /// Run `llama-bench` once; where [`matches_restore`](Self::matches_restore), with
    /// `--progress`, keeping when each of its lines came ([`restore_ms`]).
    fn llama_output(
        &self,
        cell: &Cell,
        mut cmd: std::process::Command,
    ) -> std::io::Result<(std::process::Output, Vec<(std::time::Duration, String)>)> {
        if !self.matches_restore(cell) {
            return Ok((cmd.output()?, Vec::new()));
        }
        cmd.arg("--progress");
        run_timing_stderr(&mut cmd)
    }

    /// One `llama-bench -o json` run of `n` reps, its row picked by (n_prompt, n_gen): -pg adds
    /// extra rows.
    fn llama_once(&self, cell: &Cell, n: usize) -> anyhow::Result<(Vec<Rep>, Option<f64>)> {
        let (np, ng) = cell.prompt_gen();
        let args = cell.llama_args();
        let args: Vec<&str> = args.iter().map(String::as_str).collect();
        let cmd = self
            .llama_command(n, &args)
            .with_context(|| format!("llama-bench flags (np={np} ng={ng})"))?;
        let (out, lines) = self
            .llama_output(cell, cmd)
            .with_context(|| format!("running `{}` (np={np} ng={ng})", self.llama_bench))?;
        let rows: serde_json::Value = serde_json::from_slice(&out.stdout).map_err(|_| {
            anyhow::anyhow!(
                "llama-bench failed (np={np} ng={ng}): {}",
                String::from_utf8_lossy(&out.stderr).trim()
            )
        })?;
        let row = rows.as_array().and_then(|rows| {
            rows.iter().find(|r| {
                r["n_prompt"].as_u64() == Some(np as u64) && r["n_gen"].as_u64() == Some(ng as u64)
            })
        });
        let row =
            row.with_context(|| format!("llama-bench printed no row for np={np} ng={ng}: {rows}"))?;
        let reps = llama_reps(row, n)
            .map_err(|e| anyhow::anyhow!("llama-bench (np={np} ng={ng}): {e}"))?;
        let pause_ms = restore_ms(&lines, &rep_secs(&reps));
        Ok((reps, pause_ms))
    }

    /// The `llama-bench -o json` child [`llama`](Self::llama) runs: this harness's model, device,
    /// repetitions and configured KV cache formats, then the bench arguments matched to the infr
    /// arm.
    fn llama_command(&self, reps: usize, args: &[&str]) -> anyhow::Result<std::process::Command> {
        use std::process::Command;
        let mut c = Command::new(&self.llama_bench);
        c.args(&self.llama_model_args);
        c.args([
            "-ngl",
            &self.ngl.to_string(),
            "-dev",
            &self.dev,
            "-fa",
            "auto",
            "-r",
            &reps.to_string(),
            "-o",
            "json",
        ]);
        if self.threads > 0 {
            c.args(["-t", &self.threads.to_string()]);
        }
        if self.ubatch > 0 {
            c.args(["-ub", &self.ubatch.to_string()]);
        }
        c.args(llama_kv_flags(&self.cfg)?);
        c.args(args);
        Ok(c)
    }
}

/// What a row of `infr compare` or `--sweep` says of its two figures: infr, llama.cpp, their
/// ratio and each tool's first rep.
fn figure_cells(i: &anyhow::Result<Figure>, l: Option<&Figure>) -> [String; 5] {
    let is = i.as_ref().map_or_else(|_| "ERR".into(), Figure::text);
    let ls = l.map_or_else(|| "NA".into(), Figure::text);
    let ratio = ratio_text(ratio(i.as_ref().ok(), l));
    let ifirst = i.as_ref().map_or_else(|_| "-".into(), Figure::first_text);
    let lfirst = l.map_or_else(|| "-".into(), Figure::first_text);
    [is, ls, ratio, ifirst, lfirst]
}

/// One row of [`cmd_compare`]'s tables: the figures, their ratio and each tool's first rep. A
/// failed infr run is `ERR` in its cell, and what it said goes to the log: the cell has no room
/// for it. A row that is not comparable says why at its end ([`slow_suffix`]).
fn compare_row(label: &str, i: anyhow::Result<Figure>, l: Option<Figure>) -> String {
    if let Err(e) = &i {
        tracing::warn!("infr bench failed ({label}): {e:#}");
    }
    let why = slow_suffix(&i, l.as_ref());
    let [is, ls, ratio, ifirst, lfirst] = figure_cells(&i, l.as_ref());
    format!("{label:<17} | {is:>10} | {ls:>10} | {ratio:>10} | {ifirst:>10} | {lfirst:>11}{why}")
}

/// What follows a row of `infr compare` or `--sweep` that has no ratio for its slow reps, whose
/// column has no room to say so.
fn slow_suffix(i: &anyhow::Result<Figure>, l: Option<&Figure>) -> String {
    slow_note(i.as_ref().ok(), l).map_or_else(String::new, |why| format!("  {why}"))
}

fn print_compare_row(label: String, i: anyhow::Result<Figure>, l: Option<Figure>, note: &str) {
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{}{note}", compare_row(&label, i, l));
}

/// Whether llama-bench's restore is read off its run and matched at depth, on this device.
fn reads_restore(dev: &str, ngl: usize) -> bool {
    ngl > 0 && dev.to_ascii_lowercase().starts_with("vulkan")
}

/// What a row says of its rep pause, where the cell's restore is matched.
fn pause_note(matched: bool, pause_ms: Option<f64>) -> String {
    match (matched, pause_ms) {
        (false, _) => String::new(),
        (true, Some(ms)) => format!("  rep pause {ms:.1} ms"),
        (true, None) => "  rep pause not read".to_string(),
    }
}

/// Compare infr vs llama.cpp on coding-agent-shaped workloads. Shells out to `infr bench` (this
/// same binary) and `llama-bench` with matching flags, so both run the SAME model + GPU under one
/// driver. Scenarios (the target workload, a coding agent):
///   • CONTEXT LOAD — cold prefill of a repo/file dump (pp at each ctx size)
///   • REPLY @depth — decode a `gen_tokens`-token reply with a session already in context (tg @ depth)
///   • SESSION TURN — ingest P then generate G at session depth (pg, the realistic per-turn unit)
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per `infr compare` setting"
)]
pub fn cmd_compare(
    model: &str,
    dev: &str,
    ngl: usize,
    threads: usize,
    reps: usize,
    ubatch: usize,
    ctx: &[usize],
    gen_tokens: usize,
    turns: &[String],
    llama_bench: &str,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> anyhow::Result<()> {
    anyhow::ensure!(reps > 0, "-r needs at least one repetition");
    // Parsed before anything is loaded or run: a typo must not cost the cells before it.
    let turns = turns
        .iter()
        .map(|t| Ok((t, parse_turn(t)?)))
        .collect::<anyhow::Result<Vec<_>>>()?;
    // Also before resolving the model: a KV format llama-bench cannot hold refuses the run up front.
    llama_kv_flags(cfg)?;
    let mb = ModelBench::new(
        model,
        dev,
        ngl,
        threads,
        reps,
        ubatch,
        llama_bench,
        cfg.clone(),
        globals,
    )?;
    let infr_b = |cell: Cell| mb.infr(&cell, None).map(|r| Figure::of(&[r]));
    let llama_b = |cell: Cell| mb.llama(&cell).map(|r| Figure::of(&[r]));
    let row = |cell: Cell| {
        if mb.stop.requested() {
            return;
        }
        let (infr, llama) = mb.measure_both(&cell, None);
        let pause_ms = llama.as_ref().and_then(Run::pause_ms);
        print_compare_row(
            cell.label(),
            infr.map(|r| Figure::of(&[r])),
            llama.map(|r| Figure::of(&[r])),
            &pause_note(mb.matches_restore(&cell), pause_ms),
        );
    };

    let model_name = Path::new(model)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(model);
    let ub_s = if ubatch > 0 {
        ubatch.to_string()
    } else {
        "tool-default".into()
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("\nmodel: {model_name}   reps: {reps}   ubatch: {ub_s}");
    // print-ok: program OUTPUT — the line that explains the tables' figures.
    println!("{}", rule_note());

    let hdr = |title: &str| {
        if mb.stop.requested() {
            return;
        }
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "\n{title:<17} | {:>10} | {:>10} | {:>10} | {:>10} | {:>11}",
            "infr", "llama.cpp", "infr/llama", "infr 1st", "llama 1st"
        );
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "{:-<18}+{:-<12}+{:-<12}+{:-<12}+{:-<12}+{:-<12}",
            "", "", "", "", "", ""
        );
    };

    // diffusion-gemma: entirely different measurement shape (no upstream llama-bench
    // support for this arch — see `ModelBench::is_dg`'s doc comment), so it skips every AR
    // scenario below (CONTEXT LOAD / REPLY @depth / MTP / SHORT TURN / TURN all assume a
    // prefill-then-decode AR turn shape DG doesn't have) and returns after its own two rows.
    if mb.is_dg {
        if mb.stop.requested() {
            warn_stopped();
            return Ok(());
        }
        hdr("DIFFUSION-GEMMA DECODE"); // entropy-bound block-diffusion decode, fixed -n 256
        let (infr, llama) = dg_compare_measure(&mb);
        let infr_steps = infr.as_ref().ok().map(|r| r.steps);
        let infr_e2e = infr.as_ref().ok().map(|r| r.gen_ts);
        print_compare_row(
            "dg-step".to_string(),
            infr.map(|r| Figure::plain(r.parallel_ts)),
            llama.as_ref().map(|r| Figure::plain(r.step_ts)),
            "",
        );
        let fmt_st = |ts: Option<f64>, st: Option<f64>| match (ts, st) {
            (Some(t), Some(s)) => format!("{t:.1} t/s @ {s:.0} steps"),
            _ => "-".into(),
        };
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "  dg-e2e (informational — step counts differ, not apples-to-apples): infr {}   llama {}",
            fmt_st(infr_e2e, infr_steps),
            fmt_st(
                llama.as_ref().map(|r| r.e2e_ts),
                llama.as_ref().map(|r| r.steps)
            ),
        );
        if mb.stop.requested() {
            warn_stopped();
        }
        return Ok(());
    }

    hdr("CONTEXT LOAD"); // cold prefill of a repo/file dump
    for &n in ctx {
        row(Cell::pp(n, 0));
    }

    hdr("REPLY @depth"); // decode a reply with a session already in context
    for &d in ctx {
        row(Cell::tg(gen_tokens, d));
    }

    // MTP DECODE: the self-speculative decode path against llama.cpp's. It prints infr/llama at
    // baseline tg and with MTP on, plus each tool's own mtp/base speedup, so a gap shows whether
    // infr's speculation or its baseline is the slower one.
    if should_compare_mtp(mb.has_mtp_head()) && !mb.stop.requested() {
        hdr("MTP DECODE"); // self-speculative decode: baseline tg vs MTP-spec tg, both tools
        const N: usize = 128;
        let ns = N.to_string();
        let infr_base = infr_b(Cell::tg(N, 0));
        let infr_mtp = mb.infr_mtp(&["-p", "0", "-n", &ns]);
        let llama_base = llama_b(Cell::tg(N, 0));
        let llama_mtp = mb.llama_cli_mtp(N);
        // Each tool's own speedup (mtp/base) — NOT an infr-vs-llama ratio, so computed here rather
        // than through `print_compare_row`'s ratio column (which is always infr/llama at one
        // shape).
        let infr_speedup = mtp_speedup(infr_base.as_ref().ok(), infr_mtp.as_ref().ok().copied());
        let llama_speedup = mtp_speedup(llama_base.as_ref(), llama_mtp);
        // infr-vs-llama @ baseline
        print_compare_row(Cell::tg(N, 0).label(), infr_base, llama_base, "");
        // infr-vs-llama @ MTP
        print_compare_row(
            format!("mtp{N}"),
            infr_mtp.map(Figure::plain),
            llama_mtp.map(Figure::plain),
            "",
        );
        let fmt_x = |v: Option<f64>| v.map_or_else(|| "-".into(), |v| format!("{v:.2}x"));
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "  own-tool speedup (mtp/base): infr {}   llama {}",
            fmt_x(infr_speedup),
            fmt_x(llama_speedup),
        );
    }

    // SHORT TURN — the tiny suffix prefill (m = 2..8 Linears): what a brief follow-up costs in a
    // warm multi-turn session (KV prefix reused, only the new tokens forward). This is the
    // multi-row-GEMV / spec-verify shape; 16 sits past the mrow gate (the first GEMM point) as
    // the cliff-edge reference. Cold (@0) isolates the kernels; @depth adds the attention term.
    hdr("SHORT TURN"); // tiny suffix prefill on a warm session
    for &n in &[2usize, 4, 8, 16] {
        row(Cell::pp(n, 0));
        for &d in ctx {
            row(Cell::pp(n, d));
        }
    }

    for (t, (pn, gn)) in turns {
        hdr(&format!("TURN {t}")); // ingest P then generate G at session depth
        for &d in ctx {
            row(Cell::pg(pn, gn, d));
        }
    }
    if ctx.iter().any(|&d| d > 0) {
        // print-ok: program OUTPUT — the line under the tables about their cells at depth.
        println!("\n{}", depth_note(reads_restore(dev, ngl)));
    }
    if mb.stop.requested() {
        warn_stopped();
    }
    Ok(())
}

/// What the modes without a list of their cells say on stderr when a stop cut them.
fn warn_stopped() {
    tracing::warn!("stopped: the cells not printed, and any marked ERR or NA, were not measured");
}

#[cfg(test)]
#[path = "compare/compare_tests.rs"]
mod tests;
