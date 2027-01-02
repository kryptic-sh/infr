//! `infr compare`: the infr-vs-llama.cpp comparison harness. This module owns the coding-agent
//! scenarios and the `ModelBench` harness that runs `infr bench` and `llama-bench` with matched
//! flags; its modules own the `--sweep` survey, the standard set, the run record, output writer,
//! and the MTP and diffusion-gemma arms.

use super::*;
use crate::cli::CompareFormat;
use cells::{Cell, model_dir_name, parse_turn, split_model_name};
use diffusion::DG_N_GEN;
use mtp::{mtp_speedup, should_compare_mtp};
use record::{CompareMode, ModelSummary, RunInfo, RunProbe};
#[cfg(all(test, unix))]
use reps::infr_reps;
use reps::{Figure, Rep, depth_note, rule_note};
#[cfg(test)]
use reps::{Run, llama_reps, measure, rep_secs};
#[cfg(test)]
use restore::restore_ms;
use restore::run_timing_stderr;
use runner::{BenchRunner, CellRow, DgInfrMeasure, Failure, Provenance, Side, measure_single_cell};
use serde_json::{Value, json};
pub use standard::{StandardOpts, cmd_compare_standard};
use stop::Stop;
pub use sweep::cmd_compare_sweep;
use writer::{CompareWriter, DEVICE_TABLE_HEADER};

mod cells;
mod diffusion;
mod mtp;
pub mod record;
mod reps;
mod restore;
pub mod runner;
mod standard;
mod stop;
mod sweep;
pub mod writer;

/// Build commit embedded by `infr-cli/build.rs`.
pub const BUILD_SHA: &str = env!("INFR_BUILD_SHA");
/// Crate version embedded at compile time.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Options shared across every `infr compare` mode (single-model, `--sweep`, `--standard`).
pub struct CompareOpts<'a> {
    pub dev: &'a str,
    pub ngl: usize,
    pub threads: usize,
    pub reps: usize,
    pub ubatch: usize,
    pub llama_bench: &'a str,
    pub format: CompareFormat,
    pub out_dir: Option<&'a Path>,
    pub host_label: Option<&'a str>,
    pub llama_build_type: Option<&'a str>,
}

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

/// Canonical `(model_name, quant)` pair extracted from a resolved path or user model reference.
pub fn model_name_quant(model: &str, resolved_path: &Path) -> (String, String) {
    let file = model_dir_name(resolved_path)
        .filter(|_| resolved_path.is_dir())
        .or_else(|| resolved_path.file_name()?.to_str().map(str::to_string))
        .unwrap_or_else(|| model.to_string());
    split_model_name(&file)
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
        let (resolved, tok_path) = resolve(model, &cfg)?;
        // A file that cannot be read is reported by the run that loads it.
        anyhow::ensure!(
            !matches!(infr_llama::arch::is_embedding_only(&resolved), Ok(true)),
            "`{model}` is an embedding model, which `infr compare` does not measure yet; time it \
             with `infr bench {model} -p N`"
        );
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
    /// element) — shared by [`run_infr`](Self::run_infr) (`reps_ts`) and
    /// [`infr_mtp`](Self::infr_mtp) (`mtp_ts`), so both read one shelled-out call's worth of
    /// plumbing. `reps` is the child's `-r`.
    fn infr_json(&self, reps: usize, args: &[&str]) -> anyhow::Result<Value> {
        let out = self
            .bench_command(reps, args)
            .output()
            .context("running `infr bench`")?;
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
    #[cfg(all(test, unix))]
    fn measure_both(&self, cell: &Cell, retry: Option<&str>) -> (anyhow::Result<Run>, Option<Run>) {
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

    /// Measure `cell` with `infr bench` (this binary): the counted reps of its row.
    #[cfg(all(test, unix))]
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
    #[cfg(test)]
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
    /// `--progress`, keeping when each of its lines came ([`restore::restore_ms`]).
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
    #[cfg(test)]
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
        let rows: Value = serde_json::from_slice(&out.stdout).map_err(|_| {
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

    /// The `llama-bench -o json` child [`run_llama`](Self::run_llama) runs: this harness's
    /// model, device, repetitions and configured KV cache formats, then the bench arguments matched
    /// to the infr arm.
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

impl BenchRunner for ModelBench {
    fn is_dg(&self) -> bool {
        self.is_dg
    }

    fn has_mtp_head(&self) -> bool {
        Self::has_mtp_head(self)
    }

    fn matches_restore(&self, cell: &Cell) -> bool {
        Self::matches_restore(self, cell)
    }

    fn round_order(&self, cell: &Cell) -> [cells::Tool; 4] {
        Self::round_order(self, cell)
    }

    fn stop(&self) -> &Stop {
        &self.stop
    }

    fn set_stop(&mut self, stop: Stop) {
        self.stop = stop;
    }

    fn run_infr(
        &self,
        cell: &Cell,
        reps: usize,
        pause_ms: Option<f64>,
    ) -> Result<(Vec<Rep>, Value), Failure> {
        self.standard_infr_row(cell, reps, pause_ms)
    }

    fn run_llama(
        &self,
        cell: &Cell,
        reps: usize,
    ) -> Result<(Vec<Rep>, Value, Option<f64>), Failure> {
        self.standard_llama_row(cell, reps)
    }

    fn run_infr_mtp(&self, n_gen: usize) -> anyhow::Result<f64> {
        let ns = n_gen.to_string();
        // `--mtp` is the arm that measures the head: plain `infr bench` matches `llama-bench`
        // and never loads it.
        self.infr_mtp(&["-p", "0", "-n", &ns, "--mtp"])
    }

    fn run_llama_mtp(&self, n_gen: usize) -> Option<f64> {
        self.llama_cli_mtp(n_gen)
    }

    fn run_dg_infr(&self, n_gen: usize) -> anyhow::Result<DgInfrMeasure> {
        self.dg_infr(n_gen).map(DgInfrMeasure::from)
    }

    fn run_dg_llama(&self, n_gen: usize) -> Option<diffusion::DgLlamaResult> {
        self.llama_diffusion(n_gen)
    }
}

/// Whether llama-bench's restore is read off its run and matched at depth, on this device.
fn reads_restore(dev: &str, ngl: usize) -> bool {
    ngl > 0 && dev.to_ascii_lowercase().starts_with("vulkan")
}

/// Single-model sections collected for JSON serialization and post-table Markdown summaries.
#[derive(Default)]
struct SingleSections {
    context_load: Vec<CellRow>,
    reply: Vec<CellRow>,
    mtp: Option<MtpSection>,
    short_turn: Vec<CellRow>,
    turns: Vec<(String, Vec<CellRow>)>,
    diffusion_gemma: Option<DgSection>,
}

struct MtpSection {
    base: CellRow,
    mtp: CellRow,
    infr_speedup: Option<f64>,
    llama_speedup: Option<f64>,
}

struct DgSection {
    dg_step: CellRow,
    dg_e2e: sweep::DgE2eInfo,
}

impl SingleSections {
    fn to_json(&self) -> Value {
        let mtp = self.mtp.as_ref().map(|m| {
            json!({
                "base": m.base.to_json(),
                "mtp": m.mtp.to_json(),
                "speedup": {
                    "infr": m.infr_speedup,
                    "llama_cpp": m.llama_speedup,
                },
            })
        });
        let turns: Vec<Value> = self
            .turns
            .iter()
            .map(|(t, cells)| {
                json!({
                    "turn": t,
                    "cells": cells.iter().map(CellRow::to_json).collect::<Vec<_>>(),
                })
            })
            .collect();
        let diffusion_gemma = self.diffusion_gemma.as_ref().map(|dg| {
            json!({
                "dg_step": dg.dg_step.to_json(),
                "dg_e2e": dg.dg_e2e.to_json(),
            })
        });
        json!({
            "context_load": self.context_load.iter().map(CellRow::to_json).collect::<Vec<_>>(),
            "reply": self.reply.iter().map(CellRow::to_json).collect::<Vec<_>>(),
            "mtp": mtp,
            "short_turn": self.short_turn.iter().map(CellRow::to_json).collect::<Vec<_>>(),
            "turns": turns,
            "diffusion_gemma": diffusion_gemma,
        })
    }
}

/// Run single-model `infr compare` through `runner` and `writer` (shared by production and
/// childless tests).
#[expect(
    clippy::too_many_arguments,
    reason = "shared test/production single-model compare entry point"
)]
pub fn run_single_with(
    runner: &dyn BenchRunner,
    name: &str,
    quant: &str,
    ctx: &[usize],
    gen_tokens: usize,
    turns: &[(&String, (usize, usize))],
    reps: usize,
    dev: &str,
    ngl: usize,
    run_info: &mut RunInfo,
    mut writer: CompareWriter,
) -> anyhow::Result<()> {
    let mut prov = Provenance::default();
    let mut summary = ModelSummary {
        model: name.to_string(),
        quant: quant.to_string(),
        n_ctx_train: None,
        infr: None,
        llama_cpp: None,
        rep_pauses_ms: Vec::new(),
        cell_loads: Vec::new(),
    };
    let mut sections = SingleSections::default();

    writer.md_line(DEVICE_TABLE_HEADER);

    if runner.is_dg() {
        if !runner.stop().requested() {
            let load = run_info.read_load();
            if let Some(l) = load {
                summary.cell_loads.push(l);
            }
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
                    if !runner.stop().requested() {
                        tracing::warn!("infr DG bench failed ({name}): {e:#}");
                    }
                    Side::NotRun(Failure::Error(format!("{e:#}")).reason())
                }
            };
            let llama_side = match &llama {
                Some(r) => Side::Scalar(r.step_ts),
                None => Side::NotRun("not run: unavailable".to_string()),
            };
            let step_row = CellRow::scalar(name, quant, "dg-step", load, infr_side, llama_side);
            writer.md_line(&step_row.table_row());
            let e2e = sweep::DgE2eInfo {
                model: name.to_string(),
                quant: quant.to_string(),
                infr: infr.ok().map(|r| (r.gen_ts, r.steps, r.setup_secs)),
                llama: llama.map(|r| (r.e2e_ts, r.steps)),
            };
            sections.diffusion_gemma = Some(DgSection {
                dg_step: step_row,
                dg_e2e: e2e,
            });
        }
    } else {
        for &n in ctx {
            if let Some(r) = measure_and_emit_cell(
                runner,
                name,
                quant,
                reps,
                &Cell::pp(n, 0),
                &mut prov,
                run_info,
                &mut summary,
                &mut writer,
            ) {
                sections.context_load.push(r);
            }
        }
        for &d in ctx {
            if let Some(r) = measure_and_emit_cell(
                runner,
                name,
                quant,
                reps,
                &Cell::tg(gen_tokens, d),
                &mut prov,
                run_info,
                &mut summary,
                &mut writer,
            ) {
                sections.reply.push(r);
            }
        }

        if should_compare_mtp(runner.has_mtp_head()) && !runner.stop().requested() {
            const N: usize = 128;
            let base_cell = Cell::tg(N, 0);
            if let Some(base_row) = measure_and_emit_cell(
                runner,
                name,
                quant,
                reps,
                &base_cell,
                &mut prov,
                run_info,
                &mut summary,
                &mut writer,
            ) {
                let mtp_load = run_info.read_load();
                if let Some(l) = mtp_load {
                    summary.cell_loads.push(l);
                }
                let infr_mtp = runner.run_infr_mtp(N);
                let llama_mtp = runner.run_llama_mtp(N);
                let infr_speedup = mtp_speedup(
                    Some(&base_row.infr.figure()),
                    infr_mtp.as_ref().ok().copied(),
                );
                let llama_speedup = mtp_speedup(Some(&base_row.llama.figure()), llama_mtp);

                let infr_mtp_side = match infr_mtp {
                    Ok(ts) => Side::Scalar(ts),
                    Err(e) => {
                        if !runner.stop().requested() {
                            tracing::warn!("infr mtp bench failed ({name}): {e:#}");
                        }
                        Side::NotRun(Failure::Error(format!("{e:#}")).reason())
                    }
                };
                let llama_mtp_side = match llama_mtp {
                    Some(ts) => Side::Scalar(ts),
                    None => Side::NotRun("not run: unavailable".to_string()),
                };
                let mtp_row = CellRow::scalar(
                    name,
                    quant,
                    &format!("mtp{N}"),
                    mtp_load,
                    infr_mtp_side,
                    llama_mtp_side,
                );
                writer.md_line(&mtp_row.table_row());
                sections.mtp = Some(MtpSection {
                    base: base_row,
                    mtp: mtp_row,
                    infr_speedup,
                    llama_speedup,
                });
            }
        }

        for &n in &[2usize, 4, 8, 16] {
            if let Some(r) = measure_and_emit_cell(
                runner,
                name,
                quant,
                reps,
                &Cell::pp(n, 0),
                &mut prov,
                run_info,
                &mut summary,
                &mut writer,
            ) {
                sections.short_turn.push(r);
            }
            for &d in ctx {
                if let Some(r) = measure_and_emit_cell(
                    runner,
                    name,
                    quant,
                    reps,
                    &Cell::pp(n, d),
                    &mut prov,
                    run_info,
                    &mut summary,
                    &mut writer,
                ) {
                    sections.short_turn.push(r);
                }
            }
        }

        for (t, (pn, gn)) in turns {
            let mut turn_rows = Vec::new();
            for &d in ctx {
                if let Some(r) = measure_and_emit_cell(
                    runner,
                    name,
                    quant,
                    reps,
                    &Cell::pg(*pn, *gn, d),
                    &mut prov,
                    run_info,
                    &mut summary,
                    &mut writer,
                ) {
                    turn_rows.push(r);
                }
            }
            sections.turns.push(((*t).clone(), turn_rows));
        }
    }

    let has_depth = !runner.is_dg() && ctx.iter().any(|&d| d > 0);
    let d_note = has_depth.then(|| depth_note(reads_restore(dev, ngl)));
    run_info.close(!runner.stop().requested(), d_note);

    if writer.format() == CompareFormat::Md {
        writer.md_lines(&run_info.render_md_runs(&[summary]));
        if let Some(note) = d_note {
            writer.md_line(&format!("\n{note}"));
        }
        writer.md_line(&format!("\n{}", rule_note()));
        if let Some(mtp) = &sections.mtp {
            let fmt_x = |v: Option<f64>| v.map_or_else(|| "-".into(), |v| format!("{v:.2}x"));
            writer.md_line(&format!(
                "  own-tool speedup (mtp/base): infr {}   llama {}",
                fmt_x(mtp.infr_speedup),
                fmt_x(mtp.llama_speedup),
            ));
        }
        if let Some(dg) = &sections.diffusion_gemma {
            writer.md_line(&dg.dg_e2e.md_line());
        }
    }

    let doc = json!({
        "run": run_info.to_json(),
        "model": name,
        "quant": quant,
        "status": if runner.stop().requested() { "stopped" } else { "ok" },
        "infr": prov.infr,
        "llama_cpp": prov.llama,
        "sections": sections.to_json(),
    });
    writer.finish(run_info, Some(&doc), runner.stop().requested())?;
    if runner.stop().requested() {
        warn_stopped();
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-cell measurement helper updating provenance, run record, and writer together"
)]
fn measure_and_emit_cell(
    runner: &dyn BenchRunner,
    name: &str,
    quant: &str,
    reps: usize,
    cell: &Cell,
    prov: &mut Provenance,
    run_info: &mut RunInfo,
    summary: &mut ModelSummary,
    writer: &mut CompareWriter,
) -> Option<CellRow> {
    if runner.stop().requested() {
        return None;
    }
    let load = run_info.read_load();
    if let Some(l) = load {
        summary.cell_loads.push(l);
    }
    let (infr, llama, _) = measure_single_cell(runner, cell, reps, None, prov, run_info, summary);
    let row = CellRow::new(
        name,
        quant,
        cell,
        runner.matches_restore(cell),
        load,
        infr,
        llama,
    );
    writer.md_line(&row.table_row());
    Some(row)
}

/// Compare infr vs llama.cpp on coding-agent-shaped workloads for a single model.
pub fn cmd_compare(
    model: &str,
    ctx: &[usize],
    gen_tokens: usize,
    turns: &[String],
    opts: &CompareOpts,
    cfg: &Arc<Config>,
    overrides: &ConfigOverrides,
) -> anyhow::Result<()> {
    anyhow::ensure!(opts.reps > 0, "-r needs at least one repetition");
    let turns = turns
        .iter()
        .map(|t| Ok((t, parse_turn(t)?)))
        .collect::<anyhow::Result<Vec<_>>>()?;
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
        CompareMode::Single,
        BUILD_SHA,
        CRATE_VERSION,
        opts.dev,
        opts.ngl,
        opts.reps,
        1,
        sweep::sweep_arm_order(opts.dev, opts.ngl),
        opts.ubatch,
        opts.threads,
        opts.llama_bench,
        opts.llama_build_type,
        probe,
    );
    let writer = CompareWriter::new(opts.format, opts.out_dir, &run_info.start_utc)?;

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
    run_single_with(
        &mb,
        &name,
        &quant,
        ctx,
        gen_tokens,
        &turns,
        opts.reps,
        opts.dev,
        opts.ngl,
        &mut run_info,
        writer,
    )
}

/// What the modes without a list of their cells say on stderr when a stop cut them.
fn warn_stopped() {
    tracing::warn!(
        "stopped: the cells not printed, and any marked error or not run, were not measured"
    );
}

#[cfg(test)]
#[path = "compare/compare_tests.rs"]
mod tests;
