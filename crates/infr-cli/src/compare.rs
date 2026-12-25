//! `infr compare`: the infr-vs-llama.cpp comparison harness. This module owns the coding-agent
//! scenarios and the `ModelBench` harness that runs `infr bench` and `llama-bench` with matched
//! flags; its modules own the `--sweep` survey, the standard set and the MTP and diffusion-gemma
//! arms.

use super::*;

mod cells;
mod diffusion;
mod mtp;
mod standard;
mod sweep;

use cells::{Cell, fmt_ratio, fmt_ts, parse_turn};
use diffusion::dg_compare_measure;
use mtp::should_compare_mtp;
pub use standard::{StandardOpts, cmd_compare_standard};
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
    reps: usize,
    ubatch: usize,
    /// The resolved process configuration: [`dg_infr`](Self::dg_infr) runs `dg_bench_run`
    /// in-process using it, and [`bench_command`](Self::bench_command) reads `prof.out` from it to
    /// give each child `infr bench` its own per-model profile path.
    cfg: Arc<Config>,
    /// This invocation's `--config` / `--set` flags ([`global_flag_args`]), handed to every
    /// `infr bench` child so it measures under the same configuration as the in-process arm.
    globals: Vec<std::ffi::OsString>,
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
        })
    }

    /// Run `infr bench --json` and return the parsed row object (`[{"avg_ts": .., ..}]`'s first
    /// element) — shared by [`infr`](Self::infr) (`avg_ts`) and [`infr_mtp`](Self::infr_mtp)
    /// (`mtp_ts`), so both read one shelled-out call's worth of plumbing.
    fn infr_json(&self, args: &[&str]) -> anyhow::Result<serde_json::Value> {
        let out = self
            .bench_command(args)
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
    fn bench_command(&self, args: &[&str]) -> std::process::Command {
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
            .args(["-r", &self.reps.to_string()]);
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

    /// Run `infr bench` (this binary) and read its single-row [{"avg_ts":X}].
    fn infr(&self, args: &[&str]) -> anyhow::Result<f64> {
        self.infr_json(args)?[0]["avg_ts"]
            .as_f64()
            .context("infr bench: missing avg_ts")
    }

    /// Run `llama-bench -o json` and pick the row matching (n_prompt, n_gen): -pg adds extra rows.
    fn llama(&self, np: usize, ng: usize, args: &[&str]) -> Option<f64> {
        let mut cmd = match self.llama_command(args) {
            Ok(cmd) => cmd,
            Err(e) => {
                tracing::warn!("llama-bench flags (np={np} ng={ng}): {e:#}");
                return None;
            }
        };
        let out = match cmd.output() {
            Ok(out) => out,
            Err(e) => {
                tracing::warn!("running `{}` (np={np} ng={ng}): {e}", self.llama_bench);
                return None;
            }
        };
        let rows: serde_json::Value = match serde_json::from_slice(&out.stdout) {
            Ok(v) => v,
            Err(_) => {
                tracing::warn!(
                    "llama-bench failed (np={np} ng={ng}): {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                );
                return None;
            }
        };
        let figure = rows.as_array().and_then(|rows| {
            rows.iter().find_map(|r| {
                let p = r["n_prompt"].as_u64()? as usize;
                let g = r["n_gen"].as_u64()? as usize;
                (p == np && g == ng).then(|| r["avg_ts"].as_f64())?
            })
        });
        if figure.is_none() {
            tracing::warn!("llama-bench printed no `avg_ts` row for np={np} ng={ng}: {rows}");
        }
        figure
    }

    /// The `llama-bench -o json` child [`llama`](Self::llama) runs: this harness's model, device,
    /// repetitions and configured KV cache formats, then the bench arguments matched to the infr
    /// arm.
    fn llama_command(&self, args: &[&str]) -> anyhow::Result<std::process::Command> {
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
            &self.reps.to_string(),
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

/// One row of [`cmd_compare`]'s tables. A failed infr run is `ERR` in its cell, and what it said
/// goes to the log: the cell has no room for it.
fn print_compare_row(label: String, i: anyhow::Result<f64>, l: Option<f64>) {
    let is = i.as_ref().map_or_else(
        |e| {
            tracing::warn!("infr bench failed ({label}): {e:#}");
            "ERR".into()
        },
        |&v| fmt_ts(v),
    );
    let ls = l.map_or_else(|| "NA".into(), fmt_ts);
    let ratio = match (i.as_ref().ok(), l) {
        (Some(&iv), Some(lv)) if lv > 0.0 => fmt_ratio(iv / lv),
        _ => "-".into(),
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{label:<17} | {is:>10} | {ls:>10} | {ratio:>8}");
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
    let infr_b = |args: &[&str]| mb.infr(args);
    let llama_b = |np: usize, ng: usize, args: &[&str]| mb.llama(np, ng, args);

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

    let hdr = |title: &str| {
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!(
            "\n{title:<17} | {:>10} | {:>10} | {:>8}",
            "infr", "llama.cpp", "infr/llama"
        );
        // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
        println!("{:-<18}+{:-<12}+{:-<12}+{:-<10}", "", "", "", "");
    };

    // diffusion-gemma: entirely different measurement shape (no upstream llama-bench
    // support for this arch — see `ModelBench::is_dg`'s doc comment), so it skips every AR
    // scenario below (CONTEXT LOAD / REPLY @depth / MTP / SHORT TURN / TURN all assume a
    // prefill-then-decode AR turn shape DG doesn't have) and returns after its own two rows.
    if mb.is_dg {
        hdr("DIFFUSION-GEMMA DECODE"); // entropy-bound block-diffusion decode, fixed -n 256
        let (infr, llama) = dg_compare_measure(&mb);
        let infr_steps = infr.as_ref().ok().map(|r| r.steps);
        let infr_e2e = infr.as_ref().ok().map(|r| r.gen_ts);
        print_compare_row(
            "dg-step".to_string(),
            infr.map(|r| r.parallel_ts),
            llama.as_ref().map(|r| r.step_ts),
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
        return Ok(());
    }

    hdr("CONTEXT LOAD"); // cold prefill of a repo/file dump
    for &n in ctx {
        let np = n.to_string();
        print_compare_row(
            Cell::pp(n, 0).label(),
            infr_b(&["-p", &np, "-n", "0"]),
            llama_b(n, 0, &["-p", &np, "-n", "0"]),
        );
    }

    hdr("REPLY @depth"); // decode a reply with a session already in context
    let g = gen_tokens.to_string();
    for &d in ctx {
        let ds = d.to_string();
        print_compare_row(
            Cell::tg(gen_tokens, d).label(),
            infr_b(&["-p", "0", "-n", &g, "-d", &ds]),
            llama_b(0, gen_tokens, &["-p", "0", "-n", &g, "-d", &ds]),
        );
    }

    // MTP DECODE: the self-speculative decode path against llama.cpp's. It prints infr/llama at
    // baseline tg and with MTP on, plus each tool's own mtp/base speedup, so a gap shows whether
    // infr's speculation or its baseline is the slower one.
    if should_compare_mtp(mb.has_mtp_head()) {
        hdr("MTP DECODE"); // self-speculative decode: baseline tg vs MTP-spec tg, both tools
        const N: usize = 128;
        let ns = N.to_string();
        let infr_base = infr_b(&["-p", "0", "-n", &ns]);
        let infr_mtp = mb.infr_mtp(&["-p", "0", "-n", &ns]);
        let llama_base = llama_b(0, N, &["-p", "0", "-n", &ns]);
        let llama_mtp = mb.llama_cli_mtp(N);
        // Each tool's own speedup (mtp/base) — NOT an infr-vs-llama ratio, so computed here rather
        // than through `print_compare_row`'s ratio column (which is always infr/llama at one
        // shape).
        let infr_speedup = match (infr_base.as_ref(), infr_mtp.as_ref()) {
            (Ok(&b), Ok(&m)) if b > 0.0 => Some(m / b),
            _ => None,
        };
        let llama_speedup = match (llama_base, llama_mtp) {
            (Some(b), Some(m)) if b > 0.0 => Some(m / b),
            _ => None,
        };
        // infr-vs-llama @ baseline
        print_compare_row(Cell::tg(N, 0).label(), infr_base, llama_base);
        // infr-vs-llama @ MTP
        print_compare_row(format!("mtp{N}"), infr_mtp, llama_mtp);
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
        let np = n.to_string();
        print_compare_row(
            Cell::pp(n, 0).label(),
            infr_b(&["-p", &np, "-n", "0"]),
            llama_b(n, 0, &["-p", &np, "-n", "0"]),
        );
        for &d in ctx {
            let ds = d.to_string();
            print_compare_row(
                Cell::pp(n, d).label(),
                infr_b(&["-p", &np, "-n", "0", "-d", &ds]),
                llama_b(n, 0, &["-p", &np, "-n", "0", "-d", &ds]),
            );
        }
    }

    for (t, (pn, gn)) in turns {
        hdr(&format!("TURN {t}")); // ingest P then generate G at session depth
        for &d in ctx {
            let ds = d.to_string();
            print_compare_row(
                Cell::pg(pn, gn, d).label(),
                infr_b(&["--pg", t, "-d", &ds]),
                llama_b(pn, gn, &["-p", "0", "-n", "0", "-pg", t, "-d", &ds]),
            );
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "compare/compare_tests.rs"]
mod tests;
