//! `infr compare`: the infr-vs-llama.cpp comparison harness. It owns the `--sweep` survey,
//! the coding-agent scenarios, and the `ModelBench` harness that runs `infr bench` and
//! `llama-bench` with matched flags.

use super::*;

mod cells;
mod standard;

use cells::{fmt_k, fmt_ratio, fmt_ts, parse_turn, Cell};
pub(crate) use standard::{cmd_compare_standard, StandardOpts};

/// Total-order comparison of two f64 ratios for the sweep's worst-first ranking. `total_cmp` never
/// panics (unlike `partial_cmp().unwrap()`) and puts any NaN at the `Greater` end, so a malformed
/// subprocess-JSON value can't abort the whole sweep summary. Ascending order = worst ratio first.
fn nan_safe_ratio_cmp(a: f64, b: f64) -> std::cmp::Ordering {
    a.total_cmp(&b)
}

/// The global `--config` / `--set` flags this invocation was given, spelled for a child `infr`.
///
/// `infr compare` measures infr by running `infr bench` as a child process, which resolves its own
/// configuration: without these it would be measured under defaults while the diffusion arm, run
/// in-process, used the full configuration — rows of one comparison under different settings. The
/// environment (`INFR_*`) and the discovered config file are inherited already; only the flags are
/// not.
pub(crate) fn global_flag_args(overrides: &ConfigOverrides) -> Vec<std::ffi::OsString> {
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

/// The recurring "where are we behind llama.cpp" survey: for EVERY model given, measure
/// pp512 (prefill), tg128 (decode) and tg64 at `--sweep-depth` on both tools, print the matrix
/// as it fills (a sweep is long — partial results beat silence), and finish with the ratios
/// ranked worst-first so the next perf target is the top of the list.
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per `infr compare` setting"
)]
pub(crate) fn cmd_compare_sweep(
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
                println!("{short:<22} {:<10} | resolve failed: {e}", "-");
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

/// `llama-cli`'s MTP arm has no JSON output (unlike `llama-bench -o json`) — it prints
/// `[ Prompt: X t/s | Generation: Y t/s ]` at exit, so pull the LAST `Generation: <float> t/s`
/// occurrence out of its combined stdout+stderr by hand (no regex dependency for one float). The
/// LAST match matters: some llama.cpp builds print an interim perf line before the final summary.
fn parse_llama_cli_gen_rate(output: &str) -> Option<f64> {
    const NEEDLE: &str = "Generation:";
    let mut last = None;
    let mut rest = output;
    while let Some(idx) = rest.find(NEEDLE) {
        let after = rest[idx + NEEDLE.len()..].trim_start();
        let end = after
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(after.len());
        if let Ok(v) = after[..end].parse::<f64>() {
            last = Some(v);
        }
        rest = &rest[idx + NEEDLE.len()..];
    }
    last
}

fn compare_infr_dev(dev: &str) -> &str {
    if dev.eq_ignore_ascii_case("MTL0") {
        "metal"
    } else {
        dev
    }
}

/// How much of a failed `infr bench` child's stderr its compare cell reports: the end, where the
/// error is, rather than every log line before it.
const BENCH_STDERR_LINES: usize = 5;

/// One model's infr-vs-llama.cpp bench harness: resolves the shared model ref once and shells
/// out to `infr bench --json` / `llama-bench -o json` with MATCHED flags. Both the deep
/// coding-agent scenarios (`cmd_compare`) and the multi-model survey (`cmd_compare_sweep`) run
/// through this, so the two tools are always measured identically.
struct ModelBench {
    exe: PathBuf,
    model: String,
    /// The resolved local GGUF path — `llama-cli`'s MTP arm (issue #33, phase 4) shells the
    /// binary directly (no `llama-bench` JSON plumbing for spec decode: `llama-bench` doesn't run
    /// spec at all), so it needs a real `-m <path>` regardless of whether `model` was an `-hf` ref.
    gguf_path: PathBuf,
    /// Sidecar tokenizer.json beside the GGUF, if any — DG's compare arm (`dg_infr`) loads the
    /// model in-process (`dg_bench_run`) rather than shelling out, so it needs this the same way
    /// `cmd_bench`/`cmd_run` do (see `resolve`'s doc comment).
    tok_path: Option<PathBuf>,
    /// arch=diffusion-gemma (Phase 4/E, `docs/models/diffusion-gemma.md`): gates the DG rows in
    /// `cmd_compare`/`cmd_compare_sweep` — no upstream-merged `llama-bench` support exists for
    /// this arch, so it takes a completely different pair of measurement paths (`dg_infr` +
    /// `llama_diffusion`) instead of the standard `infr`/`llama` pp/tg arms.
    is_dg: bool,
    llama_model_args: Vec<String>,
    llama_bench: String,
    dev: String,
    ngl: usize,
    threads: usize,
    reps: usize,
    ubatch: usize,
    /// The resolved process configuration. Only the DG arm needs it — [`dg_infr`](Self::dg_infr)
    /// runs `dg_bench_run` IN-PROCESS (every other arm shells out to `infr bench`, which resolves
    /// its own), and that function takes `sampling.ignore_eos` / `sampling.seed` from a
    /// `Config` rather than from the environment.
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
        // diffusion-gemma (Phase 4/E, docs/models/diffusion-gemma.md): the arch's PR isn't merged into
        // mainline llama.cpp, so `llama-bench` can't run it — but the reference fork at
        // `~/Projects/mxaddict/llama.cpp-dg` builds `llama-diffusion-cli`, which IS a usable
        // oracle (see `ModelBench::llama_diffusion`/`llama_diffusion_cli_path`). `is_dg` routes
        // `cmd_compare`/`cmd_compare_sweep` to the DG-shaped measurement pair instead of bailing.
        let is_dg = infr_llama::diffusion::is_diffusion_gemma(&resolved);
        let llama_model_args: Vec<String> = match infr_hub::ModelRef::parse(model)? {
            infr_hub::ModelRef::Repo { repo, sel } => {
                let mut a = vec!["--offline".to_string()];
                match sel {
                    None => a.extend(["-hf".into(), repo]),
                    Some(s) if s.to_lowercase().ends_with(".gguf") => {
                        a.extend(["--hf-repo".into(), repo, "--hf-file".into(), s])
                    }
                    Some(s) => a.extend(["-hf".into(), format!("{repo}:{s}")]),
                }
                a
            }
            infr_hub::ModelRef::Path(_) => {
                vec!["-m".to_string(), resolved.to_string_lossy().into_owned()]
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

    /// Whether this model's GGUF ships an MTP head (issue #33, phase 4) — gates the extra
    /// `mtp`/`MTP DECODE` measurements in `cmd_compare`/`cmd_compare_sweep` so non-MTP models pay
    /// nothing extra.
    fn has_mtp_head(&self) -> bool {
        infr_llama::mtp::has_mtp_head(&self.gguf_path)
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
    fn bench_command(&self, args: &[&str]) -> std::process::Command {
        let mut c = std::process::Command::new(&self.exe);
        c.args(&self.globals);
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

    /// Run `infr bench` and read the `mtp_ts` field `bench_mtp_tg`'s JSON output adds for
    /// MTP-capable models (issue #33, phase 4) — `args` should include `-n <N>` matching the
    /// baseline `infr` call this is compared against (the sweep's/compare's tg128 shape).
    fn infr_mtp(&self, args: &[&str]) -> anyhow::Result<f64> {
        self.infr_json(args)?[0]["mtp_ts"]
            .as_f64()
            .context("infr bench: missing mtp_ts (model has no MTP head, or -n was 0)")
    }

    /// Run `llama-bench -o json` and pick the row matching (n_prompt, n_gen): -pg adds extra rows.
    fn llama(&self, np: usize, ng: usize, args: &[&str]) -> Option<f64> {
        let out = self.llama_command(args).output().ok()?;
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
        rows.as_array()?.iter().find_map(|r| {
            let p = r["n_prompt"].as_u64()? as usize;
            let g = r["n_gen"].as_u64()? as usize;
            (p == np && g == ng).then(|| r["avg_ts"].as_f64())?
        })
    }

    /// The `llama-bench -o json` child [`llama`](Self::llama) runs: this harness's model, device
    /// and repetitions, then the bench arguments matched to the infr arm.
    fn llama_command(&self, args: &[&str]) -> std::process::Command {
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
        c.args(args);
        c
    }

    /// The fixed prompt both tools' MTP arm decodes from — the SAME raw sentence
    /// `bench_mtp_tg` feeds infr's side, passed to llama-cli with `-no-cnv` so neither side
    /// chat-templates it. MTP throughput is dominated by the accept rate α, and α is strongly
    /// content-sensitive (greedy drafting collapses on some regimes) — the two engines are only
    /// comparable decoding the SAME un-templated content. The previous asymmetry (infr: raw fox
    /// sentence, α≈0.51 on the 9B; llama-cli: chat-templated "capital of France", a friendlier
    /// regime) manufactured ~0.05-0.08 of phantom ratio gap in the sweep's mtp128 row.
    const MTP_PROMPT: &str = MTP_SENTENCE;

    /// `llama-cli` sits alongside `llama-bench` in the same install (`/usr/sbin` on this box) —
    /// derive its path from `--llama-bench` instead of adding a second CLI flag: replace the
    /// binary name when `llama_bench` names it explicitly, else assume it's on `PATH` like the
    /// `llama-bench` default is.
    fn llama_cli_path(&self) -> String {
        if self.llama_bench.contains("llama-bench") {
            self.llama_bench.replace("llama-bench", "llama-cli")
        } else {
            "llama-cli".to_string()
        }
    }

    /// Shell `llama-cli` directly with MTP spec decode on (`llama-bench` has no spec-decode mode
    /// at all — issue #33's phase 4 context) and parse the LAST `Generation: X t/s` line from its
    /// combined stdout+stderr (robust to which stream a given llama.cpp build writes the perf
    /// summary to). `-r` reps average, matching every other measurement this tool prints.
    fn llama_cli_mtp(&self, n_gen: usize) -> Option<f64> {
        use std::process::Command;
        let cli = self.llama_cli_path();
        let gguf = self.gguf_path.to_string_lossy().into_owned();
        let n = n_gen.to_string();
        let mut samples = Vec::with_capacity(self.reps.max(1));
        for _ in 0..self.reps.max(1) {
            let out = Command::new(&cli)
                .args(["-m", &gguf])
                .args(["-ngl", "99"])
                .args(["-p", Self::MTP_PROMPT])
                .args(["-n", &n])
                .args(["--temp", "0", "--single-turn", "-no-cnv"])
                .args(["--spec-type", "draft-mtp", "--spec-draft-n-max", "6"])
                .output()
                .ok()?;
            let combined = format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            match parse_llama_cli_gen_rate(&combined) {
                Some(v) => samples.push(v),
                None => {
                    tracing::warn!(
                        "llama-cli MTP run produced no parseable `Generation: X t/s` line: {}",
                        combined.trim()
                    );
                    return None;
                }
            }
        }
        Some(samples.iter().sum::<f64>() / samples.len().max(1) as f64)
    }

    /// infr's side of the DG compare arm (Phase 4/E): drives [`dg_bench_run`] — the SAME core
    /// `cmd_bench_diffusion_gemma` uses — in-process, at a fixed `-n <n_gen>` decode with a
    /// minimal 1-token prompt and no extra depth (this arm measures decode throughput only, not
    /// a coding-agent-shaped prefill scenario). `cpu` follows `ngl == 0`, matching every other
    /// arm's `-ngl 0` = CPU-reference-backend convention; Metal has no wiring here (`compare`
    /// doesn't expose a Metal device selector — out of scope for this arm).
    ///
    /// The one model run `compare` does in its own process, so it arms the exit report here
    /// under `prof.ops`, which `main` leaves unarmed for `compare` (see [`runs_a_model`]).
    fn dg_infr(&self, n_gen: usize) -> anyhow::Result<DgBenchResult> {
        if self.cfg.prof.ops {
            infr_prof_rt::arm_device_report();
        }
        dg_bench_run(
            &self.gguf_path,
            self.tok_path.as_deref(),
            1, // ignored — the shared natural prompt below defines the prefix
            n_gen,
            0,
            self.reps,
            // The SAME prompt the fork oracle decodes from (`Self::DG_PROMPT`) — entropy-bound
            // step counts are content-sensitive, so e2e is only comparable on shared content.
            Some(Self::DG_PROMPT),
            self.ngl == 0,
            false,
            &self.cfg,
        )
    }

    /// Fixed prompt for [`llama_diffusion`](Self::llama_diffusion)'s oracle run — arbitrary but
    /// fixed content, matching `Self::MTP_PROMPT`'s convention of one shared literal both sides
    /// decode from (entropy-bound step counts are content-sensitive, see `dg_bench_run`'s comment
    /// on why `infr`'s own dummy prompt is a fixed real sentence rather than raw ids).
    const DG_PROMPT: &str = "Write a short story about a robot learning to paint.";

    /// The reference fork's own build directories — `~/Projects/mxaddict/llama.cpp-dg`, the only
    /// place `arch=diffusion-gemma` support actually exists (it isn't merged into mainline
    /// llama.cpp): `build-vulkan` (GPU, `cmake -DGGML_VULKAN=ON`) or `build` (CPU-only). `cpu`
    /// picks between them, mirroring `-ngl 0` vs `-ngl >0` on every other arm. Used both as
    /// [`llama_diffusion_cli_path`](Self::llama_diffusion_cli_path)'s last-resort candidate AND as
    /// [`llama_diffusion`](Self::llama_diffusion)'s fallback target (see its doc comment).
    fn fork_diffusion_cli_path(cpu: bool) -> PathBuf {
        // `unwrap_or_default` keeps the shape of the old lookup — an unresolvable home yields a
        // path that simply does not exist, and every caller of this already probes for existence.
        // What changed is that Windows now resolves at all: `$HOME` is unset there.
        let fork = infr_plat::paths::home_dir()
            .unwrap_or_default()
            .join("Projects/mxaddict/llama.cpp-dg");
        let build = if cpu { "build" } else { "build-vulkan" };
        let bin = fork.join(build).join("bin");
        let cli = bin.join(Self::diffusion_cli_file());
        // Multi-config CMake generators put optimized binaries in a configuration directory.
        let release = bin.join("Release").join(Self::diffusion_cli_file());
        if cli.is_file() || !release.is_file() {
            cli
        } else {
            release
        }
    }

    /// `llama-diffusion-cli` as a file name on this platform. `Command::new` appends `.exe` on
    /// Windows by itself, but these lookups probe with `is_file()`, which does not.
    fn diffusion_cli_file() -> String {
        format!("llama-diffusion-cli{}", std::env::consts::EXE_SUFFIX)
    }

    /// Resolve `llama-diffusion-cli`'s binary path (Phase 4/E compare arm) — precedence, in order:
    ///   1. `INFR_LLAMA_DIFFUSION_CLI` env var (explicit override, e.g. a custom build location).
    ///   2. `llama-diffusion-cli` on `PATH` (a manual PATH walk — no extra `which` dependency for
    ///      one binary lookup).
    ///   3. [`fork_diffusion_cli_path`](Self::fork_diffusion_cli_path) — the reference fork's build.
    ///
    /// CAVEAT: mainline llama.cpp already ships a generic `llama-diffusion-cli` (LLaDA/Dream
    /// support), so tier 2 can resolve to a REAL binary that nonetheless doesn't know
    /// `arch=diffusion-gemma` (the fork's own unmerged addition) — it loads and errors "unknown
    /// model architecture" rather than failing to resolve at all, so this function alone can't
    /// detect the mismatch. [`llama_diffusion`](Self::llama_diffusion) is the one that actually
    /// runs the binary, so it catches that specific failure and falls through to tier 3 itself.
    fn llama_diffusion_cli_path(cpu: bool) -> PathBuf {
        if let Ok(p) = std::env::var("INFR_LLAMA_DIFFUSION_CLI") {
            return PathBuf::from(p);
        }
        if let Ok(path_var) = std::env::var("PATH") {
            for dir in std::env::split_paths(&path_var) {
                let cand = dir.join(Self::diffusion_cli_file());
                if cand.is_file() {
                    return cand;
                }
            }
        }
        Self::fork_diffusion_cli_path(cpu)
    }

    /// Shell `llama-diffusion-cli` (see [`llama_diffusion_cli_path`](Self::llama_diffusion_cli_path)
    /// for the resolution precedence) at a fixed `-n <n_gen>` decode and parse its own
    /// throughput/in-step-parallel/step-count numbers straight out of combined stdout+stderr (this
    /// binary has no `-o json` mode). `-ngl 999 -dev <dev>` for the GPU compare, `-ngl 0` for CPU —
    /// mirrors [`Self::llama`]'s handling.
    ///
    /// FALLBACK: if the resolved binary loads but rejects the model with "unknown model
    /// architecture" (the tier-2 PATH caveat documented on `llama_diffusion_cli_path` — a mainline
    /// install's generic diffusion CLI lacking this arch), retry against
    /// [`fork_diffusion_cli_path`](Self::fork_diffusion_cli_path) directly instead of reporting a
    /// hard failure. Detected once per call and then stuck to for the remaining reps.
    fn llama_diffusion(&self, n_gen: usize) -> Option<DgLlamaResult> {
        use std::process::Command;
        let cpu = self.ngl == 0;
        let mut cli = Self::llama_diffusion_cli_path(cpu);
        if !cli.is_file() {
            tracing::warn!(
                "llama-diffusion-cli not found ({}): set INFR_LLAMA_DIFFUSION_CLI, put it on PATH, \
                 or build the fork at ~/Projects/mxaddict/llama.cpp-dg (cmake -DGGML_VULKAN=ON \
                 -B build-vulkan && cmake --build build-vulkan --target llama-diffusion-cli)",
                cli.display()
            );
            return None;
        }
        let n = n_gen.to_string();
        let run = |cli: &Path| -> Option<String> {
            let mut c = Command::new(cli);
            c.args(&self.llama_model_args);
            c.args(["-p", Self::DG_PROMPT, "-n", &n]);
            if cpu {
                c.args(["-ngl", "0"]);
            } else {
                c.args(["-ngl", "999", "-dev", &self.dev]);
            }
            let out = c.output().ok()?;
            Some(format!(
                "{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            ))
        };
        let mut e2e = Vec::with_capacity(self.reps.max(1));
        let mut step = Vec::with_capacity(self.reps.max(1));
        let mut steps_v = Vec::with_capacity(self.reps.max(1));
        let mut fell_back = false;
        for _ in 0..self.reps.max(1) {
            let mut combined = run(&cli)?;
            if !fell_back && combined.contains("unknown model architecture") {
                let fork = Self::fork_diffusion_cli_path(cpu);
                tracing::warn!(
                    "{} doesn't support arch=diffusion-gemma (mainline install?) — falling back \
                     to the fork build at {}",
                    cli.display(),
                    fork.display()
                );
                cli = fork;
                fell_back = true;
                combined = run(&cli)?;
            }
            match parse_llama_diffusion_cli_output(&combined) {
                Some(r) => {
                    e2e.push(r.e2e_ts);
                    step.push(r.step_ts);
                    steps_v.push(r.steps);
                }
                None => {
                    tracing::warn!(
                        "llama-diffusion-cli produced no parseable throughput line: {}",
                        combined.trim()
                    );
                    return None;
                }
            }
        }
        let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
        Some(DgLlamaResult {
            e2e_ts: avg(&e2e),
            step_ts: avg(&step),
            steps: avg(&steps_v),
        })
    }
}

/// llama.cpp's `llama-diffusion-cli` (the fork's DG oracle, Phase 4/E) prints its summary as two
/// plain-text lines (no `-o json` mode on this binary), e.g.:
///   `total time: 39559.95ms, time per step: 1582.40ms (25 steps over 1 blocks, entropy-bound)`
///   `throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s (256-tok canvas x 25.0 steps/block)`
/// `e2e_ts` ("throughput:") and `step_ts` ("in-step parallel ... tok/s") both come off the SECOND
/// line; `steps` (total denoising steps run) comes off the FIRST line's "N steps over" — parsed
/// separately since it's the one number not repeated on the throughput line.
struct DgLlamaResult {
    e2e_ts: f64,
    step_ts: f64,
    steps: f64,
}

/// Pull a `float` out of `s` immediately after the first occurrence of `needle` (shared by
/// [`parse_llama_diffusion_cli_output`]'s two fields — same "walk forward from a fixed label"
/// approach as [`parse_llama_cli_gen_rate`], factored out here since this arm needs it twice).
fn parse_float_after(s: &str, needle: &str) -> Option<f64> {
    let idx = s.find(needle)?;
    let after = s[idx + needle.len()..].trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

/// Whether `infr compare` / `infr compare --sweep` should run the MTP speculative-decode arm for a
/// model: requires both that MTP is enabled (`infr_llama::mtp::mtp_enabled()`) and that the model
/// carries an MTP (`nextn.*`) head.
fn should_compare_mtp(has_head: bool) -> bool {
    infr_llama::mtp::mtp_enabled() && has_head
}

/// Parse `llama-diffusion-cli`'s two-line summary — see [`DgLlamaResult`]'s doc comment for the
/// exact format. `steps` is scraped from " steps over " on the first line (walking BACKWARD to
/// the start of the number, the mirror image of [`parse_float_after`]'s forward walk, since the
/// number precedes the needle here); `e2e_ts`/`step_ts` come off the "throughput:"/"in-step
/// parallel " labels on the second line via `parse_float_after`.
fn parse_llama_diffusion_cli_output(output: &str) -> Option<DgLlamaResult> {
    let steps = {
        const NEEDLE: &str = " steps over ";
        let idx = output.find(NEEDLE)?;
        let before = &output[..idx];
        let start = before
            .char_indices()
            .rev()
            .find(|&(_, c)| !(c.is_ascii_digit() || c == '.'))
            .map_or(0, |(i, c)| i + c.len_utf8());
        before[start..].parse::<f64>().ok()?
    };
    let line = output.lines().find(|l| l.contains("in-step parallel"))?;
    let e2e_ts = parse_float_after(line, "throughput:")?;
    let step_ts = parse_float_after(line, "in-step parallel ")?;
    Some(DgLlamaResult {
        e2e_ts,
        step_ts,
        steps,
    })
}

/// diffusion-gemma's fixed decode length for the compare arm (Phase 4/E) — mirrors the oracle
/// invocation quoted in `docs/models/diffusion-gemma.md` (`-n 256`), so numbers seen here line up with
/// numbers already captured there.
const DG_N_GEN: usize = 256;

/// diffusion-gemma's compare arm (Phase 4/E, `docs/models/diffusion-gemma.md`): shared by
/// `cmd_compare`/`cmd_compare_sweep` at the point their old hard bail on `arch=diffusion-gemma`
/// used to sit (`ModelBench::new` no longer bails — see `is_dg`'s doc comment). Runs BOTH tools'
/// DG decode once at a fixed `-n 256` and returns the raw measurements; callers format their own
/// rows because `cmd_compare` prints a labeled table and `cmd_compare_sweep` needs `(model,
/// metric, infr, llama)` tuples for the ranked summary.
///
/// METRIC HONESTY: DG is entropy-bound — both implementations run a DIFFERENT NUMBER of denoise
/// steps for the same `-n 256` request (the early-stop point is content/implementation-sensitive:
/// see `dg_bench_run`'s comment on why the dummy prompt is a fixed real sentence, not raw ids), so
/// wall-clock end-to-end tok/s is NOT apples-to-apples between infr and llama.cpp — whichever tool
/// happens to trim its canvas earlier looks faster for free, independent of actual GPU work done.
/// The number that DOES reflect forward-pass work is per-step throughput
/// (`canvas_length * steps / decode_secs`): llama.cpp's own oracle already reports this as
/// "in-step parallel N tok/s", and infr's `dg_bench_run` computes the IDENTICAL formula
/// (`DgBenchResult::parallel_ts`), so `dg-step` is the metric this arm treats as the real
/// infr-vs-llama ratio (it's what feeds the sweep's "BIGGEST GAPS" ranking). `dg-e2e` is still
/// printed for visibility — informational only, each side's OWN step count folded into the row
/// text so the mismatch is visible instead of hidden.
fn dg_compare_measure(mb: &ModelBench) -> (anyhow::Result<DgBenchResult>, Option<DgLlamaResult>) {
    let infr = mb.dg_infr(DG_N_GEN);
    let llama = mb.llama_diffusion(DG_N_GEN);
    (infr, llama)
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
    let is = iv.as_ref().map(|&v| fmt_ts(v)).unwrap_or_else(|e| {
        tracing::warn!("{err_ctx}: {e:#}");
        "ERR".into()
    });
    let ls = lv.map(fmt_ts).unwrap_or_else(|| "NA".into());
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
    let is = infr
        .as_ref()
        .map(|r| fmt_ts(r.parallel_ts))
        .unwrap_or_else(|e| {
            tracing::warn!("infr DG bench failed ({short}): {e:#}");
            "ERR".into()
        });
    let ls = llama
        .as_ref()
        .map(|r| fmt_ts(r.step_ts))
        .unwrap_or_else(|| "NA".into());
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

/// One row of [`cmd_compare`]'s tables. A failed infr run is `ERR` in its cell, and what it said
/// goes to the log: the cell has no room for it.
fn print_compare_row(label: String, i: anyhow::Result<f64>, l: Option<f64>) {
    let is = i.as_ref().map(|&v| fmt_ts(v)).unwrap_or_else(|e| {
        tracing::warn!("infr bench failed ({label}): {e:#}");
        "ERR".into()
    });
    let ls = l.map(fmt_ts).unwrap_or_else(|| "NA".into());
    let ratio = match (i.as_ref().ok(), l) {
        (Some(&iv), Some(lv)) if lv > 0.0 => fmt_ratio(iv / lv),
        _ => "-".into(),
    };
    // print-ok: program OUTPUT — an `infr compare` result table row; users pipe and diff it.
    println!("{label:<17} | {is:>10} | {ls:>10} | {ratio:>8}");
}

/// Compare infr vs llama.cpp on coding-agent-shaped workloads. Shells out to `infr bench` (this same
/// binary) and `llama-bench` with matching flags, so both run the SAME model + GPU under one driver.
/// Scenarios (the target workload — see memory infr-optimization-priority):
///   • CONTEXT LOAD — cold prefill of a repo/file dump (pp at each ctx size)
///   • REPLY @depth — decode a `gen`-token reply with a session already in context (tg @ depth)
///   • SESSION TURN — ingest P then generate G at session depth (pg, the realistic per-turn unit)
#[expect(
    clippy::too_many_arguments,
    reason = "one parameter per `infr compare` setting"
)]
pub(crate) fn cmd_compare(
    model: &str,
    dev: &str,
    ngl: usize,
    threads: usize,
    reps: usize,
    ubatch: usize,
    ctx: &[usize],
    gen: usize,
    turns: &[String],
    llama_bench: &str,
    cfg: &Arc<Config>,
    globals: &[std::ffi::OsString],
) -> anyhow::Result<()> {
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

    // diffusion-gemma (Phase 4/E): entirely different measurement shape (no upstream llama-bench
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
            fmt_st(llama.as_ref().map(|r| r.e2e_ts), llama.as_ref().map(|r| r.steps)),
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
    let g = gen.to_string();
    for &d in ctx {
        let ds = d.to_string();
        print_compare_row(
            Cell::tg(gen, d).label(),
            infr_b(&["-p", "0", "-n", &g, "-d", &ds]),
            llama_b(0, gen, &["-p", "0", "-n", &g, "-d", &ds]),
        );
    }

    // MTP DECODE (issue #33, phase 4 — perf-bottleneck visibility for the self-speculative decode
    // path, currently NET NEGATIVE at 36 t/s vs a ~100 t/s baseline): four numbers — infr/llama at
    // baseline tg, infr/llama with MTP on — plus each tool's own mtp/base speedup, so the gap AND
    // its shape (is infr's speculation slower to begin with, or is its baseline just slower) are
    // both visible in one section. Absent entirely when MTP is disabled
    // (`infr_llama::mtp::mtp_enabled()`) or for a GGUF with no `nextn.*` head.
    if should_compare_mtp(mb.has_mtp_head()) {
        hdr("MTP DECODE"); // self-speculative decode: baseline tg vs MTP-spec tg, both tools
        const N: usize = 128;
        let ns = N.to_string();
        let infr_base = infr_b(&["-p", "0", "-n", &ns]);
        let infr_mtp = mb.infr_mtp(&["-p", "0", "-n", &ns]);
        let llama_base = llama_b(0, N, &["-p", "0", "-n", &ns]);
        let llama_mtp = mb.llama_cli_mtp(N);
        // Each tool's own speedup (mtp/base) — NOT an infr-vs-llama ratio, so computed here rather
        // than through `row`'s ratio column (which is always infr/llama at one shape).
        let infr_speedup = match (infr_base.as_ref(), infr_mtp.as_ref()) {
            (Ok(&b), Ok(&m)) if b > 0.0 => Some(m / b),
            _ => None,
        };
        let llama_speedup = match (llama_base, llama_mtp) {
            (Some(b), Some(m)) if b > 0.0 => Some(m / b),
            _ => None,
        };
        print_compare_row(Cell::tg(N, 0).label(), infr_base, llama_base); // infr-vs-llama @ baseline
        print_compare_row(format!("mtp{N}"), infr_mtp, llama_mtp); // infr-vs-llama @ MTP
        let fmt_x = |v: Option<f64>| v.map(|v| format!("{v:.2}x")).unwrap_or_else(|| "-".into());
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

    for t in turns {
        let (pn, gn) = parse_turn(t)?;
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
mod tests {
    use super::*;

    #[test]
    fn compare_translates_llama_metal_device_for_infr() {
        assert_eq!(compare_infr_dev("MTL0"), "metal");
        assert_eq!(compare_infr_dev("mtl0"), "metal");
        assert_eq!(compare_infr_dev("Vulkan1"), "Vulkan1");
        assert_eq!(compare_infr_dev("metal"), "metal");
        assert_eq!(compare_infr_dev("cpu"), "cpu");
    }

    // ── finding 4: NaN-safe sweep ranking ───────────────────────────────────────────────────────
    #[test]
    fn nan_safe_ratio_cmp_does_not_panic_and_sinks_nan() {
        use std::cmp::Ordering;
        assert_eq!(nan_safe_ratio_cmp(0.5, 1.5), Ordering::Less);
        assert_eq!(nan_safe_ratio_cmp(2.0, 1.0), Ordering::Greater);
        // A malformed value (0.0/0.0 = NaN) must NOT panic the sort and must sort to the end.
        let mut v = [1.0f64, f64::NAN, 0.5, 2.0];
        v.sort_by(|a, b| nan_safe_ratio_cmp(*a, *b));
        assert_eq!(v[0], 0.5);
        assert_eq!(v[1], 1.0);
        assert_eq!(v[2], 2.0);
        assert!(v[3].is_nan(), "NaN sinks to the end instead of aborting");
    }

    /// A bench harness whose `infr` is `exe`, for the compare tests below. No model is resolved:
    /// these exercise only how the child is spawned and how its outcome is read.
    pub(super) fn bench_harness(
        exe: std::path::PathBuf,
        globals: Vec<std::ffi::OsString>,
    ) -> ModelBench {
        ModelBench {
            exe,
            model: "org/repo:Q4_K_M".into(),
            gguf_path: "m.gguf".into(),
            tok_path: None,
            is_dg: false,
            llama_model_args: Vec::new(),
            llama_bench: "llama-bench".into(),
            dev: "vulkan0".into(),
            ngl: 99,
            threads: 0,
            reps: 1,
            ubatch: 0,
            cfg: Arc::new(Config::default()),
            globals,
        }
    }

    /// The `infr bench` child of `infr compare` gets the parent's `--config` and every `--set`, so
    /// it is measured under the same configuration as the in-process diffusion arm.
    #[test]
    fn compare_children_inherit_the_global_flags() {
        let overrides = ConfigOverrides {
            config_path: Some("bench.toml".into()),
            sets: vec![
                "kernels.vulkan.tune.attn_flash.splits=2".into(),
                "debug.chat=true".into(),
            ],
            flags: PartialConfig::default(),
        };
        let mb = bench_harness("infr".into(), global_flag_args(&overrides));
        let cmd = mb.bench_command(&["-p", "512"]);
        let args: Vec<String> = cmd
            .get_args()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            args[..7],
            [
                "--config",
                "bench.toml",
                "--set",
                "kernels.vulkan.tune.attn_flash.splits=2",
                "--set",
                "debug.chat=true",
                "bench"
            ],
            "{args:?}"
        );
        assert_eq!(args.last().map(String::as_str), Some("--json"));
        // No global flags given: none forwarded.
        assert!(global_flag_args(&ConfigOverrides::default()).is_empty());
    }

    /// A child that fails is that cell's error and carries its stderr. The child here is this test
    /// binary, which rejects the bench flags and exits non-zero — a real failing process on every
    /// platform.
    #[test]
    fn a_failed_bench_child_reports_its_stderr() {
        let exe = std::env::current_exe().expect("test binary path");
        let err = bench_harness(exe, Vec::new())
            .infr_json(&[])
            .expect_err("the child exits non-zero")
            .to_string();
        assert!(err.contains("`infr bench` failed"), "{err}");
        assert!(err.to_lowercase().contains("unrecognized option"), "{err}");
    }

    /// `parse_llama_diffusion_cli_output` must step over multi-byte UTF-8 characters before the
    /// step count or before `" steps over "` without slicing inside a char boundary.
    #[test]
    fn parse_llama_diffusion_cli_output_handles_multibyte_utf8() {
        let with_prefix = "×25 steps over 1 blocks\n\
            throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s";
        let res = parse_llama_diffusion_cli_output(with_prefix).expect("valid output");
        assert_eq!(res.steps, 25.0);
        assert_eq!(res.e2e_ts, 6.5);
        assert_eq!(res.step_ts, 162.0);

        let no_digits = "run— steps over 1 blocks\n\
            throughput: 6.5 tok/s, in-step parallel 162 tok/s";
        assert!(parse_llama_diffusion_cli_output(no_digits).is_none());

        let emoji_before = "🚀 steps over 1 blocks\n\
            throughput: 6.5 tok/s, in-step parallel 162 tok/s";
        assert!(parse_llama_diffusion_cli_output(emoji_before).is_none());

        let standard =
            "total time: 39559.95ms, time per step: 1582.40ms (25 steps over 1 blocks, entropy-bound)\n\
            throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s";
        let res = parse_llama_diffusion_cli_output(standard).expect("standard output");
        assert_eq!(res.steps, 25.0);
        assert_eq!(res.e2e_ts, 6.5);
        assert_eq!(res.step_ts, 162.0);
    }

    /// Everything the code under test logs, for the test that must see a cell's error.
    fn logged(run: impl FnOnce()) -> String {
        use std::sync::Mutex;
        struct Sink(Arc<Mutex<Vec<u8>>>);
        impl std::io::Write for Sink {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                self.0.lock().expect("log buffer").extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }
        let buffer = Arc::new(Mutex::new(Vec::new()));
        let sink = buffer.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || Sink(sink.clone()))
            .finish();
        tracing::subscriber::with_default(subscriber, run);
        let bytes = buffer.lock().expect("log buffer").clone();
        String::from_utf8(bytes).expect("the log is UTF-8")
    }

    #[test]
    fn a_failed_infr_cell_logs_what_it_said() {
        let log = logged(|| {
            print_compare_row(
                "pp512@d0".into(),
                Err(anyhow::anyhow!("the child ran out of memory")),
                Some(1.0),
            )
        });
        assert!(log.contains("pp512@d0"), "{log}");
        assert!(log.contains("the child ran out of memory"), "{log}");
    }

    /// `cmd_compare` and `cmd_compare_sweep` both gate the MTP arm on `mtp_enabled()`.
    #[test]
    fn compare_mtp_arm_respects_mtp_enabled() {
        assert!(!should_compare_mtp(false));
        assert_eq!(should_compare_mtp(true), infr_llama::mtp::mtp_enabled());
    }
}
