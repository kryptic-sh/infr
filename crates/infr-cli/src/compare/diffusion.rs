//! The diffusion-gemma arm of `infr compare`: infr in process against `llama-diffusion-cli`.

use super::*;

impl ModelBench {
    /// infr's side of the DG compare arm: drives [`dg_bench_run`] — the SAME core
    /// `cmd_bench_diffusion_gemma` uses — in-process, at a fixed `-n <n_gen>` decode with a
    /// minimal 1-token prompt and no extra depth (this arm measures decode throughput only, not
    /// a coding-agent-shaped prefill scenario). `cpu` follows `ngl == 0`, matching every other
    /// arm's `-ngl 0` = CPU-reference-backend convention; Metal has no wiring here (`compare`
    /// doesn't expose a Metal device selector — out of scope for this arm).
    ///
    /// The one model run `compare` does in its own process, so it arms the exit report here
    /// under `prof.ops`, which `main` leaves unarmed for `compare` (see [`runs_a_model`]).
    pub(super) fn dg_infr(&self, n_gen: usize) -> anyhow::Result<DgBenchResult> {
        if self.cfg.prof.ops {
            infr_prof_rt::arm_device_report();
        }
        self.stop.run(|| {
            dg_bench_run(
                &self.gguf_path,
                self.tok_path.as_deref(),
                1, // ignored — the shared natural prompt below defines the prefix
                n_gen,
                0,
                self.reps,
                // The SAME prompt the fork oracle decodes from (`Self::DG_PROMPT`) —
                // entropy-bound step counts are content-sensitive, so e2e is only comparable
                // on shared content.
                Some(Self::DG_PROMPT),
                self.ngl == 0,
                false,
                &self.cfg,
            )
        })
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

    /// Resolve `llama-diffusion-cli`'s binary path (compare arm) — precedence, in order:
    ///   1. `INFR_LLAMA_DIFFUSION_CLI` env var (explicit override, e.g. a custom build location).
    ///   2. `llama-diffusion-cli` on `PATH` (a manual PATH walk — no extra `which` dependency for
    ///      one binary lookup).
    ///   3. [`fork_diffusion_cli_path`](Self::fork_diffusion_cli_path) — the reference fork's
    ///      build.
    ///
    /// CAVEAT: mainline llama.cpp already ships a generic `llama-diffusion-cli` (LLaDA/Dream
    /// support), so tier 2 can resolve to a REAL binary that nonetheless doesn't know
    /// `arch=diffusion-gemma` (the fork's own unmerged addition) — it loads and errors "unknown
    /// model architecture" rather than failing to resolve at all, so this function alone can't
    /// detect the mismatch. [`llama_diffusion`](Self::llama_diffusion) is the one that actually
    /// runs the binary, so it catches that specific failure and falls through to tier 3 itself.
    fn llama_diffusion_cli_path(cpu: bool) -> PathBuf {
        Self::find_diffusion_cli(
            std::env::var_os("INFR_LLAMA_DIFFUSION_CLI"),
            std::env::var_os("PATH"),
            cpu,
        )
    }

    /// [`llama_diffusion_cli_path`](Self::llama_diffusion_cli_path) from the values of the
    /// variables it reads, so that the precedence is testable.
    pub(super) fn find_diffusion_cli(
        explicit: Option<std::ffi::OsString>,
        path_var: Option<std::ffi::OsString>,
        cpu: bool,
    ) -> PathBuf {
        if let Some(p) = explicit {
            return PathBuf::from(p);
        }
        if let Some(path_var) = path_var {
            for dir in std::env::split_paths(&path_var) {
                let cand = dir.join(Self::diffusion_cli_file());
                if cand.is_file() {
                    return cand;
                }
            }
        }
        Self::fork_diffusion_cli_path(cpu)
    }

    /// The `llama-diffusion-cli` child [`llama_diffusion`](Self::llama_diffusion) runs: this
    /// harness's model, the fixed prompt and decode length, device placement, and the configured
    /// KV cache formats.
    pub(super) fn llama_diffusion_command(
        &self,
        cli: &Path,
        cpu: bool,
        n: &str,
    ) -> anyhow::Result<std::process::Command> {
        use std::process::Command;
        let mut c = Command::new(cli);
        c.args(&self.llama_model_args);
        c.args(["-p", Self::DG_PROMPT, "-n", n]);
        if cpu {
            c.args(["-ngl", "0"]);
        } else {
            c.args(["-ngl", "999", "-dev", &self.dev]);
        }
        c.args(llama_kv_flags(&self.cfg)?);
        Ok(c)
    }

    /// Shell `llama-diffusion-cli` (see
    /// [`llama_diffusion_cli_path`](Self::llama_diffusion_cli_path) for the resolution precedence)
    /// at a fixed `-n <n_gen>` decode and parse its own throughput/in-step-parallel/step-count
    /// numbers straight out of combined stdout+stderr (this binary has no `-o json` mode). `-ngl
    /// 999 -dev <dev>` for the GPU compare, `-ngl 0` for CPU — mirrors [`Self::llama`]'s handling.
    ///
    /// FALLBACK: if the resolved binary loads but rejects the model with "unknown model
    /// architecture" (the tier-2 PATH caveat documented on `llama_diffusion_cli_path` — a mainline
    /// install's generic diffusion CLI lacking this arch), retry against
    /// [`fork_diffusion_cli_path`](Self::fork_diffusion_cli_path) directly instead of reporting a
    /// hard failure. Detected once per call and then stuck to for the remaining reps.
    fn llama_diffusion(&self, n_gen: usize) -> Option<DgLlamaResult> {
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
            if self.stop.requested() {
                return None;
            }
            let mut c = match self.llama_diffusion_command(cli, cpu, &n) {
                Ok(c) => c,
                Err(e) => {
                    tracing::warn!("llama-diffusion-cli flags: {e:#}");
                    return None;
                }
            };
            let out = match c.output() {
                Ok(out) => out,
                Err(e) => {
                    tracing::warn!("running `{}`: {e}", cli.display());
                    return None;
                }
            };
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
                    // A child the signal ended prints none.
                    if !self.stop.requested() {
                        tracing::warn!(
                            "llama-diffusion-cli produced no parseable throughput line: {}",
                            combined.trim()
                        );
                    }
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

/// llama.cpp's `llama-diffusion-cli` (the fork's DG oracle) prints its summary as two plain-text
/// lines (no `-o json` mode on this binary), e.g.:
///   `total time: 39559.95ms, time per step: 1582.40ms (25 steps over 1 blocks, entropy-bound)`
///   `throughput: 6.5 tok/s (256 tok in 39559.95ms), in-step parallel 162 tok/s (256-tok canvas x 25.0 steps/block)`
/// `e2e_ts` ("throughput:") and `step_ts` ("in-step parallel ... tok/s") both come off the SECOND
/// line; `steps` (total denoising steps run) comes off the FIRST line's "N steps over" — parsed
/// separately since it's the one number not repeated on the throughput line.
pub(super) struct DgLlamaResult {
    pub(super) e2e_ts: f64,
    pub(super) step_ts: f64,
    pub(super) steps: f64,
}

/// Pull a `float` out of `s` immediately after the first occurrence of `needle` (shared by
/// [`parse_llama_diffusion_cli_output`]'s two fields — same "walk forward from a fixed label"
/// approach as the MTP arm's `parse_llama_cli_gen_rate`, factored out here since this arm needs it
/// twice).
fn parse_float_after(s: &str, needle: &str) -> Option<f64> {
    let idx = s.find(needle)?;
    let after = s[idx + needle.len()..].trim_start();
    let end = after
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(after.len());
    after[..end].parse::<f64>().ok()
}

/// Parse `llama-diffusion-cli`'s two-line summary — see [`DgLlamaResult`]'s doc comment for the
/// exact format. `steps` is scraped from " steps over " on the first line (walking BACKWARD to
/// the start of the number, the mirror image of [`parse_float_after`]'s forward walk, since the
/// number precedes the needle here); `e2e_ts`/`step_ts` come off the "throughput:"/"in-step
/// parallel " labels on the second line via `parse_float_after`.
pub(super) fn parse_llama_diffusion_cli_output(output: &str) -> Option<DgLlamaResult> {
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

/// diffusion-gemma's fixed decode length for the compare arm — mirrors the oracle invocation quoted
/// in `docs/models/diffusion-gemma.md` (`-n 256`), so numbers seen here line up with numbers
/// already captured there.
const DG_N_GEN: usize = 256;

/// diffusion-gemma's compare arm (`docs/models/diffusion-gemma.md`): shared by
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
pub(super) fn dg_compare_measure(
    mb: &ModelBench,
) -> (anyhow::Result<DgBenchResult>, Option<DgLlamaResult>) {
    let infr = mb.dg_infr(DG_N_GEN);
    let llama = mb.llama_diffusion(DG_N_GEN);
    (infr, llama)
}
