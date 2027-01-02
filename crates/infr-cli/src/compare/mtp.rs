//! The MTP speculative-decode arm of `infr compare`, on both tools.

use super::*;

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

impl ModelBench {
    /// Whether this model's GGUF ships an MTP head — gates the extra `mtp`/`MTP DECODE`
    /// measurements in `cmd_compare`/`cmd_compare_sweep` so non-MTP models pay nothing extra.
    pub(super) fn has_mtp_head(&self) -> bool {
        infr_llama::mtp::has_mtp_head(&self.gguf_path).unwrap_or_else(|e| {
            tracing::warn!("no MTP measurement: {:#}", anyhow::Error::new(e));
            false
        })
    }

    /// Run `infr bench --json` and read the `mtp_ts` field `bench_mtp_tg`'s JSON output adds when
    /// the bench ran the `--mtp` arm — `args` should include `-n <N>` matching the baseline `infr`
    /// call this is compared against (the sweep's/compare's tg128 shape) and `--mtp`, the opt-in
    /// arm that measures the head (a plain `infr bench` matches `llama-bench` and loads no head).
    pub(super) fn infr_mtp(&self, args: &[&str]) -> anyhow::Result<f64> {
        // `mtp_ts` is the child's own mean over its MTP reps, each of which reloads the trunk and
        // the head, so none is a warm-up to drop: the child gets `-r` as given.
        self.stop.run(|| self.infr_json(self.reps, args))?[0]["mtp_ts"]
            .as_f64()
            .context("infr bench --mtp: missing mtp_ts")
    }

    /// The fixed prompt both tools' MTP arm decodes from — the SAME raw sentence
    /// `bench_mtp_tg` feeds infr's side, passed to llama-cli with `-no-cnv` so neither side
    /// chat-templates it. MTP throughput is dominated by the accept rate α, and α is strongly
    /// content-sensitive (greedy drafting collapses on some regimes) — the two engines are only
    /// comparable decoding the SAME un-templated content. The previous asymmetry (infr: raw fox
    /// sentence, α≈0.51 on the 9B; llama-cli: chat-templated "capital of France", a friendlier
    /// regime) manufactured ~0.05-0.08 of phantom ratio gap in the sweep's mtp128 row.
    const MTP_PROMPT: &str = MTP_SENTENCE;

    /// `llama-cli` sits alongside `llama-bench` in the same install; derive its path from
    /// `--llama-bench` instead of adding a second CLI flag: replace the binary name when
    /// `llama_bench` names it explicitly, else assume it's on `PATH` like the `llama-bench` default
    /// is.
    pub(super) fn llama_cli_path(&self) -> PathBuf {
        let bench = Path::new(&self.llama_bench);
        match bench.file_name().and_then(|name| name.to_str()) {
            Some(name) if name.contains("llama-bench") => {
                bench.with_file_name(name.replace("llama-bench", "llama-cli"))
            }
            _ => PathBuf::from("llama-cli"),
        }
    }

    /// The `llama-cli` child [`llama_cli_mtp`](Self::llama_cli_mtp) runs: the fixed MTP
    /// speculative-decode invocation at `-n n`, with the configured KV cache formats.
    pub(super) fn llama_cli_mtp_command(
        &self,
        cli: &Path,
        n: &str,
    ) -> anyhow::Result<std::process::Command> {
        use std::process::Command;
        let mut c = Command::new(cli);
        c.arg("-m")
            .arg(&self.gguf_path)
            .args(["-ngl", "99"])
            .args(["-p", Self::MTP_PROMPT])
            .args(["-n", n])
            .args(["--temp", "0", "--single-turn", "-no-cnv"])
            .args(["--spec-type", "draft-mtp", "--spec-draft-n-max", "6"]);
        c.args(llama_kv_flags(&self.cfg)?);
        Ok(c)
    }

    /// Shell `llama-cli` directly with MTP spec decode on (`llama-bench` has no spec-decode mode at
    /// all) and parse the LAST `Generation: X t/s` line from its combined stdout+stderr (robust to
    /// which stream a given llama.cpp build writes the perf summary to). The average of `-r`
    /// processes, all counted: each is as cold as the others.
    pub(super) fn llama_cli_mtp(&self, n_gen: usize) -> Option<f64> {
        let cli = self.llama_cli_path();
        let n = n_gen.to_string();
        let mut samples = Vec::with_capacity(self.reps.max(1));
        for _ in 0..self.reps.max(1) {
            if self.stop.requested() {
                return None;
            }
            let mut cmd = match self.llama_cli_mtp_command(&cli, &n) {
                Ok(cmd) => cmd,
                Err(e) => {
                    tracing::warn!("llama-cli flags: {e:#}");
                    return None;
                }
            };
            let out = match cmd.output() {
                Ok(out) => out,
                Err(e) => {
                    tracing::warn!("running `{}`: {e}", cli.display());
                    return None;
                }
            };
            // llama-cli ends its generation at the first signal and still prints the rate of
            // the cut reply, so no run that ended with a stop requested counts.
            if self.stop.requested() {
                return None;
            }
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
}

/// A tool's own MTP speedup, `mtp` over its `base` figure: `None` without both rates, or where
/// the base has slow reps, since its mean is then no rate to divide by.
pub(super) fn mtp_speedup(base: Option<&Figure>, mtp: Option<f64>) -> Option<f64> {
    let base = base.filter(|f| !f.slow_reps())?.ts.filter(|&b| b > 0.0)?;
    Some(mtp? / base)
}

/// Whether `infr compare` / `infr compare --sweep` should run the MTP speculative-decode arm for a
/// model: requires both that MTP is enabled (`infr_llama::mtp::mtp_enabled()`) and that the model
/// carries an MTP (`nextn.*`) head — the same head `infr bench --mtp` needs, so a headless model is
/// never asked for the arm it would refuse.
pub(super) fn should_compare_mtp(has_head: bool) -> bool {
    infr_llama::mtp::mtp_enabled() && has_head
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compare::reps::Run;

    #[test]
    fn a_base_figure_with_slow_reps_gives_no_mtp_speedup() {
        let figure = |rates: [f64; 3]| {
            let reps = rates.map(|ts| Rep { ts, secs: 2.0 }).to_vec();
            Figure::of(&[Run::new(&Cell::tg(128, 0), reps, 1)])
        };
        let steady = figure([100.0, 100.0, 100.0]);
        let slow = figure([100.0, 100.0, 10.0]);
        assert_eq!(mtp_speedup(Some(&steady), Some(150.0)), Some(1.5));
        assert_eq!(mtp_speedup(Some(&slow), Some(150.0)), None);
        assert_eq!(mtp_speedup(Some(&steady), None), None);
        assert_eq!(mtp_speedup(None, Some(150.0)), None);
    }
}
