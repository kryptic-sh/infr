//! `infr bench` on an embedding-only model: prompt tokens and embeddings per second of the
//! forward that `/v1/embeddings` runs, pooling and normalisation included.

use super::report::{bench_device_json, spread_note, workload_note};
use super::*;

/// The workload an encoder is timed on, the ids `llama-bench` draws.
const WORKLOAD: &str = "llama-bench";

/// What the timed reps measured.
#[derive(Debug)]
pub(super) struct EmbeddingBench {
    /// The prompt's length.
    pub(super) n_prompt: usize,
    /// Prompt tokens per second, one per timed rep.
    pub(super) samples: Vec<f64>,
    pub(super) device: infr_llama::BenchDevice,
}

/// Time the embedding of a prompt of `n_prompt` random tokens, `reps` times after one untimed
/// warm-up, on the CPU backend where `cpu`, else on the backend `cfg` selects. Each call's
/// prompt opens with another token than the one before, so none is served from a cache.
///
/// # Errors
///
/// A prompt of no tokens or past the model's trained context, a model that does not load or
/// embed, a rep that reports cached tokens, or a shutdown.
pub(super) fn embedding_bench(
    gguf: &Path,
    tok: Option<&Path>,
    n_prompt: usize,
    reps: usize,
    cpu: bool,
    cfg: &Arc<Config>,
) -> anyhow::Result<EmbeddingBench> {
    anyhow::ensure!(n_prompt > 0, "an embedding model needs `-p` of at least 1");
    let trained = infr_llama::trained_context(gguf)?;
    anyhow::ensure!(
        n_prompt <= trained,
        "`-p {n_prompt}` is past this model's context of {trained} tokens"
    );
    let mut model = build_chat_model(gguf, tok, false, &Arc::new(bench_config(cfg, cpu)))?;
    let watch = model.render_model().weight_watch()?;
    let vocab = model.render_model().config().vocab.max(1);
    let mut ids = model.render_model().bench_prompt(n_prompt);
    let first = ids[0] as usize;
    let mut samples = Vec::with_capacity(reps.max(1));
    // Call 0 is the warm-up: it opens the session and builds what the reps run.
    for call in 0..=reps.max(1) {
        ids[0] = ((first + call) % vocab) as u32;
        let start = std::time::Instant::now();
        let (_, cached) = model.embed_ids_with_stats(&ids, None)?;
        let secs = start.elapsed().as_secs_f64();
        // A stopped run's rate is over work it cut, so none is reported.
        infr_core::shutdown::ensure_not_requested()?;
        anyhow::ensure!(
            cached == 0,
            "a rep reused {cached} cached tokens, so its time is not the prompt's"
        );
        if call > 0 {
            samples.push(n_prompt as f64 / secs.max(1e-9));
        }
    }
    watch.check()?;
    let device = model
        .bench_device()
        .context("this backend does not time embeddings")?;
    Ok(EmbeddingBench {
        n_prompt,
        samples,
        device,
    })
}

/// `cfg` as the bench runs it. Every rep's prompt is new, so a causal encoder, which keeps
/// slots, would open another one and allocate its KV cache inside each timed rep: one slot is
/// opened by the warm-up and reused.
fn bench_config(cfg: &Config, cpu: bool) -> Config {
    let mut cfg = cfg.clone();
    cfg.kv.slots = 1;
    if cpu {
        cfg.device.dev = Some("cpu".into());
    }
    cfg
}

/// `rate` with at least `decimals` decimals, and as many as three significant digits take.
fn rate(rate: f64, decimals: usize) -> String {
    // Three significant digits stand left of the point once `scaled` reaches 100.
    let (mut places, mut scaled) = (0, rate);
    while places < decimals || (scaled > 0.0 && scaled < 100.0) {
        scaled *= 10.0;
        places += 1;
    }
    format!("{rate:.places$}")
}

/// The result line, as text or as the `--json` array `infr bench` prints elsewhere, whose
/// `avg_ts` is prompt tokens per second.
pub(super) fn embedding_line(bench: &EmbeddingBench, json: bool) -> String {
    let samples = &bench.samples;
    let avg = samples.iter().sum::<f64>() / samples.len().max(1) as f64;
    let per_second = avg / bench.n_prompt as f64;
    if json {
        let reps_ts: Vec<String> = samples.iter().map(|&s| rate(s, 2)).collect();
        return format!(
            "[{{\"avg_ts\": {}, \"embeddings_per_s\": {}, \"n_prompt\": {}, \
             \"reps_ts\": [{}], \"workload\": \"{WORKLOAD}\", \"device\": {}}}]",
            rate(avg, 2),
            rate(per_second, 2),
            bench.n_prompt,
            reps_ts.join(", "),
            bench_device_json(&bench.device),
        );
    }
    let backend = bench.device.backend;
    format!(
        "pp{} embed [{backend}]: {} t/s, {} embeddings/s  ({} reps{}){}",
        bench.n_prompt,
        rate(avg, 1),
        rate(per_second, 1),
        samples.len(),
        spread_note(samples, avg),
        workload_note(WORKLOAD),
    )
}

#[cfg(test)]
#[path = "embedding_tests.rs"]
mod tests;
