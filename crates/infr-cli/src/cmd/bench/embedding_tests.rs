use super::*;
use crate::embed_fixture::{llama_embed_gguf, llama_embed_gguf_causal};

fn cpu_cfg() -> Arc<Config> {
    let mut cfg = Config::default();
    cfg.device.dev = Some("cpu".into());
    Arc::new(cfg)
}

fn bench_args(model: &Path, args: [Option<usize>; 3], pg: Option<&str>) -> anyhow::Result<()> {
    let [n_prompt, n_gen, depth] = args;
    crate::cmd::bench::cmd_bench(
        model.to_str().expect("a UTF-8 path"),
        n_prompt,
        n_gen,
        depth,
        pg.map(str::to_owned),
        1,
        0,
        true,
        None,
        0.0,
        false,
        &cpu_cfg(),
    )
}

/// On a causal encoder the CPU session reuses a common prefix, and a rep that reports cached
/// tokens fails the bench, so every rep's prompt must open differently.
#[test]
fn every_rep_of_an_embedding_bench_is_computed_anew() {
    for causal in [false, true] {
        let model = llama_embed_gguf_causal("bench-embed", causal);
        let bench = embedding_bench(model.path(), None, 16, 3, true, &cpu_cfg()).unwrap();
        assert_eq!(bench.samples.len(), 3, "the warm-up is not one of them");
        assert!(bench.samples.iter().all(|s| s.is_finite() && *s > 0.0));
        assert_eq!(bench.device.backend, "CPU");
    }
}

#[test]
fn an_embedding_line_reports_tokens_and_embeddings_per_second() {
    let bench = EmbeddingBench {
        n_prompt: 16,
        samples: vec![150.0, 170.0],
        device: infr_llama::BenchDevice::cpu(),
    };
    let json: serde_json::Value = serde_json::from_str(&embedding_line(&bench, true)).unwrap();
    assert_eq!(json[0]["avg_ts"], 160.0);
    assert_eq!(json[0]["embeddings_per_s"], 10.0);
    assert_eq!(json[0]["n_prompt"], 16);
    assert_eq!(json[0]["reps_ts"], serde_json::json!([150.0, 170.0]));
    assert_eq!(json[0]["workload"], "llama-bench");
    assert_eq!(json[0]["device"]["backend"], "CPU");
    let text = embedding_line(&bench, false);
    assert!(
        text.starts_with("pp16 embed [CPU]: 160.0 t/s, 10.0 embeddings/s  (2 reps"),
        "{text}"
    );
}

#[test]
fn infr_bench_times_an_embedding_model() {
    let model = llama_embed_gguf("bench-embed-cli");
    bench_args(model.path(), [Some(8), None, None], None).unwrap();
}

#[test]
fn what_an_encoder_cannot_do_is_refused_with_the_reason() {
    let model = llama_embed_gguf("bench-embed-refused");
    let refused = |args, pg| format!("{:#}", bench_args(model.path(), args, pg).unwrap_err());
    let generates = "generates nothing";
    for (args, pg, why) in [
        ([Some(8), Some(4), None], None, generates),
        ([Some(8), None, None], Some("4,4"), generates),
        ([Some(8), None, Some(16)], None, "has no depth"),
        ([Some(65), None, None], None, "context of 64 tokens"),
        ([Some(0), None, None], None, "`-p` of at least 1"),
    ] {
        let e = refused(args, pg);
        assert!(e.contains(why), "{args:?} {pg:?}: {e}");
    }
}

/// An embedding replies nothing, so no row of the context is kept back; the fixture's is 64.
#[test]
fn a_prompt_may_fill_the_encoders_context() {
    for causal in [false, true] {
        let model = llama_embed_gguf_causal("bench-embed-full", causal);
        embedding_bench(model.path(), None, 64, 1, true, &cpu_cfg())
            .unwrap_or_else(|e| panic!("causal {causal}: {e:#}"));
    }
}

#[test]
fn an_embedding_bench_keeps_to_one_slot() {
    let mut cfg = Config::default();
    cfg.kv.slots = 4;
    assert_eq!(bench_config(&cfg, false).kv.slots, 1);
    assert_eq!(bench_config(&cfg, true).kv.slots, 1);
}

#[test]
fn a_slow_rate_keeps_its_significant_digits() {
    let bench = EmbeddingBench {
        n_prompt: 2048,
        samples: vec![64.0],
        device: infr_llama::BenchDevice::cpu(),
    };
    let text = embedding_line(&bench, false);
    assert!(text.contains("64.0 t/s, 0.0312 embeddings/s"), "{text}");
    let json: serde_json::Value = serde_json::from_str(&embedding_line(&bench, true)).unwrap();
    assert_eq!(json[0]["embeddings_per_s"], 0.0312);
}
