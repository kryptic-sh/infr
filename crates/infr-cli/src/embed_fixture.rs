//! A tiny embedding-only model file, with a tokenizer, for the tests of what `infr` refuses it.

use infr_testkit::gguf::{Fill, Meta, SyntheticModel, TempGguf, TensorSpec};

/// A one-layer bidirectional `llama-embed` GGUF.
pub fn llama_embed_gguf(tag: &str) -> TempGguf {
    llama_embed_gguf_causal(tag, false)
}

/// [`llama_embed_gguf`], or its causal twin, which reuses a cached prompt prefix.
pub fn llama_embed_gguf_causal(tag: &str, causal: bool) -> TempGguf {
    const NE: usize = 16;
    const N_HEAD: usize = 2;
    const N_FF: usize = 32;
    const VOCAB: usize = 32;
    let u = |key: &str, v: usize| (format!("llama-embed.{key}"), Meta::U32(v as u32));
    let tokens = (0..VOCAB)
        .map(|i| char::from(b'!' + u8::try_from(i).expect("a vocab id")).to_string())
        .collect();
    let meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("llama-embed".into()),
        ),
        u("block_count", 1),
        u("context_length", 64),
        u("embedding_length", NE),
        u("feed_forward_length", N_FF),
        u("attention.head_count", N_HEAD),
        u("attention.head_count_kv", N_HEAD),
        (
            "llama-embed.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("llama-embed.rope.freq_base".into(), Meta::F32(10000.0)),
        ("llama-embed.attention.causal".into(), Meta::Bool(causal)),
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Meta::StrArr(tokens)),
        (
            "tokenizer.ggml.token_type".into(),
            Meta::I32Arr(vec![1; VOCAB]),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
    ];
    let t = |name: &str, shape: Vec<usize>| TensorSpec::new(name, shape, Fill::Rand(0.3));
    let tensors = vec![
        t("token_embd.weight", vec![NE, VOCAB]),
        t("output_norm.weight", vec![NE]),
        t("blk.0.attn_norm.weight", vec![NE]),
        t("blk.0.attn_q.weight", vec![NE, NE]),
        t("blk.0.attn_k.weight", vec![NE, NE]),
        t("blk.0.attn_v.weight", vec![NE, NE]),
        t("blk.0.attn_output.weight", vec![NE, NE]),
        t("blk.0.ffn_norm.weight", vec![NE]),
        t("blk.0.ffn_gate.weight", vec![NE, N_FF]),
        t("blk.0.ffn_up.weight", vec![NE, N_FF]),
        t("blk.0.ffn_down.weight", vec![N_FF, NE]),
    ];
    TempGguf::write(tag, &SyntheticModel { meta, tensors })
}
