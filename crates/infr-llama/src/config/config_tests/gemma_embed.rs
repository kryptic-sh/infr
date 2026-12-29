//! `config`'s tests for `gemma-embedding`, `gemma-embedding2`, and `llama-embed`.

use super::*;

fn base_tok_meta(vocab: usize) -> Vec<(String, Meta)> {
    vec![
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        (
            "tokenizer.ggml.tokens".into(),
            Meta::StrArr((0..vocab).map(|i| format!("tok{i}")).collect()),
        ),
        (
            "tokenizer.ggml.token_type".into(),
            Meta::I32Arr(vec![1; vocab]),
        ),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.bos_token_id".into(), Meta::U32(0)),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(1)),
    ]
}

fn gemma_embedding_fixture(
    with_dense: bool,
    fused_qkv: bool,
    with_qkv_bias: bool,
) -> SyntheticModel {
    let (ne, nff, nh, nkv, hd, vocab, n_layer) =
        (32usize, 64usize, 4usize, 2usize, 16usize, 64usize, 2usize);
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("gemma-embedding".into()),
        ),
        (
            "gemma-embedding.block_count".into(),
            Meta::U32(n_layer as u32),
        ),
        ("gemma-embedding.context_length".into(), Meta::U32(128)),
        (
            "gemma-embedding.embedding_length".into(),
            Meta::U32(ne as u32),
        ),
        (
            "gemma-embedding.feed_forward_length".into(),
            Meta::U32(nff as u32),
        ),
        (
            "gemma-embedding.attention.head_count".into(),
            Meta::U32(nh as u32),
        ),
        (
            "gemma-embedding.attention.head_count_kv".into(),
            Meta::U32(nkv as u32),
        ),
        (
            "gemma-embedding.attention.key_length".into(),
            Meta::U32(hd as u32),
        ),
        (
            "gemma-embedding.attention.value_length".into(),
            Meta::U32(hd as u32),
        ),
        (
            "gemma-embedding.attention.sliding_window".into(),
            Meta::U32(4),
        ),
        (
            "gemma-embedding.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        (
            "gemma-embedding.rope.freq_base".into(),
            Meta::F32(1_000_000.0),
        ),
        (
            "gemma-embedding.rope.freq_base_swa".into(),
            Meta::F32(10_000.0),
        ),
    ];
    if with_dense {
        meta.extend([
            (
                "gemma-embedding.dense_2_feat_in".into(),
                Meta::U32(ne as u32),
            ),
            ("gemma-embedding.dense_2_feat_out".into(), Meta::U32(48)),
            ("gemma-embedding.dense_3_feat_in".into(), Meta::U32(48)),
            (
                "gemma-embedding.dense_3_feat_out".into(),
                Meta::U32(ne as u32),
            ),
        ]);
    }
    meta.extend(base_tok_meta(vocab));

    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
    ];
    if with_dense {
        tensors.push(TensorSpec::new(
            "dense_2.weight",
            vec![ne, 48],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            "dense_3.weight",
            vec![48, ne],
            Fill::Rand(0.1),
        ));
    }
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain));
        if fused_qkv {
            tensors.push(TensorSpec::new(
                p("attn_qkv.weight"),
                vec![ne, qrow + 2 * kvrow],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![ne, qrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![ne, kvrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![ne, kvrow],
                Fill::Rand(0.1),
            ));
        }
        if with_qkv_bias {
            tensors.push(TensorSpec::new(
                p("attn_qkv.bias"),
                vec![qrow + 2 * kvrow],
                Fill::Rand(0.05),
            ));
        }
        tensors.push(TensorSpec::new(
            p("attn_output.weight"),
            vec![qrow, ne],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            p("attn_q_norm.weight"),
            vec![hd],
            Fill::Gain,
        ));
        tensors.push(TensorSpec::new(
            p("attn_k_norm.weight"),
            vec![hd],
            Fill::Gain,
        ));
        tensors.push(TensorSpec::new(
            p("post_attention_norm.weight"),
            vec![ne],
            Fill::Gain,
        ));
        tensors.push(TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain));
        tensors.push(TensorSpec::new(
            p("ffn_gate.weight"),
            vec![ne, nff],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up.weight"),
            vec![ne, nff],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down.weight"),
            vec![nff, ne],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            p("post_ffw_norm.weight"),
            vec![ne],
            Fill::Gain,
        ));
    }
    SyntheticModel { meta, tensors }
}

fn gemma_embedding2_fixture(n_embd_out: Option<usize>) -> SyntheticModel {
    let (ne, nff, npl, nh, vocab, n_layer) = (32usize, 64usize, 16usize, 4usize, 64usize, 2usize);
    let (hd_full, hd_swa, nkv_full, nkv_swa) = (16usize, 8usize, 1usize, 2usize);
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("gemma-embedding2".into()),
        ),
        (
            "gemma-embedding2.block_count".into(),
            Meta::U32(n_layer as u32),
        ),
        ("gemma-embedding2.context_length".into(), Meta::U32(128)),
        (
            "gemma-embedding2.embedding_length".into(),
            Meta::U32(ne as u32),
        ),
        (
            "gemma-embedding2.embedding_length_per_layer_input".into(),
            Meta::U32(npl as u32),
        ),
        (
            "gemma-embedding2.feed_forward_length".into(),
            Meta::U32(nff as u32),
        ),
        (
            "gemma-embedding2.attention.head_count".into(),
            Meta::U32(nh as u32),
        ),
        (
            "gemma-embedding2.attention.head_count_kv".into(),
            Meta::U32Arr(vec![nkv_swa as u32, nkv_full as u32]),
        ),
        (
            "gemma-embedding2.attention.key_length".into(),
            Meta::U32(hd_full as u32),
        ),
        (
            "gemma-embedding2.attention.value_length".into(),
            Meta::U32(hd_full as u32),
        ),
        (
            "gemma-embedding2.attention.key_length_swa".into(),
            Meta::U32(hd_swa as u32),
        ),
        (
            "gemma-embedding2.attention.value_length_swa".into(),
            Meta::U32(hd_swa as u32),
        ),
        (
            "gemma-embedding2.rope.dimension_count".into(),
            Meta::U32(16),
        ),
        (
            "gemma-embedding2.rope.dimension_count_swa".into(),
            Meta::U32(8),
        ),
        (
            "gemma-embedding2.attention.sliding_window".into(),
            Meta::U32(4),
        ),
        (
            "gemma-embedding2.attention.sliding_window_pattern".into(),
            Meta::BoolArr(vec![true, false]),
        ),
        (
            "gemma-embedding2.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        (
            "gemma-embedding2.rope.freq_base".into(),
            Meta::F32(1_000_000.0),
        ),
        (
            "gemma-embedding2.rope.freq_base_swa".into(),
            Meta::F32(10_000.0),
        ),
    ];
    if let Some(out) = n_embd_out {
        meta.push((
            "gemma-embedding2.embedding_length_out".into(),
            Meta::U32(out as u32),
        ));
    }
    meta.extend(base_tok_meta(vocab));

    let out_dim = n_embd_out.unwrap_or(ne);
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new(
            "per_layer_model_proj.weight",
            vec![ne, npl * n_layer],
            Fill::Rand(0.1),
        ),
        TensorSpec::new("per_layer_proj_norm.weight", vec![npl], Fill::Gain),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output.weight", vec![ne, out_dim], Fill::Rand(0.1)),
    ];
    for l in 0..n_layer {
        let swa = l == 0;
        let hd = if swa { hd_swa } else { hd_full };
        let nkv = if swa { nkv_swa } else { nkv_full };
        let qrow = nh * hd;
        let kvrow = nkv * hd;
        let p = |s: &str| format!("blk.{l}.{s}");
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_q.weight"), vec![ne, qrow], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_k.weight"), vec![ne, kvrow], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_v.weight"), vec![ne, kvrow], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_output.weight"), vec![qrow, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_q_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("attn_k_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("post_attention_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_gate.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_up.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_down.weight"), vec![nff, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("post_ffw_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("inp_gate.weight"), vec![ne, npl], Fill::Rand(0.1)),
            TensorSpec::new(p("proj.weight"), vec![npl, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("post_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("layer_output_scale.weight"), vec![1], Fill::Gain),
        ]);
    }
    SyntheticModel { meta, tensors }
}

fn llama_embed_fixture(causal: Option<bool>, with_biases: bool) -> SyntheticModel {
    let (ne, nff, nh, nkv, hd, vocab, n_layer) =
        (32usize, 64usize, 4usize, 2usize, 8usize, 64usize, 2usize);
    let mut meta = vec![
        (
            "general.architecture".into(),
            Meta::Str("llama-embed".into()),
        ),
        ("llama-embed.block_count".into(), Meta::U32(n_layer as u32)),
        ("llama-embed.context_length".into(), Meta::U32(128)),
        ("llama-embed.embedding_length".into(), Meta::U32(ne as u32)),
        (
            "llama-embed.feed_forward_length".into(),
            Meta::U32(nff as u32),
        ),
        (
            "llama-embed.attention.head_count".into(),
            Meta::U32(nh as u32),
        ),
        (
            "llama-embed.attention.head_count_kv".into(),
            Meta::U32(nkv as u32),
        ),
        (
            "llama-embed.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("llama-embed.rope.freq_base".into(), Meta::F32(10_000.0)),
    ];
    if let Some(c) = causal {
        meta.push(("llama-embed.attention.causal".into(), Meta::Bool(c)));
    }
    meta.extend(base_tok_meta(vocab));

    let qrow = nh * hd;
    let kvrow = nkv * hd;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
    ];
    if with_biases {
        tensors.push(TensorSpec::new(
            "rope_freqs.weight",
            vec![hd / 2],
            Fill::Gain,
        ));
    }
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_q.weight"), vec![ne, qrow], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_k.weight"), vec![ne, kvrow], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_v.weight"), vec![ne, kvrow], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_output.weight"), vec![qrow, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_gate.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_up.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_down.weight"), vec![nff, ne], Fill::Rand(0.1)),
        ]);
        if with_biases {
            tensors.extend([
                TensorSpec::new(p("attn_q.bias"), vec![qrow], Fill::Rand(0.05)),
                TensorSpec::new(p("attn_k.bias"), vec![kvrow], Fill::Rand(0.05)),
                TensorSpec::new(p("attn_v.bias"), vec![kvrow], Fill::Rand(0.05)),
                TensorSpec::new(p("attn_output.bias"), vec![ne], Fill::Rand(0.05)),
                TensorSpec::new(p("ffn_gate.bias"), vec![nff], Fill::Rand(0.05)),
                TensorSpec::new(p("ffn_up.bias"), vec![nff], Fill::Rand(0.05)),
                TensorSpec::new(p("ffn_down.bias"), vec![ne], Fill::Rand(0.05)),
            ]);
        }
    }
    SyntheticModel { meta, tensors }
}

#[test]
fn gemma_embedding_parses_defaults_dense_heads_and_refuses_bad_shapes() {
    let cfg = config_from_fixture("ge-dense", &gemma_embedding_fixture(true, true, true))
        .expect("gemma-embedding with dense heads parses");
    assert!(cfg.gemma_embedding && cfg.gemma && !cfg.gemma4 && cfg.non_causal);
    assert!(cfg.qk_norm && cfg.sandwich_norm && cfg.qkv_bias && !cfg.rope_freq_factors);
    assert_eq!(cfg.swa_window, 4);
    assert_eq!(cfg.swa_pattern, 6);
    assert_eq!(cfg.swa_rope_theta, 10_000.0);
    assert_eq!(cfg.dense_2_feat_out, 48);
    assert_eq!(cfg.dense_3_feat_in, 48);
    assert_eq!(cfg.embed_out_dim(), 32);
    assert_eq!(cfg.effective_pooling_type(), PoolingType::Mean);
    assert!(cfg.is_embedding_only() && !cfg.can_truncate_to_depth());

    let mut bad_d2 = gemma_embedding_fixture(true, false, false);
    for (k, v) in &mut bad_d2.meta {
        if k == "gemma-embedding.dense_2_feat_in" {
            *v = Meta::U32(99);
        }
    }
    let err = refusal(config_from_fixture("ge-bad-d2", &bad_d2));
    assert!(err.contains("dense_2_feat_in"), "{err}");

    let mut mismatch_d3 = gemma_embedding_fixture(true, false, false);
    for (k, v) in &mut mismatch_d3.meta {
        if k == "gemma-embedding.dense_3_feat_in" {
            *v = Meta::U32(40);
        }
    }
    let err = refusal(config_from_fixture("ge-bad-d3", &mismatch_d3));
    assert!(err.contains("dense_3_feat_in"), "{err}");
}

#[test]
fn gemma_embedding2_parses_ple_without_tok_table_and_output_dim() {
    let cfg = config_from_fixture("ge2-out", &gemma_embedding2_fixture(Some(24)))
        .expect("gemma-embedding2 parses");
    assert!(cfg.gemma_embedding2 && cfg.gemma4 && cfg.gemma && cfg.non_causal);
    assert!(!cfg.has_per_layer_tok_embd() && cfg.n_embd_per_layer == 16);
    assert_eq!(cfg.n_embd_out, 24);
    assert_eq!(cfg.embed_out_dim(), 24);
    assert_eq!(cfg.head_dim, 16);
    assert_eq!(cfg.head_dim_swa, 8);
    assert_eq!(cfg.n_kv, 1);
    assert_eq!(cfg.n_kv_swa, 2);
    assert!(!cfg.rope_freq_factors);
    assert_eq!(cfg.effective_pooling_type(), PoolingType::Mean);

    // Adding an unexpected per_layer_token_embd.weight must be refused.
    let mut with_tok_ple = gemma_embedding2_fixture(None);
    with_tok_ple.tensors.push(TensorSpec::new(
        "per_layer_token_embd.weight",
        vec![32, 64],
        Fill::Gain,
    ));
    let err = refusal(config_from_fixture("ge2-tok-ple", &with_tok_ple));
    assert!(err.contains("per_layer_token_embd.weight"), "{err}");
}

#[test]
fn llama_embed_respects_causal_flag_pooling_default_and_rope_dim() {
    let causal_omitted = config_from_fixture("le-omitted", &llama_embed_fixture(None, false))
        .expect("causal omitted defaults to causal");
    assert!(causal_omitted.llama_embed && !causal_omitted.non_causal);
    assert!(causal_omitted.rope_freq_factors && !causal_omitted.qk_norm);
    assert_eq!(causal_omitted.effective_pooling_type(), PoolingType::Last);

    let non_causal = config_from_fixture("le-noncausal", &llama_embed_fixture(Some(false), true))
        .expect("causal=false parses");
    assert!(non_causal.non_causal && non_causal.qkv_bias);
    assert_eq!(non_causal.effective_pooling_type(), PoolingType::Mean);

    let mut bad_rope = llama_embed_fixture(Some(false), false);
    bad_rope
        .meta
        .push(("llama-embed.rope.dimension_count".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("le-partial-rope", &bad_rope));
    assert!(err.contains("rope.dimension_count"), "{err}");
}
