//! `config`'s tests for speculative drafter architectures: `eagle3`, `dflash`, and
//! `gemma4-assistant`.

use super::*;
use infr_core::graph::Activation;
use infr_core::tensor::DType;

fn push_tokenizer_meta(model: &mut SyntheticModel, vocab: usize) {
    let tok_list: Vec<String> = (0..vocab).map(|i| format!("t{i}")).collect();
    model.meta.extend([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Meta::StrArr(tok_list)),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ]);
}

fn i64_tensor(name: &str, vals: &[i64]) -> TensorSpec {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    TensorSpec::new(name, vec![vals.len()], Fill::Encoded(DType::I64, bytes))
}

fn eagle3_fixture(
    with_tok_embd: bool,
    with_output: bool,
    d2t_vals: Option<&[i64]>,
    norm_before_fc: bool,
    norm_before_residual: bool,
    with_rope_freqs: bool,
) -> SyntheticModel {
    let (ne, nh, nkv, hd, nff, tgt_ne, vocab) = (32usize, 4, 2, 8, 48, 24, 16usize);
    let mut model = arch_fixture(
        "eagle3",
        &[
            ("block_count", 1),
            ("embedding_length", ne as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkv as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", hd as u32),
            ("feed_forward_length", nff as u32),
            ("target_hidden_size", tgt_ne as u32),
        ],
    );
    model.meta.extend([
        (
            "eagle3.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("eagle3.rope.freq_base".into(), Meta::F32(500000.0)),
        ("eagle3.target_layers".into(), Meta::U32Arr(vec![1, 8, 15])),
        ("eagle3.norm_before_fc".into(), Meta::Bool(norm_before_fc)),
        (
            "eagle3.norm_before_residual".into(),
            Meta::Bool(norm_before_residual),
        ),
    ]);
    push_tokenizer_meta(&mut model, vocab);

    let out_vocab = d2t_vals.map_or(vocab, |d| d.len());
    let mut tensors = vec![
        TensorSpec::new("fc.weight", vec![3 * tgt_ne, ne], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.attn_norm_2.weight", vec![ne], Fill::Gain),
        TensorSpec::new(
            "blk.0.attn_q.weight",
            vec![2 * ne, nh * hd],
            Fill::Rand(0.1),
        ),
        TensorSpec::new(
            "blk.0.attn_k.weight",
            vec![2 * ne, nkv * hd],
            Fill::Rand(0.1),
        ),
        TensorSpec::new(
            "blk.0.attn_v.weight",
            vec![2 * ne, nkv * hd],
            Fill::Rand(0.1),
        ),
        TensorSpec::new(
            "blk.0.attn_output.weight",
            vec![nh * hd, ne],
            Fill::Rand(0.1),
        ),
        TensorSpec::new("blk.0.ffn_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("blk.0.ffn_gate.weight", vec![ne, nff], Fill::Rand(0.1)),
        TensorSpec::new("blk.0.ffn_up.weight", vec![ne, nff], Fill::Rand(0.1)),
        TensorSpec::new("blk.0.ffn_down.weight", vec![nff, ne], Fill::Rand(0.1)),
    ];
    if norm_before_fc {
        tensors.push(TensorSpec::new(
            "enc.output_norm.weight",
            vec![3 * tgt_ne],
            Fill::Gain,
        ));
    }
    if with_tok_embd {
        tensors.push(TensorSpec::new(
            "token_embd.weight",
            vec![ne, vocab],
            Fill::Rand(0.1),
        ));
    }
    if with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, out_vocab],
            Fill::Rand(0.1),
        ));
    }
    if let Some(d2t) = d2t_vals {
        tensors.push(i64_tensor("d2t", d2t));
    }
    if with_rope_freqs {
        tensors.push(TensorSpec::new(
            "blk.0.rope_freqs.weight",
            vec![hd / 2],
            Fill::Gain,
        ));
    }
    model.tensors = tensors;
    model
}

fn dflash_fixture(
    nl: usize,
    shared_kv: bool,
    causal: bool,
    d2t_vals: Option<&[i64]>,
    with_tok_embd: bool,
    with_output: bool,
    with_tok_norm: bool,
) -> SyntheticModel {
    let (ne, nh, nkv, hd, rope_dim, nff, vocab) = (32usize, 4, 2, 8, 4, 48, 16usize);
    let mut model = arch_fixture(
        "dflash",
        &[
            ("block_count", nl as u32),
            ("embedding_length", ne as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkv as u32),
            ("attention.key_length", hd as u32),
            ("attention.value_length", hd as u32),
            ("rope.dimension_count", rope_dim as u32),
            ("feed_forward_length", nff as u32),
            ("block_size", 4),
        ],
    );
    model.meta.extend([
        (
            "dflash.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("dflash.rope.freq_base".into(), Meta::F32(10000.0)),
        ("dflash.target_layers".into(), Meta::U32Arr(vec![2, 10])),
        ("dflash.attention.causal".into(), Meta::Bool(causal)),
        ("dflash.embedding_scale".into(), Meta::F32(0.5)),
        ("dflash.hidden_act".into(), Meta::Str("silu".into())),
    ]);
    push_tokenizer_meta(&mut model, vocab);

    let out_vocab = d2t_vals.map_or(vocab, |d| d.len());
    let mut tensors = vec![
        TensorSpec::new("fc.weight", vec![2 * ne, ne], Fill::Rand(0.1)),
        TensorSpec::new("enc.output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
    ];
    if with_tok_embd {
        tensors.push(TensorSpec::new(
            "token_embd.weight",
            vec![ne, vocab],
            Fill::Rand(0.1),
        ));
    }
    if with_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, out_vocab],
            Fill::Rand(0.1),
        ));
    }
    if with_tok_norm {
        tensors.push(TensorSpec::new(
            "token_embd_norm.weight",
            vec![ne],
            Fill::Gain,
        ));
    }
    if let Some(d2t) = d2t_vals {
        tensors.push(i64_tensor("d2t", d2t));
    }
    for l in 0..nl {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_q.weight"), vec![ne, nh * hd], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_k.weight"), vec![ne, nkv * hd], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_output.weight"), vec![nh * hd, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_q_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("attn_k_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_gate.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_up.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_down.weight"), vec![nff, ne], Fill::Rand(0.1)),
        ]);
        if !shared_kv {
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![ne, nkv * hd],
                Fill::Rand(0.1),
            ));
        }
    }
    model.tensors = tensors;
    model
}

fn gemma4_assistant_fixture(
    nl: usize,
    with_k_swa: usize,
    with_v_swa: usize,
    with_embd_out: usize,
) -> SyntheticModel {
    let (ne, nh_full, nkv_full, hd_full, nh_swa, nkv_swa, nff, vocab) =
        (32usize, 4, 2, 16, 4, 2, 48, 20usize);
    let mut model = arch_fixture(
        "gemma4-assistant",
        &[
            ("block_count", nl as u32),
            ("embedding_length", ne as u32),
            ("embedding_length_out", with_embd_out as u32),
            ("attention.key_length", hd_full as u32),
            ("attention.value_length", hd_full as u32),
            ("attention.key_length_swa", with_k_swa as u32),
            ("attention.value_length_swa", with_v_swa as u32),
            ("rope.dimension_count", hd_full as u32),
            ("feed_forward_length", nff as u32),
            ("attention.sliding_window", 4),
            ("nextn_predict_layers", nl as u32),
        ],
    );
    let swa_pattern: Vec<bool> = (0..nl).map(|l| l % 2 == 0).collect();
    let head_counts: Vec<u32> = swa_pattern
        .iter()
        .map(|&s| if s { nh_swa as u32 } else { nh_full as u32 })
        .collect();
    let kv_counts: Vec<u32> = swa_pattern
        .iter()
        .map(|&s| if s { nkv_swa as u32 } else { nkv_full as u32 })
        .collect();
    model.meta.extend([
        (
            "gemma4-assistant.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        (
            "gemma4-assistant.rope.freq_base".into(),
            Meta::F32(1000000.0),
        ),
        (
            "gemma4-assistant.rope.freq_base_swa".into(),
            Meta::F32(10000.0),
        ),
        (
            "gemma4-assistant.attention.sliding_window_pattern".into(),
            Meta::BoolArr(swa_pattern.clone()),
        ),
        (
            "gemma4-assistant.attention.head_count".into(),
            Meta::U32Arr(head_counts.clone()),
        ),
        (
            "gemma4-assistant.attention.head_count_kv".into(),
            Meta::U32Arr(kv_counts),
        ),
    ]);
    push_tokenizer_meta(&mut model, vocab);

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new(
            "blk.0.nextn.pre_projection.weight",
            vec![2 * with_embd_out, ne],
            Fill::Rand(0.1),
        ),
        TensorSpec::new(
            "nextn.post_projection.weight",
            vec![ne, with_embd_out],
            Fill::Rand(0.1),
        ),
    ];
    for (l, &is_swa) in swa_pattern.iter().enumerate() {
        let p = |n: &str| format!("blk.{l}.{n}");
        let hd = if is_swa { with_k_swa } else { hd_full };
        let nh = head_counts[l] as usize;
        tensors.extend([
            TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("attn_q.weight"), vec![ne, nh * hd], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_output.weight"), vec![nh * hd, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_q_norm.weight"), vec![hd], Fill::Gain),
            TensorSpec::new(p("post_attention_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("layer_output_scale.weight"), vec![1], Fill::Gain),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_gate.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_up.weight"), vec![ne, nff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_down.weight"), vec![nff, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("post_ffw_norm.weight"), vec![ne], Fill::Gain),
        ]);
        if !is_swa {
            tensors.push(TensorSpec::new(
                p("rope_freqs.weight"),
                vec![hd / 2],
                Fill::Gain,
            ));
        }
    }
    model.tensors = tensors;
    model
}

#[test]
fn eagle3_parses_variants_and_refuses_bad_metadata_or_inventory() {
    let full = config_from_fixture(
        "eagle3-full",
        &eagle3_fixture(true, true, Some(&[1, 3, 7, 15]), true, true, true),
    )
    .expect("full eagle3 parses");
    assert!(full.eagle3);
    assert!(!full.qk_norm);
    assert_eq!(full.n_layer, 1);
    assert_eq!(full.vocab, 16);
    assert_eq!(full.draft_vocab, 4);
    assert_eq!(full.effective_output_vocab(), 4);
    assert!(full.norm_before_fc && full.norm_before_residual);
    assert_eq!(full.target_layers, vec![1, 8, 15]);
    assert_eq!(full.target_hidden_size, 24);
    assert_eq!(full.ffn_act, Some(Activation::Silu));

    let minimal = config_from_fixture(
        "eagle3-minimal",
        &eagle3_fixture(false, false, None, false, false, false),
    )
    .expect("target-inherited eagle3 without tok_embd or output parses");
    assert!(minimal.eagle3);
    assert_eq!(minimal.vocab, 16);
    assert_eq!(minimal.effective_output_vocab(), 16);
    assert!(!minimal.norm_before_fc && !minimal.norm_before_residual);

    let mut bad_layers = eagle3_fixture(false, false, None, false, false, false);
    bad_layers.meta.retain(|(k, _)| k != "eagle3.target_layers");
    bad_layers
        .meta
        .push(("eagle3.target_layers".into(), Meta::U32Arr(vec![1, 2])));
    let err = refusal(config_from_fixture("eagle3-bad-target-layers", &bad_layers));
    assert!(err.contains("target_layers"), "unexpected error: {err}");

    let mut missing_enc_norm = eagle3_fixture(false, false, None, true, false, false);
    missing_enc_norm
        .tensors
        .retain(|t| t.name != "enc.output_norm.weight");
    let err = refusal(config_from_fixture(
        "eagle3-missing-enc-norm",
        &missing_enc_norm,
    ));
    assert!(
        err.contains("enc.output_norm.weight"),
        "unexpected error: {err}"
    );

    let mut bad_d2t = eagle3_fixture(false, true, Some(&[1, 2, 3, 4]), false, false, false);
    bad_d2t.tensors.retain(|t| t.name != "d2t");
    bad_d2t.tensors.push(TensorSpec::new(
        "d2t",
        vec![4],
        Fill::Exact(vec![1.0, 2.0, 3.0, 4.0]),
    ));
    let err = refusal(config_from_fixture("eagle3-bad-d2t", &bad_d2t));
    assert!(err.contains("d2t"), "unexpected error: {err}");

    let mut stray = eagle3_fixture(false, false, None, false, false, false);
    stray.tensors.push(TensorSpec::new(
        "blk.0.attn_q_norm.weight",
        vec![8],
        Fill::Gain,
    ));
    let err = refusal(config_from_fixture("eagle3-stray", &stray));
    assert!(
        err.contains("unexpected") || err.contains("not a tensor"),
        "err: {err}"
    );
}

#[test]
fn dflash_parses_base_variants_and_refuses_unsupported_subvariants() {
    let base = config_from_fixture(
        "dflash-base",
        &dflash_fixture(2, true, false, Some(&[0, 5, 9, 12]), true, true, true),
    )
    .expect("base dflash parses");
    assert!(base.dflash);
    assert!(base.qk_norm);
    assert!(base.non_causal);
    assert_eq!(base.draft_vocab, 4);
    assert_eq!(base.vocab, 16);
    assert_eq!(base.rope_dim, 4);
    assert_eq!(base.dflash_block_size, 4);
    assert_eq!(base.ffn_act, Some(Activation::Silu));

    let inherited = config_from_fixture(
        "dflash-inherited",
        &dflash_fixture(2, false, true, None, false, false, false),
    )
    .expect("dflash without tok_embd/output parses");
    assert!(!inherited.non_causal);

    let mut dspark = dflash_fixture(1, true, false, None, true, true, false);
    dspark.tensors.push(TensorSpec::new(
        "markov_w1.weight",
        vec![32, 32],
        Fill::Rand(0.1),
    ));
    let err = refusal(config_from_fixture("dflash-dspark", &dspark));
    assert!(err.contains("DSpark"), "err: {err}");

    let mut dflash2 = dflash_fixture(1, true, false, None, true, true, false);
    dflash2.tensors.push(TensorSpec::new(
        "selector_hidden.weight",
        vec![32, 32],
        Fill::Rand(0.1),
    ));
    let err = refusal(config_from_fixture("dflash-2", &dflash2));
    assert!(err.contains("DFlash2"), "err: {err}");

    let mut dsv4 = dflash_fixture(1, true, false, None, true, true, false);
    dsv4.meta
        .push(("dflash.hyper_connection.count".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("dflash-dsv4", &dsv4));
    assert!(err.contains("DeepSeek-V4"), "err: {err}");

    let mut ml4 = dflash_fixture(1, true, false, None, true, true, false);
    ml4.meta
        .push(("dflash.attention.kv_lora_rank".into(), Meta::U32(16)));
    let err = refusal(config_from_fixture("dflash-ml4", &ml4));
    assert!(err.contains("Mistral-Large-4"), "err: {err}");

    let mut bad_sections = dflash_fixture(1, true, false, None, true, true, false);
    bad_sections.meta.push((
        "dflash.rope.dimension_sections".into(),
        Meta::U32Arr(vec![1, 0, 0, 1]),
    ));
    let err = refusal(config_from_fixture("dflash-bad-sections", &bad_sections));
    assert!(err.contains("dimension_sections"), "err: {err}");
}

#[test]
fn gemma4_assistant_parses_heterogeneous_layout_and_refuses_mismatches() {
    let cfg = config_from_fixture(
        "gemma4-assistant-ok",
        &gemma4_assistant_fixture(4, 8, 8, 48),
    )
    .expect("gemma4-assistant parses");
    assert!(cfg.gemma4_assistant);
    assert!(!cfg.gemma && cfg.qk_norm && cfg.sandwich_norm);
    assert_eq!(cfg.n_layer, 4);
    assert_eq!(cfg.n_embd_out, 48);
    assert_eq!(cfg.attention_scale, 1.0);
    assert_eq!(cfg.ffn_act, Some(Activation::Gelu));
    assert!(!cfg.has_own_kv(0) && !cfg.has_own_kv(1));
    assert_eq!(cfg.kv_src_layer(0), 0);
    assert_eq!(cfg.kv_src_layer(2), 0);
    assert_eq!(cfg.kv_src_layer(1), 1);
    assert_eq!(cfg.kv_src_layer(3), 1);

    let err = refusal(config_from_fixture(
        "gemma4-assistant-swa-mismatch",
        &gemma4_assistant_fixture(2, 8, 16, 48),
    ));
    assert!(err.contains("value_length_swa"), "err: {err}");

    let err = refusal(config_from_fixture(
        "gemma4-assistant-same-embd",
        &gemma4_assistant_fixture(2, 8, 8, 32),
    ));
    assert!(err.contains("embedding_length_out"), "err: {err}");

    let mut missing_rf = gemma4_assistant_fixture(2, 8, 8, 48);
    missing_rf
        .tensors
        .retain(|t| t.name != "blk.1.rope_freqs.weight");
    let err = refusal(config_from_fixture(
        "gemma4-assistant-missing-rf",
        &missing_rf,
    ));
    assert!(err.contains("blk.1.rope_freqs.weight"), "err: {err}");
}
