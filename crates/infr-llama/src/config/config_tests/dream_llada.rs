//! `config`'s tests of `dream_llada.rs`: `dream`, `llada`, and `llada-moe` parsing,
//! bidirectional (`non_causal`) invariant, `diffusion.shift_logits`, `tokenizer.ggml.mask_token_id`
//! & special-token scan, MoE `norm_w = false` + `expert_weights_scale`, split/fused QKV + biases,
//! optional tensors, and bad-metadata / tensor-inventory refusals.

use super::*;
use infr_core::graph::MoeGating;

fn push_tokenizer_meta(model: &mut SyntheticModel, vocab: usize, tokens: Option<Vec<String>>) {
    let tok_list = tokens.unwrap_or_else(|| (0..vocab).map(|i| format!("t{i}")).collect());
    model.meta.extend([
        ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
        ("tokenizer.ggml.tokens".into(), Meta::StrArr(tok_list)),
        ("tokenizer.ggml.merges".into(), Meta::StrArr(Vec::new())),
        ("tokenizer.ggml.eos_token_id".into(), Meta::U32(2)),
        ("tokenizer.ggml.add_bos_token".into(), Meta::Bool(false)),
    ]);
}

fn dream_fixture(
    fused_qkv: bool,
    qkv_bias: bool,
    tied_head: bool,
    extra_meta: Vec<(String, Meta)>,
    extra_tensors: Vec<TensorSpec>,
) -> SyntheticModel {
    let (nl, ne, nh, nkv, hd, nff, vocab) =
        (2usize, 32usize, 4usize, 2usize, 8usize, 48usize, 24usize);
    let mut model = arch_fixture(
        "dream",
        &[
            ("block_count", nl as u32),
            ("embedding_length", ne as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkv as u32),
            ("attention.key_length", hd as u32),
            ("feed_forward_length", nff as u32),
        ],
    );
    model.meta.extend([
        (
            "dream.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("dream.rope.freq_base".into(), Meta::F32(1e6)),
        ("dream.rope.dimension_count".into(), Meta::U32(hd as u32)),
    ]);
    push_tokenizer_meta(&mut model, vocab, None);
    model.meta.extend(extra_meta);

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
    ];
    if !tied_head {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![ne, vocab],
            Fill::Rand(0.1),
        ));
    }
    for l in 0..nl {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain));
        tensors.push(TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain));
        if fused_qkv {
            tensors.push(TensorSpec::new(
                p("attn_qkv.weight"),
                vec![ne, (nh + 2 * nkv) * hd],
                Fill::Rand(0.1),
            ));
            if qkv_bias {
                tensors.push(TensorSpec::new(
                    p("attn_qkv.bias"),
                    vec![(nh + 2 * nkv) * hd],
                    Fill::Rand(0.05),
                ));
            }
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![ne, nh * hd],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![ne, nkv * hd],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![ne, nkv * hd],
                Fill::Rand(0.1),
            ));
            if qkv_bias {
                tensors.push(TensorSpec::new(
                    p("attn_q.bias"),
                    vec![nh * hd],
                    Fill::Rand(0.05),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_k.bias"),
                    vec![nkv * hd],
                    Fill::Rand(0.05),
                ));
                tensors.push(TensorSpec::new(
                    p("attn_v.bias"),
                    vec![nkv * hd],
                    Fill::Rand(0.05),
                ));
            }
        }
        tensors.push(TensorSpec::new(
            p("attn_output.weight"),
            vec![nh * hd, ne],
            Fill::Rand(0.1),
        ));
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
    }
    tensors.extend(extra_tensors);
    model.tensors = tensors;
    model
}

fn llada_fixture(
    extra_meta: Vec<(String, Meta)>,
    extra_tensors: Vec<TensorSpec>,
) -> SyntheticModel {
    let (nl, ne, nh, nkv, hd, nff, vocab) =
        (2usize, 32usize, 4usize, 2usize, 8usize, 48usize, 24usize);
    let mut model = arch_fixture(
        "llada",
        &[
            ("block_count", nl as u32),
            ("embedding_length", ne as u32),
            ("attention.head_count", nh as u32),
            ("attention.head_count_kv", nkv as u32),
            ("attention.key_length", hd as u32),
            ("feed_forward_length", nff as u32),
        ],
    );
    model.meta.extend([
        (
            "llada.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("llada.rope.freq_base".into(), Meta::F32(5e5)),
        ("llada.rope.dimension_count".into(), Meta::U32(hd as u32)),
    ]);
    push_tokenizer_meta(&mut model, vocab, None);
    model.meta.extend(extra_meta);

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output.weight", vec![ne, vocab], Fill::Rand(0.1)),
    ];
    for l in 0..nl {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![ne], Fill::Gain),
            ("ffn_norm.weight", vec![ne], Fill::Gain),
            ("attn_q.weight", vec![ne, nh * hd], Fill::Rand(0.1)),
            ("attn_k.weight", vec![ne, nkv * hd], Fill::Rand(0.1)),
            ("attn_v.weight", vec![ne, nkv * hd], Fill::Rand(0.1)),
            ("attn_output.weight", vec![nh * hd, ne], Fill::Rand(0.1)),
            ("ffn_gate.weight", vec![ne, nff], Fill::Rand(0.1)),
            ("ffn_up.weight", vec![ne, nff], Fill::Rand(0.1)),
            ("ffn_down.weight", vec![nff, ne], Fill::Rand(0.1)),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
    }
    tensors.extend(extra_tensors);
    model.tensors = tensors;
    model
}

fn llada_moe_fixture(
    with_n_ff: bool,
    expert_weights_scale: Option<f32>,
    extra_meta: Vec<(String, Meta)>,
    extra_tensors: Vec<TensorSpec>,
) -> SyntheticModel {
    let (nl, ne, nh, nkv, hd, n_exp, n_used, n_ff_exp, vocab) = (
        2usize, 32usize, 4usize, 2usize, 8usize, 4usize, 2usize, 24usize, 24usize,
    );
    let mut dims = vec![
        ("block_count", nl as u32),
        ("embedding_length", ne as u32),
        ("attention.head_count", nh as u32),
        ("attention.head_count_kv", nkv as u32),
        ("attention.key_length", hd as u32),
        ("expert_count", n_exp as u32),
        ("expert_used_count", n_used as u32),
        ("expert_feed_forward_length", n_ff_exp as u32),
    ];
    if with_n_ff {
        dims.push(("feed_forward_length", (n_ff_exp * n_used) as u32));
    }
    let mut model = arch_fixture("llada-moe", &dims);
    model.meta.extend([
        (
            "llada-moe.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("llada-moe.rope.freq_base".into(), Meta::F32(5e4)),
        (
            "llada-moe.rope.dimension_count".into(),
            Meta::U32(hd as u32),
        ),
    ]);
    if let Some(scale) = expert_weights_scale {
        model
            .meta
            .push(("llada-moe.expert_weights_scale".into(), Meta::F32(scale)));
    }
    push_tokenizer_meta(&mut model, vocab, None);
    model.meta.extend(extra_meta);

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, vocab], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output.weight", vec![ne, vocab], Fill::Rand(0.1)),
    ];
    for l in 0..nl {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![ne], Fill::Gain),
            ("ffn_norm.weight", vec![ne], Fill::Gain),
            ("attn_q_norm.weight", vec![hd], Fill::Gain),
            ("attn_k_norm.weight", vec![hd], Fill::Gain),
            ("attn_q.weight", vec![ne, nh * hd], Fill::Rand(0.1)),
            ("attn_k.weight", vec![ne, nkv * hd], Fill::Rand(0.1)),
            ("attn_v.weight", vec![ne, nkv * hd], Fill::Rand(0.1)),
            ("attn_output.weight", vec![nh * hd, ne], Fill::Rand(0.1)),
            ("ffn_gate_inp.weight", vec![ne, n_exp], Fill::Rand(0.1)),
            (
                "ffn_gate_exps.weight",
                vec![ne, n_ff_exp, n_exp],
                Fill::Rand(0.1),
            ),
            (
                "ffn_up_exps.weight",
                vec![ne, n_ff_exp, n_exp],
                Fill::Rand(0.1),
            ),
            (
                "ffn_down_exps.weight",
                vec![n_ff_exp, ne, n_exp],
                Fill::Rand(0.1),
            ),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
    }
    tensors.extend(extra_tensors);
    model.tensors = tensors;
    model
}

#[test]
fn dream_parses_neox_shift_logits_and_qkv_variants() {
    let split = config_from_fixture(
        "dream-split",
        &dream_fixture(false, true, true, Vec::new(), Vec::new()),
    )
    .expect("split dream with tied head and QKV biases parses");
    assert!(split.dream);
    assert!(split.is_text_diffusion());
    assert!(split.non_causal);
    assert!(split.permute_qk_neox);
    assert!(!split.qk_norm);
    assert!(split.qkv_bias);
    assert!(split.shift_logits);
    assert_eq!(split.mask_token, None);

    let fused = config_from_fixture(
        "dream-fused",
        &dream_fixture(
            true,
            true,
            false,
            vec![
                ("diffusion.shift_logits".into(), Meta::Str("false".into())),
                ("tokenizer.ggml.mask_token_id".into(), Meta::U32(15)),
            ],
            vec![TensorSpec::new("output.bias", vec![24], Fill::Rand(0.0))],
        ),
    )
    .expect("fused dream with explicit shift_logits=false and mask_token_id parses");
    assert!(fused.qkv_bias);
    assert!(!fused.shift_logits);
    assert_eq!(fused.mask_token, Some(15));
}

#[test]
fn llada_parses_norm_rope_mask_scan_and_optional_ignored_tensors() {
    let mut toks: Vec<String> = (0..24).map(|i| format!("t{i}")).collect();
    toks[19] = "<|mdm_mask|>".into();
    let mut m = llada_fixture(
        vec![("diffusion.shift_logits".into(), Meta::Bool(true))],
        vec![
            TensorSpec::new("rope_freqs.weight", vec![4], Fill::Gain),
            TensorSpec::new("blk.0.attn_output.bias", vec![32], Fill::Rand(0.0)),
            TensorSpec::new("blk.0.ffn_gate.bias", vec![48], Fill::Rand(0.0)),
            TensorSpec::new("blk.0.ffn_up.bias", vec![48], Fill::Rand(0.0)),
            TensorSpec::new("blk.0.ffn_down.bias", vec![32], Fill::Rand(0.0)),
        ],
    );
    m.meta.retain(|(k, _)| k != "tokenizer.ggml.tokens");
    m.meta
        .push(("tokenizer.ggml.tokens".into(), Meta::StrArr(toks)));

    let cfg = config_from_fixture("llada-ok", &m).expect("llada parses");
    assert!(cfg.llada);
    assert!(cfg.is_text_diffusion());
    assert!(cfg.non_causal);
    assert!(!cfg.permute_qk_neox);
    assert!(!cfg.qk_norm);
    assert!(cfg.shift_logits);
    assert_eq!(cfg.mask_token, Some(19));

    let default_shift = config_from_fixture(
        "llada-default-shift",
        &llada_fixture(Vec::new(), Vec::new()),
    )
    .expect("llada defaults shift_logits=false");
    assert!(!default_shift.shift_logits);
}

#[test]
fn llada_moe_parses_moe_config_without_n_ff_and_with_expert_scale() {
    let cfg = config_from_fixture(
        "llada-moe-ok",
        &llada_moe_fixture(
            false,
            Some(1.75),
            vec![("tokenizer.ggml.mask_token_id".into(), Meta::U32(23))],
            Vec::new(),
        ),
    )
    .expect("llada-moe without feed_forward_length parses");
    assert!(cfg.llada_moe);
    assert!(cfg.is_text_diffusion());
    assert!(cfg.non_causal);
    assert!(!cfg.permute_qk_neox);
    assert!(cfg.qk_norm);
    assert!(!cfg.shift_logits);
    assert_eq!(cfg.mask_token, Some(23));
    let mc = cfg.moe.expect("llada-moe carries moe config");
    assert_eq!(mc.n_expert, 4);
    assert_eq!(mc.n_used, 2);
    assert_eq!(mc.n_ff_exp, 24);
    assert_eq!(mc.gating, MoeGating::Softmax);
    assert!(!mc.norm_w);
    assert_eq!(mc.scale, 1.0);
}

#[test]
fn dream_llada_checks_refuse_causal_missing_or_unexpected_tensors_and_bad_meta() {
    // causal = true refused.
    let err = config_from_fixture(
        "dream-causal",
        &dream_fixture(
            false,
            false,
            true,
            vec![("dream.attention.causal".into(), Meta::Bool(true))],
            Vec::new(),
        ),
    )
    .expect_err("causal = true must fail")
    .to_string();
    assert!(err.contains("attention.causal"), "{err}");

    // Bad diffusion.shift_logits string refused.
    let err = config_from_fixture(
        "dream-bad-shift",
        &dream_fixture(
            false,
            false,
            true,
            vec![("diffusion.shift_logits".into(), Meta::Str("maybe".into()))],
            Vec::new(),
        ),
    )
    .expect_err("invalid diffusion.shift_logits string must fail")
    .to_string();
    assert!(err.contains("diffusion.shift_logits"), "{err}");

    // Out-of-range tokenizer.ggml.mask_token_id refused.
    let err = config_from_fixture(
        "llada-bad-mask",
        &llada_fixture(
            vec![("tokenizer.ggml.mask_token_id".into(), Meta::U32(99))],
            Vec::new(),
        ),
    )
    .expect_err("oob mask_token_id must fail")
    .to_string();
    assert!(err.contains("mask_token_id"), "{err}");

    // Unexpected tensor refused.
    let err = config_from_fixture(
        "llada-extra-tensor",
        &llada_fixture(
            Vec::new(),
            vec![TensorSpec::new(
                "blk.0.mystery.weight",
                vec![32],
                Fill::Gain,
            )],
        ),
    )
    .expect_err("unexpected tensor must fail")
    .to_string();
    assert!(err.contains("mystery.weight"), "{err}");

    // Missing output.weight on llada-moe refused.
    let mut bad_moe = llada_moe_fixture(true, None, Vec::new(), Vec::new());
    bad_moe.tensors.retain(|t| t.name != "output.weight");
    let err = config_from_fixture("llada-moe-no-head", &bad_moe)
        .expect_err("llada-moe without output.weight must fail")
        .to_string();
    assert!(err.contains("output.weight"), "{err}");

    // Missing QK-norm on llada-moe refused.
    let mut no_qnorm = llada_moe_fixture(true, None, Vec::new(), Vec::new());
    no_qnorm
        .tensors
        .retain(|t| t.name != "blk.1.attn_q_norm.weight");
    let err = config_from_fixture("llada-moe-no-qnorm", &no_qnorm)
        .expect_err("llada-moe without attn_q_norm must fail")
        .to_string();
    assert!(err.contains("attn_q_norm"), "{err}");
}
