//! `config`'s tests of `vlm_ocr.rs`: `qwen2vl`, `paddleocr`, and `deepseek2-ocr` metadata,
//! M-RoPE section validation, and tensor inventory checks.

use super::super::vlm_ocr::mrope_unrotated_pair;
use super::*;

fn dense_tensors(n_layer: usize, fused_qkv: bool, qkv_bias: bool, out_bias: bool) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for l in 0..n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        names.push(p("attn_norm.weight"));
        if fused_qkv {
            names.push(p("attn_qkv.weight"));
        } else {
            names.extend([p("attn_q.weight"), p("attn_k.weight"), p("attn_v.weight")]);
        }
        if qkv_bias {
            names.extend([p("attn_q.bias"), p("attn_k.bias"), p("attn_v.bias")]);
        }
        names.push(p("attn_output.weight"));
        if out_bias {
            names.push(p("attn_output.bias"));
        }
        names.extend([
            p("ffn_norm.weight"),
            p("ffn_gate.weight"),
            p("ffn_up.weight"),
            p("ffn_down.weight"),
        ]);
    }
    names
}

fn qwen2vl_fixture(sections: Option<[u32; 4]>, tensors: &[String]) -> SyntheticModel {
    let mut m = arch_fixture(
        "qwen2vl",
        &[
            ("block_count", 2),
            ("embedding_length", 16),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("feed_forward_length", 32),
        ],
    );
    m.meta.push((
        "qwen2vl.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-6),
    ));
    if let Some(sec) = sections {
        m.meta.push((
            "qwen2vl.rope.dimension_sections".into(),
            Meta::U32Arr(sec.to_vec()),
        ));
    }
    m.tensors.extend(
        tensors
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

fn paddleocr_fixture(
    sections: Option<[u32; 4]>,
    rms_eps: Option<f32>,
    tensors: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture(
        "paddleocr",
        &[
            ("block_count", 2),
            ("embedding_length", 16),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 16),
            ("attention.value_length", 16),
            ("feed_forward_length", 32),
        ],
    );
    if let Some(eps) = rms_eps {
        m.meta.push((
            "paddleocr.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    if let Some(sec) = sections {
        m.meta.push((
            "paddleocr.rope.dimension_sections".into(),
            Meta::U32Arr(sec.to_vec()),
        ));
    }
    m.tensors.extend(
        tensors
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

fn deepseek2_ocr_tensors(
    n_layer: usize,
    n_dense_lead: usize,
    fused_exps: bool,
    with_epb: bool,
) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for l in 0..n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        names.extend([
            p("attn_norm.weight"),
            p("attn_q.weight"),
            p("attn_k.weight"),
            p("attn_v.weight"),
            p("attn_output.weight"),
            p("ffn_norm.weight"),
        ]);
        if l < n_dense_lead {
            names.extend([
                p("ffn_gate.weight"),
                p("ffn_up.weight"),
                p("ffn_down.weight"),
            ]);
        } else {
            names.extend([p("ffn_gate_inp.weight"), p("ffn_down_exps.weight")]);
            if fused_exps {
                names.push(p("ffn_gate_up_exps.weight"));
            } else {
                names.extend([p("ffn_gate_exps.weight"), p("ffn_up_exps.weight")]);
            }
            if with_epb {
                names.push(p("exp_probs_b.bias"));
            }
            names.extend([
                p("ffn_gate_shexp.weight"),
                p("ffn_up_shexp.weight"),
                p("ffn_down_shexp.weight"),
            ]);
        }
    }
    names
}

fn deepseek2_ocr_fixture(
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    tensors: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("deepseek2-ocr", keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            "deepseek2-ocr.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    m.tensors.extend(
        tensors
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn mrope_sections_leaving_unrotated_pairs_are_detected() {
    assert_eq!(mrope_unrotated_pair([2, 1, 1, 0], 4), None);
    assert_eq!(mrope_unrotated_pair([16, 24, 24, 0], 64), None);
    assert_eq!(mrope_unrotated_pair([2, 1, 0, 1], 4), Some(3));
    assert_eq!(mrope_unrotated_pair([0, 0, 0, 4], 4), Some(0));
    assert_eq!(mrope_unrotated_pair([0, 0, 0, 0], 4), Some(0));
}

#[test]
fn qwen2vl_parses_mrope_sections_qkv_bias_and_refuses_bad_sections_or_tensors() {
    let names = dense_tensors(2, false, true, false);
    let cfg = config_from_fixture("qwen2vl-ok", &qwen2vl_fixture(Some([2, 1, 1, 0]), &names))
        .expect("qwen2vl fixture must parse");
    assert!(cfg.qwen2vl && cfg.permute_qk_neox && cfg.qkv_bias && !cfg.qk_norm);
    assert_eq!(cfg.rope_sections, [2, 1, 1, 0]);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));
    assert_eq!(
        (cfg.head_dim, cfg.rope_dim, cfg.n_head, cfg.n_kv),
        (8, 8, 2, 1)
    );

    // Missing sections is refused.
    let err = refusal(config_from_fixture(
        "qwen2vl-missing-sec",
        &qwen2vl_fixture(None, &names),
    ));
    assert!(
        err.contains("qwen2vl.rope.dimension_sections is missing"),
        "{err}"
    );

    // Sections assigning a pair to stream 3 are refused.
    let err = refusal(config_from_fixture(
        "qwen2vl-stream3",
        &qwen2vl_fixture(Some([2, 1, 0, 1]), &names),
    ));
    assert!(err.contains("fourth M-RoPE stream"), "{err}");

    // Unexpected attn_output.bias is refused.
    let with_out_bias = dense_tensors(2, false, true, true);
    let err = refusal(config_from_fixture(
        "qwen2vl-out-bias",
        &qwen2vl_fixture(Some([2, 1, 1, 0]), &with_out_bias),
    ));
    assert!(err.contains("attn_output.bias"), "{err}");
}

#[test]
fn paddleocr_parses_optional_out_bias_key_len_override_and_mrope_sections() {
    let names = dense_tensors(2, false, false, true);
    let cfg = config_from_fixture(
        "paddleocr-ok",
        &paddleocr_fixture(Some([2, 3, 3, 0]), Some(1e-6), &names),
    )
    .expect("paddleocr fixture must parse");
    assert!(cfg.paddleocr && cfg.permute_qk_neox && !cfg.qkv_bias && !cfg.qk_norm);
    assert_eq!(cfg.n_embd / cfg.n_head, 8);
    assert_eq!((cfg.head_dim, cfg.rope_dim), (16, 16));
    assert_eq!(cfg.rope_sections, [2, 3, 3, 0]);
    assert_eq!(cfg.rms_eps, 1e-6);

    // Absent rope.dimension_sections is refused because paddleocr dispatches MROPE.
    let err = refusal(config_from_fixture(
        "paddleocr-no-sec",
        &paddleocr_fixture(None, Some(1e-6), &names),
    ));
    assert!(err.contains("paddleocr.rope.dimension_sections"), "{err}");

    // Missing rms_eps is refused.
    let err = refusal(config_from_fixture(
        "paddleocr-no-eps",
        &paddleocr_fixture(Some([2, 3, 3, 0]), None, &names),
    ));
    assert!(
        err.contains("paddleocr.attention.layer_norm_rms_epsilon missing"),
        "{err}"
    );
}

#[test]
fn deepseek2_ocr_parses_non_mla_mha_dense_lead_and_moe_with_shared_expert() {
    const KEYS: &[(&str, u32)] = &[
        ("block_count", 3),
        ("embedding_length", 16),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 2),
        ("feed_forward_length", 32),
        ("leading_dense_block_count", 1),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 12),
        ("expert_shared_count", 2),
    ];
    let names = deepseek2_ocr_tensors(3, 1, true, true);
    let cfg = config_from_fixture(
        "ds2ocr-ok",
        &deepseek2_ocr_fixture(KEYS, Some(1e-6), &names),
    )
    .expect("deepseek2-ocr fixture must parse");
    assert!(cfg.deepseek2_ocr && !cfg.deepseek2 && cfg.permute_qk_neox && !cfg.qk_norm);
    assert_eq!(cfg.n_layer_dense_lead, 1);
    assert_eq!(cfg.shexp_ff, 24);
    assert!(!cfg.shexp_gated);
    assert!(cfg.optional_router_bias);
    assert_eq!(
        (cfg.head_dim, cfg.rope_dim, cfg.n_head, cfg.n_kv),
        (8, 8, 2, 2)
    );
    assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    let mc = cfg.moe.expect("deepseek2-ocr has MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(!mc.norm_w && !mc.weight_before);
    assert_eq!((mc.scale, mc.n_ff_exp), (1.0, 12));

    // GQA (n_kv != n_head) is refused because deepseek2-ocr is full MHA.
    let gqa_keys: Vec<(&str, u32)> = KEYS
        .iter()
        .copied()
        .map(|(k, v)| {
            if k == "attention.head_count_kv" {
                (k, 1)
            } else {
                (k, v)
            }
        })
        .collect();
    let err = refusal(config_from_fixture(
        "ds2ocr-gqa",
        &deepseek2_ocr_fixture(&gqa_keys, Some(1e-6), &names),
    ));
    assert!(err.contains("must equal"), "{err}");

    // Non-10000 freq_base is refused.
    let mut bad_theta = deepseek2_ocr_fixture(KEYS, Some(1e-6), &names);
    bad_theta
        .meta
        .push(("deepseek2-ocr.rope.freq_base".into(), Meta::F32(50000.0)));
    let err = refusal(config_from_fixture("ds2ocr-theta", &bad_theta));
    assert!(err.contains("must be 10000.0"), "{err}");
}
