//! `config`'s tests of `lfm2.rs`: `lfm2` and `lfm2moe` parsing, SWA/RoPE rules, MoE gating, and
//! tensor/metadata refusals.

use super::*;
use infr_core::graph::MoeGating;

fn lfm2_fixture(
    kv: Meta,
    swa_window: Option<u32>,
    extra_meta: Vec<(String, Meta)>,
    extra_tensors: Vec<TensorSpec>,
) -> SyntheticModel {
    let mut model = arch_fixture(
        "lfm2",
        &[
            ("block_count", 4),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("feed_forward_length", 48),
            ("shortconv.l_cache", 4),
        ],
    );
    model.meta.push(("lfm2.attention.head_count_kv".into(), kv));
    model.meta.push((
        "lfm2.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-5),
    ));
    model
        .meta
        .push(("lfm2.rope.freq_base".into(), Meta::F32(1e6)));
    if let Some(w) = swa_window {
        model
            .meta
            .push(("lfm2.attention.sliding_window".into(), Meta::U32(w)));
    }
    model.meta.extend(extra_meta);

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("token_embd_norm.weight", vec![32], Fill::Gain),
    ];
    for l in 0..4 {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![32], Fill::Gain));
        tensors.push(TensorSpec::new(p("ffn_norm.weight"), vec![32], Fill::Gain));
        tensors.push(TensorSpec::new(
            p("ffn_gate.weight"),
            vec![32, 48],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_up.weight"),
            vec![32, 48],
            Fill::Rand(0.1),
        ));
        tensors.push(TensorSpec::new(
            p("ffn_down.weight"),
            vec![48, 32],
            Fill::Rand(0.1),
        ));
        if matches!(l, 0 | 2) {
            tensors.push(TensorSpec::new(
                p("shortconv.conv.weight"),
                vec![4, 32],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("shortconv.in_proj.weight"),
                vec![32, 96],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("shortconv.out_proj.weight"),
                vec![32, 32],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![32, 32],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![32, 16],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![32, 16],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_q_norm.weight"),
                vec![8],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("attn_k_norm.weight"),
                vec![8],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("attn_output.weight"),
                vec![32, 32],
                Fill::Rand(0.1),
            ));
        }
    }
    tensors.extend(extra_tensors);
    model.tensors = tensors;
    model
}

fn lfm2moe_fixture(
    dense_lead: Option<u32>,
    gating_func: Option<u8>,
    with_dense_ff: bool,
) -> SyntheticModel {
    let mut keys = vec![
        ("block_count", 4),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("shortconv.l_cache", 4),
        ("expert_count", 6),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 24),
    ];
    if with_dense_ff {
        keys.push(("feed_forward_length", 48));
    }
    let mut model = arch_fixture("lfm2moe", &keys);
    model.meta.extend([
        (
            "lfm2moe.attention.head_count_kv".into(),
            Meta::U32Arr(vec![0, 2, 0, 2]),
        ),
        (
            "lfm2moe.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("lfm2moe.rope.freq_base".into(), Meta::F32(1e6)),
    ]);
    if let Some(lead) = dense_lead {
        model
            .meta
            .push(("lfm2moe.leading_dense_block_count".into(), Meta::U32(lead)));
    }
    if let Some(gf) = gating_func {
        model.meta.push((
            "lfm2moe.expert_gating_func".into(),
            Meta::U32(u32::from(gf)),
        ));
    }

    let lead = dense_lead.unwrap_or(0) as usize;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("token_embd_norm.weight", vec![32], Fill::Gain),
    ];
    for l in 0..4 {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![32], Fill::Gain));
        tensors.push(TensorSpec::new(p("ffn_norm.weight"), vec![32], Fill::Gain));
        if matches!(l, 0 | 2) {
            tensors.push(TensorSpec::new(
                p("shortconv.conv.weight"),
                vec![4, 32],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("shortconv.in_proj.weight"),
                vec![32, 96],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("shortconv.out_proj.weight"),
                vec![32, 32],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![32, 32],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![32, 16],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![32, 16],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_q_norm.weight"),
                vec![8],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("attn_k_norm.weight"),
                vec![8],
                Fill::Gain,
            ));
            tensors.push(TensorSpec::new(
                p("attn_output.weight"),
                vec![32, 32],
                Fill::Rand(0.1),
            ));
        }
        if l < lead {
            tensors.push(TensorSpec::new(
                p("ffn_gate.weight"),
                vec![32, 48],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_up.weight"),
                vec![32, 48],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_down.weight"),
                vec![48, 32],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("ffn_gate_inp.weight"),
                vec![32, 6],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_gate_exps.weight"),
                vec![32, 24, 6],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_up_exps.weight"),
                vec![32, 24, 6],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("ffn_down_exps.weight"),
                vec![24, 32, 6],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("exp_probs_b.bias"),
                vec![6],
                Fill::Rand(0.1),
            ));
        }
    }
    model.tensors = tensors;
    model
}

#[test]
fn lfm2_parses_with_and_without_swa_and_checks_kv_heads() {
    let full = lfm2_fixture(Meta::U32Arr(vec![0, 2, 0, 2]), None, vec![], vec![]);
    let cfg = config_from_fixture("lfm2-full", &full).expect("full lfm2 parses");
    assert!(cfg.lfm2 && cfg.qk_norm && !cfg.lfm3 && !cfg.sandwich_norm && !cfg.rope_freq_factors);
    assert_eq!(cfg.n_kv, 2);
    assert_eq!(cfg.shortconv_l_cache, 4);
    assert_eq!(cfg.swa_window, 0);
    assert!(cfg.moe.is_none());
    for l in 0..4 {
        assert_eq!(cfg.is_shortconv_layer(l), matches!(l, 0 | 2));
        assert!(!cfg.is_swa_layer(l));
    }

    let swa = lfm2_fixture(Meta::U32Arr(vec![0, 2, 0, 2]), Some(8), vec![], vec![]);
    let swa_cfg = config_from_fixture("lfm2-swa", &swa).expect("swa lfm2 parses");
    assert_eq!(swa_cfg.swa_window, 8);
    assert_eq!(swa_cfg.swa_rope_theta, 1e6);
    assert!(!swa_cfg.is_swa_layer(0) && swa_cfg.is_swa_layer(1));
    assert!(!swa_cfg.is_swa_layer(2) && swa_cfg.is_swa_layer(3));

    for (kv, needle) in [
        (vec![0, 3, 0, 3], "does not divide"),
        (vec![0, 2, 0, 4], "KV heads are not supported"),
        (vec![0, 0, 0, 0], "no attention layer"),
    ] {
        let bad = lfm2_fixture(Meta::U32Arr(kv), None, vec![], vec![]);
        let err = config_from_fixture("lfm2-bad-kv", &bad)
            .expect_err("invalid head_count_kv must fail")
            .to_string();
        assert!(err.contains(needle), "{err}");
    }
}

#[test]
fn lfm2_refuses_invalid_hparams_and_tensors() {
    let mut no_eps = lfm2_fixture(Meta::U32Arr(vec![0, 2, 0, 2]), None, vec![], vec![]);
    no_eps
        .meta
        .retain(|(k, _)| k != "lfm2.attention.layer_norm_rms_epsilon");
    assert!(
        config_from_fixture("lfm2-no-eps", &no_eps)
            .expect_err("missing rms eps")
            .to_string()
            .contains("layer_norm_rms_epsilon")
    );

    let short_cache = lfm2_fixture(
        Meta::U32Arr(vec![0, 2, 0, 2]),
        None,
        vec![("lfm2.shortconv.l_cache".into(), Meta::U32(1))],
        vec![],
    );
    let mut short_cache_clean = short_cache;
    // Retain only the second (overriding) l_cache=1 entry.
    let first_idx = short_cache_clean
        .meta
        .iter()
        .position(|(k, _)| k == "lfm2.shortconv.l_cache")
        .unwrap();
    short_cache_clean.meta.remove(first_idx);
    assert!(
        config_from_fixture("lfm2-lcache-1", &short_cache_clean)
            .expect_err("l_cache < 2 must fail")
            .to_string()
            .contains("shortconv.l_cache")
    );

    let non_causal = lfm2_fixture(
        Meta::U32Arr(vec![0, 2, 0, 2]),
        None,
        vec![("lfm2.attention.causal".into(), Meta::Bool(false))],
        vec![],
    );
    assert!(
        config_from_fixture("lfm2-noncausal", &non_causal)
            .expect_err("non-causal lfm2")
            .to_string()
            .contains("non-causal")
    );

    let decision = lfm2_fixture(
        Meta::U32Arr(vec![0, 2, 0, 2]),
        None,
        vec![("lfm2.decision_block_count".into(), Meta::U32(1))],
        vec![],
    );
    assert!(
        config_from_fixture("lfm2-decision", &decision)
            .expect_err("decision lfm2")
            .to_string()
            .contains("decision-head")
    );

    let bad_val = lfm2_fixture(
        Meta::U32Arr(vec![0, 2, 0, 2]),
        None,
        vec![("lfm2.attention.value_length".into(), Meta::U32(16))],
        vec![],
    );
    assert!(
        config_from_fixture("lfm2-bad-val", &bad_val)
            .expect_err("mismatched value_length")
            .to_string()
            .contains("attention.value_length")
    );

    let mut wrong_norm = lfm2_fixture(Meta::U32Arr(vec![0, 2, 0, 2]), None, vec![], vec![]);
    for t in &mut wrong_norm.tensors {
        if t.name == "token_embd_norm.weight" {
            t.name = "output_norm.weight".into();
        }
    }
    assert!(
        config_from_fixture("lfm2-wrong-norm", &wrong_norm)
            .expect_err("output_norm instead of token_embd_norm")
            .to_string()
            .contains("token_embd_norm.weight")
    );

    let colbert = lfm2_fixture(
        Meta::U32Arr(vec![0, 2, 0, 2]),
        None,
        vec![],
        vec![TensorSpec::new(
            "dense_2_out.weight",
            vec![32, 16],
            Fill::Rand(0.1),
        )],
    );
    assert!(
        config_from_fixture("lfm2-colbert", &colbert)
            .expect_err("dense_2_out must fail")
            .to_string()
            .contains("dense_2_out")
    );

    let with_scale = lfm2_fixture(
        Meta::U32Arr(vec![0, 2, 0, 2]),
        None,
        vec![],
        vec![TensorSpec::new(
            "blk.1.attn_q.scale",
            vec![1],
            Fill::Exact(vec![1.0]),
        )],
    );
    assert!(
        config_from_fixture("lfm2-scale", &with_scale)
            .expect_err("unapplied scale must fail")
            .to_string()
            .contains(".scale")
    );

    let with_input_scale = lfm2_fixture(
        Meta::U32Arr(vec![0, 2, 0, 2]),
        None,
        vec![],
        vec![TensorSpec::new(
            "blk.1.attn_q.input_scale",
            vec![1],
            Fill::Exact(vec![1.0]),
        )],
    );
    config_from_fixture("lfm2-input-scale", &with_input_scale)
        .expect(".input_scale is ignored by llama.cpp and allowed");
}

#[test]
fn lfm2moe_parses_dense_lead_gating_and_refuses_invalid_config() {
    let lead_softmax = lfm2moe_fixture(Some(1), Some(1), true);
    let cfg = config_from_fixture("lfm2moe-softmax", &lead_softmax).expect("lfm2moe parses");
    assert!(cfg.lfm2 && cfg.qk_norm && cfg.swa_window == 0);
    assert_eq!(cfg.n_layer_dense_lead, 1);
    assert!(!cfg.is_moe_layer(0));
    assert!(cfg.is_moe_layer(1) && cfg.is_moe_layer(2) && cfg.is_moe_layer(3));
    let mc = cfg.moe.expect("moe config");
    assert_eq!(mc.gating, MoeGating::Softmax);
    assert!(mc.norm_w && !mc.weight_before);
    assert_eq!(mc.scale, 1.0);
    assert_eq!(cfg.shexp_ff, 0);

    let all_moe_sigmoid = lfm2moe_fixture(None, Some(2), false);
    let cfg_sig = config_from_fixture("lfm2moe-sigmoid", &all_moe_sigmoid)
        .expect("all-MoE lfm2moe without feed_forward_length parses");
    assert_eq!(cfg_sig.n_ff, 0);
    assert_eq!(cfg_sig.moe.expect("moe").gating, MoeGating::Sigmoid);
    assert!((0..4).all(|l| cfg_sig.is_moe_layer(l)));

    let missing_gating = lfm2moe_fixture(Some(1), None, true);
    assert!(
        config_from_fixture("lfm2moe-no-gf", &missing_gating)
            .expect_err("missing expert_gating_func")
            .to_string()
            .contains("expert_gating_func")
    );

    let zero_gating = lfm2moe_fixture(Some(1), Some(0), true);
    assert!(
        config_from_fixture("lfm2moe-gf-0", &zero_gating)
            .expect_err("expert_gating_func = 0")
            .to_string()
            .contains("expert_gating_func")
    );

    let unsupported_gating = lfm2moe_fixture(Some(1), Some(3), true);
    assert!(
        config_from_fixture("lfm2moe-gf-3", &unsupported_gating)
            .expect_err("unsupported expert_gating_func = 3")
            .to_string()
            .contains("expert_gating_func")
    );

    let mut missing_epb = lfm2moe_fixture(Some(1), Some(1), true);
    missing_epb
        .tensors
        .retain(|t| t.name != "blk.2.exp_probs_b.bias");
    assert!(
        config_from_fixture("lfm2moe-no-epb", &missing_epb)
            .expect_err("missing exp_probs_b.bias")
            .to_string()
            .contains("exp_probs_b.bias")
    );

    let missing_dense_ff = lfm2moe_fixture(Some(1), Some(1), false);
    assert!(
        config_from_fixture("lfm2moe-no-dense-ff", &missing_dense_ff)
            .expect_err("dense lead layer with n_ff = 0")
            .to_string()
            .contains("feed_forward_length")
    );
}
