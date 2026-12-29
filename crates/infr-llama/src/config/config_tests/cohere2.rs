//! `config`'s tests of `cohere2.rs`: `cohere2` and `cohere2moe` parsing, SWA/NoPE patterns,
//! LayerNorm vs RMSNorm selection, MoE + shared expert rules, NextN skipping, and tensor/metadata
//! refusals.

use super::*;
use infr_core::graph::MoeGating;

fn cohere2_fixture(
    swa_pattern: Option<Meta>,
    extra_meta: Vec<(String, Meta)>,
    extra_tensors: Vec<TensorSpec>,
) -> SyntheticModel {
    let mut model = arch_fixture(
        "cohere2",
        &[
            ("block_count", 4),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 8),
            ("feed_forward_length", 48),
            ("attention.sliding_window", 4),
        ],
    );
    model.meta.extend([
        (
            "cohere2.attention.layer_norm_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("cohere2.logit_scale".into(), Meta::F32(0.0625)),
        ("cohere2.rope.freq_base".into(), Meta::F32(1e4)),
    ]);
    if let Some(pat) = swa_pattern {
        model
            .meta
            .push(("cohere2.attention.sliding_window_pattern".into(), pat));
    }
    model.meta.extend(extra_meta);

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
    ];
    for l in 0..4 {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("attn_q.weight", vec![32, 32], Fill::Rand(0.1)),
            ("attn_k.weight", vec![32, 16], Fill::Rand(0.1)),
            ("attn_v.weight", vec![32, 16], Fill::Rand(0.1)),
            ("attn_output.weight", vec![32, 32], Fill::Rand(0.1)),
            ("ffn_gate.weight", vec![32, 48], Fill::Rand(0.1)),
            ("ffn_up.weight", vec![32, 48], Fill::Rand(0.1)),
            ("ffn_down.weight", vec![48, 32], Fill::Rand(0.1)),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
    }
    tensors.extend(extra_tensors);
    model.tensors = tensors;
    model
}

fn cohere2moe_fixture(
    dense_lead: u32,
    norm_eps: Option<f32>,
    rms_eps: Option<f32>,
    gating_func: Option<u8>,
    shared_count: Option<u32>,
    fused_exps: bool,
    n_nextn: u32,
) -> SyntheticModel {
    let n_all = 4 + n_nextn;
    let mut model = arch_fixture(
        "cohere2moe",
        &[
            ("block_count", n_all),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 16),
            ("feed_forward_length", 48),
            ("attention.sliding_window", 4),
            ("leading_dense_block_count", dense_lead),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 24),
        ],
    );
    model.meta.extend([
        ("cohere2moe.logit_scale".into(), Meta::F32(0.125)),
        ("cohere2moe.rope.freq_base".into(), Meta::F32(1e4)),
    ]);
    if let Some(eps) = norm_eps {
        model.meta.push((
            "cohere2moe.attention.layer_norm_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    if let Some(eps) = rms_eps {
        model.meta.push((
            "cohere2moe.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    if let Some(gf) = gating_func {
        model.meta.push((
            "cohere2moe.expert_gating_func".into(),
            Meta::U32(u32::from(gf)),
        ));
    }
    if let Some(sc) = shared_count {
        model
            .meta
            .push(("cohere2moe.expert_shared_count".into(), Meta::U32(sc)));
    }
    if n_nextn > 0 {
        model
            .meta
            .push(("cohere2moe.nextn_predict_layers".into(), Meta::U32(n_nextn)));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
    ];
    for l in 0..4usize {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("attn_q.weight", vec![32, 64], Fill::Rand(0.1)),
            ("attn_k.weight", vec![32, 32], Fill::Rand(0.1)),
            ("attn_v.weight", vec![32, 32], Fill::Rand(0.1)),
            ("attn_output.weight", vec![64, 32], Fill::Rand(0.1)),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
        if l < dense_lead as usize {
            for (name, shape) in [
                ("ffn_gate.weight", vec![32, 48]),
                ("ffn_up.weight", vec![32, 48]),
                ("ffn_down.weight", vec![48, 32]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
        } else {
            tensors.push(TensorSpec::new(
                p("ffn_gate_inp.weight"),
                vec![32, 4],
                Fill::Rand(0.1),
            ));
            if fused_exps {
                tensors.push(TensorSpec::new(
                    p("ffn_gate_up_exps.weight"),
                    vec![32, 48, 4],
                    Fill::Rand(0.1),
                ));
            } else {
                tensors.push(TensorSpec::new(
                    p("ffn_gate_exps.weight"),
                    vec![32, 24, 4],
                    Fill::Rand(0.1),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_up_exps.weight"),
                    vec![32, 24, 4],
                    Fill::Rand(0.1),
                ));
            }
            tensors.push(TensorSpec::new(
                p("ffn_down_exps.weight"),
                vec![24, 32, 4],
                Fill::Rand(0.1),
            ));
            if shared_count.unwrap_or(0) > 0 {
                tensors.push(TensorSpec::new(
                    p("ffn_gate_shexp.weight"),
                    vec![32, 24],
                    Fill::Rand(0.1),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_up_shexp.weight"),
                    vec![32, 24],
                    Fill::Rand(0.1),
                ));
                tensors.push(TensorSpec::new(
                    p("ffn_down_shexp.weight"),
                    vec![24, 32],
                    Fill::Rand(0.1),
                ));
            }
        }
    }
    for l in 4..n_all as usize {
        tensors.push(TensorSpec::new(
            format!("blk.{l}.nextn.eh_proj.weight"),
            vec![64, 32],
            Fill::Rand(0.1),
        ));
    }
    model.tensors = tensors;
    model
}

#[test]
fn cohere2_parses_swa_nope_pattern_and_refuses_bad_metadata_or_tensors() {
    let default_pat = cohere2_fixture(None, vec![], vec![]);
    let cfg = config_from_fixture("cohere2-default", &default_pat).expect("cohere2 parses");
    assert!(cfg.cohere2 && cfg.layer_norm && !cfg.qk_norm && !cfg.permute_qk_neox);
    assert_eq!(cfg.norm_eps, 1e-5);
    assert_eq!(cfg.logit_scale, 0.0625);
    assert_eq!(cfg.swa_window, 4);
    assert_eq!(cfg.swa_layers, vec![true, true, true, false]);
    assert_eq!(cfg.rope_pattern, vec![true, true, true, false]);
    assert!(!cfg.is_nope_layer(0) && !cfg.is_nope_layer(2) && cfg.is_nope_layer(3));
    assert!(!cfg.can_truncate_to_depth());

    let bool_pat = cohere2_fixture(
        Some(Meta::BoolArr(vec![false, true, false, true])),
        vec![],
        vec![],
    );
    let cfg_arr = config_from_fixture("cohere2-arr", &bool_pat).expect("cohere2 array parses");
    assert_eq!(cfg_arr.swa_layers, vec![false, true, false, true]);
    assert_eq!(cfg_arr.rope_pattern, vec![false, true, false, true]);

    let mut missing_ls = cohere2_fixture(None, vec![], vec![]);
    missing_ls.meta.retain(|(k, _)| k != "cohere2.logit_scale");
    let err_ls = config_from_fixture("cohere2-no-ls", &missing_ls)
        .expect_err("missing logit_scale must fail")
        .to_string();
    assert!(err_ls.contains("cohere2.logit_scale"), "{err_ls}");

    let mut missing_eps = cohere2_fixture(None, vec![], vec![]);
    missing_eps
        .meta
        .retain(|(k, _)| k != "cohere2.attention.layer_norm_epsilon");
    let err_eps = config_from_fixture("cohere2-no-eps", &missing_eps)
        .expect_err("missing layer_norm_epsilon must fail")
        .to_string();
    assert!(
        err_eps.contains("cohere2.attention.layer_norm_epsilon"),
        "{err_eps}"
    );

    for (tag, bad) in [
        ("cohere2-zero-eps", 0.0),
        ("cohere2-neg-eps", -1e-5),
        ("cohere2-nan-eps", f32::NAN),
        ("cohere2-inf-eps", f32::INFINITY),
    ] {
        let mut bad_eps = cohere2_fixture(None, vec![], vec![]);
        bad_eps
            .meta
            .retain(|(k, _)| k != "cohere2.attention.layer_norm_epsilon");
        bad_eps.meta.push((
            "cohere2.attention.layer_norm_epsilon".into(),
            Meta::F32(bad),
        ));
        let err = refusal(config_from_fixture(tag, &bad_eps));
        assert!(
            err.contains("cohere2.attention.layer_norm_epsilon") && err.contains("finite positive"),
            "{tag}: {err}"
        );
    }

    let extra_ffn_norm = cohere2_fixture(
        None,
        vec![],
        vec![TensorSpec::new(
            "blk.0.ffn_norm.weight",
            vec![32],
            Fill::Gain,
        )],
    );
    let err_extra = config_from_fixture("cohere2-ffn-norm", &extra_ffn_norm)
        .expect_err("unexpected ffn_norm must fail")
        .to_string();
    assert!(err_extra.contains("blk.0.ffn_norm.weight"), "{err_extra}");
}

#[test]
fn cohere2moe_parses_dual_norms_dense_lead_rope_moe_and_nextn() {
    let ln_model = cohere2moe_fixture(1, Some(1e-5), None, None, Some(1), false, 1);
    let cfg = config_from_fixture("cohere2moe-ln", &ln_model).expect("cohere2moe LN parses");
    assert!(cfg.cohere2 && cfg.layer_norm && cfg.moe.is_some());
    assert_eq!(cfg.n_layer, 4);
    assert_eq!(cfg.n_layer_nextn, 1);
    assert_eq!(cfg.n_layer_dense_lead, 1);
    // `dense_first = true` with default period 4 -> layers [F, T, T, T]; dense prefix il < 1
    // keeps RoPE -> `rope_pattern = [T, T, T, T]`.
    assert_eq!(cfg.swa_layers, vec![false, true, true, true]);
    assert_eq!(cfg.rope_pattern, vec![true, true, true, true]);
    assert_eq!(cfg.shexp_ff, 24);
    assert!(!cfg.shexp_gated);
    let mc = cfg.moe.expect("moe");
    assert_eq!(mc.gating, MoeGating::Sigmoid);
    assert!(!mc.norm_w);

    let rms_model = cohere2moe_fixture(0, Some(1e-5), Some(1e-6), Some(1), None, true, 0);
    let cfg_rms = config_from_fixture("cohere2moe-rms", &rms_model).expect("cohere2moe RMS parses");
    assert!(cfg_rms.cohere2 && !cfg_rms.layer_norm);
    assert_eq!(cfg_rms.rms_eps, 1e-6);
    // With dense_lead = 0, layer 0 is non-SWA and NoPE!
    assert_eq!(cfg_rms.swa_layers, vec![false, true, true, true]);
    assert_eq!(cfg_rms.rope_pattern, vec![false, true, true, true]);
    assert!(cfg_rms.is_nope_layer(0) && !cfg_rms.is_nope_layer(1));
    assert_eq!(cfg_rms.shexp_ff, 0);
    assert_eq!(cfg_rms.moe.expect("moe").gating, MoeGating::Softmax);
    assert!(cfg_rms.is_fused_exps_layer(0));

    let no_eps = cohere2moe_fixture(1, None, None, None, None, false, 0);
    let err_no_eps = config_from_fixture("cohere2moe-no-eps", &no_eps)
        .expect_err("missing both norm eps must fail")
        .to_string();
    assert!(
        err_no_eps.contains("Cohere2 MoE norm epsilon"),
        "{err_no_eps}"
    );

    // Zero layer_norm_rms_epsilon falls back to LayerNorm, which still needs a positive
    // layer_norm_epsilon. Non-finite or negative layer_norm_rms_epsilon is always refused.
    let zero_rms_no_ln = cohere2moe_fixture(1, None, Some(0.0), None, None, false, 0);
    let err_zero = refusal(config_from_fixture(
        "cohere2moe-zero-rms-no-ln",
        &zero_rms_no_ln,
    ));
    assert!(
        err_zero.contains("cohere2moe.attention.layer_norm_epsilon")
            && err_zero.contains("finite positive"),
        "{err_zero}"
    );
    for (tag, bad) in [
        ("cohere2moe-neg-rms", -1e-5),
        ("cohere2moe-nan-rms", f32::NAN),
        ("cohere2moe-inf-rms", f32::INFINITY),
    ] {
        let bad_rms = cohere2moe_fixture(1, Some(1e-5), Some(bad), None, None, false, 0);
        let err = refusal(config_from_fixture(tag, &bad_rms));
        assert!(
            err.contains("cohere2moe.attention.layer_norm_rms_epsilon")
                && err.contains("finite positive"),
            "{tag}: {err}"
        );
    }

    let mut no_dense_lead = cohere2moe_fixture(1, Some(1e-5), None, None, None, false, 0);
    no_dense_lead
        .meta
        .retain(|(k, _)| k != "cohere2moe.leading_dense_block_count");
    let err_lead = config_from_fixture("cohere2moe-no-lead", &no_dense_lead)
        .expect_err("missing leading_dense_block_count must fail")
        .to_string();
    assert!(
        err_lead.contains("cohere2moe.leading_dense_block_count"),
        "{err_lead}"
    );
}
