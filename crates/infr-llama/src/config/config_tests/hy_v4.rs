//! `config`'s tests of `hy_v4.rs` and `hy_v4` parsing/refusals.

use super::*;

const HY_V4_KEYS: &[(&str, u32)] = &[
    ("block_count", 3),
    ("embedding_length", 32),
    ("feed_forward_length", 48),
    ("leading_dense_block_count", 1),
    ("attention.head_count", 2),
    ("attention.q_lora_rank", 16),
    ("attention.kv_lora_rank", 12),
    ("attention.key_length_mla", 14),
    ("attention.value_length_mla", 10),
    ("rope.dimension_count", 6),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 20),
    ("expert_shared_count", 2),
    ("expert_gating_func", 2),
    ("hyper_connection.count", 2),
];

fn hy_v4_tensor_names(dense_lead: usize, indexer_full: &[bool]) -> Vec<String> {
    let mut names = vec![
        "output_norm.weight".into(),
        "output.weight".into(),
        "output_hc_fn.weight".into(),
        "output_hc_base.weight".into(),
        "output_hc_scale.weight".into(),
    ];
    for (l, &full_ix) in indexer_full.iter().enumerate() {
        for n in [
            "attn_norm.weight",
            "attn_sinks.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "attn_gate.weight",
            "hc_attn_fn.weight",
            "hc_attn_base.weight",
            "hc_attn_scale.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_base.weight",
            "hc_ffn_scale.weight",
            "ffn_norm.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
        if full_ix {
            for n in [
                "indexer.attn_q_b.weight",
                "indexer.attn_k.weight",
                "indexer.k_norm.weight",
                "indexer.k_norm.bias",
                "indexer.proj.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
        if l < dense_lead {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
                "exp_probs_b.bias",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
    }
    names
}

fn hy_v4_fixture(
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    hc_floats: Option<(f32, f32)>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("hy_v4", keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            "hy_v4.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    if let Some((eps, mag)) = hc_floats {
        m.meta
            .push(("hy_v4.hyper_connection.epsilon".into(), Meta::F32(eps)));
        m.meta
            .push(("hy_v4.hyper_connection.magnitude".into(), Meta::F32(mag)));
    }
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn hy_v4_parses_ihc_gated_mla_dsa_and_dense_lead_moe() {
    let names = hy_v4_tensor_names(1, &[true, false, true]);
    let mut model = hy_v4_fixture(HY_V4_KEYS, Some(1e-6), Some((0.05, 1.5)), &names);
    model
        .meta
        .push(("hy_v4.attention.indexer.head_count".into(), Meta::U32(2)));
    model
        .meta
        .push(("hy_v4.attention.indexer.key_length".into(), Meta::U32(10)));
    model
        .meta
        .push(("hy_v4.attention.indexer.top_k".into(), Meta::U32(4)));
    model.meta.push((
        "hy_v4.attention.indexer.types".into(),
        Meta::U32Arr(vec![1, 0, 1]),
    ));
    model
        .meta
        .push(("hy_v4.swiglu_clamp_exp".into(), Meta::F32(6.5)));
    model
        .meta
        .push(("hy_v4.expert_weights_norm".into(), Meta::Bool(true)));
    model
        .meta
        .push(("hy_v4.expert_weights_scale".into(), Meta::F32(2.5)));

    let cfg = config_from_fixture("hyv4-dsa", &model).expect("hy_v4 DSA fixture must parse");
    assert!(cfg.hy_v4 && !cfg.deepseek2 && !cfg.deepseek32 && !cfg.deepseek4);
    assert!(!cfg.permute_qk_neox && !cfg.qk_norm && !cfg.is_lite);
    assert_eq!((cfg.n_layer, cfg.n_layer_dense_lead, cfg.n_ff), (3, 1, 48));
    assert_eq!(
        (cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rope_dim),
        (2, 1, 14, 6)
    );
    assert_eq!(
        (
            cfg.q_lora_rank,
            cfg.kv_lora_rank,
            cfg.head_k_mla,
            cfg.v_head_dim,
            cfg.qk_rope_dim
        ),
        (16, 12, 8, 10, 6)
    );
    assert_eq!((cfg.hc_mult, cfg.hc_eps, cfg.hc_magnitude), (2, 0.05, 1.5));
    assert_eq!(
        (cfg.indexer_n_head, cfg.indexer_head_size, cfg.indexer_top_k),
        (2, 10, 4)
    );
    assert_eq!(cfg.norm_eps, cfg.rms_eps);
    assert!(cfg.is_indexer_full(0) && !cfg.is_indexer_full(1) && cfg.is_indexer_full(2));
    assert_eq!(cfg.swiglu_clamp_exp, vec![6.5; 3]);
    assert!(cfg.swiglu_clamp_shexp.is_empty());
    assert_eq!(cfg.shexp_ff, 40);
    assert!(!cfg.shexp_gated && cfg.optional_router_bias);
    assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    assert!(cfg.can_truncate_to_depth());

    let mc = cfg.moe.expect("hy_v4 MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && !mc.weight_before && mc.scale == 2.5);
}

#[test]
fn hy_v4_parses_without_dsa_indexer_and_without_clamp() {
    let names = hy_v4_tensor_names(1, &[false, false, false]);
    let model = hy_v4_fixture(HY_V4_KEYS, Some(1e-5), Some((0.1, 2.0)), &names);
    let cfg = config_from_fixture("hyv4-nodsa", &model).expect("hy_v4 without DSA must parse");
    assert_eq!(
        (cfg.indexer_n_head, cfg.indexer_head_size, cfg.indexer_top_k),
        (0, 0, 0)
    );
    assert!(!(0..cfg.n_layer).any(|l| cfg.is_indexer_full(l)));
    assert!(cfg.swiglu_clamp_exp.is_empty());
    assert_eq!(cfg.norm_eps, 0.0);
}

#[test]
fn hy_v4_refuses_invalid_metadata_and_unexpected_tensors() {
    // Missing rms_eps.
    let names = hy_v4_tensor_names(1, &[false, false, false]);
    let err = refusal(config_from_fixture(
        "hyv4-no-eps",
        &hy_v4_fixture(HY_V4_KEYS, None, Some((0.1, 2.0)), &names),
    ));
    assert!(err.contains("layer_norm_rms_epsilon"), "{err}");

    // Missing hyper_connection.magnitude.
    let err = refusal(config_from_fixture(
        "hyv4-no-hc-mag",
        &hy_v4_fixture(HY_V4_KEYS, Some(1e-6), None, &names),
    ));
    assert!(err.contains("hyper_connection.epsilon"), "{err}");

    // Layer 0 cannot be a shared indexer when DSA is active.
    let dsa_names = hy_v4_tensor_names(1, &[true, false, true]);
    let mut bad_ix0 = hy_v4_fixture(HY_V4_KEYS, Some(1e-6), Some((0.1, 2.0)), &dsa_names);
    bad_ix0
        .meta
        .push(("hy_v4.attention.indexer.head_count".into(), Meta::U32(2)));
    bad_ix0
        .meta
        .push(("hy_v4.attention.indexer.key_length".into(), Meta::U32(10)));
    bad_ix0
        .meta
        .push(("hy_v4.attention.indexer.top_k".into(), Meta::U32(4)));
    bad_ix0.meta.push((
        "hy_v4.attention.indexer.types".into(),
        Meta::U32Arr(vec![0, 1, 1]),
    ));
    let err = refusal(config_from_fixture("hyv4-shared-l0", &bad_ix0));
    assert!(err.contains("must be full"), "{err}");

    // Shared layer carrying indexer tensors is rejected.
    let mut extra_ix = hy_v4_fixture(
        HY_V4_KEYS,
        Some(1e-6),
        Some((0.1, 2.0)),
        &hy_v4_tensor_names(1, &[true, true, true]),
    );
    extra_ix
        .meta
        .push(("hy_v4.attention.indexer.head_count".into(), Meta::U32(2)));
    extra_ix
        .meta
        .push(("hy_v4.attention.indexer.key_length".into(), Meta::U32(10)));
    extra_ix
        .meta
        .push(("hy_v4.attention.indexer.top_k".into(), Meta::U32(4)));
    extra_ix.meta.push((
        "hy_v4.attention.indexer.types".into(),
        Meta::U32Arr(vec![1, 0, 1]),
    ));
    let err = refusal(config_from_fixture("hyv4-extra-ix", &extra_ix));
    assert!(err.contains("blk.1.indexer."), "{err}");

    // Bad indexer key_length <= rope_dim.
    let mut narrow_ix = hy_v4_fixture(HY_V4_KEYS, Some(1e-6), Some((0.1, 2.0)), &dsa_names);
    narrow_ix
        .meta
        .push(("hy_v4.attention.indexer.head_count".into(), Meta::U32(2)));
    narrow_ix
        .meta
        .push(("hy_v4.attention.indexer.key_length".into(), Meta::U32(6)));
    narrow_ix
        .meta
        .push(("hy_v4.attention.indexer.top_k".into(), Meta::U32(4)));
    narrow_ix.meta.push((
        "hy_v4.attention.indexer.types".into(),
        Meta::U32Arr(vec![1, 0, 1]),
    ));
    let err = refusal(config_from_fixture("hyv4-narrow-ix", &narrow_ix));
    assert!(err.contains("bad indexer head count / key length"), "{err}");

    // Applied `.scale` tensor is refused.
    let mut scaled = hy_v4_fixture(HY_V4_KEYS, Some(1e-6), Some((0.1, 2.0)), &names);
    scaled.tensors.push(TensorSpec::new(
        "blk.0.attn_gate.scale",
        vec![1],
        Fill::Exact(vec![1.0]),
    ));
    let err = refusal(config_from_fixture("hyv4-scale", &scaled));
    assert!(err.contains("blk.0.attn_gate.scale"), "{err}");
}
