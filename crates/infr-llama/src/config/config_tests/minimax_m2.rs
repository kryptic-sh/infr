//! `config`'s tests of `minimax_m2.rs` and `minimax-m2` parsing/refusals.

use super::*;

/// Minimal valid metadata keys for a 2-layer `minimax-m2` GGUF.
const MINIMAX_M2_KEYS: &[(&str, u32)] = &[
    ("block_count", 2),
    ("embedding_length", 64),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("rope.dimension_count", 8),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 32),
    ("expert_gating_func", 2),
];

/// Every tensor `minimax-m2.cpp::load_arch_tensors` requires for 2 layers.
fn minimax_m2_tensor_names() -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for l in 0..2 {
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "exp_probs_b.bias",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
    }
    names
}

fn minimax_m2_fixture(
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("minimax-m2", keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            "minimax-m2.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

/// `minimax-m2` parses full-projection QK-norm, partial NEOX RoPE, and routed-only MoE, even
/// when `feed_forward_length` is absent (the reference never reads it).
#[test]
fn minimax_m2_parses_full_proj_qk_norm_partial_rope_and_moe() {
    let names = minimax_m2_tensor_names();
    let cfg = config_from_fixture(
        "mm2-parse",
        &minimax_m2_fixture(MINIMAX_M2_KEYS, Some(1e-6), &names),
    )
    .expect("minimax-m2 fixture must parse");
    assert!(cfg.minimax_m2 && cfg.full_proj_qk_norm && cfg.qk_norm && cfg.permute_qk_neox);
    assert_eq!((cfg.head_dim, cfg.rope_dim), (16, 8));
    assert_eq!((cfg.n_head, cfg.n_kv), (4, 2));
    assert_eq!(cfg.n_ff, 0);
    assert_eq!(cfg.shexp_ff, 0);
    assert!(!cfg.qkv_bias && !cfg.attn_output_bias && !cfg.optional_router_bias);
    let mc = cfg.moe.expect("minimax-m2 is MoE");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 32));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && !mc.weight_before);
    assert_eq!(mc.scale, 1.0);
    assert!((0..cfg.n_layer).all(|l| cfg.is_moe_layer(l)));

    // `expert_gating_func` selects softmax / sigmoid / sqrt-softplus, and `feed_forward_length`
    // is accepted when present too.
    for (gf, want) in [
        (1u32, infr_core::graph::MoeGating::Softmax),
        (2, infr_core::graph::MoeGating::Sigmoid),
        (4, infr_core::graph::MoeGating::SqrtSoftplus),
    ] {
        let mut keys: Vec<(&str, u32)> = MINIMAX_M2_KEYS
            .iter()
            .copied()
            .filter(|(k, _)| *k != "expert_gating_func")
            .collect();
        keys.push(("expert_gating_func", gf));
        keys.push(("feed_forward_length", 32));
        let cfg = config_from_fixture(
            &format!("mm2-gf-{gf}"),
            &minimax_m2_fixture(&keys, Some(1e-6), &names),
        )
        .expect("valid expert_gating_func parses");
        assert_eq!(cfg.moe.expect("moe").gating, want);
        assert_eq!(cfg.n_ff, 32);
    }
}

/// `minimax-m2` refuses missing required keys (`rms_epsilon`, `expert_gating_func`,
/// `expert_feed_forward_length`), unsupported gating/groups/value width/non-causal files,
/// missing required tensors, unexpected tensors, and applied `.scale` weights.
#[test]
fn minimax_m2_refuses_missing_or_invalid_keys_and_tensors() {
    let names = minimax_m2_tensor_names();
    let keys_without = |drop: &str| -> Vec<(&str, u32)> {
        MINIMAX_M2_KEYS
            .iter()
            .copied()
            .filter(|(k, _)| *k != drop)
            .collect()
    };

    // Missing rms_epsilon.
    let err = refusal(config_from_fixture(
        "mm2-no-eps",
        &minimax_m2_fixture(MINIMAX_M2_KEYS, None, &names),
    ));
    assert!(err.contains("layer_norm_rms_epsilon missing"), "{err}");

    // Missing or unsupported expert_gating_func.
    let err = refusal(config_from_fixture(
        "mm2-no-gf",
        &minimax_m2_fixture(&keys_without("expert_gating_func"), Some(1e-6), &names),
    ));
    assert!(err.contains("expert_gating_func missing"), "{err}");
    for bad_gf in [0u32, 3, 9] {
        let mut keys = keys_without("expert_gating_func");
        keys.push(("expert_gating_func", bad_gf));
        let err = refusal(config_from_fixture(
            &format!("mm2-bad-gf-{bad_gf}"),
            &minimax_m2_fixture(&keys, Some(1e-6), &names),
        ));
        assert!(
            err.contains(&format!("expert_gating_func = {bad_gf}")),
            "{err}"
        );
    }

    // Missing or mixed expert_feed_forward_length.
    let err = refusal(config_from_fixture(
        "mm2-no-eff",
        &minimax_m2_fixture(
            &keys_without("expert_feed_forward_length"),
            Some(1e-6),
            &names,
        ),
    ));
    assert!(err.contains("expert_feed_forward_length missing"), "{err}");
    let mut mixed = minimax_m2_fixture(
        &keys_without("expert_feed_forward_length"),
        Some(1e-6),
        &names,
    );
    mixed.meta.push((
        "minimax-m2.expert_feed_forward_length".into(),
        Meta::U32Arr(vec![32, 64]),
    ));
    let err = refusal(config_from_fixture("mm2-mixed-eff", &mixed));
    assert!(err.contains("expert_feed_forward_length"), "{err}");

    // Group-limited routing > 1, mismatched value_length, non-causal.
    let mut grouped = minimax_m2_fixture(MINIMAX_M2_KEYS, Some(1e-6), &names);
    grouped
        .meta
        .push(("minimax-m2.expert_group_count".into(), Meta::U32(2)));
    let err = refusal(config_from_fixture("mm2-groups", &grouped));
    assert!(err.contains("expert_group_count = 2"), "{err}");

    let mut bad_val = keys_without("attention.value_length");
    bad_val.push(("attention.value_length", 32));
    let err = refusal(config_from_fixture(
        "mm2-bad-val",
        &minimax_m2_fixture(&bad_val, Some(1e-6), &names),
    ));
    assert!(err.contains("attention.value_length = 32"), "{err}");

    let mut non_causal = minimax_m2_fixture(MINIMAX_M2_KEYS, Some(1e-6), &names);
    non_causal
        .meta
        .push(("minimax-m2.attention.causal".into(), Meta::Bool(false)));
    let err = refusal(config_from_fixture("mm2-noncausal", &non_causal));
    assert!(err.contains("attention.causal = false"), "{err}");

    // Missing required tensor and unexpected extra tensor.
    for missing_name in [
        "output.weight",
        "blk.1.exp_probs_b.bias",
        "blk.0.attn_q_norm.weight",
    ] {
        let trimmed: Vec<String> = names
            .iter()
            .filter(|n| n.as_str() != missing_name)
            .cloned()
            .collect();
        let err = refusal(config_from_fixture(
            "mm2-missing-t",
            &minimax_m2_fixture(MINIMAX_M2_KEYS, Some(1e-6), &trimmed),
        ));
        assert!(err.contains(&format!("{missing_name} is missing")), "{err}");
    }

    let mut extra = minimax_m2_fixture(MINIMAX_M2_KEYS, Some(1e-6), &names);
    extra.tensors.push(TensorSpec::new(
        "blk.0.ffn_gate.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err = refusal(config_from_fixture("mm2-extra-t", &extra));
    assert!(
        err.contains("blk.0.ffn_gate.weight is not a tensor"),
        "{err}"
    );

    // `.scale` on attn_q/attn_output/output is refused, while `.scale` on ffn_down_exps is ignored.
    let mut with_exps_scale = minimax_m2_fixture(MINIMAX_M2_KEYS, Some(1e-6), &names);
    with_exps_scale.tensors.push(TensorSpec::new(
        "blk.0.ffn_down_exps.scale",
        vec![1],
        Fill::Exact(vec![0.5]),
    ));
    config_from_fixture("mm2-exps-scale", &with_exps_scale)
        .expect("ffn_down_exps.scale is ignored by minimax-m2.cpp");

    let mut with_q_scale = minimax_m2_fixture(MINIMAX_M2_KEYS, Some(1e-6), &names);
    with_q_scale.tensors.push(TensorSpec::new(
        "blk.0.attn_q.scale",
        vec![1],
        Fill::Exact(vec![0.5]),
    ));
    let err = refusal(config_from_fixture("mm2-q-scale", &with_q_scale));
    assert!(err.contains("blk.0.attn_q.scale"), "{err}");
}
