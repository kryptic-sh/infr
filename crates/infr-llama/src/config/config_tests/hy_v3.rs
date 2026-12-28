//! `config`'s tests of `hy_v3.rs` and `hy_v3` parsing/refusals.

use super::*;

/// Minimal valid metadata keys for a 3-layer `hy_v3` GGUF (1 dense lead + 2 MoE layers).
const HY_V3_KEYS: &[(&str, u32)] = &[
    ("block_count", 3),
    ("embedding_length", 64),
    ("feed_forward_length", 96),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("rope.dimension_count", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 32),
    ("expert_shared_feed_forward_length", 48),
];

/// Valid tensor names for a 3-layer `hy_v3` model (layer 0 dense, layers 1..3 MoE with fused
/// `ffn_gate_up_exps` and `exp_probs_b`, plus optional shared expert).
fn hy_v3_tensor_names(dense_lead: usize, fused_exps: bool, with_shexp: bool) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for l in 0..3 {
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
        if l < dense_lead {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            names.push(format!("blk.{l}.ffn_gate_inp.weight"));
            names.push(format!("blk.{l}.ffn_down_exps.weight"));
            names.push(format!("blk.{l}.exp_probs_b"));
            if fused_exps {
                names.push(format!("blk.{l}.ffn_gate_up_exps.weight"));
            } else {
                names.push(format!("blk.{l}.ffn_gate_exps.weight"));
                names.push(format!("blk.{l}.ffn_up_exps.weight"));
            }
            if with_shexp {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    names.push(format!("blk.{l}.{n}"));
                }
            }
        }
    }
    names
}

fn hy_v3_fixture(keys: &[(&str, u32)], rms_eps: Option<f32>, names: &[String]) -> SyntheticModel {
    let mut m = arch_fixture("hy_v3", keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            "hy_v3.attention.layer_norm_rms_epsilon".into(),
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

#[test]
fn hy_v3_parses_dense_lead_sigmoid_moe_fused_exps_and_shared_expert() {
    let names = hy_v3_tensor_names(1, true, true);
    let cfg = config_from_fixture("hyv3-parse", &hy_v3_fixture(HY_V3_KEYS, Some(1e-6), &names))
        .expect("hy_v3 fixture must parse");
    assert!(cfg.hy_v3 && cfg.qk_norm && !cfg.full_proj_qk_norm && !cfg.permute_qk_neox);
    assert_eq!((cfg.n_layer, cfg.n_layer_dense_lead, cfg.n_ff), (3, 1, 96));
    assert_eq!(
        (cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rope_dim),
        (4, 2, 16, 16)
    );
    assert_eq!((cfg.shexp_ff, cfg.shexp_gated), (48, false));
    assert!(cfg.optional_router_bias && !cfg.qkv_bias && !cfg.attn_output_bias);
    assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    assert!(cfg.is_fused_exps_layer(1) && cfg.is_fused_exps_layer(2));
    let mc = cfg.moe.expect("hy_v3 is MoE");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 32));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(!mc.norm_w && !mc.weight_before && mc.scale == 1.0);

    // Explicit `leading_dense_block_count`, `expert_weights_norm`, `expert_weights_scale`,
    // `expert_gating_func`, and split expert banks are honored.
    let split_names = hy_v3_tensor_names(1, false, true);
    let mut custom = hy_v3_fixture(HY_V3_KEYS, Some(1e-6), &split_names);
    custom
        .meta
        .push(("hy_v3.leading_dense_block_count".into(), Meta::U32(1)));
    custom
        .meta
        .push(("hy_v3.expert_gating_func".into(), Meta::U32(1)));
    custom
        .meta
        .push(("hy_v3.expert_weights_norm".into(), Meta::Bool(true)));
    custom
        .meta
        .push(("hy_v3.expert_weights_scale".into(), Meta::F32(2.5)));
    let custom_cfg =
        config_from_fixture("hyv3-custom", &custom).expect("hy_v3 custom flags must parse");
    let custom_mc = custom_cfg.moe.expect("moe");
    assert_eq!(custom_mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(custom_mc.norm_w && custom_mc.scale == 2.5);
    assert!(!custom_cfg.is_fused_exps_layer(1) && !custom_cfg.is_fused_exps_layer(2));

    // Omitting `expert_shared_feed_forward_length` falls back to `n_ff_exp` when shared-expert
    // tensors exist, or `0` when omitted.
    let no_shexp_key: Vec<(&str, u32)> = HY_V3_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "expert_shared_feed_forward_length")
        .collect();
    let fallback = config_from_fixture(
        "hyv3-shexp-fallback",
        &hy_v3_fixture(&no_shexp_key, Some(1e-6), &names),
    )
    .expect("shared expert falls back to n_ff_exp");
    assert_eq!(fallback.shexp_ff, 32);

    let no_shexp_names = hy_v3_tensor_names(1, true, false);
    let no_shexp = config_from_fixture(
        "hyv3-no-shexp",
        &hy_v3_fixture(&no_shexp_key, Some(1e-6), &no_shexp_names),
    )
    .expect("shared expert absent parses with shexp_ff=0");
    assert_eq!(no_shexp.shexp_ff, 0);
}

#[test]
fn hy_v3_skips_nextn_blocks_and_refuses_invalid_hparams_or_tensors() {
    let mut names = hy_v3_tensor_names(0, true, true);
    for extra in [
        "blk.3.attn_norm.weight",
        "blk.3.nextn.eh_proj.weight",
        "blk.3.nextn.enorm.weight",
        "blk.3.nextn.hnorm.weight",
        "blk.3.nextn.shared_head_norm.weight",
    ] {
        names.push(extra.into());
    }
    let keys_all_moe: Vec<(&str, u32)> = HY_V3_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "feed_forward_length")
        .map(|(k, v)| if k == "block_count" { (k, 4) } else { (k, v) })
        .collect();
    let mut with_nextn = hy_v3_fixture(&keys_all_moe, Some(1e-6), &names);
    with_nextn
        .meta
        .push(("hy_v3.nextn_predict_layers".into(), Meta::U32(1)));
    let nextn_cfg =
        config_from_fixture("hyv3-nextn", &with_nextn).expect("nextn block should be skipped");
    assert_eq!((nextn_cfg.n_layer, nextn_cfg.n_layer_nextn), (3, 1));

    // Missing rms_epsilon.
    let base_names = hy_v3_tensor_names(1, true, true);
    let err = refusal(config_from_fixture(
        "hyv3-no-eps",
        &hy_v3_fixture(HY_V3_KEYS, None, &base_names),
    ));
    assert!(err.contains("layer_norm_rms_epsilon missing"), "{err}");

    // Partial RoPE refused.
    let mut partial_rope: Vec<(&str, u32)> = HY_V3_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "rope.dimension_count")
        .collect();
    partial_rope.push(("rope.dimension_count", 8));
    let err = refusal(config_from_fixture(
        "hyv3-partial-rope",
        &hy_v3_fixture(&partial_rope, Some(1e-6), &base_names),
    ));
    assert!(err.contains("rope.dimension_count"), "{err}");

    // Unsupported gating func.
    let mut bad_gf = hy_v3_fixture(HY_V3_KEYS, Some(1e-6), &base_names);
    bad_gf
        .meta
        .push(("hy_v3.expert_gating_func".into(), Meta::U32(3)));
    let err = refusal(config_from_fixture("hyv3-bad-gf", &bad_gf));
    assert!(err.contains("expert_gating_func = 3"), "{err}");

    // Fused + split on the same layer refused.
    let mut both_banks = base_names.clone();
    both_banks.push("blk.1.ffn_gate_exps.weight".into());
    let err = refusal(config_from_fixture(
        "hyv3-both-banks",
        &hy_v3_fixture(HY_V3_KEYS, Some(1e-6), &both_banks),
    ));
    assert!(err.contains("cannot appear beside split"), "{err}");

    // `leading_dense_block_count` disagreeing with tensors refused.
    let mut bad_lead = hy_v3_fixture(HY_V3_KEYS, Some(1e-6), &base_names);
    bad_lead
        .meta
        .push(("hy_v3.leading_dense_block_count".into(), Meta::U32(2)));
    let err = refusal(config_from_fixture("hyv3-bad-lead", &bad_lead));
    assert!(err.contains("leading_dense_block_count"), "{err}");

    // Missing required tensor and unexpected extra tensor refused.
    let without_router: Vec<String> = base_names
        .iter()
        .filter(|n| n.as_str() != "blk.2.ffn_gate_inp.weight")
        .cloned()
        .collect();
    let err = refusal(config_from_fixture(
        "hyv3-missing-router",
        &hy_v3_fixture(HY_V3_KEYS, Some(1e-6), &without_router),
    ));
    assert!(
        err.contains("blk.2.ffn_gate_inp.weight is missing"),
        "{err}"
    );

    let mut extra = base_names;
    extra.push("blk.0.ffn_gate_shexp.weight".into());
    let err = refusal(config_from_fixture(
        "hyv3-extra",
        &hy_v3_fixture(HY_V3_KEYS, Some(1e-6), &extra),
    ));
    assert!(
        err.contains("blk.0.ffn_gate_shexp.weight is not a tensor"),
        "{err}"
    );
}
