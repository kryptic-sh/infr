//! `config` and `wshape` tests for `zonos3`.

use super::*;
use crate::seam::wshape::{check_weight_shape, expected_weight_shape};

const ZONOS3_KEYS: &[(&str, u32)] = &[
    ("block_count", 4),
    ("embedding_length", 32),
    ("feed_forward_length", 48),
    ("leading_dense_block_count", 1),
    ("attention.head_count", 4),
    ("attention.key_length", 8),
    ("attention.value_length", 8),
    ("full_attention_interval", 2),
    ("ssm.conv_kernel", 4),
    ("ssm.state_size", 8),
    ("ssm.group_count", 4),
    ("ssm.time_step_rank", 4),
    ("ssm.inner_size", 32),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 20),
    ("moe_latent_size", 12),
];

fn zonos3_tensor_names(dense_lead: usize, is_recr: &[bool], fused_attn_qkv: bool) -> Vec<String> {
    let mut names = vec![
        "output_norm.weight".into(),
        "output_res_score.weight".into(),
    ];
    for (l, &recr) in is_recr.iter().enumerate() {
        for n in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "attn_res_score.weight",
            "ffn_res_score.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
        if recr {
            for n in [
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_alpha.weight",
                "ssm_beta.weight",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            if fused_attn_qkv {
                names.push(format!("blk.{l}.attn_qkv.weight"));
            } else {
                for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    names.push(format!("blk.{l}.{n}"));
                }
            }
            for n in [
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_gate.weight",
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
                "exp_probs_b.bias",
                "ffn_latent_down.weight",
                "ffn_latent_up.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
    }
    names
}

fn zonos3_fixture(
    keys: &[(&str, u32)],
    head_count_kv: &[u32],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("zonos3", keys);
    m.meta.push((
        "zonos3.attention.head_count_kv".into(),
        Meta::U32Arr(head_count_kv.to_vec()),
    ));
    if let Some(eps) = rms_eps {
        m.meta.push((
            "zonos3.attention.layer_norm_rms_epsilon".into(),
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
fn zonos3_parses_hybrid_deltanet_attn_res_and_latent_moe() {
    let names = zonos3_tensor_names(1, &[true, false, true, false], false);
    let model = zonos3_fixture(ZONOS3_KEYS, &[0, 2, 0, 2], Some(1e-6), &names);
    let cfg = config_from_fixture("zonos3-ok", &model).expect("zonos3 fixture must parse");

    assert!(cfg.zonos3);
    assert!(cfg.has_deltanet());
    assert!(!cfg.permute_qk_neox);
    assert!((cfg.rms_eps - 1e-6).abs() < 1e-9);
    assert_eq!(cfg.rope_dim, 8);
    assert!(
        cfg.is_delta_layer(0)
            && !cfg.is_delta_layer(1)
            && cfg.is_delta_layer(2)
            && !cfg.is_delta_layer(3)
    );
    assert!(
        !cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(2) && cfg.is_moe_layer(3)
    );
    assert_eq!(cfg.n_head, 4);
    assert_eq!(cfg.n_kv, 2);
    assert_eq!(cfg.head_dim, 8);
    assert_eq!(cfg.moe_latent_size, 12);
    assert_eq!(cfg.moe_n_embd(), 12);
    assert_eq!(cfg.ffn_act, Some(infr_core::graph::Activation::Silu));

    let mc = cfg.moe.expect("zonos3 MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::SoftmaxWeight);
    assert!(!mc.norm_w && (mc.scale - 1.0).abs() < 1e-6);

    check_weight_shape(&cfg, "output_res_score.weight", &[32]).expect("output_res_score");
    check_weight_shape(&cfg, "blk.0.attn_res_score.weight", &[32]).expect("attn_res_score");
    check_weight_shape(&cfg, "blk.0.ffn_res_score.weight", &[32]).expect("ffn_res_score");
    check_weight_shape(&cfg, "blk.0.attn_qkv.weight", &[32, 96]).expect("deltanet qkv");
    check_weight_shape(&cfg, "blk.0.attn_gate.weight", &[32, 32]).expect("deltanet gate");
    check_weight_shape(&cfg, "blk.0.ssm_conv1d.weight", &[4, 96]).expect("ssm_conv1d");
    check_weight_shape(&cfg, "blk.0.ssm_a", &[4]).expect("ssm_a");
    check_weight_shape(&cfg, "blk.0.ssm_norm.weight", &[8]).expect("ssm_norm");
    check_weight_shape(&cfg, "blk.1.attn_q.weight", &[32, 32]).expect("attn_q");
    check_weight_shape(&cfg, "blk.1.attn_k.weight", &[32, 16]).expect("attn_k");
    check_weight_shape(&cfg, "blk.1.attn_v.weight", &[32, 16]).expect("attn_v");
    check_weight_shape(&cfg, "blk.1.attn_q_norm.weight", &[8, 4]).expect("attn_q_norm");
    check_weight_shape(&cfg, "blk.1.attn_gate.weight", &[32, 4]).expect("attn_gate");
    check_weight_shape(&cfg, "blk.1.ffn_latent_down.weight", &[32, 12]).expect("latent_down");
    check_weight_shape(&cfg, "blk.1.ffn_latent_up.weight", &[12, 32]).expect("latent_up");
    check_weight_shape(&cfg, "blk.1.ffn_gate_exps.weight", &[12, 20, 4]).expect("gate_exps");

    assert_eq!(
        expected_weight_shape(&cfg, "blk.1.attn_k_norm.weight"),
        None,
        "zonos3 attention layers must not expect attn_k_norm.weight"
    );
    assert!(
        check_weight_shape(&cfg, "blk.1.ffn_gate_exps.weight", &[32, 20, 4]).is_err(),
        "non-latent expert width must be refused on zonos3"
    );
}

#[test]
fn zonos3_recurrent_layers_override_replaces_full_attention_interval() {
    let is_recr = [false, true, true, false];
    let names = zonos3_tensor_names(1, &is_recr, true);
    let mut model = zonos3_fixture(ZONOS3_KEYS, &[2, 0, 0, 2], Some(1e-6), &names);
    model
        .meta
        .retain(|(k, _)| k != "zonos3.full_attention_interval");
    model.meta.push((
        "zonos3.attention.recurrent_layers".into(),
        Meta::U32Arr(is_recr.iter().map(|&b| u32::from(b)).collect()),
    ));
    let cfg = config_from_fixture("zonos3-recr-arr", &model).expect("recurrent_layers parses");
    assert_eq!(cfg.zonos3_recr_layers, is_recr);
    check_weight_shape(&cfg, "blk.0.attn_qkv.weight", &[32, 64]).expect("fused attn_qkv");
    check_weight_shape(&cfg, "blk.1.attn_qkv.weight", &[32, 96]).expect("deltanet qkv");
}

#[test]
fn zonos3_refuses_missing_metadata_and_mismatched_tensors() {
    let names = zonos3_tensor_names(1, &[true, false, true, false], false);

    let no_eps = zonos3_fixture(ZONOS3_KEYS, &[0, 2, 0, 2], None, &names);
    let err = refusal(config_from_fixture("zonos3-no-eps", &no_eps));
    assert!(err.contains("layer_norm_rms_epsilon"), "{err}");

    let mut bad_val = zonos3_fixture(ZONOS3_KEYS, &[0, 2, 0, 2], Some(1e-6), &names);
    bad_val
        .meta
        .retain(|(k, _)| k != "zonos3.attention.value_length");
    bad_val
        .meta
        .push(("zonos3.attention.value_length".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("zonos3-bad-val-len", &bad_val));
    assert!(err.contains("attention.value_length"), "{err}");

    let mut bad_group = zonos3_fixture(ZONOS3_KEYS, &[0, 2, 0, 2], Some(1e-6), &names);
    bad_group
        .meta
        .retain(|(k, _)| k != "zonos3.ssm.group_count");
    bad_group
        .meta
        .push(("zonos3.ssm.group_count".into(), Meta::U32(2)));
    let err = refusal(config_from_fixture("zonos3-bad-group", &bad_group));
    assert!(err.contains("ssm.group_count"), "{err}");

    let mut missing = zonos3_fixture(ZONOS3_KEYS, &[0, 2, 0, 2], Some(1e-6), &names);
    missing
        .tensors
        .retain(|t| t.name != "output_res_score.weight");
    let err = refusal(config_from_fixture("zonos3-missing-res", &missing));
    assert!(err.contains("output_res_score.weight"), "{err}");

    let mut extra = zonos3_fixture(ZONOS3_KEYS, &[0, 2, 0, 2], Some(1e-6), &names);
    extra.tensors.push(TensorSpec::new(
        "output.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err = refusal(config_from_fixture("zonos3-unexpected-out", &extra));
    assert!(err.contains("output.weight"), "{err}");

    let mut extra_knorm = zonos3_fixture(ZONOS3_KEYS, &[0, 2, 0, 2], Some(1e-6), &names);
    extra_knorm.tensors.push(TensorSpec::new(
        "blk.1.attn_k_norm.weight",
        vec![8, 2],
        Fill::Exact(vec![0.0; 16]),
    ));
    let err = refusal(config_from_fixture("zonos3-unexpected-knorm", &extra_knorm));
    assert!(err.contains("attn_k_norm.weight"), "{err}");
}
