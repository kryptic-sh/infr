//! `config` and `wshape` tests for `kimi-linear` (`Kimi-Linear-48B-A3B`).

use super::*;
use crate::seam::wshape::check_weight_shape;

const KIMI_LINEAR_KEYS: &[(&str, u32)] = &[
    ("block_count", 3),
    ("embedding_length", 32),
    ("feed_forward_length", 48),
    ("leading_dense_block_count", 1),
    ("attention.head_count", 2),
    ("attention.kv_lora_rank", 12),
    ("attention.key_length_mla", 24),
    ("attention.value_length_mla", 16),
    ("rope.dimension_count", 8),
    ("ssm.conv_kernel", 4),
    ("kda.head_dim", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 20),
    ("expert_shared_count", 1),
    ("expert_gating_func", 2),
];

fn kimi_linear_tensor_names(dense_lead: usize, is_kda: &[bool], fused_qkv: bool) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for (l, &kda) in is_kda.iter().enumerate() {
        names.push(format!("blk.{l}.attn_norm.weight"));
        if kda {
            if fused_qkv {
                names.push(format!("blk.{l}.attn_qkv.weight"));
            } else {
                for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    names.push(format!("blk.{l}.{n}"));
                }
            }
            for n in [
                "ssm_conv1d_q.weight",
                "ssm_conv1d_k.weight",
                "ssm_conv1d_v.weight",
                "ssm_f_a.weight",
                "ssm_f_b.weight",
                "ssm_beta.weight",
                "ssm_a",
                "ssm_dt.bias",
                "ssm_g_a.weight",
                "ssm_g_b.weight",
                "ssm_norm.weight",
                "attn_output.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            for n in [
                "attn_q.weight",
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_k_b.weight",
                "attn_v_b.weight",
                "attn_output.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
        names.push(format!("blk.{l}.ffn_norm.weight"));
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

fn kimi_linear_fixture(
    keys: &[(&str, u32)],
    head_count_kv: &[u32],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("kimi-linear", keys);
    m.meta.push((
        "kimi-linear.attention.head_count_kv".into(),
        Meta::U32Arr(head_count_kv.to_vec()),
    ));
    if let Some(eps) = rms_eps {
        m.meta.push((
            "kimi-linear.attention.layer_norm_rms_epsilon".into(),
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
fn kimi_linear_parses_kda_mla_dense_lead_and_moe() {
    let names = kimi_linear_tensor_names(1, &[true, true, false], false);
    let mut model = kimi_linear_fixture(KIMI_LINEAR_KEYS, &[0, 0, 2], Some(1e-6), &names);
    model
        .meta
        .push(("kimi-linear.expert_weights_scale".into(), Meta::F32(2.446)));
    let cfg = config_from_fixture("kimi-lin-ok", &model).expect("kimi-linear fixture must parse");

    assert!(cfg.kimi_linear && !cfg.deepseek2 && !cfg.deepseek32 && !cfg.deepseek4);
    assert!(cfg.has_mla() && cfg.has_recurrent_state() && cfg.has_unrewindable_state());
    assert!(cfg.is_kda_layer(0) && cfg.is_kda_layer(1) && !cfg.is_kda_layer(2));
    assert!(!cfg.is_mla_layer(0) && !cfg.is_mla_layer(1) && cfg.is_mla_layer(2));
    assert!(cfg.is_recurrent_layer(0) && cfg.is_recurrent_layer(1) && !cfg.is_recurrent_layer(2));
    assert_eq!(
        cfg.recurrent_state_elems(0),
        Some((3 * 3 * 32, 2 * 16 * 16))
    );
    assert_eq!(cfg.recurrent_state_elems(2), None);
    assert_eq!((cfg.n_layer, cfg.n_layer_dense_lead, cfg.n_ff), (3, 1, 48));
    assert_eq!(
        (cfg.n_head, cfg.n_kv, cfg.kda_head_dim, cfg.ssm_d_conv),
        (2, 1, 16, 4)
    );
    assert_eq!(
        (
            cfg.q_lora_rank,
            cfg.kv_lora_rank,
            cfg.head_k_mla,
            cfg.v_head_dim,
            cfg.qk_rope_dim,
            cfg.rope_dim
        ),
        (0, 12, 16, 16, 8, 8)
    );
    assert!(cfg.is_lite && !cfg.shexp_gated && cfg.optional_router_bias);
    assert_eq!(cfg.shexp_ff, 20);
    assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    assert!(!cfg.can_truncate_to_depth());

    let mc = cfg.moe.expect("kimi-linear MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && !mc.weight_before && (mc.scale - 2.446).abs() < 1e-6);

    // KDA and MLA tensor shape checks (4D conv1d/ssm_a trailing-1 collapse and split/fused in-proj).
    check_weight_shape(&cfg, "blk.0.ssm_conv1d_q.weight", &[4, 1, 32, 1]).expect("4D conv1d");
    check_weight_shape(&cfg, "blk.0.ssm_conv1d_k.weight", &[4, 1, 32]).expect("3D conv1d");
    check_weight_shape(&cfg, "blk.0.ssm_a", &[1, 2, 1, 1]).expect("4D ssm_a");
    check_weight_shape(&cfg, "blk.0.ssm_a", &[1, 2]).expect("2D ssm_a");
    check_weight_shape(&cfg, "blk.0.ssm_f_a.weight", &[32, 16]).expect("ssm_f_a");
    check_weight_shape(&cfg, "blk.0.ssm_f_b.weight", &[16, 32]).expect("ssm_f_b");
    check_weight_shape(&cfg, "blk.0.ssm_beta.weight", &[32, 2]).expect("ssm_beta");
    check_weight_shape(&cfg, "blk.0.ssm_dt.bias", &[32]).expect("ssm_dt");
    check_weight_shape(&cfg, "blk.0.ssm_g_a.weight", &[32, 16]).expect("ssm_g_a");
    check_weight_shape(&cfg, "blk.0.ssm_g_b.weight", &[16, 32]).expect("ssm_g_b");
    check_weight_shape(&cfg, "blk.0.ssm_norm.weight", &[16]).expect("ssm_norm");
    check_weight_shape(&cfg, "blk.0.attn_q.weight", &[32, 32]).expect("kda attn_q");
    check_weight_shape(&cfg, "blk.0.attn_qkv.weight", &[32, 96]).expect("kda attn_qkv");
    check_weight_shape(&cfg, "blk.0.attn_output.weight", &[32, 32]).expect("kda out");
    check_weight_shape(&cfg, "blk.2.attn_q.weight", &[32, 48]).expect("mla attn_q");
    check_weight_shape(&cfg, "blk.2.attn_kv_a_mqa.weight", &[32, 20]).expect("mla kv_a");
    check_weight_shape(&cfg, "blk.2.attn_k_b.weight", &[16, 12, 2]).expect("mla k_b");
    check_weight_shape(&cfg, "blk.2.attn_v_b.weight", &[12, 16, 2]).expect("mla v_b");
    assert!(
        check_weight_shape(&cfg, "blk.0.ssm_conv1d_q.weight", &[4, 2, 32]).is_err(),
        "non-unit middle axis in conv1d must be refused"
    );
    assert!(
        check_weight_shape(&cfg, "blk.0.ssm_f_a.weight", &[16, 32]).is_err(),
        "transposed ssm_f_a must be refused"
    );
}

#[test]
fn kimi_linear_refuses_invalid_metadata_and_mismatched_tensors() {
    let names = kimi_linear_tensor_names(1, &[true, false, true], false);

    // Missing RMS epsilon.
    let err = refusal(config_from_fixture(
        "kimi-no-eps",
        &kimi_linear_fixture(KIMI_LINEAR_KEYS, &[0, 2, 0], None, &names),
    ));
    assert!(err.contains("layer_norm_rms_epsilon"), "{err}");

    // Group-limited routing > 1 is unsupported on kimi-linear.
    let mut grouped = kimi_linear_fixture(KIMI_LINEAR_KEYS, &[0, 2, 0], Some(1e-6), &names);
    grouped
        .meta
        .push(("kimi-linear.expert_group_count".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("kimi-grouped", &grouped));
    assert!(err.contains("group-limited routing"), "{err}");

    // Mixing fused `attn_qkv` with split `attn_q/k/v` on the same KDA layer is refused.
    let mut mixed_names = names.clone();
    mixed_names.push("blk.0.attn_qkv.weight".into());
    let err = refusal(config_from_fixture(
        "kimi-mixed-qkv",
        &kimi_linear_fixture(KIMI_LINEAR_KEYS, &[0, 2, 0], Some(1e-6), &mixed_names),
    ));
    assert!(err.contains("attn_qkv.weight"), "{err}");

    // Q-LoRA tensors on MLA layers are refused.
    let mut qlora_names = names.clone();
    qlora_names.push("blk.1.attn_q_a.weight".into());
    let err = refusal(config_from_fixture(
        "kimi-qlora",
        &kimi_linear_fixture(KIMI_LINEAR_KEYS, &[0, 2, 0], Some(1e-6), &qlora_names),
    ));
    assert!(err.contains("Q-LoRA"), "{err}");

    // Unexpected extra tensor is refused.
    let mut extra_names = names;
    extra_names.push("blk.0.unexpected_tensor.weight".into());
    let err = refusal(config_from_fixture(
        "kimi-extra",
        &kimi_linear_fixture(KIMI_LINEAR_KEYS, &[0, 2, 0], Some(1e-6), &extra_names),
    ));
    assert!(err.contains("unexpected tensor"), "{err}");

    // Missing `kda.head_dim`.
    let no_kda_hd: Vec<(&str, u32)> = KIMI_LINEAR_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "kda.head_dim")
        .collect();
    let names_fused = kimi_linear_tensor_names(1, &[true, false, true], true);
    let err = refusal(config_from_fixture(
        "kimi-no-kda-hd",
        &kimi_linear_fixture(&no_kda_hd, &[0, 2, 0], Some(1e-6), &names_fused),
    ));
    assert!(err.contains("kda.head_dim"), "{err}");
}
