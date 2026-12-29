//! `config` and `wshape` tests for `glm5-next` (Z.ai GLM-5.3-Flash / GLM-5.4).

use super::*;
use crate::seam::wshape::check_weight_shape;

const GLM5_NEXT_KEYS: &[(&str, u32)] = &[
    ("block_count", 4),
    ("embedding_length", 32),
    ("feed_forward_length", 48),
    ("leading_dense_block_count", 1),
    ("attention.head_count", 2),
    ("attention.q_lora_rank", 16),
    ("attention.kv_lora_rank", 12),
    ("attention.key_length_mla", 16),
    ("attention.value_length_mla", 16),
    ("rope.dimension_count", 0),
    ("ssm.conv_kernel", 4),
    ("kda.head_dim", 16),
    ("attention.indexer.head_count", 2),
    ("attention.indexer.key_length", 16),
    ("attention.indexer.top_k", 8),
    ("attention.indexer.kpool", 4),
    ("hyper_connection.count", 4),
    ("hyper_connection.sinkhorn_iterations", 4),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 20),
    ("expert_shared_count", 1),
];

fn glm5_next_tensor_names(
    dense_lead: usize,
    is_kda: &[bool],
    indexer_full: &[bool],
    fused_qkv: bool,
    with_nextn: bool,
) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for (l, &kda) in is_kda.iter().enumerate() {
        for n in [
            "attn_norm.weight",
            "ffn_norm.weight",
            "hc_attn_fn.weight",
            "hc_attn_base.weight",
            "hc_attn_scale.weight",
            "hc_ffn_fn.weight",
            "hc_ffn_base.weight",
            "hc_ffn_scale.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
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
                "attn_q_a.weight",
                "attn_q_a_norm.weight",
                "attn_q_b.weight",
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_k_b.weight",
                "attn_v_b.weight",
                "attn_output.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
            if indexer_full[l] {
                for n in [
                    "indexer.k_norm.weight",
                    "indexer.k_norm.bias",
                    "indexer.proj.weight",
                    "indexer.attn_k.weight",
                    "indexer.attn_q_b.weight",
                    "indexer_compressor_gate.weight",
                    "indexer_compressor_ape.weight",
                ] {
                    names.push(format!("blk.{l}.{n}"));
                }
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
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        }
    }
    if with_nextn {
        let nl = is_kda.len();
        for n in [
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.eh_proj.weight",
            "attn_norm.weight",
        ] {
            names.push(format!("blk.{nl}.{n}"));
        }
    }
    names
}

fn glm5_next_fixture(
    keys: &[(&str, u32)],
    head_count_kv: &[u32],
    indexer_types: &[u32],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture("glm5-next", keys);
    m.meta.push((
        "glm5-next.attention.head_count_kv".into(),
        Meta::U32Arr(head_count_kv.to_vec()),
    ));
    m.meta.push((
        "glm5-next.attention.indexer.types".into(),
        Meta::U32Arr(indexer_types.to_vec()),
    ));
    if let Some(eps) = rms_eps {
        m.meta.push((
            "glm5-next.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    m.meta
        .push(("glm5-next.hyper_connection.epsilon".into(), Meta::F32(1e-6)));
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn glm5_next_parses_kda_nope_mla_mhc_kpool_clamps_and_nextn() {
    let names = glm5_next_tensor_names(
        1,
        &[true, false, true, false],
        &[false, true, false, false],
        false,
        true,
    );
    let keys_with_nextn: Vec<(&str, u32)> = GLM5_NEXT_KEYS
        .iter()
        .copied()
        .map(|(k, v)| if k == "block_count" { (k, 5) } else { (k, v) })
        .collect();
    let mut model = glm5_next_fixture(
        &keys_with_nextn,
        &[0, 2, 0, 2, 2],
        &[0, 1, 0, 0],
        Some(1e-5),
        &names,
    );
    model
        .meta
        .push(("glm5-next.nextn_predict_layers".into(), Meta::U32(1)));
    model
        .meta
        .push(("glm5-next.kda.gate_lower_bound".into(), Meta::F32(-0.5)));
    model.meta.push((
        "glm5-next.attention.indexer.kpool_select_tail".into(),
        Meta::Bool(false),
    ));
    model
        .meta
        .push(("glm5-next.swiglu_clamp_exp".into(), Meta::F32(7.0)));
    model
        .meta
        .push(("glm5-next.expert_weights_scale".into(), Meta::F32(2.5)));

    let cfg = config_from_fixture("glm5-next-ok", &model).expect("glm5-next fixture must parse");

    assert!(cfg.glm5_next && !cfg.kimi_linear && !cfg.deepseek4);
    assert!(cfg.is_kda() && cfg.has_mla() && cfg.has_indexer() && cfg.has_shared_indexer());
    assert!(cfg.has_recurrent_state() && cfg.has_unrewindable_state());
    assert!(cfg.is_kda_layer(0) && !cfg.is_kda_layer(1) && cfg.is_kda_layer(2));
    assert!(!cfg.is_mla_layer(0) && cfg.is_mla_layer(1) && cfg.is_mla_layer(3));
    assert!(cfg.has_full_indexer(1) && !cfg.has_full_indexer(3));
    assert!(!cfg.is_indexer_full(0) && cfg.is_indexer_full(1) && !cfg.is_indexer_full(3));
    assert_eq!(cfg.n_layer, 4);
    assert_eq!(cfg.n_layer_nextn, 1);
    assert_eq!(cfg.n_layer_dense_lead, 1);
    assert_eq!(cfg.kda_gate_lower_bound, Some(-0.5));
    assert_eq!(
        (cfg.indexer_kpool, cfg.indexer_kpool_select_tail),
        (4, false)
    );
    assert_eq!((cfg.hc_mult, cfg.hc_sinkhorn_iters), (4, 4));
    assert_eq!(cfg.swiglu_clamp_exp, vec![7.0; 4]);
    assert_eq!(cfg.swiglu_clamp_shexp, vec![7.0; 4]);
    assert_eq!(cfg.shexp_ff, 20);
    assert!(!cfg.shexp_gated);
    assert!(!cfg.can_truncate_to_depth());

    let mc = cfg.moe.expect("glm5-next MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!((mc.scale - 2.5).abs() < 1e-6);

    check_weight_shape(&cfg, "blk.0.ssm_a", &[2]).expect("1D ssm_a");
    check_weight_shape(&cfg, "blk.0.hc_attn_fn.weight", &[128, 24]).expect("hc_attn_fn");
    check_weight_shape(&cfg, "blk.0.hc_attn_base.weight", &[24]).expect("hc_attn_base");
    check_weight_shape(&cfg, "blk.0.hc_attn_scale.weight", &[3]).expect("hc_attn_scale");
    check_weight_shape(&cfg, "blk.1.attn_kv_a_mqa.weight", &[32, 12]).expect("nope kv_a");
    check_weight_shape(&cfg, "blk.1.attn_k_b.weight", &[16, 12, 2]).expect("nope k_b");
    check_weight_shape(&cfg, "blk.1.indexer_compressor_gate.weight", &[32, 16])
        .expect("kpool_gate");
    check_weight_shape(&cfg, "blk.1.indexer_compressor_ape.weight", &[16, 4]).expect("kpool_ape");
    assert!(
        check_weight_shape(&cfg, "blk.1.indexer_compressor_ape.weight", &[4, 16]).is_err(),
        "transposed kpool_ape must be refused"
    );
}

#[test]
fn glm5_next_refuses_invalid_metadata_and_mismatched_tensors() {
    let names = glm5_next_tensor_names(
        1,
        &[true, false, true, false],
        &[false, true, false, false],
        false,
        false,
    );

    // `rope.dimension_count != 0` is refused (glm5-next MLA is nope-only).
    let bad_rope: Vec<(&str, u32)> = GLM5_NEXT_KEYS
        .iter()
        .copied()
        .map(|(k, v)| {
            if k == "rope.dimension_count" {
                (k, 8)
            } else {
                (k, v)
            }
        })
        .collect();
    let err = refusal(config_from_fixture(
        "glm5-next-rope",
        &glm5_next_fixture(&bad_rope, &[0, 2, 0, 2], &[0, 1, 0, 0], Some(1e-5), &names),
    ));
    assert!(err.contains("nope-only"), "{err}");

    // `kpool` must divide `indexer.top_k` and be > 1.
    let bad_kpool: Vec<(&str, u32)> = GLM5_NEXT_KEYS
        .iter()
        .copied()
        .map(|(k, v)| {
            if k == "attention.indexer.kpool" {
                (k, 3)
            } else {
                (k, v)
            }
        })
        .collect();
    let err = refusal(config_from_fixture(
        "glm5-next-kpool-div",
        &glm5_next_fixture(&bad_kpool, &[0, 2, 0, 2], &[0, 1, 0, 0], Some(1e-5), &names),
    ));
    assert!(err.contains("kpool"), "{err}");

    // `hyper_connection.count != 4` is refused.
    let bad_hc: Vec<(&str, u32)> = GLM5_NEXT_KEYS
        .iter()
        .copied()
        .map(|(k, v)| {
            if k == "hyper_connection.count" {
                (k, 2)
            } else {
                (k, v)
            }
        })
        .collect();
    let err = refusal(config_from_fixture(
        "glm5-next-hc",
        &glm5_next_fixture(&bad_hc, &[0, 2, 0, 2], &[0, 1, 0, 0], Some(1e-5), &names),
    ));
    assert!(err.contains("hyper_connection.count"), "{err}");

    // First MLA layer cannot be shared (`indexer.types[1] == 0`).
    let err = refusal(config_from_fixture(
        "glm5-next-first-shared",
        &glm5_next_fixture(
            GLM5_NEXT_KEYS,
            &[0, 2, 0, 2],
            &[0, 0, 0, 0],
            Some(1e-5),
            &names,
        ),
    ));
    assert!(err.contains("first MLA layer"), "{err}");

    // Mixing `attn_qkv.weight` beside split `attn_q/k/v` on KDA is refused.
    let mut mixed = names.clone();
    mixed.push("blk.0.attn_qkv.weight".into());
    let err = refusal(config_from_fixture(
        "glm5-next-mixed-qkv",
        &glm5_next_fixture(
            GLM5_NEXT_KEYS,
            &[0, 2, 0, 2],
            &[0, 1, 0, 0],
            Some(1e-5),
            &mixed,
        ),
    ));
    assert!(err.contains("attn_qkv.weight"), "{err}");

    // Missing `exp_probs_b.bias` on an MoE layer is refused.
    let no_epb: Vec<String> = names
        .into_iter()
        .filter(|n| n != "blk.1.exp_probs_b.bias")
        .collect();
    let err = refusal(config_from_fixture(
        "glm5-next-no-epb",
        &glm5_next_fixture(
            GLM5_NEXT_KEYS,
            &[0, 2, 0, 2],
            &[0, 1, 0, 0],
            Some(1e-5),
            &no_epb,
        ),
    ));
    assert!(err.contains("exp_probs_b.bias"), "{err}");
}
