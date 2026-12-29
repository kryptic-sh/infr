//! `config` and `wshape` tests for `kimi-k3` and `kimi-k31`.

use super::*;
use crate::seam::wshape::check_weight_shape;

const KIMI_K3_KEYS: &[(&str, u32)] = &[
    ("block_count", 4),
    ("embedding_length", 32),
    ("feed_forward_length", 48),
    ("leading_dense_block_count", 1),
    ("attention.head_count", 2),
    ("attention.kv_lora_rank", 12),
    ("attention.key_length_mla", 24),
    ("attention.value_length_mla", 16),
    ("attention.q_lora_rank", 16),
    ("rope.dimension_count", 8),
    ("ssm.conv_kernel", 4),
    ("kda.head_dim", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 20),
    ("expert_shared_count", 1),
    ("expert_gating_func", 2),
    ("expert_latent_length", 12),
    ("attn_res.block_size", 2),
];

#[derive(Clone, Copy)]
struct TensorNamesSpec<'a> {
    dense_lead: usize,
    is_kda: &'a [bool],
    fused_qkv: bool,
    q_lora: bool,
    with_attn_gate: bool,
    with_routed_norm: bool,
    with_shexp: bool,
    with_attn_res: bool,
    indexer_full: &'a [bool],
}

fn kimi_k3_tensor_names(spec: TensorNamesSpec<'_>) -> Vec<String> {
    let TensorNamesSpec {
        dense_lead,
        is_kda,
        fused_qkv,
        q_lora,
        with_attn_gate,
        with_routed_norm,
        with_shexp,
        with_attn_res,
        indexer_full,
    } = spec;
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    if with_attn_res {
        names.push("output_res_score.weight".into());
    }
    for (l, &kda) in is_kda.iter().enumerate() {
        names.push(format!("blk.{l}.attn_norm.weight"));
        if with_attn_res {
            names.push(format!("blk.{l}.attn_res_score.weight"));
            names.push(format!("blk.{l}.ffn_res_score.weight"));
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
                "ssm_g.weight",
                "ssm_norm.weight",
                "attn_output.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            if q_lora {
                for n in ["attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight"] {
                    names.push(format!("blk.{l}.{n}"));
                }
            } else {
                names.push(format!("blk.{l}.attn_q.weight"));
            }
            for n in [
                "attn_kv_a_mqa.weight",
                "attn_kv_a_norm.weight",
                "attn_k_b.weight",
                "attn_v_b.weight",
                "attn_output.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
            if with_attn_gate {
                names.push(format!("blk.{l}.attn_gate.weight"));
            }
            if indexer_full.get(l).copied().unwrap_or(false) {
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
                "exp_probs_b.bias",
                "ffn_routed_down.weight",
                "ffn_routed_up.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
            if with_routed_norm {
                names.push(format!("blk.{l}.ffn_routed_norm.weight"));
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

fn kimi_k3_fixture(
    arch: &str,
    keys: &[(&str, u32)],
    head_count_kv: &[u32],
    rms_eps: Option<f32>,
    situ: (f32, f32),
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture(arch, keys);
    m.meta.push((
        format!("{arch}.attention.head_count_kv"),
        Meta::U32Arr(head_count_kv.to_vec()),
    ));
    if let Some(eps) = rms_eps {
        m.meta.push((
            format!("{arch}.attention.layer_norm_rms_epsilon"),
            Meta::F32(eps),
        ));
    }
    m.meta
        .push((format!("{arch}.activation.situ_beta"), Meta::F32(situ.0)));
    m.meta.push((
        format!("{arch}.activation.situ_linear_beta"),
        Meta::F32(situ.1),
    ));
    m.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn kimi_k3_parses_kda_mla_attn_res_latent_moe_and_situ() {
    let names = kimi_k3_tensor_names(TensorNamesSpec {
        dense_lead: 1,
        is_kda: &[true, false, true, false],
        fused_qkv: false,
        q_lora: true,
        with_attn_gate: true,
        with_routed_norm: true,
        with_shexp: true,
        with_attn_res: true,
        indexer_full: &[false; 4],
    });
    let mut model = kimi_k3_fixture(
        "kimi-k3",
        KIMI_K3_KEYS,
        &[0, 1, 0, 1],
        Some(1e-6),
        (20.0, 30.0),
        &names,
    );
    model
        .meta
        .push(("kimi-k3.kda.gate_lower_bound".into(), Meta::F32(-5.0)));
    model
        .meta
        .push(("kimi-k3.expert_weights_scale".into(), Meta::F32(2.5)));
    model
        .meta
        .push(("kimi-k3.expert_weights_norm".into(), Meta::Bool(true)));
    let cfg = config_from_fixture("kimi-k3-ok", &model).expect("kimi-k3 fixture must parse");

    assert!(cfg.kimi_k3 && !cfg.kimi_k31 && !cfg.kimi_linear && !cfg.deepseek2);
    assert!(cfg.has_mla() && !cfg.has_indexer() && cfg.has_recurrent_state());
    assert!(
        cfg.is_kda_layer(0) && cfg.is_mla_layer(1) && cfg.is_kda_layer(2) && cfg.is_mla_layer(3)
    );
    assert!(!cfg.is_lite && cfg.attn_res_block_size == 2);
    assert_eq!(cfg.kda_gate_lower_bound, Some(-5.0));
    assert_eq!(cfg.moe_latent_size, 12);
    assert_eq!(cfg.moe_n_embd(), 12);
    assert_eq!(
        cfg.ffn_act,
        Some(infr_core::graph::Activation::Situ {
            beta: 20.0,
            linear_beta: 30.0,
        })
    );
    let mc = cfg.moe.expect("kimi-k3 MoE");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(mc.norm_w && (mc.scale - 2.5).abs() < 1e-6);

    check_weight_shape(&cfg, "output_res_score.weight", &[32]).expect("output_res_score");
    check_weight_shape(&cfg, "blk.0.attn_res_score.weight", &[32]).expect("attn_res_score");
    check_weight_shape(&cfg, "blk.0.ffn_res_score.weight", &[32]).expect("ffn_res_score");
    check_weight_shape(&cfg, "blk.0.ssm_a", &[2]).expect("1D ssm_a");
    check_weight_shape(&cfg, "blk.0.ssm_g.weight", &[32, 32]).expect("ssm_g");
    check_weight_shape(&cfg, "blk.1.attn_q_a.weight", &[32, 16]).expect("q_a");
    check_weight_shape(&cfg, "blk.1.attn_q_a_norm.weight", &[16]).expect("q_a_norm");
    check_weight_shape(&cfg, "blk.1.attn_q_b.weight", &[16, 48]).expect("q_b");
    check_weight_shape(&cfg, "blk.1.attn_gate.weight", &[32, 32]).expect("mla attn_gate");
    check_weight_shape(&cfg, "blk.1.ffn_routed_down.weight", &[32, 12]).expect("routed_down");
    check_weight_shape(&cfg, "blk.1.ffn_routed_norm.weight", &[12]).expect("routed_norm");
    check_weight_shape(&cfg, "blk.1.ffn_routed_up.weight", &[12, 32]).expect("routed_up");
    check_weight_shape(&cfg, "blk.1.ffn_gate_exps.weight", &[12, 20, 4]).expect("latent gate_exps");
    assert!(
        check_weight_shape(&cfg, "blk.1.ffn_gate_exps.weight", &[32, 20, 4]).is_err(),
        "non-latent expert width must be refused when expert_latent_length is set"
    );
}

#[test]
fn kimi_k31_parses_dsa_full_and_shared_indexer_and_norm_eps() {
    let names = kimi_k3_tensor_names(TensorNamesSpec {
        dense_lead: 1,
        is_kda: &[true, false, true, false],
        fused_qkv: false,
        q_lora: true,
        with_attn_gate: false,
        with_routed_norm: false,
        with_shexp: false,
        with_attn_res: true,
        indexer_full: &[false, true, false, false],
    });
    let mut model = kimi_k3_fixture(
        "kimi-k31",
        KIMI_K3_KEYS,
        &[0, 1, 0, 1],
        Some(1e-6),
        (20.0, 0.0),
        &names,
    );
    model.meta.extend([
        ("kimi-k31.attention.indexer.head_count".into(), Meta::U32(3)),
        (
            "kimi-k31.attention.indexer.key_length".into(),
            Meta::U32(15),
        ),
        ("kimi-k31.attention.indexer.top_k".into(), Meta::U32(2)),
        (
            "kimi-k31.attention.indexer.types".into(),
            Meta::U32Arr(vec![0, 1, 0, 0]),
        ),
    ]);
    let cfg = config_from_fixture("kimi-k31-ok", &model).expect("kimi-k31 fixture must parse");

    assert!(cfg.kimi_k3 && cfg.kimi_k31);
    assert!(cfg.has_indexer() && cfg.has_shared_indexer());
    assert!(!cfg.is_indexer_full(0) && cfg.is_indexer_full(1) && !cfg.is_indexer_full(3));
    assert_eq!(
        (cfg.indexer_n_head, cfg.indexer_head_size, cfg.indexer_top_k),
        (3, 15, 2)
    );
    assert!((cfg.norm_eps - 1e-5).abs() < 1e-9);
    assert_eq!(cfg.shexp_ff, 0);

    check_weight_shape(&cfg, "blk.1.indexer.attn_q_b.weight", &[16, 45]).expect("ix q_b");
    check_weight_shape(&cfg, "blk.1.indexer.attn_k.weight", &[32, 15]).expect("ix k");
    check_weight_shape(&cfg, "blk.1.indexer.k_norm.weight", &[15]).expect("ix k_norm");
    check_weight_shape(&cfg, "blk.1.indexer.proj.weight", &[32, 3]).expect("ix proj");
    assert_eq!(
        crate::seam::wshape::expected_weight_shape(&cfg, "blk.3.indexer.proj.weight"),
        None,
        "shared indexer layer must not require indexer.proj.weight"
    );
}

#[test]
fn kimi_k3_and_k31_refuse_invalid_metadata_and_conflicts() {
    // Missing situ_beta.
    let names = kimi_k3_tensor_names(TensorNamesSpec {
        dense_lead: 1,
        is_kda: &[true, false, true, false],
        fused_qkv: false,
        q_lora: true,
        with_attn_gate: false,
        with_routed_norm: true,
        with_shexp: true,
        with_attn_res: true,
        indexer_full: &[false; 4],
    });
    let mut no_situ = arch_fixture("kimi-k3", KIMI_K3_KEYS);
    no_situ.meta.push((
        "kimi-k3.attention.head_count_kv".into(),
        Meta::U32Arr(vec![0, 1, 0, 1]),
    ));
    no_situ.meta.push((
        "kimi-k3.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-6),
    ));
    no_situ
        .meta
        .push(("kimi-k3.activation.situ_linear_beta".into(), Meta::F32(0.0)));
    no_situ.tensors.extend(
        names
            .iter()
            .map(|n| TensorSpec::new(n.clone(), vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    let err = refusal(config_from_fixture("kimi-k3-no-situ", &no_situ));
    assert!(err.contains("activation.situ_beta"), "{err}");

    // Non-positive situ_beta.
    let err = refusal(config_from_fixture(
        "kimi-k3-zero-situ",
        &kimi_k3_fixture(
            "kimi-k3",
            KIMI_K3_KEYS,
            &[0, 1, 0, 1],
            Some(1e-6),
            (0.0, 0.0),
            &names,
        ),
    ));
    assert!(err.contains("activation.situ_beta"), "{err}");

    // kimi-k31 with first MLA layer set to shared indexer is refused.
    let k31_names = kimi_k3_tensor_names(TensorNamesSpec {
        dense_lead: 1,
        is_kda: &[true, false, true, false],
        fused_qkv: false,
        q_lora: true,
        with_attn_gate: false,
        with_routed_norm: false,
        with_shexp: false,
        with_attn_res: true,
        indexer_full: &[false, false, false, true],
    });
    let mut bad_first_ix = kimi_k3_fixture(
        "kimi-k31",
        KIMI_K3_KEYS,
        &[0, 1, 0, 1],
        Some(1e-6),
        (20.0, 0.0),
        &k31_names,
    );
    bad_first_ix.meta.extend([
        ("kimi-k31.attention.indexer.head_count".into(), Meta::U32(2)),
        (
            "kimi-k31.attention.indexer.key_length".into(),
            Meta::U32(12),
        ),
        ("kimi-k31.attention.indexer.top_k".into(), Meta::U32(2)),
        (
            "kimi-k31.attention.indexer.types".into(),
            Meta::U32Arr(vec![0, 0, 0, 1]),
        ),
    ]);
    let err = refusal(config_from_fixture("kimi-k31-bad-first-ix", &bad_first_ix));
    assert!(err.contains("blk.1 must have full indexer"), "{err}");

    // kimi-k31 with top_k > 0 and lite MLA (no q_lora_rank) is refused.
    let lite_names = kimi_k3_tensor_names(TensorNamesSpec {
        dense_lead: 1,
        is_kda: &[true, false, true, false],
        fused_qkv: false,
        q_lora: false,
        with_attn_gate: false,
        with_routed_norm: false,
        with_shexp: false,
        with_attn_res: true,
        indexer_full: &[false, true, false, false],
    });
    let no_qlora: Vec<(&str, u32)> = KIMI_K3_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "attention.q_lora_rank")
        .collect();
    let mut lite_k31 = kimi_k3_fixture(
        "kimi-k31",
        &no_qlora,
        &[0, 1, 0, 1],
        Some(1e-6),
        (20.0, 0.0),
        &lite_names,
    );
    lite_k31.meta.extend([
        ("kimi-k31.attention.indexer.head_count".into(), Meta::U32(2)),
        (
            "kimi-k31.attention.indexer.key_length".into(),
            Meta::U32(12),
        ),
        ("kimi-k31.attention.indexer.top_k".into(), Meta::U32(2)),
    ]);
    let err = refusal(config_from_fixture("kimi-k31-lite", &lite_k31));
    assert!(err.contains("q_lora_rank"), "{err}");
}
