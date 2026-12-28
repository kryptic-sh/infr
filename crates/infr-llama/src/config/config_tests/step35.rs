//! `config`'s tests of `step35.rs` and `step35` parsing/refusals.

use super::*;

fn step35_tensor_names(
    n_layer: usize,
    n_dense: usize,
    n_nextn: usize,
    with_qk_norm: bool,
    with_attn_gate: bool,
    with_shexp: bool,
    with_epb: bool,
) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into(), "output.weight".into()];
    for l in 0..n_layer {
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
        if with_qk_norm {
            names.push(format!("blk.{l}.attn_q_norm.weight"));
            names.push(format!("blk.{l}.attn_k_norm.weight"));
        }
        if with_attn_gate {
            names.push(format!("blk.{l}.attn_gate.weight"));
        }
        if l < n_dense {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                names.push(format!("blk.{l}.{n}"));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                names.push(format!("blk.{l}.{n}"));
            }
            if with_epb {
                names.push(format!("blk.{l}.exp_probs_b.bias"));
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
    for l in n_layer..n_layer + n_nextn {
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "ffn_norm.weight",
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
    }
    names
}

fn step35_fixture(n_layer_all: usize, n_dense: usize, n_nextn: usize) -> SyntheticModel {
    let n_trunk = n_layer_all - n_nextn;
    let swa_pat: Vec<bool> = (0..n_layer_all).map(|i| i % 2 == 0).collect();
    let head_counts: Vec<u32> = swa_pat
        .iter()
        .map(|&is_swa| if is_swa { 6 } else { 4 })
        .collect();
    let kv_counts = vec![2u32; n_layer_all];
    let mut m = arch_fixture(
        "step35",
        &[
            ("block_count", n_layer_all as u32),
            ("embedding_length", 64),
            ("feed_forward_length", 96),
            ("attention.key_length", 16),
            ("attention.value_length", 16),
            ("attention.sliding_window", 128),
            ("rope.dimension_count", 16),
            ("expert_count", 8),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 32),
            ("expert_shared_feed_forward_length", 48),
        ],
    );
    m.meta.extend([
        (
            "step35.attention.head_count".into(),
            Meta::U32Arr(head_counts),
        ),
        (
            "step35.attention.head_count_kv".into(),
            Meta::U32Arr(kv_counts),
        ),
        (
            "step35.attention.sliding_window_pattern".into(),
            Meta::BoolArr(swa_pat),
        ),
        (
            "step35.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("step35.rope.freq_base".into(), Meta::F32(1e6)),
        ("step35.rope.freq_base_swa".into(), Meta::F32(1e4)),
        (
            "step35.swiglu_clamp_exp".into(),
            Meta::F32Arr(vec![7.0; n_layer_all]),
        ),
        (
            "step35.swiglu_clamp_shexp".into(),
            Meta::F32Arr(vec![5.0; n_layer_all]),
        ),
    ]);
    if n_nextn > 0 {
        m.meta.push((
            "step35.nextn_predict_layers".into(),
            Meta::U32(n_nextn as u32),
        ));
    }
    let names = step35_tensor_names(n_trunk, n_dense, n_nextn, true, true, true, true);
    m.tensors.extend(
        names
            .into_iter()
            .map(|n| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn step35_parses_swa_partial_rope_per_layer_heads_clamps_and_nextn() {
    let m = step35_fixture(5, 1, 2);
    let cfg = config_from_fixture("step35-parse", &m).expect("step35 fixture parses");
    assert!(cfg.step35 && cfg.qk_norm && cfg.rope_freq_factors && cfg.optional_router_bias);
    assert!(!cfg.permute_qk_neox && !cfg.shexp_gated && !cfg.sandwich_norm);
    assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (3, 2));
    assert_eq!((cfg.n_head, cfg.n_head_swa), (4, 6));
    assert_eq!((cfg.n_kv, cfg.n_kv_swa), (2, 2));
    assert_eq!((cfg.head_dim, cfg.head_dim_swa), (16, 16));
    // Full layers halve rope.dimension_count (16 -> 8); SWA layers keep 16.
    assert_eq!((cfg.rope_dim, cfg.rope_dim_swa), (8, 16));
    assert_eq!(cfg.layer_rope_dim(0), 16);
    assert_eq!(cfg.layer_rope_dim(1), 8);
    assert_eq!(cfg.layer_rope_theta(0), 1e4);
    assert_eq!(cfg.layer_rope_theta(1), 1e6);
    assert_eq!(cfg.layer_n_head(0), 6);
    assert_eq!(cfg.layer_n_head(1), 4);
    assert_eq!(cfg.swa_window, 128);
    assert!(!cfg.is_moe_layer(0));
    assert!(cfg.is_moe_layer(1) && cfg.is_moe_layer(2));
    let mc = cfg.moe.expect("moe");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (8, 2, 32));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(!mc.norm_w && !mc.weight_before);
    assert_eq!(mc.scale, 1.0);
    assert_eq!(cfg.shexp_ff, 48);
    assert_eq!(cfg.swiglu_clamp_exp, vec![7.0; 3]);
    assert_eq!(cfg.swiglu_clamp_shexp, vec![5.0; 3]);
}

#[test]
fn step35_handles_optional_clamps_gating_and_all_moe_without_dense_ff() {
    let mut m = step35_fixture(2, 0, 0);
    m.meta.retain(|(k, _)| {
        !matches!(
            k.as_str(),
            "step35.feed_forward_length"
                | "step35.swiglu_clamp_exp"
                | "step35.swiglu_clamp_shexp"
                | "step35.rope.freq_base_swa"
        )
    });
    m.meta.extend([
        ("step35.expert_gating_func".into(), Meta::U32(1)),
        ("step35.expert_weights_norm".into(), Meta::Bool(true)),
        ("step35.expert_weights_scale".into(), Meta::F32(0.5)),
    ]);
    let cfg = config_from_fixture("step35-all-moe", &m).expect("all-MoE step35 parses");
    assert_eq!(cfg.n_ff, 48);
    assert_eq!(cfg.swa_rope_theta, 1e4);
    assert_eq!(cfg.swiglu_clamp_exp, vec![0.0; 2]);
    assert_eq!(cfg.swiglu_clamp_shexp, vec![0.0; 2]);
    let mc = cfg.moe.expect("moe");
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w);
    assert_eq!(mc.scale, 0.5);
}

#[test]
fn step35_refuses_invalid_hparams_and_unexpected_tensors() {
    let mut no_eps = step35_fixture(2, 1, 0);
    no_eps
        .meta
        .retain(|(k, _)| k != "step35.attention.layer_norm_rms_epsilon");
    assert!(
        refusal(config_from_fixture("step35-no-eps", &no_eps))
            .contains("layer_norm_rms_epsilon missing")
    );

    let mut non_causal = step35_fixture(2, 1, 0);
    non_causal
        .meta
        .push(("step35.attention.causal".into(), Meta::Bool(false)));
    assert!(
        refusal(config_from_fixture("step35-non-causal", &non_causal))
            .contains("attention.causal = false")
    );

    let mut bad_gating = step35_fixture(2, 1, 0);
    bad_gating
        .meta
        .push(("step35.expert_gating_func".into(), Meta::U32(3)));
    assert!(
        refusal(config_from_fixture("step35-bad-gf", &bad_gating))
            .contains("expert_gating_func = 3")
    );

    let mut bad_clamp = step35_fixture(2, 1, 0);
    bad_clamp
        .meta
        .retain(|(k, _)| k != "step35.swiglu_clamp_exp");
    bad_clamp
        .meta
        .push(("step35.swiglu_clamp_exp".into(), Meta::F32(-1.0)));
    assert!(
        refusal(config_from_fixture("step35-neg-clamp", &bad_clamp))
            .contains("finite and non-negative")
    );

    let mut extra_tensor = step35_fixture(2, 1, 0);
    extra_tensor.tensors.push(TensorSpec::new(
        "blk.0.unexpected_tensor.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    assert!(
        refusal(config_from_fixture("step35-extra", &extra_tensor))
            .contains("blk.0.unexpected_tensor.weight")
    );
}
