//! `config`'s tests of `mimo2.rs` and `mimo2` parsing/refusals.

use super::*;

struct Mimo2Spec<'a> {
    n_layer_trunk: usize,
    n_layer_nextn: usize,
    dense_layers: &'a [usize],
    fused_qkv_layers: &'a [usize],
    swa_pattern: Meta,
    kv_heads: Meta,
    exp_ff: Meta,
    value_scale: Option<f32>,
    rope_freq_base_swa: Option<f32>,
}

fn mimo2_fixture(spec: Mimo2Spec<'_>) -> SyntheticModel {
    let Mimo2Spec {
        n_layer_trunk,
        n_layer_nextn,
        dense_layers,
        fused_qkv_layers,
        swa_pattern,
        kv_heads,
        exp_ff,
        value_scale,
        rope_freq_base_swa,
    } = spec;
    let n_layer_all = n_layer_trunk + n_layer_nextn;
    let k = |key: &str| format!("mimo2.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("mimo2".to_string()),
        ),
        u("block_count", n_layer_all),
        u("embedding_length", 32),
        u("feed_forward_length", 48),
        u("attention.head_count", 4),
        (k("attention.head_count_kv"), kv_heads),
        u("attention.key_length", 16),
        u("attention.value_length", 16),
        u("rope.dimension_count", 8),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-6)),
        u("attention.sliding_window", 4),
        (k("attention.sliding_window_pattern"), swa_pattern),
        u("expert_count", 6),
        u("expert_used_count", 2),
        (k("expert_feed_forward_length"), exp_ff),
    ];
    if n_layer_nextn > 0 {
        meta.push(u("nextn_predict_layers", n_layer_nextn));
    }
    if let Some(vs) = value_scale {
        meta.push((k("attention.value_scale"), Meta::F32(vs)));
    }
    if let Some(base) = rope_freq_base_swa {
        meta.push((k("rope.freq_base_swa"), Meta::F32(base)));
    }

    let z = |n: &str| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]));
    let mut tensors = vec![dummy_embd(), z("output_norm.weight"), z("output.weight")];
    for l in 0..n_layer_trunk {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(z(&p("attn_norm.weight")));
        if fused_qkv_layers.contains(&l) {
            tensors.push(z(&p("attn_qkv.weight")));
        } else {
            tensors.push(z(&p("attn_q.weight")));
            tensors.push(z(&p("attn_k.weight")));
            tensors.push(z(&p("attn_v.weight")));
        }
        tensors.push(z(&p("attn_output.weight")));
        tensors.push(z(&p("ffn_norm.weight")));
        if dense_layers.contains(&l) {
            tensors.push(z(&p("ffn_gate.weight")));
            tensors.push(z(&p("ffn_up.weight")));
            tensors.push(z(&p("ffn_down.weight")));
        } else {
            tensors.push(z(&p("ffn_gate_inp.weight")));
            tensors.push(z(&p("ffn_gate_exps.weight")));
            tensors.push(z(&p("ffn_up_exps.weight")));
            tensors.push(z(&p("ffn_down_exps.weight")));
        }
    }
    for l in n_layer_trunk..n_layer_all {
        tensors.push(z(&format!("blk.{l}.nextn.eh_proj.weight")));
    }
    SyntheticModel { meta, tensors }
}

#[test]
fn mimo2_parses_swa_pattern_kv_heads_value_scale_moe_and_nextn() {
    let model = mimo2_fixture(Mimo2Spec {
        n_layer_trunk: 4,
        n_layer_nextn: 3,
        dense_layers: &[0],
        fused_qkv_layers: &[1, 2],
        swa_pattern: Meta::U32Arr(vec![1, 0, 1, 0, 1, 1, 1]),
        kv_heads: Meta::U32Arr(vec![2, 1, 2, 1, 2, 2, 2]),
        exp_ff: Meta::U32Arr(vec![24; 7]),
        value_scale: Some(0.75),
        rope_freq_base_swa: Some(1.0e4),
    });
    let cfg = config_from_fixture("mimo2-parse", &model).expect("mimo2 fixture must parse");
    assert!(cfg.mimo2 && cfg.permute_qk_neox && !cfg.qk_norm && cfg.optional_router_bias);
    assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (4, 3));
    assert_eq!((cfg.n_head, cfg.n_kv, cfg.n_kv_swa), (4, 1, 2));
    assert_eq!((cfg.head_dim, cfg.rope_dim), (16, 8));
    assert_eq!(cfg.swa_window, 4);
    assert_eq!(cfg.swa_layers, vec![true, false, true, false]);
    assert_eq!((cfg.rope_theta, cfg.swa_rope_theta), (1.0e6, 1.0e4));
    assert_eq!(cfg.attn_value_scale, 0.75);
    assert_eq!(cfg.mimo2_dense_layers, vec![true, false, false, false]);
    assert!(!cfg.is_moe_layer(0) && cfg.is_moe_layer(1) && cfg.is_moe_layer(3));
    let moe = cfg.moe.expect("moe config");
    assert_eq!((moe.n_expert, moe.n_used, moe.n_ff_exp), (6, 2, 24));
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Sigmoid);
    assert!(moe.norm_w && !moe.weight_before);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));

    // Bool sliding_window_pattern, scalar expert_feed_forward_length, default swa_rope_theta,
    // and value_scale = 1.0 disabling scaling.
    let bool_model = mimo2_fixture(Mimo2Spec {
        n_layer_trunk: 2,
        n_layer_nextn: 0,
        dense_layers: &[],
        fused_qkv_layers: &[0, 1],
        swa_pattern: Meta::BoolArr(vec![true, false]),
        kv_heads: Meta::U32(2),
        exp_ff: Meta::U32(24),
        value_scale: Some(1.0),
        rope_freq_base_swa: None,
    });
    let bool_cfg = config_from_fixture("mimo2-bool", &bool_model).expect("bool pattern parses");
    assert_eq!(bool_cfg.swa_layers, vec![true, false]);
    assert_eq!(bool_cfg.swa_rope_theta, 10000.0);
    assert_eq!(bool_cfg.attn_value_scale, 0.0);
    assert!(bool_cfg.is_moe_layer(0) && bool_cfg.is_moe_layer(1));
}

#[test]
fn mimo2_refuses_missing_keys_heterogeneous_dims_and_bad_tensors() {
    let base = || {
        mimo2_fixture(Mimo2Spec {
            n_layer_trunk: 2,
            n_layer_nextn: 0,
            dense_layers: &[0],
            fused_qkv_layers: &[1],
            swa_pattern: Meta::BoolArr(vec![true, false]),
            kv_heads: Meta::U32Arr(vec![2, 1]),
            exp_ff: Meta::U32(24),
            value_scale: Some(0.5),
            rope_freq_base_swa: Some(1.0e4),
        })
    };

    for drop_key in [
        "mimo2.attention.layer_norm_rms_epsilon",
        "mimo2.attention.sliding_window",
        "mimo2.attention.sliding_window_pattern",
        "mimo2.expert_feed_forward_length",
    ] {
        let mut m = base();
        m.meta.retain(|(k, _)| k != drop_key);
        let err = refusal(config_from_fixture("mimo2-drop-key", &m));
        assert!(err.contains(drop_key), "missing {drop_key}: {err}");
    }

    let mut non_causal = base();
    non_causal
        .meta
        .push(("mimo2.attention.causal".into(), Meta::Bool(false)));
    assert!(
        refusal(config_from_fixture("mimo2-non-causal", &non_causal))
            .contains("mimo2.attention.causal = false")
    );

    for bad_dim in [
        "mimo2.attention.value_length",
        "mimo2.attention.key_length_swa",
        "mimo2.attention.value_length_swa",
    ] {
        let mut m = base();
        m.meta.retain(|(k, _)| k != bad_dim);
        m.meta.push((bad_dim.into(), Meta::U32(8)));
        let err = refusal(config_from_fixture("mimo2-bad-dim", &m));
        assert!(err.contains(bad_dim), "{bad_dim}: {err}");
    }

    let mut bad_swa_rot = base();
    bad_swa_rot
        .meta
        .push(("mimo2.rope.dimension_count_swa".into(), Meta::U32(4)));
    assert!(
        refusal(config_from_fixture("mimo2-swa-rot", &bad_swa_rot))
            .contains("mimo2.rope.dimension_count_swa")
    );

    let mut grouped = base();
    grouped
        .meta
        .push(("mimo2.expert_group_count".into(), Meta::U32(2)));
    assert!(
        refusal(config_from_fixture("mimo2-grouped", &grouped))
            .contains("mimo2.expert_group_count = 2")
    );

    let mut no_out = base();
    no_out.tensors.retain(|t| t.name != "output.weight");
    assert!(refusal(config_from_fixture("mimo2-no-out", &no_out)).contains("output.weight"));

    let mut mixed_qkv = base();
    mixed_qkv.tensors.push(TensorSpec::new(
        "blk.1.attn_q.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    assert!(
        refusal(config_from_fixture("mimo2-mixed-qkv", &mixed_qkv))
            .contains("blk.1.attn_qkv.weight")
    );

    let mut qkv_bias = base();
    qkv_bias.tensors.push(TensorSpec::new(
        "blk.1.attn_qkv.bias",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    assert!(
        refusal(config_from_fixture("mimo2-qkv-bias", &qkv_bias)).contains("blk.1.attn_qkv.bias")
    );

    let mut extra = base();
    extra.tensors.push(TensorSpec::new(
        "blk.0.mystery.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    assert!(refusal(config_from_fixture("mimo2-extra", &extra)).contains("blk.0.mystery.weight"));

    for scale in [
        "blk.1.attn_qkv.scale",
        "blk.0.attn_output.scale",
        "blk.0.ffn_up.scale",
        "blk.1.ffn_down_exps.scale",
        "output.scale",
    ] {
        let mut m = base();
        m.tensors
            .push(TensorSpec::new(scale, vec![8], Fill::Exact(vec![0.0; 8])));
        let err = refusal(config_from_fixture("mimo2-scale", &m));
        assert!(err.starts_with(scale), "{scale}: {err}");
    }

    let mut input_scale = base();
    input_scale.tensors.push(TensorSpec::new(
        "blk.1.attn_qkv.input_scale",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    config_from_fixture("mimo2-input-scale", &input_scale).expect("unread input_scale is accepted");
}
