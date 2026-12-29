//! `config`'s tests of `mellum.rs`: `mellum` parsing, default softmax gating and
//! `expert_weights_norm`, SWA pattern + `rope.freq_base_swa`, `expert_feed_forward_length`
//! fallback, NextN block skipping, and metadata/tensor refusals.

use super::*;
use infr_core::graph::MoeGating;

#[derive(Clone, Copy)]
struct MellumSpec {
    n_trunk: usize,
    n_nextn: usize,
    swa_window: Option<u32>,
    swa_base: Option<f32>,
    gating_func: Option<u8>,
    weights_norm: Option<bool>,
    fused_qkv: bool,
    with_qkv_bias: bool,
    expert_ff: u32,
    dense_ff: Option<u32>,
}

impl Default for MellumSpec {
    fn default() -> Self {
        Self {
            n_trunk: 4,
            n_nextn: 0,
            swa_window: Some(16),
            swa_base: Some(5000.0),
            gating_func: None,
            weights_norm: None,
            fused_qkv: false,
            with_qkv_bias: false,
            expert_ff: 16,
            dense_ff: None,
        }
    }
}

fn mellum_fixture(spec: MellumSpec) -> SyntheticModel {
    let n_all = spec.n_trunk + spec.n_nextn;
    let mut pairs = vec![
        ("block_count", n_all as u32),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("rope.dimension_count", 8),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", spec.expert_ff),
    ];
    if let Some(ff) = spec.dense_ff {
        pairs.push(("feed_forward_length", ff));
    }
    if spec.n_nextn > 0 {
        pairs.push(("nextn_predict_layers", spec.n_nextn as u32));
    }
    let mut model = arch_fixture("mellum", &pairs);
    model.meta.extend([
        (
            "mellum.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("mellum.rope.freq_base".into(), Meta::F32(1e4)),
    ]);
    if let Some(w) = spec.swa_window {
        model
            .meta
            .push(("mellum.attention.sliding_window".into(), Meta::U32(w)));
    }
    if let Some(b) = spec.swa_base {
        model
            .meta
            .push(("mellum.rope.freq_base_swa".into(), Meta::F32(b)));
    }
    if let Some(gf) = spec.gating_func {
        model
            .meta
            .push(("mellum.expert_gating_func".into(), Meta::U32(u32::from(gf))));
    }
    if let Some(wn) = spec.weights_norm {
        model
            .meta
            .push(("mellum.expert_weights_norm".into(), Meta::Bool(wn)));
    }

    let qrow = 4 * 8;
    let kvrow = 2 * 8;
    let exp_ff = if spec.expert_ff > 0 {
        spec.expert_ff as usize
    } else {
        spec.dense_ff.unwrap_or(32) as usize / 2
    };
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
        TensorSpec::new("output.weight", vec![32, 16], Fill::Rand(0.1)),
    ];
    for l in 0..n_all {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("attn_output.weight", vec![qrow, 32], Fill::Rand(0.1)),
            ("attn_q_norm.weight", vec![8], Fill::Gain),
            ("attn_k_norm.weight", vec![8], Fill::Gain),
            ("ffn_norm.weight", vec![32], Fill::Gain),
            ("ffn_gate_inp.weight", vec![32, 4], Fill::Rand(0.1)),
            ("ffn_gate_exps.weight", vec![32, exp_ff, 4], Fill::Rand(0.1)),
            ("ffn_up_exps.weight", vec![32, exp_ff, 4], Fill::Rand(0.1)),
            ("ffn_down_exps.weight", vec![exp_ff, 32, 4], Fill::Rand(0.1)),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
        if spec.fused_qkv {
            tensors.push(TensorSpec::new(
                p("attn_qkv.weight"),
                vec![32, qrow + 2 * kvrow],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![32, qrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![32, kvrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![32, kvrow],
                Fill::Rand(0.1),
            ));
        }
        if spec.with_qkv_bias {
            tensors.push(TensorSpec::new(
                p("attn_q.bias"),
                vec![qrow],
                Fill::Rand(0.05),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.bias"),
                vec![kvrow],
                Fill::Rand(0.05),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.bias"),
                vec![kvrow],
                Fill::Rand(0.05),
            ));
        }
        if l >= spec.n_trunk {
            for (name, shape, fill) in [
                ("nextn.eh_proj.weight", vec![64, 32], Fill::Rand(0.1)),
                ("nextn.enorm.weight", vec![32], Fill::Gain),
                ("nextn.hnorm.weight", vec![32], Fill::Gain),
                ("nextn.shared_head_norm.weight", vec![32], Fill::Gain),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, fill));
            }
        }
    }
    model.tensors = tensors;
    model
}

#[test]
fn mellum_parses_defaults_swa_rope_and_nextn() {
    let model = mellum_fixture(MellumSpec {
        n_nextn: 1,
        ..Default::default()
    });
    let cfg = config_from_fixture("mellum-ok", &model).expect("mellum parses");
    assert!(cfg.mellum && cfg.qk_norm && !cfg.permute_qk_neox && !cfg.sandwich_norm);
    assert_eq!(cfg.embed_scale(), 1.0);
    assert_eq!((cfg.n_layer, cfg.n_layer_nextn), (4, 1));
    assert_eq!(
        (cfg.swa_window, cfg.rope_theta, cfg.swa_rope_theta),
        (16, 1e4, 5000.0)
    );
    assert!(cfg.is_swa_layer(0) && cfg.is_swa_layer(1) && cfg.is_swa_layer(2));
    assert!(!cfg.is_swa_layer(3));
    assert_eq!(cfg.layer_rope_theta(0), 5000.0);
    assert_eq!(cfg.layer_rope_theta(3), 1e4);
    let mc = cfg.moe.expect("moe");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 16));
    assert_eq!(mc.gating, MoeGating::Softmax);
    assert!(mc.norm_w);
    assert_eq!(mc.scale, 1.0);
    assert!(!cfg.optional_router_bias);

    // Without sliding_window, SWA is disabled and swa_rope_theta matches rope_theta.
    let no_swa = mellum_fixture(MellumSpec {
        swa_window: None,
        swa_base: None,
        gating_func: Some(2),
        weights_norm: Some(false),
        fused_qkv: true,
        with_qkv_bias: true,
        expert_ff: 0,
        dense_ff: Some(32),
        ..Default::default()
    });
    let cfg_no_swa =
        config_from_fixture("mellum-no-swa", &no_swa).expect("mellum without SWA parses");
    assert_eq!(cfg_no_swa.swa_window, 0);
    assert!((0..4).all(|l| !cfg_no_swa.is_swa_layer(l)));
    assert!(cfg_no_swa.qkv_bias);
    let mc2 = cfg_no_swa.moe.expect("moe");
    assert_eq!(mc2.gating, MoeGating::Sigmoid);
    assert!(!mc2.norm_w);
    assert_eq!(mc2.n_ff_exp, 16);
}

#[test]
fn mellum_refuses_missing_or_invalid_metadata_and_tensors() {
    // Missing attention.layer_norm_rms_epsilon must fail.
    let mut no_eps = mellum_fixture(MellumSpec::default());
    no_eps
        .meta
        .retain(|(k, _)| k != "mellum.attention.layer_norm_rms_epsilon");
    assert!(
        config_from_fixture("mellum-no-eps", &no_eps)
            .expect_err("missing rms eps must fail")
            .to_string()
            .contains("layer_norm_rms_epsilon")
    );

    // Mismatched rope.dimension_count != head_dim must fail.
    let mut bad_rot = mellum_fixture(MellumSpec::default());
    for (k, v) in &mut bad_rot.meta {
        if k == "mellum.rope.dimension_count" {
            *v = Meta::U32(4);
        }
    }
    assert!(
        config_from_fixture("mellum-bad-rot", &bad_rot)
            .expect_err("partial rope must fail")
            .to_string()
            .contains("rope.dimension_count")
    );

    // Mismatched attention.value_length != key_length must fail.
    let mut bad_val = mellum_fixture(MellumSpec::default());
    for (k, v) in &mut bad_val.meta {
        if k == "mellum.attention.value_length" {
            *v = Meta::U32(4);
        }
    }
    assert!(
        config_from_fixture("mellum-bad-val", &bad_val)
            .expect_err("mismatched value_length must fail")
            .to_string()
            .contains("attention.value_length")
    );

    // expert_gating_func = 0 (NONE) must fail.
    let zero_gf = mellum_fixture(MellumSpec {
        gating_func: Some(0),
        ..Default::default()
    });
    assert!(
        config_from_fixture("mellum-zero-gf", &zero_gf)
            .expect_err("NONE gating_func must fail")
            .to_string()
            .contains("expert_gating_func")
    );

    // Missing output.weight must fail (mellum does not tie token_embd).
    let mut no_out = mellum_fixture(MellumSpec::default());
    no_out.tensors.retain(|t| t.name != "output.weight");
    assert!(
        config_from_fixture("mellum-no-out", &no_out)
            .expect_err("missing output.weight must fail")
            .to_string()
            .contains("output.weight")
    );

    // Unexpected exp_probs_b.bias must fail.
    let mut extra_epb = mellum_fixture(MellumSpec::default());
    extra_epb.tensors.push(TensorSpec::new(
        "blk.0.exp_probs_b.bias",
        vec![4],
        Fill::Rand(0.1),
    ));
    assert!(
        config_from_fixture("mellum-extra-epb", &extra_epb)
            .expect_err("unexpected exp_probs_b must fail")
            .to_string()
            .contains("exp_probs_b")
    );

    // Applied weight scale (.scale) must fail.
    let mut scaled = mellum_fixture(MellumSpec::default());
    scaled.tensors.push(TensorSpec::new(
        "blk.0.attn_output.scale",
        vec![1],
        Fill::Exact(vec![1.0]),
    ));
    assert!(
        config_from_fixture("mellum-scaled", &scaled)
            .expect_err("unapplied weight scale must fail")
            .to_string()
            .contains("attn_output.scale")
    );
}
