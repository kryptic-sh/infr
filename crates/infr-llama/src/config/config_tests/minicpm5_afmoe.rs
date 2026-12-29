//! `config`'s tests of `minicpm5_afmoe.rs`: `minicpm5_moe` and `afmoe` parsing, required vs
//! optional MoE/dense-lead/SWA/sandwich-norm/embed-scale metadata, and tensor/metadata refusals.

use super::*;
use infr_core::graph::MoeGating;

fn minicpm5_moe_fixture(
    dense_lead: u32,
    gating_func: Option<u8>,
    shared_count: u32,
    weights_norm: Option<bool>,
    weights_scale: Option<f32>,
    tied_output: bool,
) -> SyntheticModel {
    let mut model = arch_fixture(
        "minicpm5_moe",
        &[
            ("block_count", 3),
            ("embedding_length", 48),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 8),
            ("feed_forward_length", 48),
            ("leading_dense_block_count", dense_lead),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 16),
            ("expert_shared_count", shared_count),
        ],
    );
    model.meta.extend([
        (
            "minicpm5_moe.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("minicpm5_moe.rope.freq_base".into(), Meta::F32(1e4)),
    ]);
    if let Some(gf) = gating_func {
        model.meta.push((
            "minicpm5_moe.expert_gating_func".into(),
            Meta::U32(u32::from(gf)),
        ));
    }
    if let Some(wn) = weights_norm {
        model
            .meta
            .push(("minicpm5_moe.expert_weights_norm".into(), Meta::Bool(wn)));
    }
    if let Some(ws) = weights_scale {
        model
            .meta
            .push(("minicpm5_moe.expert_weights_scale".into(), Meta::F32(ws)));
    }

    let qrow = 4 * 8;
    let kvrow = 2 * 8;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![48, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![48], Fill::Gain),
    ];
    if !tied_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![48, 16],
            Fill::Rand(0.1),
        ));
    }
    for l in 0..3usize {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![48], Fill::Gain),
            ("attn_q.weight", vec![48, qrow], Fill::Rand(0.1)),
            ("attn_k.weight", vec![48, kvrow], Fill::Rand(0.1)),
            ("attn_v.weight", vec![48, kvrow], Fill::Rand(0.1)),
            ("attn_output.weight", vec![qrow, 48], Fill::Rand(0.1)),
            ("attn_gate.weight", vec![48, qrow], Fill::Rand(0.1)),
            ("ffn_norm.weight", vec![48], Fill::Gain),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
        if l < dense_lead as usize {
            for (name, shape) in [
                ("ffn_gate.weight", vec![48, 48]),
                ("ffn_up.weight", vec![48, 48]),
                ("ffn_down.weight", vec![48, 48]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
        } else {
            tensors.push(TensorSpec::new(
                p("ffn_gate_inp.weight"),
                vec![48, 4],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("exp_probs_b.bias"),
                vec![4],
                Fill::Rand(0.05),
            ));
            for (name, shape) in [
                ("ffn_gate_exps.weight", vec![48, 16, 4]),
                ("ffn_up_exps.weight", vec![48, 16, 4]),
                ("ffn_down_exps.weight", vec![16, 48, 4]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
            if shared_count > 0 {
                let sff = 16 * shared_count as usize;
                for (name, shape) in [
                    ("ffn_gate_shexp.weight", vec![48, sff]),
                    ("ffn_up_shexp.weight", vec![48, sff]),
                    ("ffn_down_shexp.weight", vec![sff, 48]),
                ] {
                    tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
                }
            }
        }
    }
    model.tensors = tensors;
    model
}

fn afmoe_fixture(
    dense_lead: Option<u32>,
    swa: Option<u32>,
    swa_base: Option<f32>,
    gating_func: Option<u8>,
    shared_count: u32,
) -> SyntheticModel {
    let mut model = arch_fixture(
        "afmoe",
        &[
            ("block_count", 4),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 8),
            ("feed_forward_length", 48),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 16),
            ("expert_shared_count", shared_count),
        ],
    );
    model.meta.extend([
        (
            "afmoe.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("afmoe.rope.freq_base".into(), Meta::F32(1e5)),
    ]);
    if let Some(lead) = dense_lead {
        model
            .meta
            .push(("afmoe.leading_dense_block_count".into(), Meta::U32(lead)));
    }
    if let Some(w) = swa {
        model
            .meta
            .push(("afmoe.attention.sliding_window".into(), Meta::U32(w)));
    }
    if let Some(b) = swa_base {
        model
            .meta
            .push(("afmoe.rope.freq_base_swa".into(), Meta::F32(b)));
    }
    if let Some(gf) = gating_func {
        model
            .meta
            .push(("afmoe.expert_gating_func".into(), Meta::U32(u32::from(gf))));
    }

    let qrow = 4 * 8;
    let kvrow = 2 * 8;
    let lead = dense_lead.unwrap_or(0) as usize;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
    ];
    for l in 0..4usize {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("post_attention_norm.weight", vec![32], Fill::Gain),
            ("attn_q.weight", vec![32, qrow], Fill::Rand(0.1)),
            ("attn_k.weight", vec![32, kvrow], Fill::Rand(0.1)),
            ("attn_v.weight", vec![32, kvrow], Fill::Rand(0.1)),
            ("attn_output.weight", vec![qrow, 32], Fill::Rand(0.1)),
            ("attn_q_norm.weight", vec![8], Fill::Gain),
            ("attn_k_norm.weight", vec![8], Fill::Gain),
            ("attn_gate.weight", vec![32, qrow], Fill::Rand(0.1)),
            ("ffn_norm.weight", vec![32], Fill::Gain),
            ("post_ffw_norm.weight", vec![32], Fill::Gain),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
        if l < lead {
            for (name, shape) in [
                ("ffn_gate.weight", vec![32, 48]),
                ("ffn_up.weight", vec![32, 48]),
                ("ffn_down.weight", vec![48, 32]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
        } else {
            tensors.push(TensorSpec::new(
                p("ffn_gate_inp.weight"),
                vec![32, 4],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("exp_probs_b.bias"),
                vec![4],
                Fill::Rand(0.05),
            ));
            for (name, shape) in [
                ("ffn_gate_exps.weight", vec![32, 16, 4]),
                ("ffn_up_exps.weight", vec![32, 16, 4]),
                ("ffn_down_exps.weight", vec![16, 32, 4]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
            if shared_count > 0 {
                let sff = 16 * shared_count as usize;
                for (name, shape) in [
                    ("ffn_gate_shexp.weight", vec![32, sff]),
                    ("ffn_up_shexp.weight", vec![32, sff]),
                    ("ffn_down_shexp.weight", vec![sff, 32]),
                ] {
                    tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
                }
            }
        }
    }
    model.tensors = tensors;
    model
}

#[test]
fn minicpm5_moe_parses_defaults_and_refuses_missing_required_keys() {
    let model = minicpm5_moe_fixture(1, None, 2, Some(true), Some(2.5), true);
    let cfg = config_from_fixture("minicpm5-ok", &model).expect("minicpm5_moe parses");
    assert!(cfg.minicpm5_moe && !cfg.qk_norm && cfg.permute_qk_neox && !cfg.sandwich_norm);
    assert_eq!(cfg.embed_scale(), 1.0);
    assert_eq!(
        (cfg.n_layer, cfg.n_layer_dense_lead, cfg.shexp_ff),
        (3, 1, 32)
    );
    let mc = cfg.moe.expect("moe");
    assert_eq!(mc.gating, MoeGating::Sigmoid);
    assert!(mc.norm_w);
    assert_eq!(mc.scale, 2.5);

    // Absent `leading_dense_block_count` or `expert_weights_norm` or `expert_weights_scale` must fail.
    let mut no_lead = minicpm5_moe_fixture(1, None, 1, Some(false), Some(0.0), false);
    no_lead
        .meta
        .retain(|(k, _)| k != "minicpm5_moe.leading_dense_block_count");
    assert!(
        config_from_fixture("minicpm5-no-lead", &no_lead)
            .expect_err("missing leading_dense_block_count must fail")
            .to_string()
            .contains("leading_dense_block_count")
    );

    let no_wn = minicpm5_moe_fixture(1, None, 1, None, Some(1.0), false);
    assert!(
        config_from_fixture("minicpm5-no-wn", &no_wn)
            .expect_err("missing expert_weights_norm must fail")
            .to_string()
            .contains("expert_weights_norm")
    );

    let no_ws = minicpm5_moe_fixture(1, None, 1, Some(true), None, false);
    assert!(
        config_from_fixture("minicpm5-no-ws", &no_ws)
            .expect_err("missing expert_weights_scale must fail")
            .to_string()
            .contains("expert_weights_scale")
    );

    // Missing `attn_gate.weight` or `exp_probs_b.bias` must fail.
    let mut no_gate = minicpm5_moe_fixture(1, Some(1), 0, Some(false), Some(0.0), false);
    no_gate
        .tensors
        .retain(|t| t.name != "blk.0.attn_gate.weight");
    assert!(
        config_from_fixture("minicpm5-no-gate", &no_gate)
            .expect_err("missing attn_gate must fail")
            .to_string()
            .contains("attn_gate")
    );

    let mut no_epb = minicpm5_moe_fixture(1, Some(1), 0, Some(false), Some(0.0), false);
    no_epb
        .tensors
        .retain(|t| t.name != "blk.1.exp_probs_b.bias");
    assert!(
        config_from_fixture("minicpm5-no-epb", &no_epb)
            .expect_err("missing exp_probs_b must fail")
            .to_string()
            .contains("exp_probs_b")
    );
}

#[test]
fn afmoe_parses_swa_nope_sandwich_and_mup_embed_scale() {
    let model = afmoe_fixture(Some(1), Some(16), Some(1e4), None, 2);
    let cfg = config_from_fixture("afmoe-ok", &model).expect("afmoe parses");
    assert!(cfg.afmoe && cfg.qk_norm && !cfg.permute_qk_neox && cfg.sandwich_norm);
    assert!((cfg.embed_scale() - (32.0f32).sqrt()).abs() < 1e-6);
    assert_eq!(
        (
            cfg.n_layer,
            cfg.n_layer_dense_lead,
            cfg.shexp_ff,
            cfg.no_rope_step
        ),
        (4, 1, 32, 4)
    );
    assert_eq!(
        (cfg.swa_window, cfg.rope_theta, cfg.swa_rope_theta),
        (16, 1e5, 1e4)
    );
    assert!(cfg.is_swa_layer(0) && cfg.is_swa_layer(1) && cfg.is_swa_layer(2));
    assert!(!cfg.is_swa_layer(3));
    assert!(!cfg.is_nope_layer(0) && !cfg.is_nope_layer(1) && !cfg.is_nope_layer(2));
    assert!(cfg.is_nope_layer(3));
    let mc = cfg.moe.expect("moe");
    assert_eq!(mc.gating, MoeGating::Sigmoid);
    assert!(!mc.norm_w);
    assert_eq!(mc.scale, 1.0);

    // Optional `leading_dense_block_count` and `attention.sliding_window` default to 0, while
    // `no_rope_step = 4` still disables RoPE on layer 3.
    let mut no_swa = afmoe_fixture(None, None, None, Some(1), 0);
    no_swa
        .meta
        .retain(|(k, _)| k != "afmoe.feed_forward_length");
    let cfg_no_swa =
        config_from_fixture("afmoe-no-swa", &no_swa).expect("afmoe without SWA parses");
    assert_eq!(cfg_no_swa.swa_window, 0);
    assert!((0..4).all(|l| !cfg_no_swa.is_swa_layer(l)));
    assert!(cfg_no_swa.is_nope_layer(3));
    assert_eq!(cfg_no_swa.moe.expect("moe").gating, MoeGating::Softmax);

    // Missing `post_attention_norm.weight` must fail.
    let mut no_post = afmoe_fixture(Some(1), Some(16), None, None, 1);
    no_post
        .tensors
        .retain(|t| t.name != "blk.0.post_attention_norm.weight");
    assert!(
        config_from_fixture("afmoe-no-post", &no_post)
            .expect_err("missing post_attention_norm must fail")
            .to_string()
            .contains("post_attention_norm")
    );
}
