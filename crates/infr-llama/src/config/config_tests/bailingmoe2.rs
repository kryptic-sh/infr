//! `config`'s tests of `bailingmoe2.rs`: `bailingmoe2` and `dots1` parsing, shared-expert
//! widths, MoE gating/bias/norm/scale rules, NextN skipping (`bailingmoe2`), and tensor/metadata
//! refusals.

use super::*;
use infr_core::graph::MoeGating;

fn bailingmoe2_fixture(
    dense_lead: u32,
    gating_func: Option<u8>,
    shared_count: u32,
    shared_ff: Option<u32>,
    with_epb: bool,
    n_nextn: u32,
) -> SyntheticModel {
    let n_all = 3 + n_nextn;
    let mut model = arch_fixture(
        "bailingmoe2",
        &[
            ("block_count", n_all),
            ("embedding_length", 32),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 8),
            ("feed_forward_length", 48),
            ("leading_dense_block_count", dense_lead),
            ("expert_count", 4),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", 24),
            ("expert_shared_count", shared_count),
        ],
    );
    model.meta.extend([
        (
            "bailingmoe2.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("bailingmoe2.rope.freq_base".into(), Meta::F32(1e4)),
    ]);
    if let Some(gf) = gating_func {
        model.meta.push((
            "bailingmoe2.expert_gating_func".into(),
            Meta::U32(u32::from(gf)),
        ));
    }
    if let Some(sff) = shared_ff {
        model.meta.push((
            "bailingmoe2.expert_shared_feed_forward_length".into(),
            Meta::U32(sff),
        ));
    }
    if n_nextn > 0 {
        model.meta.push((
            "bailingmoe2.nextn_predict_layers".into(),
            Meta::U32(n_nextn),
        ));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
        TensorSpec::new("output.weight", vec![32, 16], Fill::Rand(0.1)),
    ];
    for l in 0..3usize {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("attn_qkv.weight", vec![32, 64], Fill::Rand(0.1)),
            ("attn_output.weight", vec![32, 32], Fill::Rand(0.1)),
            ("attn_q_norm.weight", vec![8], Fill::Gain),
            ("attn_k_norm.weight", vec![8], Fill::Gain),
            ("ffn_norm.weight", vec![32], Fill::Gain),
        ] {
            tensors.push(TensorSpec::new(p(name), shape, fill));
        }
        if l < dense_lead as usize {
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
            if with_epb {
                tensors.push(TensorSpec::new(
                    p("exp_probs_b.bias"),
                    vec![4],
                    Fill::Rand(0.05),
                ));
            }
            for (name, shape) in [
                ("ffn_gate_exps.weight", vec![32, 24, 4]),
                ("ffn_up_exps.weight", vec![32, 24, 4]),
                ("ffn_down_exps.weight", vec![24, 32, 4]),
            ] {
                tensors.push(TensorSpec::new(p(name), shape, Fill::Rand(0.1)));
            }
            if shared_count > 0 {
                let sff = shared_ff.unwrap_or(24) as usize * shared_count as usize;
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
    for l in 3..n_all as usize {
        tensors.push(TensorSpec::new(
            format!("blk.{l}.nextn.eh_proj.weight"),
            vec![64, 32],
            Fill::Rand(0.1),
        ));
    }
    model.tensors = tensors;
    model
}

fn dots1_fixture(
    dense_lead: u32,
    n_kv: u32,
    gating_func: Option<u8>,
    shared_count: u32,
    fused_qkv: bool,
    with_qkv_bias: bool,
) -> SyntheticModel {
    let mut model = arch_fixture(
        "dots1",
        &[
            ("block_count", 3),
            ("embedding_length", 48),
            ("attention.head_count", 4),
            ("attention.head_count_kv", n_kv),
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
            "dots1.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("dots1.rope.freq_base".into(), Meta::F32(1e4)),
    ]);
    if let Some(gf) = gating_func {
        model
            .meta
            .push(("dots1.expert_gating_func".into(), Meta::U32(u32::from(gf))));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![48, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![48], Fill::Gain),
        TensorSpec::new("output.weight", vec![48, 16], Fill::Rand(0.1)),
    ];
    let qrow = 4 * 8;
    let kvrow = n_kv as usize * 8;
    for l in 0..3usize {
        let p = |n: &str| format!("blk.{l}.{n}");
        tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![48], Fill::Gain));
        if fused_qkv {
            tensors.push(TensorSpec::new(
                p("attn_qkv.weight"),
                vec![48, qrow + 2 * kvrow],
                Fill::Rand(0.1),
            ));
        } else {
            tensors.push(TensorSpec::new(
                p("attn_q.weight"),
                vec![48, qrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_k.weight"),
                vec![48, kvrow],
                Fill::Rand(0.1),
            ));
            tensors.push(TensorSpec::new(
                p("attn_v.weight"),
                vec![48, kvrow],
                Fill::Rand(0.1),
            ));
        }
        if with_qkv_bias {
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
        for (name, shape, fill) in [
            ("attn_output.weight", vec![qrow, 48], Fill::Rand(0.1)),
            ("attn_q_norm.weight", vec![8], Fill::Gain),
            ("attn_k_norm.weight", vec![8], Fill::Gain),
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

#[test]
fn bailingmoe2_parses_moe_shared_expert_nextn_and_refuses_bad_files() {
    let model = bailingmoe2_fixture(1, Some(2), 1, Some(40), true, 1);
    let cfg = config_from_fixture("bailingmoe2-ok", &model).expect("bailingmoe2 parses");
    assert!(cfg.bailingmoe2 && cfg.qk_norm && !cfg.permute_qk_neox && cfg.optional_router_bias);
    assert!(!cfg.shexp_gated && !cfg.qkv_bias);
    assert_eq!(
        (cfg.n_layer, cfg.n_layer_nextn, cfg.n_layer_dense_lead),
        (3, 1, 1)
    );
    assert_eq!(cfg.shexp_ff, 40);
    let mc = cfg.moe.expect("moe");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 24));
    assert_eq!(mc.gating, MoeGating::Sigmoid);
    assert!(!mc.norm_w);

    // Absent `expert_shared_feed_forward_length` falls back to `n_ff_exp * n_expert_shared`.
    let mut no_ff = bailingmoe2_fixture(0, Some(1), 2, None, false, 0);
    no_ff
        .meta
        .retain(|(k, _)| k != "bailingmoe2.feed_forward_length");
    let cfg_fb = config_from_fixture("bailingmoe2-fb", &no_ff).expect("all-MoE bailingmoe2 parses");
    assert_eq!(cfg_fb.shexp_ff, 48);
    assert_eq!(cfg_fb.moe.expect("moe").gating, MoeGating::Softmax);

    // Missing `expert_gating_func` must fail.
    let no_gf = bailingmoe2_fixture(1, None, 1, None, true, 0);
    let err_gf = config_from_fixture("bailingmoe2-no-gf", &no_gf)
        .expect_err("missing expert_gating_func must fail")
        .to_string();
    assert!(
        err_gf.contains("bailingmoe2.expert_gating_func"),
        "{err_gf}"
    );

    // Missing `output.weight` must fail (`bailingmoe2.cpp` creates `output.weight` unconditionally).
    let mut no_out = bailingmoe2_fixture(1, Some(2), 1, None, true, 0);
    no_out.tensors.retain(|t| t.name != "output.weight");
    let err_out = config_from_fixture("bailingmoe2-no-out", &no_out)
        .expect_err("missing output.weight must fail")
        .to_string();
    assert!(err_out.contains("output.weight"), "{err_out}");

    // Split `attn_q.weight` beside `attn_qkv.weight` is rejected as unexpected.
    let mut with_split = bailingmoe2_fixture(1, Some(2), 1, None, true, 0);
    with_split.tensors.push(TensorSpec::new(
        "blk.0.attn_q.weight",
        vec![32, 32],
        Fill::Rand(0.1),
    ));
    let err_split = config_from_fixture("bailingmoe2-split", &with_split)
        .expect_err("unexpected attn_q must fail")
        .to_string();
    assert!(err_split.contains("blk.0.attn_q.weight"), "{err_split}");
}

#[test]
fn dots1_parses_mha_fused_or_split_qkv_and_refuses_bad_files() {
    let split = dots1_fixture(1, 4, Some(2), 2, false, true);
    let cfg = config_from_fixture("dots1-split", &split).expect("dots1 split parses");
    assert!(cfg.dots1 && cfg.qk_norm && !cfg.permute_qk_neox && cfg.qkv_bias);
    assert!(cfg.optional_router_bias && !cfg.shexp_gated);
    assert_eq!(
        (cfg.n_embd, cfg.n_head, cfg.n_kv, cfg.head_dim),
        (48, 4, 4, 8)
    );
    assert_eq!(cfg.shexp_ff, 32);

    let fused = dots1_fixture(0, 4, Some(1), 1, true, false);
    let cfg_fused = config_from_fixture("dots1-fused", &fused).expect("dots1 fused parses");
    assert_eq!(cfg_fused.shexp_ff, 16);
    assert_eq!(cfg_fused.moe.expect("moe").gating, MoeGating::Softmax);

    // GQA (`n_kv != n_head`) must fail because `dots1.cpp` sizes K/V tensors by `n_head`.
    let gqa = dots1_fixture(1, 2, Some(2), 1, false, false);
    let err_gqa = config_from_fixture("dots1-gqa", &gqa)
        .expect_err("GQA dots1 must fail")
        .to_string();
    assert!(err_gqa.contains("head_count_kv"), "{err_gqa}");

    // Partial RoPE must fail (`dots1.cpp`: `n_embd_head == n_rot`).
    let mut partial_rope = dots1_fixture(1, 4, Some(2), 1, false, false);
    partial_rope
        .meta
        .push(("dots1.rope.dimension_count".into(), Meta::U32(4)));
    let err_rope = config_from_fixture("dots1-partial-rope", &partial_rope)
        .expect_err("partial RoPE dots1 must fail")
        .to_string();
    assert!(err_rope.contains("rope.dimension_count"), "{err_rope}");

    // NextN blocks are not supported on `dots1`.
    let mut with_nextn = dots1_fixture(1, 4, Some(2), 1, false, false);
    with_nextn
        .meta
        .push(("dots1.nextn_predict_layers".into(), Meta::U32(1)));
    let err_nextn = config_from_fixture("dots1-nextn", &with_nextn)
        .expect_err("dots1 nextn must fail")
        .to_string();
    assert!(err_nextn.contains("nextn_predict_layers"), "{err_nextn}");

    // Absent `expert_gating_func` when MoE layers run must fail (`build_moe_ffn` aborts on 0).
    let no_gf = dots1_fixture(1, 4, None, 1, false, false);
    let err_gf = config_from_fixture("dots1-no-gf", &no_gf)
        .expect_err("dots1 missing gating func must fail")
        .to_string();
    assert!(err_gf.contains("dots1.expert_gating_func"), "{err_gf}");
}
