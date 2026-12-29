//! `config`'s tests of `granite_hybrid.rs` (`granitehybrid` parsing, Mamba-2 + attention
//! schedule, Granite scales, RoPE/NoPE toggle, MoE + shared expert, and tensor refusals).

use super::*;

#[derive(Clone, Copy)]
struct FixtureOpts {
    moe: bool,
    with_gate_exps: bool,
    shexp_ff: usize,
    rope_finetuned: Option<bool>,
    fused_qkv: bool,
    with_optionals: bool,
}

fn granite_hybrid_fixture(opts: FixtureOpts) -> SyntheticModel {
    let mut m = arch_fixture(
        "granitehybrid",
        &[
            ("block_count", 2),
            ("embedding_length", 16),
            ("attention.head_count", 4),
            ("feed_forward_length", 24),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", 32),
            ("ssm.state_size", 8),
            ("ssm.time_step_rank", 4),
            ("ssm.group_count", 2),
        ],
    );
    m.meta.push((
        "granitehybrid.attention.head_count_kv".into(),
        Meta::U32Arr(vec![0, 2]),
    ));
    m.meta.push((
        "granitehybrid.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-5),
    ));
    if let Some(rf) = opts.rope_finetuned {
        m.meta.push((
            "granitehybrid.rope.scaling.finetuned".into(),
            Meta::Bool(rf),
        ));
    }
    if opts.moe {
        m.meta
            .push(("granitehybrid.expert_count".into(), Meta::U32(4)));
        m.meta
            .push(("granitehybrid.expert_used_count".into(), Meta::U32(2)));
        if opts.shexp_ff > 0 {
            m.meta.push((
                "granitehybrid.expert_shared_feed_forward_length".into(),
                Meta::U32(opts.shexp_ff as u32),
            ));
        }
    }
    if opts.with_optionals {
        m.meta
            .push(("granitehybrid.embedding_scale".into(), Meta::F32(12.0)));
        m.meta
            .push(("granitehybrid.residual_scale".into(), Meta::F32(0.22)));
        m.meta
            .push(("granitehybrid.attention.scale".into(), Meta::F32(0.125)));
        m.meta
            .push(("granitehybrid.logit_scale".into(), Meta::F32(6.0)));
    }

    let mut names = vec!["output_norm.weight".to_string()];
    if opts.with_optionals {
        names.push("output.weight".to_string());
        names.push("rope_freqs.weight".to_string());
    }
    for l in 0..2 {
        let p = |n: &str| format!("blk.{l}.{n}");
        names.push(p("attn_norm.weight"));
        names.push(p("ffn_norm.weight"));
        if l == 0 {
            for n in [
                "ssm_in.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_d",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                names.push(p(n));
            }
            if opts.with_optionals {
                names.push(p("ssm_conv1d.bias"));
            }
        } else {
            if opts.fused_qkv {
                names.push(p("attn_qkv.weight"));
            } else {
                for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                    names.push(p(n));
                }
            }
            if opts.with_optionals {
                for n in [
                    "attn_q.bias",
                    "attn_k.bias",
                    "attn_v.bias",
                    "attn_output.bias",
                ] {
                    names.push(p(n));
                }
            }
            names.push(p("attn_output.weight"));
        }

        if opts.moe {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                names.push(p(n));
            }
            if opts.with_gate_exps {
                names.push(p("ffn_gate_exps.weight"));
            }
            if opts.shexp_ff > 0 {
                for n in [
                    "ffn_gate_shexp.weight",
                    "ffn_up_shexp.weight",
                    "ffn_down_shexp.weight",
                ] {
                    names.push(p(n));
                }
            }
        } else {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                names.push(p(n));
            }
            if opts.with_optionals {
                for n in ["ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"] {
                    names.push(p(n));
                }
            }
        }
    }
    m.tensors.extend(
        names
            .into_iter()
            .map(|n| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn granite_hybrid_parses_dense_and_moe_with_scales_and_rope_toggle() {
    let dense = granite_hybrid_fixture(FixtureOpts {
        moe: false,
        with_gate_exps: false,
        shexp_ff: 0,
        rope_finetuned: None,
        fused_qkv: false,
        with_optionals: true,
    });
    let cfg = config_from_fixture("gh-dense", &dense).expect("granitehybrid dense parses");
    assert!(cfg.granite_hybrid && !cfg.permute_qk_neox && !cfg.qk_norm && cfg.qkv_bias);
    assert!(cfg.rope_freq_factors);
    assert_eq!(cfg.rms_eps, 1e-5);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));
    assert_eq!(
        (cfg.n_layer, cfg.n_head, cfg.n_kv, cfg.head_dim),
        (2, 4, 2, 4)
    );
    assert!(cfg.is_mamba2_layer(0) && cfg.is_recurrent_layer(0));
    assert!(!cfg.is_mamba2_layer(1) && !cfg.is_recurrent_layer(1));
    assert!(!cfg.is_nope_layer(1));
    assert_eq!(cfg.embedding_scale, 12.0);
    assert_eq!(cfg.embed_scale(), 12.0);
    assert_eq!(cfg.residual_scale, 0.22);
    assert_eq!(cfg.attention_scale, 0.125);
    assert_eq!(cfg.logit_scale, 6.0);
    assert_eq!(cfg.mamba2_head_dim(), 8);
    assert_eq!(cfg.mamba2_in_proj_dim(), 2 * 32 + 2 * 2 * 8 + 4);
    assert_eq!(cfg.recurrent_state_elems(0), Some((3 * 64, 32 * 8)));
    assert_eq!(cfg.recurrent_state_elems(1), None);
    assert!(cfg.has_unrewindable_state() && !cfg.can_truncate_to_depth());

    let moe = granite_hybrid_fixture(FixtureOpts {
        moe: true,
        with_gate_exps: false,
        shexp_ff: 12,
        rope_finetuned: Some(false),
        fused_qkv: true,
        with_optionals: false,
    });
    let moe_cfg = config_from_fixture("gh-moe", &moe).expect("granitehybrid moe parses");
    assert!(moe_cfg.is_nope_layer(1));
    assert_eq!(moe_cfg.embed_scale(), 1.0);
    assert_eq!(moe_cfg.shexp_ff, 12);
    assert!(!moe_cfg.shexp_gated);
    let mc = moe_cfg.moe.expect("moe config");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 24));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w && !mc.weight_before);
}

#[test]
fn granite_hybrid_refuses_bad_hparams_and_unexpected_or_missing_tensors() {
    let base = || {
        granite_hybrid_fixture(FixtureOpts {
            moe: false,
            with_gate_exps: false,
            shexp_ff: 0,
            rope_finetuned: Some(true),
            fused_qkv: false,
            with_optionals: false,
        })
    };

    let mut bad_inner = base();
    bad_inner
        .meta
        .retain(|(k, _)| k != "granitehybrid.ssm.inner_size");
    bad_inner
        .meta
        .push(("granitehybrid.ssm.inner_size".into(), Meta::U32(16)));
    let err = refusal(config_from_fixture("gh-bad-inner", &bad_inner));
    assert!(err.contains("ssm.inner_size"), "{err}");

    let mut bad_val = base();
    bad_val
        .meta
        .push(("granitehybrid.attention.value_length".into(), Meta::U32(8)));
    let err = refusal(config_from_fixture("gh-bad-val", &bad_val));
    assert!(err.contains("value_length"), "{err}");

    let mut missing_ssm_norm = base();
    missing_ssm_norm
        .tensors
        .retain(|t| t.name != "blk.0.ssm_norm.weight");
    let err = refusal(config_from_fixture("gh-no-ssm-norm", &missing_ssm_norm));
    assert!(err.contains("blk.0.ssm_norm.weight is missing"), "{err}");

    let mut extra_scale = base();
    extra_scale.tensors.push(TensorSpec::new(
        "blk.0.ssm_in.scale",
        vec![1],
        Fill::Exact(vec![0.5]),
    ));
    let err = refusal(config_from_fixture("gh-ssm-scale", &extra_scale));
    assert!(err.contains("blk.0.ssm_in.scale"), "{err}");
}
