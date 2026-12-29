//! `config`'s tests of `hunyuan.rs` and `hunyuan-dense` / `hunyuan-moe` parsing and refusals.

use super::*;

const HUNYUAN_DENSE_KEYS: &[(&str, u32)] = &[
    ("block_count", 2),
    ("embedding_length", 64),
    ("feed_forward_length", 96),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("rope.dimension_count", 16),
];

const HUNYUAN_MOE_KEYS: &[(&str, u32)] = &[
    ("block_count", 2),
    ("embedding_length", 64),
    ("feed_forward_length", 32),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("rope.dimension_count", 16),
    ("expert_count", 4),
    ("expert_used_count", 2),
    ("expert_feed_forward_length", 32),
    ("expert_shared_feed_forward_length", 48),
];

fn hunyuan_dense_tensor_names(with_output: bool) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into()];
    if with_output {
        names.push("output.weight".into());
    }
    for l in 0..2 {
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            names.push(format!("blk.{l}.{n}"));
        }
    }
    names
}

fn hunyuan_moe_tensor_names(with_output: bool) -> Vec<String> {
    let mut names = vec!["output_norm.weight".into()];
    if with_output {
        names.push("output.weight".into());
    }
    for l in 0..2 {
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate_inp.weight",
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
    names
}

fn hunyuan_fixture(
    arch: &str,
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    names: &[String],
) -> SyntheticModel {
    let mut m = arch_fixture(arch, keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            format!("{arch}.attention.layer_norm_rms_epsilon"),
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
fn hunyuan_dense_parses_post_rope_qk_norm_alpha_and_tied_output() {
    let names = hunyuan_dense_tensor_names(false);
    let mut m = hunyuan_fixture("hunyuan-dense", HUNYUAN_DENSE_KEYS, Some(1e-5), &names);
    m.meta
        .push(("hunyuan-dense.rope.scaling.alpha".into(), Meta::F32(50.0)));
    let cfg = config_from_fixture("hy-dense-parse", &m).expect("hunyuan-dense fixture parses");
    assert!(
        cfg.hunyuan_dense
            && !cfg.hunyuan_moe
            && cfg.post_rope_qk_norm
            && cfg.qk_norm
            && cfg.permute_qk_neox
            && !cfg.full_proj_qk_norm
    );
    assert_eq!((cfg.head_dim, cfg.rope_dim), (16, 16));
    assert_eq!((cfg.n_head, cfg.n_kv, cfg.n_ff), (4, 2, 96));
    assert!(cfg.moe.is_none());
    let want_theta = 10_000.0f32 * 50.0f32.powf(16.0 / 14.0);
    assert!(
        (cfg.rope_theta - want_theta).abs() < 1e-1,
        "{}",
        cfg.rope_theta
    );

    // HunYuanVL-style `expert_count = 1` on `hunyuan-dense` is ignored cleanly as dense.
    let mut m_e1 = hunyuan_fixture("hunyuan-dense", HUNYUAN_DENSE_KEYS, Some(1e-5), &names);
    m_e1.meta
        .push(("hunyuan-dense.expert_count".into(), Meta::U32(1)));
    let cfg_e1 = config_from_fixture("hy-dense-exp1", &m_e1).expect("expert_count=1 allowed");
    assert!(cfg_e1.moe.is_none());
}

#[test]
fn hunyuan_moe_parses_post_rope_qk_norm_and_ungated_shared_expert() {
    let names = hunyuan_moe_tensor_names(true);
    let cfg = config_from_fixture(
        "hy-moe-parse",
        &hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, Some(1e-5), &names),
    )
    .expect("hunyuan-moe fixture parses");
    assert!(
        cfg.hunyuan_moe
            && !cfg.hunyuan_dense
            && cfg.post_rope_qk_norm
            && cfg.qk_norm
            && cfg.permute_qk_neox
            && !cfg.shexp_gated
    );
    assert_eq!(cfg.shexp_ff, 48);
    let mc = cfg.moe.expect("hunyuan-moe is MoE");
    assert_eq!((mc.n_expert, mc.n_used, mc.n_ff_exp), (4, 2, 32));
    assert_eq!(mc.gating, infr_core::graph::MoeGating::Softmax);
    assert!(mc.norm_w && !mc.weight_before);
    assert_eq!(mc.scale, 1.0);

    // Absent `expert_shared_feed_forward_length` falls back to `n_ff`.
    let keys_no_sh: Vec<(&str, u32)> = HUNYUAN_MOE_KEYS
        .iter()
        .copied()
        .filter(|(k, _)| *k != "expert_shared_feed_forward_length")
        .collect();
    let cfg_fb = config_from_fixture(
        "hy-moe-sh-fallback",
        &hunyuan_fixture("hunyuan-moe", &keys_no_sh, Some(1e-5), &names),
    )
    .expect("fallback shared width parses");
    assert_eq!(cfg_fb.shexp_ff, 32);
}

#[test]
fn hunyuan_refuses_invalid_keys_variants_and_tensors() {
    let dense_names = hunyuan_dense_tensor_names(true);
    let moe_names = hunyuan_moe_tensor_names(true);

    // Missing rms_epsilon on both.
    let err = refusal(config_from_fixture(
        "hy-dense-no-eps",
        &hunyuan_fixture("hunyuan-dense", HUNYUAN_DENSE_KEYS, None, &dense_names),
    ));
    assert!(err.contains("layer_norm_rms_epsilon missing"), "{err}");

    let err = refusal(config_from_fixture(
        "hy-moe-no-eps",
        &hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, None, &moe_names),
    ));
    assert!(err.contains("layer_norm_rms_epsilon missing"), "{err}");

    // Partial RoPE (`rope.dimension_count != head_dim`) refused.
    let bad_rope: Vec<(&str, u32)> = HUNYUAN_DENSE_KEYS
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
        "hy-dense-partial-rope",
        &hunyuan_fixture("hunyuan-dense", &bad_rope, Some(1e-5), &dense_names),
    ));
    assert!(err.contains("rope.dimension_count"), "{err}");

    // Mismatched `attention.value_length` refused.
    let bad_val: Vec<(&str, u32)> = HUNYUAN_DENSE_KEYS
        .iter()
        .copied()
        .map(|(k, v)| {
            if k == "attention.value_length" {
                (k, 32)
            } else {
                (k, v)
            }
        })
        .collect();
    let err = refusal(config_from_fixture(
        "hy-dense-bad-val",
        &hunyuan_fixture("hunyuan-dense", &bad_val, Some(1e-5), &dense_names),
    ));
    assert!(err.contains("attention.value_length = 32"), "{err}");

    // Non-causal refused.
    let mut non_causal = hunyuan_fixture(
        "hunyuan-dense",
        HUNYUAN_DENSE_KEYS,
        Some(1e-5),
        &dense_names,
    );
    non_causal
        .meta
        .push(("hunyuan-dense.attention.causal".into(), Meta::Bool(false)));
    let err = refusal(config_from_fixture("hy-dense-noncausal", &non_causal));
    assert!(err.contains("attention.causal = false"), "{err}");

    // MoE expert_count > 1 on hunyuan-dense refused.
    let mut dense_moe = hunyuan_fixture(
        "hunyuan-dense",
        HUNYUAN_DENSE_KEYS,
        Some(1e-5),
        &dense_names,
    );
    dense_moe
        .meta
        .push(("hunyuan-dense.expert_count".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("hy-dense-exp4", &dense_moe));
    assert!(err.contains("dense-only"), "{err}");

    // MoE expert_feed_forward_length != feed_forward_length, group routing, non-softmax gating.
    let bad_eff: Vec<(&str, u32)> = HUNYUAN_MOE_KEYS
        .iter()
        .copied()
        .map(|(k, v)| {
            if k == "expert_feed_forward_length" {
                (k, 16)
            } else {
                (k, v)
            }
        })
        .collect();
    let err = refusal(config_from_fixture(
        "hy-moe-eff-mismatch",
        &hunyuan_fixture("hunyuan-moe", &bad_eff, Some(1e-5), &moe_names),
    ));
    assert!(err.contains("expert_feed_forward_length"), "{err}");

    let mut grouped = hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, Some(1e-5), &moe_names);
    grouped
        .meta
        .push(("hunyuan-moe.expert_group_count".into(), Meta::U32(2)));
    let err = refusal(config_from_fixture("hy-moe-groups", &grouped));
    assert!(err.contains("expert_group_count = 2"), "{err}");

    let mut bad_gf = hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, Some(1e-5), &moe_names);
    bad_gf
        .meta
        .push(("hunyuan-moe.expert_gating_func".into(), Meta::U32(2)));
    let err = refusal(config_from_fixture("hy-moe-gf", &bad_gf));
    assert!(err.contains("expert_gating_func = 2"), "{err}");

    // Missing required tensor and unexpected extra tensor.
    let trimmed: Vec<String> = moe_names
        .iter()
        .filter(|n| n.as_str() != "blk.0.ffn_gate_shexp.weight")
        .cloned()
        .collect();
    let err = refusal(config_from_fixture(
        "hy-moe-missing-shexp",
        &hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, Some(1e-5), &trimmed),
    ));
    assert!(
        err.contains("blk.0.ffn_gate_shexp.weight is missing"),
        "{err}"
    );

    let mut extra = hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, Some(1e-5), &moe_names);
    extra.tensors.push(TensorSpec::new(
        "blk.0.ffn_gate_up_exps.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err = refusal(config_from_fixture("hy-moe-extra", &extra));
    assert!(
        err.contains("blk.0.ffn_gate_up_exps.weight is not a tensor"),
        "{err}"
    );

    // Unapplied `.scale` on `ffn_down_exps` is ignored on `hunyuan-moe`, while `.scale` on
    // `ffn_gate_shexp` is refused.
    let mut with_exps_scale =
        hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, Some(1e-5), &moe_names);
    with_exps_scale.tensors.push(TensorSpec::new(
        "blk.0.ffn_down_exps.scale",
        vec![1],
        Fill::Exact(vec![0.5]),
    ));
    config_from_fixture("hy-moe-exps-scale", &with_exps_scale)
        .expect("ffn_down_exps.scale is ignored by hunyuan-moe.cpp");

    let mut with_sh_scale =
        hunyuan_fixture("hunyuan-moe", HUNYUAN_MOE_KEYS, Some(1e-5), &moe_names);
    with_sh_scale.tensors.push(TensorSpec::new(
        "blk.0.ffn_gate_shexp.scale",
        vec![1],
        Fill::Exact(vec![0.5]),
    ));
    let err = refusal(config_from_fixture("hy-moe-sh-scale", &with_sh_scale));
    assert!(err.contains("blk.0.ffn_gate_shexp.scale"), "{err}");
}

#[test]
fn hunyuan_vl_parses_optional_mrope_sections_alpha_and_fused_qkv() {
    let names = hunyuan_dense_tensor_names(false);
    let mut m = hunyuan_fixture("hunyuan_vl", HUNYUAN_DENSE_KEYS, Some(1e-5), &names);
    m.meta
        .push(("hunyuan_vl.rope.scaling.alpha".into(), Meta::F32(50.0)));
    m.meta
        .push(("hunyuan_vl.expert_count".into(), Meta::U32(1)));
    let cfg = config_from_fixture("hy-vl-plain", &m).expect("hunyuan_vl plain NEOX parses");
    assert!(
        cfg.hunyuan_vl
            && !cfg.hunyuan_dense
            && !cfg.hunyuan_moe
            && cfg.post_rope_qk_norm
            && cfg.qk_norm
            && cfg.permute_qk_neox
    );
    assert_eq!(cfg.rope_sections, [0, 0, 0, 0]);
    let want_theta = 10_000.0f32 * 50.0f32.powf(16.0 / 14.0);
    assert!((cfg.rope_theta - want_theta).abs() < 1e-1);

    // Valid M-RoPE sections (`s3 == 0`) parse cleanly.
    let mut m_mrope = hunyuan_fixture("hunyuan_vl", HUNYUAN_DENSE_KEYS, Some(1e-5), &names);
    m_mrope.meta.push((
        "hunyuan_vl.rope.dimension_sections".into(),
        Meta::U32Arr(vec![2, 2, 4, 0]),
    ));
    let cfg_m = config_from_fixture("hy-vl-mrope", &m_mrope).expect("hunyuan_vl M-RoPE parses");
    assert_eq!(cfg_m.rope_sections, [2, 2, 4, 0]);

    // M-RoPE sections assigning pairs to stream 4 (`s3 > 0`) are refused.
    let mut m_s3 = hunyuan_fixture("hunyuan_vl", HUNYUAN_DENSE_KEYS, Some(1e-5), &names);
    m_s3.meta.push((
        "hunyuan_vl.rope.dimension_sections".into(),
        Meta::U32Arr(vec![2, 2, 2, 2]),
    ));
    let err = refusal(config_from_fixture("hy-vl-s3", &m_s3));
    assert!(err.contains("fourth M-RoPE stream"), "{err}");

    // M-RoPE sections exceeding head_dim are refused.
    let mut m_wide = hunyuan_fixture("hunyuan_vl", HUNYUAN_DENSE_KEYS, Some(1e-5), &names);
    m_wide.meta.push((
        "hunyuan_vl.rope.dimension_sections".into(),
        Meta::U32Arr(vec![8, 8, 8, 0]),
    ));
    let err = refusal(config_from_fixture("hy-vl-wide", &m_wide));
    assert!(err.contains("exceeding head_dim"), "{err}");

    // Fused `attn_qkv.weight` is accepted on `hunyuan_vl`, and `expert_count > 1` is refused.
    let mut fused_names = vec!["output_norm.weight".into()];
    for l in 0..2 {
        for n in [
            "attn_norm.weight",
            "attn_qkv.weight",
            "attn_output.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "ffn_norm.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            fused_names.push(format!("blk.{l}.{n}"));
        }
    }
    let m_fused = hunyuan_fixture("hunyuan_vl", HUNYUAN_DENSE_KEYS, Some(1e-5), &fused_names);
    config_from_fixture("hy-vl-fused-qkv", &m_fused).expect("hunyuan_vl fused QKV parses");

    let mut m_moe = m_fused;
    m_moe
        .meta
        .push(("hunyuan_vl.expert_count".into(), Meta::U32(4)));
    let err = refusal(config_from_fixture("hy-vl-moe", &m_moe));
    assert!(err.contains("dense-only"), "{err}");
}
