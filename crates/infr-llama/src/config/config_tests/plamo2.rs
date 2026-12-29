//! `config`'s tests of `plamo2.rs` (`plamo2` parsing, Mamba-2 + attention schedule,
//! `ssm.group_count == 0`, bare norm names, fused `ffn_up.weight`, and tensor refusals).

use super::*;

fn plamo2_fixture(tied_output: bool) -> SyntheticModel {
    let mut m = arch_fixture(
        "plamo2",
        &[
            ("block_count", 2),
            ("embedding_length", 16),
            ("attention.head_count", 4),
            ("feed_forward_length", 24),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", 32),
            ("ssm.state_size", 8),
            ("ssm.time_step_rank", 4),
            ("ssm.group_count", 0),
        ],
    );
    m.meta.push((
        "plamo2.attention.head_count_kv".into(),
        Meta::U32Arr(vec![0, 2]),
    ));
    m.meta.push((
        "plamo2.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-5),
    ));

    let mut names = vec!["output_norm.weight".to_string()];
    if !tied_output {
        names.push("output.weight".to_string());
    }
    for l in 0..2 {
        let p = |n: &str| format!("blk.{l}.{n}");
        names.push(p("attn_norm.weight"));
        if l == 0 {
            for n in [
                "ssm_in.weight",
                "ssm_conv1d.weight",
                "ssm_x.weight",
                "ssm_dt.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_d",
                "ssm_out.weight",
                "ssm_dt_norm",
                "ssm_b_norm",
                "ssm_c_norm",
            ] {
                names.push(p(n));
            }
        } else {
            for n in [
                "attn_qkv.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "attn_output.weight",
            ] {
                names.push(p(n));
            }
        }
        for n in [
            "post_attention_norm",
            "ffn_norm.weight",
            "ffn_down.weight",
            "ffn_up.weight",
            "post_ffw_norm",
        ] {
            names.push(p(n));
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
fn plamo2_parses_mamba2_and_attention_schedule() {
    let model = plamo2_fixture(false);
    let cfg = config_from_fixture("plamo2-ok", &model).expect("plamo2 parses");
    assert!(cfg.plamo2 && cfg.qk_norm && cfg.sandwich_norm && !cfg.permute_qk_neox);
    assert_eq!(cfg.rms_eps, 1e-5);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));
    assert_eq!(
        (cfg.n_layer, cfg.n_head, cfg.n_kv, cfg.head_dim),
        (2, 4, 2, 4)
    );
    assert!(cfg.is_mamba2_layer(0) && cfg.is_recurrent_layer(0));
    assert!(!cfg.is_mamba2_layer(1) && !cfg.is_recurrent_layer(1));
    assert_eq!(cfg.ssm_n_group, 0);
    assert_eq!(cfg.q35_conv_channels(), 32);
    assert_eq!(cfg.mamba2_head_dim(), 8);
    assert_eq!(cfg.mamba2_in_proj_dim(), 64);
    assert_eq!(cfg.plamo2_dt_dim(), 64);
    assert_eq!(cfg.recurrent_state_elems(0), Some((3 * 32, 32 * 8)));
    assert_eq!(cfg.recurrent_state_elems(1), None);
    assert!(cfg.has_unrewindable_state() && !cfg.can_truncate_to_depth());

    let tied = plamo2_fixture(true);
    let tied_cfg = config_from_fixture("plamo2-tied", &tied).expect("plamo2 tied output parses");
    assert!(tied_cfg.plamo2);
}

#[test]
fn plamo2_refuses_bad_hparams_and_unexpected_or_missing_tensors() {
    let mut bad_group = plamo2_fixture(false);
    bad_group
        .meta
        .retain(|(k, _)| k != "plamo2.ssm.group_count");
    bad_group
        .meta
        .push(("plamo2.ssm.group_count".into(), Meta::U32(2)));
    let err = refusal(config_from_fixture("plamo2-bad-group", &bad_group));
    assert!(err.contains("ssm.group_count"), "{err}");

    let mut bad_val = plamo2_fixture(false);
    bad_val
        .meta
        .push(("plamo2.attention.value_length".into(), Meta::U32(8)));
    let err = refusal(config_from_fixture("plamo2-bad-val", &bad_val));
    assert!(err.contains("value_length"), "{err}");

    let mut missing_dt_norm = plamo2_fixture(false);
    missing_dt_norm
        .tensors
        .retain(|t| t.name != "blk.0.ssm_dt_norm");
    let err = refusal(config_from_fixture("plamo2-no-dt-norm", &missing_dt_norm));
    assert!(err.contains("blk.0.ssm_dt_norm is missing"), "{err}");

    let mut extra_gate = plamo2_fixture(false);
    extra_gate.tensors.push(TensorSpec::new(
        "blk.0.ffn_gate.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err = refusal(config_from_fixture("plamo2-extra-gate", &extra_gate));
    assert!(err.contains("blk.0.ffn_gate.weight"), "{err}");

    let mut extra_scale = plamo2_fixture(false);
    extra_scale.tensors.push(TensorSpec::new(
        "blk.0.ssm_x.scale",
        vec![1],
        Fill::Exact(vec![0.5]),
    ));
    let err = refusal(config_from_fixture("plamo2-ssm-x-scale", &extra_scale));
    assert!(err.contains("blk.0.ssm_x.scale"), "{err}");
}
