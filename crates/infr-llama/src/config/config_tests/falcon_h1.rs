//! `config`'s tests of `falcon_h1.rs` (`falcon-h1` parsing, optional tensors, and refusals).

use super::*;

fn falcon_h1_fixture(with_optionals: bool, fused_qkv: bool) -> SyntheticModel {
    let mut m = arch_fixture(
        "falcon-h1",
        &[
            ("block_count", 2),
            ("embedding_length", 16),
            ("attention.head_count", 4),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 4),
            ("attention.value_length", 4),
            ("feed_forward_length", 24),
            ("ssm.conv_kernel", 4),
            ("ssm.inner_size", 32),
            ("ssm.state_size", 8),
            ("ssm.time_step_rank", 4),
            ("ssm.group_count", 2),
        ],
    );
    m.meta.push((
        "falcon-h1.attention.layer_norm_rms_epsilon".into(),
        Meta::F32(1e-5),
    ));

    let mut names = vec!["output_norm.weight".to_string()];
    if with_optionals {
        names.push("output.weight".to_string());
        names.push("rope_freqs.weight".to_string());
    }
    for l in 0..2 {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "ffn_norm",
            "ssm_in.weight",
            "ssm_conv1d.weight",
            "ssm_dt.bias",
            "ssm_a",
            "ssm_d",
            "ssm_out.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_down.weight",
        ] {
            names.push(p(n));
        }
        if fused_qkv {
            names.push(p("attn_qkv.weight"));
        } else {
            names.push(p("attn_q.weight"));
            names.push(p("attn_k.weight"));
            names.push(p("attn_v.weight"));
        }
        if with_optionals {
            for n in [
                "ssm_conv1d.bias",
                "ssm_norm.weight",
                "attn_q.bias",
                "attn_k.bias",
                "attn_v.bias",
                "attn_output.bias",
                "ffn_gate.bias",
                "ffn_up.bias",
                "ffn_down.bias",
            ] {
                names.push(p(n));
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
fn falcon_h1_parses_parallel_mamba2_and_attention_and_optional_tensors() {
    let full = falcon_h1_fixture(true, false);
    let cfg = config_from_fixture("fh1-full", &full).expect("falcon-h1 full parses");
    assert!(cfg.falcon_h1);
    assert!(cfg.permute_qk_neox && !cfg.qk_norm && cfg.qkv_bias);
    assert_eq!(cfg.rms_eps, 1e-5);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));
    assert_eq!(
        (cfg.n_layer, cfg.n_head, cfg.n_kv, cfg.head_dim),
        (2, 4, 2, 4)
    );
    assert!(cfg.is_mamba2_layer(0) && !cfg.is_recurrent_layer(0));
    assert_eq!(cfg.mamba2_head_dim(), 8);
    assert_eq!(cfg.mamba2_in_proj_dim(), 2 * 32 + 2 * 2 * 8 + 4);
    assert_eq!(cfg.recurrent_state_elems(0), None);
    assert!(cfg.has_unrewindable_state() && !cfg.can_truncate_to_depth());

    let minimal = falcon_h1_fixture(false, true);
    let min_cfg = config_from_fixture("fh1-minimal-fused", &minimal).expect("minimal fused parses");
    assert!(min_cfg.falcon_h1 && !min_cfg.qkv_bias);
}

#[test]
fn falcon_h1_refuses_bad_hparams_and_unexpected_or_missing_tensors() {
    let mut no_eps = falcon_h1_fixture(false, false);
    no_eps
        .meta
        .retain(|(k, _)| k != "falcon-h1.attention.layer_norm_rms_epsilon");
    let err = refusal(config_from_fixture("fh1-no-eps", &no_eps));
    assert!(err.contains("layer_norm_rms_epsilon"), "{err}");

    let mut bad_conv = falcon_h1_fixture(false, false);
    bad_conv
        .meta
        .retain(|(k, _)| k != "falcon-h1.ssm.conv_kernel");
    bad_conv
        .meta
        .push(("falcon-h1.ssm.conv_kernel".into(), Meta::U32(1)));
    let err = refusal(config_from_fixture("fh1-bad-conv", &bad_conv));
    assert!(err.contains("ssm.conv_kernel"), "{err}");

    let mut bad_v = falcon_h1_fixture(false, false);
    bad_v
        .meta
        .retain(|(k, _)| k != "falcon-h1.attention.value_length");
    bad_v
        .meta
        .push(("falcon-h1.attention.value_length".into(), Meta::U32(8)));
    let err = refusal(config_from_fixture("fh1-bad-v", &bad_v));
    assert!(err.contains("value_length"), "{err}");

    let mut wrong_ffn_norm = falcon_h1_fixture(false, false);
    for t in &mut wrong_ffn_norm.tensors {
        if t.name == "blk.0.ffn_norm" {
            t.name = "blk.0.ffn_norm.weight".into();
        }
    }
    let err = refusal(config_from_fixture("fh1-ffn-norm-suffix", &wrong_ffn_norm));
    assert!(err.contains("blk.0.ffn_norm is missing"), "{err}");

    let mut qkv_bias = falcon_h1_fixture(false, true);
    qkv_bias.tensors.push(TensorSpec::new(
        "blk.0.attn_qkv.bias",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err = refusal(config_from_fixture("fh1-qkv-bias", &qkv_bias));
    assert!(err.contains("attn_qkv.bias"), "{err}");

    let mut mixed_qkv = falcon_h1_fixture(false, true);
    mixed_qkv.tensors.push(TensorSpec::new(
        "blk.0.attn_q.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err = refusal(config_from_fixture("fh1-mixed-qkv", &mixed_qkv));
    assert!(err.contains("attn_qkv.weight"), "{err}");

    let mut extra_scale = falcon_h1_fixture(false, false);
    extra_scale.tensors.push(TensorSpec::new(
        "blk.0.ssm_in.scale",
        vec![1],
        Fill::Exact(vec![0.5]),
    ));
    let err = refusal(config_from_fixture("fh1-ssm-scale", &extra_scale));
    assert!(err.contains("blk.0.ssm_in.scale"), "{err}");
}
