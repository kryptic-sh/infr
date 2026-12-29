//! `config`'s tests of `gemma3n.rs`: Gemma 3n (`gemma3n`) hyperparameter defaults, KV sharing past
//! layer 20, SWA pattern 5, per-layer `feed_forward_length`, fused/split QKV, and metadata/tensor
//! inventory refusals.

use super::*;

#[derive(Clone, Copy)]
struct Gemma3nSpec {
    n_layer: usize,
    fused_qkv: bool,
    tied_output: bool,
}

impl Default for Gemma3nSpec {
    fn default() -> Self {
        Self {
            n_layer: 4,
            fused_qkv: false,
            tied_output: false,
        }
    }
}

fn gemma3n_fixture(spec: Gemma3nSpec) -> SyntheticModel {
    let pairs = [
        ("block_count", spec.n_layer as u32),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("rope.dimension_count", 8),
        ("feed_forward_length", 48),
        ("attention.sliding_window", 16),
    ];
    let mut model = arch_fixture("gemma3n", &pairs);
    model.meta.extend([
        (
            "gemma3n.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-6),
        ),
        ("gemma3n.rope.freq_base".into(), Meta::F32(1e6)),
        ("gemma3n.rope.freq_base_swa".into(), Meta::F32(1e4)),
    ]);

    let qrow = 4 * 8;
    let kvrow = 2 * 8;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
        TensorSpec::new("altup_proj.weight", vec![32, 32, 3], Fill::Rand(0.1)),
        TensorSpec::new("altup_unembd_proj.weight", vec![32, 32, 3], Fill::Rand(0.1)),
        TensorSpec::new(
            "per_layer_token_embd.weight",
            vec![256 * spec.n_layer, 16],
            Fill::Rand(0.1),
        ),
        TensorSpec::new(
            "per_layer_model_proj.weight",
            vec![32, 256 * spec.n_layer],
            Fill::Rand(0.1),
        ),
        TensorSpec::new("per_layer_proj_norm.weight", vec![256], Fill::Gain),
    ];
    if !spec.tied_output {
        tensors.push(TensorSpec::new(
            "output.weight",
            vec![32, 16],
            Fill::Rand(0.1),
        ));
    }
    for l in 0..spec.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("attn_output.weight", vec![qrow, 32], Fill::Rand(0.1)),
            ("attn_q_norm.weight", vec![8], Fill::Gain),
            ("attn_k_norm.weight", vec![8], Fill::Gain),
            ("post_attention_norm.weight", vec![32], Fill::Gain),
            ("ffn_norm.weight", vec![32], Fill::Gain),
            ("ffn_gate.weight", vec![32, 48], Fill::Rand(0.1)),
            ("ffn_up.weight", vec![32, 48], Fill::Rand(0.1)),
            ("ffn_down.weight", vec![48, 32], Fill::Rand(0.1)),
            ("post_ffw_norm.weight", vec![32], Fill::Gain),
            ("inp_gate.weight", vec![32, 256], Fill::Rand(0.1)),
            ("proj.weight", vec![256, 32], Fill::Rand(0.1)),
            ("post_norm.weight", vec![32], Fill::Gain),
            ("altup_correct_coef.weight", vec![4, 4], Fill::Rand(0.1)),
            ("altup_correct_scale.weight", vec![32], Fill::Gain),
            ("altup_predict_coef.weight", vec![4, 16], Fill::Rand(0.1)),
            ("altup_router.weight", vec![32, 4], Fill::Rand(0.1)),
            ("altup_router_norm.weight", vec![32], Fill::Gain),
            ("laurel_l.weight", vec![32, 64], Fill::Rand(0.1)),
            ("laurel_r.weight", vec![64, 32], Fill::Rand(0.1)),
            ("laurel_post_norm.weight", vec![32], Fill::Gain),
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
    }
    model.tensors = tensors;
    model
}

#[test]
fn gemma3n_parses_defaults_swa_pattern_5_and_kv_sharing_past_layer_20() {
    let cfg = config_from_fixture("gemma3n-default", &gemma3n_fixture(Gemma3nSpec::default()))
        .expect("default gemma3n parses");
    assert!(cfg.gemma3n && cfg.gemma && cfg.qk_norm && !cfg.permute_qk_neox);
    assert!(cfg.sandwich_norm && !cfg.gemma4);
    assert_eq!(cfg.hc_mult, 4);
    assert_eq!(cfg.laurel_rank, 64);
    assert_eq!(cfg.n_embd_per_layer, 256);
    assert_eq!(cfg.n_layer_kv_from_start, 20);
    assert_eq!(cfg.n_layer_sparsity, 10);
    assert_eq!(cfg.swa_pattern, 5);
    assert_eq!(cfg.final_softcap, 30.0);

    let cfg_deep = config_from_fixture(
        "gemma3n-25l",
        &gemma3n_fixture(Gemma3nSpec {
            n_layer: 25,
            fused_qkv: true,
            tied_output: true,
        }),
    )
    .expect("25-layer gemma3n parses");
    assert!(!cfg_deep.qkv_bias);
    for l in 0..20 {
        assert!(cfg_deep.has_own_kv(l));
        assert_eq!(cfg_deep.kv_src_layer(l), l);
    }
    for l in 20..25 {
        assert!(!cfg_deep.has_own_kv(l));
        let want_src = if (l + 1).is_multiple_of(5) { 19 } else { 18 };
        assert_eq!(cfg_deep.kv_src_layer(l), want_src);
        assert_eq!(cfg_deep.is_swa_layer(l), !(l + 1).is_multiple_of(5));
    }
}

#[test]
fn gemma3n_refuses_bad_metadata_and_unexpected_or_missing_tensors() {
    let mut bad_val = gemma3n_fixture(Gemma3nSpec::default());
    for (k, v) in &mut bad_val.meta {
        if k == "gemma3n.attention.value_length" {
            *v = Meta::U32(16);
        }
    }
    let err = refusal(config_from_fixture("gemma3n-bad-val", &bad_val));
    assert!(err.contains("attention.value_length"), "{err}");

    let mut bad_softcap = gemma3n_fixture(Gemma3nSpec::default());
    bad_softcap
        .meta
        .push(("gemma3n.final_logit_softcapping".into(), Meta::F32(50.0)));
    let err = refusal(config_from_fixture("gemma3n-bad-softcap", &bad_softcap));
    assert!(err.contains("final_logit_softcapping"), "{err}");

    let mut bad_ple = gemma3n_fixture(Gemma3nSpec::default());
    bad_ple.meta.push((
        "gemma3n.embedding_length_per_layer_input".into(),
        Meta::U32(128),
    ));
    let err = refusal(config_from_fixture("gemma3n-bad-ple", &bad_ple));
    assert!(err.contains("embedding_length_per_layer_input"), "{err}");

    let mut missing_laurel = gemma3n_fixture(Gemma3nSpec::default());
    missing_laurel
        .tensors
        .retain(|t| t.name != "blk.1.laurel_l.weight");
    let err = refusal(config_from_fixture(
        "gemma3n-missing-laurel",
        &missing_laurel,
    ));
    assert!(err.contains("blk.1.laurel_l.weight"), "{err}");

    let mut extra_tensor = gemma3n_fixture(Gemma3nSpec::default());
    extra_tensor
        .tensors
        .push(TensorSpec::new("rope_freqs.weight", vec![4], Fill::Gain));
    let err = refusal(config_from_fixture("gemma3n-extra-rope", &extra_tensor));
    assert!(err.contains("rope_freqs.weight"), "{err}");
}
