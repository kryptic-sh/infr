//! `config`'s tests of `seed_oss.rs` and `seed_oss` parsing/refusals.

use super::*;

const SEED_OSS_KEYS: &[(&str, u32)] = &[
    ("block_count", 2),
    ("embedding_length", 48),
    ("attention.head_count", 4),
    ("attention.head_count_kv", 2),
    ("attention.key_length", 16),
    ("attention.value_length", 16),
    ("feed_forward_length", 64),
];

fn seed_oss_fixture(
    keys: &[(&str, u32)],
    rms_eps: Option<f32>,
    extra_tensors: &[&str],
) -> SyntheticModel {
    let mut m = arch_fixture("seed_oss", keys);
    if let Some(eps) = rms_eps {
        m.meta.push((
            "seed_oss.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(eps),
        ));
    }
    m.tensors.extend(
        extra_tensors
            .iter()
            .map(|&n| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]))),
    );
    m
}

#[test]
fn seed_oss_parses_required_keys_neox_permute_and_optional_qkv_biases() {
    let cfg = config_from_fixture(
        "seed-oss-parse",
        &seed_oss_fixture(SEED_OSS_KEYS, Some(1e-6), &[]),
    )
    .expect("seed_oss fixture must parse");
    assert!(cfg.seed_oss && cfg.permute_qk_neox && !cfg.qk_norm && !cfg.sandwich_norm);
    assert_eq!((cfg.n_layer, cfg.n_embd, cfg.n_ff), (2, 48, 64));
    assert_eq!(
        (cfg.n_head, cfg.n_kv, cfg.head_dim, cfg.rope_dim),
        (4, 2, 16, 16)
    );
    assert_eq!(cfg.rms_eps, 1e-6);
    assert_eq!(cfg.ffn_act, Some(Activation::Silu));
    assert!(cfg.moe.is_none() && !cfg.qkv_bias && !cfg.attn_output_bias);

    let biases: Vec<String> = (0..2)
        .flat_map(|l| ["q", "k", "v"].map(|p| format!("blk.{l}.attn_{p}.bias")))
        .collect();
    let bias_refs: Vec<&str> = biases.iter().map(String::as_str).collect();
    let biased = config_from_fixture(
        "seed-oss-bias",
        &seed_oss_fixture(SEED_OSS_KEYS, Some(1e-6), &bias_refs),
    )
    .expect("seed_oss with full QKV biases parses");
    assert!(biased.qkv_bias);

    let partial = refusal(config_from_fixture(
        "seed-oss-partial-bias",
        &seed_oss_fixture(SEED_OSS_KEYS, Some(1e-6), &bias_refs[..5]),
    ));
    assert!(
        partial.starts_with("blk.1.attn_v.bias is missing"),
        "{partial}"
    );
}

#[test]
fn seed_oss_refuses_invalid_hparams_and_unapplied_weight_scales() {
    let missing_eps = refusal(config_from_fixture(
        "seed-oss-no-eps",
        &seed_oss_fixture(SEED_OSS_KEYS, None, &[]),
    ));
    assert!(
        missing_eps.contains("seed_oss.attention.layer_norm_rms_epsilon missing"),
        "{missing_eps}"
    );

    let mut non_causal = seed_oss_fixture(SEED_OSS_KEYS, Some(1e-6), &[]);
    non_causal
        .meta
        .push(("seed_oss.attention.causal".into(), Meta::Bool(false)));
    let err = refusal(config_from_fixture("seed-oss-non-causal", &non_causal));
    assert!(err.contains("seed_oss.attention.causal = false"), "{err}");

    let bad_val: Vec<(&str, u32)> = SEED_OSS_KEYS
        .iter()
        .copied()
        .map(|(k, v)| {
            if k == "attention.value_length" {
                (k, 8)
            } else {
                (k, v)
            }
        })
        .collect();
    let err = refusal(config_from_fixture(
        "seed-oss-val-len",
        &seed_oss_fixture(&bad_val, Some(1e-6), &[]),
    ));
    assert!(err.contains("attention.value_length"), "{err}");

    let mut partial_rope = SEED_OSS_KEYS.to_vec();
    partial_rope.push(("rope.dimension_count", 8));
    let err = refusal(config_from_fixture(
        "seed-oss-partial-rope",
        &seed_oss_fixture(&partial_rope, Some(1e-6), &[]),
    ));
    assert!(err.contains("rope.dimension_count"), "{err}");

    let mut moe = SEED_OSS_KEYS.to_vec();
    moe.push(("expert_count", 8));
    let err = refusal(config_from_fixture(
        "seed-oss-moe",
        &seed_oss_fixture(&moe, Some(1e-6), &[]),
    ));
    assert!(err.contains("seed_oss.expert_count"), "{err}");

    for scale in [
        "blk.0.attn_q.scale",
        "blk.0.attn_output.scale",
        "blk.0.ffn_up.scale",
        "output.scale",
    ] {
        let err = refusal(config_from_fixture(
            "seed-oss-scale",
            &seed_oss_fixture(SEED_OSS_KEYS, Some(1e-6), &[scale]),
        ));
        assert!(err.starts_with(scale), "{scale}: {err}");
    }
    config_from_fixture(
        "seed-oss-input-scale",
        &seed_oss_fixture(SEED_OSS_KEYS, Some(1e-6), &["blk.0.attn_q.input_scale"]),
    )
    .expect("unread input_scale is accepted");
}
