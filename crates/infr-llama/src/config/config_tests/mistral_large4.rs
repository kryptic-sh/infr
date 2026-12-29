//! `config`'s tests of `mistral_large4.rs` and `mistral-large4` parsing/refusals.

use super::*;

struct MistralLarge4Spec<'a> {
    n_layer: usize,
    dense_lead: usize,
    rope_pattern: Option<Meta>,
    kv_source_map: Option<Meta>,
    indexer_types: Option<Meta>,
    omit_kv_layers: &'a [usize],
    shared_ix_layers: &'a [usize],
    include_shared_ix_tensors: bool,
    expert_gating_func: Option<u32>,
    expert_shared_count: Option<u32>,
    layer_norm_eps: Option<f32>,
    final_softcap: Option<f32>,
    q_lora_rank: Option<u32>,
    yarn_log_mul: Option<f32>,
    indexer_key_length: usize,
    rope_dim: usize,
}

impl Default for MistralLarge4Spec<'_> {
    fn default() -> Self {
        Self {
            n_layer: 4,
            dense_lead: 1,
            rope_pattern: None,
            kv_source_map: None,
            indexer_types: None,
            omit_kv_layers: &[],
            shared_ix_layers: &[],
            include_shared_ix_tensors: false,
            expert_gating_func: Some(2),
            expert_shared_count: Some(1),
            layer_norm_eps: Some(1.0e-5),
            final_softcap: None,
            q_lora_rank: None,
            yarn_log_mul: None,
            indexer_key_length: 16,
            rope_dim: 8,
        }
    }
}

fn mistral_large4_fixture(spec: MistralLarge4Spec<'_>) -> SyntheticModel {
    let k = |key: &str| format!("mistral-large4.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("mistral-large4".to_string()),
        ),
        u("block_count", spec.n_layer),
        u("context_length", 131_072),
        u("embedding_length", 32),
        u("feed_forward_length", 48),
        u("attention.head_count", 4),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        u("attention.kv_lora_rank", 16),
        u("attention.key_length_mla", 16),
        u("attention.value_length_mla", 16),
        u("rope.dimension_count", spec.rope_dim),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        u("leading_dense_block_count", spec.dense_lead),
        u("expert_count", 6),
        u("expert_used_count", 2),
        u("expert_feed_forward_length", 24),
        (k("expert_weights_norm"), Meta::Bool(true)),
        (k("expert_weights_scale"), Meta::F32(2.5)),
        u("attention.indexer.head_count", 2),
        u("attention.indexer.key_length", spec.indexer_key_length),
        u("attention.indexer.top_k", 3),
    ];
    if let Some(eps) = spec.layer_norm_eps {
        meta.push((k("attention.layer_norm_epsilon"), Meta::F32(eps)));
    }
    if let Some(sc) = spec.expert_shared_count {
        meta.push((k("expert_shared_count"), Meta::U32(sc)));
    }
    if let Some(gf) = spec.expert_gating_func {
        meta.push((k("expert_gating_func"), Meta::U32(gf)));
    }
    if let Some(ql) = spec.q_lora_rank {
        meta.push((k("attention.q_lora_rank"), Meta::U32(ql)));
    }
    if let Some(rp) = spec.rope_pattern {
        meta.push((k("attention.rope_pattern"), rp));
    }
    if let Some(km) = spec.kv_source_map {
        meta.push((k("attention.kv_source_map"), km));
    }
    if let Some(it) = spec.indexer_types {
        meta.push((k("attention.indexer.types"), it));
    }
    if let Some(sc) = spec.final_softcap {
        meta.push((k("final_logit_softcapping"), Meta::F32(sc)));
    }
    if let Some(ylm) = spec.yarn_log_mul {
        meta.push((k("rope.scaling.type"), Meta::Str("yarn".to_string())));
        meta.push((k("rope.scaling.factor"), Meta::F32(40.0)));
        meta.push((k("rope.scaling.original_context_length"), Meta::U32(128)));
        meta.push((k("rope.scaling.yarn_log_multiplier"), Meta::F32(ylm)));
    }

    let z = |n: &str| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]));
    let mut tensors = vec![
        dummy_embd(),
        z("output_norm.weight"),
        z("output.weight"),
        TensorSpec::new(
            "rope_freqs.weight",
            vec![spec.rope_dim / 2],
            Fill::Exact(vec![1.0; spec.rope_dim / 2]),
        ),
    ];
    for l in 0..spec.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "attn_ssmax.weight",
            "attn_ssmax.bias",
            "ffn_norm.weight",
        ] {
            tensors.push(z(&p(n)));
        }
        if !spec.omit_kv_layers.contains(&l) {
            tensors.push(z(&p("attn_kv_a_mqa.weight")));
            tensors.push(z(&p("attn_kv_a_norm.weight")));
        }
        if !spec.shared_ix_layers.contains(&l) || spec.include_shared_ix_tensors {
            for n in [
                "indexer.q_norm.weight",
                "indexer.q_norm.bias",
                "indexer.attn_q_b.weight",
                "indexer.attn_k.weight",
                "indexer.k_norm.weight",
                "indexer.k_norm.bias",
                "indexer.proj.weight",
                "indexer.ssmax.weight",
                "indexer.ssmax.bias",
            ] {
                tensors.push(z(&p(n)));
            }
        }
        if l < spec.dense_lead {
            for n in ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"] {
                tensors.push(z(&p(n)));
            }
        } else {
            for n in [
                "ffn_gate_inp.weight",
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                tensors.push(z(&p(n)));
            }
        }
    }
    SyntheticModel { meta, tensors }
}

fn without_meta(mut m: SyntheticModel, key: &str) -> SyntheticModel {
    m.meta.retain(|(k, _)| k != key);
    m
}

fn without_tensor(mut m: SyntheticModel, name: &str) -> SyntheticModel {
    m.tensors.retain(|t| t.name != name);
    m
}

#[test]
fn mistral_large4_parses_defaults_patterns_kv_map_and_raw_yarn_multiplier() {
    let defaults = config_from_fixture(
        "mistral-large4-defaults",
        &mistral_large4_fixture(MistralLarge4Spec::default()),
    )
    .expect("default mistral-large4 fixture must parse");
    assert!(
        defaults.mistral_large4 && defaults.deepseek2 && !defaults.deepseek32 && !defaults.glm_dsa
    );
    assert!(defaults.is_lite && !defaults.optional_router_bias && !defaults.shexp_gated);
    assert!(defaults.rope_freq_factors && defaults.fused_exps_layers.is_empty());
    assert_eq!(defaults.norm_eps, 1.0e-5);
    assert_eq!(defaults.rms_eps, 1.0e-5);
    assert_eq!(defaults.final_softcap, 0.0);
    assert_eq!(defaults.rope_pattern, vec![true, true, true, true]);
    assert_eq!(defaults.kv_source_map, vec![0, 1, 2, 3]);
    assert_eq!(defaults.indexer_types, vec![true, true, true, true]);
    assert!((0..4).all(|l| defaults.has_own_kv(l) && !defaults.is_nope_layer(l)));
    assert!(!defaults.has_shared_indexer());
    assert_eq!(
        defaults.moe.expect("moe").gating,
        infr_core::graph::MoeGating::Sigmoid
    );

    let full = config_from_fixture(
        "mistral-large4-patterns",
        &mistral_large4_fixture(MistralLarge4Spec {
            rope_pattern: Some(Meta::BoolArr(vec![true, false, true, false])),
            kv_source_map: Some(Meta::U32Arr(vec![0, 1, 0, 1])),
            indexer_types: Some(Meta::U32Arr(vec![1, 0, 1, 0])),
            omit_kv_layers: &[2, 3],
            shared_ix_layers: &[1, 3],
            final_softcap: Some(30.0),
            q_lora_rank: Some(16),
            yarn_log_mul: Some(0.0707),
            ..Default::default()
        }),
    )
    .expect("patterned mistral-large4 fixture must parse");
    assert!(full.is_lite, "optional q_lora_rank must not turn off lite");
    assert_eq!(full.rope_pattern, vec![true, false, true, false]);
    assert_eq!(full.kv_source_map, vec![0, 1, 0, 1]);
    assert_eq!(full.indexer_types, vec![true, false, true, false]);
    assert!(full.has_own_kv(0) && full.has_own_kv(1));
    assert!(!full.has_own_kv(2) && !full.has_own_kv(3));
    assert_eq!((full.kv_src_layer(2), full.kv_src_layer(3)), (0, 1));
    assert!(!full.is_nope_layer(0) && full.is_nope_layer(1));
    assert!(full.has_shared_indexer());
    assert_eq!(full.final_softcap, 30.0);
    assert_eq!(
        full.rope_yarn_log_mul, 0.0707,
        "yarn_log_multiplier is stored raw without dividing by 0.1"
    );
    let ln_40 = infr_core::math::ln(40.0);
    let want_mscale = (0.1 * 1.0 * ln_40 + 1.0) / (0.1 * 0.0707 * ln_40 + 1.0);
    assert!((full.mla_rope_magnitude() - want_mscale).abs() < 1e-6);
}

#[test]
fn mistral_large4_refuses_invalid_kv_source_map_rope_pattern_and_indexer_types() {
    // Forward reference (layer 0 -> layer 1).
    let err_fwd = refusal(config_from_fixture(
        "ml4-kv-fwd",
        &mistral_large4_fixture(MistralLarge4Spec {
            kv_source_map: Some(Meta::U32Arr(vec![1, 1, 2, 3])),
            omit_kv_layers: &[0],
            ..Default::default()
        }),
    ));
    assert!(err_fwd.contains("no forward references"), "{err_fwd}");

    // Chaining (layer 2 -> layer 1 -> layer 0).
    let err_chain = refusal(config_from_fixture(
        "ml4-kv-chain",
        &mistral_large4_fixture(MistralLarge4Spec {
            kv_source_map: Some(Meta::U32Arr(vec![0, 0, 1, 3])),
            omit_kv_layers: &[1, 2],
            ..Default::default()
        }),
    ));
    assert!(
        err_chain.contains("chaining is not supported"),
        "{err_chain}"
    );

    // RoPE/NoPE mismatch between consumer and source layer.
    let err_rope = refusal(config_from_fixture(
        "ml4-kv-rope-mismatch",
        &mistral_large4_fixture(MistralLarge4Spec {
            rope_pattern: Some(Meta::BoolArr(vec![true, false, true, false])),
            kv_source_map: Some(Meta::U32Arr(vec![0, 0, 2, 3])),
            omit_kv_layers: &[1],
            ..Default::default()
        }),
    ));
    assert!(err_rope.contains("differs from source layer"), "{err_rope}");

    // Negative KV source map index and wrong array lengths.
    let err_neg_kv = refusal(config_from_fixture(
        "ml4-kv-neg",
        &mistral_large4_fixture(MistralLarge4Spec {
            kv_source_map: Some(Meta::I32Arr(vec![0, -1, 2, 3])),
            ..Default::default()
        }),
    ));
    assert!(err_neg_kv.contains("negative"), "{err_neg_kv}");

    let err_len_rp = refusal(config_from_fixture(
        "ml4-rp-len",
        &mistral_large4_fixture(MistralLarge4Spec {
            rope_pattern: Some(Meta::BoolArr(vec![true, false])),
            ..Default::default()
        }),
    ));
    assert!(
        err_len_rp.contains("mistral-large4.attention.rope_pattern"),
        "{err_len_rp}"
    );

    // Shared indexer on layer 0 refused.
    let err_ix0 = refusal(config_from_fixture(
        "ml4-ix-shared0",
        &mistral_large4_fixture(MistralLarge4Spec {
            indexer_types: Some(Meta::U32Arr(vec![0, 1, 1, 1])),
            shared_ix_layers: &[0],
            ..Default::default()
        }),
    ));
    assert!(err_ix0.contains("must be full"), "{err_ix0}");
}

#[test]
fn mistral_large4_requires_mandatory_keys_and_validates_tensors() {
    for key in [
        "attention.layer_norm_epsilon",
        "attention.layer_norm_rms_epsilon",
        "attention.kv_lora_rank",
        "attention.key_length_mla",
        "attention.value_length_mla",
        "expert_feed_forward_length",
        "expert_shared_count",
        "expert_gating_func",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
    ] {
        let full = format!("mistral-large4.{key}");
        let err = refusal(config_from_fixture(
            &format!("ml4-missing-{}", key.replace('.', "-")),
            &without_meta(mistral_large4_fixture(MistralLarge4Spec::default()), &full),
        ));
        assert!(err.contains(&full), "missing {full}: {err}");
    }

    let err_gf0 = refusal(config_from_fixture(
        "ml4-gf0",
        &mistral_large4_fixture(MistralLarge4Spec {
            expert_gating_func: Some(0),
            ..Default::default()
        }),
    ));
    assert!(err_gf0.contains("expert_gating_func"), "{err_gf0}");

    let err_softcap = refusal(config_from_fixture(
        "ml4-neg-softcap",
        &mistral_large4_fixture(MistralLarge4Spec {
            final_softcap: Some(-1.0),
            ..Default::default()
        }),
    ));
    assert!(
        err_softcap.contains("final_logit_softcapping"),
        "{err_softcap}"
    );

    for (tag, bad) in [
        ("ml4-zero-eps", 0.0),
        ("ml4-neg-eps", -1e-5),
        ("ml4-nan-eps", f32::NAN),
        ("ml4-inf-eps", f32::INFINITY),
    ] {
        let err = refusal(config_from_fixture(
            tag,
            &mistral_large4_fixture(MistralLarge4Spec {
                layer_norm_eps: Some(bad),
                ..Default::default()
            }),
        ));
        assert!(
            err.contains("mistral-large4.attention.layer_norm_epsilon")
                && err.contains("finite positive"),
            "{tag}: {err}"
        );
    }

    // `output.weight` and `rope_freqs.weight` are required (no tied fallback).
    for req in [
        "output.weight",
        "rope_freqs.weight",
        "blk.0.attn_ssmax.weight",
        "blk.0.indexer.q_norm.weight",
        "blk.0.indexer.ssmax.bias",
        "blk.2.attn_kv_a_mqa.weight",
    ] {
        let err = refusal(config_from_fixture(
            &format!("ml4-no-{}", req.replace('.', "-")),
            &without_tensor(mistral_large4_fixture(MistralLarge4Spec::default()), req),
        ));
        assert!(err.contains(req), "missing {req}: {err}");
    }

    // Unexpected `exp_probs_b.bias`, `attn_q_a.weight`, and `attn_kv_a_mqa` on KV-sharing layer.
    let mut with_bias = mistral_large4_fixture(MistralLarge4Spec::default());
    with_bias.tensors.push(TensorSpec::new(
        "blk.1.exp_probs_b.bias",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err_bias = refusal(config_from_fixture("ml4-exp-probs-b", &with_bias));
    assert!(err_bias.contains("blk.1.exp_probs_b.bias"), "{err_bias}");

    let err_extra_kv = refusal(config_from_fixture(
        "ml4-extra-kv-on-shared",
        &mistral_large4_fixture(MistralLarge4Spec {
            kv_source_map: Some(Meta::U32Arr(vec![0, 1, 0, 3])),
            omit_kv_layers: &[],
            ..Default::default()
        }),
    ));
    assert!(
        err_extra_kv.contains("blk.2.attn_kv_a_mqa.weight"),
        "{err_extra_kv}"
    );
}
