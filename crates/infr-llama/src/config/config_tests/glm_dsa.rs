//! `config`'s tests of `glm_dsa.rs` and `glm-dsa` parsing/refusals.

use super::*;

struct GlmDsaSpec<'a> {
    n_layer_trunk: usize,
    n_layer_nextn: usize,
    dense_lead: usize,
    n_ctx_train: usize,
    indexer_types: Option<Meta>,
    shared_layers: &'a [usize],
    include_shared_indexer_tensors: bool,
    expert_ff: Meta,
    expert_gating_func: Option<u32>,
    expert_shared_count: Option<u32>,
    indexer_key_length: usize,
    rope_dim: usize,
    yarn_log_mul: Option<f32>,
}

impl Default for GlmDsaSpec<'_> {
    fn default() -> Self {
        Self {
            n_layer_trunk: 4,
            n_layer_nextn: 0,
            dense_lead: 1,
            n_ctx_train: 131_072,
            indexer_types: None,
            shared_layers: &[],
            include_shared_indexer_tensors: false,
            expert_ff: Meta::U32(24),
            expert_gating_func: None,
            expert_shared_count: Some(1),
            indexer_key_length: 16,
            rope_dim: 8,
            yarn_log_mul: None,
        }
    }
}

fn glm_dsa_fixture(spec: GlmDsaSpec<'_>) -> SyntheticModel {
    let n_layer_all = spec.n_layer_trunk + spec.n_layer_nextn;
    let k = |key: &str| format!("glm-dsa.{key}");
    let u = |key: &str, v: usize| (k(key), Meta::U32(v as u32));
    let mut meta = vec![
        (
            "general.architecture".to_string(),
            Meta::Str("glm-dsa".to_string()),
        ),
        u("block_count", n_layer_all),
        u("context_length", spec.n_ctx_train),
        u("embedding_length", 32),
        u("feed_forward_length", 48),
        u("attention.head_count", 4),
        (k("attention.layer_norm_rms_epsilon"), Meta::F32(1.0e-5)),
        u("attention.q_lora_rank", 16),
        u("attention.kv_lora_rank", 16),
        u("attention.key_length_mla", 16),
        u("attention.value_length_mla", 16),
        u("rope.dimension_count", spec.rope_dim),
        (k("rope.freq_base"), Meta::F32(1.0e6)),
        u("leading_dense_block_count", spec.dense_lead),
        u("expert_count", 6),
        u("expert_used_count", 2),
        (k("expert_feed_forward_length"), spec.expert_ff),
        (k("expert_weights_norm"), Meta::Bool(true)),
        (k("expert_weights_scale"), Meta::F32(2.5)),
        u("attention.indexer.head_count", 2),
        u("attention.indexer.key_length", spec.indexer_key_length),
        u("attention.indexer.top_k", 3),
    ];
    if let Some(sc) = spec.expert_shared_count {
        meta.push((k("expert_shared_count"), Meta::U32(sc)));
    }
    if let Some(gf) = spec.expert_gating_func {
        meta.push((k("expert_gating_func"), Meta::U32(gf)));
    }
    if let Some(it) = spec.indexer_types {
        meta.push((k("attention.indexer.types"), it));
    }
    if let Some(ylm) = spec.yarn_log_mul {
        meta.push((k("rope.scaling.type"), Meta::Str("yarn".to_string())));
        meta.push((k("rope.scaling.factor"), Meta::F32(40.0)));
        meta.push((k("rope.scaling.original_context_length"), Meta::U32(128)));
        meta.push((k("rope.scaling.yarn_log_multiplier"), Meta::F32(ylm)));
    }
    if spec.n_layer_nextn > 0 {
        meta.push(u("nextn_predict_layers", spec.n_layer_nextn));
    }

    let z = |n: &str| TensorSpec::new(n, vec![8], Fill::Exact(vec![0.0; 8]));
    let mut tensors = vec![dummy_embd(), z("output_norm.weight"), z("output.weight")];
    for l in 0..spec.n_layer_trunk {
        let p = |n: &str| format!("blk.{l}.{n}");
        for n in [
            "attn_norm.weight",
            "attn_q_a.weight",
            "attn_q_a_norm.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_kv_a_norm.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_output.weight",
            "ffn_norm.weight",
        ] {
            tensors.push(z(&p(n)));
        }
        if !spec.shared_layers.contains(&l) || spec.include_shared_indexer_tensors {
            for n in [
                "indexer.k_norm.weight",
                "indexer.k_norm.bias",
                "indexer.proj.weight",
                "indexer.attn_k.weight",
                "indexer.attn_q_b.weight",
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
                "exp_probs_b.bias",
            ] {
                tensors.push(z(&p(n)));
            }
        }
    }
    for l in spec.n_layer_trunk..n_layer_all {
        tensors.push(z(&format!("blk.{l}.nextn.eh_proj.weight")));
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
fn glm_dsa_parses_full_and_shared_indexer_configs_and_defaults() {
    // GLM-5 / pre-5.2 (`n_ctx_train < 1_048_576`) without `attention.indexer.types`: all full.
    let pre52 = config_from_fixture("glm-dsa-pre52", &glm_dsa_fixture(GlmDsaSpec::default()))
        .expect("pre-5.2 glm-dsa fixture must parse");
    assert!(pre52.glm_dsa && pre52.deepseek2 && !pre52.deepseek32 && !pre52.is_lite);
    assert!(!pre52.qk_norm && !pre52.qkv_bias && !pre52.shexp_gated && pre52.optional_router_bias);
    assert_eq!(pre52.norm_eps, 0.0, "glm-dsa leaves f_norm_eps = 0.0");
    assert_eq!(pre52.rms_eps, 1.0e-5);
    assert_eq!(pre52.indexer_types, vec![true, true, true, true]);
    assert!(pre52.has_indexer() && !pre52.has_shared_indexer());
    assert!((0..4).all(|l| pre52.is_indexer_full(l) && pre52.has_full_indexer(l)));
    assert_eq!(pre52.n_layer_dense_lead, 1);
    assert!(!pre52.is_moe_layer(0) && pre52.is_moe_layer(1));
    assert_eq!(pre52.shexp_ff, 24);
    assert!(pre52.can_truncate_to_depth());
    let moe = pre52.moe.expect("glm-dsa moe");
    assert_eq!(moe.gating, infr_core::graph::MoeGating::Sigmoid);
    assert_eq!(moe.scale, 2.5);
    assert!(moe.norm_w);

    // GLM-5.2 (`n_ctx_train >= 1_048_576`) without `attention.indexer.types`:
    // layers 0, 1, 2, 6 full; 3, 4, 5, 7 shared.
    let glm52 = config_from_fixture(
        "glm-dsa-52-default",
        &glm_dsa_fixture(GlmDsaSpec {
            n_layer_trunk: 8,
            n_ctx_train: 1_048_576,
            shared_layers: &[3, 4, 5, 7],
            ..Default::default()
        }),
    )
    .expect("GLM-5.2 default indexer types must parse");
    assert_eq!(
        glm52.indexer_types,
        vec![true, true, true, false, false, false, true, false]
    );
    assert!(glm52.has_shared_indexer());
    assert!(glm52.has_full_indexer(0) && glm52.has_full_indexer(6));
    assert!(!glm52.has_full_indexer(3) && !glm52.has_full_indexer(7));

    // Explicit `attention.indexer.types` (bool array) with NextN skipped and `indexer_key_length
    // == rope_dim` allowed, plus YaRN ignoring `yarn_log_multiplier`.
    let explicit = config_from_fixture(
        "glm-dsa-explicit",
        &glm_dsa_fixture(GlmDsaSpec {
            n_layer_trunk: 4,
            n_layer_nextn: 1,
            indexer_types: Some(Meta::BoolArr(vec![true, false, true, false])),
            shared_layers: &[1, 3],
            expert_ff: Meta::U32Arr(vec![24; 5]),
            expert_gating_func: Some(0),
            indexer_key_length: 8,
            rope_dim: 8,
            yarn_log_mul: Some(0.0707),
            ..Default::default()
        }),
    )
    .expect("explicit bool array indexer.types with NextN must parse");
    assert_eq!((explicit.n_layer, explicit.n_layer_nextn), (4, 1));
    assert_eq!(explicit.indexer_types, vec![true, false, true, false]);
    assert_eq!(
        explicit.moe.expect("moe").gating,
        infr_core::graph::MoeGating::Sigmoid
    );
    assert_eq!(explicit.rope_yarn_log_mul, 0.0);
    assert_eq!(
        (
            explicit.rope_yarn_beta_fast,
            explicit.rope_yarn_beta_slow,
            explicit.rope_yarn_ext_factor,
            explicit.rope_yarn_attn_factor
        ),
        (32.0, 1.0, 1.0, 1.0)
    );
    assert!((explicit.mla_rope_magnitude() - (1.0 + 0.1 * infr_core::math::ln(40.0))).abs() < 1e-6);

    let mut yarn_knobs = glm_dsa_fixture(GlmDsaSpec {
        yarn_log_mul: Some(0.0707),
        ..Default::default()
    });
    yarn_knobs.meta.extend([
        (
            "glm-dsa.rope.scaling.yarn_beta_fast".to_string(),
            Meta::F32(16.0),
        ),
        (
            "glm-dsa.rope.scaling.yarn_beta_slow".to_string(),
            Meta::F32(2.0),
        ),
        (
            "glm-dsa.rope.scaling.yarn_ext_factor".to_string(),
            Meta::F32(0.5),
        ),
        (
            "glm-dsa.rope.scaling.yarn_attn_factor".to_string(),
            Meta::F32(1.5),
        ),
    ]);
    let cfg = config_from_fixture("glm-dsa-yarn-knobs", &yarn_knobs)
        .expect("glm-dsa with declared YaRN knobs must parse");
    assert_eq!(
        (
            cfg.rope_yarn_beta_fast,
            cfg.rope_yarn_beta_slow,
            cfg.rope_yarn_ext_factor,
            cfg.rope_yarn_attn_factor
        ),
        (16.0, 2.0, 0.5, 1.5)
    );
}

#[test]
fn glm_dsa_refuses_shared_layer_zero_and_invalid_indexer_types() {
    for (tag, val) in [
        ("arr0", Meta::U32Arr(vec![0, 1, 1, 1])),
        ("bool0", Meta::BoolArr(vec![false, true, true, true])),
        ("scalar0", Meta::U32(0)),
        ("scalar-false", Meta::Bool(false)),
    ] {
        let err = refusal(config_from_fixture(
            &format!("glm-dsa-shared0-{tag}"),
            &glm_dsa_fixture(GlmDsaSpec {
                indexer_types: Some(val),
                ..Default::default()
            }),
        ));
        assert!(err.contains("must be full"), "{tag}: {err}");
    }

    // Wrong array length and negative integer entry are refused.
    let err_len = refusal(config_from_fixture(
        "glm-dsa-types-len",
        &glm_dsa_fixture(GlmDsaSpec {
            indexer_types: Some(Meta::U32Arr(vec![1, 0, 1])),
            ..Default::default()
        }),
    ));
    assert!(
        err_len.contains("glm-dsa.attention.indexer.types"),
        "{err_len}"
    );

    let err_neg = refusal(config_from_fixture(
        "glm-dsa-types-neg",
        &glm_dsa_fixture(GlmDsaSpec {
            indexer_types: Some(Meta::I32Arr(vec![1, -1, 1, 1])),
            ..Default::default()
        }),
    ));
    assert!(err_neg.contains("negative"), "{err_neg}");

    // Narrower or odd indexer key length is refused.
    let err_narrow = refusal(config_from_fixture(
        "glm-dsa-ix-narrow",
        &glm_dsa_fixture(GlmDsaSpec {
            indexer_key_length: 6,
            rope_dim: 8,
            ..Default::default()
        }),
    ));
    assert!(err_narrow.contains("narrower than"), "{err_narrow}");

    let err_odd = refusal(config_from_fixture(
        "glm-dsa-ix-odd",
        &glm_dsa_fixture(GlmDsaSpec {
            indexer_key_length: 9,
            rope_dim: 8,
            ..Default::default()
        }),
    ));
    assert!(err_odd.contains("must be even"), "{err_odd}");
}

#[test]
fn glm_dsa_requires_mandatory_keys_and_rejects_invalid_moe() {
    for key in [
        "attention.key_length_mla",
        "attention.value_length_mla",
        "attention.q_lora_rank",
        "attention.kv_lora_rank",
        "attention.layer_norm_rms_epsilon",
        "expert_feed_forward_length",
        "expert_shared_count",
        "attention.indexer.head_count",
        "attention.indexer.key_length",
        "attention.indexer.top_k",
    ] {
        let full = format!("glm-dsa.{key}");
        let err = refusal(config_from_fixture(
            &format!("glm-dsa-missing-{}", key.replace('.', "-")),
            &without_meta(glm_dsa_fixture(GlmDsaSpec::default()), &full),
        ));
        assert!(err.contains(&full), "missing {full}: {err}");
    }

    let err_shared0 = refusal(config_from_fixture(
        "glm-dsa-shexp0",
        &glm_dsa_fixture(GlmDsaSpec {
            expert_shared_count: Some(0),
            ..Default::default()
        }),
    ));
    assert!(err_shared0.contains("expert_shared_count"), "{err_shared0}");

    let err_gf3 = refusal(config_from_fixture(
        "glm-dsa-gf3",
        &glm_dsa_fixture(GlmDsaSpec {
            expert_gating_func: Some(3),
            ..Default::default()
        }),
    ));
    assert!(err_gf3.contains("expert_gating_func = 3"), "{err_gf3}");

    let err_nonuniform = refusal(config_from_fixture(
        "glm-dsa-nonuniform-expff",
        &glm_dsa_fixture(GlmDsaSpec {
            expert_ff: Meta::U32Arr(vec![24, 24, 16, 24]),
            ..Default::default()
        }),
    ));
    assert!(
        err_nonuniform.contains("one expert width for every layer"),
        "{err_nonuniform}"
    );
}

#[test]
fn glm_dsa_validates_required_optional_and_nextn_tensors() {
    // Missing indexer tensor on a full layer is refused.
    let missing_full_ix = without_tensor(
        glm_dsa_fixture(GlmDsaSpec::default()),
        "blk.2.indexer.attn_q_b.weight",
    );
    let err = refusal(config_from_fixture(
        "glm-dsa-missing-full-ix",
        &missing_full_ix,
    ));
    assert!(err.contains("blk.2.indexer.attn_q_b.weight"), "{err}");

    // Optional `exp_probs_b.bias` and `output.weight` may be omitted.
    let mut optional_omitted = without_tensor(
        glm_dsa_fixture(GlmDsaSpec {
            indexer_types: Some(Meta::U32Arr(vec![1, 0, 1, 0])),
            shared_layers: &[1, 3],
            ..Default::default()
        }),
        "output.weight",
    );
    optional_omitted = without_tensor(optional_omitted, "blk.1.exp_probs_b.bias");
    config_from_fixture("glm-dsa-optional-ok", &optional_omitted)
        .expect("optional exp_probs_b.bias and output.weight may be omitted");

    // Unexpected extra tensor is refused.
    let mut extra = glm_dsa_fixture(GlmDsaSpec::default());
    extra.tensors.push(TensorSpec::new(
        "blk.1.bogus.weight",
        vec![8],
        Fill::Exact(vec![0.0; 8]),
    ));
    let err_extra = refusal(config_from_fixture("glm-dsa-extra", &extra));
    assert!(err_extra.contains("blk.1.bogus.weight"), "{err_extra}");

    // Shared layer carrying optional indexer tensors still passes validation.
    config_from_fixture(
        "glm-dsa-shared-with-ix-tensors",
        &glm_dsa_fixture(GlmDsaSpec {
            indexer_types: Some(Meta::U32Arr(vec![1, 0, 1, 0])),
            shared_layers: &[1, 3],
            include_shared_indexer_tensors: true,
            ..Default::default()
        }),
    )
    .expect("shared layer with optional indexer tensors must still pass");
}
