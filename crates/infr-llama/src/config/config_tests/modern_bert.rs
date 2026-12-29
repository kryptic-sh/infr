//! `config`'s tests of `modern_bert.rs`: `modern-bert` SWA cadence & custom patterns,
//! `rope.freq_base_swa` default vs override, `hidden_activation` variants, optional layer-0
//! `attn_norm.weight`, unused classification tensors, and metadata/tensor refusals.

use super::*;
use crate::PoolingType;

#[derive(Clone, Copy)]
struct ModernBertSpec {
    n_layer: usize,
    n_head: usize,
    n_kv: usize,
    swa_window: Option<u32>,
    swa_rope_theta: Option<f32>,
    hidden_activation: Option<&'static str>,
    with_layer0_attn_norm: bool,
    with_unused_cls: bool,
    pooling_type: Option<u32>,
}

impl Default for ModernBertSpec {
    fn default() -> Self {
        Self {
            n_layer: 4,
            n_head: 4,
            n_kv: 4,
            swa_window: Some(128),
            swa_rope_theta: None,
            hidden_activation: None,
            with_layer0_attn_norm: false,
            with_unused_cls: false,
            pooling_type: None,
        }
    }
}

fn modern_bert_fixture(spec: ModernBertSpec) -> SyntheticModel {
    let arch = crate::arch::MODERN_BERT;
    let ne = 32usize;
    let hd = ne / spec.n_head;
    let n_ff = 48usize;
    let pairs = [
        ("block_count", spec.n_layer as u32),
        ("embedding_length", ne as u32),
        ("attention.head_count", spec.n_head as u32),
        ("attention.head_count_kv", spec.n_kv as u32),
        ("attention.key_length", hd as u32),
        ("attention.value_length", hd as u32),
        ("rope.dimension_count", hd as u32),
        ("feed_forward_length", n_ff as u32),
    ];
    let mut model = arch_fixture(arch, &pairs);
    model.meta.extend([
        (
            format!("{arch}.attention.layer_norm_epsilon"),
            Meta::F32(1e-5),
        ),
        (format!("{arch}.attention.causal"), Meta::Bool(false)),
        (format!("{arch}.rope.freq_base"), Meta::F32(160000.0)),
    ]);
    if let Some(w) = spec.swa_window {
        model
            .meta
            .push((format!("{arch}.attention.sliding_window"), Meta::U32(w)));
    }
    if let Some(theta_swa) = spec.swa_rope_theta {
        model
            .meta
            .push((format!("{arch}.rope.freq_base_swa"), Meta::F32(theta_swa)));
    }
    if let Some(act) = spec.hidden_activation {
        model
            .meta
            .push((format!("{arch}.hidden_activation"), Meta::Str(act.into())));
    }
    if let Some(p) = spec.pooling_type {
        model
            .meta
            .push((format!("{arch}.pooling_type"), Meta::U32(p)));
    }

    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![ne, 16], Fill::Rand(0.1)),
        TensorSpec::new("token_embd_norm.weight", vec![ne], Fill::Gain),
        TensorSpec::new("output_norm.weight", vec![ne], Fill::Gain),
    ];
    if spec.with_unused_cls {
        tensors.extend([
            TensorSpec::new("cls.weight", vec![ne, ne], Fill::Rand(0.1)),
            TensorSpec::new("cls_norm.weight", vec![ne], Fill::Gain),
            TensorSpec::new("cls_out.weight", vec![ne, 2], Fill::Rand(0.1)),
            TensorSpec::new("cls_out.bias", vec![2], Fill::Rand(0.05)),
        ]);
    }
    for l in 0..spec.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        if l > 0 || spec.with_layer0_attn_norm {
            tensors.push(TensorSpec::new(p("attn_norm.weight"), vec![ne], Fill::Gain));
        }
        tensors.extend([
            TensorSpec::new(p("attn_qkv.weight"), vec![ne, 3 * ne], Fill::Rand(0.1)),
            TensorSpec::new(p("attn_output.weight"), vec![ne, ne], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_norm.weight"), vec![ne], Fill::Gain),
            TensorSpec::new(p("ffn_up.weight"), vec![ne, 2 * n_ff], Fill::Rand(0.1)),
            TensorSpec::new(p("ffn_down.weight"), vec![n_ff, ne], Fill::Rand(0.1)),
        ]);
    }
    model.tensors = tensors;
    model
}

#[test]
fn modern_bert_parses_defaults_swa_cadence_and_hidden_activations() {
    let cfg = config_from_fixture(
        "mb-default",
        &modern_bert_fixture(ModernBertSpec::default()),
    )
    .expect("default modern-bert parses");
    assert!(cfg.modern_bert && cfg.non_causal && cfg.layer_norm);
    assert!(!cfg.is_bert_encoder() && cfg.is_non_causal_encoder());
    assert_eq!(cfg.ffn_act, Some(Activation::GeluErf));
    assert_eq!(cfg.swa_window, 128);
    assert_eq!(cfg.swa_rope_theta, 10000.0);
    assert!(!cfg.is_swa_layer(0));
    assert!(cfg.is_swa_layer(1));
    assert!(cfg.is_swa_layer(2));
    assert!(!cfg.is_swa_layer(3));
    assert_eq!(cfg.layer_rope_theta(0), 160000.0);
    assert_eq!(cfg.layer_rope_theta(1), 10000.0);
    assert_eq!(cfg.effective_pooling_type(), PoolingType::Mean);

    for (tag, act_str, want, swa_theta) in [
        (
            "mb-gelu-tanh",
            "gelu_pytorch_tanh",
            Activation::Gelu,
            50000.0,
        ),
        ("mb-silu", "silu", Activation::Silu, 10000.0),
    ] {
        let mut model = modern_bert_fixture(ModernBertSpec {
            hidden_activation: Some(act_str),
            swa_rope_theta: Some(swa_theta),
            with_layer0_attn_norm: true,
            with_unused_cls: true,
            pooling_type: Some(2),
            ..Default::default()
        });
        model.meta.push((
            "modern-bert.attention.sliding_window_pattern".into(),
            Meta::BoolArr(vec![false, true, false, false]),
        ));
        let c = config_from_fixture(tag, &model).expect("parse variant");
        assert_eq!(c.ffn_act, Some(want), "{tag}");
        assert_eq!(c.swa_rope_theta, swa_theta, "{tag}");
        assert!(!c.is_swa_layer(0));
        assert!(c.is_swa_layer(1));
        assert!(!c.is_swa_layer(2));
        assert!(!c.is_swa_layer(3));
        assert_eq!(c.effective_pooling_type(), PoolingType::Cls);
    }

    let c_no_swa = config_from_fixture(
        "mb-no-swa",
        &modern_bert_fixture(ModernBertSpec {
            swa_window: None,
            ..Default::default()
        }),
    )
    .expect("modern-bert without SWA parses");
    assert_eq!(c_no_swa.swa_window, 0);
    assert!(!(0..c_no_swa.n_layer).any(|l| c_no_swa.is_swa_layer(l)));
}

#[test]
fn modern_bert_refuses_bad_metadata_and_unexpected_or_missing_tensors() {
    // attention.causal = true
    let mut m_causal = modern_bert_fixture(ModernBertSpec::default());
    for (k, v) in &mut m_causal.meta {
        if k == "modern-bert.attention.causal" {
            *v = Meta::Bool(true);
        }
    }
    let err = refusal(config_from_fixture("mb-causal", &m_causal));
    assert!(err.contains("attention.causal"), "{err}");

    // decision.block_count > 0
    let mut m_dec = modern_bert_fixture(ModernBertSpec::default());
    m_dec
        .meta
        .push(("modern-bert.decision.block_count".into(), Meta::U32(1)));
    let err = refusal(config_from_fixture("mb-decision", &m_dec));
    assert!(err.contains("decision.block_count"), "{err}");

    // decision.block_count == 0 is allowed
    let mut m_dec0 = modern_bert_fixture(ModernBertSpec::default());
    m_dec0
        .meta
        .push(("modern-bert.decision.block_count".into(), Meta::U32(0)));
    config_from_fixture("mb-decision0", &m_dec0).expect("zero decision blocks parses");

    // n_kv != n_head
    let err = refusal(config_from_fixture(
        "mb-gqa",
        &modern_bert_fixture(ModernBertSpec {
            n_kv: 2,
            ..Default::default()
        }),
    ));
    assert!(err.contains("head_count_kv"), "{err}");

    // Unsupported hidden_activation
    let err = refusal(config_from_fixture(
        "mb-bad-act",
        &modern_bert_fixture(ModernBertSpec {
            hidden_activation: Some("relu"),
            ..Default::default()
        }),
    ));
    assert!(err.contains("hidden_activation"), "{err}");

    // Missing blk.1.attn_norm.weight
    let mut m_no_an1 = modern_bert_fixture(ModernBertSpec::default());
    m_no_an1
        .tensors
        .retain(|t| t.name != "blk.1.attn_norm.weight");
    let err = refusal(config_from_fixture("mb-no-an1", &m_no_an1));
    assert!(err.contains("blk.1.attn_norm.weight"), "{err}");

    // Unexpected attn_output.bias
    let mut m_extra = modern_bert_fixture(ModernBertSpec::default());
    m_extra.tensors.push(TensorSpec::new(
        "blk.0.attn_output.bias",
        vec![32],
        Fill::Rand(0.05),
    ));
    let err = refusal(config_from_fixture("mb-extra", &m_extra));
    assert!(err.contains("blk.0.attn_output.bias"), "{err}");
}
