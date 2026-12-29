//! `config`'s tests of `apertus.rs`: `apertus` parsing (scalar and per-layer `xielu.*` arrays,
//! fused/split QKV, optional Q/K/V and `attn_output` biases, optional `rope_freqs.weight`) and
//! metadata/tensor refusals.

use super::*;

#[derive(Clone, Copy)]
struct ApertusSpec {
    n_layer: usize,
    per_layer_xielu: bool,
    fused_qkv: bool,
    with_qkv_bias: bool,
    with_out_bias: bool,
    with_rope_freqs: bool,
}

impl Default for ApertusSpec {
    fn default() -> Self {
        Self {
            n_layer: 3,
            per_layer_xielu: false,
            fused_qkv: false,
            with_qkv_bias: false,
            with_out_bias: false,
            with_rope_freqs: false,
        }
    }
}

fn apertus_fixture(spec: ApertusSpec) -> SyntheticModel {
    let pairs = [
        ("block_count", spec.n_layer as u32),
        ("embedding_length", 32),
        ("attention.head_count", 4),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 8),
        ("attention.value_length", 8),
        ("rope.dimension_count", 8),
        ("feed_forward_length", 48),
    ];
    let mut model = arch_fixture("apertus", &pairs);
    model.meta.extend([
        (
            "apertus.attention.layer_norm_rms_epsilon".into(),
            Meta::F32(1e-5),
        ),
        ("apertus.rope.freq_base".into(), Meta::F32(1.2e7)),
    ]);
    if spec.per_layer_xielu {
        let arr = |base: f32, step: f32| {
            Meta::F32Arr((0..spec.n_layer).map(|l| base + l as f32 * step).collect())
        };
        model.meta.extend([
            ("xielu.alpha_n".into(), arr(0.25, 0.05)),
            ("xielu.alpha_p".into(), arr(-0.15, 0.08)),
            ("xielu.beta".into(), arr(0.45, 0.05)),
            ("xielu.eps".into(), arr(-1e-6, -1e-6)),
        ]);
    } else {
        model.meta.extend([
            ("xielu.alpha_n".into(), Meta::F32(0.3)),
            ("xielu.alpha_p".into(), Meta::F32(-0.1)),
            ("xielu.beta".into(), Meta::F32(0.5)),
            ("xielu.eps".into(), Meta::F32(-1e-6)),
        ]);
    }

    let qrow = 4 * 8;
    let kvrow = 2 * 8;
    let mut tensors = vec![
        TensorSpec::new("token_embd.weight", vec![32, 16], Fill::Rand(0.1)),
        TensorSpec::new("output_norm.weight", vec![32], Fill::Gain),
        TensorSpec::new("output.weight", vec![32, 16], Fill::Rand(0.1)),
    ];
    if spec.with_rope_freqs {
        tensors.push(TensorSpec::new("rope_freqs.weight", vec![4], Fill::Gain));
    }
    for l in 0..spec.n_layer {
        let p = |n: &str| format!("blk.{l}.{n}");
        for (name, shape, fill) in [
            ("attn_norm.weight", vec![32], Fill::Gain),
            ("attn_output.weight", vec![qrow, 32], Fill::Rand(0.1)),
            ("attn_q_norm.weight", vec![8], Fill::Gain),
            ("attn_k_norm.weight", vec![8], Fill::Gain),
            ("ffn_norm.weight", vec![32], Fill::Gain),
            ("ffn_up.weight", vec![32, 48], Fill::Rand(0.1)),
            ("ffn_down.weight", vec![48, 32], Fill::Rand(0.1)),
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
        if spec.with_qkv_bias {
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
        if spec.with_out_bias {
            tensors.push(TensorSpec::new(
                p("attn_output.bias"),
                vec![32],
                Fill::Rand(0.05),
            ));
        }
    }
    model.tensors = tensors;
    model
}

#[test]
fn apertus_parses_scalar_and_per_layer_xielu_params_and_optional_tensors() {
    let cfg = config_from_fixture("apertus-scalar", &apertus_fixture(ApertusSpec::default()))
        .expect("scalar apertus parses");
    assert!(cfg.apertus && cfg.qk_norm && !cfg.permute_qk_neox && cfg.rope_freq_factors);
    assert!(!cfg.qkv_bias);
    assert_eq!(cfg.xielu_params(0), (0.3, -0.1, 0.5, -1e-6));
    assert_eq!(cfg.xielu_params(2), (0.3, -0.1, 0.5, -1e-6));

    let cfg_arr = config_from_fixture(
        "apertus-per-layer",
        &apertus_fixture(ApertusSpec {
            per_layer_xielu: true,
            fused_qkv: true,
            with_qkv_bias: true,
            with_out_bias: true,
            with_rope_freqs: true,
            ..Default::default()
        }),
    )
    .expect("per-layer apertus parses");
    assert!(cfg_arr.apertus && cfg_arr.qkv_bias);
    assert!((cfg_arr.xielu_params(2).0 - 0.35).abs() < 1e-6);
    assert!((cfg_arr.xielu_params(2).1 - 0.01).abs() < 1e-6);
    assert!((cfg_arr.xielu_params(2).2 - 0.55).abs() < 1e-6);
    assert!((cfg_arr.xielu_params(2).3 + 3e-6).abs() < 1e-9);
}

#[test]
fn apertus_refuses_bad_xielu_keys_shapes_and_unexpected_tensors() {
    // Missing xielu key.
    let mut m_missing = apertus_fixture(ApertusSpec::default());
    m_missing.meta.retain(|(k, _)| k != "xielu.alpha_p");
    let err = refusal(config_from_fixture("apertus-missing-xielu", &m_missing));
    assert!(err.contains("xielu.alpha_p"), "{err}");

    // Wrong array length.
    let mut m_short = apertus_fixture(ApertusSpec::default());
    for (k, v) in &mut m_short.meta {
        if k == "xielu.beta" {
            *v = Meta::F32Arr(vec![0.5, 0.6]);
        }
    }
    let err = refusal(config_from_fixture("apertus-short-xielu", &m_short));
    assert!(err.contains("xielu.beta"), "{err}");

    // Non-finite xielu value.
    let mut m_nan = apertus_fixture(ApertusSpec::default());
    for (k, v) in &mut m_nan.meta {
        if k == "xielu.eps" {
            *v = Meta::F32(f32::NAN);
        }
    }
    let err = refusal(config_from_fixture("apertus-nan-xielu", &m_nan));
    assert!(err.contains("xielu.eps"), "{err}");

    // rope_dim != head_dim.
    let mut m_rope = apertus_fixture(ApertusSpec::default());
    for (k, v) in &mut m_rope.meta {
        if k == "apertus.rope.dimension_count" {
            *v = Meta::U32(4);
        }
    }
    let err = refusal(config_from_fixture("apertus-bad-rope", &m_rope));
    assert!(err.contains("rope.dimension_count"), "{err}");

    // value_length != head_dim.
    let mut m_val = apertus_fixture(ApertusSpec::default());
    for (k, v) in &mut m_val.meta {
        if k == "apertus.attention.value_length" {
            *v = Meta::U32(16);
        }
    }
    let err = refusal(config_from_fixture("apertus-bad-val", &m_val));
    assert!(err.contains("attention.value_length"), "{err}");

    // Missing output.weight (not tied).
    let mut m_no_out = apertus_fixture(ApertusSpec::default());
    m_no_out.tensors.retain(|t| t.name != "output.weight");
    let err = refusal(config_from_fixture("apertus-no-out", &m_no_out));
    assert!(err.contains("output.weight"), "{err}");

    // Unexpected ffn_gate.weight.
    let mut m_gate = apertus_fixture(ApertusSpec::default());
    m_gate.tensors.push(TensorSpec::new(
        "blk.0.ffn_gate.weight",
        vec![32, 48],
        Fill::Rand(0.1),
    ));
    let err = refusal(config_from_fixture("apertus-ffn-gate", &m_gate));
    assert!(err.contains("blk.0.ffn_gate.weight"), "{err}");

    // Fused attn_qkv.bias refused.
    let mut m_qkv_b = apertus_fixture(ApertusSpec {
        fused_qkv: true,
        ..Default::default()
    });
    m_qkv_b.tensors.push(TensorSpec::new(
        "blk.1.attn_qkv.bias",
        vec![64],
        Fill::Rand(0.05),
    ));
    let err = refusal(config_from_fixture("apertus-qkv-bias", &m_qkv_b));
    assert!(err.contains("blk.1.attn_qkv.bias"), "{err}");
}
