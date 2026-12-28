//! `config`'s tests of `mistral3.rs`.

use super::*;

/// A minimal `mistral3` file: one block, a head width that is not `n_embd / n_head` (8 / 2 = 4,
/// `key_length` 4), and the required RMS epsilon.
fn fixture(extra: Vec<(&str, Meta)>) -> SyntheticModel {
    let mut model = arch_fixture(
        "mistral3",
        &[
            ("block_count", 2),
            ("context_length", 512),
            ("embedding_length", 8),
            ("feed_forward_length", 16),
            ("attention.head_count", 2),
            ("attention.head_count_kv", 1),
            ("attention.key_length", 4),
            ("attention.value_length", 4),
            ("rope.dimension_count", 4),
        ],
    );
    model.meta.push((
        "mistral3.attention.layer_norm_rms_epsilon".to_string(),
        Meta::F32(1e-5),
    ));
    for (key, value) in extra {
        model.meta.push((format!("mistral3.{key}"), value));
    }
    model
}

fn parser_fixture(extra: Vec<(&str, Meta)>) -> SyntheticModel {
    let mut model = fixture(extra);
    // Keep the metadata sorted as the synthetic writers expect.
    model.meta.sort_by(|a, b| a.0.cmp(&b.0));
    model
}

/// The `mistral3.*` metadata reads what `mistral3.cpp` reads: `attention.temperature_scale` with
/// `rope.scaling.original_context_length` as the temperature floor, YaRN's factor and original
/// context, and the `rope.scaling.yarn_log_multiplier` that divides the YaRN magnitude.
#[test]
fn mistral3_metadata_parses_its_yarn_and_temperature_knobs() {
    let cfg = config_from_fixture(
        "m3-config",
        &parser_fixture(vec![
            ("attention.temperature_scale", Meta::F32(0.1)),
            ("rope.scaling.type", Meta::Str("yarn".into())),
            ("rope.scaling.factor", Meta::F32(16.0)),
            ("rope.scaling.original_context_length", Meta::U32(16384)),
            ("rope.scaling.yarn_log_multiplier", Meta::F32(1.0)),
            ("rope.scaling.yarn_beta_fast", Meta::F32(32.0)),
            ("rope.scaling.yarn_beta_slow", Meta::F32(1.0)),
        ]),
    )
    .expect("mistral3 metadata must parse");
    assert_eq!(cfg.attn_temp_scale, 0.1);
    assert_eq!(cfg.attn_temp_floor_scale, 16384);
    assert!(cfg.rope_scaling_yarn);
    assert_eq!(cfg.rope_scaling_factor, 16.0);
    assert_eq!(cfg.rope_scaling_orig_ctx, 16384);
    assert_eq!(cfg.rope_yarn_log_mul, 1.0);
    assert!(cfg.rope_freq_factors);
    assert!(cfg.rope_yarn_beta_fast == 32.0 && cfg.rope_yarn_beta_slow == 1.0);
    assert!(!cfg.qkv_bias && !cfg.attn_output_bias);

    let yarn = cfg.generic_yarn().expect("mistral3 declares YaRN");
    assert_eq!(yarn.log_mul, 1.0);
    assert!(
        (yarn.magnitude() - 1.0).abs() < 1e-5,
        "a log multiplier of 1 leaves the magnitude at 1, got {}",
        yarn.magnitude()
    );
    assert!(
        (cfg.yarn_score_gain() - 1.0).abs() < 1e-4,
        "score gain {}",
        cfg.yarn_score_gain()
    );
    assert_eq!(
        cfg.yarn_rope_divisors().expect("YaRN divisors").len(),
        cfg.rope_dim / 2
    );

    // Without `yarn_log_multiplier`, llama.cpp's generic YaRN magnitude is `1 + 0.1·ln(factor)`.
    let no_log_mul = config_from_fixture(
        "m3-config-no-log-mul",
        &parser_fixture(vec![
            ("rope.scaling.type", Meta::Str("yarn".into())),
            ("rope.scaling.factor", Meta::F32(16.0)),
            ("rope.scaling.original_context_length", Meta::U32(16384)),
        ]),
    )
    .expect("mistral3 YaRN without a log multiplier must parse");
    let want = (1.0 + 0.1 * 16f32.ln()).powi(2);
    assert!(
        (no_log_mul.yarn_score_gain() - want).abs() < 1e-4,
        "score gain {} against {want}",
        no_log_mul.yarn_score_gain()
    );
}

/// A temperature scale needs a positive floor: `mistral3.cpp` throws when `n_ctx_orig_yarn` is
/// zero. The raw `rope.scaling.original_context_length` is what that check reads, so an explicit
/// zero is refused even though the file has a trained context; a scale of 0 is still off.
#[test]
fn mistral3_temperature_needs_a_positive_original_context() {
    let Err(err) = config_from_fixture(
        "m3-temp-zero-orig",
        &parser_fixture(vec![
            ("attention.temperature_scale", Meta::F32(0.1)),
            ("rope.scaling.original_context_length", Meta::U32(0)),
        ]),
    ) else {
        panic!("a temperature with a zero original context must be refused");
    };
    let why = err.to_string();
    assert!(
        why.contains("attention.temperature_scale") && why.contains("original context"),
        "{why:?}"
    );

    config_from_fixture(
        "m3-temp-off-zero-orig",
        &parser_fixture(vec![
            ("attention.temperature_scale", Meta::F32(0.0)),
            ("rope.scaling.original_context_length", Meta::U32(0)),
        ]),
    )
    .expect("a temperature scale of 0 does not read the original context");
}

/// `attn_output.bias` is optional on `mistral3`, but all-or-none: every layer or none. A partial
/// set would apply a bias to some layers and silently not others.
#[test]
fn mistral3_attention_output_bias_is_all_or_none() {
    let bias = |l: usize| {
        TensorSpec::new(
            format!("blk.{l}.attn_output.bias"),
            vec![8],
            Fill::Exact(vec![0.0; 8]),
        )
    };
    let cfg = config_from_fixture("m3-out-bias-all", &parser_fixture(vec![]))
        .expect("a bias-free file parses");
    assert!(!cfg.attn_output_bias);

    let mut all = fixture(vec![]);
    all.tensors.extend([bias(0), bias(1)]);
    let cfg = config_from_fixture("m3-out-bias-both", &all).expect("all layers' bias parses");
    assert!(cfg.attn_output_bias);

    let mut partial = fixture(vec![]);
    partial.tensors.push(bias(0));
    let Err(err) = config_from_fixture("m3-out-bias-partial", &partial) else {
        panic!("a partial attention output bias must be refused");
    };
    assert!(
        err.to_string()
            .starts_with("blk.1.attn_output.bias is missing while blk.0.attn_output.bias"),
        "{err}"
    );
}

/// The FFN biases and Voxtral realtime conditioning that `mistral3.cpp` would load are refused
/// by name instead of silently ignored.
#[test]
fn mistral3_refuses_ffn_biases_and_voxtral_conditioning() {
    for name in [
        "blk.0.ffn_gate.bias",
        "blk.0.ffn_up.bias",
        "blk.0.ffn_down.bias",
        "blk.0.ffn_norm_ada_down.weight",
        "blk.0.ffn_norm_ada_up.weight",
    ] {
        let mut model = fixture(vec![]);
        model
            .tensors
            .push(TensorSpec::new(name, vec![8], Fill::Exact(vec![0.0; 8])));
        let Err(err) = config_from_fixture("m3-refused-tensor", &model) else {
            panic!("{name} must be refused");
        };
        assert!(
            err.to_string()
                .starts_with(&format!("{name}: this mistral3 model")),
            "{name}: {err}"
        );
    }
}
