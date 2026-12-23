//! `config`'s tests of `refusals.rs`.

use super::*;

/// A declared scaling that changes an angle is refused on a plain-RoPE arch, naming the
/// arch, the type and the factor; an absent type is llama.cpp's `linear`.
#[test]
fn a_declared_rope_scaling_infr_does_not_apply_is_refused() {
    let scaling = |ty: Option<&str>, factor: f32| {
        let mut meta = vec![("qwen3.rope.scaling.factor".to_string(), Meta::F32(factor))];
        meta.extend(ty.map(|t| ("qwen3.rope.scaling.type".to_string(), Meta::Str(t.into()))));
        meta
    };
    // `yarn` is applied on qwen2 / qwen3 / qwen3moe and deepseek2 / deepseek32 alone: llama
    // keeps its refusal.
    let why = refusal(rope_fixture(
        "rope-yarn",
        "llama",
        vec![
            (
                "llama.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("llama.rope.scaling.factor".to_string(), Meta::F32(4.0)),
        ],
    ));
    for part in ["llama", "\"yarn\" with factor 4", "B-ROPE-SCALING"] {
        assert!(why.contains(part), "{part:?} missing from {why:?}");
    }
    // A qwen3 `linear` factor is still refused, and so is `yarn` whose `ext_factor` is 0 (that
    // is `linear` scaling to llama.cpp).
    let mut no_ramp = scaling(Some("yarn"), 4.0);
    no_ramp.push((
        "qwen3.rope.scaling.yarn_ext_factor".to_string(),
        Meta::F32(0.0),
    ));
    let why = refusal(rope_fixture("rope-yarn-ext0", "qwen3", no_ramp));
    assert!(why.contains("\"yarn\" with factor 4"), "{why:?}");
    let why = refusal(rope_fixture("rope-bare", "qwen3", scaling(None, 4.0)));
    assert!(why.contains("\"linear\" with factor 4"), "{why:?}");
    // gemma3's `linear` loads (below); every other type there is still refused, and so is a
    // qwen3 `linear`, above.
    let why = refusal(rope_fixture(
        "rope-g3-yarn",
        "gemma3",
        vec![
            (
                "gemma3.rope.scaling.type".to_string(),
                Meta::Str("yarn".into()),
            ),
            ("gemma3.rope.scaling.factor".to_string(), Meta::F32(8.0)),
        ],
    ));
    assert!(
        why.contains("gemma3") && why.contains("\"yarn\" with factor 8"),
        "{why:?}"
    );
    let old = vec![("llama.rope.scale_linear".to_string(), Meta::F32(2.0))];
    let why = refusal(rope_fixture("rope-old-key", "llama", old));
    assert!(why.contains("\"linear\" with factor 2"), "{why:?}");
}

/// What scales nothing loads: `none` whatever the factor, and an absent, zero or unit
/// factor (bitnet's converter writes `linear` 1).
#[test]
fn a_rope_scaling_that_scales_nothing_loads() {
    for (tag, ty, factor) in [
        ("rope-none", Some("none"), Some(4.0)),
        ("rope-unit", Some("linear"), Some(1.0)),
        ("rope-zero", Some("linear"), Some(0.0)),
        ("rope-nofactor", Some("yarn"), None),
        ("rope-plain", None, None),
    ] {
        let mut meta = Vec::new();
        meta.extend(ty.map(|t| ("qwen3.rope.scaling.type".to_string(), Meta::Str(t.into()))));
        meta.extend(factor.map(|f| ("qwen3.rope.scaling.factor".to_string(), Meta::F32(f))));
        rope_fixture(tag, "qwen3", meta).unwrap_or_else(|e| panic!("{tag}: {e}"));
    }
}

/// `longrope`, and a type llama.cpp does not know, are refused whatever the factor.
#[test]
fn longrope_and_unknown_scaling_types_are_refused() {
    let ty = |t: &str| vec![("llama.rope.scaling.type".to_string(), Meta::Str(t.into()))];
    let why = refusal(rope_fixture("rope-longrope", "llama", ty("longrope")));
    assert!(why.contains("\"longrope\""), "{why:?}");
    let why = refusal(rope_fixture("rope-unknown", "llama", ty("ntk")));
    assert!(why.contains("llama.rope.scaling.type = \"ntk\""), "{why:?}");
}

/// The LongRoPE factor tensors are refused on any arch, whatever the metadata says.
#[test]
fn longrope_factor_tensors_are_refused() {
    for name in ["rope_factors_long.weight", "rope_factors_short.weight"] {
        let mut model = arch_fixture(
            "llama",
            &[
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
            ],
        );
        model
            .tensors
            .push(TensorSpec::new(name, vec![2], Fill::Exact(vec![1.0; 2])));
        let why = refusal(config_from_fixture("rope-factors", &model));
        assert!(why.starts_with(name) && why.contains("LongRoPE"), "{why:?}");
    }
}

/// `rope.scaling.attn_factor` other than 1 is refused where infr does not apply it, and loads
/// at 1.
#[test]
fn an_unapplied_rope_attn_factor_is_refused() {
    let af = |v: f32| vec![("qwen3.rope.scaling.attn_factor".to_string(), Meta::F32(v))];
    let why = refusal(rope_fixture("rope-attn", "qwen3", af(1.25)));
    assert!(
        why.contains("qwen3.rope.scaling.attn_factor = 1.25"),
        "{why:?}"
    );
    rope_fixture("rope-attn-1", "qwen3", af(1.0)).expect("an attn_factor of 1 loads");
}

/// A sliding-window rope dimension other than the rope dimension is refused outside gemma4,
/// and loads when it matches.
#[test]
fn an_unread_sliding_window_rope_dimension_is_refused() {
    let dims = |swa: u32| {
        vec![
            ("qwen3.rope.dimension_count".to_string(), Meta::U32(4)),
            ("qwen3.rope.dimension_count_swa".to_string(), Meta::U32(swa)),
        ]
    };
    let why = refusal(rope_fixture("rope-swa-dim", "qwen3", dims(2)));
    assert!(
        why.contains("qwen3.rope.dimension_count_swa = 2"),
        "{why:?}"
    );
    rope_fixture("rope-swa-same", "qwen3", dims(4)).expect("a matching swa dimension loads");
}

/// A `rope.scaling.type` that is not a string is refused, as llama.cpp's typed read throws.
#[test]
fn a_mistyped_rope_scaling_type_is_refused() {
    let meta = vec![("qwen3.rope.scaling.type".to_string(), Meta::U32(2))];
    let why = refusal(rope_fixture("rope-type-u32", "qwen3", meta));
    assert!(
        why.contains("qwen3.rope.scaling.type is") && why.contains("not a string"),
        "{why:?}"
    );
}

/// llama4 reads `rope.freq_base_swa` for its chunked layers and infr does not: a base other
/// than `rope.freq_base` is refused, the same one loads, and an arch whose reference does not
/// read the key ignores it as llama.cpp does.
#[test]
fn an_unread_sliding_window_rope_base_is_refused() {
    let bases = |arch: &str, swa: f32| {
        vec![
            (format!("{arch}.rope.freq_base"), Meta::F32(5.0e5)),
            (format!("{arch}.rope.freq_base_swa"), Meta::F32(swa)),
        ]
    };
    let llama4 = |tag: &str, swa: f32| {
        let mut model = arch_fixture(
            "llama4",
            &[
                ("block_count", 1),
                ("embedding_length", 8),
                ("attention.head_count", 2),
                ("feed_forward_length", 16),
                ("expert_count", 4),
                ("expert_used_count", 1),
            ],
        );
        model.meta.extend(bases("llama4", swa));
        config_from_fixture(tag, &model)
    };
    let why = refusal(llama4("rope-l4-base", 1.0e4));
    assert!(why.contains("llama4.rope.freq_base_swa = 10000"), "{why:?}");
    llama4("rope-l4-same", 5.0e5).expect("the same base loads");
    rope_fixture("rope-q3-base", "qwen3", bases("qwen3", 1.0e4))
        .expect("qwen3's reference does not read the key");
}

/// q/k/v projection biases follow the tensors on every arch whose reference builds through
/// `build_qkv` (`qkv_projection_biases`): all three on every layer turn the path on, a partial
/// set is refused naming the missing tensor, qwen35's attention refuses them, and an arch whose
/// reference never loads them (bitnet) leaves them unread.
#[test]
fn qkv_biases_follow_the_tensors() {
    const KEYS: &[(&str, u32)] = &[
        ("block_count", 2),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("feed_forward_length", 16),
    ];
    let bias = |name: String| TensorSpec::new(name, vec![8], Fill::Exact(vec![0.0; 8]));
    let with = |arch: &str, keys: &[(&str, u32)], names: &[String]| {
        let mut m = arch_fixture(arch, keys);
        m.tensors.extend(names.iter().cloned().map(bias));
        m
    };
    let all: Vec<String> = (0..2)
        .flat_map(|l| ["q", "k", "v"].map(|p| format!("blk.{l}.attn_{p}.bias")))
        .collect();

    for arch in ["ernie4_5", "llama", "qwen2"] {
        let cfg = config_from_fixture(&format!("qkvb-{arch}"), &with(arch, KEYS, &all))
            .expect("a full set of biases must parse");
        assert!(cfg.qkv_bias, "{arch}: biases present but not applied");
        let cfg = config_from_fixture(&format!("qkvb-none-{arch}"), &arch_fixture(arch, KEYS))
            .expect("no biases must parse");
        assert!(!cfg.qkv_bias, "{arch}: no biases but the path is on");
    }

    // Layer 1 lacks its v bias.
    let Err(err) = config_from_fixture("qkvb-partial", &with("ernie4_5", KEYS, &all[..5])) else {
        panic!("a partial set of biases must be refused");
    };
    assert!(
        err.to_string().starts_with("blk.1.attn_v.bias is missing"),
        "{err}"
    );

    let mut qwen35_keys = QWEN35_BASE_KEYS.to_vec();
    qwen35_keys.push(("ssm.conv_kernel", 4));
    let q_bias = ["blk.0.attn_q.bias".to_string()];
    let Err(err) = config_from_fixture("qkvb-qwen35", &with("qwen35", &qwen35_keys, &q_bias))
    else {
        panic!("qwen35 must refuse an attention bias");
    };
    assert!(err.to_string().starts_with(&q_bias[0]), "{err}");

    let cfg = config_from_fixture("qkvb-bitnet", &with("bitnet", KEYS, &all))
        .expect("bitnet's reference never loads these biases");
    assert!(!cfg.qkv_bias);
}

/// A `.scale` weight scale is refused only where the arch's llama.cpp builder APPLIES it and
/// infr does not. One the builder ignores (passes NULL for) loads as before — one accepted
/// case per arch family below, each a scale the converter really writes for NVFP4 files —
/// as do `.input_scale` (never read) and the two scales the dual-FFN gemma4 block applies.
#[test]
fn unapplied_weight_scales_are_refused() {
    let scalar = |name: &str| TensorSpec::new(name, vec![1], Fill::Exact(vec![0.5]));
    let model = |arch: &str, keys: &[(&str, u32)], extra: &[&str]| {
        let mut m = arch_fixture(arch, keys);
        m.tensors.extend(extra.iter().map(|n| scalar(n)));
        m
    };
    const DENSE: &[(&str, u32)] = &[
        ("block_count", 1),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("feed_forward_length", 16),
    ];
    let mut llama4_keys = DENSE.to_vec();
    llama4_keys.extend([("expert_count", 4), ("expert_used_count", 1)]);
    let mut qwen35_keys = QWEN35_BASE_KEYS.to_vec();
    qwen35_keys.push(("ssm.conv_kernel", 4));
    let deepseek2_keys = DEEPSEEK2_BASE_KEYS.to_vec();
    let parses = |tag: &str, arch: &str, keys: &[(&str, u32)], extra: &[&str]| {
        config_from_fixture(tag, &model(arch, keys, extra)).map(|_| ())
    };

    parses("scale-none", "llama", DENSE, &[]).expect("no scales must parse");
    parses("scale-input", "llama", DENSE, &["blk.0.attn_q.input_scale"])
        .expect("an unread input_scale must parse");

    // Ignored by the reference, so accepted: (arch, keys, scale, the builder that drops it).
    for (arch, keys, name) in [
        // `llama_model_llama4::graph`: every FFN scale NULL.
        ("llama4", &llama4_keys[..], "blk.0.ffn_up_exps.scale"),
        // `llama_model_qwen2::graph`: build_ffn's scales NULL.
        ("qwen2", DENSE, "blk.0.ffn_down.scale"),
        // `llama_model_smollm3::graph`: build_ffn's scales NULL.
        ("smollm3", DENSE, "blk.0.ffn_down.scale"),
        // `llama_model_ernie4_5::graph`: build_ffn's scales NULL.
        ("ernie4_5", DENSE, "blk.0.ffn_up.scale"),
        // `llama_model_gemma3::graph`: build_ffn's scales NULL.
        ("gemma3", DENSE, "blk.0.ffn_gate.scale"),
        // `llama_model_deepseek2::graph`: build_moe_ffn without the `*_exps_s` arguments —
        // the NVFP4 DeepSeek-V3 case.
        (
            "deepseek2",
            &deepseek2_keys[..],
            "blk.0.ffn_down_exps.scale",
        ),
        // `llama_model_bitnet::graph`: its LM head takes no scale.
        ("bitnet", DENSE, "output.scale"),
        // `llama_model_qwen35::graph`: no `ssm_in` projection reads a scale.
        ("qwen35", &qwen35_keys[..], "blk.0.ssm_in.scale"),
    ] {
        parses(&format!("scale-ignored-{arch}"), arch, keys, &[name])
            .unwrap_or_else(|e| panic!("{arch}: {name} is ignored by the reference: {e}"));
    }

    // Applied by the reference and not by infr, so refused by name.
    for (arch, keys, name) in [
        ("llama", DENSE, "blk.0.attn_q.scale"),
        ("llama", DENSE, "blk.0.ffn_down.scale"),
        ("llama", DENSE, "output.scale"),
        ("llama4", &llama4_keys[..], "blk.0.attn_output.scale"),
        ("smollm3", DENSE, "blk.0.attn_q.scale"),
        ("ernie4_5", DENSE, "blk.0.attn_output.scale"),
        ("deepseek2", &deepseek2_keys[..], "blk.0.attn_output.scale"),
        ("qwen35", &qwen35_keys[..], "blk.0.ssm_out.scale"),
    ] {
        let Err(err) = parses(&format!("scale-refused-{arch}"), arch, keys, &[name]) else {
            panic!("{arch}: {name} must be refused");
        };
        assert!(
            err.to_string()
                .starts_with(&format!("{name}: this {arch} model")),
            "{arch} {name}: {err}"
        );
    }

    let gemma4_moe: &[(&str, u32)] = &[
        ("block_count", 1),
        ("embedding_length", 8),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("feed_forward_length", 16),
        ("attention.sliding_window", 4),
        ("expert_count", 4),
        ("expert_used_count", 1),
    ];
    let cfg = config_from_fixture(
        "scale-dual",
        &model(
            "gemma4",
            gemma4_moe,
            &["blk.0.ffn_gate_inp.scale", "blk.0.ffn_down_exps.scale"],
        ),
    )
    .expect("the dual-FFN block's own scales must parse");
    assert!(cfg.dual_moe());
    assert!(
        parses(
            "scale-dual-up",
            "gemma4",
            gemma4_moe,
            &["blk.0.ffn_up.scale"]
        )
        .is_err(),
        "gemma4's dense build_ffn applies ffn_up.scale"
    );
}
